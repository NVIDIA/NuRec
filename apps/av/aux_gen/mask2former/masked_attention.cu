// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Masked cross-attention of the Mask2Former decoder: out = softmax(q k^T + mask) v, fp16 in/out, fp32 math.
// q [B,8,100,32] (already scaled by 1/sqrt(32)), k/v [B,8,L,32] (16-byte aligned), mask bytes [B,100,L] at batch
// stride mask_bstride (non-zero = masked, shared by all heads), out [B,8,100,32]. A row whose keys are all masked
// produces zeros.
//
// Deterministic by construction, on any GPU: keys are split into chunks whose size is a pure function of L, each
// query's reduction order is fixed, chunks are combined by a second kernel with fixed trees; only IEEE correctly
// rounded fp32 operations (exp is a fixed polynomial); no tensor cores, no atomics. Build with --fmad=false and
// without --use_fast_math. Self-contained (CUDA runtime only): the torch entry point and the TensorRT plugin
// reach it through masked_attention.h.
#include "apps/av/aux_gen/mask2former/masked_attention.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace {

using m2f_xattn::kHeads;
using m2f_xattn::kQueries;
constexpr int kDim = m2f_xattn::kHeadDim;

constexpr int kWarpSize                = 32;
constexpr unsigned kFullMask           = 0xffffffffu;
constexpr int kThreads                 = 128;
constexpr int kWarps                   = kThreads / kWarpSize;
constexpr int kQTile                   = 32;  // queries per partial_attention block
constexpr int kQGroups                 = 4;   // blocks per (head, chunk): ceil(kQueries / kQTile)
constexpr int kKeyTile                 = 32;  // keys per shared-memory tile
constexpr int kMinChunk                = 512; // keys per chunk at least; chunks are whole key tiles
constexpr int kMaxSplits               = 112; // chunks per (head, query) at most, unless kMinChunk wins
constexpr int kOrderPitch              = 128; // sorted query slots per (batch, chunk): one per thread
constexpr int kRankBits                = 7;   // query index bits in a sort rank
constexpr unsigned long long kRankMask = (1ull << kRankBits) - 1;
constexpr int kWarpQueries             = 8;                        // queries per warp in partial_attention
constexpr int kKeyLanes                = kWarpSize / kWarpQueries; // lanes per query; lane groups split keys and dimensions
constexpr int kKeysPerLane             = kKeyTile / kKeyLanes;     // keys of a tile scored by one lane
constexpr int kDimsPerLane             = kDim / kKeyLanes;         // output dimensions accumulated by one lane
constexpr int kLoadHalves              = 8;                        // fp16 values per 16-byte K/V load
constexpr int kKPitch                  = kDim + 4;                 // K row pitch in floats: keeps float4 alignment and puts the
                                                                   // kKeyLanes rows read together in distinct shared banks
constexpr int kChunkLanes           = 8;                           // lanes per query splitting chunks in combine_attention
constexpr int kCombineQueries       = kWarps;                      // one query per warp in combine_attention
constexpr int kCombineBlocksPerHead = kQueries / kCombineQueries;
static_assert(kQueries <= (1 << kRankBits), "a sort rank holds the query index");
static_assert(kOrderPitch == kThreads, "sort_queries sorts one slot per thread");
static_assert(kQGroups * kQTile >= kQueries && kQGroups * kQTile <= kOrderPitch, "query groups cover the queries");
static_assert(kQTile == kWarps * kWarpQueries, "a block's warps cover its query tile");
static_assert(kKeyLanes == 4 && kKeysPerLane * kKeyLanes == kKeyTile && kDimsPerLane * kKeyLanes == kDim,
              "lane groups split a tile's keys and the dimensions evenly");
static_assert(kThreads * kLoadHalves == kKeyTile * kDim, "one 16-byte K and V load per thread fills a tile");
static_assert(kKPitch % 4 == 0, "float4 rows");
static_assert(kChunkLanes * (kDim / kDimsPerLane) == kWarpSize, "combine lanes split chunks and dimensions");
static_assert(kQueries % kCombineQueries == 0, "combine blocks cover the queries");
static_assert(kKeyTile == 32, "key chunks start on packed-mask word boundaries");
static_assert(kMinChunk % kKeyTile == 0, "chunks are whole key tiles");

struct SplitConfig {
    int chunk_size;
    int nchunk;
};

inline SplitConfig split_config(int L) {
    if (L <= 0)
        return {kMinChunk, 0};
    int64_t chunk = (static_cast<int64_t>(L) + kMaxSplits - 1) / kMaxSplits;
    if (chunk < kMinChunk)
        chunk = kMinChunk;
    chunk            = (chunk + kKeyTile - 1) / kKeyTile * kKeyTile;
    int const nchunk = static_cast<int>((static_cast<int64_t>(L) + chunk - 1) / chunk);
    return {static_cast<int>(chunk), nchunk};
}

// Workspace partitioning, shared by xattn_workspace_bytes and xattn_fwd: per (batch, head, chunk, query) partial
// outputs (kDim floats) and running (max, denominator), then per (batch, chunk) sorted query ranks.
struct WorkspaceLayout {
    size_t parts;
    size_t ml_offset;    // floats
    size_t order_offset; // float2 elements after ml_offset
    size_t bytes;
};

inline WorkspaceLayout workspace_layout(int B, SplitConfig split) {
    size_t const parts = static_cast<size_t>(B) * kHeads * split.nchunk * kQueries;
    size_t const order = static_cast<size_t>(B) * split.nchunk * kOrderPitch;
    return {parts, parts * kDim, parts, parts * (kDim + 2) * sizeof(float) + order * sizeof(unsigned long long)};
}

// ---- Deterministic arithmetic -------------------------------------------------------------------------------------

constexpr float kLog2e     = 1.44269504088896341f;
constexpr float kLn2Hi     = 0.693145751953125f;        // ln 2 to 15 significant bits: n * kLn2Hi is exact for |n| <= 126
constexpr float kLn2Lo     = 1.428606765330187045e-06f; // ln 2 - kLn2Hi
constexpr float kExpCutoff = -87.0f;                    // below this, 2^n would leave the normal range; exp returns 0

// exp(x) for x <= 0 (or -infinity) from correctly rounded fp32 operations only, so the bits do not depend on the GPU:
// Cody-Waite reduction x = n ln 2 + r, n = rint(x log2 e), |r| <= ln 2 / 2 (plus rounding), then the degree-7 Taylor
// polynomial of exp(r) at 0 (coefficients 1/k!) by Horner, times 2^n built in the exponent field. Measured over every
// fp32 x in [-87, 0] against double exp: relative error <= 7.9e-8 (0.94 ulp). exp_det(0) is exactly 1. Arguments below
// -87 return 0, which is under fp32 resolution relative to the largest term of a softmax (weight 1).
__device__ __forceinline__ float exp_det(float x) {
    if (x < kExpCutoff)
        return 0.0f;
    float const n = rintf(__fmul_rn(x, kLog2e));
    float r       = __fmaf_rn(n, -kLn2Hi, x);
    r             = __fmaf_rn(n, -kLn2Lo, r);
    float p       = 1.98412698e-4f;
    p             = __fmaf_rn(p, r, 1.38888889e-3f);
    p             = __fmaf_rn(p, r, 8.33333333e-3f);
    p             = __fmaf_rn(p, r, 4.16666667e-2f);
    p             = __fmaf_rn(p, r, 1.66666667e-1f);
    p             = __fmaf_rn(p, r, 0.5f);
    p             = __fmaf_rn(p, r, 1.0f);
    p             = __fmaf_rn(p, r, 1.0f);
    return __fmul_rn(p, __int_as_float((static_cast<int>(n) + 127) << 23));
}

__device__ __forceinline__ float2 unpack_half2(uint32_t bits) {
    __half const a = __ushort_as_half(static_cast<unsigned short>(bits));
    __half const b = __ushort_as_half(static_cast<unsigned short>(bits >> 16));
    return make_float2(__half2float(a), __half2float(b));
}

__device__ __forceinline__ void convert_store8(float* dst, uint4 bits) {
    float2 const a                      = unpack_half2(bits.x);
    float2 const b                      = unpack_half2(bits.y);
    float2 const c                      = unpack_half2(bits.z);
    float2 const d                      = unpack_half2(bits.w);
    *reinterpret_cast<float4*>(dst)     = make_float4(a.x, a.y, b.x, b.y);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(c.x, c.y, d.x, d.y);
}

// ---- Kernels -------------------------------------------------------------------------------------------------------

// Sort once per (batch, fixed key chunk), shared by all heads. The sort key is
// (masked-count, original-query-index), hence decreasing kept count with stable
// query ties. It changes scheduling only, never a query's key/reduction order.
template <typename Mask>
__global__ void sort_queries(Mask const* __restrict__ mask,
                             int64_t mask_bstride, int mask_row_stride,
                             unsigned long long* __restrict__ order,
                             int L, int chunk_size, int nchunk) {
    int const chunk     = static_cast<int>(blockIdx.x) % nchunk;
    int const b         = static_cast<int>(blockIdx.x) / nchunk;
    int const tid       = threadIdx.x;
    int64_t const begin = static_cast<int64_t>(chunk) * chunk_size;
    int64_t const end   = begin + chunk_size < L ? begin + chunk_size : L;
    int const n         = static_cast<int>(end - begin);
    int masked_count    = 0;
    if (tid < kQueries) {
        Mask const* row = mask + static_cast<int64_t>(b) * mask_bstride + static_cast<int64_t>(tid) * mask_row_stride;
        if constexpr (std::is_same_v<Mask, uint32_t>) {
            int const words = (n - 1) / kKeyTile + 1;
            for (int j = 0; j < words; ++j)
                masked_count += __popc(row[begin / kKeyTile + j]);
        } else {
            row += begin;
            int j = 0;
            if ((reinterpret_cast<uintptr_t>(row) & 3u) == 0) {
                for (; j + 4 <= n; j += 4) {
                    uint32_t const word = *reinterpret_cast<uint32_t const*>(row + j);
                    masked_count += (word & 0x000000ffu) != 0;
                    masked_count += (word & 0x0000ff00u) != 0;
                    masked_count += (word & 0x00ff0000u) != 0;
                    masked_count += (word & 0xff000000u) != 0;
                }
            }
            for (; j < n; ++j)
                masked_count += row[j] != 0;
        }
    }

    unsigned long long rank = tid < kQueries
                                  ? (static_cast<unsigned long long>(masked_count) << kRankBits) | tid
                                  : ~0ull;
    __shared__ unsigned long long exchange[kThreads];
#pragma unroll
    for (int width = 2; width <= kThreads; width <<= 1) {
#pragma unroll
        for (int delta = width >> 1; delta > 0; delta >>= 1) {
            unsigned long long other;
            if (delta >= kWarpSize) {
                exchange[tid] = rank;
                __syncthreads();
                other = exchange[tid ^ delta];
                __syncthreads();
            } else {
                other = __shfl_xor_sync(kFullMask, rank, delta);
            }
            bool const keep_min = ((tid & delta) == 0) == ((tid & width) == 0);
            if (keep_min)
                rank = rank < other ? rank : other;
            else
                rank = rank > other ? rank : other;
        }
    }
    order[(static_cast<size_t>(b) * nchunk + chunk) * kOrderPitch + tid] = rank;
}

__device__ bool key_is_kept(uint8_t const* row, int64_t key) {
    return row[key] == 0;
}

__device__ bool key_is_kept(uint32_t const* row, int64_t key) {
    return ((row[key / kKeyTile] >> (key % kKeyTile)) & 1u) == 0;
}

// Four key lanes share a query: lanes [0..7], [8..15], [16..23], [24..31]
// are four key/dimension groups over the same eight queries. QK has eight
// independent score chains per thread; the output uses eight fp32 registers.
template <typename Mask>
__global__ void __launch_bounds__(kThreads) partial_attention(
    __half const* __restrict__ q,
    __half const* __restrict__ k,
    __half const* __restrict__ v,
    Mask const* __restrict__ mask,
    int64_t mask_bstride, int mask_row_stride,
    float* __restrict__ acc_ws,
    float2* __restrict__ ml_ws,
    unsigned long long const* __restrict__ order,
    int L, int chunk_size, int nchunk) {
    int const block               = static_cast<int>(blockIdx.x);
    int const qgroup              = block % kQGroups;
    int const chunk               = (block / kQGroups) % nchunk;
    int const head                = (block / kQGroups) / nchunk;
    int const b                   = head / kHeads;
    int const tid                 = threadIdx.x;
    int const lane                = tid % kWarpSize;
    int const key_lane            = lane / kWarpQueries;
    int const qslot               = qgroup * kQTile + (tid / kWarpSize) * kWarpQueries + lane % kWarpQueries;
    unsigned long long const* ord = order + (static_cast<size_t>(b) * nchunk + chunk) * kOrderPitch;
    int const qi                  = static_cast<int>(ord[qslot] & kRankMask);
    bool const active             = qslot < kQueries;
    Mask const* row               = active ? mask + static_cast<int64_t>(b) * mask_bstride + static_cast<int64_t>(qi) * mask_row_stride
                                           : nullptr;
    int64_t const begin           = static_cast<int64_t>(chunk) * chunk_size;
    int64_t const end             = begin + chunk_size < L ? begin + chunk_size : L;
    int const n                   = static_cast<int>(end - begin);

    float acc[kDimsPerLane] = {};
    float m                 = -CUDART_INF_F;
    float den               = 0.0f;

    // Count-sorted zero rows form a suffix. This branch is uniform in a CTA.
    bool const empty_group = static_cast<int>(ord[qgroup * kQTile] >> kRankBits) == n;
    if (!empty_group) {
        float qr[kDim];
#pragma unroll
        for (int d = 0; d < kDim; ++d) {
            qr[d] = active
                        ? __half2float(q[(static_cast<size_t>(head) * kQueries + qi) * kDim + d])
                        : 0.0f;
        }
        __shared__ __align__(16) float ks[kKeyTile][kKPitch];
        __shared__ __align__(16) float vs[kKeyTile][kDim];

        for (int64_t t0 = begin; t0 < end; t0 += kKeyTile) {
            __syncthreads();
            int const load_row = tid / (kDim / kLoadHalves);
            int const load_d   = tid % (kDim / kLoadHalves) * kLoadHalves;
            if (t0 + load_row < end) {
                size_t const src = (static_cast<size_t>(head) * L + t0 + load_row) * kDim + load_d;
                uint4 const kb   = *reinterpret_cast<uint4 const*>(k + src);
                convert_store8(&ks[load_row][load_d], kb);
                uint4 const vb = *reinterpret_cast<uint4 const*>(v + src);
                convert_store8(&vs[load_row][load_d], vb);
            } else {
                *reinterpret_cast<float4*>(&ks[load_row][load_d])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&ks[load_row][load_d + 4]) = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&vs[load_row][load_d])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&vs[load_row][load_d + 4]) = make_float4(0, 0, 0, 0);
            }
            __syncthreads();

            float scores[kKeysPerLane];
            bool any_kept = false;
#pragma unroll
            for (int j = 0; j < kKeysPerLane; ++j) {
                int64_t const key = t0 + j * kKeyLanes + key_lane;
                bool const keep   = active && key < end && key_is_kept(row, key);
                scores[j]         = keep ? 0.0f : -CUDART_INF_F;
                any_kept |= keep;
            }
            // All lanes in each participating warp take this branch. All
            // shuffles below use full-warp masks only on these uniform paths.
            if (__any_sync(kFullMask, any_kept)) {
#pragma unroll
                for (int d = 0; d < kDim; d += 4) {
#pragma unroll
                    for (int j = 0; j < kKeysPerLane; ++j) {
                        if (scores[j] != -CUDART_INF_F) {
                            float4 const kv = *reinterpret_cast<float4 const*>(&ks[j * kKeyLanes + key_lane][d]);
                            float s         = scores[j];
                            s               = __fmaf_rn(qr[d], kv.x, s);
                            s               = __fmaf_rn(qr[d + 1], kv.y, s);
                            s               = __fmaf_rn(qr[d + 2], kv.z, s);
                            s               = __fmaf_rn(qr[d + 3], kv.w, s);
                            scores[j]       = s;
                        }
                    }
                }
                float tile_max = -CUDART_INF_F;
#pragma unroll
                for (int j = 0; j < kKeysPerLane; ++j)
                    tile_max = fmaxf(tile_max, scores[j]);
                // Across the kKeyLanes lane groups of the query (lanes kWarpQueries apart): deltas 8, then 16.
                tile_max          = fmaxf(tile_max, __shfl_xor_sync(kFullMask, tile_max, kWarpQueries));
                tile_max          = fmaxf(tile_max, __shfl_xor_sync(kFullMask, tile_max, 2 * kWarpQueries));
                float const mnew  = fmaxf(m, tile_max);
                float const alpha = m == -CUDART_INF_F
                                        ? 0.0f
                                        : exp_det(__fadd_rn(m, -mnew));
                float tile_den    = 0.0f;
#pragma unroll
                for (int j = 0; j < kKeysPerLane; ++j) {
                    float const p = scores[j] == -CUDART_INF_F
                                        ? 0.0f
                                        : exp_det(__fadd_rn(scores[j], -mnew));
                    scores[j]     = p;
                    tile_den      = __fadd_rn(tile_den, p);
                }
                tile_den = __fadd_rn(tile_den, __shfl_xor_sync(kFullMask, tile_den, kWarpQueries));
                tile_den = __fadd_rn(tile_den, __shfl_xor_sync(kFullMask, tile_den, 2 * kWarpQueries));
                den      = __fmaf_rn(den, alpha, tile_den);
#pragma unroll
                for (int d = 0; d < kDimsPerLane; ++d)
                    acc[d] = __fmul_rn(acc[d], alpha);

#pragma unroll
                for (int j = 0; j < kKeysPerLane; ++j) {
#pragma unroll
                    for (int owner = 0; owner < kKeyLanes; ++owner) {
                        float const p = __shfl_sync(kFullMask, scores[j], lane % kWarpQueries + owner * kWarpQueries);
                        if (p != 0.0f) {
                            float4 const v0 = *reinterpret_cast<float4 const*>(&vs[j * kKeyLanes + owner][key_lane * kDimsPerLane]);
                            float4 const v1 = *reinterpret_cast<float4 const*>(&vs[j * kKeyLanes + owner][key_lane * kDimsPerLane + 4]);
                            acc[0]          = __fmaf_rn(p, v0.x, acc[0]);
                            acc[1]          = __fmaf_rn(p, v0.y, acc[1]);
                            acc[2]          = __fmaf_rn(p, v0.z, acc[2]);
                            acc[3]          = __fmaf_rn(p, v0.w, acc[3]);
                            acc[4]          = __fmaf_rn(p, v1.x, acc[4]);
                            acc[5]          = __fmaf_rn(p, v1.y, acc[5]);
                            acc[6]          = __fmaf_rn(p, v1.z, acc[6]);
                            acc[7]          = __fmaf_rn(p, v1.w, acc[7]);
                        }
                    }
                }
                m = mnew;
            }
        }
    }

    if (active) {
        size_t const part                   = (static_cast<size_t>(head) * nchunk + chunk) * kQueries + qi;
        float* dst                          = acc_ws + part * kDim + key_lane * kDimsPerLane;
        *reinterpret_cast<float4*>(dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (key_lane == 0)
            ml_ws[part] = make_float2(m, den);
    }
}

// A warp owns one query. Eight lanes split chunks, four groups split dimensions.
// Fixed chunk subsequences and fixed butterfly trees replace repeated exponent
// calculation in the original one-output-dimension-per-thread combine.
__global__ void __launch_bounds__(kThreads) combine_attention(
    float const* __restrict__ acc_ws,
    float2 const* __restrict__ ml_ws,
    __half* __restrict__ out,
    int nchunk) {
    int const block  = static_cast<int>(blockIdx.x);
    int const head   = block / kCombineBlocksPerHead;
    int const qi     = (block % kCombineBlocksPerHead) * kCombineQueries + static_cast<int>(threadIdx.x) / kWarpSize;
    int const lane   = threadIdx.x % kWarpSize;
    int const c_lane = lane % kChunkLanes;
    int const d0     = lane / kChunkLanes * kDimsPerLane;
    float mx         = -CUDART_INF_F;
    for (int c = c_lane; c < nchunk; c += kChunkLanes) {
        size_t const part = (static_cast<size_t>(head) * nchunk + c) * kQueries + qi;
        mx                = fmaxf(mx, ml_ws[part].x);
    }
#pragma unroll
    for (int delta = 1; delta < kChunkLanes; delta <<= 1) // deltas 1, 2, 4
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, delta));

    float num[kDimsPerLane] = {};
    float den               = 0.0f;
    if (mx != -CUDART_INF_F) {
        for (int c = c_lane; c < nchunk; c += kChunkLanes) {
            size_t const part = (static_cast<size_t>(head) * nchunk + c) * kQueries + qi;
            float2 const ml   = ml_ws[part];
            if (ml.x != -CUDART_INF_F) {
                float const w   = exp_det(__fadd_rn(ml.x, -mx));
                float4 const a0 = *reinterpret_cast<float4 const*>(acc_ws + part * kDim + d0);
                float4 const a1 = *reinterpret_cast<float4 const*>(acc_ws + part * kDim + d0 + 4);
                den             = __fmaf_rn(ml.y, w, den);
                num[0]          = __fmaf_rn(a0.x, w, num[0]);
                num[1]          = __fmaf_rn(a0.y, w, num[1]);
                num[2]          = __fmaf_rn(a0.z, w, num[2]);
                num[3]          = __fmaf_rn(a0.w, w, num[3]);
                num[4]          = __fmaf_rn(a1.x, w, num[4]);
                num[5]          = __fmaf_rn(a1.y, w, num[5]);
                num[6]          = __fmaf_rn(a1.z, w, num[6]);
                num[7]          = __fmaf_rn(a1.w, w, num[7]);
            }
        }
    }
#pragma unroll
    for (int delta = 1; delta < kChunkLanes; delta <<= 1) {
        den = __fadd_rn(den, __shfl_xor_sync(kFullMask, den, delta));
#pragma unroll
        for (int d = 0; d < kDimsPerLane; ++d)
            num[d] = __fadd_rn(num[d], __shfl_xor_sync(kFullMask, num[d], delta));
    }
    if (c_lane == 0) {
        float const inv  = den > 0.0f ? __frcp_rn(den) : 0.0f;
        size_t const dst = (static_cast<size_t>(head) * kQueries + qi) * kDim + d0;
#pragma unroll
        for (int d = 0; d < kDimsPerLane; ++d)
            out[dst + d] = __float2half_rn(__fmul_rn(num[d], inv));
    }
}

template <typename Mask>
int launch_attention(cudaStream_t stream, __half const* q, __half const* k, __half const* v, Mask const* mask,
                     int64_t mask_bstride, int mask_row_stride,
                     __half* out, void* ws, int B, int L) {
    if (B <= 0)
        return 0;
    SplitConfig const split         = split_config(L);
    WorkspaceLayout const layout    = workspace_layout(B, split);
    float* const acc_ws             = static_cast<float*>(ws);
    float2* const ml_ws             = reinterpret_cast<float2*>(acc_ws + layout.ml_offset);
    unsigned long long* const order = reinterpret_cast<unsigned long long*>(ml_ws + layout.order_offset);
    if (split.nchunk > 0) {
        sort_queries<<<static_cast<unsigned>(B) * split.nchunk, kThreads, 0, stream>>>(
            mask, mask_bstride, mask_row_stride, order, L, split.chunk_size, split.nchunk);
        partial_attention<<<static_cast<unsigned>(B) * kHeads * split.nchunk * kQGroups,
                            kThreads, 0, stream>>>(
            q, k, v, mask, mask_bstride, mask_row_stride, acc_ws, ml_ws, order,
            L, split.chunk_size, split.nchunk);
    }
    combine_attention<<<static_cast<unsigned>(B) * kHeads * kCombineBlocksPerHead, kThreads, 0, stream>>>(
        acc_ws, ml_ws, out, split.nchunk);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

} // namespace

size_t xattn_workspace_bytes(int B, int L) {
    if (B <= 0)
        return 0;
    return workspace_layout(B, split_config(L)).bytes;
}

int xattn_fwd(cudaStream_t stream, __half const* q, __half const* k, __half const* v, uint8_t const* mask,
              int64_t mask_bstride, __half* out, void* ws, int B, int L) {
    return launch_attention(stream, q, k, v, mask, mask_bstride, L, out, ws, B, L);
}

int xattn_fwd_packed(cudaStream_t stream, __half const* q, __half const* k, __half const* v, uint32_t const* mask,
                     __half* out, void* ws, int B, int L) {
    int const words = L > 0 ? (L - 1) / kKeyTile + 1 : 0;
    return launch_attention(stream, q, k, v, mask, static_cast<int64_t>(kQueries) * words, words, out, ws, B, L);
}
