// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Attention mask of a Mask2Former decoder layer, E [B,Q,C] and F [B,C,Hf,Wf] fp16 -> M [B,Q,Ho*Wo] fp16 (1 = masked).
// F is pooled to Ho x Wo with a half-pixel bilinear resize in fp32 (taps and weights with __fmul_rn / __fadd_rn), then
// each logit is one __fmaf_rn chain over c ascending from 0. A logit < 0 is masked (NaN and +-0 are not); a row whose
// every position is masked is cleared to 0. Every output element is written.
//
// Deterministic by construction, on any GPU: fixed operation order, IEEE correctly rounded fp32 operations, no tensor
// cores, no atomics on values (rows flag unmasked positions with atomicOr). Build with --fmad=false and without --use_fast_math. A block covers 64 output pixels and
// a group of queries; per chunk of 32 channels it stages the pooled features and the embeddings in shared memory, and
// each thread accumulates a 4-pixel x QT-query tile.
#include "apps/av/aux_gen/mask2former/attn_mask.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "apps/av/aux_gen/mask2former/device_utils.cuh"

namespace {
constexpr int CB = 32, PT = 64, TPB = 128, PXT = 4, NPG = PT / PXT; // 16 pixel groups
constexpr int kWordBits      = 32;
constexpr int kGroupsPerWord = kWordBits / PXT;
static_assert(PT % kWordBits == 0);
constexpr int NQG = TPB / NPG; // 8 query groups

// Largest Ho * Wo: every pixel index of the last block, p0 + PT - 1, stays representable.
constexpr int64_t kMaxPixels = std::numeric_limits<int>::max() - (PT - 1);

// Queries per thread (QT) by pixel-block count: a block covers QT * NQG queries, so fewer pixel blocks get a smaller
// QT and more query blocks to keep the GPU full. At batch 1 and Q = 100 the attention resolutions 148x296, 74x148 and
// 37x74 give 685, 172 and 43 pixel blocks: QT 13 (1 query block), 7 (2) and 4 (4), the fastest variants measured on
// an Ampere GPU at those resolutions.
constexpr int64_t kManyPixelBlocks = 600, kSomePixelBlocks = 150;
constexpr int kQtMany = 13, kQtSome = 7, kQtFew = 4;

// Up to this width, the FP32 half-pixel coordinate for a 2x shrink is exactly 2*x + 0.5.
constexpr int kMaxExactPackedWidth = 1 << 23;

// Half-pixel bilinear taps; scale = in / out, rounded to fp32 once per launch.
__device__ __forceinline__ void taps(int o, int in, float scale, int& i0, int& i1, float& w0, float& w1) {
    float s = __fsub_rn(__fmul_rn(__fadd_rn((float)o, 0.5f), scale), 0.5f);
    s       = fmaxf(s, 0.0f);
    i0      = (int)s;
    if (i0 > in - 1)
        i0 = in - 1;
    i1 = min(i0 + 1, in - 1);
    w1 = __fsub_rn(s, (float)i0);
    w0 = __fsub_rn(1.0f, w1);
}

template <int QT, typename Mask, bool PackedTaps = false>
__global__ void __launch_bounds__(TPB)
    mask_kernel(__half const* __restrict__ E, __half const* __restrict__ F, Mask* __restrict__ M,
                unsigned* __restrict__ any_unmasked, int Q, int C, int Hf, int Wf, int Ho, int Wo, float scale_y,
                float scale_x) {
    constexpr int QP = QT * NQG;
    __shared__ __align__(16) float sP[CB][PT];
    __shared__ __align__(16) float sE[CB][QP];
    int const L = Ho * Wo, b = blockIdx.y, p0 = blockIdx.x * PT, tid = threadIdx.x, qb = blockIdx.z * QP;
    size_t const HW = (size_t)Hf * Wf;
    __half const* f = F + (size_t)b * C * HW;
    __half const* e = E + ((size_t)b * Q + qb) * C;
    // Two thread mappings over the block's PT pixels x QP queries:
    //  staging: thread tid pools pixel slot pixel_slot = tid % PT (output pixel output_pixel = p0 + pixel_slot) for
    //           channels cs0 + 2k of each chunk, cs0 = tid / PT, into sP[channel][pixel_slot];
    //  compute: thread tid accumulates output pixels p0 + PXT * pg + i (pixel group pg = tid % NPG) for queries
    //           qb + QT * qg + j (query group qg = tid / NPG).
    int const pixel_slot = tid % PT, cs0 = tid / PT;
    int const output_pixel = p0 + pixel_slot;
    bool const svalid      = output_pixel < L;
    int o00 = 0, o01 = 0, o10 = 0, o11 = 0;
    float wx0 = 0, wx1 = 0, wy0 = 0, wy1 = 0;
    if (svalid) {
        int y0, y1, x0, x1;
        taps(output_pixel / Wo, Hf, scale_y, y0, y1, wy0, wy1);
        taps(output_pixel % Wo, Wf, scale_x, x0, x1, wx0, wx1);
        o00 = y0 * Wf + x0;
        o01 = y0 * Wf + x1;
        o10 = y1 * Wf + x0;
        o11 = y1 * Wf + x1;
    }
    int const pg = tid % NPG, qg = tid / NPG;
    float acc[QT][PXT];
#pragma unroll
    for (int j = 0; j < QT; ++j)
#pragma unroll
        for (int i = 0; i < PXT; ++i)
            acc[j][i] = 0.0f;
    for (int c0 = 0; c0 < C; c0 += CB) {
        float v[CB / 2][4];
        __half2 pairs[CB / 2][2];
#pragma unroll
        for (int k = 0; k < CB / 2; ++k) {
            int const c      = c0 + cs0 + 2 * k;
            bool const ok    = svalid && c < C;
            __half const* fc = f + (size_t)c * HW;
            if constexpr (PackedTaps) {
                __half2 const zero = __float2half2_rn(0.0f);
                pairs[k][0]        = ok ? load_tap_pair(reinterpret_cast<__half2 const*>(fc + o00)) : zero;
                pairs[k][1]        = ok ? load_tap_pair(reinterpret_cast<__half2 const*>(fc + o10)) : zero;
            } else {
                v[k][0] = ok ? __half2float(__ldg(fc + o00)) : 0.0f;
                v[k][1] = ok ? __half2float(__ldg(fc + o01)) : 0.0f;
                v[k][2] = ok ? __half2float(__ldg(fc + o10)) : 0.0f;
                v[k][3] = ok ? __half2float(__ldg(fc + o11)) : 0.0f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < CB / 2; ++k) {
            // Keep both pairs packed across the barrier to shorten FP32 register lifetimes.
            float2 const top_taps       = PackedTaps ? __half22float2(pairs[k][0]) : make_float2(v[k][0], v[k][1]);
            float2 const bot_taps       = PackedTaps ? __half22float2(pairs[k][1]) : make_float2(v[k][2], v[k][3]);
            float top                   = __fadd_rn(__fmul_rn(wx0, top_taps.x), __fmul_rn(wx1, top_taps.y));
            float bot                   = __fadd_rn(__fmul_rn(wx0, bot_taps.x), __fmul_rn(wx1, bot_taps.y));
            sP[cs0 + 2 * k][pixel_slot] = __fadd_rn(__fmul_rn(wy0, top), __fmul_rn(wy1, bot));
        }
        for (int t = tid; t < CB * QP; t += TPB) {
            int const q = t / CB, c = t % CB;
            sE[c][q] = (qb + q < Q && c0 + c < C) ? __half2float(e[(size_t)q * C + c0 + c]) : 0.0f;
        }
        __syncthreads();
        int const cend = min(CB, C - c0);
        for (int c = 0; c < cend; ++c) {
            float4 const pv = *reinterpret_cast<float4 const*>(&sP[c][pg * PXT]);
#pragma unroll
            for (int j = 0; j < QT; ++j) {
                float const ev = sE[c][qg * QT + j];
                acc[j][0]      = __fmaf_rn(ev, pv.x, acc[j][0]);
                acc[j][1]      = __fmaf_rn(ev, pv.y, acc[j][1]);
                acc[j][2]      = __fmaf_rn(ev, pv.z, acc[j][2]);
                acc[j][3]      = __fmaf_rn(ev, pv.w, acc[j][3]);
            }
        }
    }
    // The NPG threads of a query group share a half warp: one atomicOr per half warp and query sets the row flag.
#pragma unroll
    for (int j = 0; j < QT; ++j) {
        int const q = qb + qg * QT + j;
        if constexpr (std::is_same_v<Mask, uint32_t>) {
            // Eight neighboring lanes own one packed word. All lanes execute the shuffles,
            // including the query and pixel tails, so every stored word has a single writer.
            int const key = p0 + pg * PXT;
            uint32_t bits = 0;
#pragma unroll
            for (int i = 0; i < PXT; ++i) {
                bits |= uint32_t{key + i < L && acc[j][i] < 0.0f} << ((key % kWordBits) + i);
            }
#pragma unroll
            for (int delta = kGroupsPerWord / 2; delta > 0; delta /= 2) {
                bits |= __shfl_down_sync(0xffffffffu, bits, delta, kGroupsPerWord);
            }
            if (q < Q && key < L && pg % kGroupsPerWord == 0) {
                size_t const row_words                                            = (L - 1) / kWordBits + 1;
                M[(static_cast<size_t>(b) * Q + q) * row_words + key / kWordBits] = bits;
            }
        } else {
            bool anyu = false;
            if (q < Q) {
#pragma unroll
                for (int i = 0; i < PXT; ++i) {
                    int const p = p0 + pg * PXT + i;
                    if (p < L) {
                        bool const m                   = acc[j][i] < 0.0f;
                        M[((size_t)b * Q + q) * L + p] = m ? __float2half(1.0f) : __float2half(0.0f);
                        anyu |= !m;
                    }
                }
            }
            unsigned const half_warp = (__ballot_sync(0xffffffffu, anyu) >> (tid & 16)) & 0xffffu;
            if (pg == 0 && half_warp != 0)
                atomicOr(&any_unmasked[b * Q + q], 1u);
        }
    }
}

__global__ void clear_masked_rows(__half* __restrict__ M, unsigned const* __restrict__ any_unmasked, int L) {
    int const row = blockIdx.y;
    if (any_unmasked[row])
        return;
    for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < L; i += int64_t{gridDim.x} * blockDim.x)
        M[(size_t)row * L + i] = __float2half(0.0f);
}
// One block inspects a row, treating padding as masked without storing those bits.
__global__ void clear_packed_rows(uint32_t* mask, int keys) {
    int const words   = (keys - 1) / kWordBits + 1;
    int const tail    = keys % kWordBits;
    uint32_t* row     = mask + static_cast<size_t>(blockIdx.x) * words;
    bool fully_masked = true;
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        uint32_t const expected = i == words - 1 && tail != 0 ? (uint32_t{1} << tail) - 1 : ~uint32_t{0};
        fully_masked &= row[i] == expected;
    }
    if (__syncthreads_and(fully_masked)) {
        for (int i = threadIdx.x; i < words; i += blockDim.x)
            row[i] = 0;
    }
}

template <typename Mask>
int compute_mask(cudaStream_t st, __half const* E, __half const* F, Mask* M, unsigned* any_unmasked, int B, int Q,
                 int C, int Hf, int Wf, int Ho, int Wo) {
    if (B <= 0 || Q <= 0)
        return 0;
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    if (C < 1 || Hf < 1 || Wf < 1 || Ho < 1 || Wo < 1 || int64_t{Hf} * Wf > kIntMax || int64_t{Ho} * Wo > kMaxPixels ||
        int64_t{B} * Q > 65535)
        return 1;
    int const L = Ho * Wo;
    if constexpr (std::is_same_v<Mask, __half>) {
        if (cudaMemsetAsync(any_unmasked, 0, attn_mask_workspace_bytes(B, Q), st) != cudaSuccess)
            return 1;
    }
    int64_t const nb     = (int64_t{L} + PT - 1) / PT;
    int64_t const blocks = nb * B;
    struct Variant {
        decltype(&mask_kernel<kQtFew, Mask>) kernel;
        int qt;
    };
    // Exact 2x horizontal shrink aligns each adjacent pair and keeps each row at an even half offset.
    bool const packed_taps = int64_t{Wo} * 2 == Wf && Wf <= kMaxExactPackedWidth &&
                             reinterpret_cast<uintptr_t>(F) % alignof(__half2) == 0;
    auto const many     = packed_taps ? mask_kernel<kQtMany, Mask, true> : mask_kernel<kQtMany, Mask>;
    Variant const v     = blocks >= kManyPixelBlocks   ? Variant{many, kQtMany}
                          : blocks >= kSomePixelBlocks ? Variant{mask_kernel<kQtSome, Mask>, kQtSome}
                                                       : Variant{mask_kernel<kQtFew, Mask>, kQtFew};
    int const qp        = v.qt * NQG;
    float const scale_y = static_cast<float>(Hf) / static_cast<float>(Ho);
    float const scale_x = static_cast<float>(Wf) / static_cast<float>(Wo);
    v.kernel<<<dim3(static_cast<unsigned>(nb), B, (Q + qp - 1) / qp), TPB, 0, st>>>(E, F, M, any_unmasked, Q, C, Hf,
                                                                                    Wf, Ho, Wo, scale_y, scale_x);
    if (cudaGetLastError() != cudaSuccess)
        return 1;
    if constexpr (std::is_same_v<Mask, uint32_t>) {
        clear_packed_rows<<<B * Q, 256, 0, st>>>(M, L);
    } else {
        clear_masked_rows<<<dim3(8, B * Q), 256, 0, st>>>(M, any_unmasked, L);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

} // namespace

size_t attn_mask_workspace_bytes(int B, int Q) {
    return B > 0 && Q > 0 ? static_cast<size_t>(B) * Q * sizeof(unsigned) : 0;
}

int attn_mask_fwd(cudaStream_t st, __half const* E, __half const* F, __half* M, void* ws, int B, int Q, int C, int Hf,
                  int Wf, int Ho, int Wo) {
    return compute_mask(st, E, F, M, static_cast<unsigned*>(ws), B, Q, C, Hf, Wf, Ho, Wo);
}

int attn_mask_fwd_packed(cudaStream_t st, __half const* E, __half const* F, uint32_t* M, int B, int Q, int C, int Hf,
                         int Wf, int Ho, int Wo) {
    return compute_mask(st, E, F, M, nullptr, B, Q, C, Hf, Wf, Ho, Wo);
}
