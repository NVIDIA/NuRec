// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Mask2Former head tail: out[b,c,y,x] = sum_q cls[b,q,c] * sigmoid(bilinear(mask_pred[b,q])(y,x)).
// mask_pred [B,100,Hm,Wm] f16, cls [B,100,20] f16, out [B,20,Ho,Wo] f32. Bilinear = half-pixel source coordinates
// (src = (dst + 0.5) * in / out - 0.5, clamped at 0, last tap clamped to in - 1), no antialias.
//
// Deterministic on any GPU: queries summed in ascending order with explicit __fmaf_rn into fp32, only IEEE
// correctly rounded fp32 operations, exact fp16->fp32 conversions and exact bit operations (fp16 max/compare is used
// only to decide which queries are skipped), no tensor cores, no atomics, no workspace, one code path.
// Build with --fmad=false and without --use_fast_math.
//
// Sigmoid (identical in both kernels), fp32 FMA/add only: e = exp_det(-|v|) = 2^n p(r) with a = max(-|v|, -17),
// n = rint(a log2e), r = a - n ln2 and p a cubic with p(0) == 1 (the 2^n scaling is an exact exponent add);
// s = v >= 0 ? 1/(1+e) : e/(1+e) evaluated as (2048 + 1/2 + sign(v) h) - 2048 with h = 1/(1+e) - 1/2 = 1/2 + e q(e),
// q a minimax quartic for -1/(1+e) with q(1) == -1/2 exactly, so sigmoid(+-0) == 0.5 exactly. The add to 2048.5
// rounds s to a multiple of 2^-12 (max abs error of s 1.9e-4, below fp16 rounding of s near 1), so s == 0 exactly for
// v < -9.0083 (checked for every fp32 input). sign(v) h is applied by OR-ing v's sign bit into h (h >= 0).
// Skipped work is bit-identical: a query whose four taps are all <= kSkip = -9.015625 contributes exactly +0 to
// every class (the weights are finite; all-finite weights are checked per block before skipping).

#include "apps/av/aux_gen/mask2former/head_tail.h"

#include "apps/av/aux_gen/mask2former/device_utils.cuh"

#include <cuda_pipeline.h>

#include <cstdio>

namespace {
constexpr int kQ         = 100;
constexpr int kC         = 20;
constexpr int kNT        = 256; // threads per block of the general kernel
constexpr int kPT        = 128; // threads per block of the production kernel
constexpr int kTW        = 128; // output columns per tile (production kernel): one per thread
constexpr int kWarps     = kPT / 32;
constexpr int kTileSrc   = kTW * 37 / 128; // source columns per tile
constexpr int kPanelCols = 48;             // staged halves per source row: the 39 needed + 8-alignment slack
static_assert(kTW == kPT && kTW == 128, "panel geometry assumes 128-column tiles, one column per thread");
constexpr int kRowChunks  = kPanelCols / 8;         // 16B chunks per staged row
constexpr int kRowBytes   = 2 * kPanelCols;         // bytes per staged row
constexpr int kBlockBytes = 2 * kRowBytes + 4 * kC; // per query: two fp16 rows, then 20 fp32 class weights

constexpr float kL2E    = 1.44269504088896341f;
constexpr float kNegLn2 = -0.693147180559945309f;
constexpr float kRound  = 12582912.0f; // 1.5 * 2^23: rint by addition, n in the low mantissa bits
constexpr float kGrid   = 2048.0f;     // ulp(2048) = 2^-12: the sigmoid grid
constexpr float kSkip   = -9.015625f;  // every v <= kSkip (+ interpolation rounding) has s == 0 exactly

// Sigmoid of one value (fp32 FMA/add only; see the header).
__device__ __forceinline__ float sigmoid_det(float v) {
    float const a = fmaxf(-fabsf(v), -17.0f);
    float const t = __fmaf_rn(a, kL2E, kRound);
    float const n = __fadd_rn(t, -kRound);
    float const r = __fmaf_rn(n, kNegLn2, a); // |r| <= ln2/2
    float p       = __fmaf_rn(0.16517745f, r, 0.504127979f);
    p             = __fmaf_rn(p, r, 1.00019574f);
    p             = __fmaf_rn(p, r, 1.0f);
    // e = p * 2^n: t's bits are 0x4B400000 + n and 0x4B400000 << 23 == 0 (mod 2^32); p in [0.7,1.42], n >= -25.
    float const e = __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
    // q ~= -1/(1+e) on [0,1] (minimax for e*q), q(1) == -0.5 exactly.
    float q       = __fmaf_rn(-0.111872248f, e, 0.438592315f);
    q             = __fmaf_rn(q, e, -0.791076541f);
    q             = __fmaf_rn(q, e, 0.961997509f);
    q             = __fmaf_rn(q, e, -0.997641027f);
    float const h = __fmaf_rn(e, q, 0.5f); // 1/(1+e) - 1/2 >= 0, h(1) == 0
    // sign(v) * h as a sign-bit OR (h >= +0 for every reachable e); the add to kGrid + 1/2 rounds s to a multiple
    // of 2^-12, the subtraction is exact.
    float const sh = copysign_nonnegative(h, v);
    return __fadd_rn(__fadd_rn(kGrid + 0.5f, sh), -kGrid);
}

// --------------------------------------------------------------------------------------------------------
// Production kernel: exact 37/128 resize in both dimensions, Wm % 8 == 0. One block per (source cell row y0,
// kTW = 128 output columns, batch), three blocks per SM. Every thread owns one output column and sums all queries
// over the 3-5 output rows whose vertical taps are (y0, y0+1) (x interpolation shared by those rows); the query loop
// loads the next query's class weights one iteration ahead. All 100 queries' two source rows are staged in shared
// memory. Each warp lists, in ascending order, the queries with any tap > kSkip in its footprint (the others
// contribute exact zeros).
struct ProdSmem {
    unsigned char blocks[kQ][kBlockBytes]; // per query: top row, bottom row (fp16), class weights (fp32)
    unsigned qlist[kWarps][kQ + 2];        // per warp: shared address of each active query's block, ascending,
                                           // padded with the last entry
};

// Cell row handled by block row j: two interleaved fronts, top-down (even j) and bottom-up (odd j), so blocks that
// run concurrently mix image regions of different query density (better overlap of class FMAs with output stores)
// while each front still reuses the previous cell row's source row from L2. Only the schedule changes: every output
// element's arithmetic is the same for any block order.
__device__ __forceinline__ int cell_row(int j, int Hm) {
    return (j & 1) ? Hm - 1 - (j >> 1) : (j >> 1);
}

// First output row whose lower vertical tap is source row r (1 <= r <= Hm-1) for the 37/128 ratio.
__device__ __forceinline__ int row_begin(int r) {
    return (256 * r + 164) / 74;
}

// Sigmoids of one query for this thread's rows (horizontal interpolation shared by the rows).
template <int NR>
__device__ __forceinline__ void query_sig(unsigned taps, float wx, float const (&wy)[4], float (&s)[NR]) {
    __half const* const p = reinterpret_cast<__half const*>(__cvta_shared_to_generic(taps));
    float const a         = __half2float(p[0]);
    float const bb        = __half2float(p[1]);
    float const c         = __half2float(p[kPanelCols]);
    float const d         = __half2float(p[kPanelCols + 1]);
    float const top       = __fmaf_rn(wx, __fadd_rn(bb, -a), a);
    float const bot       = __fmaf_rn(wx, __fadd_rn(d, -c), c);
    float const dy        = __fadd_rn(bot, -top);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        s[r] = sigmoid_det(__fmaf_rn(wy[r], dy, top));
    }
}

template <int NR>
__device__ __forceinline__ void prod_rows(ProdSmem& sm, float* __restrict__ out, int Hm, int Ho, int Wo, int px0,
                                          float wx, float const (&wy)[4], int warp, int n) {
    float acc[NR][kC];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
        for (int c = 0; c < kC; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    // This thread's tap offset inside a query block (the right tap is the next staged column), and its warp's
    // list of query-block shared addresses.
    unsigned const off        = static_cast<unsigned>(2 * px0);
    unsigned const* const lst = sm.qlist[warp];

    if (n > 0) {
        // Software pipeline: the sigmoids of the next listed query are computed while the class sums of the
        // current one are accumulated; every output still sums its queries in ascending order. The class weights of
        // the next query and the list entry after it are loaded one iteration ahead too (more independent work per
        // warp: the loop runs with only 12 warps per SM). The list is padded with two repeats of its last entry, so
        // every look-ahead read is in bounds.
        float s[NR];
        query_sig<NR>(lst[0] + off, wx, wy, s);
        float4 w[kC / 4];
        {
            float4 const* const w4 = reinterpret_cast<float4 const*>(__cvta_shared_to_generic(lst[0] + 2 * kRowBytes));
#pragma unroll
            for (int g = 0; g < kC / 4; ++g) {
                w[g] = w4[g];
            }
        }
        unsigned nxt = lst[1];
#pragma unroll 1
        for (int i = 0; i < n; ++i) {
            unsigned const nxt2 = lst[i + 2];
            float sn[NR];
            query_sig<NR>(nxt + off, wx, wy, sn);
            float4 wn[kC / 4];
            float4 const* const w4 = reinterpret_cast<float4 const*>(__cvta_shared_to_generic(nxt + 2 * kRowBytes));
#pragma unroll
            for (int g = 0; g < kC / 4; ++g) {
                wn[g] = w4[g];
            }
#pragma unroll
            for (int g = 0; g < kC / 4; ++g) {
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    acc[r][4 * g + 0] = __fmaf_rn(w[g].x, s[r], acc[r][4 * g + 0]);
                    acc[r][4 * g + 1] = __fmaf_rn(w[g].y, s[r], acc[r][4 * g + 1]);
                    acc[r][4 * g + 2] = __fmaf_rn(w[g].z, s[r], acc[r][4 * g + 2]);
                    acc[r][4 * g + 3] = __fmaf_rn(w[g].w, s[r], acc[r][4 * g + 3]);
                }
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                s[r] = sn[r];
            }
#pragma unroll
            for (int g = 0; g < kC / 4; ++g) {
                w[g] = wn[g];
            }
            nxt = nxt2;
        }
    }

    // Output addressing is re-derived from fresh special-register reads after the loop, so none of it stays live
    // (in registers) across the query loop.
    unsigned tid_r, tile_r, y0_r, b_r;
    asm volatile("mov.u32 %0, %%tid.x;"
                 : "=r"(tid_r));
    asm volatile("mov.u32 %0, %%ctaid.x;"
                 : "=r"(tile_r));
    asm volatile("mov.u32 %0, %%ctaid.y;"
                 : "=r"(y0_r));
    asm volatile("mov.u32 %0, %%ctaid.z;"
                 : "=r"(b_r));
    int const y0 = cell_row(static_cast<int>(y0_r), Hm);
    // Output rows of this cell row and the accumulator row each one takes (edge rows whose clamped source coordinate
    // equals another row's get identical values).
    int ys0, nout;
    if (y0 == 0) {
        ys0  = 0;
        nout = 5; // rows 0,1 <- acc row 0, rows 2,3,4 <- acc rows 1,2,3
    } else if (y0 == Hm - 1) {
        ys0  = row_begin(y0);
        nout = Ho - ys0; // every row <- acc row 0
    } else {
        ys0  = row_begin(y0);
        nout = row_begin(y0 + 1) - ys0;
    }

    // Epilogue through shared memory (the query blocks are free once every warp has left its loop) in two rounds of
    // up to kCR = 12 classes (12, then 8): every thread stores its sums of the round, then warp w writes classes
    // c0 + w, c0 + w + 4, ... of the round, each 128-column row segment as one 512 B streaming store.
    constexpr int kCR = 12;
    static_assert(kCR * 4 * kTW * 4 <= kQ * kBlockBytes && kCR % kWarps == 0, "epilogue round fits in the query blocks");
    __syncthreads();
    float* const st = reinterpret_cast<float*>(&sm.blocks[0][0]);
    int const col   = static_cast<int>(tid_r);
    int const ln    = static_cast<int>(tid_r) & 31;
    int const wq    = static_cast<int>(tid_r) >> 5;
    // Output offsets fit in int: B * 20 * Ho * Wo < 2^31.
    int const plane = Ho * Wo;
    float* const ob = out + (static_cast<int>(b_r) * kC * plane + static_cast<int>(tile_r) * kTW + 4 * ln);
#pragma unroll
    for (int c0 = 0; c0 < kC; c0 += kCR) {
#pragma unroll
        for (int k = 0; k < kCR; ++k) {
            if (c0 + k < kC) {
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    st[(4 * k + r) * kTW + col] = acc[r][c0 + k];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < kCR / kWarps; ++m) {
            int const k = wq + kWarps * m;
            if (c0 + k < kC) {
                float const* const s0 = st + k * (4 * kTW) + 4 * ln;
                float* o              = ob + ((c0 + k) * plane + ys0 * Wo);
                for (int j = 0; j < nout; ++j, o += Wo) {
                    int const ar = y0 == 0 ? (j == 0 ? 0 : j - 1) : (y0 == Hm - 1 ? 0 : j);
                    __stcs(reinterpret_cast<float4*>(o), *reinterpret_cast<float4 const*>(s0 + ar * kTW));
                }
            }
        }
        if (c0 + kCR < kC) {
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(kPT, 3) prod_kernel(__half const* __restrict__ mask, __half const* __restrict__ cls,
                                                      float* __restrict__ out, int Hm, int Wm, int Ho, int Wo) {
    __shared__ __align__(16) ProdSmem sm;
    int const tid  = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const b    = blockIdx.z;
    int const y0   = cell_row(static_cast<int>(blockIdx.y), Hm);
    int const y1   = min(y0 + 1, Hm - 1);
    int const tile = blockIdx.x;
    // Needed source columns of this tile: [kTileSrc*tile - 1, kTileSrc*(tile+1)] (clamped); 8-aligned start.
    int const panel_x = max(kTileSrc * tile - 1, 0) & ~7;

    // Class weights (100 queries x 5 groups of 4 halves): issue the global loads first so their latency overlaps
    // the panel copies.
    constexpr int kCW     = (kQ * kC / 4 + kPT - 1) / kPT; // class-weight loads per thread
    uint2 const* const cb = reinterpret_cast<uint2 const*>(cls + static_cast<size_t>(b) * kQ * kC);
    uint2 cv[kCW];
#pragma unroll
    for (int k = 0; k < kCW; ++k) {
        int const i = tid + k * kPT;
        cv[k]       = i < kQ * kC / 4 ? __ldg(cb + i) : make_uint2(0u, 0u);
    }

    // Stage both source rows of all queries with aligned 16B copies (the L2 fetches 256 B around each source, so DRAM
    // serves the mask in larger pieces), one writer per destination: thread t < 2 * kQStep * kRowChunks owns chunk
    // t % kRowChunks of query-row t / kRowChunks + 2 * kQStep * k (query step kQStep, so the row parity and the source
    // column stay fixed). Offsets fit in int: B * 100 * Hm * Wm < 2^31.
    constexpr int kQStep = kPT / 128 * 10;
    static_assert(2 * kQStep * kRowChunks <= kPT && kQ % kQStep == 0, "staging thread layout");
    int const plane_in = Hm * Wm;
    __half const* mb   = mask + static_cast<size_t>(b) * kQ * plane_in;
    if (tid < 2 * kQStep * kRowChunks) {
        int const chunk = tid % kRowChunks;
        int const qr0   = tid / kRowChunks;
        int const sx    = panel_x + chunk * 8;
        int q           = qr0 >> 1;
        unsigned dst    = static_cast<unsigned>(__cvta_generic_to_shared(&sm.blocks[q][(qr0 & 1) * kRowBytes + chunk * 16]));
        if (sx + 8 <= Wm) {
            __half const* src = mb + (q * plane_in + ((qr0 & 1) ? y1 : y0) * Wm + sx);
            size_t const step = static_cast<size_t>(kQStep) * plane_in;
#pragma unroll 1
            for (; q < kQ; q += kQStep) {
                copy_async_16b_l2_256b(dst, src);
                dst += kQStep * kBlockBytes;
                src += step;
            }
        } else {
            // Past the row end: zero padding. It is only ever read as the right tap of column Wm-1, whose
            // weight is forced to 0 below, which reproduces the clamped tap exactly.
#pragma unroll 1
            for (; q < kQ; q += kQStep) {
                *reinterpret_cast<uint4*>(__cvta_shared_to_generic(dst)) = make_uint4(0u, 0u, 0u, 0u);
                dst += kQStep * kBlockBytes;
            }
        }
    }
    __pipeline_commit();

    // Class weights to fp32, stored after each query's rows; flag any non-finite weight (then nothing is skipped).
    bool nonfinite = false;
#pragma unroll
    for (int k = 0; k < kCW; ++k) {
        int const i = tid + k * kPT;
        if (i >= kQ * kC / 4) {
            continue;
        }
        uint2 const raw                                                   = cv[k];
        int const q                                                       = i / (kC / 4);
        int const g                                                       = i - q * (kC / 4);
        float2 const lo                                                   = __half22float2(*reinterpret_cast<__half2 const*>(&raw.x));
        float2 const hi                                                   = __half22float2(*reinterpret_cast<__half2 const*>(&raw.y));
        *reinterpret_cast<float4*>(&sm.blocks[q][2 * kRowBytes + 16 * g]) = make_float4(lo.x, lo.y, hi.x, hi.y);
        nonfinite |= ((raw.x & 0x7c00u) == 0x7c00u) || ((raw.x & 0x7c000000u) == 0x7c000000u) || ((raw.y & 0x7c00u) == 0x7c00u) || ((raw.y & 0x7c000000u) == 0x7c000000u);
    }
    __pipeline_wait_prior(0);
    bool const any_nonfinite = __syncthreads_or(nonfinite) != 0;

    // This warp's ascending list of active queries (shared address of each query block), built from its own
    // footprint only: the staged half2 words [wa, wa + nw) that hold its taps, nw <= 6. Lane l tests query 32 p + l.
    // No block barrier is needed: each warp reads only staged data.
    int const cw = warp; // column group of this warp
    int n        = 0;
    {
        int const xa        = tile * kTW + cw * 32;
        int const xb        = xa + 31;
        int const na        = (2 * xa + 1) * 37 - 128;
        int const nb        = (2 * xb + 1) * 37 - 128;
        int const ta        = na < 0 ? 0 : (na >> 8);
        int const tb        = min((nb >> 8) + 1, Wm - 1); // the zero padding past the row end is never a real tap
        int const wa        = (ta - panel_x) >> 1;
        int const nw        = ((tb - panel_x) >> 1) - wa + 1;
        __half2 const tz    = __float2half2_rn(kSkip);
        unsigned const base = static_cast<unsigned>(__cvta_generic_to_shared(&sm.blocks[0][0]));
        unsigned const lt   = (1u << lane) - 1u;
#pragma unroll 1
        for (int p = 0; p < (kQ + 31) / 32; ++p) {
            int const q = 32 * p + lane;
            bool act    = false;
            if (q < kQ) {
                __half2 const* top = reinterpret_cast<__half2 const*>(&sm.blocks[q][0]) + wa;
                __half2 const* bot = reinterpret_cast<__half2 const*>(&sm.blocks[q][kRowBytes]) + wa;
                __half2 mx         = __hmax2_nan(top[0], bot[0]);
#pragma unroll
                for (int k = 1; k < 6; ++k) {
                    if (k < nw) {
                        mx = __hmax2_nan(mx, __hmax2_nan(top[k], bot[k]));
                    }
                }
                act = any_nonfinite || !__hble2(mx, tz);
            }
            unsigned const bal = __ballot_sync(0xffffffffu, act);
            if (act) {
                sm.qlist[warp][n + __popc(bal & lt)] = base + static_cast<unsigned>(q * kBlockBytes);
            }
            n += __popc(bal);
        }
        __syncwarp();
        if (lane == 0 && n > 0) {
            sm.qlist[warp][n]     = sm.qlist[warp][n - 1];
            sm.qlist[warp][n + 1] = sm.qlist[warp][n - 1];
        }
        __syncwarp();
    }

    // Column taps (37/128 exact: src*256 = (2x+1)*37 - 128).
    int const x  = tile * kTW + tid;
    int const nx = (2 * x + 1) * 37 - 128;
    int const x0 = nx < 0 ? 0 : (nx >> 8);
    // At the right edge (x0 == Wm-1) the right tap clamps to the left one: weight 0 on the zero padding gives exactly a.
    float const wx = (nx < 0 || x0 == Wm - 1) ? 0.0f : static_cast<float>(nx & 255) * (1.0f / 256.0f);
    int const px0  = x0 - panel_x;

    // Output rows of this source cell row.
    int ys[4];
    float wy[4];
    int nst;
    if (y0 == 0) {
        // Rows 0 and 1 both clamp to source row 0 (weight 0); rows 2..4 interpolate rows 0/1.
        ys[0] = 0;
        ys[1] = 2;
        ys[2] = 3;
        ys[3] = 4;
        nst   = 4;
    } else if (y0 == Hm - 1) {
        // Bottom rows: both taps are row Hm-1, every row equals the first.
        ys[0] = row_begin(y0);
        ys[1] = ys[0];
        ys[2] = ys[0];
        ys[3] = ys[0];
        nst   = 1;
    } else {
        ys[0] = row_begin(y0);
        nst   = row_begin(y0 + 1) - ys[0];
        ys[1] = ys[0] + 1;
        ys[2] = ys[0] + 2;
        ys[3] = ys[0] + 3;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int const ny = (2 * ys[r] + 1) * 37 - 128 - 256 * y0;
        wy[r]        = ny < 0 ? 0.0f : static_cast<float>(ny) * (1.0f / 256.0f);
    }

    if (nst == 3) {
        prod_rows<3>(sm, out, Hm, Ho, Wo, px0, wx, wy, warp, n);
    } else {
        prod_rows<4>(sm, out, Hm, Ho, Wo, px0, wx, wy, warp, n);
    }
}

// --------------------------------------------------------------------------------------------------------
// General kernel (any sizes): one thread per output pixel, same arithmetic definitions.
__global__ void __launch_bounds__(kNT) general_kernel(__half const* __restrict__ mask, __half const* __restrict__ cls,
                                                      float* __restrict__ out, int Hm, int Wm, int Ho, int Wo, float sy, float sx) {
    __shared__ __align__(16) float cs[kQ * kC];
    int const b = blockIdx.z;
    for (int i = threadIdx.x; i < kQ * kC; i += kNT) {
        cs[i] = __half2float(cls[static_cast<size_t>(b) * kQ * kC + i]);
    }
    __syncthreads();
    int const x = blockIdx.x * kNT + threadIdx.x;
    int const y = blockIdx.y;
    if (x >= Wo) {
        return;
    }
    float const fy     = fmaxf(__fadd_rn(__fmul_rn(__fadd_rn(static_cast<float>(y), 0.5f), sy), -0.5f), 0.0f);
    float const fx     = fmaxf(__fadd_rn(__fmul_rn(__fadd_rn(static_cast<float>(x), 0.5f), sx), -0.5f), 0.0f);
    int const y0       = min(static_cast<int>(fy), Hm - 1);
    int const x0       = min(static_cast<int>(fx), Wm - 1);
    int const y1       = min(y0 + 1, Hm - 1);
    int const x1       = min(x0 + 1, Wm - 1);
    float const wy     = __fadd_rn(fy, -static_cast<float>(y0));
    float const wx     = __fadd_rn(fx, -static_cast<float>(x0));
    size_t const plane = static_cast<size_t>(Hm) * Wm;
    __half const* m    = mask + static_cast<size_t>(b) * kQ * plane;
    size_t const r0    = static_cast<size_t>(y0) * Wm;
    size_t const r1    = static_cast<size_t>(y1) * Wm;
    float acc[kC];
#pragma unroll
    for (int c = 0; c < kC; ++c) {
        acc[c] = 0.0f;
    }
    for (int q = 0; q < kQ; ++q) {
        __half const* p  = m + q * plane;
        float const a    = __half2float(__ldg(p + r0 + x0));
        float const bb   = __half2float(__ldg(p + r0 + x1));
        float const c0   = __half2float(__ldg(p + r1 + x0));
        float const d    = __half2float(__ldg(p + r1 + x1));
        float const top  = __fmaf_rn(wx, __fadd_rn(bb, -a), a);
        float const bot  = __fmaf_rn(wx, __fadd_rn(d, -c0), c0);
        float const s    = sigmoid_det(__fmaf_rn(wy, __fadd_rn(bot, -top), top));
        float4 const* w4 = reinterpret_cast<float4 const*>(cs + q * kC);
#pragma unroll
        for (int g = 0; g < kC / 4; ++g) {
            float4 const w = w4[g];
            acc[4 * g + 0] = __fmaf_rn(w.x, s, acc[4 * g + 0]);
            acc[4 * g + 1] = __fmaf_rn(w.y, s, acc[4 * g + 1]);
            acc[4 * g + 2] = __fmaf_rn(w.z, s, acc[4 * g + 2]);
            acc[4 * g + 3] = __fmaf_rn(w.w, s, acc[4 * g + 3]);
        }
    }
    size_t const oplane = static_cast<size_t>(Ho) * Wo;
    float* o            = out + static_cast<size_t>(b) * kC * oplane + static_cast<size_t>(y) * Wo + x;
#pragma unroll
    for (int c = 0; c < kC; ++c) {
        o[c * oplane] = acc[c];
    }
}
} // namespace

int head_tail_fwd(cudaStream_t stream, __half const* mask_pred, __half const* cls, float* out, int B, int Hm, int Wm,
                  int Ho, int Wo) {
    if (B <= 0 || Ho <= 0 || Wo <= 0) {
        return 0;
    }
    bool const prod = static_cast<long long>(Ho) * 37 == static_cast<long long>(Hm) * 128 && static_cast<long long>(Wo) * 37 == static_cast<long long>(Wm) * 128 && Wm % 8 == 0 && Wo % kTW == 0;
    if (prod) {
        // Two blocks per SM need the maximum shared-memory carveout (a hint; no state is kept).
        cudaFuncSetAttribute(prod_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        dim3 const grid(Wo / kTW, Hm, B);
        prod_kernel<<<grid, kPT, 0, stream>>>(mask_pred, cls, out, Hm, Wm, Ho, Wo);
    } else {
        float const sy = static_cast<float>(Hm) / static_cast<float>(Ho);
        float const sx = static_cast<float>(Wm) / static_cast<float>(Wo);
        dim3 const grid((Wo + kNT - 1) / kNT, Ho, B);
        general_kernel<<<grid, kNT, 0, stream>>>(mask_pred, cls, out, Hm, Wm, Ho, Wo, sy, sx);
    }
    cudaError_t const err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "head_tail_fwd: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
