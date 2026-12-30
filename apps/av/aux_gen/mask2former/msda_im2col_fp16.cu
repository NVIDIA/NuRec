// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Same result as TensorRT OSS plugin/multiscaleDeformableAttnPlugin/multiscaleDeformableIm2ColCuda.cuh
// (ms_deformable_im2col_gpu_kernel<__half>), reimplemented; that kernel follows Deformable DETR and DCN.

// fp16 multi-scale deformable attention im2col (forward of TensorRT's MultiscaleDeformableAttnPlugin_TRT, sm >= 5.3
// path), bit-compatible with ms_deformable_im2col_gpu_kernel<__half> as nvcc compiles it for sm_86.
//
// The kernel is limited by memory traffic and latency, so the work is arranged for cache reuse:
//  - a unit of work is one pass over the queries of a (batch, head pair, region). A value pixel holds the two heads of
//    a pair in one 128-byte line, so an SM working on one pair caches 4x more pixels than one working on all heads.
//  - in the encoder (Q == sum H*W: the queries are the pixels, level-major) a region is the same 2D window of every
//    level, so all its queries sample the same neighbourhoods; otherwise a region is a run of consecutive queries.
//  - one persistent block per SM takes the units round-robin, ordered head pair, region column, region row: the units
//    in flight are a band of columns spanning the image height (shorter than its width), whose 128-byte lines of one
//    pair fit in L2 with their sampling halo, so value is fetched from DRAM about once.
//  - the warps of a block sample one level at a time, so the L1 holds one level's neighbourhood at a time; the next
//    unit's locations and weights are loaded half during the second level and half during the last level (the first
//    level already carries most value misses), which spreads the DRAM demand over the unit.
// Within a warp: lane = 8 * query + 4 * head-of-pair + j. Lane j owns channels 8j..8j+7 as four __half2 and computes
// the bilinear parameters of point j, which the four lanes of the (query, head) exchange through register shuffles.

#include "apps/av/aux_gen/mask2former/msda_im2col_fp16.h"

#include <cstdint>
#include <cstdio>
#include <numeric>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

// ceil(a / b) for a >= 0, b > 0.
__host__ __device__ constexpr int32_t divRoundUp(int32_t a, int32_t b) {
    return (a + b - 1) / b;
}

using msda::kChannels;
using msda::kHeads;
using msda::kLevels;
using msda::kPoints;

constexpr int32_t kWarpSize{32};
constexpr uint32_t kFullMask{0xFFFFFFFFu};
constexpr int32_t kHeadPairs{kHeads / 2};                      // a unit covers the two heads of a pair
constexpr int32_t kChannelsPerLane{8};                         // four __half2
constexpr int32_t kLanesPerHead{kChannels / kChannelsPerLane}; // lane j also computes point j
constexpr int32_t kLanesPerQuery{2 * kLanesPerHead};           // both heads of the pair
constexpr int32_t kQueriesPerWarp{kWarpSize / kLanesPerQuery};
constexpr uint32_t kHeadBytes{kChannels * sizeof(__half)};
constexpr uint32_t kLaneBytes{kChannelsPerLane * sizeof(__half)}; // one 16-byte vector
constexpr uint32_t kPixBytes{kHeads * kHeadBytes};                // bytes per value pixel
static_assert(kLanesPerHead == kPoints, "lane j computes the bilinear parameters of point j");
static_assert(kLaneBytes == sizeof(uint4), "a lane loads its channels as one 16-byte vector");
static_assert(kQueriesPerWarp * kLanesPerQuery == kWarpSize, "lanes split evenly into queries");

constexpr int32_t kWarps{20};                                       // warps per block, one block per SM (5 per scheduler)
constexpr int32_t kGroups{2};                                       // groups of kQueriesPerWarp queries per warp per unit
constexpr int32_t kUnitQueries{kWarps * kGroups * kQueriesPerWarp}; // queries per unit (pass)
constexpr int32_t kRegionRows{8};                                   // region height in rows of the largest level
constexpr int32_t kRegionQueries{140};                              // average queries per region (<= kUnitQueries)
static_assert(kRegionQueries <= kUnitQueries, "a region fits in one pass");

// Tap presence bits of a sample, stored above the attention weight in Tap::a: upper-left, upper-right, lower-left,
// lower-right. All 0 for a sample outside the level.
constexpr uint32_t kTap1{1u << 16};
constexpr uint32_t kTap2{1u << 17};
constexpr uint32_t kTap3{1u << 18};
constexpr uint32_t kTap4{1u << 19};

__device__ __forceinline__ uint32_t h2u(__half2 h) {
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ __half2 u2h(uint32_t u) {
    return *reinterpret_cast<__half2*>(&u);
}

// t12 = fma(w1, v1, w2 * v2), t34 = fma(w3, v3, w4 * v4), col = fma(t12 + t34, a, col): the fp16 sequence of the
// TensorRT kernel, lane-exact per channel.
__device__ __forceinline__ __half2 blend(__half2 col, __half2 a, __half2 w1, __half2 w2, __half2 w3, __half2 w4,
                                         uint32_t v1, uint32_t v2, uint32_t v3, uint32_t v4) {
    __half2 const t12 = __hfma2(w1, u2h(v1), __hmul2(w2, u2h(v2)));
    __half2 const t34 = __hfma2(w3, u2h(v3), __hmul2(w4, u2h(v4)));
    return __hfma2(__hadd2(t12, t34), a, col);
}

// Bilinear parameters of one sample, computed by one lane and shared by the four lanes of its (query, head).
struct Tap {
    uint32_t idx; // byte offset (max(y0, 0) * W + max(x0, 0)) * kPixBytes of the first present tap, y0/x0 = floor
    uint32_t w12; // __half2 (w1, w2): upper-left, upper-right tap weights
    uint32_t w34; // __half2 (w3, w4): lower-left, lower-right tap weights
    uint32_t a;   // attention weight (low 16 bits) and tap presence bits kTap1..kTap4
};

// The coordinate is fma(loc, size, -0.5) with the size rounded down to fp16, compared with that fp16 size, as in the
// reference. A tap outside the level is absent and reads 0; a sample outside the level (or with a NaN location) has no
// tap and is skipped.
__device__ __forceinline__ Tap pointTap(int32_t H, int32_t W, __half2 WH, uint32_t loc, uint32_t att) {
    __half2 const coord = __hfma2(u2h(loc), WH, __float2half2_rn(-0.5f)); // (wIm, hIm), rounded once (HFMA2)
    // Both halves inside (-1, size), branch-free (comparisons with NaN are false).
    bool const valid = (__hgt2_mask(coord, __float2half2_rn(-1.0f)) & __hlt2_mask(coord, WH)) == kFullMask;
    __half2 const c  = u2h(valid ? h2u(coord) : 0u);

    __half2 const fl   = h2floor(c);
    __half2 const frac = __hsub2(c, fl);                        // (lw, lh)
    __half2 const rem  = __hsub2(__float2half2_rn(1.0f), frac); // (hw, hh)
    int32_t const xi   = __half2int_rn(__low2half(fl));
    int32_t const yi   = __half2int_rn(__high2half(fl));

    uint32_t const wx = __byte_perm(h2u(rem), h2u(frac), 0x5410u); // (hw, lw)
    uint32_t const wy = __byte_perm(h2u(rem), h2u(frac), 0x7632u); // (hh, lh)
    bool const colLo  = xi >= 0;
    bool const colHi  = xi < W - 1;
    bool const rowLo  = yi >= 0;
    bool const rowHi  = yi < H - 1;
    uint32_t bits     = 0u;
    bits |= rowLo && colLo ? kTap1 : 0u;
    bits |= rowLo && colHi ? kTap2 : 0u;
    bits |= rowHi && colLo ? kTap3 : 0u;
    bits |= rowHi && colHi ? kTap4 : 0u;
    Tap t;
    t.w12 = h2u(__hmul2(__low2half2(u2h(wy)), u2h(wx)));  // (hh * hw, hh * lw)
    t.w34 = h2u(__hmul2(__high2half2(u2h(wy)), u2h(wx))); // (lh * hw, lh * lw)
    t.a   = (att & 0xFFFFu) | (valid ? bits : 0u);
    t.idx = (static_cast<uint32_t>(max(yi, 0)) * static_cast<uint32_t>(W) + static_cast<uint32_t>(max(xi, 0))) * kPixBytes;
    return t;
}

// Point p's parameters from the lane (src) that computed them, through register shuffles.
__device__ __forceinline__ Tap shflTap(Tap const& mine, int32_t src) {
    Tap t;
    t.idx = __shfl_sync(kFullMask, mine.idx, src);
    t.w12 = __shfl_sync(kFullMask, mine.w12, src);
    t.w34 = __shfl_sync(kFullMask, mine.w34, src);
    t.a   = __shfl_sync(kFullMask, mine.a, src);
    return t;
}

// 16-byte read-only load of value. On an L2 miss the whole 128-byte line (both heads of the pair, which the pair's
// other samples read as well) is fetched in one DRAM access.
__device__ __forceinline__ uint4 ldgValue(char const* p) {
    uint4 v;
    asm("ld.global.nc.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

// Present tap of the sample, or 0 for an absent one (not read).
__device__ __forceinline__ uint4 tapValue(char const* p, bool present) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (present) {
        v = ldgValue(p);
    }
    return v;
}

// Accumulate one sample into this lane's kChannelsPerLane channels. vb = this lane's (batch, level, head, channel)
// base; rowBytes = W * kPixBytes. The four taps are (y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1); Tap::idx
// is the first one inside the level, so a tap pair straddling the upper or left edge starts at row or column 0. A
// sample without taps leaves acc unchanged.
__device__ __forceinline__ void tapAccumulate(char const* __restrict__ vb, uint32_t rowBytes, Tap const& t,
                                              __half2 (&acc)[4]) {
    if ((t.a & (kTap1 | kTap2 | kTap3 | kTap4)) == 0u) {
        return;
    }
    uint32_t const dx = t.a & (kTap1 | kTap3) ? kPixBytes : 0u; // x0 >= 0: the right column is one pixel further
    uint32_t const dy = t.a & (kTap1 | kTap2) ? rowBytes : 0u;  // y0 >= 0: the lower row is one row further
    char const* p0    = vb + t.idx;
    uint4 const v1    = tapValue(p0, t.a & kTap1);
    uint4 const v2    = tapValue(p0 + dx, t.a & kTap2);
    uint4 const v3    = tapValue(p0 + dy, t.a & kTap3);
    uint4 const v4    = tapValue(p0 + dy + dx, t.a & kTap4);
    __half2 const a   = u2h(__byte_perm(t.a, 0u, 0x1010u));
    __half2 const w1  = __low2half2(u2h(t.w12));
    __half2 const w2  = __high2half2(u2h(t.w12));
    __half2 const w3  = __low2half2(u2h(t.w34));
    __half2 const w4  = __high2half2(u2h(t.w34));
    acc[0]            = blend(acc[0], a, w1, w2, w3, w4, v1.x, v2.x, v3.x, v4.x);
    acc[1]            = blend(acc[1], a, w1, w2, w3, w4, v1.y, v2.y, v3.y, v4.y);
    acc[2]            = blend(acc[2], a, w1, w2, w3, w4, v1.z, v2.z, v3.z, v4.z);
    acc[3]            = blend(acc[3], a, w1, w2, w3, w4, v1.w, v2.w, v3.w, v4.w);
}

struct Geometry {
    int32_t H[kLevels], W[kLevels], vstart[kLevels], qoff[kLevels];
    int32_t nty, ntx, numRegions, numPasses, numUnits;
    bool encoder;
};

// Queries of one unit (written by thread 0, two units ahead). Region entry r is level 0 if r < n0, level 1 if
// r < n01, else level 2; within its level the entries are the region window row by row. The unit covers entries
// skip .. skip + total - 1.
struct UnitInfo {
    int32_t head; // first head of the pair
    int32_t batch;
    int32_t skip;
    int32_t total;
    int32_t n0, n01;
    int32_t cols[kLevels];
    int32_t q0[kLevels]; // query index of the window's first pixel
    float rcpCols[kLevels];
};

__device__ void computeUnitInfo(Geometry const& geo, int32_t numQuery, int32_t u, UnitInfo& info) {
    if (u >= geo.numUnits) {
        info = UnitInfo{0, 0, 0, 0, 0, 0, {1, 1, 1}, {0, 0, 0}, {1.0f, 1.0f, 1.0f}};
        return;
    }
    int32_t const pass = u % geo.numPasses;
    int32_t const item = u / geo.numPasses;
    int32_t const k    = item % geo.numRegions;
    int32_t const rest = item / geo.numRegions;
    info.head          = 2 * (rest % kHeadPairs);
    info.batch         = rest / kHeadPairs;
    int32_t n[kLevels];
    if (geo.encoder) {
        // Column-major: the regions in flight form a band of columns spanning the image height (shorter than its
        // width), so fewer halo-expanded value lines are in flight.
        // Within a column the rows start at a column-dependent offset, so that a block (taking every grid-th region)
        // changes row from round to round even when grid is a multiple of the column height.
        int32_t const tx  = k / geo.nty;
        int32_t const ty0 = k - tx * geo.nty + tx % geo.nty;
        int32_t const ty  = ty0 < geo.nty ? ty0 : ty0 - geo.nty;
        bool const inside = tx < geo.ntx;
#pragma unroll
        for (int32_t l = 0; l < kLevels; ++l) {
            int32_t const r0   = ty * geo.H[l] / geo.nty;
            int32_t const c0   = tx * geo.W[l] / geo.ntx;
            int32_t const cols = (tx + 1) * geo.W[l] / geo.ntx - c0;
            n[l]               = inside ? ((ty + 1) * geo.H[l] / geo.nty - r0) * cols : 0;
            info.cols[l]       = max(cols, 1);
            info.q0[l]         = geo.qoff[l] + r0 * geo.W[l] + c0;
        }
    } else {
        int32_t const q0 = static_cast<int32_t>(static_cast<int64_t>(k) * numQuery / geo.numRegions);
        n[0]             = static_cast<int32_t>(static_cast<int64_t>(k + 1) * numQuery / geo.numRegions) - q0;
        n[1] = n[2] = 0;
#pragma unroll
        for (int32_t l = 0; l < kLevels; ++l) {
            info.cols[l] = max(n[0], 1);
            info.q0[l]   = q0;
        }
    }
#pragma unroll
    for (int32_t l = 0; l < kLevels; ++l) {
        info.rcpCols[l] = 1.0f / static_cast<float>(info.cols[l]);
    }
    info.skip  = pass * kUnitQueries;
    info.n0    = n[0];
    info.n01   = n[0] + n[1];
    info.total = max(min(n[0] + n[1] + n[2] - info.skip, kUnitQueries), 0);
}

// Per-lane state of one unit: the (b, q, m) index of each group's query and its point-j locations/weights.
struct LaneUnit {
    uint32_t qm[kGroups];
    uint32_t loc[kGroups][kLevels];
    uint32_t att[kGroups][kLevels];
    int32_t total;
    int32_t head;
    int32_t batch;
};

template <int32_t kG0 = 0, int32_t kG1 = kGroups>
__device__ __forceinline__ void loadLaneUnit(UnitInfo const& info, Geometry const& geo, int32_t numQuery,
                                             uint32_t const* __restrict__ loc32, unsigned short const* __restrict__ att16, int32_t warp, int32_t lane,
                                             LaneUnit& s) {
    int32_t const qi = lane / kLanesPerQuery;
    int32_t const j  = lane % kLanesPerHead;
    s.total          = info.total;
    s.head           = info.head;
    s.batch          = info.batch;
#pragma unroll
    for (int32_t g = kG0; g < kG1; ++g) {
        int32_t const e    = kQueriesPerWarp * (warp + g * kWarps) + qi;
        bool const active  = e < s.total;
        int32_t const r    = (active ? e : 0) + info.skip;
        int32_t const l    = r < info.n0 ? 0 : (r < info.n01 ? 1 : 2);
        int32_t const idx  = r - (l == 0 ? 0 : (l == 1 ? info.n0 : info.n01));
        int32_t const cols = info.cols[l];
        int32_t rr         = __float2int_rz(__int2float_rn(idx) * info.rcpCols[l]);
        rr -= rr * cols > idx ? 1 : 0;
        rr += (rr + 1) * cols <= idx ? 1 : 0;
        int32_t const wl = l == 0 ? geo.W[0] : (l == 1 ? geo.W[1] : geo.W[2]);
        int32_t const q  = info.q0[l] + rr * wl + (idx - rr * cols);
        s.qm[g]          = active ? (static_cast<uint32_t>(s.batch * numQuery + q) * kHeads + s.head + (lane / kLanesPerHead) % 2) : 0u;
        // Lane j loads point j of every level in one burst, so each location/weight sector is requested once.
#pragma unroll
        for (int32_t lv = 0; lv < kLevels; ++lv) {
            s.loc[g][lv] = active ? __ldcs(loc32 + s.qm[g] * (kLevels * kPoints) + lv * kPoints + j) : 0u;
            s.att[g][lv] = active ? __ldcs(att16 + s.qm[g] * (kLevels * kPoints) + lv * kPoints + j) : 0u;
        }
    }
}

// regionStep = gridDim.x / gcd(gridDim.x, kHeadPairs * batchSize), computed on the host.
__global__ void __launch_bounds__(kWarps* kWarpSize, 1) msdaIm2colFp16Kernel(__half const* __restrict__ value,
                                                                             int32_t const* __restrict__ spatialShapes, int32_t const* __restrict__ levelStartIndex,
                                                                             __half const* __restrict__ samplingLoc, __half const* __restrict__ attnWeight, __half* __restrict__ output,
                                                                             int32_t batchSize, int32_t spatialSize, int32_t numQuery, int32_t numRegions, int32_t regionStep) {
    __shared__ UnitInfo unitBuf[3];
    __shared__ int32_t levelStart[kLevels]; // read per level (a register copy would be spilled to local memory)
    Geometry geo;
    int32_t maxH = 1, maxW = 1, sumHW = 0;
#pragma unroll
    for (int32_t l = 0; l < kLevels; ++l) {
        geo.H[l]      = __ldg(spatialShapes + 2 * l);
        geo.W[l]      = __ldg(spatialShapes + 2 * l + 1);
        geo.vstart[l] = __ldg(levelStartIndex + l);
        if (threadIdx.x == 0) {
            levelStart[l] = geo.vstart[l];
        }
        geo.qoff[l] = sumHW;
        sumHW += geo.H[l] * geo.W[l];
        maxH = max(maxH, geo.H[l]);
        maxW = max(maxW, geo.W[l]);
    }
    geo.encoder        = sumHW == numQuery;
    geo.numRegions     = numRegions;
    int32_t maxEntries = divRoundUp(numQuery, numRegions);
    if (geo.encoder) {
        // nty x ntx windows, kRegionRows rows of the largest level high and as wide as one pass of kUnitQueries
        // queries allows (the fuller the units, the fewer idle warps), the window count rounded up so that the
        // kHeadPairs * batch * numRegions units split evenly over the blocks (the extra windows are empty).
        geo.nty      = max(divRoundUp(maxH, kRegionRows), 1);
        auto entries = [&](int32_t ntx) {
            int32_t m = 0;
#pragma unroll
            for (int32_t l = 0; l < kLevels; ++l) {
                m += divRoundUp(geo.H[l], geo.nty) * divRoundUp(geo.W[l], ntx);
            }
            return m;
        };
        int32_t ntx = max(divRoundUp(sumHW, geo.nty * kUnitQueries), 1);
        while (ntx < maxW && entries(ntx) > kUnitQueries) {
            ++ntx;
        }
        geo.ntx        = ntx;
        maxEntries     = entries(ntx);
        geo.numRegions = divRoundUp(geo.nty * ntx, regionStep) * regionStep;
    } else {
        geo.nty = geo.ntx = 1;
    }
    geo.numPasses = max(divRoundUp(maxEntries, kUnitQueries), 1);
    geo.numUnits  = batchSize * kHeadPairs * geo.numRegions * geo.numPasses;

    int32_t const warp          = threadIdx.x / kWarpSize;
    int32_t const lane          = threadIdx.x % kWarpSize;
    int32_t const j             = lane % kLanesPerHead;
    int32_t const src0          = lane - j;
    uint32_t const* loc32       = reinterpret_cast<uint32_t const*>(samplingLoc);
    unsigned short const* att16 = reinterpret_cast<unsigned short const*>(attnWeight);
    int32_t const stride        = gridDim.x;

    int32_t u = blockIdx.x;
    if (threadIdx.x == 0) {
        computeUnitInfo(geo, numQuery, u, unitBuf[0]);
        computeUnitInfo(geo, numQuery, u + stride, unitBuf[1]);
    }
    __syncthreads();
    LaneUnit cur;
    loadLaneUnit(unitBuf[0], geo, numQuery, loc32, att16, warp, lane, cur);

    int32_t bufNext = 1;
    for (; u < geo.numUnits; u += stride) {
        int32_t const bufAhead = bufNext == 2 ? 0 : bufNext + 1;
        if (threadIdx.x == 0) {
            computeUnitInfo(geo, numQuery, u + 2 * stride, unitBuf[bufAhead]);
        }
        char const* vbatch = reinterpret_cast<char const*>(value) + static_cast<size_t>(cur.batch) * spatialSize * kPixBytes + (cur.head + (lane / kLanesPerHead) % 2) * kHeadBytes + j * kLaneBytes;

        __half2 acc[kGroups][4];
#pragma unroll
        for (int32_t g = 0; g < kGroups; ++g) {
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                acc[g][i] = __float2half2_rn(0.0f);
            }
        }

        LaneUnit next;
#pragma unroll
        for (int32_t l = 0; l < kLevels; ++l) {
            // The next unit's locations and weights: group 0 during level 1, group 1 during level 2, so these DRAM
            // reads do not all fall into the last level (the first level already has most value misses).
            if (l == kLevels - 2) {
                loadLaneUnit<0, 1>(unitBuf[bufNext], geo, numQuery, loc32, att16, warp, lane, next);
            }
            if (l == kLevels - 1) {
                loadLaneUnit<1, kGroups>(unitBuf[bufNext], geo, numQuery, loc32, att16, warp, lane, next);
            }
            int32_t const H = geo.H[l];
            int32_t const W = geo.W[l];
            if (H <= 0 || W <= 0) {
                continue;
            }
            __half2 const WH        = __halves2half2(__int2half_rd(W), __int2half_rd(H));
            uint32_t const rowBytes = static_cast<uint32_t>(W) * kPixBytes;
            char const* vb          = vbatch + static_cast<size_t>(levelStart[l]) * kPixBytes;
#pragma unroll
            for (int32_t g = 0; g < kGroups; ++g) {
                Tap const mine = pointTap(H, W, WH, cur.loc[g][l], cur.att[g][l]);
#pragma unroll
                for (int32_t p = 0; p < kPoints; ++p) {
                    tapAccumulate(vb, rowBytes, shflTap(mine, src0 + p), acc[g]);
                }
            }
        }

#pragma unroll
        for (int32_t g = 0; g < kGroups; ++g) {
            if (kQueriesPerWarp * (warp + g * kWarps) + lane / kLanesPerQuery < cur.total) {
                uint4 const o = make_uint4(h2u(acc[g][0]), h2u(acc[g][1]), h2u(acc[g][2]), h2u(acc[g][3]));
                __stcs(reinterpret_cast<uint4*>(output) + static_cast<size_t>(cur.qm[g]) * kLanesPerHead + j, o);
            }
        }
        cur     = next;
        bufNext = bufAhead;
        __syncthreads(); // unitBuf[bufAhead] is visible; the warps stay on the same region (shared L1 working set)
    }
}

} // namespace

int32_t msda_im2col_fp16_forward(cudaStream_t stream, __half const* value, int32_t const* spatialShapes,
                                 int32_t const* levelStartIndex, __half const* samplingLoc, __half const* attnWeight,
                                 __half* output, int32_t batch, int32_t spatialSize, int32_t numQuery) {
    if (batch <= 0 || numQuery <= 0) {
        return 0;
    }
    int32_t device = 0;
    int32_t numSMs = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device);
    // ~kRegionQueries queries per region, the count rounded up so that the kHeadPairs * batch * numRegions units
    // split evenly over the persistent blocks (all SMs finish together).
    numSMs             = max(numSMs, 1);
    int32_t numRegions = divRoundUp(numQuery, kRegionQueries);
    int32_t const step = numSMs / std::gcd(numSMs, kHeadPairs * batch);
    if (step <= numRegions) {
        numRegions = divRoundUp(numRegions, step) * step;
    }
    int32_t const grid       = min(numSMs, kHeadPairs * batch * numRegions);
    int32_t const regionStep = grid / std::gcd(grid, kHeadPairs * batch);
    msdaIm2colFp16Kernel<<<grid, kWarps * kWarpSize, 0, stream>>>(value, spatialShapes, levelStartIndex, samplingLoc,
                                                                  attnWeight, output, batch, spatialSize, numQuery,
                                                                  numRegions, regionStep);
    cudaError_t const err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "error in msda_im2col_fp16_forward: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
