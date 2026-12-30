// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fused per-pixel reductions of the pose-LM step.
//
// The torch path of nurec/utils/pose_lm.py (tangent_contributions, inverse_range, gradient_and_information,
// rotate_by_quaternion, pixel_pitch, pixel_motion_metric) reads the frame's per-pixel tensors about a hundred times in
// small kernels. Here one kernel reads each pixel once and reduces, a second tiny kernel combines the blocks:
//
//   1. pose_lm_reduce_kernel, one pixel per thread, 256 threads per block. Per pixel, in float32 and in the torch
//      path's operation order: the tangent gradient g_p, the inverse range, the weight, the 21 upper entries of
//      w_p g_p g_p^T, the camera-frame direction, the pixel pitch (from the grid neighbours' directions) and the 17
//      sums the pixel-motion metric needs. Per warp, a float32 butterfly over the 32 lanes (the six gradient sums with
//      Knuth's TwoSum, so their float32 rounding errors are carried, not lost: g is the quantity that cancels); then
//      the block's 8 warp partials are added in float64 and written to a [45, blocks] float64 buffer.
//   2. pose_lm_finalize_kernel, one block: each warp sums one column over the blocks in float64 (fixed order, so the
//      result is deterministic), then assembles g, H = n sum (...), Q = [[P_tt, C], [C^T, P_rr]] / n, the count of
//      used pixels and whether every entry of g, H and Q is finite.
//
// The tail of the step: the 6 x 6 solve, the guards, the trust region and compose_row, in
// float64 on one thread (TailArgs below). On the GPU it runs only at the end of pose_lm_finalize_kernel
// (pose_lm_reductions_and_tail_cuda: the whole step in the reductions' two launches); pose_lm_tail runs the same code on
// the host on CPU tensors, so the CPU tests check its algorithm on synthetic sums.
//
// Float64 work is per warp and per block, never per pixel (the GPU this runs on has 1/64-rate float64 units). No
// fast-math: the per-pixel arithmetic is IEEE float32 like torch's kernels, so the two paths differ only by operation
// order and FMA contraction (pose_lm_kernels_test.py asserts 1e-6 agreement).

#include "pose_lm_cuda.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr int kThreads         = 256;
constexpr int kWarpSize        = 32;
constexpr int kWarps           = kThreads / kWarpSize;
constexpr int kFinalizeThreads = 1024;
constexpr int kFinalizeWarps   = kFinalizeThreads / kWarpSize;
constexpr unsigned kFullMask   = 0xffffffffu;

// Column layout of the per-pixel sums.
constexpr int kGradientBase    = 0;  // 6: sum w g_p
constexpr int kInformationBase = 6;  // 21: sum (w g_p)_i (g_p)_j, i <= j, row-major upper triangle
constexpr int kMetricBase      = 27; // 17: see below
constexpr int kSums            = 44;
constexpr int kCountColumn     = kSums; // pixels with nonzero weight
constexpr int kColumns         = kSums + 1;
constexpr int kOutputs         = 6 + 36 + 36;   // g, H, Q
constexpr int kTailOutputs     = 6 + 6 + 1 + 1; // delta clipped, delta unclipped, trust_scale, rms_px
constexpr int kRowDim          = 9;

// Metric sums, relative to kMetricBase (s = 1 / pitch^2, s_tt = s / z^2, s_tr = s / z, d the camera-frame direction):
constexpr int kMetricWeight   = 0;  // sum s
constexpr int kMetricWeightDD = 1;  // 6: sum (d_i s) d_j, i <= j
constexpr int kMetricTT       = 7;  // sum s_tt
constexpr int kMetricTTDD     = 8;  // 6: sum (d_i s_tt) d_j, i <= j
constexpr int kMetricTR       = 14; // 3: sum d_i s_tr
constexpr int kMetricCount    = 17;

static_assert(kInformationBase + 21 == kMetricBase, "column layout");
static_assert(kMetricBase + kMetricCount == kSums, "column layout");
static_assert(kColumns <= kThreads, "one thread per column combines the block's warps");
static_assert(kColumns <= kFinalizeThreads && kOutputs <= kFinalizeThreads, "finalize covers every column and output");

struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 cross3(const Vec3 a, const Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

__device__ __forceinline__ float dot3(const Vec3 a, const Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// rotate_by_quaternion(q, v, inverse=True) of nurec/utils/pose_lm.py for a normalised q, with u = -q.xyz:
// v + 2 (w (u x v) + u x (u x v)).
__device__ __forceinline__ Vec3 rotate_by_unit_quaternion(const Vec3 u, const float w, const Vec3 v) {
    const Vec3 uv  = cross3(u, v);
    const Vec3 uuv = cross3(u, uv);
    return {v.x + 2.0f * (w * uv.x + uuv.x), v.y + 2.0f * (w * uv.y + uuv.y), v.z + 2.0f * (w * uv.z + uuv.z)};
}

// The angle between two rays as pixel_pitch computes it: atan2(|a x b|, a . b).
__device__ __forceinline__ float ray_angle(const Vec3 a, const Vec3 b) {
    const Vec3 c = cross3(a, b);
    return atan2f(sqrtf(c.x * c.x + c.y * c.y + c.z * c.z), dot3(a, b));
}

__device__ __forceinline__ Vec3 load_direction(const float* __restrict__ rays, const int64_t pixel) {
    const float* ray = rays + 6 * pixel + 3;
    return {ray[0], ray[1], ray[2]};
}

// Index of (i, j), i <= j, in the row-major upper triangle of a size x size matrix.
__host__ __device__ constexpr int upper_index(const int i, const int j, const int size) {
    return i * size - i * (i - 1) / 2 + (j - i);
}

// Knuth's TwoSum: s + e == a + b exactly (round-to-nearest intrinsics, so nothing is contracted or reassociated).
__device__ __forceinline__ void two_sum(const float a, const float b, float& s, float& e) {
    s              = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e              = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

__global__ void __launch_bounds__(kThreads) pose_lm_reduce_kernel(
    const float* __restrict__ rays,
    const float* __restrict__ ray_grads,
    const float* __restrict__ rotations,
    const float* __restrict__ distance,
    const float* __restrict__ opacity,
    const int64_t distance_stride, // element strides of the two 1-D inputs, so a channel view of the renderer's
    const int64_t opacity_stride,  // packed output is read in place (no copy)
    const int width,
    const int height,
    const int64_t n_pixels,
    const float min_opacity,
    const float min_clamp_opacity,
    const float min_clamp_pitch,
    const bool drop_sky,
    const int num_blocks,
    double* __restrict__ partials) {
    float sums[kSums];
#pragma unroll
    for (int k = 0; k < kSums; ++k) {
        sums[k] = 0.0f;
    }
    bool counted = false;

    const int64_t pixel = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (pixel < n_pixels) {
        const int x = static_cast<int>(pixel % width);
        const int y = static_cast<int>(pixel / width);

        // q / |q| (rotate_by_quaternion normalises), inverse rotation: u = -q.xyz
        const float* quat = rotations + 4 * pixel;
        const float qx = quat[0], qy = quat[1], qz = quat[2], qw = quat[3];
        const float qnorm = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
        const Vec3 u      = {-(qx / qnorm), -(qy / qnorm), -(qz / qnorm)};
        const float w     = qw / qnorm;

        // tangent_contributions: g_p = [R_p^T v_o ; R_p^T (d_p x v_d)]
        const float* grad = ray_grads + 6 * pixel;
        const Vec3 v_o    = {grad[0], grad[1], grad[2]};
        const Vec3 v_d    = {grad[3], grad[4], grad[5]};
        const Vec3 d      = load_direction(rays, pixel);
        const Vec3 g_t    = rotate_by_unit_quaternion(u, w, v_o);
        const Vec3 g_r    = rotate_by_unit_quaternion(u, w, cross3(d, v_d));
        const float g[6]  = {g_t.x, g_t.y, g_t.z, g_r.x, g_r.y, g_r.z};

        // inverse_range: 1 / (distance / max(opacity, 1e-6)) where there is a surface, else 0
        const float dist       = distance[pixel * distance_stride];
        const float op         = opacity[pixel * opacity_stride];
        const bool has_surface = (op >= min_opacity) && (dist > 0.0f);
        float inv_z            = 0.0f;
        if (has_surface) {
            const float op_clamped = op < min_clamp_opacity ? min_clamp_opacity : op; // NaN stays NaN (clamp_min)
            inv_z                  = 1.0f / (dist / op_clamped);
        }
        // weights: 1 where inv_z > 0 (drop_sky) or everywhere
        const float weight = drop_sky ? (inv_z > 0.0f ? 1.0f : 0.0f) : 1.0f;
        counted            = weight > 0.0f;

        // gradient_and_information: (g_p w) and (g_p w)_i (g_p)_j in float32
        float weighted[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            weighted[i]             = g[i] * weight;
            sums[kGradientBase + i] = weighted[i];
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) {
#pragma unroll
            for (int j = i; j < 6; ++j) {
                sums[kInformationBase + upper_index(i, j, 6)] = weighted[i] * g[j];
            }
        }

        // pixel_pitch: the neighbours' angles added in torch's order (left, right, up, down), then the mean
        float total = 0.0f;
        float count = 0.0f;
        if (x >= 1) {
            total += ray_angle(d, load_direction(rays, pixel - 1));
            count += 1.0f;
        }
        if (x <= width - 2) {
            total += ray_angle(load_direction(rays, pixel + 1), d);
            count += 1.0f;
        }
        if (y >= 1) {
            total += ray_angle(d, load_direction(rays, pixel - width));
            count += 1.0f;
        }
        if (y <= height - 2) {
            total += ray_angle(load_direction(rays, pixel + width), d);
            count += 1.0f;
        }
        const float pitch = total / count;

        // pixel_motion_metric's per-pixel terms (the torch path forms them in float64 from these float32 inputs)
        const Vec3 d_c_vec                = rotate_by_unit_quaternion(u, w, d);
        const float d_c[3]                = {d_c_vec.x, d_c_vec.y, d_c_vec.z};
        const float pitch_clamped         = pitch < min_clamp_pitch ? min_clamp_pitch : pitch; // NaN stays NaN
        const float s                     = 1.0f / (pitch_clamped * pitch_clamped);
        const float s_tt                  = s * inv_z * inv_z;
        const float s_tr                  = s * inv_z;
        sums[kMetricBase + kMetricWeight] = s;
        sums[kMetricBase + kMetricTT]     = s_tt;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = i; j < 3; ++j) {
                sums[kMetricBase + kMetricWeightDD + upper_index(i, j, 3)] = (d_c[i] * s) * d_c[j];
                sums[kMetricBase + kMetricTTDD + upper_index(i, j, 3)]     = (d_c[i] * s_tt) * d_c[j];
            }
            sums[kMetricBase + kMetricTR + i] = d_c[i] * s_tr;
        }
    }

    // Warp butterflies: TwoSum for the gradient sums, plain float32 for the others.
    float gradient_error[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        gradient_error[k] = 0.0f;
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const float other_sum   = __shfl_down_sync(kFullMask, sums[kGradientBase + k], offset);
            const float other_error = __shfl_down_sync(kFullMask, gradient_error[k], offset);
            float pair_sum, pair_error;
            two_sum(sums[kGradientBase + k], other_sum, pair_sum, pair_error);
            sums[kGradientBase + k] = pair_sum;
            gradient_error[k]       = __fadd_rn(gradient_error[k], __fadd_rn(other_error, pair_error));
        }
#pragma unroll
        for (int k = kInformationBase; k < kSums; ++k) {
            sums[k] += __shfl_down_sync(kFullMask, sums[k], offset);
        }
    }
    const int warp_count = __popc(__ballot_sync(kFullMask, counted));

    __shared__ float warp_sums[kWarps][kSums];
    __shared__ float warp_gradient_error[kWarps][6];
    __shared__ int warp_counts[kWarps];
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < kSums; ++k) {
            warp_sums[warp][k] = sums[k];
        }
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            warp_gradient_error[warp][k] = gradient_error[k];
        }
        warp_counts[warp] = warp_count;
    }
    __syncthreads();

    // The block's partial of each column, in float64 over the 8 warps.
    const int column = threadIdx.x;
    if (column < kColumns) {
        double total = 0.0;
        for (int source = 0; source < kWarps; ++source) {
            if (column < kGradientBase + 6) {
                total += static_cast<double>(warp_sums[source][column]) +
                         static_cast<double>(warp_gradient_error[source][column]);
            } else if (column < kSums) {
                total += static_cast<double>(warp_sums[source][column]);
            } else {
                total += static_cast<double>(warp_counts[source]);
            }
        }
        partials[static_cast<int64_t>(column) * num_blocks + blockIdx.x] = total;
    }
}

// Q entry (row, col) before the division by n: [[P_tt, C], [C^T, P_rr]], P = (sum s) I - sum s d d^T,
// C = -skew(sum s d / z) as pixel_motion_metric builds them (0 - x off the diagonal, -0 on C's diagonal).
__device__ __forceinline__ double metric_entry(const double* __restrict__ metric, const int row, const int col) {
    if ((row < 3) == (col < 3)) {
        const bool translation = row < 3;
        const int i            = translation ? row : row - 3;
        const int j            = translation ? col : col - 3;
        const double scale     = metric[translation ? kMetricTT : kMetricWeight];
        const double outer     = metric[(translation ? kMetricTTDD : kMetricWeightDD) + upper_index(min(i, j), max(i, j), 3)];
        return (i == j ? scale : 0.0) - outer;
    }
    // C[i][j] with (i, j) the translation row and the rotation column (C^T below the diagonal)
    const int i     = row < 3 ? row : col;
    const int j     = row < 3 ? col - 3 : row - 3;
    const double vx = metric[kMetricTR + 0];
    const double vy = metric[kMetricTR + 1];
    const double vz = metric[kMetricTR + 2];
    // skew(v) = [[0, -vz, vy], [vz, 0, -vx], [-vy, vx, 0]]
    const double skew[3][3] = {{0.0, -vz, vy}, {vz, 0.0, -vx}, {-vy, vx, 0.0}};
    return -skew[i][j];
}

// The finalize kernel without a tail (pose_lm_reductions_cuda).
struct NoTail {
    __device__ void operator()(const double* /*sums*/, bool /*sums_finite*/) const {}
};

template <typename Tail>
__global__ void __launch_bounds__(kFinalizeThreads) pose_lm_finalize_kernel(
    const double* __restrict__ partials,
    const int num_blocks,
    const int64_t n_pixels,
    double* __restrict__ out,
    int64_t* __restrict__ out_count,
    bool* __restrict__ out_finite,
    const Tail tail) {
    __shared__ double totals[kColumns];
    __shared__ double outputs[kOutputs]; // g, H, Q for the tail
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    for (int column = warp; column < kColumns; column += kFinalizeWarps) {
        const double* values = partials + static_cast<int64_t>(column) * num_blocks;
        double acc           = 0.0;
        for (int block = lane; block < num_blocks; block += kWarpSize) {
            acc += values[block];
        }
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(kFullMask, acc, offset);
        }
        if (lane == 0) {
            totals[column] = acc;
        }
    }
    __syncthreads();

    const int t       = threadIdx.x;
    bool entry_finite = true;
    if (t < kOutputs) {
        const double n = static_cast<double>(n_pixels);
        double value;
        if (t < 6) {
            value = totals[kGradientBase + t];
        } else if (t < 42) {
            const int row = (t - 6) / 6;
            const int col = (t - 6) % 6;
            value         = n * totals[kInformationBase + upper_index(min(row, col), max(row, col), 6)];
        } else {
            value = metric_entry(totals + kMetricBase, (t - 42) / 6, (t - 42) % 6) / n;
        }
        out[t]       = value;
        outputs[t]   = value;
        entry_finite = isfinite(value);
    }
    const int all_finite = __syncthreads_and(entry_finite ? 1 : 0); // also publishes `outputs` to thread 0
    if (t == 0) {
        *out_finite = all_finite != 0;
        *out_count  = static_cast<int64_t>(totals[kCountColumn]);
        tail(outputs, all_finite != 0);
    }
}

// --------------------------------------------------------------------------------------------------------------------
// The step's tail. One thread, float64, in the torch tail's operation order (nurec/utils/pose_lm.py:
// lm_step, _solve, _all_finite, trust_region, compose_row, so3_exp, rotation_6d_to_matrix, matrix_to_rotation_6d).
// --------------------------------------------------------------------------------------------------------------------

// x - x is 0 for a finite value and NaN for an infinite or NaN one: _all_finite's test, entry by entry.
template <typename T>
__host__ __device__ __forceinline__ bool finite_entry(const T x) {
    return (x - x) == T(0);
}

// clamp_min(x, floor) as torch computes it: NaN stays NaN.
__host__ __device__ __forceinline__ double clamp_min(const double x, const double floor) {
    return x < floor ? floor : x;
}

// x = A^-1 b in place (A is overwritten by its LU factors): LAPACK getrf (unblocked: first largest pivot, reciprocal
// scaling unless the pivot is subnormal, rank-1 updates) and getrs (row interchanges, unit-lower then upper triangular
// solve in the column order of the reference trsm). Returns false when a pivot is exactly zero (getrf's info > 0),
// where torch.linalg.solve_ex reports a failed solve.
__host__ __device__ inline bool solve6(double a[6][6], double b[6]) {
    bool ok = true;
    int pivots[6];
    for (int j = 0; j < 6; ++j) {
        int pivot_row = j;
        double best   = fabs(a[j][j]);
        for (int i = j + 1; i < 6; ++i) {
            const double candidate = fabs(a[i][j]);
            if (candidate > best) {
                best      = candidate;
                pivot_row = i;
            }
        }
        pivots[j] = pivot_row;
        if (a[pivot_row][j] != 0.0) {
            if (pivot_row != j) {
                for (int k = 0; k < 6; ++k) {
                    const double swap = a[j][k];
                    a[j][k]           = a[pivot_row][k];
                    a[pivot_row][k]   = swap;
                }
            }
            const double pivot = a[j][j];
            if (fabs(pivot) >= DBL_MIN) {
                const double reciprocal = 1.0 / pivot;
                for (int i = j + 1; i < 6; ++i) {
                    a[i][j] *= reciprocal;
                }
            } else {
                for (int i = j + 1; i < 6; ++i) {
                    a[i][j] /= pivot;
                }
            }
        } else {
            ok = false;
        }
        for (int i = j + 1; i < 6; ++i) {
            for (int k = j + 1; k < 6; ++k) {
                a[i][k] -= a[i][j] * a[j][k];
            }
        }
    }
    for (int j = 0; j < 6; ++j) {
        if (pivots[j] != j) {
            const double swap = b[j];
            b[j]              = b[pivots[j]];
            b[pivots[j]]      = swap;
        }
    }
    for (int k = 0; k < 6; ++k) {
        if (b[k] != 0.0) {
            for (int i = k + 1; i < 6; ++i) {
                b[i] -= b[k] * a[i][k];
            }
        }
    }
    for (int k = 5; k >= 0; --k) {
        if (b[k] != 0.0) {
            b[k] /= a[k][k];
            for (int i = 0; i < k; ++i) {
                b[i] -= b[k] * a[i][k];
            }
        }
    }
    return ok;
}

// F.normalize(v, dim=-1): v / max(|v|, 1e-12).
__host__ __device__ inline void normalize3(double v[3]) {
    const double norm = clamp_min(sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), 1.0e-12);
    for (int i = 0; i < 3; ++i) {
        v[i] = v[i] / norm;
    }
}

// The step's tail on one thread; settings, inputs and outputs in TailArgs (pose_lm_cuda.h, PoseLMTailOptions).
template <typename row_t>
struct TailArgs {
    double kappa;
    double damping;
    double prior_translation;
    double prior_rotation;
    double trust_region_px;
    double trust_region_px_early;
    double alpha;               // used when alpha_device is null
    const double* alpha_device; // 0-d float64 alpha, or null
    bool early;                 // used when early_device and visit_count are null
    const bool* early_device;   // 0-d bool, or null
    const row_t* row;           // (9,) the row before the step (may alias parameter_row)
    row_t* parameter_row;       // in place: the row to write, or null
    int64_t* visit_count;       // in place: &visits[row_index] (early = *visit_count < early_visits), or null
    int64_t* skipped;           // in place: skipped_non_finite, or null
    int64_t early_visits;
    double* tail_out; // (14,) float64
    row_t* new_row;   // (9,)
    bool* finite_out; // ()

    __host__ __device__ void operator()(const double* sums, const bool sums_finite) const;
};

template <typename row_t>
__host__ __device__ void TailArgs<row_t>::operator()(const double* sums, const bool sums_finite) const {
    const double* gradient    = sums;
    const double* information = sums + 6;
    const double* metric      = sums + 42;

    // lm_step: M = (kappa H + damping diag(kappa H)) + P, delta = (-alpha) M^-1 g
    double matrix[6][6];
    for (int i = 0; i < 6; ++i) {
        const double prior_entry = i < 3 ? prior_translation : prior_rotation;
        for (int j = 0; j < 6; ++j) {
            const double curvature = kappa * information[6 * i + j];
            const double diagonal  = damping * (i == j ? kappa * information[6 * i + i] : 0.0);
            matrix[i][j]           = (curvature + diagonal) + (i == j ? prior_entry : 0.0);
        }
    }
    double solution[6];
    for (int i = 0; i < 6; ++i) {
        solution[i] = gradient[i];
    }
    bool gh_finite = true; // g and H finite (the solve's inputs); sums_finite also covers Q
    for (int i = 0; i < 42; ++i) {
        gh_finite = gh_finite && finite_entry(sums[i]);
    }
    const bool solved      = solve6(matrix, solution);
    const double neg_alpha = -(alpha_device != nullptr ? *alpha_device : alpha);
    double delta[6];
    bool finite_step = sums_finite;
    for (int i = 0; i < 6; ++i) {
        // when g or H has a NaN or inf entry the kernel reports a NaN unclipped step (the metric Q plays no part in the
        // solve); torch's value there is undefined (LAPACK gives NaN, cuSOLVER finite garbage) and the parity test does
        // not compare it; the applied step is zero on both sides through sums_finite
        delta[i]    = (solved && gh_finite) ? neg_alpha * solution[i] : static_cast<double>(NAN);
        finite_step = finite_step && finite_entry(delta[i]);
    }

    // trust_region(where(finite, delta, 0), Q, tau): rms = sqrt(max(delta^T Q delta, 0)) as (delta @ Q) @ delta
    double step[6];
    for (int i = 0; i < 6; ++i) {
        step[i] = finite_step ? delta[i] : 0.0;
    }
    double quadratic = 0.0;
    for (int j = 0; j < 6; ++j) {
        double column = 0.0;
        for (int i = 0; i < 6; ++i) {
            column += step[i] * metric[6 * i + j];
        }
        quadratic += column * step[j];
    }
    const double rms = sqrt(clamp_min(quadratic, 0.0));
    bool early_now   = early;
    if (visit_count != nullptr) {
        early_now = *visit_count < early_visits;
    } else if (early_device != nullptr) {
        early_now = *early_device;
    }
    const double limit = early_now ? trust_region_px_early : trust_region_px;
    // trust_region's finite: the rms, the step and the metric itself. The metric is checked on its own rather than
    // through the rms (0 * NaN is NaN here, but torch's rule is explicit because a BLAS gemv may skip zero entries).
    bool finite_trust = finite_entry(rms);
    for (int i = 0; i < 6; ++i) {
        finite_trust = finite_trust && finite_entry(step[i]);
    }
    for (int k = 0; k < 36; ++k) {
        finite_trust = finite_trust && finite_entry(metric[k]);
    }
    double scale = rms > limit ? limit / clamp_min(rms, 1.0e-30) : 1.0;
    scale        = finite_trust ? scale : 0.0;
    double clipped[6];
    for (int i = 0; i < 6; ++i) {
        clipped[i] = finite_trust ? step[i] * scale : 0.0;
    }
    const double rms_clipped = finite_trust ? rms * scale : 0.0;

    // compose_row: rotation_6d_to_matrix of the float64 row, t + R tau, R so3_exp(omega), matrix_to_rotation_6d
    row_t old_row[kRowDim];
    double row64[kRowDim];
    for (int k = 0; k < kRowDim; ++k) {
        old_row[k] = row[k];
        row64[k]   = static_cast<double>(old_row[k]);
    }
    double b1[3] = {row64[3] + 1.0, row64[4], row64[5]};
    double a2[3] = {row64[6], row64[7] + 1.0, row64[8]};
    normalize3(b1);
    const double projection = b1[0] * a2[0] + b1[1] * a2[1] + b1[2] * a2[2];
    double b2[3]            = {a2[0] - projection * b1[0], a2[1] - projection * b1[1], a2[2] - projection * b1[2]};
    normalize3(b2);
    const double b3[3]        = {b1[1] * b2[2] - b1[2] * b2[1], b1[2] * b2[0] - b1[0] * b2[2], b1[0] * b2[1] - b1[1] * b2[0]};
    const double* rotation[3] = {b1, b2, b3};

    double new_translation[3];
    for (int i = 0; i < 3; ++i) {
        const double moved = rotation[i][0] * clipped[0] + rotation[i][1] * clipped[1] + rotation[i][2] * clipped[2];
        new_translation[i] = row64[i] + moved;
    }
    // so3_exp(omega): Rodrigues, Taylor terms below theta^2 = 1e-8
    const double* omega          = clipped + 3;
    const double theta2          = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    const bool small             = theta2 < 1.0e-8;
    const double safe            = sqrt(small ? 1.0 : theta2);
    const double sin_coefficient = small ? 1.0 - theta2 / 6.0 : sin(safe) / safe;
    const double cos_coefficient = small ? 0.5 - theta2 / 24.0 : (1.0 - cos(safe)) / (safe * safe);
    const double k[3][3]         = {{0.0, -omega[2], omega[1]}, {omega[2], 0.0, -omega[0]}, {-omega[1], omega[0], 0.0}};
    double exp_omega[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double kk = k[i][0] * k[0][j] + k[i][1] * k[1][j] + k[i][2] * k[2][j];
            exp_omega[i][j] = ((i == j ? 1.0 : 0.0) + sin_coefficient * k[i][j]) + cos_coefficient * kk;
        }
    }
    // the first two rows of R exp(omega), minus the identity's (matrix_to_rotation_6d)
    double candidate64[kRowDim];
    for (int i = 0; i < 3; ++i) {
        candidate64[i] = new_translation[i];
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double entry =
                rotation[i][0] * exp_omega[0][j] + rotation[i][1] * exp_omega[1][j] + rotation[i][2] * exp_omega[2][j];
            candidate64[3 + 3 * i + j] = entry - (i == j ? 1.0 : 0.0);
        }
    }
    row_t candidate[kRowDim];
    bool finite_row = finite_step;
    for (int k_index = 0; k_index < kRowDim; ++k_index) {
        candidate[k_index] = static_cast<row_t>(candidate64[k_index]);
        finite_row         = finite_row && finite_entry(candidate[k_index]);
    }

    for (int i = 0; i < 6; ++i) {
        tail_out[i]     = clipped[i];
        tail_out[6 + i] = delta[i];
    }
    tail_out[12] = scale;
    tail_out[13] = rms_clipped;
    for (int k_index = 0; k_index < kRowDim; ++k_index) {
        const row_t value = finite_row ? candidate[k_index] : old_row[k_index];
        new_row[k_index]  = value;
        if (parameter_row != nullptr) {
            parameter_row[k_index] = value;
        }
    }
    *finite_out = finite_row;
    if (visit_count != nullptr) {
        *visit_count += finite_row ? 1 : 0;
        *skipped += finite_row ? 0 : 1;
    }
}

// `strided_vector` admits a 1-D tensor with any positive element stride (the distance and opacity inputs, read with
// their stride by the reduce kernel); every other input must be contiguous.
void check_pixel_tensor(
    const torch::Tensor& tensor, const char* name, const torch::Tensor& reference, const bool strided_vector = false) {
    TORCH_CHECK(
        tensor.is_cuda(),
        "pose-LM fused reductions: ",
        name,
        " must be a CUDA tensor, got one on ",
        tensor.device(),
        " (the torch path of nurec/utils/pose_lm.py handles CPU stashes)");
    if (strided_vector) {
        TORCH_CHECK(
            tensor.dim() == 1 && tensor.stride(0) >= 1, "pose-LM fused reductions: ", name,
            " must be 1-D with a positive stride, got sizes ", tensor.sizes(), " strides ", tensor.strides());
    } else {
        TORCH_CHECK(tensor.is_contiguous(), "pose-LM fused reductions: ", name, " must be contiguous");
    }
    TORCH_CHECK(
        tensor.scalar_type() == torch::kFloat32,
        "pose-LM fused reductions: ",
        name,
        " must be float32, got ",
        tensor.scalar_type(),
        " (NUREC_POSE_LM_REDUCTIONS=torch selects the torch path)");
    TORCH_CHECK(
        tensor.device() == reference.device(),
        "pose-LM fused reductions: ",
        name,
        " is on ",
        tensor.device(),
        ", the rays on ",
        reference.device());
}

void check_reduction_inputs(
    const torch::Tensor& rays,
    const torch::Tensor& ray_grads,
    const torch::Tensor& rotations_xyzw,
    const torch::Tensor& distance,
    const torch::Tensor& opacity,
    const int64_t width,
    const int64_t height) {
    check_pixel_tensor(rays, "rays", rays);
    check_pixel_tensor(ray_grads, "ray_grads", rays);
    check_pixel_tensor(rotations_xyzw, "rotations_xyzw", rays);
    check_pixel_tensor(distance, "distance", rays, /*strided_vector=*/true);
    check_pixel_tensor(opacity, "opacity", rays, /*strided_vector=*/true);
    TORCH_CHECK(
        width >= 2 && height >= 2, "pose-LM fused reductions: the pixel pitch needs at least a 2x2 grid, got ", width,
        "x", height);
    const int64_t n_pixels = width * height;
    TORCH_CHECK(
        n_pixels <= std::numeric_limits<int32_t>::max(), "pose-LM fused reductions: ", n_pixels, " pixels exceed int32");
    TORCH_CHECK(
        rays.dim() == 2 && rays.size(0) == n_pixels && rays.size(1) == 6, "pose-LM fused reductions: rays have shape ",
        rays.sizes(), ", expected (", n_pixels, ", 6)");
    TORCH_CHECK(
        ray_grads.sizes() == rays.sizes(), "pose-LM fused reductions: ray gradients have shape ", ray_grads.sizes(),
        ", the rays ", rays.sizes());
    TORCH_CHECK(
        rotations_xyzw.dim() == 2 && rotations_xyzw.size(0) == n_pixels && rotations_xyzw.size(1) == 4,
        "pose-LM fused reductions: per-pixel rotations have shape ", rotations_xyzw.sizes(), ", expected (", n_pixels,
        ", 4)");
    TORCH_CHECK(
        distance.dim() == 1 && distance.size(0) == n_pixels, "pose-LM fused reductions: distance has shape ",
        distance.sizes(), ", expected (", n_pixels, ")");
    TORCH_CHECK(
        opacity.dim() == 1 && opacity.size(0) == n_pixels, "pose-LM fused reductions: opacity has shape ",
        opacity.sizes(), ", expected (", n_pixels, ")");
}

int reduction_blocks(const int64_t n_pixels) {
    return static_cast<int>((n_pixels + kThreads - 1) / kThreads);
}

// The seven output tensors of the fused step, either allocated per call or handed in by the caller for reuse across
// steps (PoseLM keeps one set per resolution). The kernels write every element of each before anything reads it, so a
// reused buffer gives the same bytes as a fresh one.
struct StepOutputs {
    torch::Tensor parts;   // (kColumns, blocks) float64, the per-block partial sums
    torch::Tensor out;     // (78,) float64: g, H, Q
    torch::Tensor count;   // () int64
    torch::Tensor ok;      // () bool
    torch::Tensor tail;    // (14,) float64
    torch::Tensor new_row; // (9,) the row's dtype
    torch::Tensor finite;  // () bool
};

void check_workspace_tensor(
    const torch::Tensor& tensor,
    const char* name,
    const c10::Device& device,
    const torch::ScalarType dtype,
    const at::IntArrayRef sizes) {
    TORCH_CHECK(
        tensor.device() == device && tensor.scalar_type() == dtype && tensor.sizes() == sizes && tensor.is_contiguous(),
        "pose-LM workspace: ", name, " must be a contiguous ", dtype, " tensor of sizes ", sizes, " on ", device,
        ", got ", tensor.scalar_type(), " ", tensor.sizes(), " on ", tensor.device());
}

// The reductions' four outputs allocated per call (the tail's three are left undefined; prepare_tail makes them).
StepOutputs fresh_reduction_outputs(const torch::Tensor& rays) {
    const auto f64 = rays.options().dtype(torch::kFloat64);
    StepOutputs outputs;
    outputs.parts = torch::empty({kColumns, reduction_blocks(rays.size(0))}, f64);
    outputs.out   = torch::empty({kOutputs}, f64);
    outputs.count = torch::empty({}, rays.options().dtype(torch::kInt64));
    outputs.ok    = torch::empty({}, rays.options().dtype(torch::kBool));
    return outputs;
}

// The caller's seven reusable outputs, checked against the step's shapes, dtypes and device (rays: the pixel inputs,
// row: the pose offset).
StepOutputs workspace_outputs(
    const std::vector<torch::Tensor>& tensors, const torch::Tensor& rays, const torch::Tensor& row) {
    const int num_blocks = reduction_blocks(rays.size(0));
    TORCH_CHECK(
        tensors.size() == 7,
        "pose-LM workspace: expected 7 tensors (parts, out, count, ok, tail, new_row, finite), got ", tensors.size());
    const c10::Device device = rays.device();
    check_workspace_tensor(tensors[0], "parts", device, torch::kFloat64, {kColumns, num_blocks});
    check_workspace_tensor(tensors[1], "out", device, torch::kFloat64, {kOutputs});
    check_workspace_tensor(tensors[2], "count", device, torch::kInt64, {});
    check_workspace_tensor(tensors[3], "ok", device, torch::kBool, {});
    check_workspace_tensor(tensors[4], "tail", device, torch::kFloat64, {kTailOutputs});
    check_workspace_tensor(tensors[5], "new_row", device, row.scalar_type(), {kRowDim});
    check_workspace_tensor(tensors[6], "finite", device, torch::kBool, {});
    return StepOutputs{tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], tensors[6]};
}

// The reductions' two launches into `outputs` (parts, out, count, ok); `tail` runs on thread 0 of the second
// (NoTail: none). The caller checked the inputs and set the device guard.
template <typename Tail>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> launch_reductions(
    const torch::Tensor& rays,
    const torch::Tensor& ray_grads,
    const torch::Tensor& rotations_xyzw,
    const torch::Tensor& distance,
    const torch::Tensor& opacity,
    const int64_t width,
    const int64_t height,
    const double min_opacity,
    const bool drop_sky,
    const Tail& tail,
    const StepOutputs& outputs) {
    cudaStream_t stream    = at::cuda::getCurrentCUDAStream();
    const int64_t n_pixels = width * height;
    const int num_blocks   = reduction_blocks(n_pixels);

    const torch::Tensor& parts = outputs.parts;
    const torch::Tensor& out   = outputs.out;
    const torch::Tensor& count = outputs.count;
    const torch::Tensor& ok    = outputs.ok;

    // The scalars cast to float32 as torch casts a Python scalar compared with or clamping a float32 tensor.
    pose_lm_reduce_kernel<<<num_blocks, kThreads, 0, stream>>>(
        rays.data_ptr<float>(),
        ray_grads.data_ptr<float>(),
        rotations_xyzw.data_ptr<float>(),
        distance.data_ptr<float>(),
        opacity.data_ptr<float>(),
        distance.stride(0),
        opacity.stride(0),
        static_cast<int>(width),
        static_cast<int>(height),
        n_pixels,
        static_cast<float>(min_opacity),
        static_cast<float>(1.0e-6),
        static_cast<float>(1.0e-12),
        drop_sky,
        num_blocks,
        parts.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    pose_lm_finalize_kernel<Tail><<<1, kFinalizeThreads, 0, stream>>>(
        parts.data_ptr<double>(), num_blocks, n_pixels, out.data_ptr<double>(), count.data_ptr<int64_t>(),
        ok.data_ptr<bool>(), tail);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, count, ok};
}

// The tail's inputs checked against `device` and its outputs allocated there.
struct TailTensors {
    torch::Tensor alpha;   // undefined, or the 0-d float64 alpha
    torch::Tensor early;   // undefined, or the 0-d bool early flag
    torch::Tensor tail;    // (14,) float64
    torch::Tensor new_row; // (9,) the row's dtype
    torch::Tensor finite;  // () bool
    bool in_place;
};

void check_on(const torch::Tensor& tensor, const char* name, const c10::Device& device) {
    TORCH_CHECK(
        tensor.device() == device, "pose-LM tail: ", name, " is on ", tensor.device(), ", the step runs on ", device,
        " (NUREC_POSE_LM_TAIL=torch selects the torch tail)");
    TORCH_CHECK(tensor.is_contiguous(), "pose-LM tail: ", name, " must be contiguous");
}

void check_row(const torch::Tensor& row, const c10::Device& device) {
    check_on(row, "row", device);
    TORCH_CHECK(
        row.dim() == 1 && row.size(0) == kRowDim, "pose-LM tail: the pose offset has shape ", row.sizes(),
        ", expected (", kRowDim, ")");
    TORCH_CHECK(
        row.scalar_type() == torch::kFloat32 || row.scalar_type() == torch::kFloat64,
        "pose-LM tail: the pose offset must be float32 or float64, got ", row.scalar_type());
}

// `reuse`: the tail's three outputs from a checked workspace (nullptr: allocated here).
TailTensors prepare_tail(
    const torch::Tensor& row,
    const PoseLMTailOptions& options,
    const c10::Device& device,
    const StepOutputs* reuse = nullptr) {
    check_row(row, device);
    TailTensors tensors;
    TORCH_CHECK(
        options.alpha.has_value() != options.alpha_tensor.has_value(),
        "pose-LM tail: give alpha as exactly one of a number and a tensor");
    if (options.alpha_tensor.has_value()) {
        tensors.alpha = *options.alpha_tensor;
        check_on(tensors.alpha, "alpha", device);
        TORCH_CHECK(
            tensors.alpha.scalar_type() == torch::kFloat64 && tensors.alpha.numel() == 1,
            "pose-LM tail: an alpha tensor must hold one float64, got ", tensors.alpha.scalar_type(), " ",
            tensors.alpha.sizes());
    }
    const bool any_in_place = options.parameter.has_value() || options.visits.has_value() ||
                              options.skipped_non_finite.has_value();
    tensors.in_place = options.parameter.has_value() && options.visits.has_value() &&
                       options.skipped_non_finite.has_value();
    TORCH_CHECK(
        any_in_place == tensors.in_place,
        "pose-LM tail: in place needs all of parameter, visits and skipped_non_finite");
    TORCH_CHECK(options.early_visits >= 0, "pose-LM tail: early_visits must be >= 0, got ", options.early_visits);
    if (tensors.in_place) {
        TORCH_CHECK(
            !options.early.has_value() && !options.early_tensor.has_value(),
            "pose-LM tail: in place, early is visits[row_index] < early_visits; do not pass it");
        const torch::Tensor& parameter = *options.parameter;
        const torch::Tensor& visits    = *options.visits;
        const torch::Tensor& skipped   = *options.skipped_non_finite;
        check_on(parameter, "parameter", device);
        check_on(visits, "visits", device);
        check_on(skipped, "skipped_non_finite", device);
        TORCH_CHECK(
            parameter.dim() == 2 && parameter.size(1) == kRowDim && parameter.scalar_type() == row.scalar_type(),
            "pose-LM tail: the parameter must be (n_frames, 9) in the row's dtype, got ", parameter.scalar_type(), " ",
            parameter.sizes());
        TORCH_CHECK(
            0 <= options.row_index && options.row_index < parameter.size(0), "pose-LM tail: row ", options.row_index,
            " outside the ", parameter.size(0), " pose offsets");
        TORCH_CHECK(
            row.data_ptr() == parameter.select(0, options.row_index).data_ptr(),
            "pose-LM tail: in place, the row must be parameter[row_index]");
        TORCH_CHECK(
            visits.scalar_type() == torch::kInt64 && visits.dim() == 1 && visits.size(0) == parameter.size(0),
            "pose-LM tail: visits must be int64 (n_frames,), got ", visits.scalar_type(), " ", visits.sizes());
        TORCH_CHECK(
            skipped.scalar_type() == torch::kInt64 && skipped.dim() == 0,
            "pose-LM tail: skipped_non_finite must be an int64 scalar, got ", skipped.scalar_type(), " ",
            skipped.sizes());
    } else {
        TORCH_CHECK(
            options.early.has_value() != options.early_tensor.has_value(),
            "pose-LM tail: give early as exactly one of a bool and a tensor");
        if (options.early_tensor.has_value()) {
            tensors.early = *options.early_tensor;
            check_on(tensors.early, "early", device);
            TORCH_CHECK(
                tensors.early.scalar_type() == torch::kBool && tensors.early.numel() == 1,
                "pose-LM tail: an early tensor must hold one bool, got ", tensors.early.scalar_type(), " ",
                tensors.early.sizes());
        }
    }
    if (reuse != nullptr) {
        tensors.tail    = reuse->tail;
        tensors.new_row = reuse->new_row;
        tensors.finite  = reuse->finite;
        return tensors;
    }
    const auto options64 = row.options().dtype(torch::kFloat64);
    tensors.tail         = torch::empty({kTailOutputs}, options64);
    tensors.new_row      = torch::empty({kRowDim}, row.options());
    tensors.finite       = torch::empty({}, row.options().dtype(torch::kBool));
    return tensors;
}

template <typename row_t>
TailArgs<row_t> tail_args(const torch::Tensor& row, const PoseLMTailOptions& options, const TailTensors& tensors) {
    TailArgs<row_t> args;
    args.kappa                 = options.kappa;
    args.damping               = options.damping;
    args.prior_translation     = options.prior_translation;
    args.prior_rotation        = options.prior_rotation;
    args.trust_region_px       = options.trust_region_px;
    args.trust_region_px_early = options.trust_region_px_early;
    args.alpha                 = options.alpha.value_or(0.0);
    args.alpha_device          = tensors.alpha.defined() ? tensors.alpha.data_ptr<double>() : nullptr;
    args.early                 = options.early.value_or(false);
    args.early_device          = tensors.early.defined() ? tensors.early.data_ptr<bool>() : nullptr;
    args.row                   = row.data_ptr<row_t>();
    args.parameter_row         = tensors.in_place ? options.parameter->select(0, options.row_index).data_ptr<row_t>()
                                                  : nullptr;
    args.visit_count           = tensors.in_place ? options.visits->data_ptr<int64_t>() + options.row_index : nullptr;
    args.skipped               = tensors.in_place ? options.skipped_non_finite->data_ptr<int64_t>() : nullptr;
    args.early_visits          = options.early_visits;
    args.tail_out              = tensors.tail.data_ptr<double>();
    args.new_row               = tensors.new_row.data_ptr<row_t>();
    args.finite_out            = tensors.finite.data_ptr<bool>();
    return args;
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pose_lm_reductions_cuda(
    const torch::Tensor& rays,
    const torch::Tensor& ray_grads,
    const torch::Tensor& rotations_xyzw,
    const torch::Tensor& distance,
    const torch::Tensor& opacity,
    int64_t width,
    int64_t height,
    double min_opacity,
    bool drop_sky) {
    check_reduction_inputs(rays, ray_grads, rotations_xyzw, distance, opacity, width, height);
    at::cuda::CUDAGuard device_guard(rays.device());
    return launch_reductions(
        rays, ray_grads, rotations_xyzw, distance, opacity, width, height, min_opacity, drop_sky, NoTail{},
        fresh_reduction_outputs(rays));
}

std::vector<torch::Tensor> pose_lm_reductions_and_tail_cuda(
    const torch::Tensor& rays,
    const torch::Tensor& ray_grads,
    const torch::Tensor& rotations_xyzw,
    const torch::Tensor& distance,
    const torch::Tensor& opacity,
    int64_t width,
    int64_t height,
    double min_opacity,
    bool drop_sky,
    const torch::Tensor& row,
    const PoseLMTailOptions& options,
    const std::optional<std::vector<torch::Tensor>>& workspace) {
    check_reduction_inputs(rays, ray_grads, rotations_xyzw, distance, opacity, width, height);
    // the row is checked before its dtype is used to check the workspace's new_row
    check_row(row, rays.device());
    const StepOutputs outputs =
        workspace.has_value() ? workspace_outputs(*workspace, rays, row) : fresh_reduction_outputs(rays);
    const TailTensors tensors = prepare_tail(row, options, rays.device(), workspace.has_value() ? &outputs : nullptr);
    at::cuda::CUDAGuard device_guard(rays.device());
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sums;
    AT_DISPATCH_FLOATING_TYPES(row.scalar_type(), "pose_lm_reductions_and_tail", [&] {
        sums = launch_reductions(
            rays, ray_grads, rotations_xyzw, distance, opacity, width, height, min_opacity, drop_sky,
            tail_args<scalar_t>(row, options, tensors), outputs);
    });
    return {std::get<0>(sums), std::get<1>(sums), std::get<2>(sums), tensors.tail, tensors.new_row, tensors.finite};
}

std::vector<torch::Tensor> pose_lm_tail(
    const torch::Tensor& sums, const torch::Tensor& sums_finite, const torch::Tensor& row, const PoseLMTailOptions& options) {
    const c10::Device device = row.device();
    // On the GPU the tail runs only inside the fused reductions (pose_lm_reductions_and_tail_cuda).
    TORCH_CHECK(
        device.is_cpu(), "pose-LM tail: the standalone tail runs on the CPU; on CUDA it is part of the fused reductions "
                         "(fused_reductions_and_tail), the row is on ",
        device);
    check_on(sums, "sums", device);
    check_on(sums_finite, "sums_finite", device);
    TORCH_CHECK(
        sums.scalar_type() == torch::kFloat64 && sums.numel() == kOutputs,
        "pose-LM tail: sums must be the reductions' (78,) float64 g, H, Q, got ", sums.scalar_type(), " ", sums.sizes());
    TORCH_CHECK(
        sums_finite.scalar_type() == torch::kBool && sums_finite.numel() == 1,
        "pose-LM tail: sums_finite must hold one bool, got ", sums_finite.scalar_type(), " ", sums_finite.sizes());
    const TailTensors tensors = prepare_tail(row, options, device);
    AT_DISPATCH_FLOATING_TYPES(row.scalar_type(), "pose_lm_tail", [&] {
        const TailArgs<scalar_t> args = tail_args<scalar_t>(row, options, tensors);
        args(sums.data_ptr<double>(), *sums_finite.data_ptr<bool>());
    });
    return {tensors.tail, tensors.new_row, tensors.finite};
}
