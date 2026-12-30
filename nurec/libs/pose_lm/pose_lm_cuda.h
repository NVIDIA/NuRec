// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <torch/extension.h>

#include <optional>
#include <tuple>
#include <vector>

/*!
 * Fused per-pixel reductions of the pose-LM step (nurec/utils/pose_lm.py).
 *
 * One pass over the frame's pixels computes, exactly as the torch path of nurec/utils/pose_lm.py defines them:
 *   g = sum_p w_p g_p (6), H = n sum_p w_p g_p g_p^T (6 x 6), the pixel-motion metric Q (6 x 6), the count of pixels
 *   with nonzero weight, and whether g, H and Q are all finite.
 *
 * @param rays            [N, 6] float32 world origin and unit direction per pixel (row-major y * width + x)
 * @param ray_grads       [N, 6] float32 dL/d(origin, direction)
 * @param rotations_xyzw  [N, 4] float32 per-pixel camera-to-world rotation, XYZW quaternion (normalised here)
 * @param distance        [N] float32 rendered (opacity-weighted) hit distance (any positive stride: a channel view
 *                        of the renderer's packed output is read in place)
 * @param opacity         [N] float32 rendered opacity (any positive stride)
 * @param width, height   the pixel grid (N == width * height, both at least 2)
 * @param min_opacity     pixels below this opacity (or with distance <= 0) have no surface
 * @param drop_sky        pixels without a surface get weight 0 in g and H (else every pixel has weight 1)
 * @return (out [78] float64 = g (6), H (36, row-major), Q (36, row-major); count [] int64; finite [] bool)
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pose_lm_reductions_cuda(
    const torch::Tensor& rays,
    const torch::Tensor& ray_grads,
    const torch::Tensor& rotations_xyzw,
    const torch::Tensor& distance,
    const torch::Tensor& opacity,
    int64_t width,
    int64_t height,
    double min_opacity,
    bool drop_sky);

/*!
 * The tail of the pose-LM step: from g, H, Q to the written pose offset, as lm_update_from_stash's torch
 * tail in nurec/utils/pose_lm.py computes it:
 *   M = kappa H + damping diag(kappa H) + P;  delta = -alpha M^-1 g (LU with partial pivoting, an exactly singular
 *   pivot gives an all-NaN solve);  finite = finite(g, H, Q) and finite(delta);  the trust region on
 *   sqrt(delta^T Q delta) with tau = trust_region_px_early when early, else trust_region_px (scale 0 and a zero step
 *   when the rms, the step or Q is not finite);  compose_row of the
 *   clipped step;  finite &= finite(candidate);  new_row = finite ? candidate : row.
 *
 * Settings (scalars): kappa, damping, the prior's diagonal entries prior_translation (x3) and prior_rotation (x3) as
 * prior_matrix forms them, trust_region_px, trust_region_px_early; alpha either a host scalar (alpha) or a CUDA/CPU
 * float64 0-d tensor (alpha_tensor), exactly one of the two.
 *
 * early: exactly one of a host bool (early), a bool 0-d tensor on the row's device (early_tensor), or, in place,
 * visits[row_index] < early_visits.
 *
 * In place (parameter, visits, skipped_non_finite all given, or none): row must be parameter[row_index]; the kernel
 * writes new_row into it, adds finite to visits[row_index] and !finite to skipped_non_finite (int64), as PoseLM.step
 * does with torch ops. The caller bumps the parameter's autograd version.
 *
 * @return (tail [14] float64 = delta clipped (6), delta unclipped (6), trust_scale, rms_px; new_row [9] in the row's
 *         dtype; finite [] bool)
 */
struct PoseLMTailOptions {
    double kappa;
    double damping;
    double prior_translation;
    double prior_rotation;
    double trust_region_px;
    double trust_region_px_early;
    std::optional<double> alpha;
    std::optional<torch::Tensor> alpha_tensor;
    std::optional<bool> early;
    std::optional<torch::Tensor> early_tensor;
    std::optional<torch::Tensor> parameter;
    std::optional<torch::Tensor> visits;
    std::optional<torch::Tensor> skipped_non_finite;
    int64_t row_index;
    int64_t early_visits;
};

/*!
 * The tail alone on (sums [78] float64 = g, H, Q as pose_lm_reductions_cuda returns them; sums_finite [] bool) and the
 * pose offset [9] (float32 or float64), on the host on CPU tensors only: the CPU tests of the algorithm the fused
 * reductions run at the end of their cross-block kernel (pose_lm_reductions_and_tail_cuda).
 */
std::vector<torch::Tensor> pose_lm_tail(
    const torch::Tensor& sums, const torch::Tensor& sums_finite, const torch::Tensor& row, const PoseLMTailOptions& options);

/*!
 * pose_lm_reductions_cuda followed by the tail in the same two launches (the tail runs at the end of the reductions'
 * cross-block kernel). Returns (out, count, sums_finite, tail, new_row, finite).
 *
 * workspace: none (every output allocated per call) or seven contiguous tensors on the rays' device the step writes
 * instead of allocating: parts [45, ceil(N / 256)] float64, out [78] float64, count [] int64, sums_finite [] bool,
 * tail [14] float64, new_row [9] in the row's dtype, finite [] bool. The returned tensors are then those (views of them). Every element is written before it is read.
 */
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
    const std::optional<std::vector<torch::Tensor>>& workspace);
