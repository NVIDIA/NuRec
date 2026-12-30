// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <torch/extension.h>

#include <optional>
#include <vector>

/*!
 * The convergence tracker's per-step fold as one fused kernel launch (nurec/systems/convergence_tracker.py).
 *
 * Every input is a CUDA tensor on one device. A wrong dtype or a CPU tensor is refused with a message that names the
 * tensor and NUREC_TRACKER_FOLD=torch (the tracker's torch fold); a wrong shape, a non-contiguous output or a mixed
 * device is refused naming the tensor.
 */

/*!
 * The fold of up to tracker_fold_max_layers() layers in one launch. Per layer k: average[k] [N_k] float32 contiguous
 * (lerped in place with alpha[k]); density_logit[k] [N_k] float32 (any stride; the opacity is torch.sigmoid of it,
 * computed inline in torch's float order); visible[k] [N_k] bool and radii[k] [N_k] (int32, int64 or float32, one dtype
 * for every rendered layer), both None when the layer was not rendered (folded as an empty mask with zero radii); with
 *  * mask_radii the radius of a row outside the mask is zeroed first. One launch.
 */
void tracker_fold_layers_cuda(
    const std::vector<std::optional<torch::Tensor>>& visible,
    const std::vector<std::optional<torch::Tensor>>& radii,
    const std::vector<torch::Tensor>& density_logit,
    const std::vector<torch::Tensor>& average,
    const std::vector<double>& alpha,
    bool mask_radii);

/*! The most layers tracker_fold_layers_cuda folds in one launch. */
int64_t tracker_fold_max_layers();

/*!
 * out[N] (float32, contiguous) = the fold's inline opacity of density_logit[N] (float32, contiguous), for its parity
 * test against torch.sigmoid. One launch.
 */
void tracker_sigmoid_cuda(const torch::Tensor& density_logit, torch::Tensor& out);
