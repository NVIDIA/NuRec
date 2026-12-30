// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pose_lm_cuda.h"

#include <optional>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// The tail's keyword arguments (bindings.py passes every one by name).
PoseLMTailOptions tail_options(
    double kappa,
    double damping,
    double prior_translation,
    double prior_rotation,
    double trust_region_px,
    double trust_region_px_early,
    std::optional<double> alpha,
    std::optional<torch::Tensor> alpha_tensor,
    std::optional<bool> early,
    std::optional<torch::Tensor> early_tensor,
    std::optional<torch::Tensor> parameter,
    std::optional<torch::Tensor> visits,
    std::optional<torch::Tensor> skipped_non_finite,
    int64_t row_index,
    int64_t early_visits) {
    return PoseLMTailOptions{
        kappa,
        damping,
        prior_translation,
        prior_rotation,
        trust_region_px,
        trust_region_px_early,
        alpha,
        std::move(alpha_tensor),
        early,
        std::move(early_tensor),
        std::move(parameter),
        std::move(visits),
        std::move(skipped_non_finite),
        row_index,
        early_visits};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reductions", &pose_lm_reductions_cuda, "Pose-LM fused per-pixel reductions (CUDA)");
    m.def(
        "tail",
        [](const torch::Tensor& sums,
           const torch::Tensor& sums_finite,
           const torch::Tensor& row,
           double kappa,
           double damping,
           double prior_translation,
           double prior_rotation,
           double trust_region_px,
           double trust_region_px_early,
           std::optional<double> alpha,
           std::optional<torch::Tensor> alpha_tensor,
           std::optional<bool> early,
           std::optional<torch::Tensor> early_tensor,
           std::optional<torch::Tensor> parameter,
           std::optional<torch::Tensor> visits,
           std::optional<torch::Tensor> skipped_non_finite,
           int64_t row_index,
           int64_t early_visits) {
            return pose_lm_tail(
                sums, sums_finite, row,
                tail_options(
                    kappa, damping, prior_translation, prior_rotation, trust_region_px, trust_region_px_early, alpha,
                    std::move(alpha_tensor), early, std::move(early_tensor), std::move(parameter), std::move(visits),
                    std::move(skipped_non_finite), row_index, early_visits));
        },
        "Pose-LM step tail from g, H, Q on the host (CPU tensors; on CUDA the tail is part of reductions_and_tail)",
        py::arg("sums"), py::arg("sums_finite"), py::arg("row"), py::kw_only(), py::arg("kappa"), py::arg("damping"), py::arg("prior_translation"),
        py::arg("prior_rotation"), py::arg("trust_region_px"), py::arg("trust_region_px_early"), py::arg("alpha"),
        py::arg("alpha_tensor"), py::arg("early"), py::arg("early_tensor"), py::arg("parameter"), py::arg("visits"),
        py::arg("skipped_non_finite"), py::arg("row_index"), py::arg("early_visits"));
    m.def(
        "reductions_and_tail",
        [](const torch::Tensor& rays,
           const torch::Tensor& ray_grads,
           const torch::Tensor& rotations_xyzw,
           const torch::Tensor& distance,
           const torch::Tensor& opacity,
           int64_t width,
           int64_t height,
           double min_opacity,
           bool drop_sky,
           const torch::Tensor& row,
           double kappa,
           double damping,
           double prior_translation,
           double prior_rotation,
           double trust_region_px,
           double trust_region_px_early,
           std::optional<double> alpha,
           std::optional<torch::Tensor> alpha_tensor,
           std::optional<bool> early,
           std::optional<torch::Tensor> early_tensor,
           std::optional<torch::Tensor> parameter,
           std::optional<torch::Tensor> visits,
           std::optional<torch::Tensor> skipped_non_finite,
           int64_t row_index,
           int64_t early_visits,
           std::optional<std::vector<torch::Tensor>> workspace) {
            return pose_lm_reductions_and_tail_cuda(
                rays, ray_grads, rotations_xyzw, distance, opacity, width, height, min_opacity, drop_sky, row,
                tail_options(
                    kappa, damping, prior_translation, prior_rotation, trust_region_px, trust_region_px_early, alpha,
                    std::move(alpha_tensor), early, std::move(early_tensor), std::move(parameter), std::move(visits),
                    std::move(skipped_non_finite), row_index, early_visits),
                workspace);
        },
        "Pose-LM fused reductions and step tail in the reductions' two launches (CUDA)",
        py::arg("rays"), py::arg("ray_grads"), py::arg("rotations_xyzw"), py::arg("distance"), py::arg("opacity"),
        py::arg("width"), py::arg("height"), py::arg("min_opacity"), py::arg("drop_sky"), py::arg("row"),
        py::kw_only(), py::arg("kappa"), py::arg("damping"), py::arg("prior_translation"),
        py::arg("prior_rotation"), py::arg("trust_region_px"), py::arg("trust_region_px_early"), py::arg("alpha"),
        py::arg("alpha_tensor"), py::arg("early"), py::arg("early_tensor"), py::arg("parameter"), py::arg("visits"),
        py::arg("skipped_non_finite"), py::arg("row_index"), py::arg("early_visits"), py::arg("workspace"));
}
