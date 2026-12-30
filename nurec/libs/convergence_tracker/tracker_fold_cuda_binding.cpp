// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "tracker_fold_cuda.h"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fold_layers",
        [](const std::vector<std::optional<torch::Tensor>>& visible,
           const std::vector<std::optional<torch::Tensor>>& radii,
           const std::vector<torch::Tensor>& density_logit,
           const std::vector<torch::Tensor>& average,
           const std::vector<double>& alpha,
           bool mask_radii) { tracker_fold_layers_cuda(visible, radii, density_logit, average, alpha, mask_radii); },
        "Convergence tracker: several layers' contributions, opacity inline (one CUDA launch)", py::arg("visible"),
        py::arg("radii"), py::arg("density_logit"), py::arg("average"), py::arg("alpha"), py::kw_only(),
        py::arg("mask_radii"));
    m.def(
        "fold_max_layers", []() { return tracker_fold_max_layers(); }, "The most layers fold_layers takes in one launch");
    m.def(
        "sigmoid", [](const torch::Tensor& density_logit, torch::Tensor out) { tracker_sigmoid_cuda(density_logit, out); },
        "The fold's inline opacity (torch.sigmoid's float order), for its parity test (one launch)",
        py::arg("density_logit"), py::kw_only(), py::arg("out"));
}
