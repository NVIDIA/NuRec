// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

torch::Tensor ppisp_camera_batch_forward(
    const torch::Tensor& exposure, const torch::Tensor& vignetting,
    const torch::Tensor& color, const torch::Tensor& crf,
    const torch::Tensor& rgb, const torch::Tensor& metadata, int64_t max_pixels);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &ppisp_camera_batch_forward, "Batched camera PPISP inference (CUDA)");
}
