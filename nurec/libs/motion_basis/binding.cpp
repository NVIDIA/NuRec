// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "transform.h"

#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.def("transform_forward", &transform_forward,
          py::arg("positions"), py::arg("logits"), py::arg("rotations"), py::arg("translations"),
          py::arg("track_ids"), py::arg("starts"), py::arg("ends"), py::arg("counts"),
          py::arg("offsets"), py::arg("query"), py::arg("transformed_positions"), py::arg("quaternion_offsets"), py::arg("return_offsets"));
    m.def("transform_backward", &transform_backward,
          py::arg("positions"), py::arg("logits"), py::arg("rotations"), py::arg("translations"),
          py::arg("track_ids"), py::arg("starts"), py::arg("ends"), py::arg("counts"),
          py::arg("offsets"), py::arg("query"), py::arg("grad_transformed_positions"), py::arg("grad_quaternion_offsets"),
          py::arg("grad_positions"), py::arg("grad_logits"), py::arg("grad_rotations"), py::arg("grad_translations"), py::arg("return_offsets"));
}
