// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "trt_packed_reader.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
PYBIND11_MODULE(_trt_engine_pack, m) {
    // TensorRT registers the base type before this module is imported. Both
    // bindings use pybind11 ABI v4; read/seek dispatch remains entirely native.
    py::module_::import("tensorrt");
    // A separate read-only view supports verification/export. The streaming
    // reader deliberately has no buffer protocol, so TensorRT chooses streaming.
    py::class_<engine_pack::MappedView>(m, "MappedView", py::buffer_protocol())
        .def(py::init<std::string const&, std::string_view, std::vector<std::string> const&>(), py::arg("archive"), py::arg("engine"), py::arg("bases") = std::vector<std::string>{})
        .def_buffer([](engine_pack::MappedView& view) {
            return py::buffer_info(view.data(), static_cast<py::ssize_t>(view.size()));
        });
    py::class_<nvinfer1::IStreamReaderV2> stream_reader_base(m, "_IStreamReaderV2", py::module_local());
    py::class_<engine_pack::TensorRTReader, nvinfer1::IStreamReaderV2>(m, "TensorRTReader")
        .def(py::init<std::string const&, std::string_view, std::vector<std::string> const&>(), py::arg("archive"), py::arg("engine"), py::arg("bases") = std::vector<std::string>{})
        .def_readonly("read_calls", &engine_pack::TensorRTReader::calls)
        .def_readonly("device_reads", &engine_pack::TensorRTReader::device_reads);
}
