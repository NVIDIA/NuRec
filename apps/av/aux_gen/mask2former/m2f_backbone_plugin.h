// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <NvInferRuntime.h>
#include <cuda_runtime.h>

namespace backbone_fusions {
constexpr int kMaxBatch         = 5;
constexpr int kMaxSequence      = 4096;
constexpr int kEmbedding        = 1024;
constexpr int kHeads            = 16;
constexpr int kHeadDimension    = kEmbedding / kHeads;
constexpr char kPluginVersion[] = "1";

// These are the SM8x and SM90 kernel families present in the pinned FA3 source.
// SM90 uses architecture-specific instructions; do not assume forward compatibility.
inline bool supported_device(cudaDeviceProp const& device) {
    int sm = device.major * 10 + device.minor;
    return sm == 80 || sm == 86 || sm == 87 || sm == 89 || sm == 90;
}

inline bool valid_activation(nvinfer1::Dims const& dims, int channels) {
    return dims.nbDims == 3 && dims.d[0] > 0 && dims.d[0] <= kMaxBatch && dims.d[1] > 0 && dims.d[1] <= kMaxSequence && dims.d[2] == channels;
}

inline bool half_linear(nvinfer1::PluginTensorDesc const& tensor) {
    return tensor.type == nvinfer1::DataType::kHALF && tensor.format == nvinfer1::TensorFormat::kLINEAR;
}

inline bool valid_output(nvinfer1::PluginTensorDesc const& output, nvinfer1::Dims const& input, int channels) {
    return half_linear(output) && valid_activation(output.dims, channels) && output.dims.d[0] == input.d[0] && output.dims.d[1] == input.d[1];
}
} // namespace backbone_fusions
