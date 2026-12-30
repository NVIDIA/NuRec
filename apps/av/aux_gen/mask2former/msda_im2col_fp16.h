// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace msda {

// The one shape msda_im2col_fp16_forward implements.
constexpr int32_t kHeads{8};
constexpr int32_t kChannels{32}; // per head
constexpr int32_t kLevels{3};
constexpr int32_t kPoints{4}; // per level

} // namespace msda

// fp16 forward of TensorRT's MultiscaleDeformableAttnPlugin_TRT version 1 for msda::kHeads heads of msda::kChannels
// channels, msda::kLevels levels and msda::kPoints points; the output has the same bits as TensorRT's built-in kernel.
//   value           [batch, spatialSize, kHeads, kChannels]
//   spatialShapes   [kLevels, 2] (H, W) of each level, device memory
//   levelStartIndex [kLevels], first pixel of each level in value, device memory
//   samplingLoc     [batch, numQuery, kHeads, kLevels, kPoints, 2] (x, y), normalized to [0, 1]
//   attnWeight      [batch, numQuery, kHeads, kLevels, kPoints]
//   output          [batch, numQuery, kHeads, kChannels], every element written
// All tensors are contiguous; value, samplingLoc and output are 16-byte aligned. batch * spatialSize * kHeads *
// kChannels and batch * numQuery * kHeads * kChannels must not exceed INT32_MAX (the index range of the built-in
// kernel). The kernel is enqueued on stream without synchronizing or allocating. Returns 0, or 1 if the launch
// failed (message on stderr).
int32_t msda_im2col_fp16_forward(cudaStream_t stream, __half const* value, int32_t const* spatialShapes,
                                 int32_t const* levelStartIndex, __half const* samplingLoc, __half const* attnWeight,
                                 __half* output, int32_t batch, int32_t spatialSize, int32_t numQuery);
