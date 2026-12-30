// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>

// Inputs and Python-allocated outputs are contiguous tensors on one CUDA device:
// float32 values, int32 track IDs and int64 metadata. Outputs must not alias inputs.
// The caller supplies valid track IDs and packed knot intervals. Uses the current stream.
// quaternion_offsets are XYZW offsets from the identity quaternion [0, 0, 0, 1].
// return_offsets subtracts input positions from the transformed output.
void transform_forward(const at::Tensor& positions, const at::Tensor& logits,
                       const at::Tensor& rotation_6d, const at::Tensor& translations,
                       const at::Tensor& track_ids, const at::Tensor& track_start_timestamps_us,
                       const at::Tensor& track_end_timestamps_us, const at::Tensor& track_num_knots,
                       const at::Tensor& track_knot_offsets, const at::Tensor& query_timestamps_us,
                       const at::Tensor& transformed_positions,
                       const at::Tensor& quaternion_offsets, bool return_offsets);

// Gradient outputs are Python-allocated and must not alias any inputs or each
// other. grad_positions/grad_logits are overwritten; grad_rotation_6d and
// grad_translations must be zero-initialized for atomic accumulation.
void transform_backward(const at::Tensor& positions, const at::Tensor& logits,
                        const at::Tensor& rotation_6d, const at::Tensor& translations,
                        const at::Tensor& track_ids, const at::Tensor& track_start_timestamps_us,
                        const at::Tensor& track_end_timestamps_us, const at::Tensor& track_num_knots,
                        const at::Tensor& track_knot_offsets, const at::Tensor& query_timestamps_us,
                        const at::Tensor& grad_transformed_positions,
                        const at::Tensor& grad_quaternion_offsets,
                        const at::Tensor& grad_positions, const at::Tensor& grad_logits,
                        const at::Tensor& grad_rotation_6d, const at::Tensor& grad_translations, bool return_offsets);
