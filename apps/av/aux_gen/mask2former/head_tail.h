// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace m2f_head_tail {

constexpr int kQueries = 100;
constexpr int kClasses = 20;

} // namespace m2f_head_tail

// Mask2Former semantic head tail: out[b,c,y,x] = sum_q cls[b,q,c] * sigmoid(bilinear(mask_pred[b,q])(y,x)), with
// half-pixel bilinear sampling (no antialias), fp16 in, fp32 math and out.
//   mask_pred [B, kQueries, Hm, Wm] fp16, Hm and Wm > 0, base 16-byte aligned
//   cls       [B, kQueries, kClasses] fp16, base 8-byte aligned
//   out       [B, kClasses, Ho, Wo] fp32, base 16-byte aligned, fully overwritten; must not overlap an input
// All tensors are contiguous device memory. The work is enqueued on stream without synchronizing, allocating or
// using a workspace. The output bits depend only on the inputs (not on the GPU or the run). B, Ho or Wo <= 0 does
// nothing. Limits: B * kQueries * Hm * Wm < 2^31, B * kClasses * Ho * Wo < 2^31, and B, Hm, Ho <= 65535. Returns 0,
// or 1 if a kernel launch failed (cudaGetLastError, which also reports an earlier unchecked error on the device).
int head_tail_fwd(cudaStream_t stream, __half const* mask_pred, __half const* cls, float* out, int B, int Hm, int Wm,
                  int Ho, int Wo);
