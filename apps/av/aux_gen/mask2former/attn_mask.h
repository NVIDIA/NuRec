// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Workspace bytes attn_mask_fwd needs for (B, Q); 0 for B <= 0 or Q <= 0.
size_t attn_mask_workspace_bytes(int B, int Q);

// Attention mask of a Mask2Former decoder layer: sign of the mask logits E . bilinear(F) at attention resolution.
//   E  [B, Q, C] fp16 mask embeddings
//   F  [B, C, Hf, Wf] fp16 mask features
//   M  [B, Q, Ho * Wo] fp16, 1 where the logit is < 0 (masked), else 0; a row with every position masked is all 0.
//      Fully overwritten; must not overlap an input or ws
//   ws at least attn_mask_workspace_bytes(B, Q) bytes, contents ignored, used until the enqueued work completes
// All tensors are contiguous device memory. The work is enqueued on stream without synchronizing or allocating. The
// output bits depend only on the inputs (not on the GPU or the run). B <= 0 or Q <= 0 does nothing. Limits: C, Hf, Wf,
// Ho, Wo >= 1, Hf * Wf <= INT32_MAX, Ho * Wo <= INT32_MAX - 63, B * Q <= 65535. Returns 0, or 1 if a limit is exceeded or a kernel
// launch failed (cudaGetLastError, which also reports an earlier unchecked error on the device).
int attn_mask_fwd(cudaStream_t stream, __half const* E, __half const* F, __half* M, void* ws, int B, int Q, int C,
                  int Hf, int Wf, int Ho, int Wo);

// Packed form of attn_mask_fwd for the combined TensorRT plugin. Each row owns ceil(Ho * Wo / 32) uint32 words,
// with key k in bit k % 32 of word k / 32. Padding bits are zero. No additional workspace is needed.
int attn_mask_fwd_packed(cudaStream_t stream, __half const* E, __half const* F, uint32_t* mask, int B, int Q, int C,
                         int Hf, int Wf, int Ho, int Wo);
