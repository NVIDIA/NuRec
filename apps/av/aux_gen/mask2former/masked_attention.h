// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace m2f_xattn {

// The one decoder shape xattn_fwd implements.
constexpr int kHeads   = 8;
constexpr int kQueries = 100;
constexpr int kHeadDim = 32;

} // namespace m2f_xattn

// Workspace bytes xattn_fwd needs for (B, L); a pure function of (B, L), 0 for B <= 0. Not monotonic in L (the key
// chunk size grows in steps), so a caller sizing for a range of L takes the maximum over that range.
size_t xattn_workspace_bytes(int B, int L);

// Masked cross-attention of the Mask2Former decoder, out = softmax(q k^T + mask) v, fp16 in and out, fp32 math.
//   q    [B, kHeads, kQueries, kHeadDim] fp16, already scaled by 1/sqrt(kHeadDim)
//   k, v [B, kHeads, L, kHeadDim] fp16, base 16-byte aligned
//   mask [B][kQueries][L] bytes, rows L bytes apart, batches mask_bstride bytes apart; non-zero excludes the key for
//        every head
//   out  [B, kHeads, kQueries, kHeadDim] fp16, fully overwritten; must not overlap an input or ws
//   ws   at least xattn_workspace_bytes(B, L) bytes, 16-byte aligned, contents ignored, used until the enqueued work
//        completes
// All tensors are contiguous device memory. The work is enqueued on stream without synchronizing or allocating. Rows
// whose keys are all masked, and L == 0, produce zeros; B <= 0 does nothing. The output bits depend only on the
// inputs (not on the GPU or the run). Limits: B * kHeads <= INT32_MAX / kQueries / L. Returns 0, or 1 if a kernel
// launch failed (cudaGetLastError, which also reports an earlier unchecked error on the device).
int xattn_fwd(cudaStream_t stream, __half const* q, __half const* k, __half const* v, uint8_t const* mask,
              int64_t mask_bstride, __half* out, void* ws, int B, int L);

// Same attention as xattn_fwd with a contiguous [B, kQueries, ceil(L / 32)] packed mask. A set bit excludes its key
// for every head. Key k is bit k % 32 of word k / 32. Unused bits in each row's last word must be zero.
int xattn_fwd_packed(cudaStream_t stream, __half const* q, __half const* k, __half const* v, uint32_t const* mask,
                     __half* out, void* ws, int B, int L);
