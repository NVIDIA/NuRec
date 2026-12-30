// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstddef>
#include <cuda_runtime.h>

namespace backbone_fusions {
// Runtime backend ABI v1: linear FP16 QKV[B,S,3072] -> output[B,S,1024],
// 16 heads, head dimension 64, scale 1/8, dense/noncausal, no dropout.
// 1<=B<=5, 1<=S<=4096. Borrow all pointers; write every output; enqueue only
// on the supplied stream without allocation or synchronization. Nonzero fails.
// The plugin retains the library for its execution-context lifetime. A backend
// must fit the workspace reserved by the generic plugin or is rejected.
struct AttentionBackendV1 {
    size_t struct_size;
    bool (*supports)(int sm) noexcept;
    size_t (*workspace_size)(int batch, int sequence) noexcept;
    int (*enqueue)(void const* qkv, void* output, void* workspace, int batch, int sequence,
                   int sm, int multiprocessors, cudaStream_t stream) noexcept;
};
using GetAttentionBackendV1 = AttentionBackendV1 const* (*)() noexcept;
} // namespace backbone_fusions
