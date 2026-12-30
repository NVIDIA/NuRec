// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "apps/av/aux_gen/mask2former/masked_attention.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <limits>

namespace {
constexpr int64_t kHeads   = m2f_xattn::kHeads;
constexpr int64_t kQueries = m2f_xattn::kQueries;
constexpr int64_t kDim     = m2f_xattn::kHeadDim;

// Inference-only CUDA entry point: contiguous fp16 q [B,8,100,32], k/v [B,8,L,32], bool mask [B,100,L] -> fp16 out.
void masked_cross_attention_out(at::Tensor const& q, at::Tensor const& k, at::Tensor const& v, at::Tensor const& mask,
                                at::Tensor const& out) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.is_contiguous() && q.dim() == 4 &&
                    q.size(1) == kHeads && q.size(2) == kQueries && q.size(3) == kDim,
                "q must be contiguous CUDA fp16 [B,8,100,32]");
    int64_t const B = q.size(0);
    int64_t const L = k.dim() == 4 ? k.size(2) : -1;
    for (auto const* t : {&k, &v}) {
        TORCH_CHECK(t->device() == q.device() && t->scalar_type() == at::kHalf && t->is_contiguous() &&
                        t->sizes() == at::IntArrayRef({B, kHeads, L, kDim}),
                    "k and v must be contiguous fp16 [B,8,L,32] on the q device");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->const_data_ptr()) % 16 == 0, "k and v must be 16-byte aligned");
    }
    TORCH_CHECK(mask.device() == q.device() && mask.scalar_type() == at::kBool && mask.is_contiguous() &&
                    mask.sizes() == at::IntArrayRef({B, kQueries, L}),
                "mask must be contiguous bool [B,100,L] on the q device");
    TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kHalf && out.is_contiguous() &&
                    out.sizes() == q.sizes(),
                "invalid output");
    TORCH_CHECK(L <= std::numeric_limits<int>::max() / kQueries &&
                    B * kHeads <= std::numeric_limits<int>::max() / kQueries / std::max<int64_t>(L, 1),
                "unsupported size");
    c10::cuda::CUDAGuard guard(q.device());
    auto workspace = at::empty({static_cast<int64_t>(xattn_workspace_bytes(static_cast<int>(B), static_cast<int>(L)))},
                               q.options().dtype(at::kByte));
    TORCH_CHECK(xattn_fwd(at::cuda::getCurrentCUDAStream(), reinterpret_cast<__half const*>(q.const_data_ptr()),
                          reinterpret_cast<__half const*>(k.const_data_ptr()),
                          reinterpret_cast<__half const*>(v.const_data_ptr()),
                          reinterpret_cast<uint8_t const*>(mask.const_data_ptr()), kQueries * L,
                          reinterpret_cast<__half*>(out.mutable_data_ptr()), workspace.mutable_data_ptr(),
                          static_cast<int>(B), static_cast<int>(L)) == 0,
                "masked cross-attention launch failed");
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("masked_cross_attention_out", &masked_cross_attention_out);
}
