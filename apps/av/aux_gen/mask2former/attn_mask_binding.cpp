// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "apps/av/aux_gen/mask2former/attn_mask.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <limits>

namespace {
// Inference-only CUDA entry point: contiguous fp16 E [B,Q,C], F [B,C,Hf,Wf] -> fp16 out [B,Q,out_h*out_w].
void attention_mask_out(at::Tensor const& E, at::Tensor const& F, int64_t out_h, int64_t out_w, at::Tensor const& out) {
    TORCH_CHECK(E.is_cuda() && E.scalar_type() == at::kHalf && E.is_contiguous() && E.dim() == 3,
                "E must be contiguous CUDA fp16 [B,Q,C]");
    int64_t const B = E.size(0), Q = E.size(1), C = E.size(2);
    TORCH_CHECK(F.device() == E.device() && F.scalar_type() == at::kHalf && F.is_contiguous() && F.dim() == 4 &&
                    F.size(0) == B && F.size(1) == C,
                "F must be contiguous fp16 [B,C,Hf,Wf] on the E device");
    TORCH_CHECK(out.device() == E.device() && out.scalar_type() == at::kHalf && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({B, Q, out_h * out_w}),
                "invalid output");
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    TORCH_CHECK(B <= kIntMax && Q <= kIntMax && C <= kIntMax && F.size(2) <= kIntMax && F.size(3) <= kIntMax &&
                    out_h <= kIntMax && out_w <= kIntMax,
                "unsupported size");
    c10::cuda::CUDAGuard guard(E.device());
    auto workspace = at::empty({static_cast<int64_t>(attn_mask_workspace_bytes(static_cast<int>(B), static_cast<int>(Q)))},
                               E.options().dtype(at::kByte));
    TORCH_CHECK(attn_mask_fwd(at::cuda::getCurrentCUDAStream(), reinterpret_cast<__half const*>(E.const_data_ptr()),
                              reinterpret_cast<__half const*>(F.const_data_ptr()),
                              reinterpret_cast<__half*>(out.mutable_data_ptr()), workspace.mutable_data_ptr(),
                              static_cast<int>(B), static_cast<int>(Q), static_cast<int>(C), static_cast<int>(F.size(2)),
                              static_cast<int>(F.size(3)), static_cast<int>(out_h), static_cast<int>(out_w)) == 0,
                "attention mask launch failed or unsupported size");
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attention_mask_out", &attention_mask_out);
}
