// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional FA3 implementation of the versioned packed-QKV attention ABI.
#include "apps/av/aux_gen/mask2former/m2f_attention_backend.h"
#include "apps/av/aux_gen/mask2former/m2f_backbone_plugin.h"
#include "flash_fwd_launch_template.h"
#include <exception>
using namespace backbone_fusions;
namespace {
constexpr int H = kHeads, D = kHeadDimension, C = kEmbedding;
bool supports(int sm) noexcept {
    return sm == 80 || sm == 86 || sm == 87 || sm == 89 || sm == 90;
}
size_t workspace(int batch, int sequence) noexcept {
    return size_t(batch) * sequence * H * sizeof(float);
}
int launch(void const* qkv, void* output, void* work, int b, int s, int sm, int multiprocessors, cudaStream_t stream) {
    Flash_fwd_params p{};
    auto* base        = static_cast<cutlass::half_t*>(const_cast<void*>(qkv));
    p.q_ptr           = base;
    p.k_ptr           = base + C;
    p.v_ptr           = base + 2 * C;
    p.o_ptr           = output;
    p.softmax_lse_ptr = work;
    p.b = p.b_k = b;
    p.h = p.h_k = H;
    p.d = p.dv = p.d_rounded = p.dv_rounded = D;
    p.seqlen_q = p.seqlen_k = s;
    p.total_q = p.total_k = b * s;
    p.seqlen_q_rounded = p.seqlen_k_rounded = ((s + 127) / 128) * 128;
    p.q_row_stride = p.k_row_stride = p.v_row_stride = 3 * C;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = D;
    p.q_batch_stride = p.k_batch_stride = p.v_batch_stride = int64_t(s) * 3 * C;
    p.v_dim_stride                                         = 1;
    p.o_row_stride                                         = C;
    p.o_head_stride                                        = D;
    p.o_batch_stride                                       = int64_t(s) * C;
    p.scale_softmax                                        = 0.125f;
    p.num_splits                                           = 1;
    p.window_size_left = p.window_size_right = -1;
    p.arch                                   = sm;
    p.num_sm                                 = multiprocessors;
    p.p_dropout = p.rp_dropout = 1.f;
    // Match upstream ARCH_SWITCH: SM80/87 and SM86/89 use their respective
    // Ampere specializations. Hopper uses its native persistent scheduler.
    if (p.arch == 90) {
        run_flash_fwd<90, 64, 64, 1, cutlass::half_t, cutlass::half_t,
                      false, false, false, false, false, false, false, false, false, false>(p, stream);
    } else if (p.arch == 86 || p.arch == 89) {
        run_flash_fwd<86, 64, 64, 1, cutlass::half_t, cutlass::half_t,
                      false, false, false, false, false, false, false, false, false, false>(p, stream);
    } else {
        run_flash_fwd<80, 64, 64, 1, cutlass::half_t, cutlass::half_t,
                      false, false, false, false, false, false, false, false, false, false>(p, stream);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
}

int enqueue(void const* qkv, void* output, void* work, int b, int s, int sm, int multiprocessors, cudaStream_t stream) noexcept {
    try {
        return launch(qkv, output, work, b, s, sm, multiprocessors, stream);
    } catch (...) {
        return 1;
    }
}
AttentionBackendV1 const backend{sizeof(AttentionBackendV1), supports, workspace, enqueue};
} // namespace
extern "C" __attribute__((visibility("default"))) AttentionBackendV1 const* nurec_m2f_attention_backend_v1() noexcept {
    return &backend;
}
