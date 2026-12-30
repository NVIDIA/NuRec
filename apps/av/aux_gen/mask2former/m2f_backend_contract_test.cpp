// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fault injection for runtime backend admission and selected-backend failure.
#include "apps/av/aux_gen/mask2former/m2f_attention_backend.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
using namespace backbone_fusions;
namespace {
bool fault(char const* name) noexcept {
    char const* requested = std::getenv("NUREC_FA3_TEST_FAILURE");
    return requested && !std::strcmp(requested, name);
}
bool supports(int) noexcept {
    return !fault("sm");
}
size_t workspace(int, int) noexcept {
    return fault("workspace") ? SIZE_MAX : fault("small-shape") ? 1024 * 1024
                                                                : 0;
}
int enqueue(void const*, void*, void*, int, int, int, int, cudaStream_t) noexcept { // NOSONAR - signature fixed by the AttentionBackendV1 C ABI
    return 1;
}
AttentionBackendV1 const good{sizeof(AttentionBackendV1), supports, workspace, enqueue};
AttentionBackendV1 const bad{sizeof(AttentionBackendV1) - 1, supports, workspace, enqueue};
} // namespace
extern "C" __attribute__((visibility("default"))) AttentionBackendV1 const* nurec_m2f_attention_backend_v1() noexcept {
    return fault("abi") ? &bad : &good;
}
