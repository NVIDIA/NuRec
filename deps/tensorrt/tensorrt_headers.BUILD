# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("@rules_cc//cc:defs.bzl", "cc_library")

# C++ API headers of the TensorRT release the tensorrt-cu12 wheels pin, for plugin libraries that
# TensorRT loads at runtime (no link against libnvinfer).
cc_library(
    name = "headers",
    hdrs = glob(["include/NvInfer*.h"]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)
