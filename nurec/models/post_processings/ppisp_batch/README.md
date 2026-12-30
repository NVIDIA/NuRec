<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Batched PPISP inference

The forward math header `ppisp_math.cuh` comes from
[nv-tlabs/ppisp](https://github.com/nv-tlabs/ppisp/tree/e963ed1549bae89f4c653f6cc08d62effee36eb1),
commit `e963ed1549bae89f4c653f6cc08d62effee36eb1` (PPISP 1.2.0).
Only whitespace formatting differs from that upstream header. Its copyright and
Apache-2.0 notice remain intact, and `LICENSE` is an exact copy of the upstream
license. `VENDORED_SOURCE.json` records the original paths, revision and raw-file
SHA256 hashes for both the upstream and in-tree files.

This copied source is separate from the installed PPISP wheel. NuRec currently
pins `ppisp==1.3.0+gita247368pt2.11.0cu128sm80to120ptx100` in `pyproject.toml` and the
resolved requirement files. The installed package remains the implementation for
single-camera rendering and training; its version is not the copied header's
version. The `ppisp_batch_test` target compares the batched implementation with
that installed package.

The NuRec launcher adds a camera dimension and per-camera pixel layout to the
copied forward math and enables CUDA fast math. It supports inference without an
active trained controller, including learned training-frame corrections and
novel-view identity exposure/color corrections.

The generated `THIRD_PARTY_NOTICES.md` lists the copied source as
`ppisp_math` and the installed wheel separately as `ppisp`.
