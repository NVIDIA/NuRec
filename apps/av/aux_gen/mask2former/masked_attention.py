# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic masked cross-attention of the Mask2Former decoder."""

import importlib

from typing import Any

import torch


_native: Any = importlib.import_module("apps.av.aux_gen.mask2former.libm2f_masked_attention_cc")


def masked_cross_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return softmax(q k^T + mask) v for the decoder's 8 heads, 100 queries and head width 32.

    Inference only: no autograd graph is recorded.

    Args:
        q: Contiguous CUDA fp16 [B,8,100,32] queries, already scaled by 1/sqrt(32).
        k: Contiguous CUDA fp16 [B,8,L,32] keys.
        v: Contiguous CUDA fp16 [B,8,L,32] values.
        mask: Contiguous CUDA bool [B,100,L]; True excludes the key for every head.

    Returns:
        fp16 [B,8,100,32]; rows whose keys are all masked are zero. The result is bit-identical run to run and
        across GPU generations: fp32 math with a fixed reduction order and no tensor cores.
    """
    out = torch.empty_like(q)
    _native.masked_cross_attention_out(q, k, v, mask, out)
    return out
