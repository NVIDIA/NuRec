# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test helper: run the deterministic Mask2Former decoder attention-mask kernel on torch tensors."""

import importlib

from typing import Any

import torch


_native: Any = importlib.import_module("apps.av.aux_gen.mask2former.libm2f_attn_mask_cc")


def attention_mask(embed: torch.Tensor, features: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Return the attention mask ``sigmoid(embed . bilinear(features)) < 0.5`` at ``out_h`` x ``out_w``.

    Inference only: no autograd graph is recorded.

    Args:
        embed: Contiguous CUDA fp16 [B,Q,C] mask embeddings.
        features: Contiguous CUDA fp16 [B,C,Hf,Wf] mask features, pooled with a half-pixel bilinear resize.
        out_h: Mask height.
        out_w: Mask width.

    Returns:
        fp16 [B,Q,out_h*out_w], 1 where the logit is negative; rows with every position masked are all 0. The result
        is bit-identical run to run and across GPU generations: fp32 math with a fixed order and no tensor cores.
    """
    out = torch.empty((embed.shape[0], embed.shape[1], out_h * out_w), dtype=torch.float16, device=embed.device)
    _native.attention_mask_out(embed, features, out_h, out_w, out)
    return out
