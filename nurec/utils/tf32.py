# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


@contextmanager
def enable_tf32(device: torch.device, *, cudnn: bool = False) -> Iterator[None]:
    """Enable TF32 matmul on Ampere or newer, optionally including cuDNN.

    Restore the previous process-wide settings on exit. Callers must serialize
    this scope with other accelerator dispatches that depend on those settings.
    """
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(device)[0] < 8:
        yield
        return

    matmul = torch.get_float32_matmul_precision()
    previous_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("high")
        if cudnn:
            torch.backends.cudnn.allow_tf32 = True
        yield
    finally:
        torch.set_float32_matmul_precision(matmul)
        if cudnn:
            torch.backends.cudnn.allow_tf32 = previous_cudnn
