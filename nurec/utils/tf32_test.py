# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from nurec.utils.tf32 import enable_tf32


@pytest.mark.parametrize(
    ("device", "available", "major", "cudnn", "fail"),
    [
        ("cuda:1", True, 8, False, False),
        ("cuda:1", True, 8, True, True),
        ("cuda:1", True, 7, True, False),
        ("cuda:1", False, 8, True, False),
        ("cpu", True, 8, True, False),
    ],
)
def test_enable_tf32(device: str, available: bool, major: int, cudnn: bool, fail: bool) -> None:
    target = torch.device(device)
    supported = target.type == "cuda" and available and major >= 8
    starting_precision = "medium" if fail else "highest"
    previous_matmul = torch.get_float32_matmul_precision()
    previous_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision(starting_precision)
        torch.backends.cudnn.allow_tf32 = False
        with (
            patch("torch.cuda.is_available", return_value=available),
            patch("torch.cuda.get_device_capability", return_value=(major, 0)) as capability,
            pytest.raises(RuntimeError, match="dispatch failed") if fail else nullcontext(),
            enable_tf32(target, cudnn=cudnn),
        ):
            assert torch.get_float32_matmul_precision() == ("high" if supported else starting_precision)
            assert torch.backends.cudnn.allow_tf32 == (supported and cudnn)
            if fail:
                raise RuntimeError("dispatch failed")

        assert torch.get_float32_matmul_precision() == starting_precision
        assert not torch.backends.cudnn.allow_tf32
        if target.type == "cuda" and available:
            capability.assert_called_once_with(target)
        else:
            capability.assert_not_called()
    finally:
        torch.set_float32_matmul_precision(previous_matmul)
        torch.backends.cudnn.allow_tf32 = previous_cudnn
