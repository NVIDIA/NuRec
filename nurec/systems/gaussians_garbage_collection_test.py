# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory-pressure checks use the process budget and retain its safety margin."""

from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest

from nurec.systems.gaussians import GaussiansSystem


@pytest.mark.parametrize(
    ("threshold", "step", "free", "total", "reservation", "floor", "expected", "queries"),
    [
        (0.75, 100, 10, 100, 10, 1, False, 1),  # Other processes use 80%.
        (0.75, 100, 20, 100, 60, 1, False, 1),  # Exactly at the threshold.
        (0.75, 100, 19, 100, 60, 1, True, 1),  # Below the relative safety margin.
        (0.75, 100, 0, 100, 10, 0, True, 1),  # No device headroom.
        (1.0, 100, 0, 100, 0, 0, True, 1),  # Zero budget even at the maximum threshold.
        (0.3, 100, 80, 100, 50, 1, False, 1),  # Cap inconsistent concurrent readings.
        (0.75, 100, 1, 100, 1, 1, True, 1),  # Absolute floor, even at low process pressure.
        (0.75, 100, 100 * 1024**2, 40 * 1024**3, 10 * 1024**2, 1024**3, True, 1),  # Low free memory.
        (0.75, 100, 2, 100, 1, 1, False, 1),  # Above the absolute floor.
        (0.75, 100, 1, 100, 1, 0, False, 1),  # Absolute floor disabled.
        (None, 100, 0, 100, 0, 1, False, 0),  # Collection disabled.
        (0.75, 99, 0, 100, 0, 1, False, 0),  # Between checks.
    ],
)
def test_collection_uses_process_budget(
    threshold: float | None,
    step: int,
    free: int,
    total: int,
    reservation: int,
    floor: int,
    expected: bool,
    queries: int,
) -> None:
    system = cast(
        Any,
        SimpleNamespace(
            config=SimpleNamespace(
                collect_garbage_mem_usage=threshold,
                collect_garbage_min_free_bytes=floor,
                collect_garbage_check_interval=100,
            ),
            global_step=step,
        ),
    )
    with (
        mock.patch("torch.cuda.mem_get_info", return_value=(free, total)) as info,
        mock.patch("torch.cuda.memory_reserved", return_value=reservation) as reserved,
    ):
        assert GaussiansSystem._should_collect_garbage(system) is expected
        assert info.call_count == reserved.call_count == queries
