# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sliding-window temporal filter of per-frame parameters (CPU)."""

from __future__ import annotations

import pytest
import torch

from nurec.utils.ppisp_temporal_filter import temporal_filter_per_frame_params


def test_median_removes_a_single_frame_spike_inside_a_block() -> None:
    values = torch.zeros(10, dtype=torch.float32)
    values[4] = 1.0  # one jittery frame
    out = temporal_filter_per_frame_params(values, [10], window=3, kind="median")
    assert torch.equal(out, torch.zeros(10, dtype=torch.float32))
    assert values[4] == 1.0  # the input is not modified


def test_camera_blocks_are_never_mixed() -> None:
    values = torch.cat([torch.zeros(6), torch.ones(6)])  # camera A at 0, camera B at 1
    out = temporal_filter_per_frame_params(values, [6, 6], window=5, kind="mean")
    assert torch.equal(out, values)  # the step between the blocks is kept exactly


def test_mean_keeps_the_shape_of_colour_parameters() -> None:
    values = torch.arange(8, dtype=torch.float32).repeat(3, 1).T  # [8, 3], a ramp per channel
    out = temporal_filter_per_frame_params(values, [8], window=3, kind="mean")
    assert out.shape == values.shape and out.dtype == values.dtype
    assert torch.allclose(out[1:-1], values[1:-1])  # a ramp is its own moving mean away from the edges
    assert torch.allclose(out[0], torch.full((3,), 1.0 / 3))  # edge frame repeated: (0 + 0 + 1) / 3


def test_each_colour_channel_is_filtered_on_its_own() -> None:
    values = torch.zeros(7, 8)
    values[3, 5] = 2.0  # a spike in one channel of one frame
    values[:, 1] = 0.5  # a constant channel
    out = temporal_filter_per_frame_params(values, [7], window=5, kind="median")
    expected = torch.zeros(7, 8)
    expected[:, 1] = 0.5
    assert torch.equal(out, expected)


def test_a_block_shorter_than_the_window_is_unchanged() -> None:
    values = torch.tensor([0.0, 5.0, 0.0, 1.0, 1.0, 1.0, 9.0, 1.0])
    out = temporal_filter_per_frame_params(values, [3, 5], window=5, kind="median")
    assert torch.equal(out[:3], values[:3])  # three frames: shorter than the window
    assert torch.equal(out[3:], torch.ones(5))  # the spike at index 6 is removed in the block of five


def test_empty_camera_blocks_are_allowed() -> None:
    values = torch.tensor([1.0, 1.0, 7.0, 1.0, 1.0])
    out = temporal_filter_per_frame_params(values, [0, 5, 0], window=3, kind="median")
    assert torch.equal(out, torch.ones(5))
    assert temporal_filter_per_frame_params(torch.zeros(0), [], window=3).shape == (0,)


@pytest.mark.parametrize(
    ("values", "counts", "window", "kind", "match"),
    [
        (torch.zeros(8), [8], 4, "median", "odd and at least 3"),
        (torch.zeros(8), [8], 1, "median", "odd and at least 3"),
        (torch.zeros(8), [8], 3, "max", "median or mean"),
        (torch.zeros(8), [4], 3, "median", "camera blocks hold 4 frames"),
        (torch.zeros(8), [9, -1], 3, "median", "non-negative"),
        (torch.zeros(2, 2, 2), [2], 3, "median", r"\[N\] or \[N, C\]"),
    ],
)
def test_bad_arguments_are_refused(values: torch.Tensor, counts: list[int], window: int, kind: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        temporal_filter_per_frame_params(values, counts, window, kind)  # type: ignore[arg-type]
