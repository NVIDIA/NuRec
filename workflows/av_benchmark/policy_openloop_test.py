# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the policy runner's frame alignment, hood compositing and frame degradation."""

import numpy as np
import pytest

from workflows.av_benchmark.policy_openloop import align_offset, degrade, degrade_levels, match_frames, overlay_hood


def _jittered(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.cumsum(33_333 + rng.integers(-40, 40, size=n)).astype(np.int64)


@pytest.mark.parametrize("shift", [0, 5, -3])
def test_align_offset_recovers_a_shifted_constant_offset(shift: int):
    pai = _jittered(600)
    render = pai[max(0, shift) : 590 + min(0, shift)] + 9_299_509_000
    if shift < 0:
        render = np.concatenate([render[0] - np.cumsum([33_333] * -shift)[::-1], render])
    offset, residual = align_offset(pai, render)
    assert offset == 9_299_509_000
    assert residual == 0.0


def test_align_offset_reports_a_residual_when_frames_do_not_pair():
    pai = _jittered(600, seed=1)
    _, residual = align_offset(pai, _jittered(600, seed=2) + 1_000)
    assert residual > 0


def test_align_offset_rejects_evenly_spaced_frames():
    even = np.arange(600, dtype=np.int64) * 33_333
    with pytest.raises(ValueError, match="several shifts"):
        align_offset(even, even[5:590] + 1_000)


def test_match_frames_picks_the_offset_frame():
    render = np.array([100, 200, 300, 400])
    idx, lag = match_frames(np.array([0, 200]), render, offset_us=100)
    assert idx.tolist() == [0, 2]
    assert lag == 0


def test_overlay_hood_blends_by_alpha():
    frame = np.full((2, 2, 3), 200, dtype=np.uint8)
    hood = np.zeros((2, 2, 4), dtype=np.uint8)
    hood[0, 0] = (0, 0, 0, 255)  # opaque black
    hood[0, 1] = (100, 100, 100, 0)  # transparent
    hood[1, 0] = (0, 0, 0, 128)  # half
    out = overlay_hood(frame, hood)
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[0, 1].tolist() == [200, 200, 200]
    assert out[1, 0].tolist() == [round(200 * (1 - 128 / 255))] * 3


def test_overlay_hood_rejects_a_mismatched_size():
    with pytest.raises(ValueError):
        overlay_hood(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 2, 4), np.uint8))


def test_degrade_levels_sort_mildest_first():
    assert degrade_levels(["blur:8,2,4", "jpeg:5,40,15"]) == [
        ["blur", 2],
        ["blur", 4],
        ["blur", 8],
        ["jpeg", 40],
        ["jpeg", 15],
        ["jpeg", 5],
    ]
    assert degrade_levels([]) == []


@pytest.mark.parametrize(
    "specs", [["noise:1"], ["blur:"], ["blur:2", "blur:4"], ["jpeg:40,-1"], ["jpeg:40,40"], ["jpeg:100"], ["blur:-1"]]
)
def test_degrade_levels_reject_bad_specs(specs):
    with pytest.raises(ValueError):
        degrade_levels(specs)


def test_degrade_strength_follows_level():
    frames = np.random.default_rng(0).integers(0, 256, size=(1, 2, 3, 32, 32), dtype=np.uint8)

    def error(kind, level):
        out = degrade(frames, kind, level)
        assert out.shape == frames.shape and out.dtype == np.uint8
        return np.abs(out.astype(int) - frames).mean()

    assert error("blur", 0) == 0
    assert 0 < error("blur", 2) < error("blur", 8)
    assert 0 < error("jpeg", 40) < error("jpeg", 5)
