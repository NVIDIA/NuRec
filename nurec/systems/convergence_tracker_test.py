# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The convergence tracker on known numbers: the fold weight, the quantile cut and the low-contribution bit, the torch
fold, the refresh's live bit and warm-up, the row events and the rows the readers do not know yet. Every expected
number is written out here or computed from the inputs.

The CPU target runs these on the CPU; ``convergence_tracker_gpu_test`` runs the same file with
``NUREC_TRACKER_TEST_DEVICE=cuda`` (skips without CUDA)."""

from __future__ import annotations

import math
import os

import pytest
import torch

from torch import Tensor

from nurec.config.systems import ConvergenceTrackerConfig
from nurec.systems.convergence_tracker import (
    CONTRIBUTION_LOW_BIT,
    FOLD_BACKEND_ENV,
    FRESH_TAG,
    LIVE_BIT,
    ConvergenceTracker,
    ConvergenceTrackerError,
    ema_alpha,
    low_contribution_rows,
    quantile_cut,
    select_fold_backend,
)


DEVICE_ENV = "NUREC_TRACKER_TEST_DEVICE"
DEVICE = torch.device(os.environ.get(DEVICE_ENV, "cpu"))
if DEVICE.type == "cuda":
    pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason=f"{DEVICE_ENV}=cuda needs a CUDA device")
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda", torch.cuda.current_device())


def _config(**overrides: object) -> ConvergenceTrackerConfig:
    block: dict[str, object] = {"enabled": True, "refresh_steps": 2, "window_steps": 1, "warmup_steps": 2}
    block.update(overrides)
    return ConvergenceTrackerConfig.model_validate(block)


def _tensor(values: list[float] | list[int] | list[bool], dtype: torch.dtype) -> Tensor:
    return torch.tensor(values, dtype=dtype, device=DEVICE)


def _tracker(rows: int, step: int = 0, **overrides: object) -> ConvergenceTracker:
    return ConvergenceTracker(_config(**overrides), "background", rows, step, DEVICE)


def _fold(tracker: ConvergenceTracker, step: int, contribution: list[float]) -> None:
    """Fold one update whose contribution is ``contribution`` (opacity 1, every row visible, radius the square root:
    integer radii, so the values below are squares)."""
    radii = _tensor([round(math.sqrt(value)) for value in contribution], torch.int32)
    rows = tracker.rows
    tracker.fold_contribution(
        step, torch.ones(rows, dtype=torch.bool, device=DEVICE), radii, torch.ones(rows, device=DEVICE)
    )


# --------------------------------------------------------------------------------------------------- the weights
def test_the_fold_weight_is_the_half_life_weight() -> None:
    assert ema_alpha(1) == 0.5
    assert ema_alpha(4) == pytest.approx(1.0 - 2.0**-0.25)
    # An update window_steps ago weighs half as much as the latest.
    alpha = ema_alpha(100)
    assert (1.0 - alpha) ** 100 == pytest.approx(0.5)
    with pytest.raises(ValueError, match="window_steps must be >= 1"):
        ema_alpha(0)


def test_the_quantile_cut_is_torch_quantile_over_the_population() -> None:
    generator = torch.Generator().manual_seed(3)
    values = torch.rand(1000, generator=generator).to(DEVICE)
    population = (torch.rand(1000, generator=generator) < 0.6).to(DEVICE)
    for quantile in (0.1, 0.25, 0.9):
        cut = quantile_cut(values, population, quantile)
        expected = torch.quantile(values[population].double(), quantile)
        assert cut.dtype == torch.float64 and cut.shape == (1,)
        assert float(cut[0]) == pytest.approx(float(expected), abs=1e-12)
    assert math.isnan(float(quantile_cut(values, torch.zeros_like(population), 0.5)[0]))
    assert math.isnan(float(quantile_cut(values[:0], population[:0], 0.5)[0]))


def test_the_low_contribution_bit_leaves_non_finite_rows_and_rows_outside_the_population_out() -> None:
    contribution = _tensor([0.0, 1.0, 2.0, 3.0, 4.0, float("nan"), float("inf")], torch.float32)
    population = _tensor([False, True, True, True, True, True, True], torch.bool)
    low, cut = low_contribution_rows(contribution, population, 0.25)
    # The population is 1, 2, 3, 4 (NaN and inf leave it): position 0.25 * 3 = 0.75, cut 1 + 0.75 * (2 - 1) = 1.75.
    assert float(cut[0]) == 1.75
    assert low.tolist() == [False, True, False, False, False, False, False]
    nothing, empty_cut = low_contribution_rows(contribution, torch.zeros_like(population), 0.25)
    assert not bool(nothing.any()) and math.isnan(float(empty_cut[0]))


def test_the_fold_backend_follows_the_device_and_the_escape_hatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FOLD_BACKEND_ENV, raising=False)
    assert select_fold_backend(torch.device("cpu")) == "torch"
    assert select_fold_backend(torch.device("cuda", 0)) == "kernel"
    for value in ("", "auto"):
        monkeypatch.setenv(FOLD_BACKEND_ENV, value)
        assert select_fold_backend(torch.device("cuda", 0)) == "kernel"
    monkeypatch.setenv(FOLD_BACKEND_ENV, "torch")
    assert select_fold_backend(torch.device("cuda", 0)) == "torch"
    monkeypatch.setenv(FOLD_BACKEND_ENV, "kernels")
    with pytest.raises(ConvergenceTrackerError, match="expected 'torch' or 'auto'"):
        select_fold_backend(torch.device("cpu"))


# --------------------------------------------------------------------------------------------------- the fold
def test_the_torch_fold_lerps_opacity_times_radius_squared_times_visible() -> None:
    tracker = _tracker(4)
    visible = _tensor([True, False, True, True], torch.bool)
    opacity = _tensor([0.5, 0.5, 1.0, 0.25], torch.float32)
    tracker.fold_contribution(1, visible, _tensor([2, 3, 0, 4], torch.int32), opacity)
    # contribution (2.0, 0, 0, 4.0), alpha 0.5 from zero.
    assert tracker.contribution_average().tolist() == [1.0, 0.0, 0.0, 2.0]
    tracker.fold_contribution(2, visible, _tensor([2, 3, 0, 4], torch.int32), opacity)
    assert tracker.contribution_average().tolist() == [1.5, 0.0, 0.0, 3.0]
    assert tracker.updates_since_last_refresh == 2
    assert tracker.contribution_average().dtype == torch.float32


def test_float_radii_are_zeroed_outside_the_mask_and_integer_radii_need_not_be() -> None:
    tracker = _tracker(3)
    visible = _tensor([True, False, False], torch.bool)
    opacity = torch.ones(3, device=DEVICE)
    tracker.fold_contribution(1, visible, _tensor([2.0, float("inf"), float("nan")], torch.float32), opacity)
    # An invisible row's non-finite float radius would make opacity * inf * 0 = NaN; it is zeroed first.
    assert tracker.contribution_average().tolist() == [2.0, 0.0, 0.0]


def test_the_fold_refuses_older_steps_and_inputs_of_another_shape_or_type() -> None:
    tracker = _tracker(3)
    visible = torch.ones(3, dtype=torch.bool, device=DEVICE)
    radii = torch.ones(3, dtype=torch.int32, device=DEVICE)
    opacity = torch.ones(3, device=DEVICE)
    tracker.fold_contribution(5, visible, radii, opacity)
    with pytest.raises(ConvergenceTrackerError, match="update at step 5 after an update at step 5"):
        tracker.fold_contribution(5, visible, radii, opacity)
    with pytest.raises(ConvergenceTrackerError, match=r"radii has shape \(2,\), expected \(3,\)"):
        tracker.fold_contribution(6, visible, radii[:2], opacity)
    with pytest.raises(ConvergenceTrackerError, match="visible must be a bool mask"):
        tracker.fold_contribution(6, visible.float(), radii, opacity)
    assert tracker.updates_since_last_refresh == 1


# --------------------------------------------------------------------------------------------------- the refresh
def test_a_refresh_marks_the_live_rows_and_the_low_rows_past_their_warm_up() -> None:
    tracker = _tracker(6, contribution_low_quantile=0.5)
    assert tracker.tags().tolist() == [FRESH_TAG] * 6
    _fold(tracker, 1, [0.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    # opacity: row 0 dead (at the floor), row 5 NaN (counts as live), the others live.
    opacity = _tensor([0.005, 0.5, 0.5, 0.5, 0.5, float("nan")], torch.float32)
    tracker.refresh(2, opacity)
    # Population: live rows 1..5, all past the 2-step warm-up (born at 0). Averages 0.5, 2, 4.5, 8, 12.5: cut at
    # position 0.5 * 4 = 2, value 4.5; rows 1, 2, 3 at or below it.
    live, low = LIVE_BIT, LIVE_BIT | CONTRIBUTION_LOW_BIT
    assert tracker.tags().tolist() == [0, low, low, low, live, live]
    assert tracker.tags_step == 2 and tracker.updates_since_last_refresh == 0


def test_rows_in_their_warm_up_are_never_low() -> None:
    tracker = _tracker(4, step=10, warmup_steps=4, refresh_steps=2, contribution_low_quantile=0.5)
    _fold(tracker, 11, [0.0, 1.0, 4.0, 9.0])
    opacity = torch.full((4,), 0.5, device=DEVICE)
    tracker.refresh(12, opacity)  # 12 - 10 < 4: every row is in its warm-up
    assert tracker.tags().tolist() == [LIVE_BIT] * 4
    _fold(tracker, 13, [0.0, 1.0, 4.0, 9.0])
    tracker.refresh(14, opacity)  # 14 - 10 >= 4
    assert tracker.tags().tolist() == [LIVE_BIT | CONTRIBUTION_LOW_BIT] * 2 + [LIVE_BIT] * 2


def test_the_refresh_refuses_a_window_without_updates_or_an_older_step() -> None:
    tracker = _tracker(2)
    opacity = torch.full((2,), 0.5, device=DEVICE)
    with pytest.raises(ConvergenceTrackerError, match="without any update"):
        tracker.refresh(2, opacity)
    _fold(tracker, 1, [1.0, 4.0])
    tracker.refresh(2, opacity)
    _fold(tracker, 3, [1.0, 4.0])
    with pytest.raises(ConvergenceTrackerError, match="refresh at step 2 after a refresh at step 2"):
        tracker.refresh(2, opacity)
    with pytest.raises(ConvergenceTrackerError, match=r"opacity has shape \(3,\)"):
        tracker.refresh(4, torch.full((3,), 0.5, device=DEVICE))


# --------------------------------------------------------------------------------------------------- row events
def test_a_relocation_keeps_the_kept_rows_in_order_and_appends_fresh_rows() -> None:
    tracker = _tracker(5)
    _fold(tracker, 1, [1.0, 4.0, 9.0, 16.0, 25.0])
    tracker.refresh(2, torch.full((5,), 0.5, device=DEVICE))
    tags = tracker.tags()
    generation = tracker.generation
    tracker.rows_relocated(_tensor([True, False, True, False, True], torch.bool), 2, step=3)
    assert tracker.rows == 5 and tracker.generation == generation + 1
    assert tracker.contribution_average().tolist() == [0.5, 4.5, 12.5, 0.0, 0.0]
    assert tracker.birth_steps().tolist() == [0, 0, 0, 3, 3]
    assert tracker.tags().tolist() == [int(tags[0]), int(tags[2]), int(tags[4]), FRESH_TAG, FRESH_TAG]
    # The warm-up cull's relocation drops rows and appends none.
    tracker.rows_relocated(_tensor([False, True, True, True, True], torch.bool), 0, step=4)
    assert tracker.rows == 4 and tracker.contribution_average().tolist() == [4.5, 12.5, 0.0, 0.0]


def test_an_addition_appends_and_a_reorder_carries_every_array() -> None:
    tracker = _tracker(3)
    _fold(tracker, 1, [1.0, 4.0, 9.0])
    tracker.rows_added(2, step=5)
    assert tracker.rows == 5
    assert tracker.contribution_average().tolist() == [0.5, 2.0, 4.5, 0.0, 0.0]
    assert tracker.birth_steps().tolist() == [0, 0, 0, 5, 5]
    generation = tracker.generation
    tracker.rows_added(0, step=6)
    assert tracker.generation == generation  # nothing appended, nothing moved
    tracker.rows_permuted(_tensor([4, 0, 3, 1, 2], torch.int64))
    assert tracker.contribution_average().tolist() == [0.0, 0.5, 0.0, 2.0, 4.5]
    assert tracker.birth_steps().tolist() == [5, 0, 5, 0, 0]


def test_row_events_refuse_what_does_not_fit_the_rows() -> None:
    tracker = _tracker(3)
    with pytest.raises(ConvergenceTrackerError, match="keep mask over 2 rows, the tracker holds 3"):
        tracker.rows_relocated(_tensor([True, False], torch.bool), 0, step=1)
    with pytest.raises(ConvergenceTrackerError, match="not bool"):
        tracker.rows_relocated(_tensor([1, 0, 1], torch.int64), 0, step=1)
    with pytest.raises(ConvergenceTrackerError, match="without a step"):
        tracker.rows_added(1, step=None)
    with pytest.raises(ConvergenceTrackerError, match="reorder over 2 rows"):
        tracker.rows_permuted(_tensor([1, 0], torch.int64))
    assert tracker.rows == 3 and tracker.generation == 0


def test_rows_appended_in_this_batch_end_are_unknown_to_the_readers_until_the_alignment() -> None:
    tracker = _tracker(3, step=0)
    _fold(tracker, 1, [1.0, 4.0, 9.0])
    tracker.mark_aligned(1)
    assert tracker.unknown_rows() is None
    assert tracker.contribution_for_readers().tolist() == [0.5, 2.0, 4.5]
    tracker.rows_relocated(_tensor([True, False, True], torch.bool), 1, step=2)
    tracker.rows_added(1, step=2)
    unknown = tracker.unknown_rows()
    assert unknown is not None and unknown.tolist() == [False, False, True, True]
    values = tracker.contribution_for_readers()
    assert values[:2].tolist() == [0.5, 4.5] and bool(values[2:].isnan().all())
    generation = tracker.generation
    tracker.mark_aligned(2)
    assert tracker.unknown_rows() is None and tracker.generation == generation + 1
    assert tracker.contribution_for_readers().tolist() == [0.5, 4.5, 0.0, 0.0]
    tracker.mark_aligned(3)
    assert tracker.generation == generation + 1  # nothing was born since: the readers see nothing new


def test_an_appended_row_is_in_its_warm_up_at_the_next_refresh() -> None:
    tracker = _tracker(4, contribution_low_quantile=0.9)
    _fold(tracker, 1, [1.0, 4.0, 9.0, 16.0])
    tracker.rows_relocated(_tensor([True, True, True, False], torch.bool), 1, step=1)
    _fold(tracker, 2, [0.0, 0.0, 0.0, 0.0])
    tracker.refresh(2, torch.full((4,), 0.5, device=DEVICE))
    # The appended row (born at 1, average 0, the lowest) is in its warm-up (2 - 1 < 2): live, never low.
    assert int(tracker.tags()[3]) == LIVE_BIT
    assert all(int(tag) & CONTRIBUTION_LOW_BIT for tag in tracker.tags()[:2])
