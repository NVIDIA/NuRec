# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The warm-up cull's pure pieces on the CPU: the rule on hand-built values (a row is judged when its value is
finite and positive), the decision and its refusals, and the resume and end-of-training checks."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from nurec.models.gaussians.strategies.warmup_cull import (
    WarmupCull,
    WarmupCullError,
    WarmupCullSettings,
    keep_mask,
    require_cull_ran,
)


# ------------------------------------------------------------------------------------------------------- the rule
def test_top_n_keeps_the_highest_values_and_breaks_ties_by_row_order() -> None:
    values = torch.tensor([1.0, 5.0, 3.0, 5.0, 3.0, 0.5])
    keep, judged, stats = keep_mask(values, 3)
    # 5, 5, then the first of the two 3s (row 2 before row 4).
    assert keep.tolist() == [False, True, True, True, False, False]
    assert judged.tolist() == [True] * 6 and stats["threshold"] == 3.0
    assert (stats["judged"], stats["culled"], stats["rows_after"]) == (6, 3, 3)


def test_top_n_with_fewer_judged_rows_than_keep_n_keeps_them_all_without_a_threshold() -> None:
    keep, _, stats = keep_mask(torch.tensor([1.0, 2.0]), 5)
    assert keep.tolist() == [True, True] and stats["threshold"] is None


def test_a_row_is_judged_from_its_value_alone() -> None:
    """Judged: finite and positive, however small (a row seen once at a tiny opacity). Unjudged: zero (never seen
    visible since its birth; negative zero too), NaN (born in the cull's batch end, not folded yet), an infinity and a
    negative value. ``no_value`` counts the non-finite rows."""
    values = torch.tensor([0.0, 2e-9, float("nan"), -0.0, 1e-26, float("inf"), -1.0, 7.0, 1e-45])
    _, judged, stats = keep_mask(values, 1)
    assert judged.tolist() == [False, True, False, False, True, False, False, True, True]
    assert (stats["judged"], stats["unjudged"], stats["no_value"]) == (4, 5, 2)


def test_an_unjudged_row_is_culled() -> None:
    """Zero (never seen visible) and NaN (not folded) rows are culled, whatever keep_n leaves room for."""
    values = torch.tensor([4.0, float("nan"), 2.0, 9.0, float("nan"), 0.0])
    keep, judged, stats = keep_mask(values, 2)
    assert keep.tolist() == [True, False, False, True, False, False]
    assert judged.tolist() == [True, False, True, True, False, False]
    assert (stats["judged"], stats["unjudged"], stats["no_value"], stats["threshold"]) == (3, 3, 2, 4.0)
    keep, _, stats = keep_mask(values, 10)
    assert keep.tolist() == [True, False, True, True, False, False] and stats["culled"] == 3


def test_an_empty_keep_is_refused() -> None:
    with pytest.raises(WarmupCullError, match="would keep no row"):
        keep_mask(torch.tensor([0.0, float("nan")]), 3)


def test_the_rule_refuses_values_that_are_not_one_per_row_and_an_empty_count() -> None:
    with pytest.raises(WarmupCullError, match="one value per row"):
        keep_mask(torch.ones(3, 1), 3)
    with pytest.raises(WarmupCullError, match="keep_n >= 1"):
        keep_mask(torch.ones(3), 0)


# ----------------------------------------------------------------------------------------------------- the cull
def _settings(**overrides: Any) -> WarmupCullSettings:
    values: dict[str, Any] = {
        "layers": ("background",),
        "cull_step": 10,
        "raw_cull_step": 20,
        "keep_n": 2,
    }
    values.update(overrides)
    return WarmupCullSettings(**values)


def test_the_decision_ranks_the_providers_values_and_the_cull_runs_once() -> None:
    cull = WarmupCull(_settings())
    assert cull.is_cull_step(10) and not cull.is_cull_step(9)
    with pytest.raises(WarmupCullError, match="one float value per row"):
        cull.decide("background", 5, torch.ones(4))
    with pytest.raises(WarmupCullError, match="one float value per row"):
        cull.decide("background", 5, torch.ones(5, dtype=torch.int32))
    values = torch.tensor([1.0, 7.0, 0.0, 3.0, float("nan")], dtype=torch.float64)
    keep, judged, stats = cull.decide("background", 5, values)
    # Judged: rows 0, 1, 3; the top 2 of those: rows 1 and 3; rows 2 (never seen) and 4 (no value) are culled unjudged.
    assert judged.tolist() == [True, True, False, True, False]
    assert keep.tolist() == [False, True, False, True, False]
    assert (stats["rows_after"], stats["culled"], stats["no_value"]) == (2, 3, 1)
    cull.mark_culled()
    assert cull.done and not cull.is_cull_step(10)
    with pytest.raises(WarmupCullError, match="already culled"):
        cull.decide("background", 5, torch.ones(5))
    with pytest.raises(WarmupCullError, match="already culled"):
        cull.mark_culled()
    require_cull_ran(cull, 11)


def test_a_resume_after_the_cull_makes_the_cull_inert() -> None:
    cull = WarmupCull(_settings())
    cull.mark_resumed_after_cull(10)
    assert cull.done and cull.resumed_after_cull_at == 10 and not cull.is_cull_step(10)
    require_cull_ran(cull, 30)
    culled = WarmupCull(_settings())
    culled.mark_culled()
    with pytest.raises(WarmupCullError, match="already done"):
        culled.mark_resumed_after_cull(10)


@pytest.mark.parametrize("marker", [5, 12, 20])
def test_a_marker_at_another_step_than_this_runs_cull_step_marks_the_cull_done(marker: int) -> None:
    """The run that wrote the state culled at another trainer step (another world size, step scaling or schedule):
    the layer is culled either way, so the step is not compared."""
    cull = WarmupCull(_settings())
    cull.mark_resumed_after_cull(marker)
    assert cull.done and cull.resumed_after_cull_at == marker and not cull.is_cull_step(10)


def test_the_settings_and_the_end_of_training_check_refuse_what_cannot_run() -> None:
    with pytest.raises(WarmupCullError, match="before the first batch end"):
        WarmupCull(_settings(cull_step=0))
    with pytest.raises(WarmupCullError, match="at least one layer"):
        WarmupCull(_settings(layers=()))
    with pytest.raises(
        WarmupCullError, match="the cull \\(step 10\\) never ran; the layer was trained at its full size"
    ):
        require_cull_ran(WarmupCull(_settings()), 9)
