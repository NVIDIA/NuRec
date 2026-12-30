# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tag donor gate on hand-built tags and on a real tracker (CPU): the rules to an exclusion mask (dead rows never),
the rows appended in this batch end eligible, the cache keyed by the tracker and its generation (a drop-only
relocation and an addition in one strategy step included), the strategy counters read per window, the rule refusals and
the creation checks against the strategy config. The config block's refusals and its Hydra form are in
``nurec/config/convergence_tracker_config_test.py``."""

from __future__ import annotations

import logging

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from torch import Tensor

from nurec.config.systems import ConvergenceTrackerConfig, TagDonorRule
from nurec.systems.convergence_tracker import CONTRIBUTION_LOW_BIT, LIVE_BIT, ConvergenceTracker
from nurec.systems.tag_donor_gate import (
    DONOR_COUNT_FIELDS,
    DonorTrackerView,
    TagDonorGate,
    TagDonorGateError,
    check_donor_layers,
    check_layers,
    donor_rules,
    excluded_share,
    ineligible_from_tags,
    low_contribution_mask,
    window_counts,
)


LOW = LIVE_BIT | CONTRIBUTION_LOW_BIT
# Per row: live and low, live, dead and low (a dead row is never matched), dead, live and low, live.
TAGS = [LOW, LIVE_BIT, CONTRIBUTION_LOW_BIT, 0, LOW, LIVE_BIT]


def tags_of(values: list[int]) -> Tensor:
    return torch.tensor(values, dtype=torch.uint8)


def rule(**fields: Any) -> TagDonorRule:
    return TagDonorRule.model_validate(fields)


class FakeTracker:
    def __init__(self, tags: Tensor, unknown: Tensor | None = None) -> None:
        self.tags = tags
        self.unknown = unknown
        self.generation = 0

    def tags_view(self) -> Tensor:
        return self.tags

    def unknown_rows(self) -> Tensor | None:
        return self.unknown


class Clock:
    def __init__(self) -> None:
        self.step = 0


def gate_over(
    tracker: DonorTrackerView, clock: Clock, counts: dict[str, Tensor] | None = None, **overrides: Any
) -> TagDonorGate:
    arguments: dict[str, Any] = {
        "rules": donor_rules([rule(low_contribution=True)]),
        "layers": ("background",),
        "from_step": 100,
        "min_pool_share": 0.25,
        "tracker_of": lambda layer: tracker,
        "step_provider": lambda: clock.step,
        "counts": lambda: {} if counts is None else counts,
        **overrides,
    }
    return TagDonorGate(**arguments)


def test_the_rules_select_live_rows_by_their_low_contribution_bit() -> None:
    tags = tags_of(TAGS)
    low_rule = donor_rules([rule(low_contribution=True)])
    assert ineligible_from_tags(tags, low_rule).tolist() == [True, False, False, False, True, False]
    assert low_contribution_mask(tags).tolist() == ineligible_from_tags(tags, low_rule).tolist()
    high_rule = donor_rules([rule(low_contribution=False)])
    assert ineligible_from_tags(tags, high_rule).tolist() == [False, True, False, False, False, True]
    both = donor_rules([rule(low_contribution=True), rule(low_contribution=False), rule(low_contribution=True)])
    assert ineligible_from_tags(tags, both).tolist() == [True, True, False, False, True, True]
    assert both.describe() == [{"low_contribution": True}, {"low_contribution": False}]
    assert low_rule.low_contribution_only and not both.low_contribution_only


def test_the_mask_waits_for_from_step_is_cached_per_generation_and_keys_on_the_tracker() -> None:
    trackers = {"current": FakeTracker(tags_of(TAGS))}
    clock = Clock()
    gate = gate_over(trackers["current"], clock, tracker_of=lambda layer: trackers["current"])
    clock.step = 99
    assert not gate.acting and gate.ineligible_rows("background") is None
    clock.step = 100
    mask = gate.ineligible_rows("background")
    assert mask is not None and mask.dtype == torch.bool
    assert mask.tolist() == [True, False, False, False, True, False]
    assert gate.ineligible_rows("road") is None  # not gated
    assert gate.ineligible_rows("background") is mask and gate.recomputes == 1  # cached
    trackers["current"].generation += 1
    gate.ineligible_rows("background")
    assert gate.recomputes == 2  # the tracker refreshed, moved rows or was aligned
    trackers["current"] = FakeTracker(tags_of([LIVE_BIT] * 6))
    replaced = gate.ineligible_rows("background")
    assert gate.recomputes == 3 and replaced is not None and not bool(replaced.any())
    assert gate.describe() == {
        "from_step": 100,
        "layers": ["background"],
        "min_pool_share": 0.25,
        "exclude_rules": [{"low_contribution": True}],
    }


def test_rows_appended_in_this_batch_end_are_eligible_under_every_rule() -> None:
    clock = Clock()
    clock.step = 100
    unknown = torch.tensor([False, False, False, False, False, True])
    tracker = FakeTracker(tags_of(TAGS), unknown)
    # The appended row carries the fresh tag (live, not low): the low rule never matches it, the other rule would.
    high = gate_over(tracker, clock, rules=donor_rules([rule(low_contribution=False)]))
    mask = high.ineligible_rows("background")
    assert mask is not None and mask.tolist() == [False, True, False, False, False, False]
    low = gate_over(tracker, clock)
    mask = low.ineligible_rows("background")
    assert mask is not None and mask.tolist() == [True, False, False, False, True, False]


def test_a_drop_only_relocation_and_an_addition_in_one_strategy_step_recompute_the_mask() -> None:
    """On a real tracker: the gated layer loses two rows in a relocation and receives none of its copies (they went
    to another layer of the pool), then the same step's addition appends one child to it. Each event moves the
    tracker's generation, so every mask covers the layer's current rows; the child is eligible."""

    config = ConvergenceTrackerConfig.model_validate(
        {"enabled": True, "refresh_steps": 1, "warmup_steps": 1, "window_steps": 1, "contribution_low_quantile": 0.5}
    )
    tracker = ConvergenceTracker(config, "background", 6, 0, torch.device("cpu"))
    tracker.fold_contribution(
        1, torch.ones(6, dtype=torch.bool), torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32), torch.ones(6)
    )
    tracker.refresh(1, torch.tensor([0.5, 0.5, 0.5, 0.001, 0.5, 0.5]))
    clock = Clock()
    clock.step = 100
    gate = gate_over(tracker, clock)
    before = gate.ineligible_rows("background")
    # Live rows 0, 1, 2, 4, 5 (averages 0.5, 2, 4.5, 12.5, 18): cut 4.5, so rows 0, 1, 2 are low; row 3 is dead.
    assert before is not None and before.tolist() == [True, True, True, False, False, False] and gate.recomputes == 1
    tracker.rows_relocated(torch.tensor([True, False, True, True, True, False]), 0, step=100)
    after_relocation = gate.ineligible_rows("background")
    assert after_relocation is not None and gate.recomputes == 2
    assert after_relocation.tolist() == [True, True, False, False]
    tracker.rows_added(1, step=100)
    after_addition = gate.ineligible_rows("background")
    assert after_addition is not None and gate.recomputes == 3
    assert after_addition.tolist() == [True, True, False, False, False]


def test_the_totals_are_read_once_and_the_window_is_their_difference() -> None:
    counts = {"background": torch.tensor([30, 90, 1, 4], dtype=torch.int64)}
    clock = Clock()
    gate = gate_over(FakeTracker(tags_of(TAGS)), clock, counts, layers=("background", "road"))
    totals = gate.totals(["background", "road", "trees"])
    assert totals == {
        "background": {"excluded": 30, "pool": 90, "skipped_events": 1, "events": 4},
        "road": {"excluded": 0, "pool": 0, "skipped_events": 0, "events": 0},  # no pass yet
    }
    first = window_counts(totals["background"], None)
    assert first == totals["background"]
    later = {"excluded": 50, "pool": 150, "skipped_events": 1, "events": 6}
    window = window_counts(later, totals["background"])
    assert window == {"excluded": 20, "pool": 60, "skipped_events": 0, "events": 2}
    assert excluded_share(window) == pytest.approx(0.25)
    assert excluded_share({field: 0 for field in DONOR_COUNT_FIELDS}) is None
    assert gate.totals(["trees"]) == {}


def test_rule_and_gate_refusals() -> None:
    with pytest.raises(TagDonorGateError, match="at least one rule"):
        donor_rules([])
    with pytest.raises(TagDonorGateError, match="sets no filter"):
        donor_rules([SimpleNamespace(low_contribution=None)])
    tracker, clock = FakeTracker(tags_of(TAGS)), Clock()
    with pytest.raises(TagDonorGateError, match="non-empty and distinct"):
        gate_over(tracker, clock, layers=("background", "background"))
    with pytest.raises(TagDonorGateError, match="min_pool_share"):
        gate_over(tracker, clock, min_pool_share=0.0)


def test_the_gated_layers_default_to_the_tracked_ones_and_skip_a_layer_the_model_does_not_build(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert check_layers(None, ("background", "road")) == ("background", "road")
    assert check_layers(("road",), ("background", "road")) == ("road",)
    assert not caplog.records
    with caplog.at_level(logging.WARNING, logger="nurec.systems.tag_donor_gate"):
        kept = check_layers(("background", "dynamic_rigids", "dynamic_deformables"), ("background", "road"))
    assert kept == ("background",)
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1, warnings
    assert "['dynamic_rigids', 'dynamic_deformables']" in warnings[0].getMessage()
    with pytest.raises(TagDonorGateError, match=r"donor_layers names \['trees'\], none of which"):
        check_layers(("trees",), ("background", "road"))


def _strategy_config(**overrides: Any) -> Any:
    relocate = SimpleNamespace(
        same_track_layer_ids=overrides.get("same_track", []), end_iteration=overrides.get("relocate_end", 10_000)
    )
    add = SimpleNamespace(end_iteration=overrides.get("add_end", 10_000))
    return SimpleNamespace(exclude_layer_ids=overrides.get("excluded", []), relocate=relocate, add=add)


def test_the_creation_checks_against_the_strategy_config() -> None:
    check_donor_layers(("background", "trees"), _strategy_config(), 500)
    with pytest.raises(TagDonorGateError, match=r"\['road'\]"):
        check_donor_layers(("background", "road"), _strategy_config(excluded=["road"]), 500)
    with pytest.raises(TagDonorGateError, match=r"\['trees'\]"):
        check_donor_layers(("background", "trees"), _strategy_config(same_track=["trees"]), 500)
    check_donor_layers(("background",), _strategy_config(relocate_end=400, add_end=600), 500)  # addition still due
    with pytest.raises(TagDonorGateError, match="no donor draw to gate"):
        check_donor_layers(("background",), _strategy_config(relocate_end=400, add_end=500), 500)
