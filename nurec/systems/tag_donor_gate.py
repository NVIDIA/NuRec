# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tag donor gate: rows the convergence tracker marks as weak are not donors for MCMC relocation and addition.

MCMC relocation and addition clone a donor row drawn in proportion to opacity, and a clone inherits its donor's
standing. From ``system.convergence_tracker.donor_from_step`` on, a live row of a gated layer whose low-contribution bit
matches ANY of ``donor_exclude_rules`` is left out of the donor pool. The tracker follows the strategy's row events
itself, so its tags are in the layer's current row layout and the mask is computed on them directly; it is cached
until the tracker's generation moves (a refresh, a row event, the end of a batch). The strategy applies the masks
through ``MCMCStrategy.set_source_ineligible_rows_provider`` and keeps the per-layer counters
(``donor_exclusion_counts``) read here at each refresh. Nothing on the mask path reads a device value back to the host.

A row appended in the current batch end (a relocation's copy, before the addition that follows it) has no tag yet and
is always eligible. For the rule ``{low_contribution: true}`` (car2sim_15k's) that needs no extra operation: an
appended row carries the fresh tag, live and not low.
"""

from __future__ import annotations

import logging

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from torch import Tensor

from nurec.systems.convergence_tracker import CONTRIBUTION_LOW_BIT, LIVE_BIT


log = logging.getLogger(__name__)


DONOR_COUNT_FIELDS: tuple[str, str, str, str] = ("excluded", "pool", "skipped_events", "events")
"""The strategy's per-layer donor counters, in the order of its int64 (4,) tensors: rows excluded from a donor pool
(live rows only; 0 for a skipped pass), live rows left in the pool, passes whose exclusion the minimum-pool rule
skipped, passes the provider named a mask for. Cumulative over the run."""


class TagDonorGateError(RuntimeError):
    """The donor gate's rules, layers or tracker are not as the gate needs them."""


class DonorTrackerView(Protocol):
    """What the gate reads of a layer's tracker (``ConvergenceTracker``)."""

    @property
    def generation(self) -> int: ...

    def tags_view(self) -> Tensor: ...

    def unknown_rows(self) -> Tensor | None: ...


@dataclass(frozen=True)
class DonorRule:
    """One exclusion rule: the low-contribution bit a live row must carry (True) or not carry (False)."""

    low_contribution: bool

    def describe(self) -> dict[str, Any]:
        """The rule for the log and the records."""
        return {"low_contribution": self.low_contribution}


@dataclass(frozen=True)
class DonorRules:
    """The exclusion rules."""

    rules: tuple[DonorRule, ...]

    @property
    def low_contribution_only(self) -> bool:
        """Whether every rule selects the low-contribution rows: the mask is then one expression, and the rows
        appended in this batch end (fresh tag, not low) are never matched."""
        return all(rule.low_contribution for rule in self.rules)

    def describe(self) -> list[dict[str, Any]]:
        return [rule.describe() for rule in self.rules]


def donor_rules(configured: Sequence[Any]) -> DonorRules:
    """The config's ``donor_exclude_rules`` (each with ``low_contribution``). A rule that leaves it None is refused:
    it would exclude every live row."""

    if not configured:
        raise TagDonorGateError("the tag donor gate needs at least one rule")
    rules = []
    for number, rule in enumerate(configured):
        if rule.low_contribution is None:
            raise TagDonorGateError(
                f"donor_exclude_rules[{number}] sets no filter: it would exclude every live row from the donor pool"
            )
        rules.append(DonorRule(low_contribution=bool(rule.low_contribution)))
    # Two equal rules match the same rows; keep each once, in order.
    return DonorRules(rules=tuple(dict.fromkeys(rules)))


def low_contribution_mask(tags: Tensor) -> Tensor:
    """bool (N,): the live rows carrying the low-contribution bit. Device only."""

    return ((tags & CONTRIBUTION_LOW_BIT) != 0) & ((tags & LIVE_BIT) != 0)


def ineligible_from_tags(tags: Tensor, rules: DonorRules) -> Tensor:
    """bool (N,): the live rows whose tag matches some rule; a dead row never matches. Device only."""

    low = (tags & CONTRIBUTION_LOW_BIT) != 0
    live = (tags & LIVE_BIT) != 0
    selections = {rule.low_contribution for rule in rules.rules}
    if selections == {True}:
        return low & live
    if selections == {False}:
        return ~low & live
    return live


@dataclass(frozen=True)
class _LayerMask:
    key: tuple[int, int]  # the tracker, its generation
    mask: Tensor


class TagDonorGate:
    """Donor exclusion masks from the convergence tags, for the strategy's relocation and addition.

    ``tracker_of(layer)`` returns the layer's tracker, ``step_provider()`` the system's global step, ``counts()`` the
    strategy's ``donor_exclusion_counts`` (cumulative int64 (4,) device tensors per layer). The gate acts once
    ``step_provider() >= from_step``.
    """

    def __init__(
        self,
        *,
        rules: DonorRules,
        layers: Sequence[str],
        from_step: int,
        min_pool_share: float,
        tracker_of: Callable[[str], DonorTrackerView],
        step_provider: Callable[[], int],
        counts: Callable[[], Mapping[str, Tensor]],
    ) -> None:
        if not rules.rules:
            raise TagDonorGateError("the tag donor gate needs at least one rule")
        if not layers or len(set(layers)) != len(layers):
            raise TagDonorGateError(f"donor layers must be non-empty and distinct, got {list(layers)}")
        if not (0.0 < float(min_pool_share) <= 1.0):
            raise TagDonorGateError(f"donor min_pool_share must be in (0, 1], got {min_pool_share}")
        self._rules = rules
        self._layers = tuple(layers)
        self._from_step = int(from_step)
        self._min_pool_share = float(min_pool_share)
        self._tracker_of = tracker_of
        self._step_provider = step_provider
        self._counts = counts
        self._cache: dict[str, _LayerMask] = {}
        self.recomputes = 0

    @property
    def rules(self) -> DonorRules:
        return self._rules

    @property
    def layer_ids(self) -> tuple[str, ...]:
        return self._layers

    @property
    def from_step(self) -> int:
        return self._from_step

    @property
    def min_pool_share(self) -> float:
        return self._min_pool_share

    @property
    def acting(self) -> bool:
        return int(self._step_provider()) >= self._from_step

    def describe(self) -> dict[str, Any]:
        return {
            "from_step": self._from_step,
            "layers": list(self._layers),
            "min_pool_share": self._min_pool_share,
            "exclude_rules": self._rules.describe(),
        }

    def ineligible_rows(self, layer_id: str) -> Tensor | None:
        """bool (N,) over the current rows of ``layer_id``: the rows whose tag at the tracker's last refresh matches an
        exclusion rule; a row appended in this batch end is eligible. None when the gate does not act or the layer is
        not gated."""

        if not self.acting or layer_id not in self._layers:
            return None
        tracker = self._tracker_of(layer_id)
        key = (id(tracker), int(tracker.generation))
        cached = self._cache.get(layer_id)
        if cached is not None and cached.key == key:
            return cached.mask
        with torch.no_grad():
            tags = tracker.tags_view()
            if self._rules.low_contribution_only:
                mask = low_contribution_mask(tags)
            else:
                mask = ineligible_from_tags(tags, self._rules)
                unknown = tracker.unknown_rows()
                if unknown is not None:
                    mask = mask & ~unknown
        self._cache[layer_id] = _LayerMask(key=key, mask=mask)
        self.recomputes += 1
        return mask

    def totals(self, layers: Iterable[str]) -> dict[str, dict[str, int]]:
        """Per gated layer among ``layers``, the strategy's cumulative donor counters (zeros before the first pass).
        Reads each gated layer's counters back once (one device-to-host copy per layer): call it where the host waits
        anyway (a refresh)."""

        counts = self._counts()
        names = [layer for layer in layers if layer in self._layers]
        if not names:
            return {}
        width = len(DONOR_COUNT_FIELDS)
        rows = [
            counts[layer].to(torch.int64).reshape(width).cpu()
            if layer in counts
            else torch.zeros(width, dtype=torch.int64)
            for layer in names
        ]
        values = torch.stack(rows).tolist()
        return {layer: dict(zip(DONOR_COUNT_FIELDS, map(int, row))) for layer, row in zip(names, values)}


def window_counts(total: Mapping[str, int], previous: Mapping[str, int] | None) -> dict[str, int]:
    """The counters since the previous reading (``previous`` None = since the start)."""

    return {field: int(total[field]) - int(0 if previous is None else previous[field]) for field in DONOR_COUNT_FIELDS}


def excluded_share(window: Mapping[str, int]) -> float | None:
    """The excluded share of the live rows over a window's passes, ``excluded / (excluded + pool)``; None without a
    pass (or without a live row)."""

    live = int(window["excluded"]) + int(window["pool"])
    if int(window["events"]) == 0 or live == 0:
        return None
    return int(window["excluded"]) / live


def check_layers(gated: Sequence[str] | None, tracked: Sequence[str], leaf: str = "donor_layers") -> tuple[str, ...]:
    """The gated layers: every tracked layer when ``gated`` is None, else the named layers the tracker tracks.

    The tracker tracks every Gaussian layer the model builds, so a named layer it does not track is one this model did
    not build (a clip without pedestrian or vehicle tracks builds no dynamic layer for them). Such layers are skipped
    with one warning naming them, so one preset serves clips with and without those tracks; refused when no named
    layer is built."""

    if gated is None:
        return tuple(tracked)
    absent = [layer for layer in gated if layer not in tracked]
    present = tuple(layer for layer in gated if layer in tracked)
    if not present:
        raise TagDonorGateError(
            f"convergence_tracker.{leaf} names {list(gated)}, none of which this model builds (tracked layers "
            f"{list(tracked)})"
        )
    if absent:
        log.warning(
            "convergence_tracker.%s names %s, which this model does not build (tracked layers %s); the donor gate "
            "skips them",
            leaf,
            absent,
            list(tracked),
        )
    return present


def check_donor_layers(layers: Sequence[str], strategy_config: Any, from_step: int) -> None:
    """Refuse a donor layer the MCMC strategy never samples donors from through the provider: a layer it excludes
    (``exclude_layer_ids``: in no relocation or addition pool) or a same-track layer (relocated by its own pass, which
    does not read the provider), and a ``from_step`` at or after both the last relocation and the last addition step."""

    excluded = set(strategy_config.exclude_layer_ids)
    same_track = set(strategy_config.relocate.same_track_layer_ids)
    bad = sorted(layer for layer in layers if layer in excluded or layer in same_track)
    if bad:
        raise TagDonorGateError(
            f"convergence_tracker.donor_layers names {bad}, which the strategy's shared or own-pool relocation and "
            "addition do not sample donors from through the gate (exclude_layer_ids or relocate.same_track_layer_ids); "
            "set donor_layers"
        )
    last = max(int(strategy_config.relocate.end_iteration), int(strategy_config.add.end_iteration))
    if last <= int(from_step):
        raise TagDonorGateError(
            f"convergence_tracker.donor_from_step {from_step} is at or after the strategy's last relocation and "
            f"addition steps (relocate.end_iteration {strategy_config.relocate.end_iteration}, add.end_iteration "
            f"{strategy_config.add.end_iteration}): there is no donor draw to gate"
        )
