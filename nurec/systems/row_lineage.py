# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A lineage id per Gaussian row that survives the MCMC strategy's row moves: the reference follower of the strategy's
row listeners.

Row indices do not survive densification (relocation drops dead rows and appends copies, addition appends children, the
checkpoint-time sort reorders every row), so each row carries an int64 id, an int32 birth step and a uint8 birth kind
(``BIRTH_SEED``, ``BIRTH_RELOCATION``, ``BIRTH_ADDITION``) that follow it through the strategy's three row listeners
(:meth:`RowLineage.attach`); every appended row gets a fresh id from the layer's counter. The row count each event
appended is checked against the model, so a row change nobody reported fails loudly. With an ``events_path`` every
applied event is also written to ``lineage.jsonl`` (one line per layer and event, with ``events/`` parents files)::

    {"step", "kind": "relocate" | "add" | "permute", "layer", "rows_before", "rows_after",
     "first_child_id", "children", "parents_known", "parents_file"}

No training path builds one: the convergence tracker follows the listeners itself
(``nurec/systems/convergence_tracking.py``). The strategy's listener tests (``mcmc_row_listener_test``,
``mcmc_warmup_cull_test``) check the events against it, parents included, so the target is test-only.
"""

from __future__ import annotations

import json
import re
import time

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCRowRelocation, MCMCStrategy


# Parents files hold int32 ids; the largest id one accepts is one below this bound.
INT32_ID_LIMIT = 2**31 - 1
EVENTS_DIRECTORY = "events"
KIND_RELOCATE = "relocate"
KIND_ADD = "add"
KIND_PERMUTE = "permute"
BIRTH_SEED, BIRTH_RELOCATION, BIRTH_ADDITION = 0, 1, 2
BIRTH_KINDS: tuple[str, str, str] = ("seed", "relocation", "addition")
"""Birth kind names by code."""
_BIRTH_OF_EVENT: dict[str, int] = {KIND_RELOCATE: BIRTH_RELOCATION, KIND_ADD: BIRTH_ADDITION}
# Layer ids go into file names; anything outside this set is refused rather than escaped.
_LAYER_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


class RowAccountingError(RuntimeError):
    """The lineage's row count of a layer and the model's disagree: a row change was not reported to the lineage."""

    def __init__(self, layer: str, tracked: int | None, actual: int | None, detail: str = "") -> None:
        self.layer = layer
        self.tracked = tracked
        self.actual = actual
        if tracked is None:
            message = f"row accounting of layer {layer!r}: the lineage does not follow this layer"
            if actual is not None:
                message += f" (the model holds {actual} rows)"
        elif actual is None:
            message = f"row accounting of layer {layer!r}: the lineage tracks {tracked} rows, the model reports none"
        else:
            message = f"row accounting of layer {layer!r}: the lineage tracks {tracked} rows, the model holds {actual}"
        super().__init__(f"{message}; {detail}" if detail else message)


@dataclass
class _LayerLineage:
    """One layer's ids, birth steps and birth kinds (device tensors, replaced on every change, never written in
    place)."""

    ids: torch.Tensor  # int64 (rows,)
    birth_steps: torch.Tensor  # int32 (rows,)
    birth_kinds: torch.Tensor  # uint8 (rows,): BIRTH_SEED, BIRTH_RELOCATION or BIRTH_ADDITION
    rows: int  # host copy of ids.numel(), so counts never need the device
    next_id: int  # the next fresh id of this layer


@dataclass
class _Change:
    """One layer's checked change from one event, installed only once every layer of the event has been checked."""

    layer: str
    kind: str
    rows_before: int
    kept_ids: torch.Tensor  # the layer's surviving ids in their new order (all of them for an addition)
    kept_births: torch.Tensor  # their birth steps, same order
    kept_kinds: torch.Tensor  # their birth kinds, same order
    children: int  # fresh rows appended after them
    parents: torch.Tensor | None  # the children's parent ids when known and there are children, else None
    parents_file: str | None  # where ``parents`` is written (relative to the log's directory), else None


def _require_int(name: str, value: object, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


class RowLineage:
    """Per layer: int64 ids, int32 birth steps and uint8 birth kinds (device), a monotonic id counter, an event log.

    ``rows_by_layer`` names every layer followed and its row count at construction; ``step`` is the birth step of
    those rows (the run's start step on a fresh run). ``events_path`` is the ``lineage.jsonl`` to create (refused if
    it exists), or None to keep the ids without writing any file. ``rows_provider(layer)`` returns the layer's current
    row count as the model holds it; the listeners call it after each event to learn how many rows the event appended.
    """

    def __init__(
        self,
        rows_by_layer: Mapping[str, int],
        step: int,
        device: torch.device,
        events_path: Path | None,
        rows_provider: Callable[[str], int],
    ) -> None:
        self._device = torch.device(device)
        self._step = self._check_step(step)
        self._events_path = None if events_path is None else Path(events_path)
        self._rows_provider = rows_provider
        self._layers: dict[str, _LayerLineage] = {}
        self._lines_written = 0
        self._children_total = 0
        self._listener_ms = 0.0
        self._attached = False
        if self._events_path is not None and self._events_path.exists():
            raise FileExistsError(f"a lineage event log already exists at {self._events_path}; refusing to append")
        for layer, rows in rows_by_layer.items():
            self._check_layer_id(layer)
            count = _require_int(f"rows of layer {layer!r}", rows)
            self._layers[layer] = _LayerLineage(
                ids=torch.arange(count, dtype=torch.int64, device=self._device),
                birth_steps=torch.full((count,), self._step, dtype=torch.int32, device=self._device),
                birth_kinds=torch.full((count,), BIRTH_SEED, dtype=torch.uint8, device=self._device),
                rows=count,
                next_id=count,
            )
        if self._events_path is not None:
            self._events_path.parent.mkdir(parents=True, exist_ok=True)
            # Created empty now so a second lineage on the same path fails at construction, not at its first event.
            self._events_path.touch(exist_ok=False)

    # Wiring.

    def attach(self, strategy: MCMCStrategy) -> None:
        """Registers rows_permuted, rows_relocated and rows_added with the strategy (once)."""

        if self._attached:
            raise RuntimeError("the row lineage is already attached to a strategy")
        strategy.add_row_permutation_listener(self.rows_permuted)
        strategy.add_row_relocation_listener(self.rows_relocated)
        strategy.add_row_addition_listener(self.rows_added)
        self._attached = True

    def note_step(self, step: int) -> None:
        """Tell the lineage the current global step, the step a later permutation's log line carries.

        A permutation (the checkpoint-time sort) does not say its step; the line carries the latest step the lineage
        knows from construction, an event, or this call. Steps never go backwards.
        """

        self._advance_step(step, "note_step")

    # The listeners. Each validates every layer of its event before it changes any state or writes any file, so an
    # event it refuses leaves the lineage, the counters, the step and the log as they were.

    def rows_permuted(self, orders: Mapping[str, torch.Tensor]) -> None:
        """Carry ids and birth steps through a reorder: ``new = old[order]`` per layer named in *orders*."""

        start = time.perf_counter()
        try:
            self._rows_permuted(orders)
        finally:
            self._listener_ms += (time.perf_counter() - start) * 1e3

    def _rows_permuted(self, orders: Mapping[str, torch.Tensor]) -> None:
        changes: list[_Change] = []
        for layer, order in orders.items():
            state = self._state(layer)
            order = order.to(self._device, torch.int64).reshape(-1)
            if int(order.numel()) != state.rows:
                raise RowAccountingError(
                    layer, state.rows, int(order.numel()), "a permutation's order does not cover the layer's rows"
                )
            if state.rows:
                seen = torch.zeros(state.rows, dtype=torch.bool, device=self._device)
                seen[order.clamp(0, state.rows - 1)] = True
                low, high, covered = torch.stack([order.min(), order.max(), seen.all().to(torch.int64)]).tolist()
                if low < 0 or high >= state.rows or not covered:
                    raise ValueError(f"the permutation of layer {layer!r} is not a bijection of its {state.rows} rows")
            changes.append(
                _Change(
                    layer=layer,
                    kind=KIND_PERMUTE,
                    rows_before=state.rows,
                    kept_ids=state.ids[order],
                    kept_births=state.birth_steps[order],
                    kept_kinds=state.birth_kinds[order],
                    children=0,
                    parents=None,
                    parents_file=None,
                )
            )
        self._apply(self._step, changes)

    def rows_relocated(self, relocation: MCMCRowRelocation) -> None:
        """Carry ids through one applied relocation plan: ``ids = ids[keep]`` then fresh ids for the appended rows.

        The appended rows per layer are the layer's rows after the plan (``rows_provider``) less its kept rows; the
        strategy names their sources (``appended_sources_by_layer``) for exactly the plan's layers, their count must
        agree, and the sources' ids are written as the children's parents.
        """

        start = time.perf_counter()
        try:
            self._rows_relocated(relocation)
        finally:
            self._listener_ms += (time.perf_counter() - start) * 1e3

    def _rows_relocated(self, relocation: MCMCRowRelocation) -> None:
        step = self._validated_step(relocation.step, "relocation")
        sources_by_layer = relocation.appended_sources_by_layer
        if set(sources_by_layer) != set(relocation.keep_by_layer):
            raise ValueError(
                f"the relocation names appended sources of layers {sorted(sources_by_layer)} but keep masks of "
                f"{sorted(relocation.keep_by_layer)}; each layer the plan covered needs both"
            )
        changes: list[_Change] = []
        for layer, keep in relocation.keep_by_layer.items():
            state = self._state(layer)
            keep = keep.to(self._device).reshape(-1)
            if keep.dtype != torch.bool:
                raise TypeError(f"the relocation keep mask of layer {layer!r} is {keep.dtype}, not bool")
            if int(keep.numel()) != state.rows:
                raise RowAccountingError(
                    layer, state.rows, int(keep.numel()), "the relocation plan covers a different number of rows"
                )
            # One read-back: the kept rows' index, used for both arrays.
            kept_index = keep.nonzero().squeeze(1)
            kept = int(kept_index.numel())
            rows_after = self._provided_rows(layer)
            children = rows_after - kept
            if children < 0:
                raise RowAccountingError(
                    layer, kept, rows_after, "the model holds fewer rows than the relocation plan kept"
                )
            sources = sources_by_layer[layer].to(self._device, torch.int64).reshape(-1)
            if int(sources.numel()) != children:
                raise RowAccountingError(
                    layer,
                    kept + int(sources.numel()),
                    rows_after,
                    f"the plan kept {kept} rows and names {int(sources.numel())} appended sources",
                )
            # An event without children has no parents (its log line says so, as an addition's does).
            parents: torch.Tensor | None = None
            if children:
                self._require_kept_rows(layer, sources, keep)
                parents = state.ids[sources]
            changes.append(
                _Change(
                    layer=layer,
                    kind=KIND_RELOCATE,
                    rows_before=state.rows,
                    kept_ids=state.ids[kept_index],
                    kept_births=state.birth_steps[kept_index],
                    kept_kinds=state.birth_kinds[kept_index],
                    children=children,
                    parents=parents,
                    parents_file=None if parents is None else self._parents_file(step, layer, KIND_RELOCATE, state),
                )
            )
        self._apply(step, changes)

    def rows_added(self, event: MCMCAdditionEvent) -> None:
        """Append fresh ids for an addition's children, per layer, with their parents' ids.

        ``event.parent_indices`` are pool positions (the layers of ``event.layer_ids`` concatenated, ``rows_before``
        rows each). gsplat appends each child to the layer its parent lies in, in parent order, so a layer's children
        are the parents inside its pool range; their count must equal the layer's growth as the model reports it.
        """

        start = time.perf_counter()
        try:
            self._rows_added(event)
        finally:
            self._listener_ms += (time.perf_counter() - start) * 1e3

    def _rows_added(self, event: MCMCAdditionEvent) -> None:
        step = self._validated_step(event.step, "addition")
        layer_ids = tuple(event.layer_ids)
        if set(layer_ids) != set(event.rows_before) or len(set(layer_ids)) != len(layer_ids):
            raise ValueError(f"the addition's pool layers {layer_ids} and its row counts {event.rows_before} disagree")
        starts: list[int] = []
        total = 0
        for layer in layer_ids:
            state = self._state(layer)
            before = int(event.rows_before[layer])
            if before != state.rows:
                raise RowAccountingError(
                    layer, state.rows, before, "the addition's pool counted a different layer size"
                )
            starts.append(total)
            total += before
        parents_pool = event.parent_indices.to(self._device, torch.int64).reshape(-1)
        count = int(parents_pool.numel())
        if count and not layer_ids:
            raise ValueError("an addition with children has no pool layers")
        # One read-back for the whole event: the parents' bounds and the children per layer.
        counts_per_layer = [0] * len(layer_ids)
        ordered = parents_pool
        if count:
            stops = torch.tensor(starts[1:] + [total], dtype=torch.int64, device=self._device)
            owner = torch.bucketize(parents_pool, stops, right=True)
            bounds_and_counts = torch.cat(
                [
                    torch.stack([parents_pool.min(), parents_pool.max()]),
                    torch.bincount(owner.clamp(max=len(layer_ids) - 1), minlength=len(layer_ids)),
                ]
            ).tolist()
            low, high = bounds_and_counts[0], bounds_and_counts[1]
            if low < 0 or high >= total:
                raise ValueError(f"addition parents span pool positions [{low}, {high}], the pool holds {total} rows")
            counts_per_layer = [int(value) for value in bounds_and_counts[2:]]
            # Stable, so each layer's parents keep the plan's order, which is the order its children were appended.
            ordered = parents_pool[torch.argsort(owner, stable=True)]
        if sum(counts_per_layer) != count:
            raise RuntimeError(f"{count} addition parents, {sum(counts_per_layer)} placed in the pool's layers")
        changes: list[_Change] = []
        offset = 0
        for layer, start, children in zip(layer_ids, starts, counts_per_layer, strict=True):
            state = self._state(layer)
            rows_after = self._provided_rows(layer)
            if rows_after - state.rows != children:
                raise RowAccountingError(
                    layer,
                    state.rows + children,
                    rows_after,
                    f"the addition drew {children} parents in this layer, the layer grew by {rows_after - state.rows}",
                )
            parents = state.ids[ordered[offset : offset + children] - start] if children else None
            offset += children
            changes.append(
                _Change(
                    layer=layer,
                    kind=KIND_ADD,
                    rows_before=state.rows,
                    kept_ids=state.ids,
                    kept_births=state.birth_steps,
                    kept_kinds=state.birth_kinds,
                    children=children,
                    parents=parents,
                    parents_file=None if parents is None else self._parents_file(step, layer, KIND_ADD, state),
                )
            )
        self._apply(step, changes)

    # Reads.

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self._layers)

    @property
    def events_path(self) -> Path | None:
        return self._events_path

    @property
    def lines_written(self) -> int:
        """Lines in ``lineage.jsonl`` so far (one per layer per applied event)."""
        return self._lines_written

    @property
    def listener_ms(self) -> float:
        """Host wall time spent in the three listeners so far, in milliseconds (device work is not waited for)."""
        return self._listener_ms

    @property
    def children_total(self) -> int:
        """Fresh ids handed out by events so far (the sum of ``children`` over the log)."""
        return self._children_total

    def ids(self, layer: str) -> torch.Tensor:
        """A copy of the layer's ids, int64 ``(rows,)``, in its current row order; writing into it changes nothing
        here."""
        return self._state(layer).ids.clone()

    def birth_steps(self, layer: str) -> torch.Tensor:
        """A copy of the layer's birth steps, int32 ``(rows,)``, in its current row order (as :meth:`ids`)."""
        return self._state(layer).birth_steps.clone()

    def birth_kinds(self, layer: str) -> torch.Tensor:
        """A copy of the layer's birth kinds, uint8 ``(rows,)``, in its current row order (as :meth:`ids`):
        ``BIRTH_SEED`` (0), ``BIRTH_RELOCATION`` (1) or ``BIRTH_ADDITION`` (2)."""
        return self._state(layer).birth_kinds.clone()

    def rows(self, layer: str) -> int:
        return self._state(layer).rows

    def next_id(self, layer: str) -> int:
        """The id the layer's next fresh row will get (every id handed out so far is below it)."""
        return self._state(layer).next_id

    def check(self, rows_by_layer: Mapping[str, int]) -> None:
        """Raise :class:`RowAccountingError` unless the model's row count of every layer equals the lineage's.

        *rows_by_layer* must name exactly the layers followed. Host integers only; no device read.
        """

        for layer in self._layers:
            if layer not in rows_by_layer:
                raise RowAccountingError(layer, self._layers[layer].rows, None)
        for layer, actual in rows_by_layer.items():
            state = self._layers.get(layer)
            if state is None:
                raise RowAccountingError(layer, None, int(actual))
            if int(actual) != state.rows:
                raise RowAccountingError(layer, state.rows, int(actual))

    # Internals.

    def _state(self, layer: str) -> _LayerLineage:
        state = self._layers.get(layer)
        if state is None:
            raise RowAccountingError(layer, None, None, f"it follows only {sorted(self._layers)}")
        return state

    def _provided_rows(self, layer: str) -> int:
        return _require_int(f"rows_provider({layer!r})", self._rows_provider(layer))

    @staticmethod
    def _check_layer_id(layer: str) -> None:
        if not isinstance(layer, str) or not _LAYER_ID_PATTERN.fullmatch(layer):
            raise ValueError(f"layer id {layer!r} cannot name a lineage file (letters, digits, '_', '.', '-')")

    @staticmethod
    def _check_step(step: object) -> int:
        value = _require_int("step", step)
        if value >= INT32_ID_LIMIT:
            raise ValueError(f"step {value} does not fit the int32 birth steps")
        return value

    def _validated_step(self, step: int | None, what: str) -> int:
        """The event's step, checked (present, int32, not before the last one); the lineage's step is not moved."""
        if step is None:
            raise ValueError(f"a {what} event without a step cannot give birth steps")
        value = self._check_step(step)
        if value < self._step:
            raise ValueError(f"a {what} event at step {value} after step {self._step}; steps never go backwards")
        return value

    def _advance_step(self, step: int | None, what: str) -> int:
        self._step = self._validated_step(step, what)
        return self._step

    def _require_kept_rows(self, layer: str, sources: torch.Tensor, keep: torch.Tensor) -> None:
        """The appended rows' sources must be rows of the layer the plan kept (one read-back)."""
        rows = int(keep.numel())
        if rows == 0:
            raise ValueError(f"relocation sources named in layer {layer!r}, which had no rows")
        low, high, all_kept = torch.stack(
            [sources.min(), sources.max(), keep[sources.clamp(0, rows - 1)].all().to(torch.int64)]
        ).tolist()
        if low < 0 or high >= rows or not all_kept:
            raise ValueError(
                f"the relocation's appended sources of layer {layer!r} span rows [{low}, {high}] of {rows}, or name a "
                "row the plan dropped"
            )

    def _parents_file(self, step: int, layer: str, kind: str, state: _LayerLineage) -> str:
        """The parents file an event's layer will write (relative to the log), checked before anything changes: it
        must not exist yet, and the parent ids (all below the layer's counter) must fit int32."""
        relative = f"{EVENTS_DIRECTORY}/step-{step:06d}.{layer}.{kind}.parents.i32"
        if self._events_path is None:
            return relative
        target = self._events_path.parent / relative
        if target.exists():
            raise FileExistsError(f"a parents file already exists at {target}; two {kind} events of one step?")
        if state.next_id > INT32_ID_LIMIT:
            raise OverflowError(f"parent ids of layer {layer!r} may reach {state.next_id - 1}; they do not fit int32")
        return relative

    def _apply(self, step: int, changes: list[_Change]) -> None:
        """Install validated changes: each layer's kept rows followed by its fresh rows; then write its parents file
        and its log line. Moves the lineage's step to the event's. A change of a kind that cannot give birth (a
        permutation) with children is refused before anything is installed."""
        for change in changes:
            if change.children and change.kind not in _BIRTH_OF_EVENT:
                raise RuntimeError(
                    f"a {change.kind} event of layer {change.layer!r} appended {change.children} rows; only relocations "
                    "and additions give birth"
                )
        self._step = step
        for change in changes:
            state = self._layers[change.layer]
            first_child = state.next_id
            children = change.children
            fresh = torch.arange(first_child, first_child + children, dtype=torch.int64, device=self._device)
            state.ids = torch.cat([change.kept_ids, fresh])
            state.birth_steps = torch.cat(
                [change.kept_births, torch.full((children,), step, dtype=torch.int32, device=self._device)]
            )
            born = _BIRTH_OF_EVENT.get(change.kind, BIRTH_SEED)  # a permutation has no children (checked above)
            state.birth_kinds = torch.cat(
                [change.kept_kinds, torch.full((children,), born, dtype=torch.uint8, device=self._device)]
            )
            kept = int(change.kept_ids.numel())
            state.rows = kept + children
            state.next_id = first_child + children
            self._children_total += children
            if self._events_path is None:
                continue
            if change.parents is not None:
                if change.parents_file is None or int(change.parents.numel()) != children:
                    raise RuntimeError(f"parents of layer {change.layer!r} without a file or not one per child")
                target = self._events_path.parent / change.parents_file
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(change.parents.to(torch.int32).cpu().numpy().astype("<i4").tobytes())
            record: dict[str, Any] = {
                "step": step,
                "kind": change.kind,
                "layer": change.layer,
                "rows_before": change.rows_before,
                "rows_after": state.rows,
                "first_child_id": first_child,
                "children": children,
                "parents_known": change.parents is not None,
                "parents_file": change.parents_file if change.parents is not None else None,
            }
            with self._events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            self._lines_written += 1


def read_parents(events_path: Path, record: Mapping[str, Any]) -> np.ndarray:
    """The parent ids one ``lineage.jsonl`` record names (int32, one per child).

    A record without children gives an empty array; a record with children whose parents are unknown raises.
    """

    if int(record["children"]) == 0:
        return np.zeros(0, dtype="<i4")
    relative = record.get("parents_file")
    if not record.get("parents_known") or relative is None:
        raise ValueError(f"the record of step {record.get('step')} ({record.get('kind')}) has no parents file")
    values = np.fromfile(Path(events_path).parent / str(relative), dtype="<i4")
    if int(values.size) != int(record["children"]):
        raise ValueError(f"{relative} holds {int(values.size)} parents for {record['children']} children")
    return values
