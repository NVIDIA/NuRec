# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The row lineage on synthetic strategy events, on the CPU.

Each test builds the events the MCMC strategy hands its listeners (a permutation's orders, a relocation's keep masks
and appended sources, an addition's pool parents) and a row-count provider standing in for the model, and reads the
ids, the birth steps and ``lineage.jsonl`` back. The strategy end of the listeners is covered by
``nurec/models/gaussians/strategies/mcmc_row_listener_test.py``.
"""

from __future__ import annotations

import json

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCRowRelocation
from nurec.systems.row_lineage import (
    BIRTH_ADDITION,
    BIRTH_KINDS,
    BIRTH_RELOCATION,
    BIRTH_SEED,
    INT32_ID_LIMIT,
    RowAccountingError,
    RowLineage,
    _Change,
    read_parents,
)


CPU = torch.device("cpu")


class _Model:
    """The row counts the lineage asks for after each event (``rows_provider``)."""

    def __init__(self, rows: dict[str, int]) -> None:
        self.rows = dict(rows)

    def __call__(self, layer: str) -> int:
        return self.rows[layer]


def _lineage(tmp_path: Path, rows: dict[str, int], step: int = 0) -> tuple[RowLineage, _Model, Path]:
    model = _Model(rows)
    path = tmp_path / "convergence" / "lineage.jsonl"
    return RowLineage(rows, step, CPU, path, model), model, path


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _ids(lineage: RowLineage, layer: str) -> list[int]:
    return [int(value) for value in lineage.ids(layer).tolist()]


def _births(lineage: RowLineage, layer: str) -> list[int]:
    return [int(value) for value in lineage.birth_steps(layer).tolist()]


def _relocation(step: int, keep: dict[str, list[bool]], sources: dict[str, list[int]]) -> MCMCRowRelocation:
    return MCMCRowRelocation(
        step=step,
        keep_by_layer={layer: torch.tensor(mask, dtype=torch.bool) for layer, mask in keep.items()},
        appended_sources_by_layer={layer: torch.tensor(rows, dtype=torch.int64) for layer, rows in sources.items()},
    )


def _addition(step: int, rows_before: dict[str, int], parents: list[int]) -> MCMCAdditionEvent:
    return MCMCAdditionEvent(
        step=step,
        layer_ids=tuple(rows_before),
        rows_before=dict(rows_before),
        parent_indices=torch.tensor(parents, dtype=torch.int64),
    )


def test_rows_alive_at_construction_get_ids_in_row_order_and_the_start_step(tmp_path: Path) -> None:
    lineage, _, path = _lineage(tmp_path, {"background": 4, "road": 2}, step=0)
    assert _ids(lineage, "background") == [0, 1, 2, 3] and _ids(lineage, "road") == [0, 1]
    assert _births(lineage, "background") == [0, 0, 0, 0]
    assert lineage.ids("road").dtype == torch.int64 and lineage.birth_steps("road").dtype == torch.int32
    assert lineage.rows("background") == 4 and lineage.next_id("background") == 4
    assert lineage.layers == ("background", "road")
    # The log exists from construction and is empty; a second lineage on it is refused.
    assert path.read_text() == ""
    with pytest.raises(FileExistsError, match="already exists"):
        RowLineage({"background": 4}, 0, CPU, path, _Model({"background": 4}))


def test_a_permutation_keeps_ids_a_bijection(tmp_path: Path) -> None:
    lineage, _, path = _lineage(tmp_path, {"background": 5, "road": 3}, step=100)
    lineage.note_step(250)
    order = [3, 0, 4, 1, 2]
    lineage.rows_permuted({"background": torch.tensor(order)})
    assert _ids(lineage, "background") == order
    assert sorted(_ids(lineage, "background")) == list(range(5))
    assert _ids(lineage, "road") == [0, 1, 2]
    (line,) = _lines(path)
    assert line == {
        "step": 250,
        "kind": "permute",
        "layer": "background",
        "rows_before": 5,
        "rows_after": 5,
        "first_child_id": 5,
        "children": 0,
        "parents_known": False,
        "parents_file": None,
    }
    # Applying the inverse order brings every id back to its row.
    inverse = torch.empty(5, dtype=torch.int64)
    inverse[torch.tensor(order)] = torch.arange(5)
    lineage.rows_permuted({"background": inverse})
    assert _ids(lineage, "background") == [0, 1, 2, 3, 4]


def test_a_permutation_that_is_not_a_bijection_or_has_the_wrong_length_is_refused(tmp_path: Path) -> None:
    lineage, _, _ = _lineage(tmp_path, {"background": 4})
    with pytest.raises(ValueError, match="not a bijection"):
        lineage.rows_permuted({"background": torch.tensor([0, 0, 1, 2])})
    with pytest.raises(ValueError, match="not a bijection"):
        lineage.rows_permuted({"background": torch.tensor([0, 1, 2, 4])})
    with pytest.raises(RowAccountingError, match="tracks 4 rows, the model holds 3"):
        lineage.rows_permuted({"background": torch.tensor([0, 1, 2])})
    assert _ids(lineage, "background") == [0, 1, 2, 3]


def test_a_relocation_keeps_kept_ids_in_order_and_gives_appended_rows_fresh_consecutive_ids(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 6, "road": 3})
    keep = [True, False, True, True, False, True]
    # Two dead background rows dropped; three copies appended to background (sources 0, 3, 3) and one to road
    # (source 2): gsplat appends each copy to its source's layer, so the shared pool moved a row to background.
    model.rows = {"background": 4 + 3, "road": 3 - 1 + 1}
    lineage.rows_relocated(
        _relocation(
            100,
            {"background": keep, "road": [True, False, True]},
            {"background": [0, 3, 3], "road": [2]},
        )
    )
    assert _ids(lineage, "background") == [0, 2, 3, 5, 6, 7, 8]
    assert _births(lineage, "background") == [0, 0, 0, 0, 100, 100, 100]
    assert _ids(lineage, "road") == [0, 2, 3]
    assert _births(lineage, "road") == [0, 0, 100]
    background, road = _lines(path)
    assert background["kind"] == "relocate" and background["step"] == 100
    assert (background["rows_before"], background["rows_after"]) == (6, 7)
    assert (background["first_child_id"], background["children"]) == (6, 3)
    assert background["parents_known"] is True
    assert background["parents_file"] == "events/step-000100.background.relocate.parents.i32"
    assert read_parents(path, background).tolist() == [0, 3, 3]
    assert (road["first_child_id"], road["children"], road["rows_after"]) == (3, 1, 3)
    assert read_parents(path, road).tolist() == [2]
    # The parents are ids, not rows: after a reorder the next relocation's parents name the moved rows' ids.
    lineage.rows_permuted({"road": torch.tensor([2, 0, 1])})
    assert _ids(lineage, "road") == [3, 0, 2]
    model.rows["road"] = 3
    lineage.rows_relocated(_relocation(200, {"road": [False, True, True]}, {"road": [1]}))
    assert _ids(lineage, "road") == [0, 2, 4]
    assert read_parents(path, _lines(path)[-1]).tolist() == [0]


def test_a_relocation_whose_counts_disagree_with_the_model_is_refused(tmp_path: Path) -> None:
    lineage, model, _ = _lineage(tmp_path, {"background": 4})
    # The model grew by one more row than the sources the plan names.
    model.rows["background"] = 5
    with pytest.raises(RowAccountingError, match="names 1 appended sources"):
        lineage.rows_relocated(_relocation(100, {"background": [False, True, True, True]}, {"background": [1]}))
    # A keep mask over a different number of rows than the lineage follows.
    with pytest.raises(RowAccountingError, match="tracks 4 rows, the model holds 3"):
        lineage.rows_relocated(_relocation(100, {"background": [True, True, True]}, {"background": []}))
    # A source the plan dropped.
    model.rows["background"] = 4
    with pytest.raises(ValueError, match="row the plan dropped"):
        lineage.rows_relocated(_relocation(100, {"background": [False, True, True, True]}, {"background": [0]}))
    # Nothing was applied by the refused events.
    assert _ids(lineage, "background") == [0, 1, 2, 3]


def test_an_addition_appends_fresh_ids_with_parents_from_pool_positions_across_two_layers(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 5, "road": 3, "dynamic": 2})
    # Make the ids differ from the rows first, so a parent read by row instead of by id would show.
    model.rows["background"] = 5
    lineage.rows_relocated(_relocation(100, {"background": [False, True, True, True, True]}, {"background": [4]}))
    assert _ids(lineage, "background") == [1, 2, 3, 4, 5]
    # Pool = background (rows 0-4) then road (rows 5-7); dynamic is not pooled. Parents interleave the layers.
    parents = [7, 0, 4, 5, 4, 6]
    model.rows = {"background": 5 + 3, "road": 3 + 3, "dynamic": 2}
    lineage.rows_added(_addition(200, {"background": 5, "road": 3}, parents))
    # Background children are the parents inside 0-4 in plan order (rows 0, 4, 4 = ids 1, 5, 5); road children are
    # the parents inside 5-7 in plan order (road rows 2, 0, 1).
    assert _ids(lineage, "background") == [1, 2, 3, 4, 5, 6, 7, 8]
    assert _births(lineage, "background") == [0, 0, 0, 0, 100, 200, 200, 200]
    assert _ids(lineage, "road") == [0, 1, 2, 3, 4, 5]
    assert _ids(lineage, "dynamic") == [0, 1]
    lines = _lines(path)[1:]
    assert [(line["layer"], line["kind"], line["children"], line["first_child_id"]) for line in lines] == [
        ("background", "add", 3, 6),
        ("road", "add", 3, 3),
    ]
    assert read_parents(path, lines[0]).tolist() == [1, 5, 5]
    assert read_parents(path, lines[1]).tolist() == [2, 0, 1]
    assert lines[0]["parents_file"] == "events/step-000200.background.add.parents.i32"


def test_an_addition_whose_growth_disagrees_with_its_parents_is_refused(tmp_path: Path) -> None:
    lineage, model, _ = _lineage(tmp_path, {"background": 4, "road": 2})
    model.rows = {"background": 6, "road": 2}
    # Two parents in road, but road did not grow.
    with pytest.raises(RowAccountingError, match="drew 0 parents in this layer, the layer grew by 2"):
        lineage.rows_added(_addition(100, {"background": 4, "road": 2}, [4, 5]))
    # A pool position outside the pool.
    with pytest.raises(ValueError, match="span pool positions"):
        lineage.rows_added(_addition(100, {"background": 4, "road": 2}, [0, 6]))
    # A pool size different from what the lineage follows.
    with pytest.raises(RowAccountingError, match="tracks 4 rows, the model holds 5"):
        lineage.rows_added(_addition(100, {"background": 5, "road": 2}, [0]))


def test_check_raises_on_a_row_change_nobody_reported(tmp_path: Path) -> None:
    lineage, _, _ = _lineage(tmp_path, {"background": 4, "road": 2})
    lineage.check({"background": 4, "road": 2})
    with pytest.raises(RowAccountingError) as raised:
        lineage.check({"background": 4, "road": 3})
    assert (raised.value.layer, raised.value.tracked, raised.value.actual) == ("road", 2, 3)
    assert "layer 'road': the lineage tracks 2 rows, the model holds 3" in str(raised.value)
    with pytest.raises(RowAccountingError, match="tracks 2 rows, the model reports none"):
        lineage.check({"background": 4})
    with pytest.raises(RowAccountingError, match="does not follow this layer"):
        lineage.check({"background": 4, "road": 2, "dynamic": 1})


def test_an_event_with_zero_children_writes_a_line_and_changes_nothing(tmp_path: Path) -> None:
    lineage, _, path = _lineage(tmp_path, {"background": 3, "road": 2})
    lineage.rows_relocated(_relocation(100, {"background": [True, True, True]}, {"background": []}))
    lineage.rows_added(_addition(200, {"background": 3, "road": 2}, []))
    assert _ids(lineage, "background") == [0, 1, 2] and _ids(lineage, "road") == [0, 1]
    assert _births(lineage, "background") == [0, 0, 0]
    assert lineage.next_id("background") == 3 and lineage.children_total == 0
    lines = _lines(path)
    assert [(line["kind"], line["layer"], line["children"]) for line in lines] == [
        ("relocate", "background", 0),
        ("add", "background", 0),
        ("add", "road", 0),
    ]
    assert all(line["rows_before"] == line["rows_after"] for line in lines)
    # No children, so no parents: the relocation named its (empty) sources, yet its line says unknown, like the rest.
    assert all(line["parents_known"] is False and line["parents_file"] is None for line in lines)
    for line in lines:
        parents = read_parents(path, line)
        assert parents.dtype == np.dtype("<i4") and parents.size == 0
    assert not (path.parent / "events").exists()


def test_fresh_ids_handed_out_equal_the_children_in_the_log(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 6, "road": 4})
    generator = torch.Generator().manual_seed(7)
    for event in range(12):
        step = 100 * (event + 1)
        layer_rows = {layer: lineage.rows(layer) for layer in lineage.layers}
        if event % 3 == 2:
            orders = {layer: torch.randperm(rows, generator=generator) for layer, rows in layer_rows.items()}
            lineage.note_step(step)
            lineage.rows_permuted(orders)
            continue
        if event % 3 == 0:
            keep = {layer: torch.rand(rows, generator=generator) > 0.3 for layer, rows in layer_rows.items()}
            for mask in keep.values():
                mask[0] = True  # a pool with no live row has no relocation
            sources = {}
            for layer, mask in keep.items():
                kept_rows = torch.where(mask)[0]
                draws = int((~mask).sum())
                sources[layer] = kept_rows[torch.randint(kept_rows.numel(), (draws,), generator=generator)]
                model.rows[layer] = int(mask.sum()) + draws
            lineage.rows_relocated(MCMCRowRelocation(step=step, keep_by_layer=keep, appended_sources_by_layer=sources))
            continue
        pool = sum(layer_rows.values())
        parents = torch.randint(pool, (3,), generator=generator)
        background = int((parents < layer_rows["background"]).sum())
        model.rows = {"background": layer_rows["background"] + background, "road": layer_rows["road"] + 3 - background}
        lineage.rows_added(_addition(step, layer_rows, parents.tolist()))
    lines = _lines(path)
    for layer in lineage.layers:
        children = sum(line["children"] for line in lines if line["layer"] == layer)
        initial = {"background": 6, "road": 4}[layer]
        assert lineage.next_id(layer) == initial + children
        # Ids stay unique, every id is below the counter, and each layer's rows match the model.
        ids = _ids(lineage, layer)
        assert len(set(ids)) == len(ids) and max(ids) < lineage.next_id(layer)
    assert lineage.children_total == sum(line["children"] for line in lines)
    lineage.check(model.rows)


def test_attach_registers_the_three_listeners_once(tmp_path: Path) -> None:
    class _Strategy:
        def __init__(self) -> None:
            self.listeners: dict[str, Callable[[Any], None]] = {}

        def add_row_permutation_listener(self, listener: Callable[[Any], None]) -> None:
            self.listeners["permutation"] = listener

        def add_row_relocation_listener(self, listener: Callable[[Any], None]) -> None:
            self.listeners["relocation"] = listener

        def add_row_addition_listener(self, listener: Callable[[Any], None]) -> None:
            self.listeners["addition"] = listener

    lineage, model, _ = _lineage(tmp_path, {"background": 2})
    strategy = _Strategy()
    lineage.attach(strategy)  # type: ignore[arg-type]
    assert set(strategy.listeners) == {"permutation", "relocation", "addition"}
    model.rows["background"] = 3
    strategy.listeners["addition"](_addition(100, {"background": 2}, [1]))
    assert _ids(lineage, "background") == [0, 1, 2]
    with pytest.raises(RuntimeError, match="already attached"):
        lineage.attach(strategy)  # type: ignore[arg-type]


def test_steps_are_required_and_never_go_backwards(tmp_path: Path) -> None:
    lineage, model, _ = _lineage(tmp_path, {"background": 2}, step=100)
    with pytest.raises(ValueError, match="without a step"):
        lineage.rows_added(_addition(None, {"background": 2}, []))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="steps never go backwards"):
        lineage.rows_added(_addition(50, {"background": 2}, []))
    model.rows["background"] = 2
    lineage.rows_added(_addition(100, {"background": 2}, []))


def test_ids_and_birth_steps_are_copies(tmp_path: Path) -> None:
    lineage, _, _ = _lineage(tmp_path, {"background": 3}, step=7)
    ids = lineage.ids("background")
    births = lineage.birth_steps("background")
    ids.fill_(99)
    births.fill_(-1)
    assert _ids(lineage, "background") == [0, 1, 2] and _births(lineage, "background") == [7, 7, 7]


def _unchanged(lineage: RowLineage, path: Path, layer: str, ids: list[int], next_id: int, lines: int) -> None:
    """The layer's ids and counter, the log length and the absent events directory are as before a refused event."""
    assert _ids(lineage, layer) == ids and lineage.next_id(layer) == next_id
    assert len(_lines(path)) == lines and lineage.lines_written == lines
    assert not (path.parent / "events").exists()


def test_a_refused_two_layer_event_changes_nothing(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 4, "road": 3}, step=10)
    # Relocation: background is consistent (one copy of row 0), road's model count is off by one.
    model.rows = {"background": 4, "road": 4}
    with pytest.raises(RowAccountingError, match="layer 'road'"):
        lineage.rows_relocated(
            _relocation(
                100,
                {"background": [True, False, True, True], "road": [True, True, False]},
                {"background": [0], "road": [1]},
            )
        )
    _unchanged(lineage, path, "background", [0, 1, 2, 3], 4, 0)
    assert _ids(lineage, "road") == [0, 1, 2] and lineage.next_id("road") == 3
    # Addition: background grew by its one child, road grew by one too many.
    model.rows = {"background": 5, "road": 5}
    with pytest.raises(RowAccountingError, match="layer 'road'"):
        lineage.rows_added(_addition(100, {"background": 4, "road": 3}, [1, 5]))
    _unchanged(lineage, path, "background", [0, 1, 2, 3], 4, 0)
    # The step did not move either: a permutation now still carries the construction step.
    lineage.rows_permuted({"background": torch.tensor([1, 0, 2, 3])})
    assert _lines(path)[-1]["step"] == 10


def test_sources_must_name_exactly_the_plans_layers(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 3, "road": 2})
    model.rows = {"background": 3, "road": 2}
    with pytest.raises(ValueError, match=r"appended sources of layers \['background', 'road'\] but keep masks of"):
        lineage.rows_relocated(_relocation(100, {"background": [True, True, True]}, {"background": [], "road": []}))
    with pytest.raises(ValueError, match=r"appended sources of layers \['background'\] but keep masks of"):
        lineage.rows_relocated(
            _relocation(100, {"background": [True, True, True], "road": [True, True]}, {"background": []})
        )
    assert _lines(path) == []


def test_layer_ids_must_match_the_whole_pattern(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot name a lineage file"):
        RowLineage({"road\n": 1}, 0, CPU, tmp_path / "a" / "lineage.jsonl", _Model({"road\n": 1}))


def test_an_unknown_layer_is_named_as_not_followed(tmp_path: Path) -> None:
    lineage, _, _ = _lineage(tmp_path, {"background": 1})
    with pytest.raises(RowAccountingError) as raised:
        lineage.ids("dynamic")
    assert str(raised.value) == (
        "row accounting of layer 'dynamic': the lineage does not follow this layer; it follows only ['background']"
    )
    assert "None" not in str(raised.value)


def test_a_model_holding_fewer_rows_than_the_plan_kept_is_refused(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 4})
    model.rows["background"] = 2
    with pytest.raises(RowAccountingError, match="fewer rows than the relocation plan kept"):
        lineage.rows_relocated(_relocation(100, {"background": [True, False, True, True]}, {"background": []}))
    _unchanged(lineage, path, "background", [0, 1, 2, 3], 4, 0)


def test_an_existing_parents_file_is_refused_before_anything_changes(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 3})
    target = path.parent / "events" / "step-000100.background.relocate.parents.i32"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"")
    model.rows["background"] = 3
    with pytest.raises(FileExistsError, match="already exists"):
        lineage.rows_relocated(_relocation(100, {"background": [False, True, True]}, {"background": [1]}))
    assert _ids(lineage, "background") == [0, 1, 2] and lineage.next_id("background") == 3
    assert _lines(path) == [] and target.read_bytes() == b""


def test_parent_ids_past_int32_are_refused_before_anything_changes(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 3})
    # The counter past the bound: a parent id may no longer fit the int32 parents file.
    lineage._layers["background"].next_id = INT32_ID_LIMIT + 1
    model.rows["background"] = 3
    with pytest.raises(OverflowError, match="do not fit int32"):
        lineage.rows_relocated(_relocation(100, {"background": [False, True, True]}, {"background": [1]}))
    assert _ids(lineage, "background") == [0, 1, 2] and lineage.next_id("background") == INT32_ID_LIMIT + 1
    assert _lines(path) == [] and not (path.parent / "events").exists()


def test_read_parents_refuses_a_file_of_the_wrong_size(tmp_path: Path) -> None:
    lineage, model, path = _lineage(tmp_path, {"background": 3})
    model.rows["background"] = 5
    lineage.rows_added(_addition(100, {"background": 3}, [0, 2]))
    (line,) = _lines(path)
    assert read_parents(path, line).tolist() == [0, 2]
    parents_file = path.parent / line["parents_file"]
    parents_file.write_bytes(parents_file.read_bytes()[:4])
    with pytest.raises(ValueError, match="holds 1 parents for 2 children"):
        read_parents(path, line)


# ------------------------------------------------------------------------------------------------ the birth kinds
def _kinds(lineage: RowLineage, layer: str) -> list[int]:
    return [int(value) for value in lineage.birth_kinds(layer).tolist()]


def test_birth_kinds_follow_relocation_addition_and_permutation(tmp_path: Path) -> None:
    """Background 4 rows (ids 0..3, seeds) and road 2 rows. A relocation at step 100 drops background rows 1 and 3
    and appends two copies of row 0 (ids 4, 5: kind relocation); an addition at step 200 gives background row 2 (pool
    position 1 after the relocation: rows [0, 2, 4, 5]) and road row 1 a child each (kind addition); a permutation
    moves the kinds with their rows."""

    lineage, model, path = _lineage(tmp_path, {"background": 4, "road": 2}, step=0)
    assert BIRTH_KINDS == ("seed", "relocation", "addition")
    assert (BIRTH_SEED, BIRTH_RELOCATION, BIRTH_ADDITION) == (0, 1, 2)
    assert _kinds(lineage, "background") == [0, 0, 0, 0] and lineage.birth_kinds("road").dtype == torch.uint8

    model.rows["background"] = 4
    lineage.rows_relocated(_relocation(100, {"background": [True, False, True, False]}, {"background": [0, 0]}))
    assert _ids(lineage, "background") == [0, 2, 4, 5]
    assert _kinds(lineage, "background") == [BIRTH_SEED, BIRTH_SEED, BIRTH_RELOCATION, BIRTH_RELOCATION]
    assert _births(lineage, "background") == [0, 0, 100, 100]

    model.rows = {"background": 5, "road": 3}
    lineage.rows_added(_addition(200, {"background": 4, "road": 2}, [1, 5]))
    assert _ids(lineage, "background") == [0, 2, 4, 5, 6] and _ids(lineage, "road") == [0, 1, 2]
    assert _kinds(lineage, "background") == [0, 0, 1, 1, BIRTH_ADDITION]
    assert _kinds(lineage, "road") == [0, 0, BIRTH_ADDITION]
    assert _births(lineage, "background") == [0, 0, 100, 100, 200]

    # A relocated row relocated again: the copy is a fresh row of kind relocation, born at the new step.
    lineage.rows_relocated(_relocation(300, {"background": [True, True, False, True, True]}, {"background": [4]}))
    assert _ids(lineage, "background") == [0, 2, 5, 6, 7]
    assert _kinds(lineage, "background") == [0, 0, 1, 2, 1] and _births(lineage, "background") == [0, 0, 100, 200, 300]

    order = [4, 3, 2, 1, 0]
    lineage.rows_permuted({"background": torch.tensor(order)})
    assert _kinds(lineage, "background") == [1, 2, 1, 0, 0] and _ids(lineage, "background") == [7, 6, 5, 2, 0]

    # The event log's format does not change: no birth kind in any record.
    assert all(
        set(line)
        == {
            "step",
            "kind",
            "layer",
            "rows_before",
            "rows_after",
            "first_child_id",
            "children",
            "parents_known",
            "parents_file",
        }
        for line in _lines(path)
    )


def test_birth_kinds_are_copies_and_a_refused_event_leaves_them(tmp_path: Path) -> None:
    lineage, model, _ = _lineage(tmp_path, {"background": 3})
    lineage.birth_kinds("background")[0] = 7
    assert _kinds(lineage, "background") == [0, 0, 0]
    model.rows["background"] = 5  # the model claims two copies, the plan names one source
    with pytest.raises(RowAccountingError):
        lineage.rows_relocated(_relocation(10, {"background": [True, True, False]}, {"background": [0]}))
    assert _kinds(lineage, "background") == [0, 0, 0] and lineage.rows("background") == 3


def test_an_event_kind_that_cannot_give_birth_is_refused_before_anything_changes(tmp_path: Path) -> None:
    """Internal guard (row_lineage._apply): a permutation-kind change with children would append rows of no birth
    kind; it is refused before any state, counter or log line changes."""

    lineage, _, path = _lineage(tmp_path, {"background": 2})
    change = _Change(
        layer="background",
        kind="permute",
        rows_before=2,
        kept_ids=lineage.ids("background"),
        kept_births=lineage.birth_steps("background"),
        kept_kinds=lineage.birth_kinds("background"),
        children=1,
        parents=None,
        parents_file=None,
    )
    with pytest.raises(RuntimeError, match="a permute event of layer 'background' appended 1 rows"):
        lineage._apply(5, [change])
    assert _ids(lineage, "background") == [0, 1] and _kinds(lineage, "background") == [0, 0]
    assert lineage.next_id("background") == 2 and path.read_text() == ""


def test_a_lineage_without_an_event_log_follows_the_same_events_and_writes_no_file(tmp_path: Path) -> None:
    """The same relocation and addition on a lineage with a log and one without (``events_path=None``): identical ids,
    birth steps, kinds and counters, and the one without a log writes nothing."""

    logged, logged_model, path = _lineage(tmp_path / "logged", {"background": 4, "road": 2})
    quiet_dir = tmp_path / "quiet"
    quiet_dir.mkdir()
    quiet_model = _Model({"background": 4, "road": 2})
    quiet = RowLineage({"background": 4, "road": 2}, 0, CPU, None, quiet_model)
    assert quiet.events_path is None
    relocation = _relocation(100, {"background": [True, False, True, False]}, {"background": [0, 0]})
    addition = _addition(200, {"background": 4, "road": 2}, [1, 5])
    for lineage, model in ((logged, logged_model), (quiet, quiet_model)):
        model.rows["background"] = 4
        lineage.rows_relocated(relocation)
        model.rows = {"background": 5, "road": 3}
        lineage.rows_added(addition)
    for layer in ("background", "road"):
        assert _ids(quiet, layer) == _ids(logged, layer)
        assert _births(quiet, layer) == _births(logged, layer)
        assert _kinds(quiet, layer) == _kinds(logged, layer)
        assert quiet.next_id(layer) == logged.next_id(layer)
    assert quiet.children_total == logged.children_total == 4
    assert quiet.lines_written == 0 and len(_lines(path)) == logged.lines_written == 3
    assert list(quiet_dir.iterdir()) == [] and sorted(entry.name for entry in tmp_path.iterdir()) == ["logged", "quiet"]
