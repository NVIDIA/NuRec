# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCMC strategy's row listeners for the convergence tracker's row lineage, on the CPU.

Two strategy hooks are tested here: the addition listener (``add_row_addition_listener``), told of every applied
addition, and the appended sources a relocation announces per layer
(``MCMCRowRelocation.appended_sources_by_layer``). The last test runs a
:class:`~nurec.systems.row_lineage.RowLineage` attached to the real strategy through relocation, addition and a reorder.

gsplat's sampler and ``apply_plan`` entry need CUDA. The plans are built by hand and applied with gsplat's own
staging and commit code (``_apply_plan``) run without the CUDA device check, so the row layout (kept rows, then each
copy appended to its source's layer in plan order) is gsplat's, not a copy of it. Each layer carries a row-aligned
``row_ids`` buffer naming every row's origin, which the publication copies with the rows, so the tests can see where
every row came from.
"""

from __future__ import annotations

import json

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import gsplat.strategy.mcmc_scene_update as gsplat_scene_update
import torch

from gsplat.strategy import MCMCOperation, MCMCOwner, MCMCOwnerUpdate, MCMCRowPlan

from nurec.config.model import MCMCStrategyConfig
from nurec.models.gaussians.gaussians_model import BaseGaussianModel
from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCRowRelocation, MCMCStrategy
from nurec.models.gaussians.strategies.selected_gaussian_nodes import SelectedGaussianNodes
from nurec.models.gaussians.strategies.test_utils import make_trainer_cfg
from nurec.models.nn_extensions import TypedModuleDict
from nurec.systems.row_lineage import RowLineage, read_parents


_MCMC = "nurec.models.gaussians.strategies.mcmc"
_ADAPTER = "nurec.models.gaussians.strategies.gsplat_mcmc_adapter"
CPU = torch.device("cpu")
DEAD = 0.001  # below the 0.005 death threshold
LIVE = 0.5
STEP = 1_200


class _Layer(BaseGaussianModel):
    """A static layer with the row parameters, one stepped Adam optimizer and a ``row_ids`` buffer of row origins.

    Built without ``BaseGaussianModel.__init__`` (which needs a full model config); the pieces the strategy and the
    adapter read are set by hand.
    """

    config: Any
    row_ids: torch.Tensor

    def __init__(self, opacities: list[float], first_id: int) -> None:
        torch.nn.Module.__init__(self)
        self.config = cast(Any, SimpleNamespace(density_activation="sigmoid", scale_activation="exp"))
        self.density_activation = cast(Any, torch.sigmoid)
        self.register_buffer("_device_indicator", torch.tensor(0), persistent=False)
        count = len(opacities)
        rows = torch.arange(count, dtype=torch.float32) + first_id
        self.positions = torch.nn.Parameter(rows[:, None].expand(-1, 3).clone())
        self.rotations = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(count, -1).clone())
        self.scales = torch.nn.Parameter(torch.full((count, 3), -3.0))
        self.densities = torch.nn.Parameter(torch.logit(torch.tensor(opacities))[:, None])
        self.extra_signal = torch.nn.Parameter(rows[:, None].expand(-1, 2).clone())
        self.camera_extra_signal = torch.nn.Parameter(rows[:, None].clone())
        self.lidar_extra_signal = torch.nn.Parameter(rows[:, None].clone())
        self.register_buffer("row_ids", torch.arange(count, dtype=torch.int64) + first_id)
        parameters = list(self.get_parameters().values())
        optimizer = torch.optim.Adam(
            [{"params": [parameter], "name": f"layer.row_{index}"} for index, parameter in enumerate(parameters)]
        )
        self.optimizers = [{"optimizer": optimizer}]
        # One step with row-distinct gradients, so the optimizer state gsplat transforms exists.
        for index, parameter in enumerate(parameters):
            shape = (count,) + (1,) * (parameter.ndim - 1)
            parameter.grad = (rows.reshape(shape) + index + 1.0).expand_as(parameter).clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def get_additional_buffers(self) -> dict[str, torch.Tensor]:
        return {"row_ids": self.row_ids}

    def register_mcmc_parameter_hooks(self, name: str, parameter: torch.nn.Parameter) -> None:
        del name, parameter


class _CudaFlagged:
    """A densities view that reports CUDA, so add_new_gaussians' device check passes on these CPU stand-ins."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor
        self.is_cuda = True
        self.device = tensor.device

    def view(self, *shape: int) -> _CudaFlagged:
        return _CudaFlagged(self._tensor.view(*shape))

    def detach(self) -> torch.Tensor:
        return self._tensor.detach()


def _cpu_apply_plan(owners: tuple[MCMCOwner, ...], plan: MCMCRowPlan) -> tuple[MCMCOwnerUpdate, ...]:
    """gsplat's apply_plan without its CUDA device check: same validation, staging and commit code."""
    contexts = []
    start = 0
    for owner in owners:
        stop = start + owner.scene.num_gaussians()
        slots = gsplat_scene_update._discover_optimizer_slots(owner)
        contexts.append(gsplat_scene_update._OwnerContext(owner=owner, start=start, stop=stop, optimizer_slots=slots))
        start = stop
    gsplat_scene_update._validate_mcmc_row_plan(plan, row_count=start, device=CPU)
    return gsplat_scene_update._apply_plan(tuple(contexts), plan)


def _nodes(background: list[float], road: list[float]) -> TypedModuleDict[BaseGaussianModel]:
    """Background rows are numbered from 0, road rows from 500 (their ``row_ids``)."""
    nodes: TypedModuleDict[BaseGaussianModel] = TypedModuleDict(
        cast(Any, {"background": _Layer(background, 0), "road": _Layer(road, 500)})
    )
    for layer_id, model in nodes.items():
        model.refresh_mcmc_scene(layer_id)
    return nodes


def _strategy(nodes: TypedModuleDict[BaseGaussianModel]) -> MCMCStrategy:
    """Both layers in one shared relocation and addition pool."""
    config = {
        "name": "mcmc",
        "relocate": {"start_iteration": 100, "end_iteration": 10_000, "frequency": 100},
        "add": {"start_iteration": 100, "end_iteration": 10_000, "frequency": 100, "max_n_gaussians": 10_000},
        "binom_n_max": 51,
        "opacity_threshold": 0.005,
        "exclude_layer_ids": [],
    }
    with patch("gsplat.has_reloc", return_value=True):
        strategy = MCMCStrategy(
            config=MCMCStrategyConfig.model_validate(config),
            trainer_config=make_trainer_cfg(),
            init_from_datasource=False,
            gaussians_nodes=nodes,
        )
    strategy._topology_step = STEP
    return strategy


def _plan(
    nodes: TypedModuleDict[BaseGaussianModel], operation: MCMCOperation, keep: torch.Tensor, sources: list[int]
) -> MCMCRowPlan:
    """A plan over the pooled rows (background then road) with the split rule's opacity revision."""
    logits = torch.cat([nodes[layer_id].densities.detach().reshape(-1) for layer_id in ("background", "road")])
    log_scales = torch.cat([nodes[layer_id].scales.detach() for layer_id in ("background", "road")])
    source_indices = torch.tensor(sources, dtype=torch.int64)
    occurrences = torch.bincount(source_indices, minlength=logits.numel())[source_indices].float()
    revised = 1.0 - torch.pow(1.0 - torch.sigmoid(logits[source_indices]), 1.0 / (occurrences + 1.0))
    return MCMCRowPlan(
        operation=operation,
        keep=keep,
        source_indices=source_indices,
        revised_opacities=revised.float(),
        revised_scales=(torch.exp(log_scales[source_indices]) * 0.7).float(),
        storage_min_opacity=0.005,
    )


def _add(strategy: MCMCStrategy, nodes: TypedModuleDict[BaseGaussianModel], sources: list[int]) -> MCMCRowPlan:
    """``add_new_gaussians`` with a hand-built plan whose parents are *sources* (pool positions)."""
    selected = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
    assert list(selected.layer_ids) == ["background", "road"]
    densities = torch.cat([torch.sigmoid(nodes[layer_id].densities.detach()) for layer_id in selected.layer_ids])
    setattr(selected, "get_densities", lambda: _CudaFlagged(densities))
    pool = int(densities.numel())
    plan = _plan(nodes, MCMCOperation.ADDITION, torch.ones(pool, dtype=torch.bool), sources)
    with (
        patch(f"{_MCMC}.SelectedGaussianNodes", return_value=selected),
        patch(f"{_MCMC}.get_cuda_generator", return_value=torch.Generator()),
        patch.object(strategy, "_get_gsplat_invisible_steps", return_value=None),
        patch(f"{_ADAPTER}.plan_addition", return_value=plan),
        patch(f"{_ADAPTER}.apply_plan", side_effect=_cpu_apply_plan) as apply,
    ):
        strategy.add_new_gaussians(nodes)
    apply.assert_called_once()
    return plan


def _relocate(strategy: MCMCStrategy, nodes: TypedModuleDict[BaseGaussianModel], sources: list[int]) -> MCMCRowPlan:
    """``relocate_gaussians`` with a hand-built plan: the strategy's dead rows dropped, *sources* appended."""
    plans: list[MCMCRowPlan] = []

    def plan_relocation(owners: tuple[MCMCOwner, ...], inputs: Any) -> MCMCRowPlan:
        assert [owner.scene.id for owner in owners] == ["background", "road"]
        dead = torch.cat([inputs.dead_by_owner[layer_id] for layer_id in ("background", "road")])
        assert int(dead.sum()) == len(sources)
        plans.append(_plan(nodes, MCMCOperation.RELOCATION, ~dead, sources))
        return plans[-1]

    with (
        patch(f"{_MCMC}._require_cuda"),
        patch(f"{_MCMC}.get_cuda_generator", return_value=torch.Generator()),
        patch(f"{_ADAPTER}.plan_relocation", side_effect=plan_relocation),
        patch(f"{_ADAPTER}.apply_plan", side_effect=_cpu_apply_plan),
    ):
        strategy.relocate_gaussians(nodes)
    (plan,) = plans
    return plan


def _row_ids(nodes: TypedModuleDict[BaseGaussianModel], layer_id: str) -> list[int]:
    return [int(value) for value in cast(_Layer, nodes[layer_id]).row_ids.tolist()]


BACKGROUND = [LIVE] * 16
ROAD = [LIVE] * 8


def test_the_addition_listener_is_told_every_applied_addition() -> None:
    nodes = _nodes(BACKGROUND, ROAD)
    strategy = _strategy(nodes)
    told: list[MCMCAdditionEvent] = []
    strategy.add_row_addition_listener(told.append)
    # Pool positions: background rows 0-15, road rows 16-23; the parents interleave the two layers.
    sources = [2, 18, 5, 23, 2]
    plan = _add(strategy, nodes, sources)
    (event,) = told
    assert event.step == STEP
    assert event.layer_ids == ("background", "road") and event.rows_before == {"background": 16, "road": 8}
    assert torch.equal(event.parent_indices, plan.source_indices) and event.parent_indices.dtype == torch.int64
    # gsplat appended each child to its parent's layer, in parent order: what the lineage relies on.
    assert _row_ids(nodes, "background") == list(range(16)) + [2, 5, 2]
    assert _row_ids(nodes, "road") == list(range(500, 508)) + [502, 507]


def test_a_relocation_names_each_layers_appended_sources() -> None:
    background = [LIVE] * 6
    background[1] = background[4] = DEAD
    road = [LIVE, DEAD, LIVE, LIVE]
    nodes = _nodes(background, road)
    strategy = _strategy(nodes)
    told: list[MCMCRowRelocation] = []
    strategy.add_row_relocation_listener(told.append)
    # Three dead rows (background 1 and 4, road 1); copies of background row 0, road row 3 (pool 9) and road row 2.
    _relocate(strategy, nodes, [0, 9, 8])
    (relocation,) = told
    assert relocation.step == STEP
    assert relocation.keep_by_layer["background"].tolist() == [True, False, True, True, False, True]
    assert relocation.keep_by_layer["road"].tolist() == [True, False, True, True]
    sources = relocation.appended_sources_by_layer
    assert sources is not None
    assert {layer: rows.tolist() for layer, rows in sources.items()} == {"background": [0], "road": [3, 2]}
    assert all(rows.dtype == torch.int64 for rows in sources.values())
    # The sources are rows before the plan, in appended order: the appended rows are copies of exactly those rows.
    assert _row_ids(nodes, "background") == [0, 2, 3, 5, 0]
    assert _row_ids(nodes, "road") == [500, 502, 503, 503, 502]


def test_a_lineage_attached_to_the_strategy_follows_every_row(tmp_path: Path) -> None:
    background = [LIVE] * 16
    background[3] = background[7] = DEAD
    road = [LIVE, LIVE, DEAD, LIVE, LIVE, LIVE, LIVE, LIVE]
    nodes = _nodes(background, road)
    strategy = _strategy(nodes)
    lineage = RowLineage(
        {layer_id: nodes[layer_id].get_num_gaussians() for layer_id in ("background", "road")},
        0,
        CPU,
        tmp_path / "lineage.jsonl",
        lambda layer_id: nodes[layer_id].get_num_gaussians(),
    )
    lineage.attach(strategy)
    # Every lineage id's origin (the row_ids value its first row carried); fresh ids inherit their parent's.
    origin: dict[str, dict[int, int]] = {
        layer_id: dict(enumerate(_row_ids(nodes, layer_id))) for layer_id in ("background", "road")
    }

    def follow_log() -> None:
        for record in [json.loads(line) for line in (tmp_path / "lineage.jsonl").read_text().splitlines()]:
            if record["children"] and record["first_child_id"] not in origin[record["layer"]]:
                assert record["parents_known"]
                parents = read_parents(tmp_path / "lineage.jsonl", record).tolist()
                for child, parent in enumerate(parents):
                    origin[record["layer"]][record["first_child_id"] + child] = origin[record["layer"]][parent]

    def assert_followed() -> None:
        follow_log()
        lineage.check({layer_id: nodes[layer_id].get_num_gaussians() for layer_id in ("background", "road")})
        for layer_id in ("background", "road"):
            ids = [int(value) for value in lineage.ids(layer_id).tolist()]
            assert [origin[layer_id][row_id] for row_id in ids] == _row_ids(nodes, layer_id), layer_id

    # Relocation: three dead rows; one copy goes to the background, two to the road (pool positions 16 and up).
    _relocate(strategy, nodes, [5, 17, 20])
    assert_followed()
    # Addition at the next event step, parents in both layers.
    strategy._topology_step = STEP + 100
    rows_before = lineage.rows("background")
    _add(strategy, nodes, [0, rows_before + 1, 4, 4])
    assert_followed()
    # A reorder of both layers, applied to the layers' rows and then announced as the composite does.
    orders = {
        layer_id: torch.randperm(nodes[layer_id].get_num_gaussians(), generator=torch.Generator().manual_seed(3))
        for layer_id in ("background", "road")
    }
    for layer_id, order in orders.items():
        layer = cast(_Layer, nodes[layer_id])
        layer.row_ids = layer.row_ids[order]
    lineage.note_step(STEP + 150)
    strategy.permute_gaussian_rows(orders)
    assert_followed()
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "lineage.jsonl").read_text().splitlines()]
    assert kinds == ["relocate", "relocate", "add", "add", "permute", "permute"]
    assert lineage.children_total == 3 + 4
