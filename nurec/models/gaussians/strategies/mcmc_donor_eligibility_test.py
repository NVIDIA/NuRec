# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCMC strategy's donor exclusion (the convergence tracker's donor gate), on the CPU.

The rows the provider names (``set_source_ineligible_rows_provider``) leave the donor pool of every relocation pass
(``source_eligible_by_owner``) and every addition (the parents are drawn from the eligible candidates only), subject
to the minimum-pool rule; ``donor_exclusion_counts`` counts each pass. Without a provider the draws are gsplat's own,
and the candidate path over every row reproduces gsplat's own addition planner.

The fixtures are CPU layers with a ``row_ids`` buffer, plans applied with gsplat's own staging and commit code without its CUDA device check. gsplat's
CUDA-only sampler is replaced by a stand-in with its signature (opacity- or score-weighted multinomial over the candidates,
with replacement); the relocation planner by one that draws from ``source_eligible_by_owner`` the same way.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import gsplat.strategy.mcmc_scene_update as gsplat_scene_update
import pytest
import torch

from gsplat.strategy import (
    MCMCAdditionInput,
    MCMCOperation,
    MCMCOwner,
    MCMCOwnerUpdate,
    MCMCRelocationSamples,
    MCMCRowPlan,
)

from nurec.config.model import MCMCStrategyConfig
from nurec.models.gaussians.gaussians_model import BaseGaussianModel
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    _build_owners,
    build_candidate_addition_plan,
    pooled_sampling_inputs,
)
from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCStrategy, TamingGSMCMCStrategy
from nurec.models.gaussians.strategies.selected_gaussian_nodes import SelectedGaussianNodes
from nurec.models.gaussians.strategies.test_utils import make_trainer_cfg
from nurec.models.nn_extensions import TypedModuleDict


_MCMC = "nurec.models.gaussians.strategies.mcmc"
_ADAPTER = "nurec.models.gaussians.strategies.gsplat_mcmc_adapter"
CPU = torch.device("cpu")
DEAD = 0.001  # below the 0.005 death threshold
STEP = 1_200
# Background: row 1 dead, the others live with distinct opacities; the high-opacity rows 0, 2 and 4 are named.
BACKGROUND = [0.9, DEAD, 0.95, 0.2, 0.85, 0.3, 0.25, 0.4]
ROAD = [0.5, 0.6, 0.7, 0.4]
NAMED = [True, True, True, False, True, False, False, False]  # live rows 0, 2, 4 and the dead row 1


class _Layer(BaseGaussianModel):
    """A static layer with the row parameters, one stepped Adam optimizer and a ``row_ids`` buffer of row origins."""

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


def _stand_in_sample(
    opacities: torch.Tensor,
    scales: torch.Tensor,
    num_samples: int,
    binoms: torch.Tensor,
    *,
    candidate_indices: torch.Tensor | None = None,
    source_weights: torch.Tensor | None = None,
    min_opacity: float = 0.005,
    generator: torch.Generator | None = None,
) -> MCMCRelocationSamples:
    """``sample_mcmc_relocation``'s signature: opacity- or score-weighted draws with replacement over the candidates, and a
    revision from each parent's occurrence count (not Equation 9; both compared paths use this same stand-in)."""

    del binoms
    weights = opacities if source_weights is None else source_weights
    if candidate_indices is not None:
        weights = weights[candidate_indices]
    if num_samples == 0 or weights.numel() == 0 or not bool(torch.any(weights)):
        return MCMCRelocationSamples(
            sampled_indices=torch.empty(0, dtype=torch.int64),
            revised_opacities=torch.empty(0, dtype=torch.float32),
            revised_scales=torch.empty((0, 3), dtype=torch.float32),
        )
    slots = torch.multinomial(weights, num_samples, replacement=True, generator=generator)
    indices = slots if candidate_indices is None else candidate_indices[slots]
    occurrences = torch.bincount(slots)[slots].to(torch.float32)
    revised = 1.0 - torch.pow(1.0 - opacities[indices].clamp_min(min_opacity), 1.0 / (occurrences + 1.0))
    return MCMCRelocationSamples(
        sampled_indices=indices, revised_opacities=revised.float(), revised_scales=(scales[indices] * 0.7).float()
    )


def _nodes(
    background: list[float] | None = None, road: list[float] | None = None
) -> TypedModuleDict[BaseGaussianModel]:
    nodes: TypedModuleDict[BaseGaussianModel] = TypedModuleDict(
        cast(Any, {"background": _Layer(background or BACKGROUND, 0), "road": _Layer(road or ROAD, 500)})
    )
    for layer_id, model in nodes.items():
        model.refresh_mcmc_scene(layer_id)
    return nodes


def _strategy(nodes: TypedModuleDict[BaseGaussianModel]) -> MCMCStrategy:
    """Both layers in one shared relocation and addition pool."""
    config = {
        "name": "mcmc",
        "relocate": {"start_iteration": 100, "end_iteration": 10_000, "frequency": 100},
        "add": {
            "start_iteration": 100,
            "end_iteration": 10_000,
            "frequency": 100,
            "max_n_gaussians": 10_000,
        },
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


def _provider(masks: dict[str, list[bool]]) -> Any:
    return lambda layer: torch.tensor(masks[layer]) if layer in masks else None


def _relocate(strategy: MCMCStrategy, nodes: TypedModuleDict[BaseGaussianModel]) -> dict[str, Any]:
    """``relocate_gaussians`` with a planner that draws the sources from ``source_eligible_by_owner`` in proportion to
    opacity (many draws per dead row would be the same; one draw per dead row, as gsplat). Returns what it saw."""
    seen: dict[str, Any] = {}

    def plan_relocation(owners: tuple[MCMCOwner, ...], inputs: Any) -> MCMCRowPlan:
        layers = [owner.scene.id for owner in owners]
        assert layers == ["background", "road"]
        dead = torch.cat([inputs.dead_by_owner[layer_id] for layer_id in layers])
        eligible = torch.cat([inputs.source_eligible_by_owner[layer_id] for layer_id in layers])
        opacities, scales = pooled_sampling_inputs(owners)
        drawn = _stand_in_sample(
            opacities,
            scales,
            int(dead.sum()),
            torch.empty(0),
            candidate_indices=torch.where(eligible)[0],
            generator=torch.Generator().manual_seed(3),
        )
        seen.update(
            eligible={layer_id: inputs.source_eligible_by_owner[layer_id].clone() for layer_id in layers},
            sources=drawn.sampled_indices.clone(),
        )
        return MCMCRowPlan(
            operation=MCMCOperation.RELOCATION,
            keep=~dead,
            source_indices=drawn.sampled_indices,
            revised_opacities=drawn.revised_opacities,
            revised_scales=drawn.revised_scales,
            storage_min_opacity=0.005,
        )

    with (
        patch(f"{_MCMC}._require_cuda"),
        patch(f"{_MCMC}.get_cuda_generator", return_value=torch.Generator()),
        patch(f"{_ADAPTER}.plan_relocation", side_effect=plan_relocation),
        patch(f"{_ADAPTER}.apply_plan", side_effect=_cpu_apply_plan),
    ):
        strategy.relocate_gaussians(nodes)
    return seen


def _add(strategy: MCMCStrategy, nodes: TypedModuleDict[BaseGaussianModel], count: int) -> MCMCAdditionEvent:
    """``add_new_gaussians`` with the stand-in sampler; returns the applied addition event (its parents)."""
    selected = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
    densities = torch.cat([torch.sigmoid(nodes[layer_id].densities.detach()) for layer_id in selected.layer_ids])
    setattr(selected, "get_densities", lambda: _CudaFlagged(densities))
    events: list[MCMCAdditionEvent] = []
    strategy.add_row_addition_listener(events.append)
    with (
        patch(f"{_MCMC}.SelectedGaussianNodes", return_value=selected),
        patch(f"{_MCMC}.get_cuda_generator", return_value=torch.Generator().manual_seed(5)),
        patch.object(strategy, "_get_gsplat_invisible_steps", return_value=None),
        patch.object(strategy, "_rows_to_add", return_value=count),
        patch(f"{_ADAPTER}.sample_mcmc_relocation", side_effect=_stand_in_sample),
        patch(f"{_ADAPTER}.apply_plan", side_effect=_cpu_apply_plan),
    ):
        strategy.add_new_gaussians(nodes)
    (event,) = events
    return event


def _counts(strategy: MCMCStrategy) -> dict[str, list[int]]:
    return {
        layer: [int(value) for value in counts.tolist()] for layer, counts in strategy.donor_exclusion_counts().items()
    }


def test_relocation_never_draws_a_named_live_row_and_counts_the_pass() -> None:
    nodes = _nodes()
    strategy = _strategy(nodes)
    strategy.set_source_ineligible_rows_provider(_provider({"background": NAMED}))
    seen = _relocate(strategy, nodes)
    # Dead row 1 is not a donor anyway; the named live rows 0, 2 and 4 leave the pool; road is untouched.
    assert seen["eligible"]["background"].tolist() == [False, False, False, True, False, True, True, True]
    assert seen["eligible"]["road"].tolist() == [True] * 4
    named_pool_rows = {0, 1, 2, 4}
    assert not set(seen["sources"].tolist()) & named_pool_rows
    # Six live background rows remain from seven, at least the 25% floor: excluded 3, pool 4, not skipped, one pass.
    assert _counts(strategy) == {"background": [3, 4, 0, 1]}


def test_the_minimum_pool_rule_skips_the_exclusion_when_too_few_rows_remain() -> None:
    nodes = _nodes()
    strategy = _strategy(nodes)
    # Six of the seven live background rows named: one would remain, below 0.25 * 7.
    named = [True, False, True, True, True, True, True, False]
    strategy.set_source_ineligible_rows_provider(_provider({"background": named}))
    seen = _relocate(strategy, nodes)
    assert seen["eligible"]["background"].tolist() == [True, False, True, True, True, True, True, True]
    assert _counts(strategy) == {"background": [0, 7, 1, 1]}
    # With a floor of 1/7 the one remaining row is enough and the exclusion acts.
    nodes = _nodes()
    strategy = _strategy(nodes)
    strategy.set_source_ineligible_rows_provider(_provider({"background": named}), min_pool_share=1.0 / 7.0)
    seen = _relocate(strategy, nodes)
    assert seen["eligible"]["background"].tolist() == [False, False, False, False, False, False, False, True]
    assert set(seen["sources"].tolist()) <= {7, 8, 9, 10, 11}
    assert _counts(strategy) == {"background": [6, 1, 0, 1]}


def test_without_a_provider_or_with_none_masks_relocation_is_unchanged() -> None:
    nodes = _nodes()
    strategy = _strategy(nodes)
    seen = _relocate(strategy, nodes)
    assert seen["eligible"]["background"].tolist() == [True, False] + [True] * 6
    assert strategy.donor_exclusion_counts() == {}
    nodes = _nodes()
    strategy = _strategy(nodes)
    strategy.set_source_ineligible_rows_provider(lambda layer: None)
    seen = _relocate(strategy, nodes)
    assert seen["eligible"]["background"].tolist() == [True, False] + [True] * 6
    assert strategy.donor_exclusion_counts() == {}


def test_addition_draws_parents_from_the_eligible_rows_only() -> None:
    nodes = _nodes()
    strategy = _strategy(nodes)
    strategy.set_source_ineligible_rows_provider(_provider({"background": NAMED}))
    event = _add(strategy, nodes, count=40)
    parents = set(event.parent_indices.tolist())
    assert parents and not parents & {0, 2, 4}  # the dead row 1 stays a candidate, as in gsplat's addition
    assert parents <= {1, 3, 5, 6, 7, 8, 9, 10, 11}
    assert _counts(strategy) == {"background": [3, 4, 0, 1]}
    assert nodes["background"].get_num_gaussians() + nodes["road"].get_num_gaussians() == 12 + 40


def test_relocation_then_addition_accumulate_the_counters() -> None:
    nodes = _nodes()
    strategy = _strategy(nodes)
    strategy.set_source_ineligible_rows_provider(_provider({"background": NAMED, "road": [True, False, False, False]}))
    _relocate(strategy, nodes)
    _add(strategy, nodes, count=10)
    counts = _counts(strategy)
    # Relocation: background 3 excluded of 7 live, road 1 of 4. After it the dead row is re-seeded, so all eight
    # background rows are live and the mask (by position) names four of them: the addition excludes 4 of 8.
    assert counts == {"background": [3 + 4, 4 + 4, 0, 2], "road": [1 + 1, 3 + 3, 0, 2]}


def test_addition_without_a_provider_takes_todays_path() -> None:
    nodes = _nodes()
    strategy = _strategy(nodes)
    with (
        patch(f"{_MCMC}.gsplat_add_gaussians_from_candidates") as candidates,
        patch(f"{_MCMC}.gsplat_add_gaussians", return_value=None) as plain,
    ):
        selected = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
        densities = torch.cat([torch.sigmoid(nodes[layer_id].densities.detach()) for layer_id in selected.layer_ids])
        setattr(selected, "get_densities", lambda: _CudaFlagged(densities))
        with (
            patch(f"{_MCMC}.SelectedGaussianNodes", return_value=selected),
            patch(f"{_MCMC}.get_cuda_generator", return_value=torch.Generator()),
            patch.object(strategy, "_get_gsplat_invisible_steps", return_value=None),
            patch.object(strategy, "_rows_to_add", return_value=5),
        ):
            strategy.add_new_gaussians(nodes)
            strategy.set_source_ineligible_rows_provider(lambda layer: None)
            strategy.add_new_gaussians(nodes)
    assert plain.call_count == 2 and candidates.call_count == 0
    assert strategy.donor_exclusion_counts() == {}


def test_a_mask_of_the_wrong_shape_is_refused() -> None:
    nodes = _nodes()
    strategy = _strategy(nodes)
    strategy.set_source_ineligible_rows_provider(lambda layer: torch.ones(3, dtype=torch.bool))
    with pytest.raises(RuntimeError, match="donor-ineligible rows of layer 'background'"):
        _relocate(strategy, nodes)
    with pytest.raises(ValueError, match="min_pool_share"):
        strategy.set_source_ineligible_rows_provider(None, min_pool_share=0.0)


def test_the_taminggs_strategy_refuses_a_donor_gate_provider() -> None:
    """The donor gate follows the classic strategy's rows only: the TamingGS strategy refuses a provider (its scored
    draws do not apply one) and accepts the removal."""
    strategy = TamingGSMCMCStrategy.__new__(TamingGSMCMCStrategy)
    with pytest.raises(RuntimeError, match="follows the classic MCMC strategy only"):
        strategy.set_source_ineligible_rows_provider(_provider({"background": NAMED}))
    assert strategy._source_ineligible_rows_provider is None
    strategy.set_source_ineligible_rows_provider(None)
    assert strategy._source_ineligible_rows_provider is None


def test_an_addition_with_scored_parents_under_the_donor_gate_is_refused() -> None:
    """Scored source weights (the TamingGS proxy's) beside a donor gate are refused, not handed to the candidate draw,
    which would replace the scored draw by an opacity draw."""
    nodes = _nodes()
    strategy = _strategy(nodes)
    strategy.set_source_ineligible_rows_provider(_provider({"background": NAMED}))
    selected = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
    densities = torch.cat([torch.sigmoid(nodes[layer_id].densities.detach()) for layer_id in selected.layer_ids])
    setattr(selected, "get_densities", lambda: _CudaFlagged(densities))
    weights = {"background": torch.ones(len(BACKGROUND)), "road": torch.ones(len(ROAD))}
    with (
        patch(f"{_MCMC}.get_cuda_generator", return_value=torch.Generator()),
        patch(f"{_MCMC}.gsplat_add_gaussians") as plain,
        patch(f"{_MCMC}.gsplat_add_gaussians_from_candidates") as candidates,
        patch.object(strategy, "_get_gsplat_invisible_steps", return_value=None),
        patch.object(strategy, "_addition_target", return_value=(12 + 5, {"source_weights_by_owner": weights})),
        pytest.raises(RuntimeError, match="follows the classic MCMC strategy only"),
    ):
        strategy._add_to_pool(selected, 10_000)
    assert plain.call_count == 0 and candidates.call_count == 0
    assert nodes["background"].get_num_gaussians() + nodes["road"].get_num_gaussians() == 12


def test_the_candidate_path_over_every_row_reproduces_gsplats_addition_planner() -> None:
    nodes = _nodes()
    selected = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
    owners, _ = _build_owners(selected, None)
    binoms = torch.ones(51, 51)
    with (
        patch.object(gsplat_scene_update, "sample_mcmc_relocation", side_effect=_stand_in_sample),
        patch(f"{_ADAPTER}.sample_mcmc_relocation", side_effect=_stand_in_sample),
    ):
        today_rng = torch.Generator().manual_seed(11)
        today = gsplat_scene_update._plan_addition_validated(
            owners, MCMCAdditionInput(count=23, binoms=binoms, min_opacity=0.005, generator=today_rng)
        )
        custom_rng = torch.Generator().manual_seed(11)
        opacities, scales = pooled_sampling_inputs(owners)
        custom = build_candidate_addition_plan(
            opacities,
            scales,
            candidates=torch.ones(12, dtype=torch.bool),
            count=23,
            binoms=binoms,
            min_opacity=0.005,
            generator=custom_rng,
        )
    assert today is not None and custom is not None
    assert custom.operation is today.operation is MCMCOperation.ADDITION
    assert torch.equal(custom.keep, today.keep) and torch.equal(custom.source_indices, today.source_indices)
    assert torch.equal(custom.revised_opacities, today.revised_opacities)
    assert torch.equal(custom.revised_scales, today.revised_scales)
    assert custom.storage_min_opacity == today.storage_min_opacity
    assert torch.equal(today_rng.get_state(), custom_rng.get_state())


def test_the_candidate_path_refuses_an_empty_pool_and_returns_none_without_opacity() -> None:
    opacities, scales = torch.tensor([0.5, 0.0, 0.2]), torch.ones(3, 3)
    with (
        patch(f"{_ADAPTER}.sample_mcmc_relocation", side_effect=_stand_in_sample),
        pytest.raises(RuntimeError, match="the donor pool must never be empty"),
    ):
        build_candidate_addition_plan(
            opacities,
            scales,
            candidates=torch.tensor([False, True, False]),
            count=4,
            binoms=torch.ones(3, 3),
            min_opacity=0.005,
            generator=None,
        )
    nothing = build_candidate_addition_plan(
        torch.zeros(3),
        scales,
        candidates=torch.ones(3, dtype=torch.bool),
        count=4,
        binoms=torch.ones(3, 3),
        min_opacity=0.005,
        generator=None,
    )
    assert nothing is None
    with pytest.raises(ValueError, match="candidates must be a bool"):
        build_candidate_addition_plan(
            opacities,
            scales,
            candidates=torch.ones(2, dtype=torch.bool),
            count=4,
            binoms=torch.ones(3, 3),
            min_opacity=0.005,
            generator=None,
        )
