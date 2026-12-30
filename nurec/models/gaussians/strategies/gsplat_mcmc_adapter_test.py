# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import gsplat
import pytest
import torch

from gsplat.strategy import MCMCOperation, MCMCOwner, MCMCOwnerUpdate, MCMCRowPlan

from nurec.models.base import BaseModel
from nurec.models.gaussians.gaussians_model import _MCMC_TO_NUREC_PARAMETER, BaseGaussianModel
from nurec.models.gaussians.motion_basis_gaussians import (
    MotionBasisDeformableGaussianModel,
    MotionBasisResidualField,
)
from nurec.models.gaussians.strategies import gsplat_mcmc_adapter
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    _apply_and_publish,
    _build_owners,
    add_gaussians,
    perturb_positions_layers,
    relocate_gaussians,
    relocate_gaussians_and_reindex,
    relocate_gaussians_grouped,
)
from nurec.models.gaussians.strategies.selected_gaussian_nodes import SelectedGaussianNodes
from nurec.models.nn_extensions import TypedModuleDict


_ADAPTER = "nurec.models.gaussians.strategies.gsplat_mcmc_adapter"


@pytest.mark.parametrize(("source_rows", "retained"), [([0, 2, 2], 2), ([0, 1, 2, 1], 3)])
def test_motion_basis_mcmc_publication_keeps_donor_coefficients_and_track_ids_together(source_rows, retained):
    """Exercise NRE's real publication with the new model's own parameter contract."""
    from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import _build_owners, _publish_owner_updates

    model = object.__new__(MotionBasisDeformableGaussianModel)
    torch.nn.Module.__init__(model)
    model.config = cast(Any, SimpleNamespace(density_activation="sigmoid", scale_activation="exp"))
    for name, width in {
        "positions": 3,
        "rotations": 4,
        "scales": 3,
        "densities": 1,
        "extra_signal": 0,
        "camera_extra_signal": 0,
        "lidar_extra_signal": 0,
        "features_albedo": 3,
        "features_specular": 0,
        "motion_basis_coefficients": 2,
    }.items():
        setattr(model, name, torch.nn.Parameter(torch.arange(3 * width, dtype=torch.float32).reshape(3, width)))
    model.register_buffer("gaussian_cuboid_ids", torch.tensor([0, 1, 1]))
    model.motion_basis_field = MotionBasisResidualField(
        track_start_timestamps_us=torch.tensor([0, 0]),
        track_end_timestamps_us=torch.tensor([100_000, 300_000]),
        knot_period_us=100_000,
        num_bases=2,
    )
    original_field = model.motion_basis_field
    original_motion = {name: value.detach().clone() for name, value in original_field.state_dict().items()}
    original_coefficients = model.motion_basis_coefficients.detach().clone()
    original_track_ids = model.gaussian_cuboid_ids.clone()
    BaseModel.mark_as_sharded(model.motion_basis_coefficients)
    BaseModel.mark_as_sharded(model.gaussian_cuboid_ids)
    parameters = list(model.get_mcmc_row_parameters().values())
    assert any(parameter is model.motion_basis_coefficients for parameter in parameters)
    assert all(parameter is not model.motion_basis_field.translations for parameter in parameters)
    optimizer = torch.optim.Adam(parameters)
    model.optimizers = [{"optimizer": optimizer}]
    model.refresh_mcmc_scene("motion")
    selected = SelectedGaussianNodes(TypedModuleDict({"motion": model}), exclude_layer_ids=[])
    owners, snapshots = _build_owners(selected, None)
    row_map = torch.tensor(source_rows)

    # Native gsplat supplies these replacement row Parameters. Publication must
    # adopt them, map non-parameter track IDs identically, and leave shared bases alone.
    for name, old in tuple(owners[0].scene.splats.items()):
        owners[0].scene.splats[name] = torch.nn.Parameter(old[row_map].detach())
    _publish_owner_updates(
        (MCMCOwnerUpdate(scene_id="motion", retained_count=retained, source_row_map=row_map),),
        snapshots,
        None,
        None,
    )

    torch.testing.assert_close(model.motion_basis_coefficients, original_coefficients[row_map])
    torch.testing.assert_close(model.gaussian_cuboid_ids, original_track_ids[row_map])
    assert model.motion_basis_field is original_field
    for name, expected in original_motion.items():
        torch.testing.assert_close(model.motion_basis_field.state_dict()[name], expected, atol=0, rtol=0)
    scene = model.get_mcmc_scene()
    assert scene is not None
    assert scene.splats["motion_basis_coefficients"] is model.motion_basis_coefficients
    assert BaseModel.is_sharded(model.motion_basis_coefficients)
    assert BaseModel.is_sharded(model.gaussian_cuboid_ids)
    assert model.get_num_gaussians() == len(source_rows)


class _Model(BaseGaussianModel):
    config: Any
    gaussian_cuboid_ids: torch.Tensor
    mcmc_position_anchor: torch.Tensor
    row_ids: torch.Tensor

    def __init__(self, count: int, base: float, device: torch.device) -> None:
        torch.nn.Module.__init__(self)
        self.config = cast(Any, SimpleNamespace(density_activation="sigmoid", scale_activation="exp"))
        self.hooks: list[str] = []
        self.hook_failure: BaseException | None = None
        self.validated_recycled_rows: list[torch.Tensor | None] = []
        self.applied_row_updates: list[tuple[torch.Tensor, int, torch.Tensor | None]] = []
        self.register_buffer("_device_indicator", torch.tensor(0, device=device), persistent=False)
        rows = torch.arange(count, dtype=torch.float32, device=device) + base
        self.positions = torch.nn.Parameter(rows[:, None].expand(-1, 3).clone())
        self.rotations = torch.nn.Parameter(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(count, -1).clone()
        )
        self.scales = torch.nn.Parameter(torch.log((rows + 2)[:, None].expand(-1, 3).clone()))
        self.densities = torch.nn.Parameter(torch.linspace(-1, 1, count, device=device)[:, None])
        self.extra_signal = torch.nn.Parameter(rows[:, None].expand(-1, 2).clone())
        self.camera_extra_signal = torch.nn.Parameter(rows[:, None].clone())
        self.lidar_extra_signal = torch.nn.Parameter((rows + 100)[:, None].clone())
        self.features = torch.nn.Parameter(rows[:, None, None].expand(-1, 2, 3).clone())
        self.register_buffer("row_ids", rows.to(torch.int64))
        self.register_buffer("gaussian_cuboid_ids", torch.arange(count, dtype=torch.int64, device=device) // 2)
        self.register_buffer("mcmc_position_anchor", self.positions.detach().clone() + 1000.0)
        parameters = list(self.get_parameters().values())
        optimizer = torch.optim.Adam(
            [{"params": [parameter], "name": f"model.row_{index}"} for index, parameter in enumerate(parameters)]
        )
        self.optimizers = [{"optimizer": optimizer}]
        BaseModel.mark_as_sharded(self.positions)
        BaseModel.mark_as_sharded(self.row_ids)
        BaseModel.mark_as_sharded(self.gaussian_cuboid_ids)
        BaseModel.mark_as_sharded(self.mcmc_position_anchor)

    def get_parameters(self) -> dict[str, torch.Tensor]:
        return {**super().get_parameters(), "features": self.features}

    def get_additional_buffers(self) -> dict[str, torch.Tensor]:
        return {
            "row_ids": self.row_ids,
            "gaussian_cuboid_ids": self.gaussian_cuboid_ids,
            "mcmc_position_anchor": self.mcmc_position_anchor,
        }

    def register_mcmc_parameter_hooks(self, name: str, parameter: torch.nn.Parameter) -> None:
        del parameter
        if self.hook_failure is not None:
            raise self.hook_failure
        self.hooks.append(name)

    def validate_mcmc_row_update(
        self,
        recycled_row_indices: torch.Tensor | None,
        *,
        source_row_map: torch.Tensor | None = None,
        retained_count: int | None = None,
    ) -> None:
        self.validated_recycled_rows.append(None if recycled_row_indices is None else recycled_row_indices.clone())

    def apply_mcmc_row_update(
        self,
        source_row_map: torch.Tensor,
        retained_count: int,
        recycled_row_indices: torch.Tensor | None,
    ) -> None:
        self.applied_row_updates.append(
            (
                source_row_map.clone(),
                retained_count,
                None if recycled_row_indices is None else recycled_row_indices.clone(),
            )
        )


def _selected(device: torch.device) -> tuple[_Model, _Model, SelectedGaussianNodes]:
    first, second = _Model(2, 1, device), _Model(3, 10, device)
    nodes: TypedModuleDict[BaseGaussianModel] = TypedModuleDict({"first": first, "second": second})
    for layer_id, model in nodes.items():
        model.refresh_mcmc_scene(layer_id)
    return first, second, SelectedGaussianNodes(nodes, exclude_layer_ids=[])


def _visibility(selected: SelectedGaussianNodes) -> torch.nn.ParameterDict:
    return torch.nn.ParameterDict(
        {
            layer_id: torch.nn.Parameter(
                torch.arange(count, dtype=torch.int32, device=selected.gaussians_nodes[layer_id].device) + 10,
                requires_grad=False,
            )
            for layer_id, count in selected.layer_num_gaussians.items()
        }
    )


def _binoms(device: torch.device) -> torch.Tensor:
    size = 51
    return torch.tensor(
        [[math.comb(n, k) if k <= n else 0 for k in range(size)] for n in range(size)],
        dtype=torch.float32,
        device=device,
    )


def _optimizer(model: _Model) -> torch.optim.Optimizer:
    return model.optimizers[0]["optimizer"]


def _has_parameter(optimizer: torch.optim.Optimizer, parameter: torch.nn.Parameter) -> bool:
    return any(candidate is parameter for group in optimizer.param_groups for candidate in group["params"])


def _fake_add(owners: tuple[MCMCOwner, ...]) -> tuple[MCMCOwnerUpdate, ...]:
    scene = owners[0].scene
    source_rows = torch.tensor([0, 1, 1], device=scene.splats["means"].device)
    for name, old in tuple(scene.splats.items()):
        replacement = torch.nn.Parameter(old[source_rows].detach(), requires_grad=old.requires_grad)
        scene.splats[name] = replacement
        for optimizer in owners[0].optimizers:
            for group in optimizer.param_groups:
                group["params"] = [replacement if parameter is old else parameter for parameter in group["params"]]
            optimizer.state.pop(old, None)
    return (MCMCOwnerUpdate(scene_id="first", retained_count=2, source_row_map=source_rows),)


def test_owner_build_repairs_scene_structural_device_drift() -> None:
    first, _, selected = _selected(torch.device("cpu"))
    stale_scene = first.get_mcmc_scene()
    assert stale_scene is not None
    stale_scene.component_index = stale_scene.component_index.to("meta")

    owners, snapshots = _build_owners(
        SelectedGaussianNodes(selected.gaussians_nodes, exclude_layer_ids=["second"]),
        invisible_steps=None,
    )

    assert len(owners) == 1
    repaired_scene = owners[0].scene
    assert repaired_scene is snapshots["first"].scene
    assert repaired_scene is first.get_mcmc_scene()
    assert repaired_scene is not stale_scene
    assert repaired_scene.component_index.device == repaired_scene.splats["means"].device
    for splat_name, parameter in repaired_scene.splats.items():
        assert getattr(first, _MCMC_TO_NUREC_PARAMETER.get(splat_name, splat_name)) is parameter


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_owner_build_repairs_scene_after_module_cuda_transfer() -> None:
    first, _, selected = _selected(torch.device("cpu"))
    stale_scene = first.get_mcmc_scene()
    assert stale_scene is not None
    assert stale_scene.component_index.device.type == "cpu"

    selected.gaussians_nodes.to(torch.device("cuda"))
    assert stale_scene.splats["means"].device.type == "cuda"
    assert stale_scene.component_index.device.type == "cpu"

    owners, _ = _build_owners(
        SelectedGaussianNodes(selected.gaussians_nodes, exclude_layer_ids=["second"]),
        invisible_steps=None,
    )

    repaired_scene = owners[0].scene
    assert repaired_scene is first.get_mcmc_scene()
    assert repaired_scene is not stale_scene
    assert repaired_scene.component_index.device.type == "cuda"
    for splat_name, parameter in repaired_scene.splats.items():
        assert getattr(first, _MCMC_TO_NUREC_PARAMETER.get(splat_name, splat_name)) is parameter


def test_plan_handoff_publishes_nurec_state_and_uses_fresh_owners() -> None:
    first, second, selected = _selected(torch.device("cpu"))
    visibility = _visibility(selected)
    old_rows, old_second = first.row_ids.clone(), second.positions
    plan = SimpleNamespace(operation=MCMCOperation.ADDITION)
    owner_calls: list[tuple[MCMCOwner, ...]] = []

    def plan_addition(owners: tuple[MCMCOwner, ...], inputs: Any) -> object | None:
        owner_calls.append(owners)
        assert [owner.scene.id for owner in owners] == ["first", "second"]
        assert inputs.count == 1
        return plan if len(owner_calls) == 1 else None

    def apply(owners: tuple[MCMCOwner, ...], received: object) -> tuple[MCMCOwnerUpdate, ...]:
        assert received is plan and owners is owner_calls[-1]
        return _fake_add(owners)

    with (
        patch(f"{_ADAPTER}.plan_addition", side_effect=plan_addition),
        patch(f"{_ADAPTER}.apply_plan", side_effect=apply),
    ):
        assert add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=visibility,
        )
        assert not add_gaussians(
            SelectedGaussianNodes(selected.gaussians_nodes, exclude_layer_ids=[]),
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=visibility,
        )

    assert owner_calls[0] is not owner_calls[1] and owner_calls[0][0] is not owner_calls[1][0]
    scene = first.get_mcmc_scene()
    assert scene is not None
    for splat_name, parameter in scene.splats.items():
        assert getattr(first, _MCMC_TO_NUREC_PARAMETER.get(splat_name, splat_name)) is parameter
        assert _has_parameter(_optimizer(first), parameter)
    torch.testing.assert_close(first.row_ids, old_rows[[0, 1, 1]])
    torch.testing.assert_close(visibility["first"], torch.tensor([10, 11, 0], dtype=torch.int32))
    assert set(first.hooks) == set(first.get_parameters())
    assert first.validated_recycled_rows == [None]
    assert len(first.applied_row_updates) == 1
    assert first.applied_row_updates[0][1:] == (2, None)
    torch.testing.assert_close(first.applied_row_updates[0][0], torch.tensor([0, 1, 1]))
    assert second.validated_recycled_rows == [None]
    assert second.applied_row_updates == []
    assert BaseModel.is_sharded(first.positions) and BaseModel.is_sharded(first.row_ids)
    assert second.positions is old_second and second.hooks == []


def test_scored_addition_samples_only_positive_weight_parent() -> None:
    _, _, selected = _selected(torch.device("cpu"))
    weights = {
        "first": torch.tensor([0.0, 0.0]),
        "second": torch.tensor([0.0, 0.0, 1.0]),
    }

    with (
        patch(
            f"{_ADAPTER}.compute_relocation",
            side_effect=lambda opacities, scales, *_args: (opacities, scales),
        ),
        patch(f"{_ADAPTER}.apply_plan", return_value=()) as apply,
    ):
        assert add_gaussians(
            selected,
            count=3,
            binoms=_binoms(torch.device("cpu")),
            min_opacity=0.005,
            generator=torch.Generator().manual_seed(7),
            invisible_steps=None,
            source_weights_by_owner=weights,
        )

    plan = apply.call_args.args[1]
    torch.testing.assert_close(plan.source_indices, torch.tensor([4, 4, 4]))
    torch.testing.assert_close(plan.keep, torch.ones(5, dtype=torch.bool))
    assert plan.operation is MCMCOperation.ADDITION


def test_scored_relocation_masks_dead_and_ineligible_sources() -> None:
    _, _, selected = _selected(torch.device("cpu"))
    dead_by_owner = {
        "first": torch.tensor([True, False]),
        "second": torch.tensor([False, False, False]),
    }
    eligible_by_owner = {
        "first": torch.tensor([True, True]),
        "second": torch.tensor([False, False, True]),
    }
    weights = {
        "first": torch.tensor([100.0, 0.0]),
        "second": torch.tensor([100.0, 100.0, 1.0]),
    }

    with (
        patch(
            f"{_ADAPTER}.compute_relocation",
            side_effect=lambda opacities, scales, *_args: (opacities, scales),
        ),
        patch(f"{_ADAPTER}.apply_plan", return_value=()) as apply,
    ):
        assert relocate_gaussians(
            selected,
            dead_by_owner=dead_by_owner,
            source_eligible_by_owner=eligible_by_owner,
            binoms=_binoms(torch.device("cpu")),
            min_opacity=0.005,
            generator=torch.Generator().manual_seed(11),
            invisible_steps=None,
            source_weights_by_owner=weights,
        )

    plan = apply.call_args.args[1]
    torch.testing.assert_close(plan.source_indices, torch.tensor([4]))
    torch.testing.assert_close(plan.keep, torch.tensor([False, True, True, True, True]))
    assert plan.operation is MCMCOperation.RELOCATION


@pytest.mark.skipif(
    not torch.cuda.is_available() or not gsplat.has_reloc(),
    reason="real relocation publication requires RELOC and CUDA",
)
def test_real_cuda_publication_reindexes_scores_before_scored_addition() -> None:
    device = torch.device("cuda")
    first, second, selected = _selected(device)
    old_first_positions = first.positions
    old_second_positions = second.positions
    dead_by_owner = {
        "first": torch.tensor([True, False], device=device),
        "second": torch.tensor([False, False, False], device=device),
    }
    eligible_by_owner = {
        "first": torch.tensor([False, True], device=device),
        "second": torch.tensor([False, False, True], device=device),
    }
    source_weights = {
        "first": torch.tensor([0.0, 0.0], device=device),
        "second": torch.tensor([0.0, 0.0, 1.0], device=device),
    }
    pre_relocation_gradient_scores = {
        "first": torch.tensor([10.0, 20.0], device=device),
        "second": torch.tensor([30.0, 40.0, 50.0], device=device),
    }

    changed, reindexed_scores = relocate_gaussians_and_reindex(
        selected,
        dead_by_owner=dead_by_owner,
        source_eligible_by_owner=eligible_by_owner,
        binoms=_binoms(device),
        min_opacity=0.005,
        generator=torch.Generator(device=device).manual_seed(11),
        invisible_steps=None,
        source_weights_by_owner=source_weights,
        reindex_values_by_owner=pre_relocation_gradient_scores,
    )

    assert changed
    assert first.positions is not old_first_positions
    assert second.positions is not old_second_positions
    torch.testing.assert_close(reindexed_scores["first"], torch.tensor([20.0], device=device))
    torch.testing.assert_close(
        reindexed_scores["second"],
        torch.tensor([30.0, 40.0, 50.0, 50.0], device=device),
    )
    assert first.get_num_gaussians() == 1
    assert second.get_num_gaussians() == 4

    assert add_gaussians(
        SelectedGaussianNodes(selected.gaussians_nodes, exclude_layer_ids=[]),
        count=2,
        binoms=_binoms(device),
        min_opacity=0.005,
        generator=torch.Generator(device=device).manual_seed(13),
        invisible_steps=None,
        source_weights_by_owner={
            "first": torch.zeros(1, device=device),
            "second": torch.tensor([0.0, 0.0, 1.0, 1.0], device=device),
        },
    )

    assert first.get_num_gaussians() == 1
    assert second.get_num_gaussians() == 6
    torch.testing.assert_close(second.row_ids[-2:], torch.tensor([12, 12], device=device))


def test_scored_sampling_rejects_invalid_owner_weights() -> None:
    _, _, selected = _selected(torch.device("cpu"))

    with pytest.raises(ValueError, match="keys must match"):
        add_gaussians(
            selected,
            count=1,
            binoms=_binoms(torch.device("cpu")),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
            source_weights_by_owner={"first": torch.ones(2)},
        )
    with pytest.raises(ValueError, match="nonnegative"):
        add_gaussians(
            selected,
            count=1,
            binoms=_binoms(torch.device("cpu")),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
            source_weights_by_owner={"first": torch.tensor([-1.0, 1.0]), "second": torch.ones(3)},
        )


def test_grouped_relocation_samples_per_group_and_publishes_once() -> None:
    device = torch.device("cpu")
    model = _Model(4, 1, device)
    with torch.no_grad():
        model.gaussian_cuboid_ids.copy_(torch.tensor([0, 0, 1, 1]))
    nodes: TypedModuleDict[BaseGaussianModel] = TypedModuleDict({"lights": model})
    model.refresh_mcmc_scene("lights")
    selected = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
    first_dead = torch.tensor([False, True, False, False])
    second_dead = torch.tensor([False, False, False, True])
    first_candidates = torch.tensor([0], dtype=torch.int64)
    second_candidates = torch.tensor([2], dtype=torch.int64)
    old_rows = model.row_ids.clone()
    old_track_ids = model.gaussian_cuboid_ids.clone()
    old_anchors = model.mcmc_position_anchor.clone()
    planned_eligible: list[torch.Tensor] = []

    def plan(owners: tuple[MCMCOwner, ...], inputs: Any) -> MCMCRowPlan:
        assert len(owners) == 1
        dead = inputs.dead_by_owner["lights"]
        eligible = inputs.source_eligible_by_owner["lights"]
        planned_eligible.append(eligible.clone())
        source_indices = torch.where(eligible)[0]
        return MCMCRowPlan(
            operation=MCMCOperation.RELOCATION,
            keep=~dead,
            source_indices=source_indices,
            revised_opacities=torch.full((source_indices.numel(),), 0.4),
            revised_scales=torch.full((source_indices.numel(), 3), 2.0),
            storage_min_opacity=0.005,
        )

    def apply(owners: tuple[MCMCOwner, ...], combined: MCMCRowPlan) -> tuple[MCMCOwnerUpdate, ...]:
        source_rows = combined.replacement_rows
        scene = owners[0].scene
        for name, old in tuple(scene.splats.items()):
            replacement = torch.nn.Parameter(old[source_rows].detach(), requires_grad=old.requires_grad)
            scene.splats[name] = replacement
            for optimizer in owners[0].optimizers:
                for group in optimizer.param_groups:
                    group["params"] = [replacement if parameter is old else parameter for parameter in group["params"]]
                optimizer.state.pop(old, None)
        assert torch.equal(combined.keep, torch.tensor([True, False, True, False]))
        assert torch.equal(combined.source_indices, torch.tensor([0, 2]))
        return (MCMCOwnerUpdate(scene_id="lights", retained_count=2, source_row_map=source_rows),)

    with (
        patch(f"{_ADAPTER}.plan_relocation", side_effect=plan) as plan_relocation,
        patch(f"{_ADAPTER}.apply_plan", side_effect=apply) as apply_plan,
    ):
        relocated = relocate_gaussians_grouped(
            selected,
            groups=[(first_dead, first_candidates), (second_dead, second_candidates)],
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator().manual_seed(7),
            invisible_steps=None,
        )

    assert relocated == 2
    assert plan_relocation.call_count == 2
    apply_plan.assert_called_once()
    assert torch.equal(planned_eligible[0], torch.tensor([True, False, False, False]))
    assert torch.equal(planned_eligible[1], torch.tensor([False, False, True, False]))
    source_rows = torch.tensor([0, 2, 0, 2])
    assert torch.equal(model.row_ids, old_rows[source_rows])
    assert torch.equal(model.gaussian_cuboid_ids, old_track_ids[source_rows])
    torch.testing.assert_close(model.mcmc_position_anchor, old_anchors[source_rows])
    assert len(model.validated_recycled_rows) == 1
    torch.testing.assert_close(model.validated_recycled_rows[0], torch.tensor([1, 3]))
    assert len(model.applied_row_updates) == 1
    applied_source_rows, retained_count, recycled_rows = model.applied_row_updates[0]
    torch.testing.assert_close(applied_source_rows, source_rows)
    assert retained_count == 2
    torch.testing.assert_close(recycled_rows, torch.tensor([1, 3]))
    assert BaseModel.is_sharded(model.row_ids)
    assert BaseModel.is_sharded(model.gaussian_cuboid_ids)
    assert BaseModel.is_sharded(model.mcmc_position_anchor)


def test_nurec_preflight_rejects_stale_scene_and_shared_optimizer_before_sampling() -> None:
    first, _, selected = _selected(torch.device("cpu"))
    first.positions = torch.nn.Parameter(first.positions.detach().clone())
    with patch(f"{_ADAPTER}.plan_addition") as plan, pytest.raises(ValueError, match="scene is stale"):
        add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )
    plan.assert_not_called()

    first, _, selected = _selected(torch.device("cpu"))
    first.extra_signal = torch.nn.Parameter(torch.zeros(3, 2))
    with patch(f"{_ADAPTER}.plan_addition") as plan, pytest.raises(ValueError, match="extra_signal is not row-aligned"):
        add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )
    plan.assert_not_called()

    first, second, selected = _selected(torch.device("cpu"))
    shared = torch.optim.Adam([*first.get_parameters().values(), *second.get_parameters().values()])
    first.optimizers = second.optimizers = [{"optimizer": shared}]
    with patch(f"{_ADAPTER}.plan_addition") as plan, pytest.raises(ValueError, match="optimizer object is shared"):
        add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )
    plan.assert_not_called()


def test_none_plan_is_a_noop_and_publication_failure_latches_all_owners() -> None:
    first, second, selected = _selected(torch.device("cpu"))
    old_positions = first.positions
    with patch(f"{_ADAPTER}.plan_addition", return_value=None), patch(f"{_ADAPTER}.apply_plan") as apply:
        assert not add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )
    apply.assert_not_called()
    assert first.positions is old_positions

    failure = RuntimeError("publication failed")
    first.hook_failure = failure
    with (
        patch(f"{_ADAPTER}.plan_addition", return_value=SimpleNamespace(operation=MCMCOperation.ADDITION)),
        patch(f"{_ADAPTER}.apply_plan", side_effect=lambda owners, _plan: _fake_add(owners)),
        pytest.raises(RuntimeError) as caught,
    ):
        add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )
    assert caught.value is failure
    for model in (first, second):
        with pytest.raises(RuntimeError, match="publication previously failed"):
            model.raise_if_publication_failed()


def test_apply_failure_latches_all_owners() -> None:
    first, second, selected = _selected(torch.device("cpu"))
    failure = RuntimeError("apply failed after first owner")

    def fail_during_apply(owners: tuple[MCMCOwner, ...], plan: object) -> None:
        del plan
        _fake_add(owners)
        raise failure

    with (
        patch(f"{_ADAPTER}.plan_addition", return_value=SimpleNamespace(operation=MCMCOperation.ADDITION)),
        patch(f"{_ADAPTER}.apply_plan", side_effect=fail_during_apply),
        pytest.raises(RuntimeError) as caught,
    ):
        add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )

    assert caught.value is failure
    for model in (first, second):
        with pytest.raises(RuntimeError, match="publication previously failed"):
            model.raise_if_publication_failed()


def test_validation_failure_does_not_latch_owners() -> None:
    first, second, selected = _selected(torch.device("cpu"))
    failure = ValueError("row update rejected")

    with (
        patch(f"{_ADAPTER}.plan_addition", return_value=SimpleNamespace(operation=MCMCOperation.ADDITION)),
        patch(f"{_ADAPTER}.apply_plan") as apply_plan,
        patch.object(first, "validate_mcmc_row_update", side_effect=failure),
        pytest.raises(ValueError) as caught,
    ):
        add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )

    assert caught.value is failure
    apply_plan.assert_not_called()
    first.raise_if_publication_failed()
    second.raise_if_publication_failed()


def test_unoptimized_trainable_rows_are_published_with_requires_grad_preserved() -> None:
    first, second, selected = _selected(torch.device("cpu"))
    for model in (first, second):
        model.optimizers = []
        model.refresh_mcmc_scene("first" if model is first else "second")
    old_positions = first.positions

    with (
        patch(f"{_ADAPTER}.plan_addition", return_value=SimpleNamespace(operation=MCMCOperation.ADDITION)),
        patch(f"{_ADAPTER}.apply_plan", side_effect=lambda owners, _plan: _fake_add(owners)),
    ):
        assert add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )

    assert first.positions is not old_positions
    assert all(parameter.requires_grad for parameter in first.get_parameters().values())
    scene = first.get_mcmc_scene()
    assert scene is not None and scene.splats["means"] is first.positions


@pytest.mark.skipif(
    not torch.cuda.is_available() or not gsplat.has_reloc(),
    reason="weighted-plan oracle requires RELOC and CUDA",
)
def test_scored_addition_matches_gsplat_opacity_sampling_oracle() -> None:
    device = torch.device("cuda")
    first, second, selected = _selected(device)
    opacity_weights = {
        "first": torch.sigmoid(first.densities).flatten(),
        "second": torch.sigmoid(second.densities).flatten(),
    }
    plans: list[MCMCRowPlan] = []

    def record_plan(_owners: Any, plan: MCMCRowPlan) -> tuple[()]:
        plans.append(plan)
        return ()

    with patch(f"{_ADAPTER}.apply_plan", side_effect=record_plan):
        assert add_gaussians(
            selected,
            count=5,
            binoms=_binoms(device),
            min_opacity=0.005,
            generator=torch.Generator(device=device).manual_seed(23),
            invisible_steps=None,
        )
        assert add_gaussians(
            selected,
            count=5,
            binoms=_binoms(device),
            min_opacity=0.005,
            generator=torch.Generator(device=device).manual_seed(23),
            invisible_steps=None,
            source_weights_by_owner=opacity_weights,
        )

    original, scored = plans
    assert scored.operation is original.operation
    torch.testing.assert_close(scored.keep, original.keep)
    torch.testing.assert_close(scored.source_indices, original.source_indices)
    torch.testing.assert_close(scored.revised_opacities, original.revised_opacities)
    torch.testing.assert_close(scored.revised_scales, original.revised_scales)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not gsplat.has_reloc() or not gsplat.has_adam(),
    reason="owner topology integration requires RELOC, ADAM, and CUDA",
)
@pytest.mark.parametrize("operation", ["addition", "relocation"])
@pytest.mark.parametrize("scored", [False, True])
def test_real_owner_api_keeps_model_scene_optimizer_and_sidecars_aligned(operation: str, scored: bool) -> None:
    device = torch.device("cuda")
    first, second, selected = _selected(device)
    visibility = _visibility(selected)
    models = {"first": first, "second": second}
    old_rows = {layer: model.row_ids.clone() for layer, model in models.items()}
    old_visibility = {layer: values.clone() for layer, values in visibility.items()}
    for model in models.values():
        torch.stack([parameter.sum() for parameter in model.get_parameters().values()]).sum().backward()
        _optimizer(model).step()
        _optimizer(model).zero_grad()
    source_weights = (
        {
            "first": torch.zeros_like(first.densities).flatten(),
            "second": torch.sigmoid(second.densities).flatten(),
        }
        if scored
        else None
    )

    if operation == "addition":
        assert add_gaussians(
            selected,
            count=2,
            binoms=_binoms(device),
            min_opacity=0.005,
            generator=torch.Generator(device=device).manual_seed(17),
            invisible_steps=visibility,
            source_weights_by_owner=source_weights,
        )
        assert sum(model.get_num_gaussians() for model in models.values()) == 7
    else:
        assert relocate_gaussians(
            selected,
            dead_by_owner={
                "first": torch.tensor([False, True], device=device),
                "second": torch.zeros(3, dtype=torch.bool, device=device),
            },
            source_eligible_by_owner={
                "first": torch.zeros(2, dtype=torch.bool, device=device),
                "second": torch.ones(3, dtype=torch.bool, device=device),
            },
            binoms=_binoms(device),
            min_opacity=0.005,
            generator=torch.Generator(device=device).manual_seed(19),
            invisible_steps=visibility,
            source_weights_by_owner=source_weights,
        )
        assert (first.get_num_gaussians(), second.get_num_gaussians()) == (1, 4)

    for layer_id, model in models.items():
        scene, optimizer = model.get_mcmc_scene(), _optimizer(model)
        assert scene is not None
        assert len(model.validated_recycled_rows) == 1
        owner_changed = operation == "relocation" or model.get_num_gaussians() != old_rows[layer_id].numel()
        assert len(model.applied_row_updates) == int(owner_changed)
        if owner_changed:
            source_row_map, retained_count, recycled_rows = model.applied_row_updates[0]
            torch.testing.assert_close(model.row_ids, old_rows[layer_id][source_row_map])
            assert recycled_rows is None
            assert torch.count_nonzero(visibility[layer_id][retained_count:]) == 0
        else:
            torch.testing.assert_close(model.row_ids, old_rows[layer_id])
            torch.testing.assert_close(visibility[layer_id], old_visibility[layer_id])
        for splat_name, parameter in scene.splats.items():
            assert getattr(model, _MCMC_TO_NUREC_PARAMETER.get(splat_name, splat_name)) is parameter
            assert _has_parameter(optimizer, parameter)
        assert model.row_ids.shape == visibility[layer_id].shape
        assert set(model.row_ids.tolist()) <= set(old_rows[layer_id].tolist())
        appended = model.get_num_gaussians() - (2 if layer_id == "first" else 3)
        if appended > 0:
            assert torch.count_nonzero(visibility[layer_id][-appended:]) == 0


def _buffers_with_unique_ids(self: _Model) -> dict[str, torch.Tensor]:
    """`_Model.get_additional_buffers` extended with a `gaussian_unique_ids` sidecar.

    Mirrors the real GaussiansModel, which surfaces gaussian_unique_ids so MCMC densification keeps it
    row-aligned; the anchor fresh-id logic must then override the generic gather for appended rows.
    """
    buffers = {
        "row_ids": self.row_ids,
        "gaussian_cuboid_ids": self.gaussian_cuboid_ids,
        "mcmc_position_anchor": self.mcmc_position_anchor,
    }
    unique = getattr(self, "gaussian_unique_ids", None)
    if isinstance(unique, torch.Tensor):
        buffers["gaussian_unique_ids"] = unique
    return buffers


def _add_with_unique_ids(
    selected: SelectedGaussianNodes,
    visibility: torch.nn.ParameterDict,
    fake_add: Any = _fake_add,
) -> None:
    """Drive `add_gaussians` once with `gaussian_unique_ids` surfaced; `fake_add` appends rows on `first`."""
    plan = object()
    with (
        patch.object(_Model, "get_additional_buffers", _buffers_with_unique_ids),
        patch(f"{_ADAPTER}.plan_addition", side_effect=lambda owners, inputs: plan),
        patch(f"{_ADAPTER}.apply_plan", side_effect=lambda owners, received: fake_add(owners)),
    ):
        assert add_gaussians(
            selected,
            count=1,
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=visibility,
        )


def _fake_add_two_appended(owners: tuple[MCMCOwner, ...]) -> tuple[MCMCOwnerUpdate, ...]:
    """Like `_fake_add`, but appends two rows on `first` (both cloned from source 1), so two fresh ids are minted."""
    scene = owners[0].scene
    source_rows = torch.tensor([0, 1, 1, 1], device=scene.splats["means"].device)
    for name, old in tuple(scene.splats.items()):
        replacement = torch.nn.Parameter(old[source_rows].detach(), requires_grad=old.requires_grad)
        scene.splats[name] = replacement
        for optimizer in owners[0].optimizers:
            for group in optimizer.param_groups:
                group["params"] = [replacement if parameter is old else parameter for parameter in group["params"]]
            optimizer.state.pop(old, None)
    return (MCMCOwnerUpdate(scene_id="first", retained_count=2, source_row_map=source_rows),)


def test_addition_assigns_fresh_unique_ids_instead_of_inheriting_source() -> None:
    # gaussian_unique_ids must stay unique after MCMC densification. `_fake_add` appends row 2 from source 1
    # (source_row_map=[0, 1, 1], retained_count=2); the generic old_buffer[source_row_map] gather would copy
    # source 1's id into the appended row, making the ids non-unique so AnchorLoss's scatter-by-unique-id
    # resolves to an arbitrary row and anchors Gaussians to the wrong position. The appended row must instead
    # get a fresh id that no existing row holds.
    first, _second, selected = _selected(torch.device("cpu"))
    visibility = _visibility(selected)
    first.register_buffer("gaussian_unique_ids", torch.tensor([10, 11], dtype=torch.int64))
    BaseModel.mark_as_sharded(cast(torch.Tensor, first.gaussian_unique_ids))

    _add_with_unique_ids(selected, visibility)

    # Row 2 appended from source 1 -> without the fix it inherits id 11 (duplicate); with the fix it gets the
    # first fresh id of (step 0, rank 0).
    first_ids = cast(torch.Tensor, first.gaussian_unique_ids)
    assert torch.equal(first_ids, torch.tensor([10, 11, _fresh_id(0, 0, 0)], dtype=torch.int64))
    assert torch.unique(first_ids).numel() == first_ids.numel()
    assert BaseModel.is_sharded(first_ids)


def _fresh_id(step: int, rank: int, counter: int, generation: int = 0) -> int:
    return (1 << 62) | generation << 54 | step << 34 | rank << 24 | counter


def test_addition_mints_rank_and_step_unique_ids_without_collectives() -> None:
    # Fresh ids encode (step, rank, counter), so no rank needs to know what the others minted: a rank with
    # nothing to relocate simply skips publication. Any collective here would deadlock that rank's peers.
    def _fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("unique-id minting must not communicate")

    minted: dict[int, torch.Tensor] = {}
    for rank in (0, 1):
        first, _second, selected = _selected(torch.device("cpu"))
        visibility = _visibility(selected)
        first.register_buffer("gaussian_unique_ids", torch.tensor([10, 11], dtype=torch.int64))
        BaseModel.mark_as_sharded(cast(torch.Tensor, first.gaussian_unique_ids))
        first.fresh_unique_id_step = 7
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(torch.distributed, "get_rank", return_value=rank),
            patch.object(torch.distributed, "all_reduce", side_effect=_fail),
            patch.object(torch.distributed, "all_gather", side_effect=_fail),
            patch.object(torch.distributed, "broadcast", side_effect=_fail),
        ):
            _add_with_unique_ids(selected, visibility, fake_add=_fake_add_two_appended)
        first_ids = cast(torch.Tensor, first.gaussian_unique_ids)
        assert torch.equal(first_ids[:2], torch.tensor([10, 11]))
        assert first_ids[2:].tolist() == [_fresh_id(7, rank, 0), _fresh_id(7, rank, 1)]
        minted[rank] = first_ids[2:]
    assert not set(minted[0].tolist()) & set(minted[1].tolist())


def test_fresh_ids_continue_within_a_step_and_restart_per_step() -> None:
    first, _second, _selected_nodes = _selected(torch.device("cpu"))
    first.fresh_unique_id_step = 3
    mint = gsplat_mcmc_adapter._mint_unique_ids
    assert mint(first, 2, torch.int64, torch.device("cpu")).tolist() == [_fresh_id(3, 0, 0), _fresh_id(3, 0, 1)]
    # a second publication in the same step continues the counter instead of reusing it
    assert mint(first, 1, torch.int64, torch.device("cpu")).tolist() == [_fresh_id(3, 0, 2)]
    first.fresh_unique_id_step = 4
    assert mint(first, 1, torch.int64, torch.device("cpu")).tolist() == [_fresh_id(4, 0, 0)]


def test_weights_only_restart_does_not_remint_checkpointed_ids() -> None:
    # A weights-only restart restores `gaussian_unique_ids` but replays the step schedule from 0, so the first
    # relocation step (600 in the shipped schedule) is reached again. Within one generation that step re-mints
    # the ids it minted before the save, and a Gaussian that kept such an id would share it with a new one.
    first, _second, _selected_nodes = _selected(torch.device("cpu"))
    first.register_buffer("gaussian_unique_ids", torch.tensor([10, 11, 12], dtype=torch.int64))
    first.fresh_unique_id_step = 600
    minted = gsplat_mcmc_adapter._mint_unique_ids(first, 1, torch.int64, torch.device("cpu"))
    cast(torch.Tensor, first.gaussian_unique_ids)[2:] = minted
    saved_state = {k: v.clone() for k, v in first.state_dict().items()}
    saved_generation = gsplat_mcmc_adapter.fresh_unique_id_generation([first])
    saved_ids = set(saved_state["gaussian_unique_ids"].tolist())

    restarted, _second, _selected_nodes = _selected(torch.device("cpu"))
    restarted.register_buffer("gaussian_unique_ids", torch.zeros(3, dtype=torch.int64))
    restarted.load_state_dict(saved_state)
    # Control: without advancing the generation the replayed step reproduces the saved id.
    restarted.fresh_unique_id_step = 600
    assert gsplat_mcmc_adapter._mint_unique_ids(restarted, 1, torch.int64, torch.device("cpu")).tolist() == [
        _fresh_id(600, 0, 0)
    ]
    assert _fresh_id(600, 0, 0) in saved_ids

    gsplat_mcmc_adapter.restore_fresh_unique_id_generation([restarted], saved_generation)
    restarted.fresh_unique_id_step = 600
    reminted = gsplat_mcmc_adapter._mint_unique_ids(restarted, 2, torch.int64, torch.device("cpu")).tolist()
    assert reminted == [_fresh_id(600, 0, 0, generation=1), _fresh_id(600, 0, 1, generation=1)]
    assert not set(reminted) & saved_ids

    # A second restart from a checkpoint of the restarted run moves on again instead of reusing generation 1.
    gsplat_mcmc_adapter.restore_fresh_unique_id_generation(
        [restarted], gsplat_mcmc_adapter.fresh_unique_id_generation([restarted])
    )
    assert restarted.fresh_unique_id_generation == 2


def test_checkpoints_without_a_generation_restore_to_generation_one() -> None:
    first, _second, _selected_nodes = _selected(torch.device("cpu"))
    gsplat_mcmc_adapter.restore_fresh_unique_id_generation([first], None)
    first.fresh_unique_id_step = 600
    assert gsplat_mcmc_adapter._mint_unique_ids(first, 1, torch.int64, torch.device("cpu")).tolist() == [
        _fresh_id(600, 0, 0, generation=1)
    ]


def test_ids_minted_before_the_generation_field_bound_the_restored_generation() -> None:
    # The earlier layout put 24 step bits above a 28-bit counter, so old step 65636 encodes exactly the id that
    # generation 1, step 1600 encodes now. Both steps are relocation steps at frequency 4, so restoring such a
    # checkpoint (it carries no generation key) to generation 1 would re-mint a saved id.
    legacy_id = (1 << 62) | 65636 << 38
    assert legacy_id == _fresh_id(1600, 0, 0, generation=1)
    state_dict = {
        "model.gaussians_nodes.first.gaussian_unique_ids": torch.tensor([3, legacy_id], dtype=torch.int64),
        # Anchor references count too, and an unset reference (-1) is not a fresh id.
        "model.gaussians_nodes.second.gaussian_anchor_ids": torch.tensor([-1, _fresh_id(8, 0, 0, generation=4)]),
        "model.gaussians_nodes.first.means": torch.zeros(2, 3),
    }

    first, _second, _selected_nodes = _selected(torch.device("cpu"))
    saved_generation = gsplat_mcmc_adapter.checkpointed_fresh_unique_id_generation(state_dict)
    gsplat_mcmc_adapter.restore_fresh_unique_id_generation([first], saved_generation)
    first.fresh_unique_id_step = 1600

    unique_ids_only = {"model.gaussians_nodes.first.gaussian_unique_ids": state_dict[next(iter(state_dict))]}
    assert gsplat_mcmc_adapter.checkpointed_fresh_unique_id_generation(unique_ids_only) == 1
    assert saved_generation == 4
    assert gsplat_mcmc_adapter._mint_unique_ids(first, 1, torch.int64, torch.device("cpu")).tolist() == [
        _fresh_id(1600, 0, 0, generation=5)
    ]
    assert gsplat_mcmc_adapter.checkpointed_fresh_unique_id_generation({}) == 0


def _fake_relocate_in_place(owners: tuple[MCMCOwner, ...]) -> tuple[MCMCOwnerUpdate, ...]:
    """Simulate MCMC RELOCATION: dead row 1 is overwritten in place from alive source row 0.

    The row COUNT is unchanged (retained_count == 2 == row count), so nothing is "appended" -- this is the
    path an `index >= retained_count` test cannot see.
    """
    scene = owners[0].scene
    source_rows = torch.tensor([0, 0], device=scene.splats["means"].device)
    for name, old in tuple(scene.splats.items()):
        replacement = torch.nn.Parameter(old[source_rows].detach(), requires_grad=old.requires_grad)
        scene.splats[name] = replacement
        for optimizer in owners[0].optimizers:
            for group in optimizer.param_groups:
                group["params"] = [replacement if parameter is old else parameter for parameter in group["params"]]
            optimizer.state.pop(old, None)
    return (MCMCOwnerUpdate(scene_id="first", retained_count=2, source_row_map=source_rows),)


def _fake_pure_move(owners: tuple[MCMCOwner, ...]) -> tuple[MCMCOwnerUpdate, ...]:
    """Simulate a pure reorder/compaction: rows are permuted, every source gathered EXACTLY once."""
    scene = owners[0].scene
    source_rows = torch.tensor([1, 0], device=scene.splats["means"].device)
    for name, old in tuple(scene.splats.items()):
        replacement = torch.nn.Parameter(old[source_rows].detach(), requires_grad=old.requires_grad)
        scene.splats[name] = replacement
        for optimizer in owners[0].optimizers:
            for group in optimizer.param_groups:
                group["params"] = [replacement if parameter is old else parameter for parameter in group["params"]]
            optimizer.state.pop(old, None)
    return (MCMCOwnerUpdate(scene_id="first", retained_count=2, source_row_map=source_rows),)


def test_relocation_assigns_fresh_unique_ids_to_overwritten_rows() -> None:
    # MCMC RELOCATION overwrites a dead row in place with a copy of an alive row's content: the row count
    # does NOT change, so `index >= retained_count` sees nothing appended and the generic
    # old_buffer[source_row_map] gather leaves the source's id duplicated on the relocated row. AnchorLoss
    # looks positions up by gaussian_unique_ids, so a duplicate silently anchors a Gaussian to the wrong
    # position -- no error, just quietly worse training. Row 1 (dead) is relocated from source row 0
    # (source_row_map=[0, 0], retained_count=2): row 0 keeps id 10, row 1 must get a fresh id, not 10.
    first, _second, selected = _selected(torch.device("cpu"))
    visibility = _visibility(selected)
    first.register_buffer("gaussian_unique_ids", torch.tensor([10, 11], dtype=torch.int64))
    BaseModel.mark_as_sharded(cast(torch.Tensor, first.gaussian_unique_ids))

    _add_with_unique_ids(selected, visibility, fake_add=_fake_relocate_in_place)

    # Without the fix both rows carry id 10 (duplicate); with it the relocated row gets a fresh id.
    first_ids = cast(torch.Tensor, first.gaussian_unique_ids)
    assert torch.equal(first_ids, torch.tensor([10, _fresh_id(0, 0, 0)], dtype=torch.int64))
    assert torch.unique(first_ids).numel() == first_ids.numel()
    assert BaseModel.is_sharded(first_ids)


def test_pure_move_preserves_unique_ids() -> None:
    # A reorder/compaction is NOT a copy: every source row is gathered exactly once, so each row is the same
    # Gaussian at a new index and MUST keep its id. Guards the fresh-id rule (which keys on rows SHARING a
    # source) against over-refreshing whenever source_row_map simply differs from arange.
    first, _second, selected = _selected(torch.device("cpu"))
    visibility = _visibility(selected)
    first.register_buffer("gaussian_unique_ids", torch.tensor([10, 11], dtype=torch.int64))
    BaseModel.mark_as_sharded(cast(torch.Tensor, first.gaussian_unique_ids))

    _add_with_unique_ids(selected, visibility, fake_add=_fake_pure_move)

    # Rows swapped -> ids travel with their Gaussian; no fresh ids are minted.
    first_ids = cast(torch.Tensor, first.gaussian_unique_ids)
    assert torch.equal(first_ids, torch.tensor([11, 10], dtype=torch.int64))


def test_selected_temporal_constraint_rejection_precedes_gaussian_mutation() -> None:
    from nurec.models.gaussians.interpolated_table_gaussians import (
        InterpolatedDeformationTable,
        InterpolatedTableDeformableGaussianModel,
    )

    model = _Model(4, 1, torch.device("cpu"))
    model.deformation_table = InterpolatedDeformationTable(
        reference_positions=torch.zeros(4, 3),
        gaussian_cuboid_ids=torch.tensor([0, 0, 1, 1]),
        track_timestamp_ranges_us=torch.tensor([[0, 200_000], [100_000, 300_000]]),
        start_timestamp_us=0,
        end_timestamp_us=300_000,
        frame_period_us=100_000,
        interpolation="linear_slerp",
        storage_backend="frame_major",
    )
    nodes: TypedModuleDict[BaseGaussianModel] = TypedModuleDict({"tracked": model})
    model.refresh_mcmc_scene("tracked")
    selected = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
    plan = MCMCRowPlan(
        operation=MCMCOperation.RELOCATION,
        keep=torch.tensor([True, False, True, False]),
        source_indices=torch.tensor([2, 0]),
        revised_opacities=torch.tensor([0.4, 0.4]),
        revised_scales=torch.ones(2, 3),
        storage_min_opacity=0.005,
    )
    original_parameters = dict(model.named_parameters())
    original_state = {key: value.clone() for key, value in model.state_dict().items()}
    with (
        patch.object(
            model,
            "validate_mcmc_row_update",
            side_effect=lambda rows, **kwargs: InterpolatedTableDeformableGaussianModel.validate_mcmc_row_update(
                cast(Any, model), rows, **kwargs
            ),
        ),
        patch(f"{_ADAPTER}.plan_relocation", return_value=plan),
        patch(f"{_ADAPTER}.apply_plan") as apply,
        pytest.raises(ValueError, match="same actor and lifetime"),
    ):
        relocate_gaussians_grouped(
            selected,
            groups=[(~plan.keep, torch.tensor([0, 2]))],
            binoms=torch.ones(1, 1),
            min_opacity=0.005,
            generator=torch.Generator(),
            invisible_steps=None,
        )
    apply.assert_not_called()
    model.raise_if_publication_failed()
    for key, parameter in model.named_parameters():
        assert parameter is original_parameters[key]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original_state[key])


@pytest.mark.parametrize("operation", [MCMCOperation.RELOCATION, MCMCOperation.ADDITION])
def test_publisher_retains_positional_recycled_rows(operation: MCMCOperation) -> None:
    first, second, both = _selected(torch.device("cpu"))
    selected = SelectedGaussianNodes(both.gaussians_nodes, exclude_layer_ids=["second"])
    owners, snapshots = _build_owners(selected, None)
    relocate = operation == MCMCOperation.RELOCATION
    plan = MCMCRowPlan(
        operation=operation,
        keep=torch.tensor([not relocate, True]),
        source_indices=torch.tensor([1]),
        revised_opacities=torch.tensor([0.4]),
        revised_scales=torch.ones(1, 3),
        storage_min_opacity=0.005,
    )
    recycled = {"first": torch.tensor([0])} if relocate else None
    with patch(f"{_ADAPTER}.apply_plan", return_value=()) as apply:
        assert _apply_and_publish(selected, owners, snapshots, plan, None, recycled) == ()
    apply.assert_called_once_with(owners, plan)
    if relocate:
        torch.testing.assert_close(first.validated_recycled_rows[-1], torch.tensor([0]))
    else:
        assert first.validated_recycled_rows[-1] is None
    assert second.validated_recycled_rows == []


@pytest.mark.parametrize("gsplat_has_the_layers_call", [True, False])
def test_perturbing_no_layers_draws_no_noise(monkeypatch: pytest.MonkeyPatch, gsplat_has_the_layers_call: bool) -> None:
    if not gsplat_has_the_layers_call:
        monkeypatch.delattr(gsplat.strategy, "perturb_positions_layers", raising=False)
    elif not hasattr(gsplat.strategy, "perturb_positions_layers"):
        pytest.skip("this gsplat build has no layers call")
    generator = torch.Generator().manual_seed(7)
    untouched = torch.Generator().manual_seed(7)

    perturb_positions_layers(
        positions=[], quats=[], scales=[], opacities=[], noise_scales=[], generator=generator, cuboid_dimensions=[]
    )

    assert torch.equal(torch.randn(3, generator=generator), torch.randn(3, generator=untouched))
