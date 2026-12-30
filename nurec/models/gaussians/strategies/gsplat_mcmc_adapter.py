# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import gsplat
import torch

from gsplat.relocation import compute_relocation
from gsplat.scene import GaussianScene
from gsplat.strategy import (
    MCMCAdditionInput,
    MCMCOperation,
    MCMCOwner,
    MCMCOwnerUpdate,
    MCMCRelocationInput,
    MCMCRowPlan,
    apply_plan,
    plan_addition,
    plan_relocation,
    sample_mcmc_relocation,
)

from nurec.models.base import BaseModel
from nurec.models.gaussians.gaussians_model import (
    _MCMC_TO_NUREC_PARAMETER,
    _NUREC_TO_MCMC_SPLAT,
    BaseGaussianModel,
)
from nurec.models.gaussians.strategies.selected_gaussian_nodes import SelectedGaussianNodes


_MAX_MULTINOMIAL_CANDIDATES = 2**24


def require_mcmc_capabilities() -> None:
    """Fail fast when the linked gsplat build lacks MCMC topology kernels."""
    if not gsplat.has_reloc():
        raise RuntimeError(
            "MCMC relocation and addition require a gsplat build with RELOC enabled. "
            "Ensure RELOC is included in --@gsplat//bazel:kernel_families (see .bazelrc)"
        )
    if not gsplat.has_3dgs():
        warnings.warn(
            "gsplat was built without 3DGS support; MCMC position perturbation will use the slower PyTorch fallback",
            RuntimeWarning,
            stacklevel=2,
        )


def mcmc_dead_mask(
    densities: torch.Tensor,
    invisible_steps: torch.Tensor | None,
    *,
    min_opacity: float,
    max_invisible_steps: int | None,
) -> torch.Tensor:
    """Select Gaussian rows for relocation through gsplat's tensor API."""
    import gsplat.strategy as gsplat_strategy

    return gsplat_strategy.compute_mcmc_dead_mask(
        densities,
        invisible_steps,
        min_opacity=min_opacity,
        max_invisible_steps=max_invisible_steps,
    )


def perturb_positions(
    *,
    positions: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    noise_scale: float,
    generator: torch.Generator,
    cuboid_dimensions: torch.Tensor | None = None,
) -> None:
    """Add covariance-shaped noise to one layer's positions in place."""
    import gsplat.strategy as gsplat_strategy

    gsplat_strategy.perturb_positions(
        positions=positions,
        quats=quats,
        scales=scales,
        opacities=opacities,
        noise_scale=noise_scale,
        generator=generator,
        cuboid_dimensions=cuboid_dimensions,
    )


def perturb_positions_layers(
    *,
    positions: Sequence[torch.Tensor],
    quats: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    opacities: Sequence[torch.Tensor],
    noise_scales: Sequence[float],
    generator: torch.Generator,
    cuboid_dimensions: Sequence[torch.Tensor | None],
) -> None:
    """Add covariance-shaped noise to several layers' positions in place.

    The noise is one draw of all layers' rows from ``generator``, given to the layers in list order.
    """
    import gsplat.strategy as gsplat_strategy

    perturb_layers = getattr(gsplat_strategy, "perturb_positions_layers", None)
    if perturb_layers is not None:
        perturb_layers(
            positions,
            quats,
            scales,
            opacities,
            noise_scales,
            generator=generator,
            cuboid_dimensions=cuboid_dimensions,
            # A layer the native call cannot take, such as a strided checkpoint shard, is perturbed on its own.
            on_ineligible="skip",
        )
        return
    # This gsplat build perturbs one layer per call.
    if not positions:
        return
    rows = sum(layer.shape[0] for layer in positions)
    noise = torch.randn((rows, 3), device=positions[0].device, dtype=positions[0].dtype, generator=generator)
    first_row = 0
    for layer in range(len(positions)):
        layer_rows = positions[layer].shape[0]
        gsplat_strategy.perturb_positions(
            positions=positions[layer],
            quats=quats[layer],
            scales=scales[layer],
            opacities=opacities[layer],
            noise_scale=noise_scales[layer],
            noise=noise[first_row : first_row + layer_rows],
            cuboid_dimensions=cuboid_dimensions[layer],
        )
        first_row += layer_rows


def update_invisible_steps(
    counters: torch.Tensor,
    seen_mask: torch.Tensor,
    *,
    max_invisible_steps: int,
) -> None:
    """Advance one layer's invisible-step counters in place."""
    import gsplat.strategy as gsplat_strategy

    gsplat_strategy.update_invisible_steps_(
        counters,
        seen_mask,
        max_invisible_steps=max_invisible_steps,
    )


def update_invisible_steps_segmented(
    counters: list[torch.Tensor], seen_mask: torch.Tensor, *, max_invisible_steps: int
) -> None:
    """Batch CUDA counters; retain per-layer updates for CPU visibility."""
    if not seen_mask.is_cuda:
        offset = 0
        for counter in counters:
            update_invisible_steps(
                counter, seen_mask[offset : offset + counter.numel()], max_invisible_steps=max_invisible_steps
            )
            offset += counter.numel()
        return
    import gsplat.strategy as gsplat_strategy

    gsplat_strategy.update_invisible_steps_segmented_(counters, seen_mask, max_invisible_steps=max_invisible_steps)


@dataclass(frozen=True, slots=True)
class _OwnerSnapshot:
    model: BaseGaussianModel
    scene: GaussianScene
    parameters: dict[str, torch.nn.Parameter]
    parameter_requires_grad: dict[str, bool]
    buffers: dict[str, torch.Tensor]
    invisible_steps: torch.nn.Parameter | None


def _build_owners(
    selected: SelectedGaussianNodes,
    invisible_steps: torch.nn.ParameterDict | None,
) -> tuple[tuple[MCMCOwner, ...], dict[str, _OwnerSnapshot]]:
    owners: list[MCMCOwner] = []
    snapshots: dict[str, _OwnerSnapshot] = {}
    seen_optimizer_owners: dict[int, str] = {}
    for layer_id in selected.layer_ids:
        model = selected.gaussians_nodes[layer_id]
        model.raise_if_publication_failed()
        if model.config.density_activation != "sigmoid" or model.config.scale_activation != "exp":
            raise ValueError(f"{layer_id} must use sigmoid density and exponential scale activation")

        scene = model.get_mcmc_scene()
        if scene is None:
            raise RuntimeError(f"{layer_id} has no MCMC scene")
        row_parameters = model.get_mcmc_row_parameters()
        if row_parameters is None:
            raise RuntimeError(f"{layer_id} has unmaterialized MCMC row parameters")
        live_parameters = {_NUREC_TO_MCMC_SPLAT.get(name, name): value for name, value in row_parameters.items()}
        # GaussianScene is not an nn.Module, so its structural tensors do not
        # follow Lightning's later module-device transfer.  Rebind the cached
        # scene after that transfer while preserving the exact live Parameter
        # objects owned by NRE and its optimizers.
        splat_device = live_parameters["means"].device
        if scene.component_index.device != splat_device:
            scene = model.refresh_mcmc_scene(layer_id)
            if scene is None:
                raise RuntimeError(f"{layer_id} has no materialized MCMC scene after device refresh")
        row_count = model.get_num_gaussians()
        if (
            scene.id != layer_id
            or scene.num_gaussians() != row_count
            or set(scene.splats) != set(live_parameters)
            or any(scene.splats[name] is not parameter for name, parameter in live_parameters.items())
        ):
            raise ValueError(f"{layer_id} MCMC scene is stale")

        optimizers = tuple(config["optimizer"] for config in model.optimizers)
        for optimizer in optimizers:
            previous_owner = seen_optimizer_owners.setdefault(id(optimizer), layer_id)
            if previous_owner != layer_id:
                raise ValueError(f"optimizer object is shared by MCMC owners {previous_owner!r} and {layer_id!r}")

        # gsplat interprets requires_grad=True as a promise of optimizer
        # ownership. NuRec historically permits inference/frozen row parameters
        # without optimizer coverage, so use operation-local non-trainable
        # aliases for only those leaves. Optimizer-owned leaves retain exact
        # identity, and publication restores every replacement's NuRec flag.
        optimizer_parameter_ids = {
            id(parameter)
            for optimizer in optimizers
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        owner_splats = {
            name: (
                torch.nn.Parameter(parameter.detach(), requires_grad=False)
                if parameter.requires_grad and id(parameter) not in optimizer_parameter_ids
                else parameter
            )
            for name, parameter in live_parameters.items()
        }
        owner_scene = (
            scene
            if all(owner_splats[name] is parameter for name, parameter in live_parameters.items())
            else GaussianScene.from_splats(torch.nn.ParameterDict(owner_splats), id=layer_id)
        )
        owners.append(MCMCOwner(scene=owner_scene, optimizers=optimizers))

        buffers = dict(model.get_additional_buffers())
        counter = None if invisible_steps is None else invisible_steps[layer_id]
        row_state = (*buffers.values(), *(() if counter is None else (counter,)))
        if any(
            not model.is_mcmc_row_aligned_tensor(value, row_count, device=scene.splats["means"].device)
            for value in row_state
        ):
            raise ValueError(f"{layer_id} MCMC sidecar state is stale")
        snapshots[layer_id] = _OwnerSnapshot(
            model=model,
            scene=owner_scene,
            parameters={
                _MCMC_TO_NUREC_PARAMETER.get(splat_name, splat_name): parameter
                for splat_name, parameter in live_parameters.items()
            },
            parameter_requires_grad={name: parameter.requires_grad for name, parameter in row_parameters.items()},
            buffers=buffers,
            invisible_steps=counter,
        )
    return tuple(owners), snapshots


# Fresh `gaussian_unique_ids` minted during MCMC topology updates: a flag bit above every initial id (those are
# global row indices), then the allocation generation, the training step, the rank, and a per-(step, rank)
# counter. Ids are unique across ranks and steps without any collective, so topology updates stay rank-local (a
# rank with nothing to relocate simply mints nothing). The generation advances on every checkpoint load: a
# weights-only restart replays the step schedule from 0, and without it would re-mint ids that Gaussians saved
# in the checkpoint still hold. The ids are sparse; AnchorLoss resolves them by sorted search, not a dense table.
_FRESH_ID_FLAG = 1 << 62
_FRESH_ID_GENERATION_BITS = 8
_FRESH_ID_STEP_BITS = 20
_FRESH_ID_RANK_BITS = 10
_FRESH_ID_COUNTER_BITS = 24
FRESH_UNIQUE_ID_GENERATION_CHECKPOINT_KEY = "system.checkpoint.fresh_unique_id_generation"


def fresh_unique_id_generation(models: Iterable[BaseGaussianModel]) -> int:
    """Return the allocation generation to save in a checkpoint of ``models``."""
    return max((model.fresh_unique_id_generation for model in models), default=0)


def checkpointed_fresh_unique_id_generation(state_dict: Mapping[str, torch.Tensor]) -> int:
    """Return the highest generation field among the fresh ids ``state_dict`` holds or references, 0 if none.

    Ids minted before the generation field existed (24 step bits above a 28-bit counter) decode to a generation
    field of ``step >> 16``, so moving past this field keeps new ids clear of them as well.
    """
    generation = 0
    for name, ids in state_dict.items():
        if not name.endswith(("gaussian_unique_ids", "gaussian_anchor_ids")) or ids.dtype != torch.int64:
            continue
        fresh_ids = ids[ids >= _FRESH_ID_FLAG]
        if fresh_ids.numel():
            fields = (fresh_ids >> (_FRESH_ID_STEP_BITS + _FRESH_ID_RANK_BITS + _FRESH_ID_COUNTER_BITS)) & (
                (1 << _FRESH_ID_GENERATION_BITS) - 1
            )
            generation = max(generation, int(fields.max()))
    return generation


def restore_fresh_unique_id_generation(models: Iterable[BaseGaussianModel], saved_generation: int | None) -> None:
    """Move ``models`` to the generation after the checkpoint's, so ids minted from now on cannot repeat its ids.

    Checkpoints without the key predate the generation field; their ids decode as generation 0.
    """
    generation = (saved_generation or 0) + 1
    if generation >= 1 << _FRESH_ID_GENERATION_BITS:
        raise ValueError(
            f"cannot restore unique Gaussian id generation {generation}: more than "
            f"{(1 << _FRESH_ID_GENERATION_BITS) - 1} checkpoint loads in one lineage"
        )
    for model in models:
        model.fresh_unique_id_generation = generation
        model.fresh_unique_id_cursor = (-1, 0)


def _mint_unique_ids(model: BaseGaussianModel, count: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return ``count`` unique ids for rows of ``model`` copied from another row at ``model.fresh_unique_id_step``."""
    generation = model.fresh_unique_id_generation
    step = model.fresh_unique_id_step
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    cursor_step, next_counter = model.fresh_unique_id_cursor
    if cursor_step != step:
        next_counter = 0
    if (
        not 0 <= generation < 1 << _FRESH_ID_GENERATION_BITS
        or not 0 <= step < 1 << _FRESH_ID_STEP_BITS
        or rank >= 1 << _FRESH_ID_RANK_BITS
    ):
        raise ValueError(f"cannot mint unique Gaussian ids in generation {generation} at step {step} on rank {rank}")
    if next_counter + count > 1 << _FRESH_ID_COUNTER_BITS:
        raise ValueError(f"more than {1 << _FRESH_ID_COUNTER_BITS} unique Gaussian ids minted at step {step}")
    first = (
        _FRESH_ID_FLAG
        | generation << (_FRESH_ID_STEP_BITS + _FRESH_ID_RANK_BITS + _FRESH_ID_COUNTER_BITS)
        | step << (_FRESH_ID_RANK_BITS + _FRESH_ID_COUNTER_BITS)
        | rank << _FRESH_ID_COUNTER_BITS
        | next_counter
    )
    model.fresh_unique_id_cursor = (step, next_counter + count)
    return torch.arange(first, first + count, dtype=dtype, device=device)


def _publish_owner_updates(
    owner_updates: tuple[MCMCOwnerUpdate, ...],
    snapshots: Mapping[str, _OwnerSnapshot],
    invisible_steps: torch.nn.ParameterDict | None,
    recycled_rows_by_owner: Mapping[str, torch.Tensor] | None,
) -> None:
    for update in owner_updates:
        snapshot = snapshots[update.scene_id]
        model = snapshot.model
        scene = snapshot.scene

        for splat_name, replacement in scene.splats.items():
            parameter_name = _MCMC_TO_NUREC_PARAMETER.get(splat_name, splat_name)
            old_parameter = snapshot.parameters[parameter_name]
            replacement.requires_grad_(snapshot.parameter_requires_grad[parameter_name])
            model.register_mcmc_parameter_hooks(parameter_name, replacement)
            if BaseModel.is_sharded(old_parameter):
                BaseModel.mark_as_sharded(replacement)
            setattr(model, parameter_name, replacement)

        for name, old_buffer in snapshot.buffers.items():
            replacement_buffer = old_buffer[update.source_row_map].detach()
            if name == "gaussian_unique_ids":
                # A cloned/sampled Gaussian must NOT inherit its source's unique id: the generic
                # old_buffer[source_row_map] gather copies the source id into every row that COPIES another
                # row, making gaussian_unique_ids non-unique after densification. AnchorLoss's id lookup then
                # resolves a duplicated id to an arbitrary one of its rows, anchoring camera Gaussians to the
                # wrong position -- silently, with no error, just worse results.
                #
                # A row needs a fresh id exactly when it SHARES its source row with another row: within each
                # group of rows gathering the same source, one row keeps the original id and the rest are
                # copies. This covers both densification paths:
                #   - sample_add:  an appended row copies a source that the source row itself also retains.
                #   - relocation:  a dead row is overwritten in place from an alive source. The row count is
                #                  unchanged, so an `index >= retained_count` test sees nothing appended and
                #                  would leave the duplicate id in place.
                # A pure move/compaction (every source gathered exactly once) keeps its ids, as it must.
                sources = update.source_row_map.to(replacement_buffer.device)
                sorted_sources, order = torch.sort(sources, stable=True)
                needs_fresh_id = torch.zeros(sources.shape[0], dtype=torch.bool, device=replacement_buffer.device)
                if sources.numel() > 1:
                    needs_fresh_id[order[1:]] = sorted_sources[1:] == sorted_sources[:-1]
                if needs_fresh_id.any():
                    replacement_buffer[needs_fresh_id] = _mint_unique_ids(
                        model, int(needs_fresh_id.sum()), replacement_buffer.dtype, replacement_buffer.device
                    )
            if BaseModel.is_sharded(old_buffer):
                BaseModel.mark_as_sharded(replacement_buffer)
            setattr(model, name, replacement_buffer)

        if invisible_steps is not None:
            old_counter = snapshot.invisible_steps
            assert old_counter is not None
            replacement_counter = old_counter[update.source_row_map].detach()
            replacement_counter[update.retained_count :] = 0
            counter_parameter = torch.nn.Parameter(replacement_counter, requires_grad=False)
            if BaseModel.is_sharded(old_counter):
                BaseModel.mark_as_sharded(counter_parameter)
            invisible_steps[update.scene_id] = counter_parameter

        # Row-shaped state was installed above. Give models with external
        # row-indexed state the same old-to-new plan before refreshing the
        # cached gsplat scene.
        recycled_rows = None if recycled_rows_by_owner is None else recycled_rows_by_owner.get(update.scene_id)
        model.apply_mcmc_row_update(update.source_row_map, update.retained_count, recycled_rows)

        # Rebind the cached owner scene to the exact installed NuRec Parameters.
        model.refresh_mcmc_scene(update.scene_id)


def _apply_and_publish(
    selected: SelectedGaussianNodes,
    owners: tuple[MCMCOwner, ...],
    snapshots: Mapping[str, _OwnerSnapshot],
    plan: MCMCRowPlan,
    invisible_steps: torch.nn.ParameterDict | None,
    recycled_rows_by_owner: Mapping[str, torch.Tensor] | None = None,
) -> tuple[MCMCOwnerUpdate, ...]:
    # Validate representation-specific topology constraints before gsplat
    # mutates Parameters. A rejected plan leaves all owner state untouched, so
    # it must not latch the publication-failure guard used for partial writes.
    for layer_id in selected.layer_ids:
        recycled_rows = None if recycled_rows_by_owner is None else recycled_rows_by_owner.get(layer_id)
        if recycled_rows is not None:
            if len(owners) != 1:
                raise ValueError("recycled-slot relocation requires one owner")
            selected.gaussians_nodes[layer_id].validate_mcmc_row_update(
                recycled_rows, source_row_map=plan.replacement_rows, retained_count=int(plan.keep.sum().item())
            )
        else:
            selected.gaussians_nodes[layer_id].validate_mcmc_row_update(None)

    try:
        owner_updates = apply_plan(owners, plan)
        _publish_owner_updates(owner_updates, snapshots, invisible_steps, recycled_rows_by_owner)
        return owner_updates
    except Exception:
        for layer_id in selected.layer_ids:
            selected.gaussians_nodes[layer_id].mark_publication_failed()
        raise


def _validate_reindex_values(
    owners: tuple[MCMCOwner, ...],
    values_by_owner: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Validate row-aligned values that must survive a relocation commit."""
    owner_by_id = {owner.scene.id: owner for owner in owners}
    unknown_ids = set(values_by_owner) - set(owner_by_id)
    if unknown_ids:
        raise ValueError(f"reindex values contain owners outside the relocation pool: {sorted(unknown_ids)}")

    validated: dict[str, torch.Tensor] = {}
    for layer_id, value in values_by_owner.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"reindex value for {layer_id!r} must be a torch.Tensor")
        owner = owner_by_id[layer_id]
        expected_rows = owner.scene.num_gaussians()
        if value.ndim == 0 or value.shape[0] != expected_rows:
            raise ValueError(f"reindex value for {layer_id!r} must have {expected_rows} rows")
        if value.layout != torch.strided:
            raise TypeError(f"reindex value for {layer_id!r} must be a dense strided tensor")
        if value.device != owner.scene.splats["means"].device:
            raise ValueError(f"reindex value for {layer_id!r} is on the wrong device")
        validated[layer_id] = value.detach()
    return validated


def _reindex_values(
    values_by_owner: Mapping[str, torch.Tensor],
    owner_updates: tuple[MCMCOwnerUpdate, ...],
) -> dict[str, torch.Tensor]:
    """Apply gsplat's authoritative old-to-new row maps to sidecar values."""
    update_by_id = {update.scene_id: update for update in owner_updates}
    return {
        layer_id: (value if layer_id not in update_by_id else value[update_by_id[layer_id].source_row_map].detach())
        for layer_id, value in values_by_owner.items()
    }


def _validate_source_weights(
    owners: tuple[MCMCOwner, ...],
    source_weights_by_owner: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Validate and pool owner-local TamingGS-inspired proxy sampling weights."""
    expected_ids = {owner.scene.id for owner in owners}
    if set(source_weights_by_owner) != expected_ids:
        raise ValueError("source_weights_by_owner keys must match selected owner scene IDs")

    weights: list[torch.Tensor] = []
    for owner in owners:
        scene = owner.scene
        source_weights = source_weights_by_owner[scene.id]
        expected_shape = (scene.num_gaussians(),)
        if not isinstance(source_weights, torch.Tensor):
            raise TypeError(f"source_weights_by_owner[{scene.id!r}] must be a torch.Tensor")
        if source_weights.shape != expected_shape:
            raise ValueError(f"source_weights_by_owner[{scene.id!r}] must have shape {expected_shape}")
        if source_weights.layout != torch.strided:
            raise TypeError(f"source_weights_by_owner[{scene.id!r}] must be a dense strided tensor")
        if source_weights.device != scene.splats["means"].device:
            raise ValueError(f"source_weights_by_owner[{scene.id!r}] is on the wrong device")
        source_weights = source_weights.detach().to(dtype=torch.float32).reshape(-1)
        if not bool(torch.isfinite(source_weights).all().item()):
            raise ValueError(f"source_weights_by_owner[{scene.id!r}] must contain only finite values")
        if bool((source_weights < 0.0).any().item()):
            raise ValueError(f"source_weights_by_owner[{scene.id!r}] must be nonnegative")
        weights.append(source_weights)
    return torch.cat(weights)


def _sample_weighted_indices(
    source_weights: torch.Tensor,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    candidate_count = source_weights.numel()
    if candidate_count <= _MAX_MULTINOMIAL_CANDIDATES:
        return torch.multinomial(source_weights, count, replacement=True, generator=generator)

    # torch.multinomial has a 2**24-category limit. A float64 CDF keeps
    # Keep the TamingGS-inspired proxy usable at larger research budgets without another row-sized buffer.
    cdf = torch.cumsum(source_weights.to(torch.float64), dim=0)
    draws = torch.rand(count, dtype=torch.float64, device=source_weights.device, generator=generator)
    return torch.searchsorted(cdf, draws * cdf[-1], right=True).clamp_(max=candidate_count - 1)


def _build_scored_plan(
    owners: tuple[MCMCOwner, ...],
    *,
    operation: MCMCOperation,
    keep: torch.Tensor,
    count: int,
    source_weights: torch.Tensor,
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
) -> MCMCRowPlan | None:
    if not bool(torch.any(source_weights > 0.0).item()):
        return None
    sampled_indices = _sample_weighted_indices(source_weights, count, generator)
    opacity_logits = torch.cat([owner.scene.splats["opacities"].detach().reshape(-1) for owner in owners])
    log_scales = torch.cat([owner.scene.splats["scales"].detach() for owner in owners])
    opacities = torch.sigmoid(opacity_logits)
    scales = torch.exp(log_scales).clamp_min_(torch.finfo(log_scales.dtype).tiny)
    occurrence_counts = torch.bincount(sampled_indices)[sampled_indices]
    ratios = (occurrence_counts + 1).clamp_(max=binoms.shape[0]).to(torch.int32)
    revised_opacities, revised_scales = compute_relocation(
        opacities[sampled_indices],
        scales[sampled_indices],
        ratios,
        binoms,
        min_opacity,
    )
    return MCMCRowPlan(
        operation=operation,
        keep=keep,
        source_indices=sampled_indices,
        revised_opacities=revised_opacities,
        revised_scales=revised_scales,
        storage_min_opacity=float(min_opacity),
    )


@torch.no_grad()
def _plan_scored_addition(
    owners: tuple[MCMCOwner, ...],
    *,
    count: int,
    source_weights_by_owner: Mapping[str, torch.Tensor],
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
) -> MCMCRowPlan | None:
    """Build an MCMC addition plan sampled by NRE's TamingGS-inspired proxy score."""
    if type(count) is not int:
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count == 0:
        return None

    source_weights = _validate_source_weights(owners, source_weights_by_owner)
    candidate_count = source_weights.numel()
    return _build_scored_plan(
        owners,
        operation=MCMCOperation.ADDITION,
        keep=torch.ones(candidate_count, dtype=torch.bool, device=source_weights.device),
        count=count,
        source_weights=source_weights,
        binoms=binoms,
        min_opacity=min_opacity,
        generator=generator,
    )


@torch.no_grad()
def _plan_scored_relocation(
    owners: tuple[MCMCOwner, ...],
    *,
    dead_by_owner: Mapping[str, torch.Tensor],
    source_eligible_by_owner: Mapping[str, torch.Tensor],
    source_weights_by_owner: Mapping[str, torch.Tensor],
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
) -> MCMCRowPlan | None:
    """Build a relocation plan whose replacement donors use TamingGS-inspired proxy scores."""
    expected_ids = {owner.scene.id for owner in owners}
    if set(dead_by_owner) != expected_ids or set(source_eligible_by_owner) != expected_ids:
        raise ValueError("relocation mask keys must match selected owner scene IDs")

    dead_masks: list[torch.Tensor] = []
    eligible_masks: list[torch.Tensor] = []
    for owner in owners:
        count = owner.scene.num_gaussians()
        device = owner.scene.splats["means"].device
        for name, masks, output in (
            ("dead_by_owner", dead_by_owner, dead_masks),
            ("source_eligible_by_owner", source_eligible_by_owner, eligible_masks),
        ):
            mask = masks[owner.scene.id]
            if not isinstance(mask, torch.Tensor):
                raise TypeError(f"{name}[{owner.scene.id!r}] must be a torch.Tensor")
            if mask.layout != torch.strided:
                raise TypeError(f"{name}[{owner.scene.id!r}] must be a dense strided tensor")
            if mask.shape != (count,) or mask.dtype != torch.bool or mask.device != device:
                raise ValueError(f"{name}[{owner.scene.id!r}] must be bool ({count},) on {device}")
            output.append(mask)

    dead = torch.cat(dead_masks)
    dead_count = int(dead.sum().item())
    if dead_count == 0:
        return None
    source_weights = _validate_source_weights(owners, source_weights_by_owner)
    source_weights = source_weights * (torch.cat(eligible_masks) & ~dead)
    return _build_scored_plan(
        owners,
        operation=MCMCOperation.RELOCATION,
        keep=~dead,
        count=dead_count,
        source_weights=source_weights,
        binoms=binoms,
        min_opacity=min_opacity,
        generator=generator,
    )


@torch.no_grad()
def _relocate_gaussians_impl(
    selected: SelectedGaussianNodes,
    *,
    dead_by_owner: Mapping[str, torch.Tensor],
    source_eligible_by_owner: Mapping[str, torch.Tensor],
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
    invisible_steps: torch.nn.ParameterDict | None,
    source_weights_by_owner: Mapping[str, torch.Tensor] | None = None,
    reindex_values_by_owner: Mapping[str, torch.Tensor] | None = None,
    on_applied: Callable[[MCMCRowPlan], None] | None = None,
) -> tuple[bool, dict[str, torch.Tensor] | None]:
    """Plan, apply, and publish one stateless multi-owner relocation."""
    owners, snapshots = _build_owners(selected, invisible_steps)
    reindex_values = (
        None if reindex_values_by_owner is None else _validate_reindex_values(owners, reindex_values_by_owner)
    )
    if source_weights_by_owner is None:
        plan = plan_relocation(
            owners,
            MCMCRelocationInput(
                dead_by_owner=dead_by_owner,
                source_eligible_by_owner=source_eligible_by_owner,
                binoms=binoms,
                min_opacity=min_opacity,
                generator=generator,
            ),
        )
    else:
        plan = _plan_scored_relocation(
            owners,
            dead_by_owner=dead_by_owner,
            source_eligible_by_owner=source_eligible_by_owner,
            source_weights_by_owner=source_weights_by_owner,
            binoms=binoms,
            min_opacity=min_opacity,
            generator=generator,
        )
    if plan is None:
        return False, reindex_values
    owner_updates = _apply_and_publish(selected, owners, snapshots, plan, invisible_steps)
    if reindex_values is not None:
        reindex_values = _reindex_values(reindex_values, owner_updates)
    if on_applied is not None:
        on_applied(plan)
    return True, reindex_values


@torch.no_grad()
def relocate_gaussians(
    selected: SelectedGaussianNodes,
    *,
    dead_by_owner: Mapping[str, torch.Tensor],
    source_eligible_by_owner: Mapping[str, torch.Tensor],
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
    invisible_steps: torch.nn.ParameterDict | None,
    source_weights_by_owner: Mapping[str, torch.Tensor] | None = None,
    on_applied: Callable[[MCMCRowPlan], None] | None = None,
) -> bool:
    """Plan, apply, and publish one stateless multi-owner relocation.

    ``source_weights_by_owner`` (None by default) samples the replacement donors by NRE's TamingGS-inspired proxy
    score instead of gsplat's opacity-proportional planner.
    ``on_applied`` (off by default) is handed the applied plan once it is published, so per-row state held outside the
    layers can follow the plan's keep mask; it is not called when there is no plan.
    """
    changed, _ = _relocate_gaussians_impl(
        selected,
        dead_by_owner=dead_by_owner,
        source_eligible_by_owner=source_eligible_by_owner,
        binoms=binoms,
        min_opacity=min_opacity,
        generator=generator,
        invisible_steps=invisible_steps,
        source_weights_by_owner=source_weights_by_owner,
        on_applied=on_applied,
    )
    return changed


@torch.no_grad()
def relocate_gaussians_and_reindex(
    selected: SelectedGaussianNodes,
    *,
    dead_by_owner: Mapping[str, torch.Tensor],
    source_eligible_by_owner: Mapping[str, torch.Tensor],
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
    invisible_steps: torch.nn.ParameterDict | None,
    source_weights_by_owner: Mapping[str, torch.Tensor],
    reindex_values_by_owner: Mapping[str, torch.Tensor],
    on_applied: Callable[[MCMCRowPlan], None] | None = None,
) -> tuple[bool, dict[str, torch.Tensor]]:
    """Relocate and reindex caller sidecars through gsplat's published row maps.

    ``on_applied`` as in :func:`relocate_gaussians`.
    """
    changed, reindexed = _relocate_gaussians_impl(
        selected,
        dead_by_owner=dead_by_owner,
        source_eligible_by_owner=source_eligible_by_owner,
        binoms=binoms,
        min_opacity=min_opacity,
        generator=generator,
        invisible_steps=invisible_steps,
        source_weights_by_owner=source_weights_by_owner,
        reindex_values_by_owner=reindex_values_by_owner,
        on_applied=on_applied,
    )
    assert reindexed is not None
    return changed, reindexed


@torch.no_grad()
def relocate_gaussians_grouped(
    selected: SelectedGaussianNodes,
    *,
    groups: list[tuple[torch.Tensor, torch.Tensor]],
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
    invisible_steps: torch.nn.ParameterDict | None,
    on_applied: Callable[[MCMCRowPlan], None] | None = None,
) -> int:
    """Sample each donor group independently, then publish one owner update.

    ``on_applied`` (off by default) is handed the combined plan once it is published, as in ``relocate_gaussians``.
    """
    owners, snapshots = _build_owners(selected, invisible_steps)
    if len(owners) != 1:
        raise ValueError("grouped relocation requires exactly one MCMC owner")

    scene = owners[0].scene
    count = scene.num_gaussians()
    device = scene.splats["means"].device
    layer_id = scene.id
    combined_dead_mask = torch.zeros(count, dtype=torch.bool, device=device)
    plans: list[MCMCRowPlan] = []
    recycled_rows: list[torch.Tensor] = []
    for dead_mask, candidate_indices in groups:
        if not isinstance(dead_mask, torch.Tensor):
            raise TypeError("group dead_mask must be a torch.Tensor")
        if dead_mask.shape != (count,) or dead_mask.dtype != torch.bool or dead_mask.device != device:
            raise ValueError(f"group dead_mask must be bool ({count},) on {device}")
        if not isinstance(candidate_indices, torch.Tensor):
            raise TypeError("group candidate_indices must be a torch.Tensor")
        if candidate_indices.ndim != 1 or candidate_indices.dtype != torch.int64 or candidate_indices.device != device:
            raise ValueError(f"group candidate_indices must be int64 [C] on {device}")
        if bool((combined_dead_mask & dead_mask).any().item()):
            raise ValueError("group dead masks must not overlap")
        if not bool(dead_mask.any().item()) or candidate_indices.numel() == 0:
            continue
        if bool(dead_mask[candidate_indices].any().item()):
            raise ValueError("group candidates must identify retained rows")

        source_eligible = torch.zeros(count, dtype=torch.bool, device=device)
        source_eligible[candidate_indices] = True
        plan = plan_relocation(
            owners,
            MCMCRelocationInput(
                dead_by_owner={layer_id: dead_mask},
                source_eligible_by_owner={layer_id: source_eligible},
                binoms=binoms,
                min_opacity=min_opacity,
                generator=generator,
            ),
        )
        if plan is None:
            continue
        combined_dead_mask |= dead_mask
        plans.append(plan)
        recycled_rows.append(torch.where(dead_mask)[0])

    if not plans:
        return 0

    combined_plan = MCMCRowPlan(
        operation=plans[0].operation,
        keep=~combined_dead_mask,
        source_indices=torch.cat([plan.source_indices for plan in plans]),
        revised_opacities=torch.cat([plan.revised_opacities for plan in plans]),
        revised_scales=torch.cat([plan.revised_scales for plan in plans]),
        storage_min_opacity=plans[0].storage_min_opacity,
    )
    _apply_and_publish(
        selected,
        owners,
        snapshots,
        combined_plan,
        invisible_steps,
        recycled_rows_by_owner={layer_id: torch.cat(recycled_rows)},
    )
    if on_applied is not None:
        on_applied(combined_plan)
    return int(combined_dead_mask.sum().item())


@torch.no_grad()
def add_gaussians(
    selected: SelectedGaussianNodes,
    *,
    count: int,
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
    invisible_steps: torch.nn.ParameterDict | None,
    source_weights_by_owner: Mapping[str, torch.Tensor] | None = None,
) -> MCMCRowPlan | None:
    """Plan, apply, and publish one stateless multi-owner addition.

    ``source_weights_by_owner=None`` deliberately uses gsplat's original
    opacity-proportional path. Supplying weights enables NRE's opt-in TamingGS-inspired proxy
    parent score while preserving gsplat's row-plan application contract.

    Returns the applied plan, or None when there was nothing to add. The plan's ``source_indices`` are the parents of
    the appended rows, as positions in the pooled row order of ``selected.layer_ids``.
    """
    owners, snapshots = _build_owners(selected, invisible_steps)
    if source_weights_by_owner is None:
        plan = plan_addition(
            owners,
            MCMCAdditionInput(
                count=count,
                binoms=binoms,
                min_opacity=min_opacity,
                generator=generator,
            ),
        )
    else:
        plan = _plan_scored_addition(
            owners,
            count=count,
            source_weights_by_owner=source_weights_by_owner,
            binoms=binoms,
            min_opacity=min_opacity,
            generator=generator,
        )
    if plan is None:
        return None
    _apply_and_publish(selected, owners, snapshots, plan, invisible_steps)
    return plan


def pooled_sampling_inputs(owners: tuple[MCMCOwner, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """The activated opacities ``(P,)`` and scales ``(P, 3)`` gsplat's addition planner samples from.

    This copies gsplat's private preparation exactly: the owners' opacity logits and log scales concatenated in owner
    order, then the sigmoid of the logits and the exponential of the log scales clamped below at the dtype's ``tiny``.
    ``mcmc_donor_eligibility_test`` checks that a candidate set holding every row reproduces gsplat's own addition
    (with a stand-in sampler on both sides).
    """
    opacity_logits = torch.cat([owner.scene.splats["opacities"].detach().reshape(-1) for owner in owners])
    log_scales = torch.cat([owner.scene.splats["scales"].detach() for owner in owners])
    activated_scales = torch.exp(log_scales)
    activated_scales.clamp_min_(torch.finfo(activated_scales.dtype).tiny)
    return torch.sigmoid(opacity_logits), activated_scales


@torch.no_grad()
def build_candidate_addition_plan(
    opacities: torch.Tensor,
    scales: torch.Tensor,
    *,
    candidates: torch.Tensor,
    count: int,
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator | None,
) -> MCMCRowPlan | None:
    """Draw ``count`` parents from the pooled rows ``candidates`` marks with gsplat's own sampler (opacity-weighted,
    with replacement) and build one addition plan (every row kept). One draw holds every occurrence, so each parent's
    revised opacity and scale come from its whole count.

    Returns None when nothing can be drawn anywhere (count 0 or no opacity in the pool), as gsplat's planner does.
    Refuses a candidate set without opacity while the pool has some: the caller keeps the donor pool non-empty.
    """
    pool_rows = int(opacities.shape[0])
    if candidates.shape != (pool_rows,) or candidates.dtype != torch.bool or candidates.device != opacities.device:
        raise ValueError(f"candidates must be a bool ({pool_rows},) tensor on {opacities.device}")
    if count == 0 or not bool(opacities.any().item()):
        return None
    candidate_indices = torch.where(candidates)[0]
    if candidate_indices.numel() == 0 or not bool(opacities[candidate_indices].any().item()):
        raise RuntimeError(
            f"candidate addition: {candidate_indices.numel()} candidate parents of {pool_rows} rows and none with "
            "opacity; the donor pool must never be empty"
        )
    drawn = sample_mcmc_relocation(
        opacities=opacities,
        scales=scales,
        num_samples=count,
        binoms=binoms,
        candidate_indices=candidate_indices,
        min_opacity=min_opacity,
        generator=generator,
    )
    if drawn.sampled_indices.numel() != count:
        raise RuntimeError(f"candidate addition: the sampler returned {drawn.sampled_indices.numel()} of {count} draws")
    return MCMCRowPlan(
        operation=MCMCOperation.ADDITION,
        keep=torch.ones(pool_rows, dtype=torch.bool, device=opacities.device),
        source_indices=drawn.sampled_indices,
        revised_opacities=drawn.revised_opacities,
        revised_scales=drawn.revised_scales,
        storage_min_opacity=float(min_opacity),
    )


@torch.no_grad()
def add_gaussians_from_candidates(
    selected: SelectedGaussianNodes,
    *,
    count: int,
    candidates: torch.Tensor,
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
    invisible_steps: torch.nn.ParameterDict | None,
) -> MCMCRowPlan | None:
    """:func:`add_gaussians` with the parents drawn only from the pooled rows ``candidates`` marks (over the rows of
    ``selected.layer_ids`` in that order). Returns the applied plan, or None when nothing was added."""
    owners, snapshots = _build_owners(selected, invisible_steps)
    expected_rows = sum(selected.layer_num_gaussians[layer_id] for layer_id in selected.layer_ids)
    opacities, scales = pooled_sampling_inputs(owners)
    if int(opacities.shape[0]) != expected_rows:
        raise RuntimeError(
            f"candidate addition: the pooled owners hold {int(opacities.shape[0])} rows, the selected layers "
            f"{expected_rows}"
        )
    if candidates.shape != (expected_rows,):
        raise ValueError(f"candidates cover {tuple(candidates.shape)} rows, the selected layers {expected_rows}")
    plan = build_candidate_addition_plan(
        opacities,
        scales,
        candidates=candidates.to(device=opacities.device),
        count=count,
        binoms=binoms,
        min_opacity=min_opacity,
        generator=generator,
    )
    if plan is None:
        return None
    _apply_and_publish(selected, owners, snapshots, plan, invisible_steps)
    return plan
