# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cuboid-local donors and growth, with one native layer-wide row publication."""

import torch

from gsplat.strategy import MCMCOperation
from gsplat.strategy.grouped_mcmc import growth_allocations as growth_allocations
from gsplat.strategy.grouped_mcmc import plan_grouped_topology as _batched_topology_plan

from nurec.models.gaussians.construction_barriers_model import ConstructionBarriersGaussianModel
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    _apply_and_publish,
    _build_owners,
    mcmc_dead_mask,
)
from nurec.models.gaussians.strategies.selected_gaussian_nodes import SelectedGaussianNodes


@torch.no_grad()
def cuboid_topology(
    selected: SelectedGaussianNodes,
    *,
    operation: MCMCOperation,
    cap: int,
    binoms: torch.Tensor,
    min_opacity: float,
    generator: torch.Generator,
    invisible_steps: torch.nn.ParameterDict | None,
    max_invisible_steps: int | None = None,
) -> int:
    """Relocate or grow within each cuboid, then publish one layer-wide row plan.

    The caller must enforce the strategy's single-GPU contract. Donors never
    cross track boundaries; row identities, optimizer moments and visibility
    counters follow the same native publication. Cuboids without a live donor
    retain their rows unchanged, without relocation or growth. Return the
    number of donor rows sampled, or zero when every group is a no-op.
    """
    owners, snapshots = _build_owners(selected, invisible_steps)
    if len(owners) != 1:
        raise ValueError("Cuboid-local topology requires one independent layer owner")
    scene = owners[0].scene
    model = selected.gaussians_nodes[scene.id]
    if not isinstance(model, ConstructionBarriersGaussianModel):
        raise TypeError("Cuboid-local topology requires a construction-barrier layer")
    ids = getattr(model, "barrier_object_id", None)
    count = scene.num_gaussians()
    if ids is None or ids.shape != (count,) or ids.dtype != torch.int64 or not ids.is_cuda:
        raise ValueError("Cuboid-local MCMC requires row-aligned CUDA int64 barrier_object_id")
    if ids.device != scene.splats["means"].device:
        raise ValueError("Cuboid identities and parameters must share a device")
    if count == 0:
        return 0
    order = torch.argsort(ids, stable=True)
    group_ids, sizes = torch.unique_consecutive(ids[order], return_counts=True)
    counts = sizes.tolist()
    expected = sorted(row["track_id"] for row in model._cuboid_records)
    if group_ids.tolist() != expected:
        raise RuntimeError("A source cuboid identity disappeared before grouped topology")
    opacities = torch.sigmoid(scene.splats["opacities"].view(-1))
    scales = torch.exp(scene.splats["scales"]).clamp_min_(torch.finfo(torch.float32).tiny)
    visibility = None if invisible_steps is None or max_invisible_steps is None else invisible_steps[scene.id].view(-1)
    dead = mcmc_dead_mask(opacities, visibility, min_opacity=min_opacity, max_invisible_steps=max_invisible_steps)
    if operation not in (MCMCOperation.RELOCATION, MCMCOperation.ADDITION):
        raise ValueError("Unsupported cuboid topology operation")
    plan = _batched_topology_plan(
        order,
        counts,
        opacities,
        scales,
        dead,
        binoms=binoms,
        min_opacity=min_opacity,
        generator=generator,
        operation=operation,
        cap=cap,
    )
    if plan is None:
        return 0
    # Parameters, Adam state, track IDs and visibility all share one row map.
    _apply_and_publish(selected, owners, snapshots, plan, invisible_steps)
    return plan.source_indices.numel()
