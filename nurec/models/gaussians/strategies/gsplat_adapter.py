# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NRE tensor binding and completion for existing gsplat operations."""

from __future__ import annotations

import copy

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Literal, TypeVar

import torch

from gsplat.scene import Scene
from gsplat.scene.components.gaussian_scene import GaussianScene
from gsplat.strategy import (
    DensificationOwner,
    DensificationResult,
    MCMCStrategy,
    Strategy,
    check_model_support,
    check_refinement_support,
    densify,
    prune,
    refine_owners,
)
from torch import nn

from nurec.models.base import BaseModel
from nurec.models.gaussians.construction_barriers_model import ConstructionBarriersGaussianModel
from nurec.models.gaussians.gaussians_model import BaseGaussianModel


_Result = TypeVar("_Result")


_ALIASES = {
    "positions": "means",
    "rotations": "quats",
    "densities": "opacities",
    "gaussian_cuboid_ids": "track_ids",
    "barrier_object_id": "cuboid_ids",
}


class _LayerScene(Scene[object]):
    """Identify an NRE layer; row metadata is carried by the parameter bridge."""

    def put(self, name: str, component: object) -> None:
        raise NotImplementedError("NRE owns layer components")

    def get(self, component: str) -> object:
        raise KeyError(component)


def _bind_model(
    model: BaseGaussianModel,
    names: list[str] | None = None,
    row_parameters: Mapping[str, nn.Parameter] | None = None,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.optim.Optimizer]]:
    model.raise_if_publication_failed()
    params: dict[str, nn.Parameter] = {}
    optimizers: dict[str, torch.optim.Optimizer] = {}
    for entry in model.optimizers:
        optimizer = entry["optimizer"]
        for group in optimizer.param_groups:
            if "name" not in group:
                continue
            name = group["name"].split(".")[-1]
            if names is not None and name not in names:
                continue
            alias = _ALIASES.get(name, name)
            if len(group["params"]) != 1 or alias in params:
                raise ValueError("gsplat integration requires one unique parameter per named group")
            parameter = group["params"][0]
            params[alias] = parameter
            view = copy.copy(optimizer)
            view.param_groups = [dict(group, params=list(group["params"]))]
            view.state = copy.copy(optimizer.state)
            # Adapt only row-shaped state and Adam's step to the gsplat ops
            # layout. Other scalar/non-tensor bookkeeping stays untouched.
            view.state[parameter] = {
                key: value
                for key, value in optimizer.state.get(parameter, {}).items()
                if key == "step" or (isinstance(value, torch.Tensor) and value.ndim > 0)
            }
            optimizers[alias] = view
    for name, parameter in (row_parameters or {}).items():
        alias = _ALIASES.get(name, name)
        if alias not in params:
            # Native gsplat treats trainable leaves as optimizer-owned. Restore
            # the model's original flag when installing an unoptimized leaf.
            params[alias] = nn.Parameter(parameter.detach(), requires_grad=False)
    for name, buffer in model.get_additional_buffers().items():
        if names is None or name in names:
            alias = _ALIASES.get(name, name)
            if alias in params:
                raise ValueError(f"buffer duplicates optimizer parameter {name}")
            params[alias] = nn.Parameter(buffer, requires_grad=False)

    if names is None:
        missing = {"means", "quats", "scales", "opacities"} - params.keys()
        if missing:
            raise ValueError(f"gsplat bridge requires named geometry parameters or row buffers: {sorted(missing)}")
    count = model.get_num_gaussians()
    if any(parameter.ndim == 0 or parameter.shape[0] != count for parameter in params.values()):
        raise ValueError("gsplat integration requires Gaussian-row-aligned parameters and buffers")

    for optimizer in optimizers.values():
        for key, value in optimizer.state[optimizer.param_groups[0]["params"][0]].items():
            if key != "step" and value.shape[0] != count:
                raise ValueError("gsplat optimizer state must be Gaussian-row-aligned")
    return params, optimizers


def _install_updates(
    model: BaseGaussianModel,
    params: dict[str, nn.Parameter],
    optimizers: dict[str, torch.optim.Optimizer],
    originals: dict[str, nn.Parameter],
    install: Callable[..., None],
    names: list[str] | None = None,
    publish_history: Callable[[], None] | None = None,
    unoptimized_parameters: Mapping[str, nn.Parameter] | None = None,
) -> None:
    def update_param(name: str, old: torch.Tensor) -> torch.Tensor:
        replacement = params[_ALIASES.get(name, name)]
        replacement.requires_grad_(old.requires_grad)
        return replacement if isinstance(old, nn.Parameter) else replacement.detach()

    def update_state(name: str, key: str, old: torch.Tensor) -> torch.Tensor:
        alias = _ALIASES.get(name, name)
        return optimizers[alias].state[params[alias]][key]

    try:
        if any(params[name] is not old for name, old in originals.items()):
            install(model, update_param, update_state, names=names)
            for name, old in (unoptimized_parameters or {}).items():
                replacement = update_param(name, old)
                if BaseModel.is_sharded(old):
                    BaseModel.mark_as_sharded(replacement)
                setattr(model, name, replacement)
            model._reinstall_grad_hooks()
            scene_id = getattr(model, "_mcmc_scene_id", None)
            if scene_id is not None:
                model.refresh_mcmc_scene(scene_id)
        if publish_history is not None:
            publish_history()
    except Exception:
        # Reuse the model guard already checked by composite checkpoints.
        model.mark_publication_failed()
        raise


def run_operation(
    model: BaseGaussianModel,
    operation: Callable[[dict[str, nn.Parameter], dict[str, torch.optim.Optimizer]], _Result],
    install: Callable[..., None],
    names: list[str] | None = None,
    *,
    publish_history: Callable[[], None] | None = None,
    guard_execution: bool = True,
) -> _Result:
    """Bind NRE fields to optimizer views and install completed gsplat updates.

    Reuses the existing Default bridge. The common interface guards execution
    because native MCMC can modify live tensors before returning. The existing
    Default caller keeps its staging-only failure behavior until cutover.
    Preflight rejection happens before this guard; neither path rolls back a
    partially executed mutation.
    """
    params, optimizers = _bind_model(model, names)
    originals = dict(params)
    try:
        result = operation(params, optimizers)
    except Exception:
        if guard_execution:
            model.mark_publication_failed()
        raise

    _install_updates(model, params, optimizers, originals, install, names, publish_history)
    return result


@torch.no_grad()
def run_densification(
    strategy: Strategy,
    model: BaseGaussianModel,
    install: Callable[..., None],
    state: dict[str, Any],
    step: int,
    *,
    model_storage: str,
    operation: Literal["densify", "prune"] = "densify",
    scene: Scene | None = None,
    generator: torch.Generator | None = None,
    reset_history: bool = False,
    publish_history: Callable[[], None] | None = None,
) -> DensificationResult | int:
    """Invoke Default or MCMC through the same binding/completion boundary.

    The caller declares storage and supplies strategy history. Unsupported
    storage is rejected before binding or mutation. No scheduling or algorithm
    selection happens in this adapter. The existing trainer remains unchanged
    until the opt-in integration and its required features are ready.
    """
    if isinstance(model, ConstructionBarriersGaussianModel):
        raise NotImplementedError("construction-barrier models require the grouped owner entry")
    check_model_support(
        strategy,
        model_storage=model_storage,
        operation=operation,
        scene=scene,
        generator=generator,
        reset_history=reset_history,
    )
    if model.config.density_activation != "sigmoid" or model.config.scale_activation != "exp":
        raise ValueError("gsplat integration requires sigmoid density and exponential scale activation")

    def execute(
        params: dict[str, nn.Parameter], optimizers: dict[str, torch.optim.Optimizer]
    ) -> DensificationResult | int:
        if operation == "prune":
            return prune(
                strategy,
                params,
                optimizers,
                state,
                step,
                scene=scene,
                reset_history=reset_history,
                model_storage=model_storage,
            )
        return densify(
            strategy,
            params,
            optimizers,
            state,
            step,
            scene=scene,
            generator=generator,
            reset_history=reset_history,
            model_storage=model_storage,
        )

    return run_operation(model, execute, install, publish_history=publish_history)


def bind_history(
    state: dict[str, Any],
    histories: Mapping[str, nn.ParameterDict],
    layer_id: str,
    *,
    stage: bool = False,
) -> dict[str, Any]:
    """Rebind gsplat state to NRE's checkpointed row buffers on every call.

    The registered NRE buffers remain the checkpoint authority. Derived state
    such as binomial coefficients and scene scale is supplied by the caller.
    A fresh binding avoids stale views after checkpoint loading or row edits.
    """
    for key, buffers in histories.items():
        value = buffers[layer_id]
        if not isinstance(value, nn.UninitializedParameter):
            state[key] = value.reshape(-1).clone() if stage else value.reshape(-1)
    return state


def publish_history(
    state: dict[str, Any],
    histories: Mapping[str, nn.ParameterDict],
    layer_id: str,
    *,
    column: bool = False,
) -> None:
    """Install remapped history without changing NRE's checkpoint names/layout."""
    for key, buffers in histories.items():
        value = state[key]
        if value is not None:
            replacement = nn.Parameter(value.reshape(-1, 1) if column else value.reshape(-1), requires_grad=False)
            if BaseModel.is_sharded(buffers[layer_id]):
                BaseModel.mark_as_sharded(replacement)
            buffers[layer_id] = replacement


@torch.no_grad()
def run_densification_owners(
    strategy: Strategy,
    models: Mapping[str, BaseGaussianModel],
    install: Callable[..., None],
    states: Mapping[str, dict[str, Any]],
    step: int,
    *,
    model_storage: Mapping[str, str],
    operation: str = "densify",
    generator: torch.Generator | None = None,
    reset_history: bool = False,
    publish_history: Callable[[str], None] | None = None,
) -> DensificationResult:
    """Bind multiple NRE models to the same gsplat strategy entry and completion.

    Selection and population budgets belong to gsplat. The caller supplies
    checkpoint-backed states and schedules each requested operation. All
    bindings are checked before execution; any subsequent execution or install
    failure makes every participating model unsafe to continue training.
    """
    if not models:
        raise ValueError("at least one model is required")
    if set(models) != set(states) or set(models) != set(model_storage):
        raise ValueError("models, states and storage declarations must have matching IDs")
    temporal_storage = {}
    cuboid_ids = {}
    for name, model in models.items():
        grouped = isinstance(model, ConstructionBarriersGaussianModel)
        if grouped:
            if not isinstance(strategy, MCMCStrategy) or name not in strategy.grouped_cuboid_layer_ids:
                raise NotImplementedError("construction-barrier models require grouped MCMC")
            if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
                raise NotImplementedError("construction-barrier grouped MCMC requires single-rank execution")
        elif isinstance(strategy, MCMCStrategy) and name in strategy.grouped_cuboid_layer_ids:
            raise ValueError("grouped MCMC requires a construction-barrier model")
        cuboid_ids[name] = (
            tuple(sorted(row["track_id"] for row in model._cuboid_records))
            if isinstance(model, ConstructionBarriersGaussianModel)
            else None
        )
        table = getattr(model, "deformation_table", None)
        actual_storage = "compressed_temporal" if table is not None else "row_aligned"
        check_refinement_support(
            strategy,
            model_storage=model_storage[name],
            scene=_LayerScene(name),
            operation=operation,
            generator=generator,
            reset_history=reset_history,
        )
        if model_storage[name] != actual_storage:
            raise ValueError("storage declaration does not match the NRE model")
        if model.config.density_activation != "sigmoid" or model.config.scale_activation != "exp":
            raise ValueError("gsplat integration requires sigmoid density and exponential scale activation")
        temporal_storage[name] = None if table is None else table.bind_mcmc_storage(model.deformation_optimizers)
    # Model declarations distinguish Gaussian rows from per-track parameters,
    # even when their leading dimensions happen to match.
    row_parameters = {name: model.get_mcmc_row_parameters() for name, model in models.items()}
    if any(parameters is None for parameters in row_parameters.values()):
        raise ValueError("gsplat integration requires materialized Gaussian row parameters")
    row_names = {
        name: list(parameters | models[name].get_additional_buffers())
        for name, parameters in row_parameters.items()
        if parameters is not None
    }
    bindings = {name: _bind_model(model, row_names[name], row_parameters[name]) for name, model in models.items()}
    unoptimized = {
        name: {key: value for key, value in parameters.items() if _ALIASES.get(key, key) not in bindings[name][1]}
        for name, parameters in row_parameters.items()
        if parameters is not None
    }
    originals = {name: dict(params) for name, (params, _) in bindings.items()}
    owners = [
        DensificationOwner(
            GaussianScene.from_splats(
                nn.ParameterDict(
                    {
                        key: value
                        for key, value in params.items()
                        if key in optimizers or key in {"means", "quats", "scales", "opacities"}
                    }
                ),
                id=name,
                signal={
                    key: value
                    for key, value in params.items()
                    if key not in optimizers and key not in {"means", "quats", "scales", "opacities"}
                },
            ),
            optimizers,
            states[name],
            temporal_storage=temporal_storage[name],
            cuboid_ids=cuboid_ids[name],
        )
        for name, (params, optimizers) in bindings.items()
    ]
    try:
        result = refine_owners(
            strategy,
            owners,
            step,
            model_storage=model_storage,
            operation=operation,
            generator=generator,
            reset_history=reset_history,
        )
        for owner in owners:
            name = owner.scene.id
            params, optimizers = bindings[name]
            if any(value is not originals[name][key] for key, value in owner.scene.splats.items()):
                params.clear()
                params.update(owner.scene.splats)
                params.update(
                    {key: nn.Parameter(value, requires_grad=False) for key, value in owner.scene.signal.items()}
                )
            _install_updates(
                models[name],
                params,
                optimizers,
                originals[name],
                install,
                names=row_names[name],
                unoptimized_parameters=unoptimized[name],
                publish_history=None if publish_history is None else partial(publish_history, name),
            )
        return result
    except Exception:
        for model in models.values():
            model.mark_publication_failed()
        raise
