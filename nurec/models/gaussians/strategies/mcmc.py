# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import logging
import math
import struct
import time

from abc import abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from gsplat.strategy import MCMCRowPlan
from gsplat.strategy.ops import bounded_scale_preactivation, clamp_position_offset, cuboid_scale_limits
from torch import nn
from tqdm import tqdm

from nurec.config.model import (
    OFF_RECIPE_CALIB,
    OFF_RECIPE_CULL_LEAVES,
    BaseMCMCStrategyConfig,
    MCMCStrategyConfig,
    TamingGSMCMCStrategyConfig,
)
from nurec.models.base import BaseModel
from nurec.models.gaussians.construction_barriers_model import ConstructionBarriersGaussianModel
from nurec.models.gaussians.gaussians_model import BaseGaussianModel, RigidGaussianModel
from nurec.models.gaussians.strategies.base import BaseGaussianStrategy
from nurec.models.gaussians.strategies.gsplat_adapter import bind_history, publish_history
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    add_gaussians as gsplat_add_gaussians,
)
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    add_gaussians_from_candidates as gsplat_add_gaussians_from_candidates,
)
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    mcmc_dead_mask,
    perturb_positions,
    perturb_positions_layers,
    require_mcmc_capabilities,
    update_invisible_steps_segmented,
)
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    relocate_gaussians as gsplat_relocate_gaussians,
)
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    relocate_gaussians_and_reindex as gsplat_relocate_gaussians_and_reindex,
)
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import (
    relocate_gaussians_grouped as gsplat_relocate_gaussians_grouped,
)
from nurec.models.gaussians.strategies.selected_gaussian_nodes import SelectedGaussianNodes
from nurec.models.gaussians.strategies.warmup_cull import WarmupCull, WarmupCullSettings
from nurec.models.nn_extensions import TypedModuleDict
from nurec.utils.batch import DataAndRenderingBatch
from nurec.utils.cuda_rng import get_cuda_generator
from nurec.utils.profiling import ScopedTimer
from nurec.utils.torch_compile import TorchCompile
from nurec.utils.trainer import TrainerConfig, adjust_gaussian_count_for_world_size, adjust_step_for_world_size


log = logging.getLogger(__name__)

# The strategy buffer that records, in checkpoints, the global step the warm-up cull ran at (-1 before it). Registered
# only when model.strategy.warmup_cull is enabled, so the state dict of every other run is unchanged.
WARMUP_CULL_MARKER = "warmup_cull_culled_step"


def _require_cuda(tensor: torch.Tensor, operation: str) -> None:
    """Refuse a pool whose rows are not on a CUDA device: gsplat's samplers run there only."""
    if not tensor.is_cuda:
        raise RuntimeError(f"MCMC {operation} requires CUDA tensors")


@dataclass(frozen=True)
class MCMCAdditionEvent:
    """One applied addition, as the strategy tells its addition listeners (``add_row_addition_listener``).

    The pool is the rows of ``layer_ids`` concatenated in that order, ``rows_before[layer_id]`` rows each; every pooled
    row is kept in place and each layer's appended rows follow its old rows, one per parent of that layer in
    ``parent_indices`` order.
    """

    step: int | None  # the strategy's topology step the addition ran at
    layer_ids: tuple[str, ...]  # the pooled (addition-eligible) layers, in pool order
    rows_before: dict[str, int]  # each pooled layer's row count before the addition
    parent_indices: torch.Tensor  # (K,) int64 pool positions of the appended rows' parents (a device tensor)


@dataclass(frozen=True)
class MCMCRowRelocation:
    """One applied relocation plan (or warm-up cull), as the strategy tells its relocation listeners
    (``add_row_relocation_listener``).

    ``keep_by_layer`` holds, for every layer the plan covered, a bool mask over the layer's rows before the plan (a
    device tensor). The layer's rows after it are its kept rows in their old order followed by the rows the plan
    appended to it (fresh copies of live rows). A row whose mask is False is gone, and no later row continues it.

    ``appended_sources_by_layer`` holds, for the same layers, the int64 row indices (in the layer's rows before the
    plan) of the live rows copied into the layer's appended slots, in appended order: gsplat appends each copy to the
    layer its source row belongs to, so a layer's appended rows are exactly the plan's sources that lie in it.
    """

    step: int | None  # the strategy's topology step the relocation ran at
    keep_by_layer: dict[str, torch.Tensor]
    appended_sources_by_layer: dict[str, torch.Tensor]


_TAMINGGS_VISIBILITY_COUNTER_CAP = 2**30


_TopologyMutation = tuple[
    BaseMCMCStrategyConfig.MCMCRelocationConfig | BaseMCMCStrategyConfig.MCMCAdditionConfig,
    Callable[..., object],
]


def _normalize_taminggs_components(components: torch.Tensor, denominators: torch.Tensor, clip: float) -> torch.Tensor:
    return torch.nan_to_num(components / denominators, nan=0.0, posinf=clip, neginf=0.0).clamp(0.0, clip)


def _score_taminggs_components(
    components: torch.Tensor,
    denominators: torch.Tensor,
    coefficients: tuple[float, ...],
    clip: float,
    minimum: float,
) -> torch.Tensor:
    normalized = _normalize_taminggs_components(components, denominators, clip)
    score = torch.zeros(components.shape[0], device=components.device, dtype=components.dtype)
    for column, coefficient in enumerate(coefficients):
        score = score + coefficient * normalized[:, column]
    return score + minimum


_finish_taminggs_scores = TorchCompile.conditional(fullgraph=True, dynamic=True)(_score_taminggs_components)


def _mask_taminggs_addition(
    score: torch.Tensor, opacity: torch.Tensor, threshold: float, owner_sizes: tuple[int, ...]
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    masked = torch.where(opacity > threshold, score, 0.0)
    masses = []
    offset = 0
    for count in owner_sizes:
        masses.append(masked[offset : offset + count].sum())
        offset += count
    return masked, tuple(masses)


_mask_taminggs_addition_weights = TorchCompile.conditional(fullgraph=True, dynamic=True)(_mask_taminggs_addition)


@TorchCompile.conditional(fullgraph=True, dynamic=True)
def _finish_taminggs_addition_scores(
    components: torch.Tensor,
    denominators: torch.Tensor,
    coefficients: tuple[float, ...],
    clip: float,
    minimum: float,
    opacity: torch.Tensor,
    threshold: float,
    owner_sizes: tuple[int, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    score = _score_taminggs_components(components, denominators, coefficients, clip, minimum)
    return _mask_taminggs_addition(score, opacity, threshold, owner_sizes)


class _LazyParameterDict(nn.ParameterDict):
    """ParameterDict that omits unmaterialized checkpoint placeholders on save."""

    def _save_to_state_dict(self, destination: dict[str, Any], prefix: str, keep_vars: bool) -> None:
        # Module.state_dict() recursively calls this method on children. The
        # standard implementation detaches UninitializedParameter and raises.
        for name, parameter in self._parameters.items():
            if parameter is None or isinstance(parameter, nn.UninitializedParameter):
                continue
            destination[prefix + name] = parameter if keep_vars else parameter.detach()
        for name, buffer in self._buffers.items():
            if buffer is not None and name not in self._non_persistent_buffers_set:
                destination[prefix + name] = buffer if keep_vars else buffer.detach()

    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        for name, registered_parameter in self._parameters.items():
            saved = state_dict.get(prefix + name)
            if isinstance(registered_parameter, nn.UninitializedParameter) and isinstance(saved, torch.Tensor):
                registered_parameter.materialize(saved.shape, device=saved.device, dtype=saved.dtype)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class _RigidScaleGuardCache(nn.Module):
    """Derived rigid scale limits that follow strategy device transfers."""

    def __init__(self, max_rendered_scale_m: torch.Tensor) -> None:
        super().__init__()
        self.max_rendered_scale_m = nn.Buffer(max_rendered_scale_m, persistent=False)


class BaseMCMCStrategy(BaseGaussianStrategy):
    """Shared MCMC topology, visibility-state and perturbation mechanics."""

    config: BaseMCMCStrategyConfig
    # Row listeners: per-row state held outside the layers (the convergence tracker, the row lineage of the listener
    # tests) is told of every reorder, relocation plan and addition. None until one is added, so a run without
    # listeners builds no callback and no event.
    _row_permutations: int = 0
    _row_permutation_listeners: list[Callable[[dict[str, torch.Tensor]], None]] | None = None
    _row_relocation_listeners: list[Callable[[MCMCRowRelocation], None]] | None = None
    _row_addition_listeners: list[Callable[[MCMCAdditionEvent], None]] | None = None
    # Donor eligibility: live rows each relocation and addition pass leaves out of its donor pool (set by the training
    # system from the convergence tracker's donor gate), the minimum-pool share, and per layer the cumulative counters
    # [excluded, pool, skipped passes, passes]. None (the default) changes nothing.
    _source_ineligible_rows_provider: Callable[[str], torch.Tensor | None] | None = None
    _donor_min_pool_share: float = 0.25
    _donor_counts: dict[str, torch.Tensor] | None = None
    # The warm-up cull (config warmup_cull): None when off, so nothing is built and no hook runs; the first batch end
    # it saw (the resume check); and the provider of its ranking value per current row of a layer, installed by the
    # training system from the convergence tracker.
    _warmup_cull: WarmupCull | None = None
    _warmup_cull_first_batch_end: int | None = None
    _cull_signal_provider: Callable[[str], torch.Tensor | None] | None = None
    # Why the provider's source (the convergence tracker) restarted at a resume instead of restoring its checkpointed
    # state; None when it restored or started with the run. A resume inside the warm-up is refused only when it is set.
    _cull_signal_restart_reason: str | None = None
    # An enabled cull that stood down at construction (cull_step after the run's last step): nothing is built, the
    # layers train at their full size, and a loaded state's cull marker is dropped (there is no buffer to hold it).
    _warmup_cull_stood_down: bool = False
    # trainer.world_size, read at the first batch end: the cull slices the culled layers out of one rank's render, so
    # it trains in one process only. Validation, test and serving do not run the cull, so it does not check them
    # (car2sim_15k trains and is tested on one process).
    _world_size: int = 1
    # The pools (their layer ids) an addition event found at or above their cap, each logged once (None until the
    # first): a cap below the pool stops all growth, which is otherwise silent.
    _pools_logged_at_cap: set[tuple[str, ...]] | None = None
    # The per-step visibility state (see __init__): class-level defaults as well, so a strategy built without __init__
    # (tests use MCMCStrategy.__new__) reaches the visibility marks and the step start without missing attributes.
    # The pending mask is None (not a shared dict) until a step or mark creates one on the instance.
    _seen_this_step: dict[str, torch.Tensor] | None = None
    _sample_visibility_recorded: bool = False
    # Rows visible to the current optimizer step for layers with visible-only perturbation.
    _perturb_visible_rows: dict[str, torch.Tensor] | None = None

    def set_source_ineligible_rows_provider(
        self, provider: Callable[[str], torch.Tensor | None] | None, *, min_pool_share: float = 0.25
    ) -> None:
        """Name the live rows each relocation and addition pass must not draw as a donor, per layer (a ``(N,)`` bool
        mask over the layer's current rows, or ``None`` for none); ``None`` removes the provider.

        Minimum-pool rule: when excluding a layer's named live rows would leave fewer than ``min_pool_share`` of its
        live rows eligible, that pass keeps the layer's pool unchanged and counts the pass as skipped, so the pool is
        never emptied. ``donor_exclusion_counts`` keeps the per-layer counters.

        In a relocation pass "live" means not dead under the relocation's dead rule (dead rows are relocated, never
        donors). In an addition it means not dead under the same rule, while the dead rows stay candidates as in
        gsplat's own addition.
        """
        if not (0.0 < float(min_pool_share) <= 1.0):
            raise ValueError(f"min_pool_share must be in (0, 1], got {min_pool_share}")
        self._source_ineligible_rows_provider = provider
        self._donor_min_pool_share = float(min_pool_share)

    def set_cull_signal_provider(
        self, provider: Callable[[str], torch.Tensor | None] | None, *, restart_reason: str | None
    ) -> None:
        """Name the warm-up cull's ranking value per layer: a float ``(N,)`` tensor over the layer's current rows (NaN
        for a row without a value, which the cull leaves unjudged), or ``None`` for a layer it has no value for;
        ``None`` removes the provider. Read once per culled layer at the cull.

        ``restart_reason`` says why the value's source restarted at a resume instead of restoring the checkpoint's
        state (``ConvergenceTracking.restart_reason``), or is None when it restored or started with the run: a resume
        inside the warm-up is refused only when it is set."""
        self._cull_signal_provider = provider
        self._cull_signal_restart_reason = restart_reason

    def donor_exclusion_counts(self) -> dict[str, torch.Tensor]:
        """Per layer, int64 ``(4,)`` device tensors, cumulative over the run: live rows excluded from a donor pool (0
        for a skipped pass), live rows left in it, passes the minimum-pool rule skipped, and passes the provider named
        a mask for (empty before the first)."""
        return dict(self._donor_counts or {})

    def _donor_exclusion(self, layer_id: str, live: torch.Tensor) -> torch.Tensor | None:
        """The live rows of ``layer_id`` this pass leaves out of its donor pool after the minimum-pool rule, or None
        when there is no provider or it names nothing for the layer. Counts the pass; device work only."""
        if self._source_ineligible_rows_provider is None:
            return None
        named = self._source_ineligible_rows_provider(layer_id)
        if named is None:
            return None
        if named.shape != live.shape:
            raise RuntimeError(
                f"donor-ineligible rows of layer {layer_id!r}: mask of shape {tuple(named.shape)} for "
                f"{tuple(live.shape)} rows"
            )
        named = named.to(live.device, torch.bool)
        live_rows = live.sum()
        remaining = (live & ~named).sum()
        skipped = remaining.to(torch.float64) < self._donor_min_pool_share * live_rows.to(torch.float64)
        excluded = named & live & ~skipped
        excluded_rows = excluded.sum()
        reading = torch.stack(
            [excluded_rows, live_rows - excluded_rows, skipped.to(torch.int64), torch.ones_like(live_rows)]
        ).to(torch.int64)
        counts = self._donor_counts if self._donor_counts is not None else {}
        counts[layer_id] = reading if layer_id not in counts else counts[layer_id] + reading
        self._donor_counts = counts
        return excluded

    def _donor_eligible_pool(
        self, selected: SelectedGaussianNodes, visibility_state: torch.nn.ParameterDict | None
    ) -> torch.Tensor | None:
        """The addition's eligible parents as a bool mask over the pooled rows of ``selected`` (every row except the
        excluded live rows), or None when no layer has an exclusion (the draw is then gsplat's own)."""
        if self._source_ineligible_rows_provider is None:
            return None
        max_invisible_steps = None if visibility_state is None else self.config.relocate.max_invisible_steps
        chunks: list[torch.Tensor] = []
        named_any = False
        for layer_id in selected.layer_ids:
            densities = selected.gaussians_nodes[layer_id].get_densities().detach().reshape(-1)
            if densities.shape[0] != selected.layer_num_gaussians[layer_id]:
                raise RuntimeError(
                    f"{layer_id} holds {densities.shape[0]} densities, the pool counts "
                    f"{selected.layer_num_gaussians[layer_id]} rows"
                )
            live = ~mcmc_dead_mask(
                densities,
                None if visibility_state is None else visibility_state[layer_id],
                min_opacity=self.config.opacity_threshold,
                max_invisible_steps=max_invisible_steps,
            )
            excluded = self._donor_exclusion(layer_id, live)
            if excluded is None:
                chunks.append(torch.ones_like(live))
            else:
                named_any = True
                chunks.append(~excluded)
        if not named_any:
            return None
        return torch.cat(chunks)

    @property
    def topology_step(self) -> int | None:
        """The last global step at which relocation, addition or the warm-up cull ran, or ``None`` before the first."""
        return self._topology_step

    @property
    def row_layout_marker(self) -> tuple[int | None, int]:
        """Changes whenever a layer's rows may have moved: a due relocation or addition, the cull, or a permutation.

        Relocation, addition and the cull move :attr:`topology_step`; a reorder such as the checkpoint-time Morton sort
        keeps every count and every step but goes through :meth:`permute_gaussian_rows`, which bumps the second element.
        """
        return (self._topology_step, self._row_permutations)

    def refresh_runtime_scenes(self, gaussians_nodes: TypedModuleDict[BaseGaussianModel]) -> None:
        """Bind gsplat owner scenes to materialized Gaussian model layers."""
        for layer_id, node in gaussians_nodes.items():
            if isinstance(node, BaseGaussianModel):
                node.refresh_mcmc_scene(layer_id)

    def _topology_mutation_ops(self) -> tuple[_TopologyMutation, ...]:
        """Return topology-changing schedules and operations in execution order.

        Relocation remains topology-changing even when it preserves the global
        Gaussian count because it may rebuild per-layer or per-owner row layout.
        """
        return (
            (self.config.relocate, self.relocate_gaussians),
            (self.config.add, self.add_new_gaussians),
        )

    def _is_topology_mutation_due(
        self,
        global_step: int,
        config: BaseMCMCStrategyConfig.MCMCRelocationConfig | BaseMCMCStrategyConfig.MCMCAdditionConfig,
    ) -> bool:
        return self._check_step_condition(
            step=global_step,
            start=config.start_iteration,
            end=config.end_iteration,
            freq=config.frequency,
        )

    def may_mutate_topology_at(self, global_step: int) -> bool:
        """Return whether registered relocate/add work may change row topology."""
        if self.frozen:
            return False
        if self._warmup_cull is not None and global_step == self._warmup_cull.settings.cull_step:
            # Asked after the batch end too (the generation-plan refresh), so the answer does not depend on done.
            return True
        return any(self._is_topology_mutation_due(global_step, config) for config, _ in self._topology_mutation_ops())

    def __init__(
        self,
        config: BaseMCMCStrategyConfig,
        trainer_config: TrainerConfig,
        init_from_datasource: bool,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
    ) -> None:
        """Validate layer policies and initialize rank-adjusted MCMC schedules.

        Cuboid-grouped topology is single-GPU only: reject distributed use
        before any cuboid-local donor decision or row publication can occur.
        """
        super().__init__(config, trainer_config, init_from_datasource, gaussians_nodes)

        self.config = config.model_copy(deep=True)
        grouped = self.config.cuboid_grouped_layer_ids
        if grouped:
            if trainer_config.world_size != 1:
                raise ValueError("Cuboid-grouped MCMC currently requires one GPU")
            if len(set(grouped)) != len(grouped):
                raise ValueError("Duplicate cuboid-grouped MCMC layer")
            if not set(grouped) <= set(self.config.independent_layer_max_n_gaussians):
                raise ValueError("Cuboid-grouped layers require explicit independent growth caps")
            if set(grouped) & (
                set(self.config.add.fixed_count_layer_ids) | set(self.config.relocate.same_track_layer_ids)
            ):
                raise ValueError("Cuboid grouping cannot combine with fixed-count or rigid-track overrides")
        for layer_id, node in gaussians_nodes.items():
            if isinstance(node, ConstructionBarriersGaussianModel) != (layer_id in grouped):
                raise ValueError(
                    "Construction-barrier layers require cuboid-grouped MCMC, and no other layer supports it"
                )
        self._training_end_step = trainer_config.max_steps if trainer_config.max_steps > 0 else None
        self._rigid_scale_guard_cache: TypedModuleDict[_RigidScaleGuardCache] = TypedModuleDict()
        if self.config.binom_n_max <= 0:
            raise ValueError("MCMC relocation requires binom_n_max > 0")
        float32_epsilon = torch.finfo(torch.float32).eps
        if not 0.0 <= self.config.opacity_threshold <= 1.0 - float32_epsilon:
            raise ValueError("MCMC relocation requires opacity_threshold in [0, 1 - float32 epsilon]")
        invalid_quota_layers = set(self.config.relocate.min_gaussians_per_track) - set(
            self.config.relocate.same_track_layer_ids
        )
        if invalid_quota_layers:
            raise ValueError(
                "min_gaussians_per_track keys must also be listed in same_track_layer_ids: "
                f"{sorted(invalid_quota_layers)}"
            )
        self._validate_variant_config()
        self.config.relocate.min_gaussians_per_track = {
            layer_id: max(1, adjust_gaussian_count_for_world_size(trainer_config, minimum))
            for layer_id, minimum in self.config.relocate.min_gaussians_per_track.items()
        }

        # Rows seen by any accumulated sample of the current optimizer step (the union over its samples), applied to
        # the invisible-step counters once at batch end, so the counters advance once per optimizer step however many
        # samples it accumulates.
        self._seen_this_step = {}
        # The scale and the density loss both mark the same render's visibility, and their visibility filters may
        # disagree (occlusion-aware or not); the first mark of each sample wins. Reset by on_train_sample_start, so no
        # render identity (a Python id can be reused by the next render) is needed.
        self._sample_visibility_recorded = False
        self._topology_step: int | None = None
        self.invisible_steps = _LazyParameterDict()

        self.config.relocate.start_iteration = adjust_step_for_world_size(
            trainer_config,
            self.config.relocate.start_iteration,
        )
        self.config.relocate.end_iteration = adjust_step_for_world_size(
            trainer_config,
            self.config.relocate.end_iteration,
        )
        self.config.relocate.frequency = adjust_step_for_world_size(
            trainer_config,
            self.config.relocate.frequency,
        )
        if self.config.relocate.max_invisible_steps is not None:
            self.config.relocate.max_invisible_steps = adjust_step_for_world_size(
                trainer_config, int(self.config.relocate.max_invisible_steps)
            )
        else:
            self.config.relocate.max_invisible_steps = None
        if self._should_track_visibility():
            # Register the sharded checkpoint names before Gaussian row counts are
            # known. Loading a checkpoint can then materialize each lazy counter.
            for layer_id in gaussians_nodes.keys():
                self.invisible_steps[layer_id] = nn.UninitializedParameter(requires_grad=False)
        log.info("MCMCStrategy/relocate:")
        log.info(f"    |─start_iteration={self.config.relocate.start_iteration}")
        log.info(f"    |─end_iteration={self.config.relocate.end_iteration}")
        log.info(f"    |─frequency={self.config.relocate.frequency}")
        if self.config.relocate.max_invisible_steps is not None:
            log.info(f"    └─max_invisible_steps={self.config.relocate.max_invisible_steps}")
        else:
            log.info("    └─max_invisible_steps=disabled")

        self.config.add.start_iteration = adjust_step_for_world_size(
            trainer_config,
            self.config.add.start_iteration,
        )
        self.config.add.end_iteration = adjust_step_for_world_size(
            trainer_config,
            self.config.add.end_iteration,
        )
        self.config.add.frequency = adjust_step_for_world_size(
            trainer_config,
            self.config.add.frequency,
        )
        self._max_n_gaussians = self.config.add.max_n_gaussians
        self.config.add.max_n_gaussians = adjust_gaussian_count_for_world_size(
            trainer_config,
            self.config.add.max_n_gaussians,
        )
        self.config.independent_layer_max_n_gaussians = {
            layer_id: adjust_gaussian_count_for_world_size(trainer_config, count)
            for layer_id, count in self.config.independent_layer_max_n_gaussians.items()
        }
        self._initialize_variant_state(trainer_config)
        log.info("MCMCStrategy/add:")
        log.info(f"    |─start_iteration={self.config.add.start_iteration}")
        log.info(f"    |─end_iteration={self.config.add.end_iteration}")
        log.info(f"    |─frequency={self.config.add.frequency}")
        log.info(f"    |─max_n_gaussians={self.config.add.max_n_gaussians}")
        log.info(f"    └─strategy={self.config.name}")
        self._world_size = int(trainer_config.world_size)
        self._warmup_cull = self._build_warmup_cull(trainer_config, gaussians_nodes)

        self.config.perturb.start_iteration = adjust_step_for_world_size(
            trainer_config,
            self.config.perturb.start_iteration,
        )
        self.config.perturb.end_iteration = adjust_step_for_world_size(
            trainer_config,
            self.config.perturb.end_iteration,
        )
        self.config.perturb.frequency = adjust_step_for_world_size(
            trainer_config,
            self.config.perturb.frequency,
        )

        log.info("MCMCStrategy/perturb:")
        log.info(f"    |─start_iteration={self.config.perturb.start_iteration}")
        log.info(f"    |─end_iteration={self.config.perturb.end_iteration}")
        log.info(f"    |─frequency={self.config.perturb.frequency}")
        log.info(f"    └─noise_lr={self.config.perturb.noise_lr.default}")

        self.config.max_scale_guard.start_iteration = adjust_step_for_world_size(
            trainer_config, self.config.max_scale_guard.start_iteration
        )
        self.config.max_scale_guard.end_iteration = adjust_step_for_world_size(
            trainer_config, self.config.max_scale_guard.end_iteration
        )
        self.config.max_scale_guard.frequency = adjust_step_for_world_size(
            trainer_config, self.config.max_scale_guard.frequency
        )
        global_limit_layer_ids = self.config.max_scale_guard.global_limit_layer_ids
        if self.config.max_scale_guard.enabled and global_limit_layer_ids is not None:
            unknown_layer_ids = set(global_limit_layer_ids) - set(gaussians_nodes.keys())
            if unknown_layer_ids:
                raise ValueError(
                    f"MCMC max_scale_guard.global_limit_layer_ids contains unknown layers: {sorted(unknown_layer_ids)}"
                )

        # Precompute the look up table for binomial coefficients (Eq 9 in the MCMC paper)
        self.binoms = nn.Buffer(
            torch.FloatTensor(
                [
                    [math.comb(n, k) if k <= n else 0 for k in range(self.config.binom_n_max)]
                    for n in range(self.config.binom_n_max)
                ],
            ),
            persistent=False,
        )
        require_mcmc_capabilities()

    def _build_warmup_cull(
        self, trainer_config: TrainerConfig, gaussians_nodes: TypedModuleDict[BaseGaussianModel]
    ) -> WarmupCull | None:
        """The warm-up cull (``warmup_cull``) with its step converted once; None when it is off, or when the run ends
        before the cull step (the cull stands down, see ``warmup_cull_stood_down``). It follows no rows itself: the
        convergence tracker whose contribution ranks the rows follows them. A multi-process run is refused at the first
        batch end (``_maybe_bind_warmup_cull``), not here: validation, test and serving build the strategy too."""
        config = self.config.warmup_cull
        if not config.enabled:
            return None
        assert config.cull_step is not None  # the config refuses an enabled block without it
        # The config refuses a culled layer that exclude_layer_ids lists when it is parsed, but component_only adds
        # layers to that list at run time (a layer with a frozen track, a background with mixed region states): the
        # composite builds the strategy from a model_copy of the parsed config, which runs no validator.
        excluded = sorted(set(config.layers) & set(self.config.exclude_layer_ids))
        if excluded:
            raise ValueError(
                f"model.strategy.warmup_cull.layers names {excluded}, which exclude_layer_ids lists (component_only "
                f"excludes such a layer from densification at run time): refused; set {OFF_RECIPE_CULL_LEAVES} to "
                "train without the cull"
            )
        # The config checks the culled layers against model.layers (names, static, in the shared pool). This checks the
        # layers this run built: a layer whose deferred initialization finds no points is skipped, and the strategy is
        # rebuilt over the others (GaussiansComposite._prune_initialization_skipped_layers).
        if len(gaussians_nodes) > 0:
            for layer_id in config.layers:
                if layer_id not in gaussians_nodes:
                    raise ValueError(
                        f"model.strategy.warmup_cull.layers names {layer_id!r}, which this model does not have "
                        f"({list(gaussians_nodes.keys())}; a layer whose initialization finds no points is skipped)"
                    )
        cull_step = adjust_step_for_world_size(trainer_config, config.cull_step)
        if cull_step < 1:
            raise ValueError(
                f"model.strategy.warmup_cull: cull_step (config step {config.cull_step}) is trainer step {cull_step}, "
                "before the first batch end (trainer step 1)"
            )
        if self._training_end_step is not None and cull_step > self._training_end_step:
            # Like every other schedule of this strategy (relocate, add, perturb), a step the run never reaches does
            # nothing: a short run (an SQA smoke, a test-data generator, --debug) trains the layers at their full size.
            # Said once, as a warning; the preset's own config test keeps the production cull inside the run.
            log.warning(
                "MCMCStrategy/warmup_cull: cull_step (config step %d) is trainer step %d, after the run's last trainer "
                "step %d: the cull stands down and the layers %s train at their full size",
                config.cull_step,
                cull_step,
                self._training_end_step,
                list(config.layers),
            )
            self._warmup_cull_stood_down = True
            return None
        settings = WarmupCullSettings(
            layers=tuple(config.layers),
            cull_step=cull_step,
            raw_cull_step=int(config.cull_step),
            keep_n=int(config.keep_n),
        )
        cull = WarmupCull(settings)
        # The cull's marker travels in the checkpoint: a resume can tell a run that culled from one that did not.
        self.register_buffer(WARMUP_CULL_MARKER, torch.tensor(-1, dtype=torch.int64), persistent=True)
        log.info(
            "MCMCStrategy/warmup_cull: layers %s, cull_step config step %d -> trainer step %d (config steps are 30k "
            "scale, divided by training_step_scaling_factor; trainer steps are optimizer steps, unscaled); keeps %d "
            "judged rows per layer",
            list(settings.layers),
            settings.raw_cull_step,
            settings.cull_step,
            settings.keep_n,
        )
        return cull

    @property
    def warmup_cull(self) -> WarmupCull | None:
        """The warm-up cull (None when ``warmup_cull`` is off or stood down)."""
        return self._warmup_cull

    @property
    def warmup_cull_culled_at(self) -> int | None:
        """The global step the warm-up cull ran at, as the strategy's state (and so its checkpoint) holds it; -1 before
        the cull, None when ``warmup_cull`` is off or stood down."""
        if self._warmup_cull is None:
            return None
        return int(self.get_buffer(WARMUP_CULL_MARKER))

    @property
    def warmup_cull_stood_down(self) -> bool:
        """Whether an enabled ``warmup_cull`` stood down at construction because the run ends before its cull step."""
        return self._warmup_cull_stood_down

    def _apply_warmup_cull_marker(self, marker: int) -> None:
        """A loaded marker >= 0: the state was culled (at trainer step ``marker`` of the run that wrote it), so this
        run's cull is done (nothing to cull). Applied when the state is loaded, before the first batch end (a
        weights-only fine-tune restarts global_step at 0 with the culled layer, and would otherwise cull again at the
        cull step). Once the cull is done the call is a no-op: a second load of the same state, or a load after this run
        culled (fit, then test from one of its checkpoints). The marker is not compared with this run's cull step:
        another world size, step scaling or schedule moves the cull step, and the layer is culled either way."""
        cull = self._warmup_cull
        assert cull is not None
        if cull.done:
            return
        cull.mark_resumed_after_cull(marker)
        log.info(
            "MCMCStrategy/warmup_cull: the loaded state was culled at trainer step %d; the cull is done (this run's "
            "cull step is %d)",
            marker,
            cull.settings.cull_step,
        )

    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._load_warmup_cull_marker(state_dict, prefix, missing_keys, unexpected_keys)

    def _load_warmup_cull_marker(
        self, state_dict: Mapping[str, Any], prefix: str, missing_keys: list[str], unexpected_keys: list[str]
    ) -> None:
        """The cull marker across the four combinations of a loaded state and this run's config:

        - cull on, marker present: applied now (``_apply_warmup_cull_marker``), so a weights-only fine-tune from a
          culled checkpoint does not cull again;
        - cull on, marker absent (a state written without the cull: another preset, or a run before the cull existed):
          the marker stays -1 and the cull keeps this run's schedule; not a missing key;
        - cull off or stood down, marker present (the cull-off escape of such a fine-tune): there is no buffer for it,
          the marker is dropped with a log line; not an unexpected key;
        - cull off, marker absent: nothing to do.
        """
        marker_key = prefix + WARMUP_CULL_MARKER
        if self._warmup_cull is None:
            if marker_key in state_dict:
                if marker_key in unexpected_keys:
                    unexpected_keys.remove(marker_key)
                log.info(
                    "MCMCStrategy/warmup_cull: the loaded state was culled at step %d; warmup_cull is %s here, the "
                    "marker is dropped",
                    int(state_dict[marker_key]),
                    "standing down" if self._warmup_cull_stood_down else "off",
                )
            return
        if marker_key not in state_dict:
            if marker_key in missing_keys:
                missing_keys.remove(marker_key)
            log.info(
                "MCMCStrategy/warmup_cull: the loaded state holds no cull marker; the cull keeps its schedule (step %d)",
                self._warmup_cull.settings.cull_step,
            )
            return
        marker = int(self.get_buffer(WARMUP_CULL_MARKER))
        if marker >= 0:
            self._apply_warmup_cull_marker(marker)

    def _maybe_bind_warmup_cull(self, system: Any, global_step: int) -> None:
        """At the first batch end (after a resume has loaded the strategy's state):

        - a run with more than one process is refused (the cull slices the culled layers out of one rank's render);
          here and not at construction, because validation, test and serving build the strategy too and do not run the
          cull;
        - a checkpoint whose marker says the cull ran makes the cull inert (the layer it holds is already culled;
          ``_load_from_state_dict`` applied the marker when it was loaded, this is the check for a state set otherwise);
        - without the marker, a first batch end after the cull step is refused: the run resumed from the checkpoint
          written at the cull step (Lightning's checkpoint callback runs before the strategy's batch end, so that
          checkpoint holds the layer un-culled) or from a later state written without the cull;
        - the cull signal provider must be installed (the training system installs it from the convergence tracker;
          the config refuses a cull without the tracker when it is parsed);
        - without the marker, a resume inside the warm-up is refused when the convergence tracker restarted instead of
          restoring its checkpointed state (an older checkpoint, a changed tracker leaf, other tracked layers): its
          contribution averages would cover only the steps after the resume. With a restored tracker the run resumes
          and culls at its step;
        - a cull at or after the controller-distillation start is refused (distillation freezes the strategy, so its
          batch end, and the cull with it, would never run).
        """
        cull = self._warmup_cull
        if cull is None or self._warmup_cull_first_batch_end is not None:
            return
        if self._world_size != 1:
            raise RuntimeError(
                "model.strategy.warmup_cull is single-process only: the culled layers are sliced out of one rank's "
                f"whole render, and this run trains with trainer.world_size={self._world_size}. Train with "
                "trainer.world_size=1 (car2sim_15k trains and is tested on one process), "
                f"or, to train on several processes, set {OFF_RECIPE_CULL_LEAVES} and select {OFF_RECIPE_CALIB}, "
                "which the pose-LM step needs on several processes too"
            )
        self._warmup_cull_first_batch_end = global_step
        settings = cull.settings
        marker = self.warmup_cull_culled_at
        assert marker is not None
        if marker >= 0:
            self._apply_warmup_cull_marker(marker)
        if cull.done:
            return
        if global_step > settings.cull_step:
            raise RuntimeError(
                f"model.strategy.warmup_cull: the run's first batch end is step {global_step}, after the cull step "
                f"{settings.cull_step}, and the loaded state holds no cull marker. If it is the checkpoint written at "
                "the cull step, it holds the layer un-culled (that checkpoint is written before the strategy's batch "
                "end culls): resume from a checkpoint written after the cull step, or start the run afresh (with the "
                "cull off, the restored layer would train at its un-culled size). If it is a state trained with the "
                f"cull off, resume it as it was trained: set {OFF_RECIPE_CULL_LEAVES}"
            )
        assert self._cull_signal_provider is not None, (
            "model.strategy.warmup_cull: no cull signal provider is installed (the training system installs the "
            "convergence tracker's contribution; the config refuses a cull with the tracker off)"
        )
        if global_step > 1 and self._cull_signal_restart_reason is not None:
            raise RuntimeError(
                "model.strategy.warmup_cull: the run resumed inside the warm-up (first batch end at step "
                f"{global_step}, the cull at step {settings.cull_step}), and the convergence tracker restarted instead "
                f"of restoring its checkpointed state ({self._cull_signal_restart_reason}), so its contribution "
                "averages would cover only the steps after the resume and cannot rank the rows. Resume with the "
                "checkpoint's tracker settings, or start the run afresh"
            )
        distillation_start = getattr(getattr(system, "model", None), "_distillation_start_step", -1)
        if isinstance(distillation_start, int) and 0 <= distillation_start <= settings.cull_step:
            raise RuntimeError(
                f"model.strategy.warmup_cull: the cull (step {settings.cull_step}) is at or after the controller "
                f"distillation start (step {distillation_start}), which freezes the strategy: the cull would never run. "
                f"Start the distillation after the cull, or set {OFF_RECIPE_CULL_LEAVES}"
            )

    @torch.no_grad()
    def _shrink_layer(self, layer_id: str, model: BaseGaussianModel, keep: torch.Tensor) -> int:
        """Delete the rows of ``layer_id`` that ``keep`` does not mark, with everything per row that follows them: the
        row parameters and their optimizer state (``_update_param_with_optimizer``, as gsplat's opacity prune does),
        the model's row buffers (``get_additional_buffers``, where a row buffer such as a position anchor must be
        listed to follow the cut) and external row state, the invisible-step counters, the parameter hooks and the
        cached MCMC scene. Returns the kept row count."""
        rows = model.get_num_gaussians()
        keep = keep.to(model.positions.device)
        if keep.dtype != torch.bool or keep.shape != (rows,):
            raise RuntimeError(f"{layer_id}: a cull keep mask of {keep.dtype} {tuple(keep.shape)} for {rows} rows")
        kept = int(keep.sum())
        if kept == 0:
            raise RuntimeError(f"{layer_id}: the cull would delete every row; refused")
        self._check_shrinkable(layer_id, model)
        row_parameters = model.get_mcmc_row_parameters()
        assert row_parameters is not None  # _check_shrinkable refused an unmaterialized layer
        requires_grad = {name: parameter.requires_grad for name, parameter in row_parameters.items()}
        buffers = dict(model.get_additional_buffers())

        def update_param_fn(name: str, param: torch.Tensor) -> torch.Tensor:
            expected = row_parameters.get(name, buffers.get(name))
            if param is not expected:
                raise RuntimeError(f"{layer_id}: the optimizer group {name!r} does not hold the layer's own {name}")
            if param.ndim == 0 or param.shape[0] != rows:
                raise RuntimeError(f"{layer_id}.{name} of shape {tuple(param.shape)} is not row-aligned to {rows} rows")
            if isinstance(param, nn.Parameter):
                return nn.Parameter(param.detach()[keep], requires_grad=requires_grad.get(name, param.requires_grad))
            return param.detach()[keep]

        def update_optimizer_fn(name: str, key: str, value: torch.Tensor) -> torch.Tensor:
            if value.shape[0] != rows:
                raise RuntimeError(
                    f"{layer_id}.{name}: optimizer state {key!r} of shape {tuple(value.shape)} is not row-aligned"
                )
            return value[keep]

        self._update_param_with_optimizer(
            model, update_param_fn, update_optimizer_fn, names=sorted(set(row_parameters) | set(buffers))
        )
        # Row parameters no optimizer holds (frozen ones) are not reached by the optimizer walk above.
        for name, old in row_parameters.items():
            if getattr(model, name) is old:
                replacement = nn.Parameter(old.detach()[keep], requires_grad=requires_grad[name])
                if BaseModel.is_sharded(old):
                    BaseModel.mark_as_sharded(replacement)
                setattr(model, name, replacement)
        for name in row_parameters:
            model.register_mcmc_parameter_hooks(name, getattr(model, name))
        if layer_id in self.invisible_steps:
            counter = self.invisible_steps[layer_id]
            if not isinstance(counter, nn.UninitializedParameter):
                if counter.shape[0] != rows:
                    raise RuntimeError(f"{layer_id}: invisible_steps of shape {tuple(counter.shape)} for {rows} rows")
                replacement_counter = nn.Parameter(counter.detach()[keep], requires_grad=False)
                if BaseModel.is_sharded(counter):
                    BaseModel.mark_as_sharded(replacement_counter)
                self.invisible_steps[layer_id] = replacement_counter
        # Row state a model keeps outside its row-shaped tensors follows the same old-to-new map as an MCMC plan with
        # no appended rows.
        model.apply_mcmc_row_update(torch.nonzero(keep).squeeze(1), kept, None)
        model.refresh_mcmc_scene(layer_id)
        self._check_shrunk_layer(layer_id, model, kept)
        return kept

    @staticmethod
    def _check_shrinkable(layer_id: str, model: BaseGaussianModel) -> None:
        """Before any row changes: the row parameters are materialized, every row parameter an optimizer holds sits
        alone in a group named ``<prefix>.<parameter>`` (the groups ``_update_param_with_optimizer`` rewrites), every
        group so named holds the layer's own tensor, and the model accepts a row update. Refused otherwise, with the
        model untouched."""
        row_parameters = model.get_mcmc_row_parameters()
        if row_parameters is None:
            raise RuntimeError(f"{layer_id} has unmaterialized row parameters at the cull")
        model.validate_mcmc_row_update(None)
        row_tensors: dict[str, torch.Tensor] = {**model.get_additional_buffers(), **row_parameters}
        names_by_id = {id(parameter): name for name, parameter in row_parameters.items()}
        for optimizer_config in model.optimizers:
            for group in optimizer_config["optimizer"].param_groups:
                group_name = group.get("name")
                suffix = group_name.split(".")[-1] if isinstance(group_name, str) else None
                for index, parameter in enumerate(group["params"]):
                    name = names_by_id.get(id(parameter))
                    if name is not None and (index != 0 or suffix != name):
                        raise RuntimeError(
                            f"{layer_id}.{name} is held by the optimizer group {group_name!r} at slot {index}; the cull "
                            f"rewrites only a group named '<prefix>.{name}' holding it alone, so its state would not "
                            "follow the cut: refused before any row changed"
                        )
                if suffix in row_tensors and (not group["params"] or group["params"][0] is not row_tensors[suffix]):
                    raise RuntimeError(
                        f"{layer_id}: the optimizer group {group_name!r} does not hold the layer's own {suffix}; refused "
                        "before any row changed"
                    )

    @staticmethod
    def _check_shrunk_layer(layer_id: str, model: BaseGaussianModel, kept: int) -> None:
        """Every row tensor and every row optimizer state of the layer holds ``kept`` rows (refused otherwise)."""
        named = {**model.get_parameters(), **model.get_additional_buffers()}
        for name, value in named.items():
            if isinstance(value, (nn.UninitializedParameter, nn.UninitializedBuffer)) or value.ndim == 0:
                continue
            if value.shape[0] != kept:
                raise RuntimeError(f"{layer_id}.{name} holds {value.shape[0]} rows after a cull to {kept}")
        row_ids = {id(value) for value in named.values()}
        for optimizer_config in model.optimizers:
            optimizer = optimizer_config["optimizer"]
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if id(parameter) not in row_ids:
                        continue
                    for key, state in optimizer.state.get(parameter, {}).items():
                        if isinstance(state, torch.Tensor) and state.ndim > 0 and state.shape[0] != kept:
                            raise RuntimeError(f"{layer_id}: optimizer state {key!r} holds {state.shape[0]} rows")

    @torch.no_grad()
    def _run_warmup_cull(
        self, global_step: int, gaussians_nodes: TypedModuleDict[BaseGaussianModel], system: Any
    ) -> dict[str, dict[str, Any]]:
        """The cull at its step's batch end, before that step's relocation and addition. Every layer is judged before
        any is changed; the row listeners are told through one relocation event (keep masks, no appended rows).
        Returns each culled layer's counts."""
        cull = self._warmup_cull
        assert cull is not None
        started = time.perf_counter()
        for gaussian_model in gaussians_nodes.values():
            gaussian_model.raise_if_publication_failed()
        provider = self._cull_signal_provider
        if provider is None:
            raise RuntimeError("warmup_cull: no cull signal provider is installed")
        decisions: dict[str, tuple[torch.Tensor, dict[str, Any]]] = {}
        for layer_id in cull.settings.layers:
            model = gaussians_nodes[layer_id]
            values = provider(layer_id)
            if values is None:
                raise RuntimeError(f"warmup_cull: the cull signal provider has no value for layer {layer_id!r}")
            keep, _, stats = cull.decide(layer_id, model.get_num_gaussians(), values)
            decisions[layer_id] = (keep, stats)
            self._check_shrinkable(layer_id, model)
        # Every layer is judged; from here the rows change, so this is a topology step as relocation's and addition's.
        self._topology_step = global_step
        cull.mark_culled()
        keep_by_layer: dict[str, torch.Tensor] = {}
        try:
            for layer_id, (keep, stats) in decisions.items():
                kept = self._shrink_layer(layer_id, gaussians_nodes[layer_id], keep)
                if kept != stats["rows_after"]:
                    raise RuntimeError(
                        f"warmup_cull: {layer_id} kept {kept} rows, the rule counted {stats['rows_after']}"
                    )
                keep_by_layer[layer_id] = keep
        except Exception:
            for layer_id in decisions:
                gaussians_nodes[layer_id].mark_publication_failed()
            raise
        self.get_buffer(WARMUP_CULL_MARKER).fill_(global_step)
        relocation = MCMCRowRelocation(
            step=global_step,
            keep_by_layer=keep_by_layer,
            appended_sources_by_layer={
                layer_id: torch.empty(0, dtype=torch.int64, device=keep.device)
                for layer_id, keep in keep_by_layer.items()
            },
        )
        for listener in self._row_relocation_listeners or ():
            listener(relocation)
        elapsed_ms = (time.perf_counter() - started) * 1e3
        for layer_id, (_, stats) in decisions.items():
            log.info(
                "MCMCStrategy/warmup_cull step=%d %s: %d rows -> %d (judged %d, unjudged %d, no value %d, culled %d, "
                "threshold %s); all layers in %.1f ms",
                global_step,
                layer_id,
                stats["rows_before"],
                stats["rows_after"],
                stats["judged"],
                stats["unjudged"],
                stats["no_value"],
                stats["culled"],
                stats["threshold"],
                elapsed_ms,
            )
            if bool(getattr(system, "logger_enabled", False)):
                system.log(f"warmup_cull/{layer_id}_rows_kept", float(stats["rows_after"]), prog_bar=False)
        return {layer_id: stats for layer_id, (_, stats) in decisions.items()}

    @torch.no_grad()
    def maybe_initialize_buffers(self, gaussians_nodes: TypedModuleDict[BaseGaussianModel]) -> None:
        collective_device = next(
            (
                parameter.device
                for gaussian_model in gaussians_nodes.values()
                for parameter in gaussian_model.parameters(recurse=False)
                if not isinstance(parameter, nn.UninitializedParameter)
            ),
            self.binoms.device,
        )
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            if torch.distributed.get_backend() == torch.distributed.Backend.NCCL:
                collective_device = torch.device("cuda", torch.cuda.current_device())
            # This setup-only consistency check runs in all-rank lockstep before
            # training, so it cannot race DDP or Gaussian backward collectives.
            max_n_gaussians = torch.distributed.nn.functional.all_reduce(
                torch.tensor(self.config.add.max_n_gaussians, dtype=torch.int32, device=collective_device),
                op=torch.distributed.ReduceOp.SUM,
            ).item()
            assert max_n_gaussians == self._max_n_gaussians, (
                f"max_n_gaussians={max_n_gaussians} != {self._max_n_gaussians}"
            )

        # Store perturb_noise_lr on CPU to avoid cudaStreamSynchronize when calling .item()
        self.perturb_noise_lr = {
            layer_id: self.config.perturb.noise_lr.layers.get(layer_id, self.config.perturb.noise_lr.default)
            for layer_id in gaussians_nodes.keys()
        }

        for layer_id in self.config.perturb.max_position_offset_m:
            if layer_id in self.config.exclude_layer_ids:
                continue
            if layer_id not in gaussians_nodes:
                continue
            gaussian_model = gaussians_nodes[layer_id]
            if isinstance(gaussian_model.positions, nn.UninitializedParameter):
                continue
            anchor = getattr(gaussian_model, "mcmc_position_anchor", None)
            if anchor is None or isinstance(anchor, nn.UninitializedBuffer):
                raise ValueError(f"{layer_id} must provide an initialized mcmc_position_anchor buffer")
            if anchor.shape != gaussian_model.positions.shape:
                raise ValueError(
                    f"{layer_id}.mcmc_position_anchor shape {tuple(anchor.shape)} "
                    f"does not match positions {tuple(gaussian_model.positions.shape)}"
                )

        if self._should_track_visibility():
            for layer_id, gaussian_model in gaussians_nodes.items():
                if isinstance(gaussian_model.positions, nn.UninitializedParameter):
                    continue
                num_gaussians = gaussian_model.get_num_gaussians()
                self._ensure_invisible_steps_buffer(layer_id, num_gaussians, gaussian_model.device)

        self._initialize_population(gaussians_nodes, collective_device)

        if self.config.max_scale_guard.enabled:
            for layer_id, gaussian_model in gaussians_nodes.items():
                if isinstance(gaussian_model, RigidGaussianModel):
                    self._validate_and_cache_rigid_scale_guard_metadata(layer_id, gaussian_model)

    def _relocation_uses_visibility(self) -> bool:
        return self.config.relocate.max_invisible_steps is not None and self.config.relocate.max_invisible_steps > 0

    def _visibility_counter_cap(self) -> int:
        """Return a saturation bound independent of relocation eligibility."""
        if self._relocation_uses_visibility():
            assert self.config.relocate.max_invisible_steps is not None
            return self.config.relocate.max_invisible_steps
        raise RuntimeError("MCMC visibility counters are not enabled")

    def configure_sharded_params_and_buffers(self) -> list[str]:
        names: list[str] = []
        for layer_id, counter in self.invisible_steps.items():
            names.append(f"invisible_steps.{layer_id}")
            if not isinstance(counter, nn.UninitializedParameter):
                BaseModel.mark_as_sharded(counter)
        return names

    def _validate_and_cache_rigid_scale_guard_metadata(
        self,
        layer_id: str,
        gaussian_model: RigidGaussianModel,
    ) -> bool:
        """Validate static rigid metadata once after Gaussian materialization."""
        multiplier = self.config.max_scale_guard.relative_max_scale_to_rigid_cuboid
        if multiplier is None or layer_id in self._rigid_scale_guard_cache:
            return True
        if isinstance(gaussian_model.scales, nn.UninitializedParameter) or isinstance(
            gaussian_model.gaussian_cuboid_ids, nn.UninitializedBuffer
        ):
            return False

        num_gaussians = gaussian_model.scales.shape[0]
        gaussian_cuboid_ids = gaussian_model.gaussian_cuboid_ids
        if gaussian_cuboid_ids.shape != (num_gaussians,):
            raise ValueError(
                f"{layer_id}: gaussian_cuboid_ids shape {tuple(gaussian_cuboid_ids.shape)} "
                f"does not match {num_gaussians} Gaussian rows"
            )

        cuboid_dims = gaussian_model.cuboid_tracks.cuboids_dims
        if cuboid_dims.ndim != 2 or cuboid_dims.shape[1] != 3:
            raise ValueError(f"{layer_id}: expected cuboid dimensions shaped [tracks, 3], got {cuboid_dims.shape}")
        if gaussian_cuboid_ids.numel() > 0:
            min_cuboid_id, max_cuboid_id = torch.aminmax(gaussian_cuboid_ids)
            min_cuboid_id_int = int(min_cuboid_id)
            max_cuboid_id_int = int(max_cuboid_id)
            if min_cuboid_id_int < 0 or max_cuboid_id_int >= cuboid_dims.shape[0]:
                raise ValueError(
                    f"{layer_id}: cuboid ids [{min_cuboid_id_int}, {max_cuboid_id_int}] "
                    f"fall outside {cuboid_dims.shape[0]} tracks"
                )
        if not bool(torch.isfinite(cuboid_dims).all()) or not bool((cuboid_dims > 0).all()):
            raise ValueError(f"{layer_id}: rigid scale guard requires finite positive cuboid dimensions")
        if gaussian_model.track_scales is not None and gaussian_model.track_scales.shape != cuboid_dims.shape:
            raise ValueError(
                f"{layer_id}: track_scales shape {tuple(gaussian_model.track_scales.shape)} "
                f"does not match cuboid dimensions {tuple(cuboid_dims.shape)}"
            )

        self._rigid_scale_guard_cache[layer_id] = _RigidScaleGuardCache(
            cuboid_scale_limits(
                cuboid_dims.to(device=gaussian_model.scales.device, dtype=gaussian_model.scales.dtype), multiplier
            )
        )
        return True

    @torch.no_grad()
    def permute_gaussian_rows(self, orders: dict[str, torch.Tensor]) -> None:
        self._permute_layer_buffers(self.invisible_steps, orders)
        # A checkpoint sort runs before the batch-end counter update, so pending visibility must follow the rows too.
        for pending in (self._seen_this_step, self._perturb_visible_rows):
            if pending:
                for layer_id, order in orders.items():
                    seen = pending.get(layer_id)
                    if seen is not None and seen.shape[:1] == order.shape:
                        pending[layer_id] = seen[order]
        self._row_permutations += 1
        for listener in self._row_permutation_listeners or ():
            listener(orders)

    def _refuse_row_listeners_with_cuboid_groups(self) -> None:
        """Cuboid-grouped topology rewrites rows through its own publication, which tells no row listener."""
        if self.config.cuboid_grouped_layer_ids:
            raise ValueError(
                "MCMC row listeners (the convergence tracker, the warm-up cull) do not follow cuboid-grouped topology; "
                f"model.strategy.cuboid_grouped_layer_ids is {self.config.cuboid_grouped_layer_ids}"
            )

    def add_row_permutation_listener(self, listener: Callable[[dict[str, torch.Tensor]], None]) -> None:
        """Be told every in-place row reorder (``new rows = old rows[order]`` per layer), after it is applied."""
        self._refuse_row_listeners_with_cuboid_groups()
        if self._row_permutation_listeners is None:
            self._row_permutation_listeners = []
        self._row_permutation_listeners.append(listener)

    def add_row_relocation_listener(self, listener: Callable[[MCMCRowRelocation], None]) -> None:
        """Be told every applied relocation plan and the warm-up cull (:class:`MCMCRowRelocation`), after the rows are
        published: a kept row moves to its rank among the kept rows, a dropped row is gone."""
        self._refuse_row_listeners_with_cuboid_groups()
        if self._row_relocation_listeners is None:
            self._row_relocation_listeners = []
        self._row_relocation_listeners.append(listener)

    def add_row_addition_listener(self, listener: Callable[[MCMCAdditionEvent], None]) -> None:
        """Be told every applied addition (:class:`MCMCAdditionEvent`), after its rows are appended."""
        self._refuse_row_listeners_with_cuboid_groups()
        if self._row_addition_listeners is None:
            self._row_addition_listeners = []
        self._row_addition_listeners.append(listener)

    def _relocation_kwargs(self, selected: SelectedGaussianNodes) -> dict[str, Any]:
        """The adapter's keyword arguments for a relocation over ``selected``: the ``on_applied`` hook while someone
        listens. With nobody listening this is empty, the adapter's defaults."""
        kwargs: dict[str, Any] = {}
        on_applied = self._relocation_announcer(selected)
        if on_applied is not None:
            kwargs["on_applied"] = on_applied
        return kwargs

    def _relocation_announcer(self, selected: SelectedGaussianNodes) -> Callable[[MCMCRowPlan], None] | None:
        """The ``on_applied`` hook that tells the relocation listeners, or None while nobody listens."""
        listeners = tuple(self._row_relocation_listeners or ())
        if not listeners:
            return None
        layout = [(layer_id, selected.layer_num_gaussians[layer_id]) for layer_id in selected.layer_ids]
        step = self._topology_step

        def announce(plan: MCMCRowPlan) -> None:
            # The plan covers the selected layers concatenated in selection order, as the adapter builds its owners.
            total = sum(rows for _, rows in layout)
            if int(plan.keep.numel()) != total:
                raise RuntimeError(f"the relocation plan covers {int(plan.keep.numel())} rows, its pool {total}")
            keep_by_layer: dict[str, torch.Tensor] = {}
            # gsplat appends each copy to the layer its source row lies in, in the order of the plan's sources; the
            # same split here names each layer's appended rows' sources.
            appended_sources_by_layer: dict[str, torch.Tensor] = {}
            sources = plan.source_indices
            start = 0
            for layer_id, rows in layout:
                keep_by_layer[layer_id] = plan.keep[start : start + rows]
                in_layer = (sources >= start) & (sources < start + rows)
                appended_sources_by_layer[layer_id] = sources[in_layer].to(torch.int64) - start
                start += rows
            relocation = MCMCRowRelocation(
                step=step, keep_by_layer=keep_by_layer, appended_sources_by_layer=appended_sources_by_layer
            )
            for listener in listeners:
                listener(relocation)

        return announce

    def _ensure_invisible_steps_buffer(self, layer_id: str, num_gaussians: int, device: torch.device) -> None:
        if layer_id not in self.invisible_steps:
            self.invisible_steps[layer_id] = nn.UninitializedParameter(requires_grad=False)
        buffer = self.invisible_steps[layer_id]
        needs_init = isinstance(buffer, nn.UninitializedParameter) or buffer.numel() != num_gaussians
        if needs_init or buffer.device != device:
            self.invisible_steps[layer_id] = nn.Parameter(
                torch.zeros((num_gaussians,), dtype=torch.int32, device=device),
                requires_grad=False,
            )
        BaseModel.mark_as_sharded(self.invisible_steps[layer_id])

    def _get_gsplat_invisible_steps(
        self,
        selected: SelectedGaussianNodes,
    ) -> torch.nn.ParameterDict | None:
        if not self._should_track_visibility():
            return None

        for layer_id in selected.layer_ids:
            count = selected.layer_num_gaussians[layer_id]
            model = selected.gaussians_nodes[layer_id]
            self._ensure_invisible_steps_buffer(layer_id, count, model.device)
        return self.invisible_steps

    def on_train_step_start(self) -> None:
        # A new optimizer step. The step start runs on every training step, also while the strategy is frozen (whose
        # batch end still applies the counters) and during controller distillation (which skips the strategy's batch
        # end; its frozen-scene renders are dropped here).
        self._seen_this_step = {}
        self._perturb_visible_rows = {}
        self._sample_visibility_recorded = False
        super().on_train_step_start()

    def on_train_sample_start(self) -> None:
        self._sample_visibility_recorded = False
        super().on_train_sample_start()

    def on_before_checkpoint_capture(self, gaussians_nodes: TypedModuleDict[BaseGaussianModel]) -> None:
        # Pending visibility is not serialized, and a preemption save exits before the batch-end update.
        self.update_visibility_counters(gaussians_nodes)

    @torch.no_grad()
    def mark_visible(
        self,
        *,
        visibility: torch.Tensor,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
    ) -> None:
        if not self._should_track_visibility():
            return
        if visibility.numel() == 0:
            return
        # A repeated mark for the sample's render already marked (see __init__).
        if self._sample_visibility_recorded:
            return
        self._sample_visibility_recorded = True

        self._accumulate_visibility(visibility, gaussians_nodes)

    def _accumulate_visibility(
        self,
        visibility: torch.Tensor,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
    ) -> None:
        """OR one sample's visibility into the step's pending mask (applied once at batch end)."""
        if self._strict_visibility():
            expected_rows = sum(
                gaussian_model.get_num_gaussians()
                for gaussian_model in gaussians_nodes.values()
                if not isinstance(gaussian_model.positions, nn.UninitializedParameter)
            )
            if visibility.numel() != expected_rows:
                raise RuntimeError(
                    "MCMCStrategy/visibility_counters: visibility length mismatch "
                    f"({visibility.numel()} != {expected_rows} Gaussian rows)"
                )
        if visibility.numel() == 0:
            return
        if self._seen_this_step is None:
            self._seen_this_step = {}

        # Compare once; node slices share this mask without additional launches.
        seen = visibility > 0
        offset = 0
        for layer_id, gaussian_model in gaussians_nodes.items():
            if isinstance(gaussian_model.positions, nn.UninitializedParameter):
                continue
            count = gaussian_model.get_num_gaussians()
            if count == 0:
                continue
            layer_visibility = visibility[offset : offset + count]
            if layer_visibility.numel() != count:
                log.warning(
                    "MCMCStrategy/visibility_counters: visibility length mismatch for layer '%s' (%d != %d)",
                    layer_id,
                    layer_visibility.numel(),
                    count,
                )
                return
            seen_mask = seen[offset : offset + count]
            pending = self._seen_this_step.get(layer_id)
            if pending is None or pending.shape != seen_mask.shape:
                # `seen` is freshly allocated per render, so its slices can be accumulated into in place.
                self._seen_this_step[layer_id] = seen_mask
            else:
                pending |= seen_mask
            offset += count
        if offset != visibility.numel():
            log.warning(
                "MCMCStrategy/visibility_counters: visibility length mismatch total (%d != %d)",
                offset,
                visibility.numel(),
            )

    def perturb_visibility_layer_ids(self) -> frozenset[str]:
        """Layers whose position noise is gated by the step's SelectiveAdam visibility."""
        return frozenset(self.config.perturb.visible_only_layer_ids)

    @torch.no_grad()
    def record_perturb_visibility(self, layer_id: str, visible: torch.Tensor) -> None:
        """OR one accumulation sample's owner-local visibility (cross-rank union, after tile masking)
        into the step's noise mask."""
        if layer_id not in self.config.perturb.visible_only_layer_ids:
            return
        if self._perturb_visible_rows is None:
            self._perturb_visible_rows = {}
        pending = self._perturb_visible_rows.get(layer_id)
        if pending is None or pending.shape != visible.shape:
            self._perturb_visible_rows[layer_id] = visible.detach().to(torch.bool).clone()
        else:
            pending |= visible.to(torch.bool)

    @torch.no_grad()
    def update_visibility_counters(self, gaussians_nodes: TypedModuleDict[BaseGaussianModel]) -> None:
        """Advance invisible-step counters once for the step, resetting rows seen by any of its samples."""
        seen_this_step, self._seen_this_step = self._seen_this_step, {}
        if not seen_this_step or not self._should_track_visibility():
            return
        max_invisible_steps = self._visibility_counter_cap()
        segments: list[torch.Tensor] = []
        seen_masks: list[torch.Tensor] = []
        for layer_id, seen in seen_this_step.items():
            gaussian_model = gaussians_nodes[layer_id]
            count = gaussian_model.get_num_gaussians()
            if seen.numel() != count:
                if self._strict_visibility():
                    raise RuntimeError(
                        f"MCMCStrategy/visibility_counters: layer '{layer_id}' changed size within the step "
                        f"({seen.numel()} != {count} Gaussian rows)"
                    )
                log.warning(
                    "MCMCStrategy/visibility_counters: layer '%s' changed size within the step (%d != %d)",
                    layer_id,
                    seen.numel(),
                    count,
                )
                continue
            self._ensure_invisible_steps_buffer(layer_id, count, gaussian_model.device)
            if layer_id in self.config.relocate.opacity_only_layer_ids:
                continue
            segments.append(self.invisible_steps[layer_id])
            seen_masks.append(seen)
        if segments:
            seen_mask = seen_masks[0] if len(seen_masks) == 1 else torch.cat(seen_masks)
            update_invisible_steps_segmented(segments, seen_mask, max_invisible_steps=max_invisible_steps)

    def update_step_train_batch_end(
        self,
        epoch: int,
        global_step: int,
        batch: DataAndRenderingBatch,
        system,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
        **kwargs,
    ) -> None:
        # Counters must be current before relocation reads them, and keep advancing while the strategy is frozen.
        self.update_visibility_counters(gaussians_nodes)
        super().update_step_train_batch_end(epoch, global_step, batch, system, gaussians_nodes, **kwargs)

    def _update_step_train_batch_end_impl(
        self,
        epoch: int,
        global_step: int,
        batch: DataAndRenderingBatch,
        system,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
        **kwargs,
    ) -> None:
        for gaussian_model in gaussians_nodes.values():
            gaussian_model.raise_if_publication_failed()
            gaussian_model.fresh_unique_id_step = global_step

        # The warm-up cull, before this step's relocation and addition. A batch end past the cull step with the cull
        # not run means its batch end never ran: refused, never a silent full-size run.
        cull = self._warmup_cull
        if cull is not None:
            self._maybe_bind_warmup_cull(system, global_step)
            if cull.is_cull_step(global_step):
                self._run_warmup_cull(global_step, gaussians_nodes, system)
            elif not cull.done and global_step > cull.settings.cull_step:
                raise RuntimeError(
                    f"model.strategy.warmup_cull: batch end {global_step} is past the cull step "
                    f"{cull.settings.cull_step} and the cull has not run"
                )

        due_operations = tuple(
            (config, operation)
            for config, operation in self._topology_mutation_ops()
            if self._is_topology_mutation_due(global_step, config)
        )
        source_weights = self._co_scheduled_source_weights(due_operations, gaussians_nodes)
        carry_scores = source_weights is not None
        for config, operation in due_operations:
            self._topology_step = global_step
            if config is self.config.add:
                operation(gaussians_nodes, global_step=global_step, source_weights_by_owner=source_weights)
            elif config is self.config.relocate and carry_scores:
                reindexed_source_weights = operation(gaussians_nodes, reindex_values_by_owner=source_weights)
                assert isinstance(reindexed_source_weights, dict)
                source_weights = reindexed_source_weights
            else:
                operation(gaussians_nodes)
            # Relocation/addition replaces live Parameters and rescales all
            # axes. Restore representation bounds before the next operation
            # and before covariance-shaped position noise reads the scales.
            if (parameter_constraint := kwargs.get("parameter_constraint")) is not None:
                parameter_constraint()

        if self._check_step_condition(
            step=global_step,
            start=self.config.perturb.start_iteration,
            end=self.config.perturb.end_iteration,
            freq=self.config.perturb.frequency,
        ):
            self.perturb_layers(
                [
                    (layer_id, gaussian_model)
                    for layer_id, gaussian_model in gaussians_nodes.items()
                    if layer_id not in self.config.exclude_layer_ids
                ]
            )

        for layer_id, max_offset_m in self.config.perturb.max_position_offset_m.items():
            if layer_id not in self.config.exclude_layer_ids and layer_id in gaussians_nodes:
                self._clamp_position_offset(gaussians_nodes[layer_id], max_offset_m)

        if self._is_max_scale_guard_due(global_step):
            self.enforce_max_scale_guard(gaussians_nodes)
            if (parameter_constraint := kwargs.get("parameter_constraint")) is not None:
                parameter_constraint()

    @staticmethod
    def _protect_track_survivors(
        densities: torch.Tensor,
        track_mask: torch.Tensor,
        dead_mask: torch.Tensor,
        minimum_survivors: int,
    ) -> torch.Tensor:
        """Preserve live donors and revive dead rows only when needed to meet the quota."""

        protected_dead_mask = dead_mask.clone()
        alive_count = int((track_mask & ~dead_mask).sum().item())
        required_count = min(max(minimum_survivors - alive_count, 0), int((track_mask & dead_mask).sum().item()))
        if required_count == 0:
            return protected_dead_mask
        dead_indices = torch.where(track_mask & dead_mask)[0]
        order = torch.argsort(densities[dead_indices], descending=True, stable=True)
        protected_dead_mask[dead_indices[order[:required_count]]] = False
        return protected_dead_mask

    @torch.no_grad()
    def _relocate_same_track_layer(
        self,
        layer_id: str,
        gaussian_model: BaseGaussianModel,
    ) -> int:
        if layer_id in self.config.exclude_layer_ids:
            return 0
        if not isinstance(gaussian_model, RigidGaussianModel):
            raise TypeError(f"same-track MCMC layer '{layer_id}' must be a RigidGaussianModel")

        single_nodes: TypedModuleDict[BaseGaussianModel] = TypedModuleDict()
        single_nodes[layer_id] = gaussian_model
        selected = SelectedGaussianNodes(single_nodes, [])
        if not selected.layer_ids:
            return 0

        densities = selected.get_densities().view(-1)
        if not densities.is_cuda:
            raise RuntimeError("MCMC relocation requires CUDA tensors")
        visibility_state = self._get_gsplat_invisible_steps(selected)
        invisible_steps = None
        max_invisible_steps = None
        if visibility_state is not None and self._relocation_uses_visibility() and densities.numel() > 0:
            invisible_steps = visibility_state[layer_id].view(-1)
            max_invisible_steps = self.config.relocate.max_invisible_steps

        base_dead_mask = mcmc_dead_mask(
            densities,
            invisible_steps,
            min_opacity=self.config.opacity_threshold,
            max_invisible_steps=max_invisible_steps,
        )

        minimum_survivors = self.config.relocate.min_gaussians_per_track.get(layer_id, 1)
        relocation_groups: list[tuple[torch.Tensor, torch.Tensor]] = []
        for track_id in torch.unique(gaussian_model.gaussian_cuboid_ids):
            track_mask = gaussian_model.gaussian_cuboid_ids == track_id
            dead_mask = self._protect_track_survivors(
                densities,
                track_mask,
                base_dead_mask,
                minimum_survivors,
            )
            dead_mask &= track_mask
            candidate_indices = torch.where(track_mask & ~dead_mask)[0]
            if bool(dead_mask.any().item()) and candidate_indices.numel() > 0:
                relocation_groups.append((dead_mask, candidate_indices))

        if not relocation_groups:
            return 0

        # Sampling remains track-local, while the expensive row-aligned parameter
        # and optimizer-state rewrite is committed only once for the whole layer.
        return gsplat_relocate_gaussians_grouped(
            selected,
            groups=relocation_groups,
            binoms=self.binoms,
            min_opacity=self.config.opacity_threshold,
            generator=get_cuda_generator(densities.device),
            invisible_steps=visibility_state,
            **self._relocation_kwargs(selected),
        )

    def _maybe_empty_cache_after_relocation(self, relocated: int) -> None:
        if relocated and self._empty_cache_after_parameter_update:
            torch.cuda.empty_cache()

    def _is_max_scale_guard_due(self, step: int) -> bool:
        if not self.config.max_scale_guard.enabled:
            return False
        config = self.config.max_scale_guard
        is_scheduled = self._check_step_condition(
            step=step,
            start=config.start_iteration,
            end=config.end_iteration,
            freq=config.frequency,
        )
        is_training_end = self._training_end_step is not None and step == self._training_end_step
        return is_scheduled or is_training_end

    def _bounded_scale_preactivation(
        self,
        layer_id: str,
        gaussian_model: BaseGaussianModel,
    ) -> torch.Tensor | None:
        """Return bounded raw scales for one layer, preserving valid values exactly."""
        config = self.config.max_scale_guard
        activated_scales = gaussian_model.get_scales()
        global_layer_ids = config.global_limit_layer_ids
        global_limit_applies = global_layer_ids is None or layer_id in global_layer_ids
        relative_limit = config.relative_max_scale_to_scene_extent if global_limit_applies else None
        absolute_limit = config.absolute_max_scale_m if global_limit_applies else None
        rigid_limit = None
        if config.relative_max_scale_to_rigid_cuboid is not None and isinstance(gaussian_model, RigidGaussianModel):
            if not self._validate_and_cache_rigid_scale_guard_metadata(layer_id, gaussian_model):
                raise ValueError(f"{layer_id}: cannot enforce rigid scale guard before Gaussian initialization")
            rigid_limit = self._rigid_scale_guard_cache[layer_id].max_rendered_scale_m[
                gaussian_model.gaussian_cuboid_ids.long()
            ]

        owning_track_scales = None
        if (
            any(limit is not None for limit in (relative_limit, absolute_limit, rigid_limit))
            and isinstance(gaussian_model, RigidGaussianModel)
            and gaussian_model.track_scales is not None
        ):
            owning_track_scales = gaussian_model.scale_activation(gaussian_model.track_scales)[
                gaussian_model.gaussian_cuboid_ids.long()
            ]
        return bounded_scale_preactivation(
            gaussian_model.scales,
            activated_scales,
            gaussian_model.scale_activation_inv,
            scene_extent=gaussian_model.scene_extent,
            relative_max_scale=relative_limit,
            absolute_max_scale=absolute_limit,
            rendered_scale_limit=rigid_limit,
            track_scales=owning_track_scales,
        )

    @torch.no_grad()
    def enforce_max_scale_guard(self, gaussians_nodes: TypedModuleDict[BaseGaussianModel]) -> None:
        """Guarantee finite bounded activated scales without changing row counts."""
        if not self.config.max_scale_guard.enabled:
            return
        for layer_id, gaussian_model in gaussians_nodes.items():
            bounded_scales = self._bounded_scale_preactivation(layer_id, gaussian_model)
            if bounded_scales is not None:
                gaussian_model.scales.copy_(bounded_scales)

    @torch.no_grad()
    def serialization_state_dict_overrides(
        self, gaussians_nodes: TypedModuleDict[BaseGaussianModel]
    ) -> dict[str, torch.Tensor]:
        """Return bounded scale tensors for serialization without changing live parameters."""
        if not self.config.max_scale_guard.enabled:
            return {}
        overrides: dict[str, torch.Tensor] = {}
        for layer_id, gaussian_model in gaussians_nodes.items():
            bounded_scales = self._bounded_scale_preactivation(layer_id, gaussian_model)
            if bounded_scales is not None:
                overrides[f"{layer_id}.scales"] = bounded_scales
        return overrides

    def _population_pools(
        self, gaussians_nodes: TypedModuleDict[BaseGaussianModel], excludes: list[str]
    ) -> Iterator[tuple[SelectedGaussianNodes, int]]:
        """Keep optional independent layers out of the default scene population."""
        independent = self.config.independent_layer_max_n_gaussians
        yield (
            SelectedGaussianNodes(gaussians_nodes, sorted(set(excludes) | set(independent))),
            self.config.add.max_n_gaussians,
        )
        for layer_id, cap in independent.items():
            if layer_id in gaussians_nodes and layer_id not in excludes:
                yield SelectedGaussianNodes(gaussians_nodes, [key for key in gaussians_nodes if key != layer_id]), cap

    @ScopedTimer("MCMCStrategy/relocate_gaussians")
    @torch.no_grad()
    def relocate_gaussians(
        self,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
        *,
        reindex_values_by_owner: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Keep the proxy in the shared population and native independent pools isolated."""
        for gaussian_model in gaussians_nodes.values():
            gaussian_model.raise_if_publication_failed()
        self._validate_reindex_values(reindex_values_by_owner)
        reindexed_values = None if reindex_values_by_owner is None else dict(reindex_values_by_owner)
        track_local_relocated = 0
        for layer_id in self.config.relocate.same_track_layer_ids:
            if layer_id in gaussians_nodes:
                track_local_relocated += self._relocate_same_track_layer(layer_id, gaussians_nodes[layer_id])
        global_excludes = sorted(set(self.config.exclude_layer_ids) | set(self.config.relocate.same_track_layer_ids))
        pool_relocated = 0
        for pool_index, (selected, _) in enumerate(self._population_pools(gaussians_nodes, global_excludes)):
            if pool_index == 0:
                pool_relocated += self._relocate_shared_pool(selected, reindexed_values)
            else:
                pool_relocated += self._relocate_pool(selected)
        self._maybe_empty_cache_after_relocation(track_local_relocated + pool_relocated)
        if self.config.print_stats and track_local_relocated:
            tqdm.write(f"Relocated {track_local_relocated} track-local gaussians")
        return reindexed_values

    def _addition_selected_nodes(
        self,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
    ) -> SelectedGaussianNodes:
        return SelectedGaussianNodes(gaussians_nodes, sorted(self._addition_excluded_layer_ids()))

    def _addition_excluded_layer_ids(self) -> set[str]:
        return (
            set(self.config.exclude_layer_ids)
            | set(self.config.add.fixed_count_layer_ids)
            | set(self.config.independent_layer_max_n_gaussians)
        )

    @ScopedTimer("MCMCStrategy/add_new_gaussians")
    @torch.no_grad()
    def add_new_gaussians(
        self,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
        *,
        global_step: int | None = None,
        source_weights_by_owner: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Grow independent populations natively without consuming the shared proxy budget."""
        for gaussian_model in gaussians_nodes.values():
            gaussian_model.raise_if_publication_failed()
        self._validate_addition_weights(source_weights_by_owner)
        excludes = sorted(set(self.config.exclude_layer_ids) | set(self.config.add.fixed_count_layer_ids))
        for pool_index, (selected, cap) in enumerate(self._population_pools(gaussians_nodes, excludes)):
            if pool_index == 0:
                self._add_shared_pool(selected, cap, global_step, source_weights_by_owner)
            else:
                self._add_to_pool(selected, cap)

    def _relocate_pool(
        self,
        selected_gaussian_nodes: SelectedGaussianNodes,
        *,
        taminggs_source_weights: Mapping[str, torch.Tensor] | None = None,
        reindex_values_by_owner: dict[str, torch.Tensor] | None = None,
    ) -> int:
        """Relocate one isolated pool with optional shared-population proxy scores."""
        if not selected_gaussian_nodes.layer_ids:
            return 0
        if self.config.cuboid_grouped_layer_ids and any(
            layer_id in self.config.cuboid_grouped_layer_ids for layer_id in selected_gaussian_nodes.layer_ids
        ):
            return self._cuboid_topology(selected_gaussian_nodes, relocation=True)
        gaussians_nodes = selected_gaussian_nodes.gaussians_nodes
        densities = selected_gaussian_nodes.get_densities().view(-1)
        _require_cuda(densities, "relocation")
        visibility_state = self._get_gsplat_invisible_steps(selected_gaussian_nodes)
        max_invisible_steps = None
        if visibility_state is not None and self._relocation_uses_visibility():
            max_invisible_steps = self.config.relocate.max_invisible_steps

        activated_densities_by_owner = {
            layer_id: densities[
                selected_gaussian_nodes.layer_offsets[layer_id] : selected_gaussian_nodes.layer_offsets[layer_id]
                + selected_gaussian_nodes.layer_num_gaussians[layer_id]
            ]
            for layer_id in selected_gaussian_nodes.layer_ids
        }
        original_dead_by_owner = {
            layer_id: mcmc_dead_mask(
                owner_densities,
                None if max_invisible_steps is None or visibility_state is None else visibility_state[layer_id],
                min_opacity=self.config.opacity_threshold,
                max_invisible_steps=max_invisible_steps,
            )
            for layer_id, owner_densities in activated_densities_by_owner.items()
        }
        n_dead_gaussians = int(torch.stack([dead.sum() for dead in original_dead_by_owner.values()]).sum().item())
        if n_dead_gaussians == 0 or n_dead_gaussians == densities.numel():
            return 0

        effective_dead_by_owner = dict(original_dead_by_owner)
        for layer_id, original_dead in original_dead_by_owner.items():
            effective_dead = original_dead.clone()
            # Keep one deterministic survivor only when this owner is entirely
            # dead. Express the condition on-device to avoid a host sync per
            # owner; torch.argmax returns the lowest index on a tie.
            survivor = torch.argmax(activated_densities_by_owner[layer_id])
            effective_dead[survivor] &= ~original_dead.all()
            effective_dead_by_owner[layer_id] = effective_dead
        source_eligible_by_owner = {
            layer_id: ~original_dead for layer_id, original_dead in original_dead_by_owner.items()
        }
        if self._source_ineligible_rows_provider is not None:
            # The donor gate's rows leave the donor pool (dead rows are not donors already). Only the classic
            # strategy carries a provider: the TamingGS strategy refuses one (set_source_ineligible_rows_provider).
            for layer_id, eligible in list(source_eligible_by_owner.items()):
                excluded = self._donor_exclusion(layer_id, eligible)
                if excluded is not None:
                    source_eligible_by_owner[layer_id] = eligible & ~excluded

        taminggs_kwargs: dict[str, Any] = {}
        if taminggs_source_weights is not None:
            taminggs_kwargs["source_weights_by_owner"] = taminggs_source_weights
        # The relocation listeners' on_applied hook (empty by default).
        plan_kwargs = self._relocation_kwargs(selected_gaussian_nodes)

        with ScopedTimer("MCMCStrategy/relocate_gaussians/gsplat_relocate"):
            if reindex_values_by_owner is None:
                changed = gsplat_relocate_gaussians(
                    selected_gaussian_nodes,
                    dead_by_owner=effective_dead_by_owner,
                    source_eligible_by_owner=source_eligible_by_owner,
                    binoms=self.binoms,
                    min_opacity=self.config.opacity_threshold,
                    generator=get_cuda_generator(densities.device),
                    invisible_steps=visibility_state,
                    **taminggs_kwargs,
                    **plan_kwargs,
                )
                reindexed_values = None
            else:
                source_weights_by_owner = taminggs_kwargs.get("source_weights_by_owner")
                if source_weights_by_owner is None:
                    raise RuntimeError("row reindexing is only supported by TamingGS-inspired proxy relocation")
                changed, reindexed_values = gsplat_relocate_gaussians_and_reindex(
                    selected_gaussian_nodes,
                    dead_by_owner=effective_dead_by_owner,
                    source_eligible_by_owner=source_eligible_by_owner,
                    binoms=self.binoms,
                    min_opacity=self.config.opacity_threshold,
                    generator=get_cuda_generator(densities.device),
                    invisible_steps=visibility_state,
                    source_weights_by_owner=source_weights_by_owner,
                    reindex_values_by_owner=reindex_values_by_owner,
                    **plan_kwargs,
                )
        if not changed:
            log.warning(
                "MCMCStrategy/relocate_gaussians: gsplat returned no relocation for %d dead Gaussians; skipping",
                n_dead_gaussians,
            )
            return 0

        if self.config.print_stats:
            tqdm.write(f"Relocated {n_dead_gaussians} gaussians within pool {selected_gaussian_nodes.layer_ids}")
            for layer_id, layer_prev_num_gaussians in selected_gaussian_nodes.layer_num_gaussians.items():
                tqdm.write(
                    f"{layer_id}: old count: {layer_prev_num_gaussians}, new count: {gaussians_nodes[layer_id].get_num_gaussians()} "
                    f"({(gaussians_nodes[layer_id].get_num_gaussians() - layer_prev_num_gaussians) / max(1, layer_prev_num_gaussians) * 100:.2f}%)"
                )
        if reindex_values_by_owner is not None:
            assert reindexed_values is not None
            reindex_values_by_owner.update(reindexed_values)
        return int(changed)

    def _add_to_pool(
        self,
        selected_gaussian_nodes: SelectedGaussianNodes,
        cap: int,
        *,
        use_taminggs: bool = False,
        global_step: int | None = None,
        source_weights_by_owner: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Grow one pool using either its native cap or the shared proxy schedule."""
        if self.config.cuboid_grouped_layer_ids and any(
            layer_id in self.config.cuboid_grouped_layer_ids for layer_id in selected_gaussian_nodes.layer_ids
        ):
            added = self._cuboid_topology(selected_gaussian_nodes, relocation=False)
            if added and self._empty_cache_after_parameter_update:
                torch.cuda.empty_cache()
            return
        gaussians_nodes = selected_gaussian_nodes.gaussians_nodes
        # Get the current number of gaussians.
        current_num_gaussians = sum(selected_gaussian_nodes.layer_num_gaussians.values())
        target_num_gaussians, taminggs_kwargs = self._addition_target(
            selected_gaussian_nodes, cap, current_num_gaussians, use_taminggs, global_step, source_weights_by_owner
        )
        num_gaussians_to_add = max(0, target_num_gaussians - current_num_gaussians)
        if num_gaussians_to_add == 0:
            if not use_taminggs:
                self._log_pool_at_cap_once(selected_gaussian_nodes, current_num_gaussians, cap)
            return

        densities = selected_gaussian_nodes.get_densities().view(-1)
        _require_cuda(densities, "addition")
        visibility_state = self._get_gsplat_invisible_steps(selected_gaussian_nodes)
        # The parents the donor gate leaves eligible (None without an exclusion: gsplat's own draw over every row).
        eligible_pool = self._donor_eligible_pool(selected_gaussian_nodes, visibility_state)
        plan: MCMCRowPlan | None
        with ScopedTimer("MCMCStrategy/add_new_gaussians/gsplat_add"):
            source_weights = taminggs_kwargs.get("source_weights_by_owner")
            if eligible_pool is None:
                plan = gsplat_add_gaussians(
                    selected_gaussian_nodes,
                    count=num_gaussians_to_add,
                    binoms=self.binoms,
                    min_opacity=self.config.opacity_threshold,
                    generator=get_cuda_generator(densities.device),
                    invisible_steps=visibility_state,
                    **taminggs_kwargs,
                )
            elif source_weights is not None:
                # Scored parents come from the TamingGS proxy, which refuses the donor gate's provider, so the two
                # never meet. Refused rather than left to the candidate draw below, which would replace the scored
                # draw by an opacity draw without a word.
                raise RuntimeError(
                    "the donor gate (convergence_tracker.donor_from_step) follows the classic MCMC strategy only "
                    "(model.strategy.name: mcmc); an addition met it with the TamingGS proxy's source weights"
                )
            else:
                plan = gsplat_add_gaussians_from_candidates(
                    selected_gaussian_nodes,
                    count=num_gaussians_to_add,
                    candidates=eligible_pool,
                    binoms=self.binoms,
                    min_opacity=self.config.opacity_threshold,
                    generator=get_cuda_generator(densities.device),
                    invisible_steps=visibility_state,
                )
        if plan is None:
            log.warning(
                "MCMCStrategy/add_new_gaussians: gsplat returned no addition for %d requested Gaussians; skipping",
                num_gaussians_to_add,
            )
            return
        if self._row_addition_listeners:
            event = MCMCAdditionEvent(
                step=self._topology_step,
                layer_ids=tuple(selected_gaussian_nodes.layer_ids),
                rows_before=dict(selected_gaussian_nodes.layer_num_gaussians),
                parent_indices=plan.source_indices.to(torch.int64),
            )
            for listener in self._row_addition_listeners:
                listener(event)

        if self._empty_cache_after_parameter_update:
            torch.cuda.empty_cache()

        if self.config.print_stats:
            for layer_id, old_count in selected_gaussian_nodes.layer_num_gaussians.items():
                added = gaussians_nodes[layer_id].get_num_gaussians() - old_count
                tqdm.write(f"{layer_id}: Added {added} ({added / max(1, old_count) * 100:.2f}%) gaussians")

    @staticmethod
    def _rows_to_add(pool_rows: int, cap: int) -> int:
        """Rows one addition event adds to a pool of ``pool_rows``: five percent, up to the pool's cap."""
        return max(0, min(cap, int(1.05 * pool_rows)) - pool_rows)

    def _log_pool_at_cap_once(self, selected: SelectedGaussianNodes, pool_rows: int, cap: int) -> None:
        """Say once per pool that an addition event found it at or above its cap. Late in a long run that is the
        designed end of growth; when the cap sits below the pool a warm-up cull keeps (add.max_n_gaussians lowered
        under it), it is every addition event of the run, each adding nothing without a word."""
        if pool_rows < cap:
            return
        pool = tuple(selected.layer_ids)
        if self._pools_logged_at_cap is None:
            self._pools_logged_at_cap = set()
        if pool in self._pools_logged_at_cap:
            return
        self._pools_logged_at_cap.add(pool)
        log.info(
            "MCMCStrategy/add_new_gaussians step=%s: the pool %s holds %d rows, at or above its cap of %d "
            "(add.max_n_gaussians for the shared pool); this and later addition events add no row",
            self._topology_step,
            list(pool),
            pool_rows,
            cap,
        )

    def _cuboid_topology(self, selected: SelectedGaussianNodes, *, relocation: bool) -> int:
        """Dispatch one validated independent barrier pool to grouped row publication."""
        from gsplat.strategy import MCMCOperation

        from nurec.models.gaussians.strategies.cuboid_mcmc import cuboid_topology

        if len(selected.layer_ids) != 1:
            raise ValueError("Grouped cuboids must have an independent layer pool")
        layer_id = selected.layer_ids[0]
        visibility = self._get_gsplat_invisible_steps(selected)
        changed = cuboid_topology(
            selected,
            operation=MCMCOperation.RELOCATION if relocation else MCMCOperation.ADDITION,
            cap=self.config.independent_layer_max_n_gaussians[layer_id],
            binoms=self.binoms,
            min_opacity=self.config.opacity_threshold,
            generator=get_cuda_generator(selected.gaussians_nodes[layer_id].positions.device),
            invisible_steps=visibility,
            max_invisible_steps=(
                self.config.relocate.max_invisible_steps
                if visibility is not None and self._relocation_uses_visibility()
                else None
            ),
        )
        if self.config.print_stats:
            tqdm.write(f"Cuboid-local {layer_id}: {'relocated' if relocation else 'added'} {changed} Gaussians")
        return changed

    @staticmethod
    @torch.no_grad()
    def _clamp_position_offset(gaussian_model: BaseGaussianModel, max_offset_m: float) -> None:
        anchor = getattr(gaussian_model, "mcmc_position_anchor", None)
        if anchor is None or isinstance(anchor, nn.UninitializedBuffer):
            raise ValueError("Configured MCMC position clamp requires mcmc_position_anchor")
        clamp_position_offset(gaussian_model.positions, anchor, max_offset_m)

    def _perturb_inputs(
        self, layer_id: str, gaussian_model: BaseGaussianModel
    ) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            float,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None
    ):
        """Resolve one layer's perturbation inputs, or skip visible-only noise without current visibility."""
        gaussian_model.raise_if_publication_failed()
        current_lr = 0.0
        for opp in gaussian_model.optimizers:
            for param_group in opp["optimizer"].param_groups:
                if "name" in param_group and param_group["name"].split(".")[-1] == "positions":
                    current_lr = param_group["lr"]
                    break

        assert current_lr > 0.0, "Current learning rate is not set"
        assert self.perturb_noise_lr is not None, "Perturb noise learning rate is not set"

        # Compute effective learning rate (perturb_noise_lr is already a float, no .item() needed)
        effective_lr = current_lr * self.perturb_noise_lr[layer_id]

        cuboid_dimensions = None
        if (not self.config.perturb.move_outside_of_cuboid) and isinstance(gaussian_model, RigidGaussianModel):
            cuboid_dimensions = gaussian_model.cuboid_tracks.cuboids_dims[gaussian_model.gaussian_cuboid_ids]

        frozen_rows = None
        if layer_id in self.config.perturb.visible_only_layer_ids:
            seen = (self._perturb_visible_rows or {}).get(layer_id)
            if seen is None or seen.numel() != gaussian_model.get_num_gaussians():
                # No visibility for the current rows (none recorded this step, or the topology changed): no noise.
                return None
            frozen_rows = ~seen.to(device=gaussian_model.positions.device, dtype=torch.bool)

        reject_barrier_noise = isinstance(gaussian_model, ConstructionBarriersGaussianModel)
        # Native noise stays in world/NuRec space. Filter local components on a
        # scratch proposal before publishing, never clamp a completed update.
        positions = gaussian_model.positions.clone() if reject_barrier_noise else gaussian_model.positions
        return (
            positions,
            gaussian_model.rotations,
            gaussian_model.scales,
            gaussian_model.densities.squeeze(-1),
            effective_lr,
            cuboid_dimensions,
            frozen_rows,
        )

    @ScopedTimer("MCMCStrategy/perturb_gaussians")
    @torch.no_grad()
    def perturb_gaussians(self, layer_id: str, gaussian_model: BaseGaussianModel) -> None:
        """Perturb one layer's live positions through gsplat's tensor API."""
        inputs = self._perturb_inputs(layer_id, gaussian_model)
        if inputs is None:
            return
        positions, quats, scales, opacities, noise_scale, cuboid_dimensions, frozen_rows = inputs
        frozen_positions = None if frozen_rows is None else positions[frozen_rows].clone()
        perturb_positions(
            positions=positions,
            quats=quats,
            scales=scales,
            opacities=opacities,
            noise_scale=noise_scale,
            generator=get_cuda_generator(gaussian_model.positions.device),
            cuboid_dimensions=cuboid_dimensions,
        )
        if frozen_rows is not None:
            assert frozen_positions is not None
            positions[frozen_rows] = frozen_positions
        if isinstance(gaussian_model, ConstructionBarriersGaussianModel):
            gaussian_model.accept_cuboid_perturbation(positions)

    @ScopedTimer("MCMCStrategy/perturb_layers")
    @torch.no_grad()
    def perturb_layers(self, layers: Sequence[tuple[str, BaseGaussianModel]]) -> None:
        """Perturb the given layers' live positions through one gsplat call sharing one noise draw.

        Barrier proposals are accepted after every layer is perturbed, so a barrier whose acceptance raises
        leaves the other layers perturbed.
        """
        if not layers:
            return
        prepared = []
        for layer_id, gaussian_model in layers:
            inputs = self._perturb_inputs(layer_id, gaussian_model)
            if inputs is not None:
                prepared.append((layer_id, gaussian_model, inputs))
        if not prepared:
            return
        frozen_positions = [None if inputs[6] is None else inputs[0][inputs[6]].clone() for _, _, inputs in prepared]
        perturb_positions_layers(
            positions=[inputs[0] for _, _, inputs in prepared],
            quats=[inputs[1] for _, _, inputs in prepared],
            scales=[inputs[2] for _, _, inputs in prepared],
            opacities=[inputs[3] for _, _, inputs in prepared],
            noise_scales=[inputs[4] for _, _, inputs in prepared],
            generator=get_cuda_generator(prepared[0][1].positions.device),
            cuboid_dimensions=[inputs[5] for _, _, inputs in prepared],
        )
        for (_, gaussian_model, inputs), frozen in zip(prepared, frozen_positions, strict=True):
            positions, _, _, _, _, _, frozen_rows = inputs
            if frozen_rows is not None:
                assert frozen is not None
                positions[frozen_rows] = frozen
            if isinstance(gaussian_model, ConstructionBarriersGaussianModel):
                gaussian_model.accept_cuboid_perturbation(positions)

    def _validate_variant_config(self) -> None:
        pass

    def _initialize_variant_state(self, trainer_config: TrainerConfig) -> None:
        pass

    def _initialize_population(
        self, gaussians_nodes: TypedModuleDict[BaseGaussianModel], collective_device: torch.device
    ) -> None:
        pass

    def _addition_target(
        self,
        selected_gaussian_nodes: SelectedGaussianNodes,
        cap: int,
        current_num_gaussians: int,
        use_taminggs: bool,
        global_step: int | None,
        source_weights_by_owner: Mapping[str, torch.Tensor] | None,
    ) -> tuple[int, dict[str, Any]]:
        if source_weights_by_owner is not None or use_taminggs:
            raise ValueError("source_weights_by_owner requires TamingGS-inspired proxy addition")
        return current_num_gaussians + self._rows_to_add(current_num_gaussians, cap), {}

    @abstractmethod
    def _should_track_visibility(self) -> bool: ...

    @abstractmethod
    def _strict_visibility(self) -> bool: ...

    @abstractmethod
    def _co_scheduled_source_weights(
        self, due_operations: tuple[_TopologyMutation, ...], gaussians_nodes: TypedModuleDict[BaseGaussianModel]
    ) -> dict[str, torch.Tensor] | None: ...

    @abstractmethod
    def _validate_reindex_values(self, values: Mapping[str, torch.Tensor] | None) -> None: ...

    @abstractmethod
    def _relocate_shared_pool(
        self, selected: SelectedGaussianNodes, reindexed_values: dict[str, torch.Tensor] | None
    ) -> int: ...

    @abstractmethod
    def _validate_addition_weights(self, values: Mapping[str, torch.Tensor] | None) -> None: ...

    @abstractmethod
    def _add_shared_pool(
        self,
        selected: SelectedGaussianNodes,
        cap: int,
        global_step: int | None,
        weights: Mapping[str, torch.Tensor] | None,
    ) -> None: ...


class MCMCStrategy(BaseMCMCStrategy):
    """Ordinary opacity-weighted MCMC densification."""

    config: MCMCStrategyConfig

    def _gsplat_state(self, layer_id: str, model: BaseGaussianModel) -> dict[str, Any]:
        state: dict[str, Any] = {"binoms": self.binoms, "invisible_steps": None}
        if self._should_track_visibility():
            self._ensure_invisible_steps_buffer(layer_id, model.get_num_gaussians(), model.device)
            bind_history(state, {"invisible_steps": self.invisible_steps}, layer_id)
        return state

    def _publish_gsplat_history(self, layer_id: str, state: dict[str, Any]) -> None:
        if self._should_track_visibility():
            publish_history(state, {"invisible_steps": self.invisible_steps}, layer_id)

    def _should_track_visibility(self) -> bool:
        return self._relocation_uses_visibility()

    def _strict_visibility(self) -> bool:
        return False

    def _co_scheduled_source_weights(
        self, due_operations: tuple[_TopologyMutation, ...], gaussians_nodes: TypedModuleDict[BaseGaussianModel]
    ) -> dict[str, torch.Tensor] | None:
        return None

    def _validate_reindex_values(self, values: Mapping[str, torch.Tensor] | None) -> None:
        if values is not None:
            raise ValueError("row reindexing requires TamingGS-inspired proxy relocation")

    def _relocate_shared_pool(
        self, selected: SelectedGaussianNodes, reindexed_values: dict[str, torch.Tensor] | None
    ) -> int:
        return self._relocate_pool(selected)

    def _validate_addition_weights(self, values: Mapping[str, torch.Tensor] | None) -> None:
        if values is not None:
            raise ValueError("source_weights_by_owner requires TamingGS-inspired proxy addition")

    def _add_shared_pool(
        self,
        selected: SelectedGaussianNodes,
        cap: int,
        global_step: int | None,
        weights: Mapping[str, torch.Tensor] | None,
    ) -> None:
        self._add_to_pool(selected, cap)


class TamingGSMCMCStrategy(BaseMCMCStrategy):
    """TamingGS-inspired global budget schedule and saliency donor policy.

    An initialization above the growth budget is preserved, with the saved
    initial population serving as the schedule's effective upper bound.
    """

    config: TamingGSMCMCStrategyConfig
    _taminggs_initial_count: torch.Tensor
    _taminggs_initial_counts_by_rank: torch.Tensor
    _taminggs_no_growth_warning_emitted: bool
    _taminggs_training_world_size: int

    def set_source_ineligible_rows_provider(
        self, provider: Callable[[str], torch.Tensor | None] | None, *, min_pool_share: float = 0.25
    ) -> None:
        """Refused for a provider (``None`` is accepted): the donor gate's provider comes from the convergence
        tracker, which follows the classic strategy's rows only, and this strategy's scored draws do not apply it."""
        if provider is not None:
            raise RuntimeError(
                "the donor gate (convergence_tracker.donor_from_step) follows the classic MCMC strategy only "
                "(model.strategy.name: mcmc); the TamingGS strategy takes no donor-ineligible rows provider"
            )
        super().set_source_ineligible_rows_provider(None, min_pool_share=min_pool_share)

    def _taminggs_eligible_population_is_materialized(
        self,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
        collective_device: torch.device,
    ) -> bool:
        """Whether the TamingGS-inspired proxy can safely capture its initial population anchor.

        Checkpoint-based validation and resume call ``setup`` before loading the
        state dict. Eligible Gaussian layers are still lazy at that point, and
        the checkpoint will restore the proxy's persistent population anchor along
        with the Gaussian tensors. Leave the sentinel untouched until either
        those tensors are materialized or the checkpoint state is loaded.
        """
        addition_excludes = self._addition_excluded_layer_ids()
        locally_materialized = all(
            layer_id in addition_excludes
            or not isinstance(getattr(gaussian_model, "positions", None), nn.UninitializedParameter)
            for layer_id, gaussian_model in gaussians_nodes.items()
        )
        materialized = torch.tensor(locally_materialized, dtype=torch.int32, device=collective_device)
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            # All ranks must make the same decision before the allocation
            # all-gather below. A rank-local decision could deadlock when
            # deferred initialization materializes eligible layers unevenly.
            torch.distributed.all_reduce(materialized, op=torch.distributed.ReduceOp.MIN)
        return bool(materialized.item())

    def _taminggs_schedule_events(self) -> tuple[int, int, int]:
        """Return the first, last, and number of constructive growth events."""
        add = self.config.add
        first_event = (add.start_iteration // add.frequency + 1) * add.frequency
        effective_end = add.end_iteration - 1
        if self._training_end_step is not None:
            effective_end = min(effective_end, self._training_end_step)
        last_event = effective_end // add.frequency * add.frequency
        if first_event > last_event:
            if not self._taminggs_no_growth_warning_emitted:
                log.warning(
                    "TamingGS has no scheduled addition event before training ends; keeping the initial population: "
                    "start=%d, end=%d, frequency=%d, training_end=%s",
                    add.start_iteration,
                    add.end_iteration,
                    add.frequency,
                    self._training_end_step,
                )
                self._taminggs_no_growth_warning_emitted = True
            return first_event, last_event, 0
        event_count = (last_event - first_event) // add.frequency + 1
        return first_event, last_event, event_count

    def _taminggs_global_target_count(self, global_step: int) -> int:
        """Evaluate the proxy's global integer quadratic ease-out schedule."""
        if int(self._taminggs_initial_count.item()) < 0:
            raise RuntimeError("TamingGS-inspired proxy buffers must be initialized before addition")
        first_event, last_event, event_count = self._taminggs_schedule_events()
        if global_step < first_event or global_step > last_event or global_step % self.config.add.frequency != 0:
            raise ValueError(f"step {global_step} is not a scheduled TamingGS-inspired proxy addition event")

        event_index = (global_step - first_event) // self.config.add.frequency + 1
        initial_count = int(self._taminggs_initial_count.item())
        # Initialization can already exceed the requested growth budget. Keep
        # those rows and use their checkpointed count as the effective ceiling.
        growth = max(0, self._max_n_gaussians - initial_count)
        # q(t) = 1 - (1 - t)^2. Integer ceil division keeps the
        # population monotonic and makes the last scheduled event exact.
        progress_numerator = 2 * event_index * event_count - event_index * event_index
        progress_denominator = event_count * event_count
        scheduled_growth = (growth * progress_numerator + progress_denominator - 1) // progress_denominator
        return initial_count + scheduled_growth

    def _taminggs_local_growth_quota(
        self,
        *,
        global_step: int,
        local_count: int,
        local_score_statistics: Mapping[str, tuple[float, int]],
    ) -> int:
        """Allocate growth by owner mass with stable owner/shard tie-breaks.

        The first Hamilton pass assigns the exact global growth budget to
        lexical owner IDs. A second pass distributes each owner's quota over
        its DDP shards using content-derived keys, so equal fractional
        remainders do not systematically favor a numeric rank. Shard keys move
        with their content when rank assignment changes.
        """
        owner_ids = tuple(sorted(local_score_statistics))
        if not owner_ids:
            raise ValueError("TamingGS-inspired proxy allocation requires at least one eligible owner key")
        if not isinstance(local_count, int) or not 0 <= local_count < 2**52:
            raise ValueError(f"invalid TamingGS-inspired proxy local population: {local_count!r}")
        for owner_id in owner_ids:
            mass, shard_key = local_score_statistics[owner_id]
            if not math.isfinite(mass) or mass < 0.0:
                raise ValueError(f"invalid TamingGS-inspired proxy score mass for {owner_id!r}: {mass}")
            if not isinstance(shard_key, int) or not 0 <= shard_key < 2**52:
                raise ValueError(f"invalid TamingGS-inspired proxy shard key for {owner_id!r}: {shard_key!r}")
        device = self.binoms.device
        flattened_statistics: list[float] = [float(local_count)]
        for owner_id in owner_ids:
            mass, shard_key = local_score_statistics[owner_id]
            flattened_statistics.extend((float(self._taminggs_stable_key(owner_id)), mass, float(shard_key)))
        local_statistics = torch.tensor(flattened_statistics, dtype=torch.float64, device=device)
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            world_size = torch.distributed.get_world_size()
            gathered_statistics = [torch.zeros_like(local_statistics) for _ in range(world_size)]
            torch.distributed.all_gather(gathered_statistics, local_statistics)
            rank = torch.distributed.get_rank()
        else:
            gathered_statistics = [local_statistics]
            rank = 0

        if any(value.shape != local_statistics.shape for value in gathered_statistics):
            raise RuntimeError("TamingGS-inspired proxy gathered malformed rank-local score statistics")
        raw_counts = [float(value[0].item()) for value in gathered_statistics]
        if any(
            not math.isfinite(value) or value < 0.0 or value >= 2**52 or not value.is_integer() for value in raw_counts
        ):
            raise RuntimeError("TamingGS-inspired proxy gathered an invalid rank-local population")
        counts = [int(value) for value in raw_counts]
        if rank >= len(counts) or counts[rank] != local_count:
            raise RuntimeError("TamingGS-inspired proxy gathered an inconsistent rank-local population")
        masses_by_owner: dict[str, list[float]] = {owner_id: [] for owner_id in owner_ids}
        shard_keys_by_owner: dict[str, list[int]] = {owner_id: [] for owner_id in owner_ids}
        for gathered in gathered_statistics:
            for owner_index, owner_id in enumerate(owner_ids):
                offset = 1 + 3 * owner_index
                gathered_owner_key = int(gathered[offset].item())
                if gathered_owner_key != self._taminggs_stable_key(owner_id):
                    raise RuntimeError("TamingGS-inspired proxy owner registry differs across ranks")
                mass = float(gathered[offset + 1].item())
                shard_key_value = float(gathered[offset + 2].item())
                if not math.isfinite(mass) or mass < 0.0:
                    raise RuntimeError(f"TamingGS-inspired proxy gathered invalid score mass for {owner_id!r}")
                if (
                    not math.isfinite(shard_key_value)
                    or not 0.0 <= shard_key_value < 2**52
                    or not shard_key_value.is_integer()
                ):
                    raise RuntimeError(f"TamingGS-inspired proxy gathered invalid shard key for {owner_id!r}")
                masses_by_owner[owner_id].append(mass)
                shard_keys_by_owner[owner_id].append(int(shard_key_value))
        global_current_count = sum(counts)
        global_target_count = self._taminggs_global_target_count(global_step)
        if global_current_count > global_target_count:
            log.warning(
                "TamingGS population exceeds the current schedule target; preserving rows and skipping growth: "
                "current=%d, target=%d",
                global_current_count,
                global_target_count,
            )
            return 0
        growth = global_target_count - global_current_count
        if growth == 0:
            return 0

        owner_masses = {owner_id: math.fsum(masses_by_owner[owner_id]) for owner_id in owner_ids}
        global_mass = math.fsum(owner_masses.values())
        if not math.isfinite(global_mass) or global_mass < 0.0:
            raise RuntimeError("TamingGS-inspired proxy requires finite nonnegative global score mass")
        if global_mass == 0.0:
            log.warning("TamingGS addition has no live donor mass globally; skipping growth")
            return 0
        owner_quotas = self._taminggs_hamilton_quotas(growth, owner_masses)

        quotas_by_rank = [0 for _ in gathered_statistics]
        for owner_id in owner_ids:
            positive_keys = [
                key for key, mass in zip(shard_keys_by_owner[owner_id], masses_by_owner[owner_id]) if mass > 0.0
            ]
            if len(positive_keys) != len(set(positive_keys)):
                raise RuntimeError(f"TamingGS-inspired proxy owner {owner_id!r} has duplicate positive-mass shard keys")
            owner_quota = owner_quotas[owner_id]
            if owner_quota == 0:
                continue
            shard_masses = {
                shard_keys_by_owner[owner_id][shard_rank]: masses_by_owner[owner_id][shard_rank]
                for shard_rank in range(len(gathered_statistics))
                if masses_by_owner[owner_id][shard_rank] > 0.0
            }
            shard_quotas = self._taminggs_hamilton_quotas(owner_quota, shard_masses)
            for shard_rank, shard_key in enumerate(shard_keys_by_owner[owner_id]):
                quotas_by_rank[shard_rank] += shard_quotas.get(shard_key, 0)
        if sum(quotas_by_rank) != growth:
            raise RuntimeError("TamingGS-inspired proxy growth apportionment did not preserve the global target")
        return quotas_by_rank[rank]

    @staticmethod
    def _taminggs_stable_key(value: str) -> int:
        """Map a stable text key to an exactly representable float64 integer."""
        digest = hashlib.blake2b(value.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") & ((1 << 52) - 1)

    @staticmethod
    def _taminggs_hamilton_quotas(total: int, masses: Mapping[Any, float]) -> dict[Any, int]:
        """Hamilton apportionment whose tie-break is the supplied stable key."""
        if total < 0:
            raise ValueError(f"Hamilton total must be nonnegative, got {total}")
        positive = {key: mass for key, mass in masses.items() if mass > 0.0}
        if total == 0:
            return {key: 0 for key in masses}
        denominator = math.fsum(positive.values())
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise RuntimeError("Hamilton apportionment requires positive finite mass")
        raw = {key: total * mass / denominator for key, mass in positive.items()}
        quotas = {key: math.floor(value) for key, value in raw.items()}
        remainder = total - sum(quotas.values())
        order = sorted(positive, key=lambda key: (-(raw[key] - quotas[key]), key))
        for key in order[:remainder]:
            quotas[key] += 1
        return {key: quotas.get(key, 0) for key in masses}

    @classmethod
    def _taminggs_shard_key(
        cls,
        owner_id: str,
        gaussian_model: BaseGaussianModel,
        source_weights: torch.Tensor,
    ) -> int:
        """Build a stable content key without copying a full shard to the host."""
        model_row_count = gaussian_model.get_num_gaussians()
        if source_weights.shape != (model_row_count,):
            raise RuntimeError(
                f"TamingGS-inspired proxy owner {owner_id!r} source weights have shape "
                f"{tuple(source_weights.shape)} for {model_row_count} Gaussian rows"
            )
        row_count = model_row_count
        if row_count == 0:
            return cls._taminggs_stable_key(f"{owner_id}:empty")
        sample_indices = sorted({0, row_count // 2, row_count - 1})
        positions = gaussian_model.positions.detach()[sample_indices].reshape(-1).to(dtype=torch.float64, device="cpu")
        weights = source_weights.detach()[sample_indices].reshape(-1).to(dtype=torch.float64, device="cpu")
        digest = hashlib.blake2b(digest_size=8)
        digest.update(owner_id.encode())
        digest.update(struct.pack("!Q", row_count))
        for value in (*positions.tolist(), *weights.tolist()):
            digest.update(struct.pack("!d", value))
        return int.from_bytes(digest.digest(), "big") & ((1 << 52) - 1)

    def _taminggs_local_score_statistics(
        self,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
        source_weights: Mapping[str, torch.Tensor],
        owner_masses: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, tuple[float, int]]:
        """Return mass and content key for every globally eligible owner."""
        excluded = self._addition_excluded_layer_ids()
        statistics: dict[str, tuple[float, int]] = {}
        for owner_id in sorted(set(gaussians_nodes) - excluded):
            weights = source_weights.get(owner_id)
            if weights is None:
                statistics[owner_id] = (0.0, self._taminggs_stable_key(f"{owner_id}:empty"))
                continue
            statistics[owner_id] = (
                float((owner_masses[owner_id] if owner_masses is not None else weights.detach().sum()).item()),
                self._taminggs_shard_key(owner_id, gaussians_nodes[owner_id], weights),
            )
        return statistics

    def _missing_gradient(self, layer_id: str, component: str, reason: str, positions: torch.Tensor) -> torch.Tensor:
        key = (layer_id, component, reason)
        if key not in self._taminggs_missing_input_warnings:
            log.warning("TamingGS layer %s: enabled %s is unavailable (%s); using zero", layer_id, component, reason)
            self._taminggs_missing_input_warnings.add(key)
        return torch.zeros(positions.shape[0], dtype=torch.float32, device=positions.device)

    def _position_gradient(self, layer_id: str, gaussian_model: BaseGaussianModel) -> torch.Tensor:
        positions = gaussian_model.positions
        gradient = positions.grad
        if gradient is None:
            return self._missing_gradient(layer_id, "current_gradient", "missing gradient", positions)
        if gradient.shape != positions.shape:
            return self._missing_gradient(layer_id, "current_gradient", "shape mismatch", positions)
        return torch.linalg.vector_norm(gradient.detach().to(torch.float32), dim=-1)

    def _position_gradient_ema(self, gaussian_model: BaseGaussianModel, layer_id: str = "unknown") -> torch.Tensor:
        """Read only the position parameter's own full-shaped Adam second moment."""
        positions = gaussian_model.positions
        for optimizer_config in getattr(gaussian_model, "optimizers", None) or []:
            optimizer = optimizer_config["optimizer"]
            for param_group in optimizer.param_groups:
                for parameter in param_group["params"]:
                    if parameter is not positions:
                        continue
                    second_moment = optimizer.state.get(parameter, {}).get("exp_avg_sq")
                    if not isinstance(second_moment, torch.Tensor):
                        return self._missing_gradient(layer_id, "gradient_ema", "missing second moment", positions)
                    if second_moment.shape != positions.shape:
                        return self._missing_gradient(layer_id, "gradient_ema", "shape mismatch", positions)
                    return second_moment.detach().to(torch.float32).mean(dim=-1).clamp_min(0.0).sqrt()
        return self._missing_gradient(layer_id, "gradient_ema", "position parameter not owned", positions)

    def _taminggs_component_medians(
        self,
        components: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather raw components and find global finite-positive medians over all DDP-owned positive rows.

        One padded matrix gather covers every component so normalization is
        independent of rank partitioning without adding one collective pair
        per score term.
        """
        names = tuple(components)
        row_counts = {value.numel() for value in components.values()}
        devices = {value.device for value in components.values()}
        if len(row_counts) != 1 or len(devices) != 1:
            raise RuntimeError("TamingGS-inspired proxy score components must have one row layout and device")
        local_matrix = torch.stack([components[name].reshape(-1).to(torch.float32) for name in names], dim=1)
        global_matrix = local_matrix
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            world_size = torch.distributed.get_world_size()
            local_count = torch.tensor(local_matrix.shape[0], dtype=torch.int64, device=local_matrix.device)
            gathered_counts = [torch.zeros_like(local_count) for _ in range(world_size)]
            torch.distributed.all_gather(gathered_counts, local_count)
            counts = [int(value.item()) for value in gathered_counts]
            max_count = max(counts)
            if max_count == 0:
                global_matrix = local_matrix
            else:
                padded = local_matrix.new_zeros((max_count, len(names)))
                padded[: local_matrix.shape[0]] = local_matrix
                gathered_matrices = [torch.zeros_like(padded) for _ in range(world_size)]
                torch.distributed.all_gather(gathered_matrices, padded)
                global_matrix = torch.cat(
                    [matrix[:count] for matrix, count in zip(gathered_matrices, counts)],
                    dim=0,
                )

        denominators = []
        for column in range(len(names)):
            component = global_matrix[:, column]
            positive = component[torch.isfinite(component) & (component > 0.0)]
            denominators.append(torch.median(positive) if positive.numel() else component.new_ones(()))
        return local_matrix, torch.stack(denominators)

    def _globally_normalized_taminggs_components(
        self, components: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if not components:
            return {}
        matrix, medians = self._taminggs_component_medians(components)
        normalized = _normalize_taminggs_components(matrix, medians, self.config.add.taminggs.normalization_clip)
        return {name: normalized[:, column] for column, name in enumerate(components)}

    def _normalized_taminggs_component(self, component: torch.Tensor) -> torch.Tensor:
        """Globally median-normalize one positive-only proxy component."""
        return self._globally_normalized_taminggs_components({"component": component})["component"]

    def _taminggs_score_components(
        self, selected: SelectedGaussianNodes
    ) -> tuple[dict[str, torch.Tensor], tuple[float, ...]]:
        config = self.config.add.taminggs
        weights = {
            name: getattr(config, name + "_weight")
            for name in ("current_gradient", "gradient_ema", "opacity", "scale", "visibility")
        }
        components: dict[str, list[torch.Tensor]] = {name: [] for name, weight in weights.items() if weight > 0.0}
        for layer_id in selected.layer_ids:
            model = selected.gaussians_nodes[layer_id]
            row_count = selected.layer_num_gaussians[layer_id]
            for name, values in components.items():
                if name == "current_gradient":
                    value = self._position_gradient(layer_id, model)
                elif name == "gradient_ema":
                    value = self._position_gradient_ema(model, layer_id)
                elif name == "opacity":
                    value = model.get_densities().detach().reshape(-1).to(torch.float32)
                elif name == "scale":
                    # Explicit product: Tensor.prod uses an NVRTC-jitted kernel that fails on unsupported archs.
                    value = cast(
                        torch.Tensor, math.prod(model.get_scales().detach().to(torch.float32).clamp_min(0.0).unbind(-1))
                    )
                else:
                    value = torch.zeros(row_count, dtype=torch.float32, device=model.positions.device)
                    if layer_id in self.invisible_steps:
                        counter = self.invisible_steps[layer_id]
                        if not isinstance(counter, nn.UninitializedParameter) and counter.shape == (row_count,):
                            value = torch.reciprocal(1.0 + counter.detach().to(torch.float32).clamp_min(0.0))
                values.append(value)
        device = next(
            (selected.gaussians_nodes[layer_id].positions.device for layer_id in selected.layer_ids), self.binoms.device
        )
        return (
            {
                name: torch.cat(values) if values else torch.empty(0, dtype=torch.float32, device=device)
                for name, values in components.items()
            },
            tuple(weights[name] for name in components),
        )

    def _taminggs_source_weights(self, selected: SelectedGaussianNodes) -> dict[str, torch.Tensor]:
        """Build globally normalized owner-local sampling weights."""
        components, coefficients = self._taminggs_score_components(selected)
        matrix, medians = self._taminggs_component_medians(components)
        config = self.config.add.taminggs
        score = _finish_taminggs_scores(
            matrix,
            medians,
            coefficients,
            config.normalization_clip,
            config.minimum_source_weight,
            enable_torch_compile=matrix.is_cuda,
        )
        return {
            layer_id: score[
                selected.layer_offsets[layer_id] : selected.layer_offsets[layer_id]
                + selected.layer_num_gaussians[layer_id]
            ]
            for layer_id in selected.layer_ids
        }

    def _taminggs_addition_weights(
        self, selected: SelectedGaussianNodes, carried: Mapping[str, torch.Tensor] | None
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        config = self.config.add.taminggs
        sizes = tuple(selected.layer_num_gaussians[layer_id] for layer_id in selected.layer_ids)
        if carried is None:
            components, coefficients = self._taminggs_score_components(selected)
            matrix, medians = self._taminggs_component_medians(components)
            # Reuse the scoring opacity when enabled; eligibility never changes the global median population.
            opacity = components.get("opacity")
            if opacity is None:
                opacity = selected.get_densities().detach().reshape(-1).to(device=matrix.device, dtype=torch.float32)
            score, masses = _finish_taminggs_addition_scores(
                matrix,
                medians,
                coefficients,
                config.normalization_clip,
                config.minimum_source_weight,
                opacity,
                self.config.opacity_threshold,
                sizes,
                enable_torch_compile=matrix.is_cuda,
            )
        else:
            # Relocation can change opacity even when the carried score retains its row correspondence.
            opacity = selected.get_densities().detach().reshape(-1).to(torch.float32)
            weights = (
                torch.cat([carried[layer_id] for layer_id in selected.layer_ids]) if sizes else opacity.new_empty(0)
            )
            score, masses = _mask_taminggs_addition_weights(
                weights,
                opacity,
                self.config.opacity_threshold,
                sizes,
                enable_torch_compile=opacity.is_cuda,
            )
        return (
            {
                layer_id: score[
                    selected.layer_offsets[layer_id] : selected.layer_offsets[layer_id]
                    + selected.layer_num_gaussians[layer_id]
                ]
                for layer_id in selected.layer_ids
            },
            dict(zip(selected.layer_ids, masses)),
        )

    def _validate_variant_config(self) -> None:
        unfixed_track_local_layers = (
            set(self.config.relocate.same_track_layer_ids)
            - set(self.config.exclude_layer_ids)
            - set(self.config.add.fixed_count_layer_ids)
            - set(self.config.independent_layer_max_n_gaussians)
        )
        if unfixed_track_local_layers:
            raise ValueError(
                "TamingGS-inspired proxy co-scheduled saliency requires same-track relocation layers "
                "to have fixed counts: "
                f"{sorted(unfixed_track_local_layers)}"
            )

    def _initialize_variant_state(self, trainer_config: TrainerConfig) -> None:
        self._taminggs_training_world_size = trainer_config.world_size
        self._taminggs_missing_input_warnings: set[tuple[str, str, str]] = set()
        self._taminggs_no_growth_warning_emitted = False
        # Checkpoint the global schedule anchor and each rank's original
        # ownership. Per-row saliency is derived on demand from model and
        # optimizer state rather than retained in another row-sized buffer.
        self.register_buffer("_taminggs_initial_count", torch.tensor(-1, dtype=torch.int64), persistent=True)
        self.register_buffer(
            "_taminggs_initial_counts_by_rank",
            torch.full((trainer_config.world_size,), -1, dtype=torch.int64),
            persistent=True,
        )

    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        names = (
            "_taminggs_initial_count",
            "_taminggs_initial_counts_by_rank",
        )
        missing_taminggs_state = [prefix + name for name in names if prefix + name not in state_dict]
        if missing_taminggs_state:
            raise RuntimeError(
                "Cannot enable the TamingGS-inspired MCMC proxy while loading a checkpoint that lacks its "
                "population-allocation state. Start a fresh proxy run; missing keys: "
                f"{missing_taminggs_state}"
            )
        loaded_rank_counts = state_dict[prefix + "_taminggs_initial_counts_by_rank"]
        if not isinstance(loaded_rank_counts, torch.Tensor):
            raise RuntimeError("TamingGS-inspired proxy rank-local population state must be a tensor")
        if loaded_rank_counts.ndim != 1 or loaded_rank_counts.numel() == 0:
            raise RuntimeError("TamingGS-inspired proxy rank-local population state must be a nonempty vector")
        # Validation/export can use a different GPU count. Preserve the saved
        # allocation anchors; enforce training compatibility at the first step.
        self._taminggs_initial_counts_by_rank = self._taminggs_initial_counts_by_rank.new_empty(
            loaded_rank_counts.shape
        )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def on_train_step_start(self) -> None:
        if self._taminggs_initial_counts_by_rank.numel() != self._taminggs_training_world_size:
            raise RuntimeError(
                "Cannot resume the TamingGS-inspired proxy with a different world size: checkpoint has "
                f"{self._taminggs_initial_counts_by_rank.numel()} ranks, current run has "
                f"{self._taminggs_training_world_size}"
            )
        super().on_train_step_start()

    def _initialize_population(
        self, gaussians_nodes: TypedModuleDict[BaseGaussianModel], collective_device: torch.device
    ) -> None:
        if int(self._taminggs_initial_count.item()) < 0 and self._taminggs_eligible_population_is_materialized(
            gaussians_nodes, collective_device
        ):
            selected = self._addition_selected_nodes(gaussians_nodes)
            local_initial_count = sum(selected.layer_num_gaussians.values())
            initial_count = local_initial_count
            initial_counts_by_rank = torch.tensor(
                [local_initial_count],
                dtype=torch.int64,
                device=collective_device,
            )
            if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                local_count = torch.tensor(local_initial_count, dtype=torch.int64, device=collective_device)
                gathered_counts = [torch.zeros_like(local_count) for _ in range(torch.distributed.get_world_size())]
                torch.distributed.all_gather(gathered_counts, local_count)
                initial_counts_by_rank = torch.stack(gathered_counts)
                initial_count = int(initial_counts_by_rank.sum().item())
            if initial_counts_by_rank.shape != self._taminggs_initial_counts_by_rank.shape:
                raise RuntimeError(
                    "TamingGS-inspired proxy allocation world size changed after strategy construction: "
                    f"expected {self._taminggs_initial_counts_by_rank.numel()}, got {initial_counts_by_rank.numel()}"
                )
            if initial_count > self._max_n_gaussians:
                log.warning(
                    "TamingGS initial eligible population exceeds the configured growth budget; "
                    "preserving initialization with no scheduled population expansion: "
                    "initial=%d, configured_budget=%d, effective_limit=%d",
                    initial_count,
                    self._max_n_gaussians,
                    initial_count,
                )
            if initial_count == 0 and self._max_n_gaussians > 0:
                raise ValueError("TamingGS-inspired proxy addition requires at least one eligible Gaussian donor")
            if initial_count < self._max_n_gaussians:
                self._taminggs_schedule_events()
            self._taminggs_initial_count.fill_(initial_count)
            self._taminggs_initial_counts_by_rank.copy_(initial_counts_by_rank)

    @torch.no_grad()
    def update_prepared_visibility(
        self,
        *,
        visibility: torch.Tensor,
        gaussians_nodes: TypedModuleDict[BaseGaussianModel],
    ) -> None:
        """Accumulate one sample's rank-symmetric visibility union once it resolves; the counters advance once per
        optimizer step, at batch end."""
        if not self._should_track_visibility():
            return
        self._accumulate_visibility(visibility.detach().reshape(-1).float(), gaussians_nodes)

    def _should_track_visibility(self) -> bool:
        return self._relocation_uses_visibility() or self._strict_visibility()

    def _strict_visibility(self) -> bool:
        return self.config.add.taminggs.visibility_weight > 0.0

    def _visibility_counter_cap(self) -> int:
        if self._relocation_uses_visibility():
            return super()._visibility_counter_cap()
        if self._strict_visibility():
            return _TAMINGGS_VISIBILITY_COUNTER_CAP
        return super()._visibility_counter_cap()

    def _co_scheduled_source_weights(
        self, due_operations: tuple[_TopologyMutation, ...], gaussians_nodes: TypedModuleDict[BaseGaussianModel]
    ) -> dict[str, torch.Tensor] | None:
        if any(config is self.config.relocate for config, _ in due_operations) and any(
            config is self.config.add for config, _ in due_operations
        ):
            return self._taminggs_source_weights(self._addition_selected_nodes(gaussians_nodes))
        return None

    def _validate_reindex_values(self, values: Mapping[str, torch.Tensor] | None) -> None:
        pass

    def _relocate_shared_pool(
        self, selected: SelectedGaussianNodes, reindexed_values: dict[str, torch.Tensor] | None
    ) -> int:
        weights = self._taminggs_source_weights(selected)
        if reindexed_values is not None and set(reindexed_values) - set(selected.layer_ids):
            raise ValueError("reindex values must belong to the shared population")
        return self._relocate_pool(selected, taminggs_source_weights=weights, reindex_values_by_owner=reindexed_values)

    def _validate_addition_weights(self, values: Mapping[str, torch.Tensor] | None) -> None:
        pass

    def _add_shared_pool(
        self,
        selected: SelectedGaussianNodes,
        cap: int,
        global_step: int | None,
        weights: Mapping[str, torch.Tensor] | None,
    ) -> None:
        self._add_to_pool(selected, cap, use_taminggs=True, global_step=global_step, source_weights_by_owner=weights)

    def _addition_target(
        self,
        selected_gaussian_nodes: SelectedGaussianNodes,
        cap: int,
        current_num_gaussians: int,
        use_taminggs: bool,
        global_step: int | None,
        source_weights_by_owner: Mapping[str, torch.Tensor] | None,
    ) -> tuple[int, dict[str, Any]]:
        if not use_taminggs:
            return super()._addition_target(
                selected_gaussian_nodes, cap, current_num_gaussians, False, global_step, source_weights_by_owner
            )
        gaussians_nodes = selected_gaussian_nodes.gaussians_nodes
        taminggs_kwargs: dict[str, Any] = {}
        if global_step is None:
            raise ValueError("TamingGS-inspired proxy addition requires the current global_step")
        source_weights, owner_masses = self._taminggs_addition_weights(selected_gaussian_nodes, source_weights_by_owner)
        local_growth = self._taminggs_local_growth_quota(
            global_step=global_step,
            local_count=current_num_gaussians,
            local_score_statistics=self._taminggs_local_score_statistics(gaussians_nodes, source_weights, owner_masses),
        )
        target_num_gaussians = current_num_gaussians + local_growth
        taminggs_kwargs["source_weights_by_owner"] = source_weights
        return target_num_gaussians, taminggs_kwargs


BaseGaussianStrategy.register_to_gaussian_strategy_factory("mcmc", MCMCStrategy)
BaseGaussianStrategy.register_to_gaussian_strategy_factory("taminggs_mcmc", TamingGSMCMCStrategy)
