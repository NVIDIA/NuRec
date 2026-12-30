# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The convergence tracker wired into the Gaussian training system: the glue object and its factory.

The Gaussian system calls, per training step: ``before_optimizer_step`` (after the backward: records each tracked
layer's row count and the camera render's projected radii), ``note_layer_visibility`` (inside the system's
visibility-union loop, whatever the optimizer), ``after_step`` (before the strategy moves rows: every tracked layer
folds the step's contribution) and ``after_strategy`` (after the strategy: each tracked layer's rows are checked
against the model and every ``refresh_steps`` the trackers refresh their tags and the donor gate's counters are read);
``close`` at the end of training. The glue registers the MCMC strategy's three row listeners and carries every tracker
through each reorder, relocation and addition as it happens; a reorder between ``before_optimizer_step`` and
``after_step`` (the checkpoint-time sort) is applied to the step's masks and radii too.

On the kernel fold path (CUDA, ``NUREC_TRACKER_FOLD`` unset) every tracked layer is folded in one launch per eight
layers (``fold_layers_fused``), the opacity computed inside the launch as ``torch.sigmoid`` of the density logits. On
the torch path (CPU, ``NUREC_TRACKER_FOLD=torch``, or a tracked layer whose opacity is not the sigmoid of its density
logits) each layer is folded by ``ConvergenceTracker.fold_contribution``; both paths give the same averages and tags
bitwise, so the warm-up cull, which judges and ranks rows by the average alone, decides the same on either.

The tag donor gate (``donor_from_step``) is built here and installed by the system as the strategy's source-ineligible
provider; the warm-up cull reads the contribution average through :meth:`ConvergenceTracking.contribution`, which the
system installs on the strategy with :attr:`ConvergenceTracking.restart_reason`. Every read of the system
goes through :class:`TrackedSystem` (implemented for the live system by :class:`LiveSystem`), so the tests' fake
reads exactly what the system would be asked. The design is summarised in the design note
``convergence-tracker.md``, kept with the repository's design proposals (not part of the open-source release).
"""

from __future__ import annotations

import logging
import os

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol

import torch

from torch import Tensor

from nurec.config.systems import ConvergenceTrackerConfig
from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCRowRelocation, MCMCStrategy
from nurec.systems.convergence_tracker import (
    FOLD_BACKEND_ENV,
    FOLD_BACKENDS,
    ConvergenceTracker,
    ConvergenceTrackerError,
    FoldBackend,
    FusedFoldInput,
    fold_layers_fused,
    select_fold_backend,
)
from nurec.systems.tag_donor_gate import (
    TagDonorGate,
    check_donor_layers,
    check_layers,
    donor_rules,
    excluded_share,
    window_counts,
)
from nurec.utils.render_meta_keys import RADII_PER_ROW_KEY


log = logging.getLogger(__name__)

# The checkpoint key of the tracking's state (GaussiansSystem.on_save_checkpoint and on_load_checkpoint). The artifact's
# optimizer strip drops it with the other training-only state (nurec/utils/io/checkpoint.py, strip_optimizer_state).
CONVERGENCE_TRACKER_CHECKPOINT_KEY = "system.convergence_tracker"
CHECKPOINT_VERSION = 1
# The tracker leaves that shape the saved state: a resume under other values starts the tracker afresh.
STATE_LEAVES = ("window_steps", "refresh_steps", "warmup_steps", "dead_opacity", "contribution_low_quantile")


class ConvergenceTrackingError(ConvergenceTrackerError):
    """The tracking glue found the system, the strategy or the call order not as its contract needs."""


# ------------------------------------------------------------------------------------------- what is read
class TrackedSystem(Protocol):
    """Every read the tracking makes of the training system (see :class:`LiveSystem` for where each comes from)."""

    def tracker_config(self) -> ConvergenceTrackerConfig | None: ...

    def world_size(self) -> int: ...

    def strategy(self) -> Any: ...

    def layer_ids(self) -> tuple[str, ...]: ...

    def rendered_layer_ids(self) -> tuple[str, ...]: ...

    def layer_rows(self, layer: str) -> int: ...

    def layer_density_logits(self, layer: str) -> Tensor: ...

    def layer_opacity(self, layer: str) -> Tensor: ...

    def layer_opacity_is_sigmoid(self, layer: str) -> bool: ...

    def log_scalar(self, name: str, value: float) -> None: ...

    def keep_camera_rendering_meta(self) -> None: ...

    def camera_radii(self) -> Tensor | None: ...

    def camera_radii_per_row(self) -> Tensor | None: ...

    def release_camera_rendering_meta(self) -> None: ...

    def fixed_camera_render_enabled(self) -> bool: ...

    def controller_distillation_steps(self) -> dict[str, int]: ...

    def device(self) -> torch.device: ...

    def global_step(self) -> int: ...


class LiveSystem:
    """:class:`TrackedSystem` over a live ``GaussiansSystem``: the only place that knows the system's attributes.

    Reads, by method: ``tracker_config`` = ``system.config.convergence_tracker`` (None when the config type has no such
    block); ``world_size`` = ``system.trainer_config.world_size``; ``strategy`` = ``system.model.gaussians_strategy``;
    ``layer_ids`` = ``system.model.gaussians_nodes`` keys in order; ``rendered_layer_ids`` =
    ``system.model.get_gaussians_node_ids()`` (the render and visibility order); per layer
    ``node.get_num_gaussians()``, ``node.densities``, ``node.get_densities(preactivation=False)``, and its class's
    method and ``node.density_activation``'s type (``layer_opacity_is_sigmoid``); ``system.log`` (the donor gate's
    excluded share, when ``system.logger_enabled``); the camera renderer ``system.model._renderer_for_sensor(True)``:
    its ``keep_rendering_meta`` and ``keep_radii_per_row`` (set to True), ``last_rendering_meta["radii"]`` and
    ``last_rendering_meta["radii_per_row"]``, and ``last_rendering_meta`` set to None once a step is folded (unless its
    ``config.absgrad`` is on); ``system.cached_config.fixed_camera_render.enabled``; the
    ``controller_distillation_steps`` of each block in ``system.model.config.post_processing``; ``system.device``,
    ``system.global_step``.
    """

    def __init__(self, system: Any) -> None:
        self._system = system

    def tracker_resume_state(self) -> Mapping[str, Any] | None:
        """The tracking state of the checkpoint a resumed run loaded (``GaussiansSystem.on_load_checkpoint``), or
        None."""
        state = getattr(self._system, "_convergence_tracker_resume_state", None)
        return state if isinstance(state, Mapping) else None

    def tracker_config(self) -> ConvergenceTrackerConfig | None:
        block = getattr(self._system.config, "convergence_tracker", None)
        if block is not None and not isinstance(block, ConvergenceTrackerConfig):
            raise TypeError(f"system.convergence_tracker is a {type(block).__name__}, not a ConvergenceTrackerConfig")
        return block

    def world_size(self) -> int:
        return int(self._system.trainer_config.world_size)

    def strategy(self) -> Any:
        return self._system.model.gaussians_strategy

    def _node(self, layer: str) -> Any:
        return self._system.model.gaussians_nodes[layer]

    def layer_ids(self) -> tuple[str, ...]:
        return tuple(self._system.model.gaussians_nodes.keys())

    def rendered_layer_ids(self) -> tuple[str, ...]:
        return tuple(self._system.model.get_gaussians_node_ids())

    def layer_rows(self, layer: str) -> int:
        return int(self._node(layer).get_num_gaussians())

    def layer_density_logits(self, layer: str) -> Tensor:
        densities: Tensor = self._node(layer).densities
        return densities

    def layer_opacity(self, layer: str) -> Tensor:
        opacity: Tensor = self._node(layer).get_densities(preactivation=False)
        return opacity

    def layer_opacity_is_sigmoid(self, layer: str) -> bool:
        """The node's ``get_densities(preactivation=False)`` is the base model's (``density_activation`` of
        ``densities``) and its activation the forward sigmoid (``SigmoidActivation``, whose function is
        ``torch.sigmoid``)."""
        from nurec.models.gaussians.gaussians_model import BaseGaussianModel  # noqa: PLC0415  (the model, on demand)
        from nurec.models.utils import SigmoidActivation  # noqa: PLC0415

        node = self._node(layer)
        activation = getattr(node, "density_activation", None)
        return (
            type(node).get_densities is BaseGaussianModel.get_densities
            and type(activation) is SigmoidActivation
            and not activation.inverse
        )

    def log_scalar(self, name: str, value: float) -> None:
        if bool(getattr(self._system, "logger_enabled", False)):
            self._system.log(name, float(value), prog_bar=False)

    def _camera_renderer(self) -> Any:
        return self._system.model._renderer_for_sensor(True)

    def keep_camera_rendering_meta(self) -> None:
        """The camera renderer keeps its rendering meta (whatever ``model.renderer.absgrad`` says) and, in it, its own
        per-row reduction of the radii (``radii_per_row``), which the fold reads instead of reducing them again."""
        renderer = self._camera_renderer()
        if not all(
            hasattr(renderer, name) for name in ("keep_rendering_meta", "last_rendering_meta", "keep_radii_per_row")
        ):
            raise ConvergenceTrackingError(
                f"the camera renderer ({type(renderer).__name__}) cannot keep its rendering meta and per-row radii; the "
                "tracker reads the projected radii from the gsplat renderer's last_rendering_meta"
            )
        renderer.keep_rendering_meta = True
        renderer.keep_radii_per_row = True

    def _camera_meta(self) -> Mapping[str, Any] | None:
        meta: Mapping[str, Any] | None = getattr(self._camera_renderer(), "last_rendering_meta", None)
        return meta

    def camera_radii(self) -> Tensor | None:
        meta = self._camera_meta()
        return None if meta is None else meta.get("radii")

    def camera_radii_per_row(self) -> Tensor | None:
        meta = self._camera_meta()
        return None if meta is None else meta.get(RADII_PER_ROW_KEY)

    def release_camera_rendering_meta(self) -> None:
        """Drop the camera render's meta once the tracker has read it. gsplat's meta holds every per-Gaussian and
        per-intersection buffer of the render (75 MiB after the cull, 311 MiB at car2sim_15k's 5 M-row start); kept, it
        would stay alive through the strategy's relocation and addition and the next step's rasterization, where step
        memory peaks. With ``absgrad`` on the densification strategy reads the meta's gradients itself, so it stays."""
        renderer = self._camera_renderer()
        if not bool(getattr(getattr(renderer, "config", None), "absgrad", False)):
            renderer.last_rendering_meta = None

    def fixed_camera_render_enabled(self) -> bool:
        return bool(self._system.cached_config.fixed_camera_render.enabled)

    def controller_distillation_steps(self) -> dict[str, int]:
        blocks = getattr(self._system.model.config, "post_processing", None) or {}
        return {
            str(name): int(block.controller_distillation_steps)
            for name, block in blocks.items()
            if getattr(block, "controller_distillation_steps", None) is not None
        }

    def device(self) -> torch.device:
        return torch.device(self._system.device)

    def global_step(self) -> int:
        return int(self._system.global_step)


class StrategyView(Protocol):
    """What the glue reads of the strategy after construction (the MCMC strategy in a run)."""

    def add_row_permutation_listener(self, listener: Callable[[dict[str, Tensor]], None]) -> None: ...

    def add_row_relocation_listener(self, listener: Callable[[MCMCRowRelocation], None]) -> None: ...

    def add_row_addition_listener(self, listener: Callable[[MCMCAdditionEvent], None]) -> None: ...


# ------------------------------------------------------------------------------------------- small helpers
def renderer_reduced_radii(raw: Tensor, per_row: Tensor | None) -> Tensor:
    """The renderer's own per-row reduction of ``raw`` (its meta's ``radii_per_row``: ``raw.amax(dim=-1).reshape(-1)``)
    after host checks against ``raw``; refused when the renderer kept none."""

    if per_row is None:
        raise ConvergenceTrackingError(
            f"the camera renderer's kept meta holds no {RADII_PER_ROW_KEY} (it keeps one only while "
            "keep_radii_per_row and keep_rendering_meta are set)"
        )
    if raw.ndim > 1 and raw.shape[-1] != 2:
        raise ConvergenceTrackingError(
            f"camera radii of shape {tuple(raw.shape)}: expected a trailing per-axis extent of size 2"
        )
    rows = int(raw.numel()) // (2 if raw.ndim > 1 else 1)
    if per_row.ndim != 1 or int(per_row.numel()) != rows or per_row.dtype != raw.dtype or per_row.device != raw.device:
        raise ConvergenceTrackingError(
            f"the renderer's {RADII_PER_ROW_KEY} ({tuple(per_row.shape)}, {per_row.dtype}, {per_row.device}) is not "
            f"the per-row reduction of the camera radii ({tuple(raw.shape)}, {raw.dtype}, {raw.device})"
        )
    return per_row


def resolve_device(device: torch.device) -> torch.device:
    """The system's device with its index: a bare ``cuda`` becomes the current CUDA device."""

    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        if not torch.cuda.is_available():
            raise ConvergenceTrackingError(f"device {device} asks for CUDA, but no CUDA device is available")
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


# ------------------------------------------------------------------------------------------------ the glue
class ConvergenceTracking:
    """Feeds the per-layer trackers from the training system, carries them through the strategy's row events and
    refreshes them on cadence.

    Built by :func:`create_convergence_tracking`; the constructor takes every collaborator so the tests can hand in
    fakes. *untracked_layers* are the model's layers the tracker leaves out (``convergence_tracker.layers``): their
    visibility is accepted and not folded. *fold_backend* None picks ``select_fold_backend(device)``. *restart_reason*
    says why a resumed run's trackers restarted instead of restoring the checkpoint's state (None when they restored or
    started with the run).
    """

    def __init__(
        self,
        *,
        config: ConvergenceTrackerConfig,
        system: TrackedSystem,
        trackers: Mapping[str, ConvergenceTracker],
        device: torch.device,
        fold_backend: FoldBackend | None = None,
        untracked_layers: tuple[str, ...] = (),
        restart_reason: str | None = None,
    ) -> None:
        self._config = config
        self._restart_reason = restart_reason
        self._system = system
        self._layers: tuple[str, ...] = tuple(trackers)
        if not self._layers:
            raise ConvergenceTrackingError("no Gaussian layers to track")
        self._untracked: tuple[str, ...] = tuple(untracked_layers)
        overlap = sorted(set(self._untracked) & set(self._layers))
        if overlap:
            raise ConvergenceTrackingError(f"layers {overlap} are both tracked and untracked")
        self._trackers: dict[str, ConvergenceTracker] = dict(trackers)
        self._device = device

        # The per-step fold's implementation: one fused launch on CUDA (select_fold_backend) unless forced.
        backend = select_fold_backend(device) if fold_backend is None else fold_backend
        if backend not in FOLD_BACKENDS:
            raise ConvergenceTrackingError(f"fold backend {backend!r} is not one of {FOLD_BACKENDS}")
        if backend == "kernel" and device.type != "cuda":
            raise ConvergenceTrackingError(f"the fold kernels need a CUDA device, the tracker is on {device}")
        if backend == "kernel":
            other = [layer for layer in self._layers if not system.layer_opacity_is_sigmoid(layer)]
            if other:
                raise ConvergenceTrackingError(
                    f"the kernel fold computes the opacity as torch.sigmoid of the density logits, but the opacity of "
                    f"{other} is not that; fold on the torch path ({FOLD_BACKEND_ENV}=torch)"
                )
            from nurec.libs.convergence_tracker import bindings as fold_kernels  # noqa: PLC0415  (loaded only on CUDA)

            fold_kernels._extension()  # a missing or broken extension fails here, not at the first step
        self._fold_backend: FoldBackend = backend
        log.info(
            "Convergence tracker: per-step fold on the %s path (%s=%r)",
            backend,
            FOLD_BACKEND_ENV,
            os.environ.get(FOLD_BACKEND_ENV),
        )
        # The fused fold launches so far.
        self._fused_launches = 0

        # Per-step state between before_optimizer_step and after_step.
        self._pending = False
        self._step_rows: dict[str, int] = {}
        self._visibility: dict[str, Tensor] = {}
        self._visibility_order: list[str] = []
        self._pending_orders: dict[str, Tensor] = {}
        self._structural_while_pending: set[str] = set()
        self._step_radii: Tensor | None = None
        self._step_radii_per_row: Tensor | None = None

        self._updates_since_refresh = 0
        self._updates_total = 0
        self._refreshes = 0
        self._last_refresh_step: int | None = None
        self._closed = False
        # The tag donor gate (None unless config.donor_from_step) and the strategy counters read at each refresh.
        self._donor_gate: TagDonorGate | None = None
        self._donor_totals: dict[str, dict[str, int]] = {}

    # Reads.

    @property
    def layers(self) -> tuple[str, ...]:
        return self._layers

    @property
    def fold_backend(self) -> FoldBackend:
        """``kernel`` (the fused fold on CUDA) or ``torch``."""

        return self._fold_backend

    def tracker(self, layer: str) -> ConvergenceTracker:
        return self._trackers[layer]

    def contribution(self, layer: str) -> Tensor | None:
        """The warm-up cull's ranking value: ``layer``'s contribution average over its current rows (NaN for a row
        appended in this batch end, which the tracker has not folded yet), or None for a layer it does not track. The
        system installs this method on the strategy (``MCMCStrategy.set_cull_signal_provider``)."""

        tracker = self._trackers.get(layer)
        if tracker is None:
            return None
        with torch.no_grad():
            return tracker.contribution_for_readers()

    @property
    def restart_reason(self) -> str | None:
        """Why a resumed run's trackers restarted instead of restoring the checkpoint's state (no tracker state in the
        checkpoint, or one that does not fit this run), or None when they restored it or started with the run. The
        warm-up cull refuses a resume inside its warm-up when this is set."""

        return self._restart_reason

    @property
    def donor_gate(self) -> TagDonorGate | None:
        """The tag donor gate, or None when ``donor_from_step`` is unset."""

        return self._donor_gate

    def set_donor_gate(self, gate: TagDonorGate) -> None:
        if self._donor_gate is not None:
            raise ConvergenceTrackingError("the tag donor gate is already set")
        self._donor_gate = gate

    @property
    def fused_launches(self) -> int:
        """The fused fold launches so far (0 on the torch path)."""

        return self._fused_launches

    @property
    def refreshes(self) -> int:
        return self._refreshes

    def _read_donors(self) -> None:
        """At a refresh: per gated layer, the strategy's donor counters since the previous refresh, read back once per
        gated layer, and the excluded share of the live rows over the window's passes logged as
        ``convergence/<layer>_donor_excluded_share`` (when the window had a pass)."""

        gate = self._donor_gate
        if gate is None or not gate.acting:
            return
        for layer, total in gate.totals(self._layers).items():
            window = window_counts(total, self._donor_totals.get(layer))
            self._donor_totals[layer] = total
            share = excluded_share(window)
            if share is not None:
                self._system.log_scalar(f"convergence/{layer}_donor_excluded_share", share)

    # The checkpoint.

    def state_dict(self) -> dict[str, Any]:
        """The state a resumed run restores, saved under :data:`CONVERGENCE_TRACKER_CHECKPOINT_KEY`: every tracker's
        state in its layer's current row order, and the glue's refresh counters.

        The system writes it in ``on_save_checkpoint``, after ``notify_before_checkpoint_capture`` ran the checkpoint's
        Morton sort, whose reorder the strategy's permutation listener has already applied to the trackers: the rows
        are in the order of the saved parameters. A step checkpoint is written by a callback Lightning runs before the
        system's batch end, so that step is recorded but not folded (``step_pending``) and its fold is not in the
        state: the resumed run starts after that step without its batch end, for the tracker as for the strategy.
        """

        return {
            "version": CHECKPOINT_VERSION,
            "leaves": {name: getattr(self._config, name) for name in STATE_LEAVES},
            "layers": list(self._layers),
            "trackers": {layer: tracker.state_dict() for layer, tracker in self._trackers.items()},
            "updates_since_refresh": self._updates_since_refresh,
            "updates_total": self._updates_total,
            "refreshes": self._refreshes,
            "last_refresh_step": self._last_refresh_step,
            "step_pending": self._pending,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore :meth:`state_dict` into trackers built over the checkpoint's rows (checked by
        :func:`resume_state_mismatch` first). The donor gate rebuilds its masks from the restored tags. The strategy's
        donor counters are not checkpointed, so the window the next refresh logs starts at the resume."""

        for layer, tracker in self._trackers.items():
            tracker.load_state_dict(state["trackers"][layer])
        self._updates_since_refresh = int(state["updates_since_refresh"])
        self._updates_total = int(state["updates_total"])
        self._refreshes = int(state["refreshes"])
        self._last_refresh_step = None if state["last_refresh_step"] is None else int(state["last_refresh_step"])
        self._donor_totals = {}

    # The row listeners.

    def attach(self, strategy: StrategyView) -> None:
        """Register the three row listeners that carry the trackers through the strategy's row events."""

        strategy.add_row_permutation_listener(self.rows_permuted)
        strategy.add_row_relocation_listener(self.rows_relocated)
        strategy.add_row_addition_listener(self.rows_added)

    def rows_permuted(self, orders: Mapping[str, Tensor]) -> None:
        """A reorder (``new = old[order]``) of each named layer. While a step is pending the order is also kept for
        ``after_step``, which applies it to the step's masks and radii."""

        for layer, order in orders.items():
            tracker = self._trackers.get(layer)
            if tracker is None:
                continue
            tracker.rows_permuted(order)
            if self._pending:
                index = order.detach().to(self._device, torch.int64).reshape(-1)
                previous = self._pending_orders.get(layer)
                self._pending_orders[layer] = index if previous is None else previous[index]

    def rows_relocated(self, relocation: MCMCRowRelocation) -> None:
        """A relocation plan (or the warm-up cull): each tracked layer it covers keeps its kept rows in order and
        appends one fresh row per appended source; the result must be the layer's row count."""

        sources = relocation.appended_sources_by_layer
        for layer, keep in relocation.keep_by_layer.items():
            tracker = self._trackers.get(layer)
            if tracker is None:
                continue
            if layer not in sources:
                raise ConvergenceTrackingError(f"the relocation names a keep mask of layer {layer!r} but no sources")
            tracker.rows_relocated(keep, int(sources[layer].numel()), relocation.step)
            self._check_rows_after(layer, "a relocation")
        self._note_structural(relocation.keep_by_layer)

    def rows_added(self, event: MCMCAdditionEvent) -> None:
        """An addition: each tracked pool layer keeps its rows and appends its children (the layer's growth)."""

        for layer in event.layer_ids:
            tracker = self._trackers.get(layer)
            if tracker is None:
                continue
            before = int(event.rows_before[layer])
            if before != tracker.rows:
                raise ConvergenceTrackingError(
                    f"layer {layer!r}: the addition's pool counted {before} rows, the tracker holds {tracker.rows} (a "
                    "row change nobody reported)"
                )
            grown = self._system.layer_rows(layer) - before
            if grown < 0:
                raise ConvergenceTrackingError(f"layer {layer!r} shrank from {before} rows in an addition")
            tracker.rows_added(grown, event.step)
        self._note_structural(event.layer_ids)

    def _check_rows_after(self, layer: str, event: str) -> None:
        tracked, held = self._trackers[layer].rows, self._system.layer_rows(layer)
        if tracked != held:
            raise ConvergenceTrackingError(
                f"layer {layer!r}: after {event} the tracker holds {tracked} rows, the model {held}"
            )

    def _note_structural(self, layers: Iterable[str]) -> None:
        if self._pending:
            self._structural_while_pending.update(layer for layer in layers if layer in self._trackers)

    # The per-step path.

    def before_optimizer_step(self) -> None:
        """Record each tracked layer's row count and this step's camera radii (the forward and backward have run, no
        batch-end callback has yet), before the optimiser step."""

        self._require_open()
        if self._pending:
            raise ConvergenceTrackingError(
                "a step is already pending: after_step was not called after the previous optimiser step"
            )
        self._step_rows = {layer: tracker.rows for layer, tracker in self._trackers.items()}
        self._step_radii = self._system.camera_radii()
        self._step_radii_per_row = self._system.camera_radii_per_row()
        self._visibility = {}
        self._visibility_order = []
        self._pending_orders = {}
        self._structural_while_pending = set()
        self._pending = True

    def note_layer_visibility(self, node_id: str, layer_vis: Tensor) -> None:
        """Keep one rendered layer's visibility mask (bool, one entry per row) for this step, in loop order."""

        if not self._pending:
            raise ConvergenceTrackingError(
                f"visibility of layer {node_id!r} handed over without a pending step (before_optimizer_step must run "
                "first in _prepare_optimizers_after_backward)"
            )
        if node_id in self._visibility:
            raise ConvergenceTrackingError(f"visibility of layer {node_id!r} handed over twice in one step")
        if layer_vis.dtype != torch.bool or layer_vis.ndim != 1:
            raise ConvergenceTrackingError(
                f"visibility of layer {node_id!r} must be a flat bool mask, got {layer_vis.dtype} "
                f"{tuple(layer_vis.shape)}"
            )
        self._visibility[node_id] = layer_vis
        self._visibility_order.append(node_id)

    def after_step(self, step: int) -> None:
        """Fold the optimiser step into every tracked layer's running average (top of ``on_train_batch_end``), then
        release the camera render's meta, which nothing reads after this point of the step; a later step without a
        camera render then finds no radii and is refused."""

        self._require_open()
        if not self._pending:
            raise ConvergenceTrackingError(f"after_step({step}) without before_optimizer_step")
        try:
            with torch.no_grad():
                self._fold(step)
        finally:
            self._pending = False
            self._step_radii = None
            self._step_radii_per_row = None
            self._visibility = {}
            self._visibility_order = []
            self._pending_orders = {}
            self._structural_while_pending = set()
            self._system.release_camera_rendering_meta()
        self._updates_since_refresh += 1
        self._updates_total += 1

    def _fold(self, step: int) -> None:
        if self._structural_while_pending:
            raise ConvergenceTrackingError(
                f"a relocation or addition moved rows of {sorted(self._structural_while_pending)} between the "
                f"optimiser step and after_step at step {step}; the strategy must run after after_step"
            )
        for layer, tracker in self._trackers.items():
            if tracker.rows != self._step_rows[layer]:
                raise ConvergenceTrackerError(
                    f"layer {layer!r}: {tracker.rows} rows after the optimiser step, {self._step_rows[layer]} before "
                    f"it (step {step}); rows changed inside the step"
                )
        if not self._visibility_order:
            raise ConvergenceTrackingError(
                f"no visibility mask was handed over at step {step}: the system's visibility-union loop did not run "
                "(the step's forward built no visibility union)"
            )
        rendered = self._system.rendered_layer_ids()
        if tuple(self._visibility_order) != tuple(rendered):
            raise ConvergenceTrackingError(
                f"visibility was handed over for {self._visibility_order}, the model renders {list(rendered)} in that "
                "order; the radii slicing needs the same layers in the same order"
            )
        unknown = sorted(set(self._visibility_order) - set(self._layers) - set(self._untracked))
        if unknown:
            raise ConvergenceTrackingError(f"visibility of layers {unknown}, which the tracker does not follow")

        raw_radii = self._step_radii
        if raw_radii is None:
            raise ConvergenceTrackingError(
                f"the camera renderer held no last_rendering_meta['radii'] when step {step} was recorded: the step made "
                "no camera render (the meta of the previous step is released once it is folded)"
            )
        # The renderer's own amax of these radii (radii_per_row), read instead of computed again.
        radii = renderer_reduced_radii(raw_radii, self._step_radii_per_row)
        counts = [int(self._visibility[layer].numel()) for layer in self._visibility_order]
        if int(radii.numel()) != sum(counts):
            raise ConvergenceTrackingError(
                f"the camera radii hold {int(radii.numel())} entries, the rendered layers {sum(counts)} rows "
                f"({dict(zip(self._visibility_order, counts))}); the tracker reads one radius per row of every rendered "
                "layer, which the packed radii layout does not give (model.renderer.packed must be false)"
            )
        radii_by_layer = dict(zip(self._visibility_order, torch.split(radii, counts), strict=True))
        # A reorder between before_optimizer_step and now carried the trackers already; carry the masks and radii.
        for layer, order in self._pending_orders.items():
            if layer in self._visibility:
                self._visibility[layer] = self._visibility[layer][order]
                radii_by_layer[layer] = radii_by_layer[layer][order]
        for layer in self._layers:
            visible = self._visibility.get(layer)
            if visible is not None and int(visible.numel()) != self._step_rows[layer]:
                raise ConvergenceTrackerError(
                    f"layer {layer!r}: visibility mask of {int(visible.numel())} entries for "
                    f"{self._step_rows[layer]} rows"
                )
        if self._fold_backend == "kernel":
            self._fold_fused(step, radii_by_layer)
        else:
            self._fold_torch(step, radii_by_layer)

    def _fold_torch(self, step: int, radii_by_layer: Mapping[str, Tensor]) -> None:
        """Each tracked layer's fold on the torch path. A layer not rendered this step (an empty node outside
        ``get_gaussians_node_ids``) is folded as an empty mask with zero radii."""

        for layer, tracker in self._trackers.items():
            visible = self._visibility.get(layer)
            if visible is None:
                rows = tracker.rows
                visible = torch.zeros(rows, dtype=torch.bool, device=self._device)
                layer_radii = torch.zeros(rows, dtype=torch.float32, device=self._device)
            else:
                layer_radii = radii_by_layer[layer]
            opacity = self._system.layer_opacity(layer).detach().reshape(-1)
            tracker.fold_contribution(step, visible, layer_radii, opacity)

    def _fold_fused(self, step: int, radii_by_layer: Mapping[str, Tensor]) -> None:
        """Every tracked layer's fold in one launch per eight layers, the opacity computed inside from the live
        density logits."""

        inputs: list[FusedFoldInput] = []
        for layer, tracker in self._trackers.items():
            visible = self._visibility.get(layer)
            layer_radii = None if visible is None else radii_by_layer[layer]
            density = self._system.layer_density_logits(layer).detach().reshape(-1)
            inputs.append(FusedFoldInput(tracker, visible, layer_radii, density))
        self._fused_launches += fold_layers_fused(step, inputs)

    def after_strategy(self, step: int) -> None:
        """After the strategy's batch-end work: check each tracked layer's rows against the model, mark the trackers
        aligned and refresh on schedule."""

        self._require_open()
        if self._pending:
            raise ConvergenceTrackingError(f"after_strategy({step}) while a step is pending: after_step was skipped")
        for layer, tracker in self._trackers.items():
            held = self._system.layer_rows(layer)
            if tracker.rows != held:
                raise ConvergenceTrackingError(
                    f"layer {layer!r} holds {held} rows, its tracker {tracker.rows}: a row change the strategy's row "
                    "listeners did not report"
                )
            tracker.mark_aligned(step)
        if step % self._config.refresh_steps == 0:
            self._refresh(step)

    def _refresh(self, step: int) -> None:
        updates = self._updates_since_refresh
        for layer, tracker in self._trackers.items():
            if tracker.updates_since_last_refresh != updates:
                raise ConvergenceTrackingError(
                    f"layer {layer!r} folded {tracker.updates_since_last_refresh} updates since its last refresh, the "
                    f"glue counted {updates}"
                )
            # The state after the strategy's step (the rows are aligned already).
            with torch.no_grad():
                opacity = self._system.layer_opacity(layer).detach().reshape(-1)
            tracker.refresh(step, opacity)
        self._read_donors()
        self._refreshes += 1
        self._updates_since_refresh = 0
        self._last_refresh_step = step

    def close(self, step: int) -> None:
        """The end of training: nothing more is folded; refused when the last optimiser step was not folded."""

        self._require_open()
        self._closed = True
        if self._pending:
            self._pending = False
            raise ConvergenceTrackingError(
                f"close({step}) found a recorded step without its after_step; the last optimiser step was not folded"
            )

    def _require_open(self) -> None:
        if self._closed:
            raise ConvergenceTrackingError("the convergence tracking is closed")


# --------------------------------------------------------------------------------------------- the factory
def tracked_layers(named: tuple[str, ...] | None, model_layers: tuple[str, ...]) -> tuple[str, ...]:
    """The layers ``convergence_tracker.layers`` tracks, in the model's order: every model layer when ``named`` is
    None. A named layer the model does not build is skipped with one warning (as for ``donor_layers``: one preset serves
    clips with and without dynamic tracks); refused when no named layer is built. A name that is no layer id of the
    model config at all (a misspelling) is refused earlier, when the full config is parsed
    (``nurec.config.systems.check_tracker_layer_names``)."""

    if named is None:
        return tuple(model_layers)
    absent = [layer for layer in named if layer not in model_layers]
    present = tuple(layer for layer in model_layers if layer in named)
    if not present:
        raise ConvergenceTrackingError(
            f"convergence_tracker.layers names {list(named)}, none of which this model builds ({list(model_layers)})"
        )
    if absent:
        log.warning(
            "convergence_tracker.layers names %s, which this model does not build (its layers %s); they are skipped",
            absent,
            list(model_layers),
        )
    return present


def create_convergence_tracking(system: Any) -> ConvergenceTracking | None:
    """The tracking object for a training system, or None when ``system.convergence_tracker`` is absent or off.

    With the block on, every missing piece is an error, never a silent skip (see :func:`build_convergence_tracking`).
    """

    access = LiveSystem(system)
    config = access.tracker_config()
    if config is None or not config.enabled:
        return None
    return build_convergence_tracking(access, config, resume_state=access.tracker_resume_state())


def resume_state_mismatch(
    state: Mapping[str, Any], config: ConvergenceTrackerConfig, layers: tuple[str, ...]
) -> str | None:
    """Why a checkpoint's tracker state cannot be restored into a run of ``config`` tracking ``layers``, or None when
    it can: another format version, other tracked layers, or other values of the leaves that shape the state
    (:data:`STATE_LEAVES`)."""

    if state.get("version") != CHECKPOINT_VERSION:
        return f"its format version is {state.get('version')!r}, this code reads {CHECKPOINT_VERSION}"
    saved_layers = tuple(state.get("layers", ()))
    if saved_layers != tuple(layers):
        return f"it tracks the layers {list(saved_layers)}, this run {list(layers)}"
    saved = state.get("leaves", {})
    changed = [
        f"{name} {saved.get(name)!r} -> {getattr(config, name)!r}"
        for name in STATE_LEAVES
        if saved.get(name) != getattr(config, name)
    ]
    if changed:
        return f"the leaves that shape it changed ({', '.join(changed)})"
    return None


def _fold_backend(system: TrackedSystem, layers: tuple[str, ...], device: torch.device) -> FoldBackend:
    """``select_fold_backend(device)``, except that a tracked layer whose opacity is not the sigmoid of its density
    logits (which the kernel computes itself) folds every layer on the torch path, with a warning."""

    backend = select_fold_backend(device)
    if backend == "kernel":
        other = [layer for layer in layers if not system.layer_opacity_is_sigmoid(layer)]
        if other:
            log.warning(
                "Convergence tracker: the opacity of %s is not torch.sigmoid of the density logits, which the kernel "
                "fold computes itself; folding every layer on the torch path",
                other,
            )
            return "torch"
    return backend


def build_convergence_tracking(
    system: TrackedSystem, config: ConvergenceTrackerConfig, *, resume_state: Mapping[str, Any] | None = None
) -> ConvergenceTracking:
    """Check the run, then build one tracker per tracked layer and the glue, attach the glue's row listeners to the
    strategy and build the donor gate.

    A resumed run (global step above 0) restores *resume_state*, the state its checkpoint saved
    (:meth:`ConvergenceTracking.state_dict`), when it fits the run (:func:`resume_state_mismatch`); otherwise, or
    without one, the tracker restarts at the resume step with a warning.

    Raises: RuntimeError for more than one rank, the fixed camera render callback or controller distillation;
    TypeError for a strategy other than MCMC; ConvergenceTrackingError for a layer setting the run cannot follow;
    ConvergenceTrackerError for a resume state over other row counts than the checkpoint's parameters.
    """

    world_size = system.world_size()
    if world_size != 1:
        raise RuntimeError(f"convergence_tracker is single-process only; this run has world_size={world_size}")
    strategy = system.strategy()
    if not isinstance(strategy, MCMCStrategy):
        raise TypeError(f"convergence_tracker follows the MCMC strategy's rows, got {type(strategy).__name__}")
    if system.fixed_camera_render_enabled():
        raise RuntimeError(
            "convergence_tracker cannot run with fixed_camera_render.enabled: its batch-end renders reuse the camera "
            "renderer whose meta holds the step's radii"
        )
    distilling = {name: steps for name, steps in system.controller_distillation_steps().items() if steps > 0}
    if distilling:
        names = ", ".join(
            f"model.post_processing.{name}.controller_distillation_steps={steps}" for name, steps in distilling.items()
        )
        raise RuntimeError(
            f"convergence_tracker cannot run with {names}: controller distillation renders without the visibility "
            "union the tracker folds (gaussians.py, training_losses)"
        )
    model_layers = system.layer_ids()
    if not model_layers:
        raise ConvergenceTrackingError("the model has no Gaussian layers to track")
    layers = tracked_layers(config.layers, model_layers)
    untracked = tuple(layer for layer in model_layers if layer not in layers)
    cull = strategy.config.warmup_cull
    if cull.enabled:
        # The config refuses a culled layer that convergence_tracker.layers leaves out when it is parsed, and the
        # strategy one this clip did not build when it is built (both before this).
        unread = [layer for layer in cull.layers if layer not in layers]
        assert not unread, f"model.strategy.warmup_cull ranks {unread} by the tracker, which tracks {list(layers)}"
    device = resolve_device(system.device())
    backend = _fold_backend(system, layers, device)
    step = system.global_step()
    mismatch = None if resume_state is None else resume_state_mismatch(resume_state, config, layers)
    restore = resume_state is not None and mismatch is None and step > 0
    restart_reason: str | None = None
    if step > 0 and not restore:
        reason = (
            "the checkpoint holds no tracker state"
            if resume_state is None
            else f"the checkpoint's tracker state is not restored: {mismatch}"
        )
        restart_reason = reason
        donor_effect = (
            ""
            if config.donor_from_step is None
            else (
                "; the donor gate excludes no row until a refresh after that rebuilds the low-contribution bit, so its "
                "exclusions differ from those of an uninterrupted run"
            )
        )
        log.warning(
            "Convergence tracker: built at global step %d (a resumed run) and %s, so it restarts here: every row "
            "counts as born at this step, the contribution averages start from zero and every row is in its warm-up "
            "for warmup_steps (%d steps)%s",
            step,
            reason,
            config.warmup_steps,
            donor_effect,
        )
    # The radii source: the camera renderer keeps its meta and per-row radii for the tracker, whatever
    # model.renderer.absgrad says.
    system.keep_camera_rendering_meta()
    rows = {layer: system.layer_rows(layer) for layer in layers}
    trackers = {layer: ConvergenceTracker(config, layer, rows[layer], step, device) for layer in layers}
    tracking = ConvergenceTracking(
        config=config,
        system=system,
        trackers=trackers,
        device=device,
        fold_backend=backend,
        untracked_layers=untracked,
        restart_reason=restart_reason,
    )
    if restore:
        assert resume_state is not None
        tracking.load_state_dict(resume_state)
        pending = bool(resume_state.get("step_pending"))
        log.info(
            "Convergence tracker: restored from the checkpoint at global step %d (%s)",
            step,
            "a step checkpoint, written before that step's batch end: its fold is not in the state"
            if pending
            else "written after the batch end",
        )
    tracking.attach(strategy)
    if config.donor_from_step is not None:
        donor_layers = check_layers(config.donor_layers, layers, "donor_layers")
        check_donor_layers(donor_layers, strategy.config, config.donor_from_step)
        exclusions = donor_rules(config.donor_exclude_rules)
        tracking.set_donor_gate(
            TagDonorGate(
                rules=exclusions,
                layers=donor_layers,
                from_step=config.donor_from_step,
                min_pool_share=config.donor_min_pool_share,
                tracker_of=tracking.tracker,
                step_provider=system.global_step,
                counts=strategy.donor_exclusion_counts,
            )
        )
        log.info(
            "Convergence tracker: tag donor gate from step %d, exclusion rules %s, minimum pool share %.3g, layers %s",
            config.donor_from_step,
            exclusions.describe(),
            config.donor_min_pool_share,
            list(donor_layers),
        )
    log.info(
        "Convergence tracker: layers %s (%s rows), refresh every %d steps, %s fold",
        list(layers),
        rows,
        config.refresh_steps,
        backend,
    )
    return tracking
