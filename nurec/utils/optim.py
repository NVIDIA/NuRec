# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# TODO: Move this file to nurec/libs/math/optim.py.

from __future__ import annotations

import contextlib
import copy
import logging
import math

from typing import Any, Callable, NotRequired, Optional, Required, Type, TypedDict, cast

import lietorch as lt
import numpy as np
import torch

from gsplat import has_adam  # type: ignore[import-not-found]
from gsplat.optimizers import SelectiveAdam as _GsplatSelectiveAdam  # type: ignore[import-not-found]
from omegaconf import DictConfig
from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import (
    ExponentialLR,
    LinearLR,
    LRScheduler,
    PolynomialLR,
    ReduceLROnPlateau,
    _warn_get_lr_called_within_step,
)
from torch.optim.optimizer import Optimizer

from nurec.config.base_schema import BaseConfigSchema
from nurec.config.optim import OptimizerConfig, SchedulerConfig
from nurec.config.trainer import TrainerConfig
from nurec.libs.pose_lm.bindings import StepWorkspace
from nurec.utils.pose_lm import (
    PoseLMRowState,
    PoseLMSettings,
    PoseLMStash,
    PoseLMUpdate,
    lm_step_row_in_place,
    select_reductions,
    select_tail,
)
from nurec.utils.trainer import (
    adjust_betas_for_batch_size,
    adjust_gamma_for_world_size,
    adjust_learning_rate_for_batch_size,
    adjust_step_for_world_size,
)


log = logging.getLogger(__name__)

# Types parameterizing optimizers / lr schedulers

LRSchedulerTypeUnion = LRScheduler | ReduceLROnPlateau


def lr_scheduler_step_update_count(
    *,
    batch_local_idx: int,
    frequency: int,
    configured_steps_per_epoch: int,
    effective_steps_per_epoch: int,
) -> int:
    """Map one effective training batch to configured scheduler updates.

    This cumulative integer mapping reaches exactly the configured scheduler
    position at the end of each shortened epoch without floating-point drift.
    Equal epoch lengths reduce to the existing modulo-frequency behavior.
    """
    if batch_local_idx < 0:
        raise ValueError(f"batch_local_idx must be non-negative, got {batch_local_idx}")
    if frequency <= 0:
        raise ValueError(f"frequency must be positive, got {frequency}")
    if configured_steps_per_epoch <= 0:
        raise ValueError(f"configured_steps_per_epoch must be positive, got {configured_steps_per_epoch}")
    if effective_steps_per_epoch <= 0:
        raise ValueError(f"effective_steps_per_epoch must be positive, got {effective_steps_per_epoch}")

    denominator = effective_steps_per_epoch * frequency
    updates_before = batch_local_idx * configured_steps_per_epoch // denominator
    updates_after = (batch_local_idx + 1) * configured_steps_per_epoch // denominator
    return updates_after - updates_before


class LRSchedulerConfigType(TypedDict, total=False):
    """A typed dictionary representing an initialized LRScheduler for consumption by PL"""

    scheduler: Required[LRSchedulerTypeUnion]
    name: str | None
    interval: str
    frequency: int
    reduce_on_plateau: bool
    monitor: str | None
    strict: bool


class OptimizerLRSchedulerConfig(TypedDict):
    """A typed dictionary representing an initialized optimizer with (optional) initialized LRScheduler for consumption by PL"""

    optimizer: Optimizer
    lr_scheduler: NotRequired[LRSchedulerConfigType]


class ParamGroupExponentialLR(ExponentialLR):
    """Apply exponential decay to one named parameter group.

    A consolidated Gaussian optimizer contains groups that previously belonged
    to independent optimizers. Only the positions optimizer carried a scheduler,
    so decaying every group on the merged optimizer would change training.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        gamma: float,
        param_group_name: str,
        last_epoch: int = -1,
    ) -> None:
        self.param_group_name = param_group_name
        self.param_group_index = self._resolve_param_group_index(optimizer, param_group_name)
        super().__init__(optimizer, gamma=gamma, last_epoch=last_epoch)

    @staticmethod
    def _resolve_param_group_index(optimizer: Optimizer, param_group_name: str) -> int:
        """Return the index of the single parameter group with this name."""
        matching_indices = [
            index for index, group in enumerate(optimizer.param_groups) if group.get("name") == param_group_name
        ]
        if len(matching_indices) != 1:
            raise ValueError(f"Expected one parameter group named {param_group_name!r}, found {len(matching_indices)}")
        return matching_indices[0]

    def get_lr(self) -> list[float | torch.Tensor]:
        """Return recursive step learning rates while preserving other groups."""
        _warn_get_lr_called_within_step(self)
        if self._is_initial:
            return [group["lr"] for group in self.optimizer.param_groups]

        return [
            group["lr"] * self.gamma if index == self.param_group_index else group["lr"]
            for index, group in enumerate(self.optimizer.param_groups)
        ]

    def _get_closed_form_lr(self) -> list[float | torch.Tensor]:
        """Return explicit-epoch learning rates for the selected group only."""
        return [
            base_lr * self.gamma**self.last_epoch
            if index == self.param_group_index
            else self.optimizer.param_groups[index]["lr"]
            for index, base_lr in enumerate(self.base_lrs)
        ]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load current state or expand a legacy one-group ExponentialLR state."""
        # The base scheduler keeps loaded values by reference, so copy to keep LR state independent of the checkpoint.
        migrated = copy.deepcopy(state_dict)
        # Routing belongs to the scheduler constructed for the live optimizer.
        # It is not checkpoint progress and must not be redirected by saved data.
        migrated.pop("param_group_name", None)
        migrated.pop("param_group_index", None)
        saved_base_lrs = migrated.get("base_lrs")
        if isinstance(saved_base_lrs, list) and len(saved_base_lrs) == 1 and len(self.base_lrs) > 1:
            base_lrs = [group["lr"] for group in self.optimizer.param_groups]
            base_lrs[self.param_group_index] = saved_base_lrs[0]
            migrated["base_lrs"] = base_lrs

            saved_last_lrs = migrated.get("_last_lr")
            if isinstance(saved_last_lrs, list) and len(saved_last_lrs) == 1:
                last_lrs = [group["lr"] for group in self.optimizer.param_groups]
                last_lrs[self.param_group_index] = saved_last_lrs[0]
                migrated["_last_lr"] = last_lrs

        super().load_state_dict(migrated)
        self.param_group_index = self._resolve_param_group_index(self.optimizer, self.param_group_name)


class SelectiveAdam(_GsplatSelectiveAdam):
    """PL-compatible wrapper around :class:`gsplat.optimizers.SelectiveAdam`.

    gsplat stages each visibility mask with :meth:`set_visibility` and consumes
    it through the standard ``optimizer.step(closure)`` interface. This subclass
    adds runtime switching between selective and dense updates.

    Requires gsplat's fused CUDA ``adam`` kernel (``GSPLAT_BUILD_ADAM=1``).
    Raises ``RuntimeError`` at construction time if the kernel is not available.

    Each parameter group carries a ``mask_mode``:
      * ``"visibility"`` — update only the rows selected by the mask staged
                           via :meth:`set_visibility`.
      * ``"dense"``      — update every row like plain Adam; a staged mask is
                           ignored.
    ``selective_enabled`` seeds one mode for every group at construction. The
    property reads ``True`` when any group is ``"visibility"``; the setter
    writes one mode to every group. Groups may mix modes.

    Usage::

        optimizer = SelectiveAdam(params, lr=0.01, eps=1e-15, betas=(0.9, 0.99))

        # Each training step:
        visibility_mask = ...  # (N,) float tensor, >0 for visible
        optimizer.set_visibility(visibility_mask)
        optimizer.step()  # uses and clears the stored mask
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        selective_enabled: bool = True,
    ):
        if not has_adam():
            raise RuntimeError(
                "SelectiveAdam requires gsplat's fused CUDA adam kernel but it is not compiled. "
                "Ensure ADAM is included in the --@gsplat//bazel:kernel_families flag (see .bazelrc)."
            )
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            mask_mode="visibility" if selective_enabled else "dense",
        )

    @property
    def selective_enabled(self) -> bool:
        """Return whether any parameter group consumes layer visibility."""
        return self.needs_visibility()

    @selective_enabled.setter
    def selective_enabled(self, enabled: bool) -> None:
        """Set one visibility mode across every parameter group."""
        for group in self.param_groups:
            self.set_group_selective(group, enabled)

    @staticmethod
    def set_group_selective(param_group: dict[str, Any], enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("selective_enabled must be bool")
        param_group["mask_mode"] = "visibility" if enabled else "dense"

    def set_visibility(self, visibility: Optional[torch.Tensor]) -> None:
        """Stage a Boolean visibility mask for the next optimizer step.

        Args:
            visibility: Boolean or numeric tensor with one entry per Gaussian.
                ``None`` explicitly stages a dense update. Empty tensors clear
                staging for a zero-Gaussian no-op.
        """
        if visibility is None:
            super().set_visibility(None)
            return
        if visibility.numel() == 0:
            self._clear_visibility()
            return
        if visibility.dtype != torch.bool:
            visibility = visibility.bool()
        super().set_visibility(visibility)

    def accumulate_visibility(self, visibility: torch.Tensor) -> None:
        """OR ``visibility`` into the mask staged since the last ``zero_grad``/``step``."""
        if self._visibility is not None:
            visibility = self._visibility | visibility.bool()
        self.set_visibility(visibility)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zero gradients, always setting to ``None`` (matches FusedAdam behaviour)."""
        super().zero_grad(set_to_none=True)
        self._clear_visibility()

    def _num_gaussians(self) -> int:
        """Return this optimizer's shared leading (Gaussian) dimension.

        Every parameter in a SelectiveAdam shares the same leading dimension because the
        visibility mask and gsplat's fused kernel are indexed by Gaussian, not by parameter,
        so the first parameter is authoritative.
        Returns 0 when the optimizer holds no parameters or when its parameters have been
        emptied (leading dim 0) by densification/relocation. Read fresh each step because
        densification/relocation can resize parameters between steps.
        """
        params = self.param_groups[0]["params"]
        if not params:
            return 0
        first_param = params[0]
        return first_param.shape[0] if first_param.ndim > 0 else 0

    @torch.no_grad()
    def step(self, closure=None):
        """Perform an optimisation step using gsplat's fused CUDA kernel.

        A ``"visibility"`` group requires :meth:`set_visibility` to have been
        called since the previous step. A ``"dense"`` group ignores any stored
        mask and updates every row.

        A zero-Gaussian optimizer (leading dim 0, e.g. a layer emptied by
        densification/relocation) is a no-op: there is nothing to update, and both
        the visibility mask and the fused kernel are indexed by Gaussian.
        """
        # Skip layers that currently hold no Gaussians. Densification/relocation can empty a
        # layer's parameters (leading dim 0), in which case the post-backward visibility staging
        # hook provides an empty (numel()==0) slice. There is nothing to step, so treat it as a
        # genuine no-op instead of letting gsplat reject the cleared mask — otherwise training
        # aborts the moment any selective layer is pruned to empty.
        if self._num_gaussians() == 0:
            self._clear_visibility()
            if closure is not None:
                with torch.enable_grad():
                    return closure()
            return None

        needs_visibility = self.needs_visibility()
        if not needs_visibility:
            super().set_visibility(None)

        if needs_visibility and not self._visibility_staged:
            param_names = [group.get("name", "?") for group in self.param_groups]
            raise RuntimeError(
                f"SelectiveAdam.step() called with no visibility mask for params {param_names}. "
                "Call set_visibility() before each step, set selective_enabled=False, "
                "or use FusedAdam/Adam instead."
            )

        def step_closure() -> Any:
            loss = closure() if closure is not None else None
            # Unused signals can have shape [N, 0]. Clearing their gradients skips the update.
            for group in self.param_groups:
                for param in group["params"]:
                    if param.numel() == 0:
                        param.grad = None
            return loss

        return super().step(step_closure)


def _fused_adam(params, **kwargs) -> Optimizer:
    """Construct apex's FusedAdam, importing apex only when an optimizer is actually built."""
    import apex

    return apex.optimizers.FusedAdam(params, **kwargs)


class PoseLM(Optimizer):
    """Levenberg-Marquardt step for the free-pose camera offsets (the math is in nurec/utils/pose_lm.py).

    Given only the camera pose offsets (one ``(n_frames, 9)`` tensor, ``CameraFreePoseViewGeometry.embeds``: per
    training frame ``[tx, ty, tz, r1..r6]``, a translation and a 6D rotation applied on the right of the frame's
    recorded pose) and bound to the camera view geometry's ray stash (``bind``, done by
    ``FreePoseCalib.configure_optimizers``). At each step it takes the stash of the frame the training step rendered and
    moves that frame's row by the LM step built from the frame's per-pixel ray gradients; every other row is untouched
    (no momentum, no coasting between visits). ``lr`` is alpha, the fraction of the step taken (0.01 to 1 at
    construction), so the calibration's scheduler scales it as it scales a rate.

    Host synchronisation: the step is written to avoid it (see nurec/utils/pose_lm.py), except one ``.item()`` every
    ``NON_FINITE_CHECK_EVERY`` steps, which reads the count of skipped non-finite steps to log it once per run.

    Non-finite steps: when the stash's gradients, H, g, the pixel pitch or the solved step are not finite, the row is
    left unchanged, its visit is not counted, and ``skipped_non_finite`` (state, device) is incremented.

    State per parameter (saved with the optimizer state): ``visits`` (n_frames,) pose steps per frame (selects the
    early trust region) and ``skipped_non_finite`` (). torch's optimizer loading casts every non-``step`` state tensor
    of a floating parameter to the parameter's dtype (float32): the step converts both back to int64 (the in-place
    step refuses any other dtype), so a resumed run continues with the same counts (float32 holds them exactly below
    2^24).

    How the step runs (neither changes a trained value; each replaced an earlier variant that computed the same rows).
    - The pose chain is detached. The step reads only the stashed ray gradients, never the pose offsets' ``.grad``, so
      the camera view geometry builds a recorded frame's poses and rays without autograd and hands the rays to the loss
      as a fresh gradient leaf (the pose chain's backward, 23 to 27 launches and about 0.29 ms of GPU per step, computed
      a gradient nothing read). The pose offsets therefore have no ``.grad``; the training step's optimizer loop asks
      ``steps_without_gradient`` instead (True exactly when the stash holds a frame whose ray gradient arrived), so the
      step runs on the steps that had a pose-offset gradient before. ``bind`` takes ``stash_peek`` for this.
    - On CUDA the step's kernels run on a stream of their own, after the work queued so far on the current stream (the
      backward that wrote the ray gradients), so they overlap the optimizer kernels that follow instead of adding to a
      GPU-bound step. This is the one place the ordering contract lives: the step records an event on the side stream,
      and ``synchronize_pending`` makes the current stream wait for it (a GPU-side wait). It is called before the pose
      offsets or the step's state are read again, at four sites: the camera view geometry before it reads a pose offset
      (both pose getters in nurec/utils/batch.py), ``state_dict`` (this optimizer's), the pose offsets' state-dict
      pre-hook that ``FreePoseCalib`` registers (checkpoints), and before the periodic read of the skipped count. The
      stash's tensors are marked as used on the side stream (``record_stream``), so the caching allocator does not give
      their memory to the current stream before the kernels have read it. On the CPU (tests) the step runs inline and
      ``synchronize_pending`` is a no-op.
    On the fused kernel tail the step's outputs go to a workspace kept per resolution (``workspaces``; not optimizer
    state, so checkpoints are unchanged). ``last_update`` is for tests only (nothing in training reads it): on the
    kernel tail it holds views of that workspace, which the next step of the same resolution overwrites, and on CUDA
    it is complete only after ``synchronize_pending``.
    """

    NON_FINITE_CHECK_EVERY: int = 500

    def __init__(
        self,
        params: Any,
        lr: float = 0.7,
        damping: float = 1.0e-2,
        kappa: float = 8.0,
        prior_translation_m: float = 1.0e-3,
        prior_rotation_deg: float = 0.01,
        prior_loss_scale: float = 8.0e-3,
        trust_region_px: float = 1.0,
        trust_region_px_early: float = 0.5,
        early_visits: int = 1,
        min_opacity: float = 0.5,
        drop_sky: bool = True,
    ) -> None:
        if not (math.isfinite(lr) and 0.01 <= lr <= 1.0):
            raise ValueError(
                f"PoseLM: model.calib.optimizer.args.lr is alpha, the fraction of the Levenberg-Marquardt step taken "
                f"(0.01 to 1), not a learning rate; got {lr} (an Adam rate override inherited by the recipe?)"
            )
        super().__init__(params, {"lr": lr})
        tensors = [p for group in self.param_groups for p in group["params"]]
        names = [group.get("name", "?") for group in self.param_groups]
        if len(self.param_groups) != 1 or len(tensors) != 1 or tensors[0].ndim != 2 or tensors[0].shape[1] != 9:
            raise ValueError(
                "PoseLM steps exactly the camera pose offsets, one (n_frames, 9) tensor; got "
                f"{[tuple(t.shape) for t in tensors]} in groups {names} (is model.calib.lidar.enabled on, or the "
                "optimizer used for another module?)"
            )
        self.settings = PoseLMSettings(
            damping=damping,
            kappa=kappa,
            prior_translation_m=prior_translation_m,
            prior_rotation_deg=prior_rotation_deg,
            prior_loss_scale=prior_loss_scale,
            trust_region_px=trust_region_px,
            trust_region_px_early=trust_region_px_early,
            early_visits=early_visits,
            min_opacity=min_opacity,
            drop_sky=drop_sky,
        )
        self._stash_source: Optional[Callable[[], Optional[PoseLMStash]]] = None
        self.last_update: Optional[PoseLMUpdate] = None  # tests only; see the class docstring
        self._steps_since_check = 0
        self._non_finite_logged = False
        # the detached pose chain and the side stream: see the class docstring
        self._stash_peek: Optional[Callable[[], Optional[PoseLMStash]]] = None
        self._stream: Optional[torch.cuda.Stream] = None
        self._pending: Optional[torch.cuda.Event] = None  # recorded on the side stream after each step's kernels
        self.workspaces: dict[tuple[int, torch.device, torch.dtype], StepWorkspace] = {}

    @property
    def parameter(self) -> torch.Tensor:
        return self.param_groups[0]["params"][0]

    def bind(
        self,
        parameter: torch.Tensor,
        stash_source: Callable[[], Optional[PoseLMStash]],
        *,
        stash_peek: Callable[[], Optional[PoseLMStash]],
    ) -> None:
        """Attach the camera view geometry's stash (``take_pose_lm_stash``); ``parameter`` must be the tensor given.
        ``stash_peek`` returns the current stash without taking it (``steps_without_gradient`` reads it, since the
        detached pose chain leaves the pose offsets without a ``.grad``)."""
        if parameter is not self.parameter:
            raise ValueError("PoseLM.bind: the stash's pose offsets are not the tensor this optimizer was given")
        self._stash_source = stash_source
        self._stash_peek = stash_peek

    def steps_without_gradient(self) -> bool:
        """Whether the step is due although the pose offsets have no ``.grad``.
        The detached pose chain never gives the pose offsets one; the step is due exactly when the stash holds a frame
        whose ray gradient arrived in the backward (when the chain was attached, the pose offsets had a gradient
        then)."""
        if self._stash_peek is None:
            raise RuntimeError("PoseLM.steps_without_gradient: not bound with stash_peek")
        stash = self._stash_peek()
        return stash is not None and stash.ray_grads is not None

    def synchronize_pending(self) -> None:
        """Make the current CUDA stream wait for the last side-stream step's kernels (a GPU-side wait, no host
        synchronisation). A no-op before the first side-stream step and on the CPU."""
        if self._pending is not None:
            torch.cuda.current_stream(self.parameter.device).wait_event(self._pending)

    def state_dict(self) -> dict[str, Any]:
        self.synchronize_pending()  # the visit and skipped counts are written by the side-stream kernels
        return super().state_dict()

    def _side_stream(self, device: torch.device) -> torch.cuda.Stream:
        if device.type != "cuda":
            raise RuntimeError(f"PoseLM: the side stream needs the pose offsets on CUDA, it is on {device}")
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
            self._pending = torch.cuda.Event()
        return self._stream

    def _workspace(self, stash: PoseLMStash, parameter: torch.Tensor) -> Optional[StepWorkspace]:
        """The reused outputs of the fused kernel tail for this frame's resolution; None when the step does not run on
        the kernel tail (CPU or the torch tail)."""
        if select_tail(select_reductions(stash)) != "kernel":
            return None
        key = (stash.n_pixels, parameter.device, parameter.dtype)
        if key not in self.workspaces:
            self.workspaces[key] = StepWorkspace.allocate(stash.n_pixels, parameter.device, parameter.dtype)
        return self.workspaces[key]

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._stash_source is None:
            raise RuntimeError(
                "PoseLM.step: not bound to a camera view geometry's ray stash (FreePoseCalib.configure_optimizers "
                "binds it; model.calib.optimizer.name=pose_lm is for free-pose-calib)"
            )
        stash = self._stash_source()
        if stash is None:
            return loss  # no calibrated camera frame was rendered with gradients this step: nothing moves
        if not stash.complete:
            missing = [name for name in ("ray_grads", "distance", "opacity") if getattr(stash, name) is None]
            raise RuntimeError(
                f"PoseLM.step: the stash of frame {stash.unique_frame_idx} lacks {missing}; the ray gradients come from "
                "the backward, the distance and opacity from GaussiansSystem.training_losses"
            )
        parameter = self.parameter
        row_index = stash.unique_frame_idx
        if not 0 <= row_index < parameter.shape[0]:
            raise RuntimeError(f"PoseLM.step: frame {row_index} outside the {parameter.shape[0]} pose offsets")
        state = self.state[parameter]
        if "visits" not in state:
            state["visits"] = torch.zeros(parameter.shape[0], dtype=torch.int64, device=parameter.device)
            state["skipped_non_finite"] = torch.zeros((), dtype=torch.int64, device=parameter.device)
        for key in ("visits", "skipped_non_finite"):  # a resumed state comes back as the parameter's float dtype
            if state[key].dtype != torch.int64:
                state[key] = state[key].round().to(torch.int64)
        side: Optional[torch.cuda.Stream] = None
        stream_context: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        if parameter.device.type == "cuda":
            # after everything queued so far on the current stream (the backward that wrote the ray gradients, the
            # state set-up above), then concurrently with what the current stream does next
            side = self._side_stream(parameter.device)
            side.wait_stream(torch.cuda.current_stream(parameter.device))
            stream_context = torch.cuda.stream(side)
        with stream_context:
            # the row, its visit count and the skipped count updated in place; on CUDA (fused reductions and kernel
            # tail) that is the reductions' two launches and nothing else
            update = lm_step_row_in_place(
                PoseLMRowState(parameter, row_index, state["visits"], state["skipped_non_finite"]),
                stash,
                self.settings,
                alpha=float(self.param_groups[0]["lr"]),
                workspace=self._workspace(stash, parameter),
            )
        if side is not None:
            for tensor in (stash.rays, stash.rotations_xyzw, stash.ray_grads, stash.distance, stash.opacity):
                assert tensor is not None  # a complete stash (checked above)
                tensor.record_stream(side)
            assert self._pending is not None
            self._pending.record(side)
        self.last_update = update
        self._steps_since_check += 1
        if not self._non_finite_logged and self._steps_since_check >= self.NON_FINITE_CHECK_EVERY:
            self._steps_since_check = 0
            self.synchronize_pending()  # the count is written by the side-stream kernels
            skipped = int(state["skipped_non_finite"].item())  # one host synchronisation per check interval
            if skipped:
                log.warning(
                    "PoseLM: %d pose steps were skipped because their gradients, information matrix, pixel metric or "
                    "solved step were not finite (rows left unchanged); logged once per run, the count is in the "
                    "optimizer state (skipped_non_finite)",
                    skipped,
                )
                self._non_finite_logged = True
        return loss


def _gsplat_fused_adam(params, **kwargs) -> Optimizer:
    # Import only for explicit opt-in; older gsplat packages remain usable with Apex.
    from gsplat.optimizers import FusedAdam

    return FusedAdam(params, **kwargs)


optim_fns: dict[str, Callable] = {
    "fused_adam": _fused_adam,
    "gsplat_fused_adam": _gsplat_fused_adam,
    "selective_adam": SelectiveAdam,
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
    "pose_lm": PoseLM,
}


def classify_gaussian_optimizer_group(param_groups: list[dict]) -> str:
    """Classify a Gaussian-layer optimizer as density, scale, or general.

    Densities and scales each get their own optimizer behavior; positions, rotations,
    and features fall into general optimizer behavior. Reading the suffix of the first param
    group is therefore enough to tell them apart.

    Unnamed or empty inputs fall back to general.
    """
    if not param_groups:
        return "general"

    name = param_groups[0].get("name")
    if name:
        suffix = name.rsplit(".", 1)[-1]
        if suffix == "densities":
            return "density"
        if suffix == "scales":
            return "scale"
    return "general"


def get_model_parameters(model: torch.nn.Module, config: OptimizerConfig, name_prefix: str = "") -> list[dict]:
    params = []
    name_prefix = (name_prefix + ".") if name_prefix else ""

    def getattr_recursive(m: object, attr: str) -> object:
        for name in attr.split("."):
            m = getattr(m, name)
        return m

    def append_param_recursive(param_name: str, param: object, param_options: dict):
        """Recursively register parameter group if parameter options contains 'args' key - otherwise recurse down the model's hierarchy"""
        if param_args := param_options.get("args"):
            match param:
                case None:
                    # intentionally skip a parameter group if it is not initialized to a value - this
                    # will result in optimizers not being instantiated if none of it's parameters is
                    # set to an optimizable value (e.g., if all parameters should be unconditionally frozen)
                    pass
                case torch.nn.Parameter():
                    params.append({"params": [param], "name": name_prefix + param_name, **param_args})
                case torch.nn.ParameterList():
                    params.append({"params": list(param), "name": name_prefix + param_name, **param_args})
                case torch.nn.ParameterDict():
                    params.append({"params": list(param.values()), "name": name_prefix + param_name, **param_args})
                case torch.nn.Module():
                    module_parameters = filter(lambda p: p.requires_grad, param.parameters())
                    n_params = sum([np.prod(p.size(), dtype=int) for p in module_parameters])

                    if n_params > 0:
                        params.append(
                            {"params": list(param.parameters()), "name": name_prefix + param_name, **param_args}
                        )
                case lt.LieGroupParameter():
                    params.append({"params": [param], "name": name_prefix + param_name, **param_args})
        else:
            # deepen one level to sub-parameters within current model level
            for param_subname, param_suboptions in param_options.items():
                append_param_recursive(
                    param_name + "." + param_subname, getattr_recursive(param, param_subname), param_suboptions
                )

    # process top-level list of parameter groups within config
    assert config.params is not None
    for param_name, param_options in config.params.items():
        if param_options is not None:
            append_param_recursive(param_name, getattr_recursive(model, param_name), param_options)

    return params


def adjust_param_group_learning_rates(
    trainer_config: TrainerConfig, param_options: dict, config_name: str, group_name: str = ""
) -> None:
    """Recursively adjust learning rates in parameter group configurations to handle both flat and nested structures."""
    if param_args := param_options.get("args"):
        # Flat structure: has direct args with lr
        if "lr" in param_args:
            param_args["lr"] = adjust_learning_rate_for_batch_size(trainer_config, param_args["lr"])
            log.info("Optimizer/%s/%s: lr=%f", config_name, group_name, param_args["lr"])
    else:
        # Nested structure: recurse into sub-parameters
        for subkey, suboptions in param_options.items():
            if isinstance(suboptions, dict):
                sub_group_name = f"{group_name}.{subkey}" if group_name else subkey
                adjust_param_group_learning_rates(trainer_config, suboptions, config_name, sub_group_name)


def parse_scheduler_config(
    config: SchedulerConfig,
    optimizer: Optimizer,
    trainer_config: TrainerConfig,
    recursion_depth: int = 0,
    param_group_name: str | None = None,
) -> LRSchedulerConfigType:
    if param_group_name is not None and config.name != "ExponentialLR":
        raise NotImplementedError(
            f"Scheduler {config.name} cannot be restricted to parameter group {param_group_name!r}"
        )
    log.info("%sScheduler/%s", "  " * recursion_depth, config.name)

    # This function is used to instantiate the scheduler.
    def init_scheduler(interval: str, name: str, *args, **kwargs) -> LRSchedulerTypeUnion:
        """
        In this function, we first adjust the scheduler parameters based on the distributed world size,
        then we instantiate the scheduler.
        """

        def logfunc(msg):
            log.info("  └─%s", msg)

        if name in _StepFunSchedulers:
            kwargs["interval"] = interval
            kwargs["trainer"] = trainer_config
            return _StepFunSchedulers[name](*args, **kwargs)

        elif name in ["ExponentialLR"]:
            if "gamma" in kwargs:
                kwargs["gamma"] = adjust_gamma_for_world_size(trainer_config, kwargs["gamma"])
                logfunc(f"gamma={kwargs['gamma']}")

        elif name in ["ConstantLR", "LinearLR", "PolynomialLR"]:
            if "total_iters" in kwargs:
                kwargs["total_iters"] = adjust_step_for_world_size(trainer_config, kwargs["total_iters"])
                logfunc(f"total_iters={kwargs['total_iters']}")

        elif name in ["OneCycleLR"]:
            if "steps_per_epoch" in kwargs:
                kwargs["steps_per_epoch"] = adjust_step_for_world_size(trainer_config, kwargs["steps_per_epoch"])
                logfunc(f"steps_per_epoch={kwargs['steps_per_epoch']}")

            if "total_steps" in kwargs:
                kwargs["total_steps"] = adjust_step_for_world_size(trainer_config, kwargs["total_steps"])
                logfunc(f"total_steps={kwargs['total_steps']}")

            if "max_lr" in kwargs:
                if isinstance(kwargs["max_lr"], list):
                    kwargs["max_lr"] = [
                        adjust_learning_rate_for_batch_size(trainer_config, lr) for lr in kwargs["max_lr"]
                    ]
                else:
                    kwargs["max_lr"] = adjust_learning_rate_for_batch_size(trainer_config, kwargs["max_lr"])
                logfunc(f"max_lr={kwargs['max_lr']}")

        elif name in ["CosineAnnealingLR"]:
            if "T_max" in kwargs:
                kwargs["T_max"] = adjust_step_for_world_size(trainer_config, kwargs["T_max"])
                logfunc(f"T_max={kwargs['T_max']}")

        elif name in ["SequentialLR"]:
            if "milestones" in kwargs:
                if interval == "step":
                    kwargs["milestones"] = [
                        adjust_step_for_world_size(trainer_config, milestone) for milestone in kwargs["milestones"]
                    ]
                logfunc(f"milestones={kwargs['milestones']}")

        # Now we instantiate the scheduler
        if name == "ExponentialLR" and param_group_name is not None:
            kwargs["param_group_name"] = param_group_name
            return ParamGroupExponentialLR(*args, **kwargs)
        if hasattr(lr_scheduler, name):
            return getattr(lr_scheduler, name)(*args, **kwargs)
        else:
            raise NotImplementedError(f"Scheduler {name} not implemented")

    # Construct the top-level scheduler and build the nested schedulers recursively.
    interval: str = getattr(config, "interval", "epoch")
    assert interval in ["epoch", "step"]

    if config.name == "SequentialLR":
        assert config.schedulers is not None, "SequentialLR requires nested 'schedulers'"
        return {
            "scheduler": init_scheduler(
                interval,
                config.name,
                optimizer,
                schedulers=[
                    parse_scheduler_config(conf, optimizer, trainer_config, recursion_depth + 1)["scheduler"]
                    for conf in config.schedulers
                ],
                milestones=config.milestones,
            ),
            "interval": interval,
        }
    elif config.name == "ChainedScheduler":
        assert config.schedulers is not None, "ChainedScheduler requires nested 'schedulers'"
        return {
            "scheduler": getattr(lr_scheduler, config.name)(
                [
                    parse_scheduler_config(conf, optimizer, trainer_config, recursion_depth + 1)["scheduler"]
                    for conf in config.schedulers
                ]
            ),
            "interval": interval,
        }
    else:
        return {"scheduler": init_scheduler(interval, config.name, optimizer, **config.args), "interval": interval}


def parse_optimizer(
    config: OptimizerConfig,
    model: torch.nn.Module,
    trainer_config: TrainerConfig,
    name_prefix: str = "",
) -> Optional[Optimizer]:
    """Instantiate optimizer for a given model and (optional) config-provided parameter group parametrizations

    Skip instantiation of optimizer if *no* parameter groups would be associated with the new instance
    (e.g., for optimizers that would only affect frozen model components)
    """

    config, params = _prepare_optimizer(config, model, trainer_config, name_prefix)

    if not params:
        return None

    if config.name == "pose_lm":
        return PoseLM(params, **_pose_lm_args(config))
    return optim_fns[config.name](params, **config.args)


def _pose_lm_args(config: OptimizerConfig) -> dict[str, Any]:
    """Return the PoseLM keyword arguments held in ``config.args``."""
    return (
        config.args.model_dump()
        if isinstance(config.args, BaseConfigSchema)
        else {k: config.args[k] for k in config.args}
    )


def _prepare_optimizer(
    config: OptimizerConfig,
    model: torch.nn.Module,
    trainer_config: TrainerConfig,
    name_prefix: str = "",
) -> tuple[OptimizerConfig, list[dict] | list[torch.nn.Parameter]]:
    """Resolve an optimizer config without constructing the optimizer.

    Keeping preparation separate lets compatible Gaussian optimizer configs be
    joined before construction while preserving the existing parsing and batch
    size scaling behavior.
    """
    config = config.model_copy(deep=True) if isinstance(config, BaseConfigSchema) else copy.deepcopy(config)

    if config.name == "pose_lm":
        # lr is alpha, a fraction of the LM step, not a gradient rate: no batch-size scaling, and the optimizer takes
        # the module's parameters as they are (it refuses anything but the camera pose offsets).
        if getattr(config, "params", None) is not None:
            raise ValueError("calib.optimizer.name=pose_lm takes no per-parameter groups (optimizer.params)")
        config_params = None
        log.info("Optimizer/pose_lm: args=%s", _pose_lm_args(config))
    elif config.name in ("fused_adam", "gsplat_fused_adam", "selective_adam"):
        config.args["lr"] = adjust_learning_rate_for_batch_size(trainer_config, config.args["lr"])
        log.info("Optimizer/%s: lr=%f", config.name, config.args["lr"])

        config.args["betas"] = adjust_betas_for_batch_size(trainer_config, config.args["betas"])
        log.info("Optimizer/%s: betas=%s", config.name, config.args["betas"])

        config_params = getattr(config, "params", None)
        if config_params is not None:
            for key, group in config_params.items():
                adjust_param_group_learning_rates(trainer_config, group, config.name, key)
    else:
        raise NotImplementedError(f"Optimizer {config.name} not supported")

    params: list[dict] | list[torch.nn.Parameter]
    if config_params is not None:
        # parse config-provided parameter group parametrizations and associated with model
        params = get_model_parameters(model, config, name_prefix)
    else:
        # config doesn't provide parameter groups parametrizations, use all parameter groups from model as is
        params = list(model.parameters())

    return config, params


def _selective_adam_consolidation_blocker(configs: list[OptimizerConfig]) -> str | None:
    if len(configs) != 4:
        return f"expected four optimizer configs, found {len(configs)}"
    other_names = sorted({str(config.name) for config in configs if config.name != "selective_adam"})
    if other_names:
        return f"configs use optimizers other than selective_adam: {other_names}"

    scheduler_indices = [
        index for index, config in enumerate(configs) if getattr(config, "scheduler", None) is not None
    ]
    if scheduler_indices != [0]:
        return f"expected one scheduler, on the positions config; found schedulers on configs {scheduler_indices}"
    scheduler = configs[0].scheduler
    assert scheduler is not None
    nested = getattr(scheduler, "schedulers", None) is not None
    if scheduler.name != "ExponentialLR" or nested:
        found = f"{scheduler.name} with nested schedulers" if nested else scheduler.name
        return f"the positions scheduler must be a plain ExponentialLR, found {found}"

    # Defaults become optimizer-wide in torch.optim. Require equality so moving
    # groups into one optimizer cannot silently change betas, epsilon, or LR.
    first_args = dict(configs[0].args)
    if any(dict(config.args) != first_args for config in configs[1:]):
        return "optimizer args differ between configs"

    top_level_names = [set(config.params or {}) for config in configs]
    if not (
        top_level_names[0] == {"positions"}
        and top_level_names[1] == {"densities"}
        and top_level_names[2] == {"scales"}
        and not any(top_level_names[3] & names for names in top_level_names[:3])
    ):
        return "top-level parameters are not positions, densities, scales, then the remaining groups"
    return None


def _standard_selective_adam_configs(configs: list[OptimizerConfig]) -> bool:
    """Return whether configs match the supported four-way Gaussian split."""
    return _selective_adam_consolidation_blocker(configs) is None


def _configure_consolidated_selective_adam(
    configs: list[OptimizerConfig],
    trainer_config: TrainerConfig,
    model: torch.nn.Module,
    name_prefix: str,
) -> list[OptimizerLRSchedulerConfig] | None:
    """Construct one optimizer for a compatible four-optimizer Gaussian layer.

    Returns ``None`` after logging why when the layer keeps one optimizer per config.
    """

    def decline(reason: str) -> None:
        log.warning("Optimizer/%s: SelectiveAdam consolidation declined: %s", name_prefix or "<root>", reason)
        return None

    if not any(config.name == "selective_adam" for config in configs):
        return None
    blocker = _selective_adam_consolidation_blocker(configs)
    if blocker is not None:
        decline(blocker)
        return None

    prepared = [_prepare_optimizer(config, model, trainer_config, name_prefix) for config in configs]
    if any(not params for _, params in prepared):
        decline("a config selects no trainable parameters")
        return None

    resolved_configs = [config for config, _ in prepared]
    param_groups: list[dict[str, Any]] = []
    for _, groups in prepared:
        if any(not isinstance(group, dict) for group in groups):
            decline("a config yields parameters without named groups")
            return None
        param_groups.extend(cast(list[dict[str, Any]], groups))
    if not _eligible_consolidated_param_groups(param_groups, name_prefix):
        decline("parameter groups are not distinct Gaussian-row groups of this layer")
        return None

    optimizer = SelectiveAdam(param_groups, **resolved_configs[0].args)
    position_name = f"{name_prefix}.positions" if name_prefix else "positions"
    scheduler_config = resolved_configs[0].scheduler
    assert scheduler_config is not None
    scheduler = parse_scheduler_config(
        scheduler_config,
        optimizer,
        trainer_config,
        param_group_name=position_name,
    )
    return [{"optimizer": optimizer, "lr_scheduler": scheduler}]


def _eligible_consolidated_param_groups(param_groups: list[dict[str, Any]], name_prefix: str) -> bool:
    """Validate ownership assumptions required by one Gaussian-layer optimizer."""
    allowed_roots = {
        "positions",
        "densities",
        "scales",
        "features_albedo",
        "features_specular",
        "rotations",
        "extra_signal",
        "camera_extra_signal",
        "lidar_extra_signal",
    }
    names = [group.get("name") for group in param_groups]
    if any(not isinstance(name, str) for name in names) or len(names) != len(set(names)):
        return False

    expected_prefix = f"{name_prefix}." if name_prefix else ""
    parameters: list[torch.nn.Parameter] = []
    for group, name in zip(param_groups, cast(list[str], names)):
        if expected_prefix and not name.startswith(expected_prefix):
            return False
        local_name = name[len(expected_prefix) :]
        if local_name.split(".", 1)[0] not in allowed_roots:
            return False

        group_parameters = group.get("params")
        if (
            not isinstance(group_parameters, list)
            or len(group_parameters) != 1
            or not isinstance(group_parameters[0], torch.nn.Parameter)
            or group_parameters[0].ndim == 0
        ):
            return False
        parameters.append(group_parameters[0])

    if not parameters:
        return False
    owner = (parameters[0].shape[0], parameters[0].device)
    return all((parameter.shape[0], parameter.device) == owner for parameter in parameters[1:])


def configure_optimizers(
    config: BaseConfigSchema | DictConfig,
    trainer_config: TrainerConfig,
    model: torch.nn.Module | torch.nn.ModuleList,
    name_prefix: str = "",
    consolidate_selective_adam: bool = False,
) -> list[OptimizerLRSchedulerConfig]:
    """
    Construct PL parameters for single optimizer (stored in 'system.optimizer' config) or
    multiple optimizers (stored in 'system.optimizers' config list), associated with the
    model's parameter groups (both with optional lr_schedulers if present)

    Note: config accepts BaseConfigSchema | DictConfig during the transition to typed configs.
    Some callers (e.g. calib.py, base.py, post_processing.py) still pass DictConfig via
    .to_dictconfig(). The inner functions (parse_optimizer, parse_scheduler_config) are typed
    for OptimizerConfig/SchedulerConfig but work with DictConfig at runtime thanks to duck typing.
    These callers will be migrated in follow-up MRs.
    """

    ret: list[OptimizerLRSchedulerConfig] = []

    def parse_append_single_optimizer(
        optimizer_config: OptimizerConfig,
        scheduler_config: SchedulerConfig | None,
    ) -> None:
        """
        Parses and instantiate an optimizer and associated parameter group configuration
        of a single optimizer, and appends it to the output list of optimizer dictionaries.
        """
        if (optim := parse_optimizer(optimizer_config, model, trainer_config, name_prefix)) is None:
            return

        if scheduler_config is not None:
            lr_scheduler = parse_scheduler_config(scheduler_config, optim, trainer_config)
            ret.append({"optimizer": optim, "lr_scheduler": lr_scheduler})
        else:
            ret.append({"optimizer": optim})

    if hasattr(config, "optimizers") and config.optimizers is not None:
        # multiple optimizers case
        if consolidate_selective_adam:
            consolidated = _configure_consolidated_selective_adam(
                list(config.optimizers), trainer_config, model, name_prefix
            )
            if consolidated is not None:
                return consolidated
        for optimizer_config in config.optimizers:
            parse_append_single_optimizer(optimizer_config, getattr(optimizer_config, "scheduler", None))

    elif hasattr(config, "optimizer") and config.optimizer is not None:
        # single optimizer case
        parse_append_single_optimizer(config.optimizer, getattr(config, "scheduler", None))

    return ret


class StepFunLRSchedulerMixin(LRScheduler):
    """
    A mixin class for `LRScheduler` subclasses that discretize the continuous lr functions into step functions.
    Overrides the internal step mechanisms with `update_every_n_steps`.
    """

    update_every_n_steps: int

    def _initial_step(self):
        self._step_count_actual = 0
        super()._initial_step()

    def step(self, epoch: Optional[int] = None):
        if epoch is None:
            self._step_count_actual += 1
        else:
            self._step_count_actual = epoch

        if self._step_count_actual % self.update_every_n_steps == 0:
            epoch_internal = (epoch // self.update_every_n_steps) if epoch is not None else None
            super().step(epoch_internal)


class StepFunCosineAnnealingLR(StepFunLRSchedulerMixin):
    """
    Modified version of `torch.optim.lr_scheduler.CosineAnnealingLR`.
    Support either of:
    - Setting an absolute final lr for all the optimizer groups using `eta_min`
    - Setting a relative final lr factor based on the different initial lrs of different optimizer groups using `min_factor`
    """

    T_max: float
    eta_mins: list[float]

    def __init__(
        self,
        optimizer: Optimizer,
        T_max: int,
        interval: str,
        trainer: TrainerConfig,
        eta_min: Optional[float] = None,
        min_factor: Optional[float] = None,
        last_epoch: int = -1,
        update_every_n_steps: int = 1,
    ):
        if interval == "step":
            T_max = adjust_step_for_world_size(trainer, T_max)
            update_every_n_steps = adjust_step_for_world_size(trainer, update_every_n_steps)

        last_epoch = (last_epoch // update_every_n_steps) if last_epoch > 0 else last_epoch
        self.update_every_n_steps = update_every_n_steps
        LRScheduler.__init__(self, optimizer, last_epoch)

        # Adding the numerator with (update_every_n_steps-1) to prevent over flooring too much in the division
        self.T_max = max((T_max + update_every_n_steps - 1) // update_every_n_steps, 1)
        if eta_min is None:
            assert min_factor is not None, "Please specify `min_factor` if `eta_min` is not provided"
            self.eta_mins = [(float(group["initial_lr"]) * min_factor) for group in optimizer.param_groups]
        else:
            assert min_factor is None, "Please do not specify `min_factor` since `eta_min` is provided"
            self.eta_mins = [eta_min for _ in optimizer.param_groups]

    def get_lr(self):
        _warn_get_lr_called_within_step(self)

        if self.last_epoch == 0:
            return [group["lr"] for group in self.optimizer.param_groups]
        elif self._step_count == 1 and self.last_epoch > 0:
            return [
                eta_min + (base_lr - eta_min) * (1 + math.cos((self.last_epoch) * math.pi / self.T_max)) / 2
                for base_lr, eta_min, group in zip(self.base_lrs, self.eta_mins, self.optimizer.param_groups)
            ]
        elif (self.last_epoch - 1 - self.T_max) % (2 * self.T_max) == 0:
            return [
                group["lr"] + (base_lr - eta_min) * (1 - math.cos(math.pi / self.T_max)) / 2
                for base_lr, eta_min, group in zip(self.base_lrs, self.eta_mins, self.optimizer.param_groups)
            ]
        return [
            (1 + math.cos(math.pi * self.last_epoch / self.T_max))
            / (1 + math.cos(math.pi * (self.last_epoch - 1) / self.T_max))
            * (group["lr"] - eta_min)
            + eta_min
            for eta_min, group in zip(self.eta_mins, self.optimizer.param_groups)
        ]

    def _get_closed_form_lr(self):
        return [
            eta_min + (base_lr - eta_min) * (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2
            for base_lr, eta_min in zip(self.base_lrs, self.eta_mins)
        ]


class StepFunExponentialLR(StepFunLRSchedulerMixin, ExponentialLR):
    def __init__(
        self,
        optimizer: Optimizer,
        gamma: float,
        interval: str,
        trainer: TrainerConfig,
        last_epoch: int = -1,
        update_every_n_steps: int = 1,
    ):
        if interval == "step":
            update_every_n_steps = adjust_step_for_world_size(trainer, update_every_n_steps)

        last_epoch = (last_epoch // update_every_n_steps) if last_epoch > 0 else last_epoch
        self.update_every_n_steps = update_every_n_steps
        super().__init__(optimizer, gamma, last_epoch)


class StepFunPolynomialLR(StepFunLRSchedulerMixin, PolynomialLR):
    def __init__(
        self,
        optimizer: Optimizer,
        interval: str,
        trainer: TrainerConfig,
        total_iters: int = 5,
        power: float = 1.0,
        last_epoch: int = -1,
        update_every_n_steps: int = 1,
    ):
        if interval == "step":
            update_every_n_steps = adjust_step_for_world_size(trainer, update_every_n_steps)
            total_iters = adjust_step_for_world_size(trainer, total_iters)

        last_epoch = (last_epoch // update_every_n_steps) if last_epoch > 0 else last_epoch
        self.update_every_n_steps = update_every_n_steps
        # Adding the numerator with (update_every_n_steps-1) to prevent over flooring too much in the division
        total_iters = max((total_iters + update_every_n_steps - 1) // update_every_n_steps, 1)
        super().__init__(optimizer, total_iters, power, last_epoch)


class StepFunLinearLR(StepFunLRSchedulerMixin, LinearLR):
    def __init__(
        self,
        optimizer: Optimizer,
        interval: str,
        trainer: TrainerConfig,
        start_factor: float = 1.0 / 3,
        end_factor: float = 1.0,
        total_iters: int = 5,
        last_epoch: int = -1,
        update_every_n_steps: int = 1,
    ):
        if interval == "step":
            update_every_n_steps = adjust_step_for_world_size(trainer, update_every_n_steps)
            total_iters = adjust_step_for_world_size(trainer, total_iters)

        last_epoch = (last_epoch // update_every_n_steps) if last_epoch > 0 else last_epoch
        self.update_every_n_steps = update_every_n_steps
        # Adding the numerator with (update_every_n_steps-1) to prevent over flooring too much in the division
        total_iters = max((total_iters + update_every_n_steps - 1) // update_every_n_steps, 1)
        super().__init__(optimizer, start_factor, end_factor, total_iters, last_epoch)


_StepFunSchedulers: dict[str, Type[LRScheduler]] = {
    cls.__name__: cls for cls in (StepFunCosineAnnealingLR, StepFunPolynomialLR, StepFunExponentialLR, StepFunLinearLR)
}
