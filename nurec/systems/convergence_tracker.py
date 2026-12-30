# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-row render contribution of one Gaussian layer, tracked during training.

``ConvergenceTracker`` keeps, per row of one layer, what the warm-up cull and the tag donor gate read: the contribution
running average (``opacity * radius**2 * visible`` folded once per optimiser update, the warm-up cull's ranking value)
and a one-byte tag written every ``refresh_steps`` (``LIVE_BIT``: the activated opacity is above ``dead_opacity``;
``CONTRIBUTION_LOW_BIT``: a live row past its warm-up whose average is at or below the layer's
``contribution_low_quantile``, the donor gate's rule). It also keeps each row's birth step, for the warm-up.

The tracker follows the MCMC strategy's row events itself (``rows_relocated``, ``rows_added``, ``rows_permuted``,
called by the glue's strategy listeners), so its arrays are always in the layer's current row layout: kept rows keep
their values in order, appended rows start with a zero average, the event's step as their birth step and the fresh tag
(live, not low). Until the glue marks the tracker aligned at the end of the batch (``mark_aligned``), the rows appended
in this batch end have no average the readers may use: ``unknown_rows`` names them, the warm-up cull leaves them
unjudged and the donor gate leaves them eligible.

On CUDA the per-update fold of every tracked layer runs as one fused kernel launch (``fold_layers_fused``,
``nurec/libs/convergence_tracker``); ``NUREC_TRACKER_FOLD=torch`` selects the torch fold (``fold_contribution``), which
gives the same values bitwise.
"""

from __future__ import annotations

import os

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

import torch

from torch import Tensor

from nurec.config.systems import ConvergenceTrackerConfig
from nurec.libs.convergence_tracker import bindings as fold_kernels


LIVE_BIT = 1 << 0
"""Set at a refresh for a row whose activated opacity is above ``dead_opacity`` (and on every appended row)."""
CONTRIBUTION_LOW_BIT = 1 << 1
"""Set at a refresh for a live row past its warm-up whose contribution average is at or below the layer's
``contribution_low_quantile`` of those rows."""
FRESH_TAG = LIVE_BIT
"""The tag of a row before its first refresh: live, not low."""

FoldBackend = Literal["torch", "kernel"]
FOLD_BACKENDS: tuple[FoldBackend, FoldBackend] = ("torch", "kernel")
FOLD_BACKEND_ENV = "NUREC_TRACKER_FOLD"
"""``torch`` selects the torch fold on a CUDA device: the escape hatch the fold kernel's dtype and device refusals name.
It needs no other setting: the torch fold gives the same values bitwise. Unset, empty or ``auto`` lets
``select_fold_backend`` choose (the kernel on CUDA); any other value is refused."""
FUSED_FOLD_RADIUS_TYPES: tuple[torch.dtype, ...] = (torch.int32, torch.int64, torch.float32)
"""The radius types one fused launch reads (the renderer's int32 radii, the per-row int64 or float32 forms)."""


class ConvergenceTrackerError(RuntimeError):
    """The tracker was handed inputs that do not match its rows or its contract."""


def ema_alpha(window_steps: int) -> float:
    """Weight of the newest update for a half-life of ``window_steps`` updates: ``1 - 2**(-1/window_steps)``."""

    if window_steps < 1:
        raise ValueError(f"window_steps must be >= 1, got {window_steps}")
    return 1.0 - 2.0 ** (-1.0 / window_steps)


def quantile_cut(values: Tensor, population: Tensor, quantile: float) -> Tensor:
    """The ``quantile`` of ``values`` over the rows where ``population`` is true, on the device, with one sort.

    Linear interpolation between order statistics (``torch.quantile``'s default): with the population's values sorted
    ascending as ``v`` and ``n`` of them, ``pos = q * (n - 1)`` and the cut is ``v[floor(pos)] + (pos - floor(pos)) *
    (v[ceil(pos)] - v[floor(pos)])``. Returns a float64 (1,) tensor, NaN when the population is empty. Rows outside the
    population are sorted last (keyed +inf) and never read. ``torch.quantile`` itself is not used: it needs the
    population gathered first (a host read of its size) and refuses inputs above 16 M elements.
    """

    rows = int(values.shape[0])
    if rows == 0:
        return torch.full((1,), float("nan"), dtype=torch.float64, device=values.device)
    count = population.sum()
    keyed = torch.where(population, values.float(), torch.full_like(values, float("inf"), dtype=torch.float32))
    ordered = torch.sort(keyed).values
    q = torch.tensor([quantile], dtype=torch.float64, device=values.device)
    n = count.to(torch.float64)
    position = (q * (n - 1.0)).clamp(min=0.0)
    low = position.floor()
    high = position.ceil()
    low_value = ordered.index_select(0, low.to(torch.int64).clamp(max=rows - 1)).to(torch.float64)
    high_value = ordered.index_select(0, high.to(torch.int64).clamp(max=rows - 1)).to(torch.float64)
    cut = low_value + (position - low) * (high_value - low_value)
    return torch.where(n > 0, cut, torch.full_like(cut, float("nan")))


def low_contribution_rows(contribution: Tensor, population: Tensor, quantile: float) -> tuple[Tensor, Tensor]:
    """The low-contribution bit: the rows of ``population`` whose ``contribution`` average is at or below the
    population's ``quantile`` (bool (N,)), and that cut (float64 (1,), NaN for an empty population). Device only.

    Rows whose average is not finite leave the population first: ``torch.sort`` orders NaN after the +inf key that
    marks rows outside the population, so a NaN row counted in the population would move the cut onto those rows (or
    make it NaN, and then no row gets the bit). A NaN average never recovers (a lerp from NaN stays NaN), so such a
    row is simply never low-contribution."""

    population = population & contribution.isfinite()
    cut = quantile_cut(contribution, population, quantile)
    low = population & (contribution.to(torch.float64) <= cut[0])
    return low, cut


def select_fold_backend(device: torch.device) -> FoldBackend:
    """``kernel`` (the fused fold) for a CUDA device, ``torch`` otherwise or when ``NUREC_TRACKER_FOLD=torch``;
    raises on any other value of the variable than ``torch``, ``auto`` or empty."""

    requested = os.environ.get(FOLD_BACKEND_ENV, "auto")
    if requested not in ("auto", "torch", ""):
        raise ConvergenceTrackerError(f"{FOLD_BACKEND_ENV}={requested!r}: expected 'torch' or 'auto' (or unset)")
    if requested == "torch" or torch.device(device).type != "cuda":
        return "torch"
    return "kernel"


def _resolve_device(device: torch.device | str) -> torch.device:
    """A concrete device: a bare ``cuda`` becomes the current CUDA device; without CUDA it is refused."""

    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        if not torch.cuda.is_available():
            raise ConvergenceTrackerError(f"device {device!r} asks for CUDA, but no CUDA device is available")
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def _check_rows(name: str, tensor: Tensor, rows: int, device: torch.device) -> None:
    if tuple(tensor.shape) != (rows,):
        raise ConvergenceTrackerError(f"{name} has shape {tuple(tensor.shape)}, expected ({rows},)")
    if tensor.device != device:
        raise ConvergenceTrackerError(f"{name} is on {tensor.device}, the tracker is on {device}")


def _require_step(step: int | None, what: str) -> int:
    if step is None:
        raise ConvergenceTrackerError(f"a {what} event without a step cannot give birth steps")
    return int(step)


class ConvergenceTracker:
    """The per-row contribution average, birth step and tag of one layer (see the module docstring).

    Per update (``fold_contribution``, or the fused launch of ``fold_layers_fused``): ``contribution = opacity *
    radii**2 * visible`` lerped into the average with ``ema_alpha(window_steps)``. Integer radii are taken as they
    are (the mask's multiplication gives 0 where it is false); floating-point radii are zeroed outside the mask first,
    because a NaN or inf radius of an invisible row would otherwise poison the average (``opacity * inf * 0`` is NaN).

    Per refresh (``refresh``): ``live = not (opacity <= dead_opacity)``, the population of the cut is the live rows at
    least ``warmup_steps`` past their birth, and the low-contribution bit comes from ``low_contribution_rows``. One
    refresh reads nothing back to the host.
    """

    def __init__(
        self,
        config: ConvergenceTrackerConfig,
        layer: str,
        rows: int,
        step: int,
        device: torch.device | str,
    ) -> None:
        if rows < 0:
            raise ConvergenceTrackerError(f"layer {layer}: {rows} rows")
        self._config = config
        self._layer = layer
        self._device = _resolve_device(device)
        self._alpha = ema_alpha(config.window_steps)
        self._dead_opacity = float(config.dead_opacity)
        self._rows = int(rows)
        self._contribution = torch.zeros((rows,), dtype=torch.float32, device=self._device)
        self._birth = torch.full((rows,), int(step), dtype=torch.int32, device=self._device)
        self._tags = torch.full((rows,), FRESH_TAG, dtype=torch.uint8, device=self._device)
        self._updates_since_refresh = 0
        self._last_update_step: int | None = None
        self._last_refresh_step: int | None = None
        self._start_step = int(step)
        self._generation = 0
        # The rows appended since the glue last marked the tracker aligned have birth steps after this step.
        self._aligned_step = int(step)
        self._born_since_aligned = False

    # ----------------------------------------------------------------------------------------------- properties
    @property
    def layer(self) -> str:
        return self._layer

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def start_step(self) -> int:
        return self._start_step

    @property
    def updates_since_last_refresh(self) -> int:
        return self._updates_since_refresh

    @property
    def refresh_steps(self) -> int:
        return int(self._config.refresh_steps)

    @property
    def tags_step(self) -> int:
        """The global step the current tags were computed at: the last refresh, or the start step before any."""
        return self._last_refresh_step if self._last_refresh_step is not None else self._start_step

    @property
    def generation(self) -> int:
        """Moves at every refresh, row event and alignment that changed what the readers see (the donor gate's cache
        key)."""
        return self._generation

    @property
    def fold_alpha(self) -> float:
        """The fold weight ``ema_alpha(window_steps)`` (handed to the multi-layer launch)."""
        return self._alpha

    # ------------------------------------------------------------------------------------------- per-step path
    def _check_update(self, step: int) -> None:
        if self._last_update_step is not None and step <= self._last_update_step:
            raise ConvergenceTrackerError(
                f"layer {self._layer}: update at step {step} after an update at step {self._last_update_step}; "
                "steps must increase"
            )

    def fold_contribution(self, step: int, visible: Tensor, radii: Tensor, opacity: Tensor) -> None:
        """Fold one optimiser update's contribution into the running average on the torch path. Device only.

        ``visible`` is the layer's bool (N,) update mask, ``radii`` the projected radius in pixels (N,) as the renderer
        gives it (unmasked; integer or float), ``opacity`` the activated density (N,)."""

        self._check_update(step)
        rows = self._rows
        _check_rows("visible", visible, rows, self._device)
        _check_rows("radii", radii, rows, self._device)
        _check_rows("opacity", opacity, rows, self._device)
        if visible.dtype != torch.bool:
            raise ConvergenceTrackerError(f"visible must be a bool mask, got {visible.dtype}")
        with torch.no_grad():
            if radii.dtype.is_floating_point:
                radii = torch.where(visible, radii, torch.zeros((), dtype=radii.dtype, device=radii.device))
            contribution = opacity.float() * radii.float().square() * visible
            self._contribution.lerp_(contribution, self._alpha)
        self._updates_since_refresh += 1
        self._last_update_step = step

    def fused_fold_average(
        self, step: int, visible: Tensor | None, radii: Tensor | None, density_logit: Tensor
    ) -> Tensor:
        """The checks of this layer's entry in a multi-layer launch (``fold_layers_fused``), with the density logits
        in place of the opacity (``visible`` and ``radii`` None for a layer not rendered this step); returns the
        contribution average the launch lerps in place. Count the update with :meth:`count_fused_update` once the
        launch is queued."""

        self._check_update(step)
        rows = self._rows
        if (visible is None) != (radii is None):
            raise ConvergenceTrackerError(
                f"layer {self._layer}: visible and radii are both given (rendered) or both None (not rendered)"
            )
        if visible is not None and radii is not None:
            _check_rows("visible", visible, rows, self._device)
            _check_rows("radii", radii, rows, self._device)
            if visible.dtype != torch.bool:
                raise ConvergenceTrackerError(f"visible must be a bool mask, got {visible.dtype}")
        _check_rows("density_logit", density_logit, rows, self._device)
        if density_logit.dtype != torch.float32:
            raise ConvergenceTrackerError(f"density_logit must be float32, got {density_logit.dtype}")
        return self._contribution

    def count_fused_update(self, step: int) -> None:
        """Count one update folded by a multi-layer launch (``fold_layers_fused``)."""
        self._updates_since_refresh += 1
        self._last_update_step = step

    # -------------------------------------------------------------------------------------------- row events
    def rows_relocated(self, keep: Tensor, appended: int, step: int | None) -> None:
        """A relocation (or the warm-up cull): the rows where ``keep`` is true stay in order, then ``appended`` fresh
        rows follow. One host read (the kept rows' index), as the boolean indexing of any per-row array needs."""

        birth_step = _require_step(step, "relocation")
        keep = keep.to(self._device).reshape(-1)
        if keep.dtype != torch.bool:
            raise ConvergenceTrackerError(f"layer {self._layer}: the relocation keep mask is {keep.dtype}, not bool")
        if int(keep.numel()) != self._rows:
            raise ConvergenceTrackerError(
                f"layer {self._layer}: a relocation keep mask over {int(keep.numel())} rows, the tracker holds "
                f"{self._rows}"
            )
        if appended < 0:
            raise ConvergenceTrackerError(f"layer {self._layer}: a relocation appends {appended} rows")
        kept = keep.nonzero().squeeze(1)
        self._carry(kept, int(kept.numel()), appended, birth_step)

    def rows_added(self, appended: int, step: int | None) -> None:
        """An addition: every row kept in order, ``appended`` fresh rows after them."""

        birth_step = _require_step(step, "addition")
        if appended < 0:
            raise ConvergenceTrackerError(f"layer {self._layer}: an addition appends {appended} rows")
        if appended == 0:
            return
        self._carry(None, self._rows, appended, birth_step)

    def rows_permuted(self, order: Tensor) -> None:
        """A reorder: ``new = old[order]``."""

        order = order.to(self._device, torch.int64).reshape(-1)
        if int(order.numel()) != self._rows:
            raise ConvergenceTrackerError(
                f"layer {self._layer}: a reorder over {int(order.numel())} rows, the tracker holds {self._rows}"
            )
        self._contribution = self._contribution[order]
        self._birth = self._birth[order]
        self._tags = self._tags[order]
        self._generation += 1

    def _carry(self, kept: Tensor | None, kept_rows: int, appended: int, step: int) -> None:
        def carried(values: Tensor, fill: float | int) -> Tensor:
            old = values if kept is None else values.index_select(0, kept)
            return torch.cat([old, torch.full((appended,), fill, dtype=values.dtype, device=self._device)])

        self._contribution = carried(self._contribution, 0.0)
        self._birth = carried(self._birth, step)
        self._tags = carried(self._tags, FRESH_TAG)
        self._rows = kept_rows + appended
        self._born_since_aligned = self._born_since_aligned or appended > 0
        self._generation += 1

    def mark_aligned(self, step: int) -> None:
        """The batch end at ``step`` is over: the rows appended so far are known to the readers from now on."""

        if self._born_since_aligned:
            self._generation += 1
        self._aligned_step = int(step)
        self._born_since_aligned = False

    # --------------------------------------------------------------------------------------------------- refresh
    def refresh(self, step: int, opacity: Tensor) -> None:
        """The tags at ``step`` from the layer's activated opacity after the strategy's step (see the class
        docstring). Device only."""

        if self._updates_since_refresh == 0:
            raise ConvergenceTrackerError(
                f"layer {self._layer}: refresh at step {step} without any update since the previous refresh"
            )
        if self._last_refresh_step is not None and step <= self._last_refresh_step:
            raise ConvergenceTrackerError(
                f"layer {self._layer}: refresh at step {step} after a refresh at step {self._last_refresh_step}"
            )
        _check_rows("opacity", opacity, self._rows, self._device)
        with torch.no_grad():
            # A NaN opacity counts as live, as it never compares at or below the floor.
            live = ~(opacity.float() <= self._dead_opacity)
            settled = (step - self._birth.to(torch.int64)) >= self._config.warmup_steps
            low, _ = low_contribution_rows(self._contribution, live & settled, self._config.contribution_low_quantile)
            self._tags = live.to(torch.uint8) * LIVE_BIT | low.to(torch.uint8) * CONTRIBUTION_LOW_BIT
        self._updates_since_refresh = 0
        self._last_refresh_step = step
        self._generation += 1

    # ---------------------------------------------------------------------------------------------- checkpoint
    def state_dict(self) -> dict[str, Any]:
        """The tracker's state for a checkpoint: the per-row average, birth step and tag (CPU copies, in the layer's
        current row order) and the step bookkeeping."""

        return {
            "layer": self._layer,
            "rows": self._rows,
            "contribution": self._contribution.detach().to("cpu", copy=True),
            "birth": self._birth.detach().to("cpu", copy=True),
            "tags": self._tags.detach().to("cpu", copy=True),
            "updates_since_refresh": self._updates_since_refresh,
            "last_update_step": self._last_update_step,
            "last_refresh_step": self._last_refresh_step,
            "start_step": self._start_step,
            "generation": self._generation,
            "aligned_step": self._aligned_step,
            "born_since_aligned": self._born_since_aligned,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore :meth:`state_dict` into this tracker, which must cover the same layer and row count (the rows of the
        checkpoint's parameters, saved in the same order)."""

        if state["layer"] != self._layer:
            raise ConvergenceTrackerError(
                f"layer {self._layer}: the checkpoint's tracker state is of layer {state['layer']}"
            )
        rows = int(state["rows"])
        if rows != self._rows:
            raise ConvergenceTrackerError(
                f"layer {self._layer}: the checkpoint's tracker state covers {rows} rows, the layer has {self._rows}"
            )
        restored: dict[str, Tensor] = {}
        for name, dtype in (("contribution", torch.float32), ("birth", torch.int32), ("tags", torch.uint8)):
            values = state[name]
            if not isinstance(values, Tensor) or values.dtype != dtype or tuple(values.shape) != (rows,):
                raise ConvergenceTrackerError(
                    f"layer {self._layer}: the checkpoint's {name} is not a {dtype} tensor of shape ({rows},)"
                )
            restored[name] = values.to(self._device, copy=True)
        self._contribution = restored["contribution"]
        self._birth = restored["birth"]
        self._tags = restored["tags"]
        self._updates_since_refresh = int(state["updates_since_refresh"])
        self._last_update_step = None if state["last_update_step"] is None else int(state["last_update_step"])
        self._last_refresh_step = None if state["last_refresh_step"] is None else int(state["last_refresh_step"])
        self._start_step = int(state["start_step"])
        self._generation = int(state["generation"]) + 1  # what the readers see changed: a fresh cache key
        self._aligned_step = int(state["aligned_step"])
        self._born_since_aligned = bool(state["born_since_aligned"])

    # ------------------------------------------------------------------------------------------------- readers
    def tags(self) -> Tensor:
        """The current tags, uint8 (rows,), a copy."""
        return self._tags.clone()

    def tags_view(self) -> Tensor:
        """The current tags without a copy (the donor gate); do not modify."""
        return self._tags

    def birth_steps(self) -> Tensor:
        """Each row's birth step, int32 (rows,), a copy."""
        return self._birth.clone()

    def contribution_average(self) -> Tensor:
        """The contribution running average, float32 (rows,), a copy, at any moment."""
        return self._contribution.clone()

    def unknown_rows(self) -> Tensor | None:
        """bool (rows,): the rows appended since the last ``mark_aligned`` (born in this batch end, so their average
        has seen no update); None when there is none. Device only."""

        if not self._born_since_aligned:
            return None
        return self._birth.to(torch.int64) > self._aligned_step

    def contribution_for_readers(self) -> Tensor:
        """The contribution average for the warm-up cull, float32 (rows,), a new tensor: NaN on the rows born in this
        batch end (``unknown_rows``), which the cull leaves unjudged. Device only."""

        unknown = self.unknown_rows()
        if unknown is None:
            return self._contribution.clone()
        return torch.where(unknown, torch.full_like(self._contribution, float("nan")), self._contribution)


# ------------------------------------------------------------------------------------------- the fused fold
class FusedFoldInput(NamedTuple):
    """One layer of a fused fold (``fold_layers_fused``): its tracker, this step's mask and per-row radii as the
    renderer gives them (unmasked; both None when the layer was not rendered) and its live density logits (N,) (the
    opacity is ``torch.sigmoid`` of them, computed in the launch)."""

    tracker: ConvergenceTracker
    visible: Tensor | None
    radii: Tensor | None
    density_logit: Tensor


def fold_layers_fused(step: int, inputs: Sequence[FusedFoldInput]) -> int:
    """Every layer's fold in one launch per ``fold_max_layers()`` layers (CUDA only), each bitwise the layer's
    ``fold_contribution`` with ``torch.sigmoid`` of its density logits as the opacity. Returns the number of launches.
    Device only.

    Every input is checked here, before the first launch, against everything the launch itself checks, so a refusal
    never leaves the layers of an earlier launch folded and those of a later one not (more than
    ``fold_max_layers()`` layers take several launches)."""

    if not inputs:
        raise ConvergenceTrackerError("a fused fold of no layer")
    devices = {item.tracker.device for item in inputs}
    if len(devices) > 1:
        raise ConvergenceTrackerError(
            f"the layers' trackers are on several devices ({sorted(str(device) for device in devices)}); one fused "
            "fold runs on one device"
        )
    radius_types = {item.radii.dtype for item in inputs if item.radii is not None}
    if len(radius_types) > 1:
        raise ConvergenceTrackerError(
            f"the layers' radii differ in dtype ({sorted(str(dtype) for dtype in radius_types)}); they are slices of "
            "one render's radii"
        )
    unsupported = radius_types - set(FUSED_FOLD_RADIUS_TYPES)
    if unsupported:
        raise ConvergenceTrackerError(
            f"the fused fold reads int32, int64 or float32 radii, got {sorted(str(dtype) for dtype in unsupported)}"
        )
    mask_radii = bool(radius_types) and next(iter(radius_types)).is_floating_point
    averages = [item.tracker.fused_fold_average(step, item.visible, item.radii, item.density_logit) for item in inputs]
    per_launch = fold_kernels.fold_max_layers()
    launches = 0
    for start in range(0, len(inputs), per_launch):
        chunk = range(start, min(start + per_launch, len(inputs)))
        fold_kernels.fold_layers(
            [inputs[index].visible for index in chunk],
            [inputs[index].radii for index in chunk],
            [inputs[index].density_logit for index in chunk],
            [averages[index] for index in chunk],
            [inputs[index].tracker.fold_alpha for index in chunk],
            mask_radii=mask_radii,
        )
        launches += 1
    for item in inputs:
        item.tracker.count_fused_update(step)
    return launches
