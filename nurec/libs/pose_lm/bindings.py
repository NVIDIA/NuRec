# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python binding of the pose-LM step's fused per-pixel reductions and kernel tail.

``fused_reductions`` computes, in one pass over the frame's pixels on the GPU, what the torch path of
``nurec/utils/pose_lm.py`` computes with ``tangent_contributions``, ``inverse_range``, ``gradient_and_information``,
``rotate_by_quaternion``, ``pixel_pitch`` and ``pixel_motion_metric``: the tangent gradient g (6,), the information
matrix H (6, 6), the pixel-motion metric Q (6, 6) (all float64), the count of pixels with nonzero weight (int64) and
whether g, H and Q are all finite (bool). Two kernel launches (pose_lm_cuda.cu), no host synchronisation.

``fused_tail`` is the step's tail from g, H and Q: the 6 x 6 solve, the finite guards, the trust region and
``compose_row``, as the torch tail of ``lm_update_from_stash`` computes them, on the host on CPU tensors (the CPU tests
of the algorithm on synthetic sums). ``fused_reductions_and_tail`` is the whole step in the reductions' two launches
(the same tail code runs at the end of the cross-block kernel); it is the only way the tail runs on the GPU. Both can update the optimizer's state in place (``RowInPlace``:
the parameter row, the row's visit count and the count of skipped steps).

The distance and opacity inputs are read with their element stride (the camera render's distance is channel 3 of the
packed RGB+distance output, a stride-4 view; making it contiguous would copy the frame every step), and
``fused_reductions_and_tail`` takes an optional ``StepWorkspace``: the seven output tensors, allocated once and written
again at every step instead of seven allocations per step. Both give the same bytes as contiguous inputs and fresh
outputs (``pose_lm_kernels_test.py``).

The extension is imported on first use, so importing this module (e.g. on a CPU-only path) loads no CUDA library.
"""

from __future__ import annotations

import functools

from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import torch


class FusedReductions(NamedTuple):
    gradient: torch.Tensor  # (6,) float64
    information: torch.Tensor  # (6, 6) float64, n * sum_p w_p g_p g_p^T
    metric: torch.Tensor  # (6, 6) float64
    n_used_pixels: torch.Tensor  # () int64
    finite: torch.Tensor  # () bool: every entry of gradient, information and metric is finite


# The kernels' launch geometry and output sizes (pose_lm_cuda.cu: kThreads, kColumns, kOutputs, kTailOutputs).
_THREADS = 256
_COLUMNS = 45
_OUTPUTS = 78
_TAIL_OUTPUTS = 14
_ROW_DIM = 9


@functools.cache
def _extension() -> Any:
    import nurec.libs.pose_lm.libpose_lm_cuda_cc as extension  # type: ignore  # loaded after torch (its libraries)

    return extension


def _strided_vector(tensor: torch.Tensor) -> torch.Tensor:
    """A 1-D input as the kernel reads it: unchanged when its stride is positive (read in place), else (a broadcast,
    stride 0, or not 1-D) made contiguous as before; the extension checks the shape."""
    return tensor if tensor.dim() == 1 and tensor.stride(0) >= 1 else tensor.contiguous()


def fused_reductions(
    rays: torch.Tensor,
    ray_grads: torch.Tensor,
    rotations_xyzw: torch.Tensor,
    distance: torch.Tensor,
    opacity: torch.Tensor,
    *,
    width: int,
    height: int,
    min_opacity: float,
    drop_sky: bool,
) -> FusedReductions:
    """The frame's reductions from float32 CUDA tensors (rays and ray gradients (N, 6), rotations (N, 4) XYZW, distance
    and opacity (N,), N = width * height, row-major). Raises (RuntimeError from the extension) on a wrong dtype, shape
    or device; non-contiguous rays, gradients and rotations are made contiguous, distance and opacity are read with
    their stride."""
    out, count, finite = _extension().reductions(
        rays.contiguous(),
        ray_grads.contiguous(),
        rotations_xyzw.contiguous(),
        _strided_vector(distance),
        _strided_vector(opacity),
        int(width),
        int(height),
        float(min_opacity),
        bool(drop_sky),
    )
    return FusedReductions(
        gradient=out[:6],
        information=out[6:42].view(6, 6),
        metric=out[42:].view(6, 6),
        n_used_pixels=count,
        finite=finite,
    )


@dataclass(frozen=True)
class TailSettings:
    """The tail's constants: ``kappa`` and ``damping`` of the step, the prior's diagonal entries (translation x3,
    rotation x3) exactly as ``prior_matrix`` forms them, and the trust region radii in pixels."""

    kappa: float
    damping: float
    prior_translation: float
    prior_rotation: float
    trust_region_px: float
    trust_region_px_early: float


@dataclass(frozen=True)
class RowInPlace:
    """The optimizer state the tail updates in place: ``parameter[row_index]`` (the row the step reads) gets the new row,
    ``visits[row_index]`` (int64) the finite flag and ``skipped_non_finite`` (int64, 0-d) its negation; the early trust
    region is ``visits[row_index] < early_visits`` read before the update."""

    parameter: torch.Tensor
    row_index: int
    visits: torch.Tensor
    skipped_non_finite: torch.Tensor
    early_visits: int


@dataclass(frozen=True)
class StepWorkspace:
    """The fused step's seven outputs, reused across steps of one resolution, device and row dtype (``allocate``).
    The step's results are views of these tensors, so a result is overwritten by the next step that uses the same
    workspace."""

    n_pixels: int
    tensors: tuple[torch.Tensor, ...]  # parts, out, count, sums_finite, tail, new_row, finite

    @staticmethod
    def allocate(n_pixels: int, device: torch.device, row_dtype: torch.dtype) -> "StepWorkspace":
        if n_pixels <= 0:
            raise ValueError(f"pose-LM workspace: {n_pixels} pixels")
        blocks = (n_pixels + _THREADS - 1) // _THREADS
        return StepWorkspace(
            n_pixels=n_pixels,
            tensors=(
                torch.empty((_COLUMNS, blocks), dtype=torch.float64, device=device),
                torch.empty((_OUTPUTS,), dtype=torch.float64, device=device),
                torch.empty((), dtype=torch.int64, device=device),
                torch.empty((), dtype=torch.bool, device=device),
                torch.empty((_TAIL_OUTPUTS,), dtype=torch.float64, device=device),
                torch.empty((_ROW_DIM,), dtype=row_dtype, device=device),
                torch.empty((), dtype=torch.bool, device=device),
            ),
        )


class FusedTail(NamedTuple):
    delta: torch.Tensor  # (6,) float64, the applied (clipped) step
    delta_unclipped: torch.Tensor  # (6,) float64, before the trust region
    trust_scale: torch.Tensor  # () float64
    rms_px: torch.Tensor  # () float64
    new_row: torch.Tensor  # (9,) in the row's dtype
    finite: torch.Tensor  # () bool


def _tail_keywords(
    settings: TailSettings,
    alpha: float | torch.Tensor,
    early: Optional[bool | torch.Tensor],
    in_place: Optional[RowInPlace],
) -> dict[str, Any]:
    if in_place is not None and early is not None:
        raise ValueError("pose-LM tail: in place, early is visits[row_index] < early_visits; pass early=None")
    if in_place is None and early is None:
        raise ValueError("pose-LM tail: early is required unless the tail updates the optimizer state in place")
    return {
        "kappa": float(settings.kappa),
        "damping": float(settings.damping),
        "prior_translation": float(settings.prior_translation),
        "prior_rotation": float(settings.prior_rotation),
        "trust_region_px": float(settings.trust_region_px),
        "trust_region_px_early": float(settings.trust_region_px_early),
        "alpha": None if isinstance(alpha, torch.Tensor) else float(alpha),
        "alpha_tensor": alpha if isinstance(alpha, torch.Tensor) else None,
        "early": None if early is None or isinstance(early, torch.Tensor) else bool(early),
        "early_tensor": early if isinstance(early, torch.Tensor) else None,
        "parameter": None if in_place is None else in_place.parameter,
        "visits": None if in_place is None else in_place.visits,
        "skipped_non_finite": None if in_place is None else in_place.skipped_non_finite,
        "row_index": 0 if in_place is None else int(in_place.row_index),
        "early_visits": 0 if in_place is None else int(in_place.early_visits),
    }


def _views(tail: torch.Tensor, new_row: torch.Tensor, finite: torch.Tensor) -> FusedTail:
    return FusedTail(
        delta=tail[:6],
        delta_unclipped=tail[6:12],
        trust_scale=tail[12],
        rms_px=tail[13],
        new_row=new_row,
        finite=finite,
    )


def fused_tail(
    sums: torch.Tensor,
    sums_finite: torch.Tensor,
    row: torch.Tensor,
    settings: TailSettings,
    *,
    alpha: float | torch.Tensor,
    early: Optional[bool | torch.Tensor],
    in_place: Optional[RowInPlace] = None,
) -> FusedTail:
    """The step's tail from ``sums`` ((78,) float64: g, H row-major, Q row-major, as the reductions return them) and
    ``sums_finite`` (() bool) for the pose offset ``row`` ((9,) float32 or float64). An alpha tensor must hold one
    float64 and an early tensor one bool, on the row's device. CPU tensors only (host code); on CUDA the tail runs
    inside ``fused_reductions_and_tail``."""
    tail, new_row, finite = _extension().tail(
        sums, sums_finite, row, **_tail_keywords(settings, alpha, early, in_place)
    )
    return _views(tail, new_row, finite)


def fused_reductions_and_tail(
    rays: torch.Tensor,
    ray_grads: torch.Tensor,
    rotations_xyzw: torch.Tensor,
    distance: torch.Tensor,
    opacity: torch.Tensor,
    *,
    width: int,
    height: int,
    min_opacity: float,
    drop_sky: bool,
    row: torch.Tensor,
    settings: TailSettings,
    alpha: float | torch.Tensor,
    early: Optional[bool | torch.Tensor],
    in_place: Optional[RowInPlace] = None,
    workspace: Optional[StepWorkspace] = None,
) -> tuple[FusedReductions, FusedTail]:
    """``fused_reductions`` and ``fused_tail`` in the reductions' two launches (CUDA tensors only). ``workspace``: the
    outputs are written into it instead of new tensors (its pixel count must be the frame's)."""
    if workspace is not None and workspace.n_pixels != width * height:
        raise ValueError(
            f"pose-LM workspace: allocated for {workspace.n_pixels} pixels, the frame has {width} x {height}"
        )
    out, count, sums_finite, tail, new_row, finite = _extension().reductions_and_tail(
        rays.contiguous(),
        ray_grads.contiguous(),
        rotations_xyzw.contiguous(),
        _strided_vector(distance),
        _strided_vector(opacity),
        int(width),
        int(height),
        float(min_opacity),
        bool(drop_sky),
        row,
        **_tail_keywords(settings, alpha, early, in_place),
        workspace=None if workspace is None else list(workspace.tensors),
    )
    reductions = FusedReductions(
        gradient=out[:6],
        information=out[6:42].view(6, 6),
        metric=out[42:].view(6, 6),
        n_used_pixels=count,
        finite=sums_finite,
    )
    return reductions, _views(tail, new_row, finite)
