# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Levenberg-Marquardt pose step for the free-pose camera offsets.

The ``PoseLM`` optimizer (nurec/utils/optim.py) steps a frame's camera pose offset from the loss gradients of the
frame's world rays, which the camera view geometry stashes (``PoseLMStash``). This module holds the math: the per-pixel
tangent gradients, the information matrix, the damped solve, the trust region and the write-back to the 9-D pose offset.

One camera frame is rendered per training step. Its pose offset is a
row ``r = (t, d6)`` of ``CameraFreePoseViewGeometry.embeds`` (``nn.Embedding(n_frames, 9)``): ``D(r) = [R6(d6), t]``
applied on the right of the recorded pose, ``T_corrected = T_recorded @ D(r)`` (camera space, both shutter ends;
``SensorModelComputations.compute_poses_calib``). The rays the renderer reads are built from the corrected pose, so the
loss gradient of every pixel's world ray ``(o_p, d_p)`` carries the pose gradient of that pixel. This module turns those
per-pixel ray gradients into a 6-D tangent step and writes it back to the 9-D row.

Tangent. A perturbation ``xi = (tau, omega)`` of the corrected pose in camera space, ``T @ Exp(xi)`` with
``Exp(xi) = [exp([omega]x), tau]``, moves pixel ``p`` (rolling-shutter pose ``R_p, t_p``, camera-frame direction
``d_c = R_p^T d_p``) as

    o_p(xi) = t_p + Rbar_p tau,        Rbar_p = (1 - a_p) R_start + a_p R_end   (the shutter interpolation is a lerp of
                                                                                 the two ends' translations)
    d_p(xi) = R_p exp([omega]x) d_c   (slerp(R_s E, R_e E, a) = slerp(R_s, R_e, a) E exactly, for any rotation E)

so with the ray gradients ``v_o = dL/do_p`` and ``v_d = dL/dd_p`` the pixel's tangent gradient is

    g_p = [ Rbar_p^T v_o ;  d_c x (R_p^T v_d) ] = [ Rbar_p^T v_o ;  R_p^T (d_p x v_d) ]

and the tangent gradient of the loss is ``g = sum_p g_p`` (chain rule: the rays are the only path from the row to the
loss). This module uses ``R_p`` for ``Rbar_p``. With
``R_p = R_s exp(a theta K)`` (unit axis K, ``theta`` the turn between the frame's start and end poses),
``Rbar_p - R_p = R_s [(a sin theta - sin(a theta)) K + (a (1 - cos theta) - (1 - cos(a theta))) K^2]``, so per pixel
``|Rbar_p - R_p| <= |a sin theta - sin(a theta)| + |a (1 - cos theta) - (1 - cos(a theta))|
= a (1 - a) theta^2 / 2 + O(theta^3) <= theta^2 / 8``: below 1e-5 for a 0.5 degree turn (9.5e-6). The bound holds
per pixel on ``|g_p - g_p exact| / |v_o|``; the summed gradient's relative error can be larger where the pixels'
gradients cancel. The rotation part is exact. The CPU test checks both statements.

Information. ``H = n * sum_p w_p g_p g_p^T`` with ``n`` the frame's pixel count. Under the L1 photometric term each
pixel's gradient is a sign times its Jacobian, so the outer products square the signs away and ``H`` has the shape of
the Gauss-Newton matrix; its scale relative to the loss's curvature is one scalar ``kappa`` (about 2.5 times the
residual density at zero for 0.8 L1 averaged over pixels, larger with SSIM and decorrelated colour channels); the
shipped recipe uses 8. The factor ``n`` makes ``kappa`` independent of the resolution.

Step. ``delta = -alpha (kappa H + lambda diag(kappa H) + P)^-1 g`` with the prior ``P = (c / n) diag(sigma_t^-2 x 3,
sigma_r^-2 x 3)`` (``c`` converts the per-pixel log-likelihood to the loss: 0.8 b / 3 for a Laplace residual of scale
b averaged over three colour channels), then a trust region on the RMS pixel motion over the frame, and the
composition ``D(r) @ Exp(delta)`` written back through ``matrix_to_rotation_6d`` so the three first-order-inert
entries of the 6-D rotation stay canonical.

Pixels. The trust region's pixel is a pixel of the rendered training frame: the pitch is read from the stashed rays,
which are built at the training subsample, so ``tau = 1`` is one training pixel, which spans several full-resolution
pixels when the training images are subsampled.

Reductions. The per-pixel part of the step (g, H, Q and the count of used pixels) has two
implementations with the same definitions: the torch functions of this module (``torch_reductions``; the CPU path and
the reference) and one fused CUDA pass (``nurec/libs/pose_lm``, two kernel launches instead of about a hundred small
ones, each of which read the frame's per-pixel tensors again). ``lm_update_from_stash(reductions="auto")`` uses the
fused pass when the stash is on CUDA and the torch functions otherwise; the environment variable
``NUREC_POSE_LM_REDUCTIONS=torch`` forces the torch functions on CUDA (A/B tests), and ``reductions="torch"`` or
``"fused"`` selects one explicitly. The fused pass takes float32 stashes only and fails loudly otherwise (no silent
fallback). The two agree to about 1e-7 relative (per-pixel float32 products in a different order;
``nurec/libs/pose_lm/pose_lm_kernels_test.py``, a GPU test).

Tail. What follows the reductions (the 6 x 6 solve, the finite guards, the trust region and
``compose_row``) is about a hundred float64 torch ops on a 6 x 6 problem, each a kernel launch on CUDA. With the fused
reductions it runs instead at the end of the reductions' second kernel (``nurec/libs/pose_lm``,
``fused_reductions_and_tail``): the whole update is two launches. ``lm_update_from_stash(tail="auto")`` picks that
kernel tail exactly when the reductions are fused; the torch tail of this module stays the reference and the CPU
path, and ``NUREC_POSE_LM_TAIL=torch`` forces it on CUDA (A/B tests). ``lm_step_row_in_place`` is the optimizer's step
of one row (the row, its visit count and the count of skipped steps updated in place); on the kernel tail the kernel
itself writes them, so ``PoseLM.step`` is the stash and one call. The kernel agrees with the torch tail to rounding
(its own LU solve; ``nurec/libs/pose_lm/pose_lm_tail_test.py`` on the CPU, ``pose_lm_kernels_test.py`` on the GPU).

Host synchronisation. The code is written to avoid it: no ``.item()``/``float()`` on device tensors, the 6 x 6 solves
use ``torch.linalg.solve_ex`` without its error check (a failed solve gives a non-finite step instead), and device
scalars are made with ``torch.full`` (or are Python scalars in ``torch.where``). This was reasoned from the code, not
measured with a CUDA sync profiler.

Non-finite guard. If the gradient, the information matrix, the pixel metric, a solve or the step is not finite, the
update leaves the row unchanged and reports ``finite = False`` (never a NaN row); the trust region clips a step whose
RMS pixel motion is not finite to zero.
"""

from __future__ import annotations

import functools
import math
import os

from dataclasses import dataclass
from typing import Literal, NamedTuple, Optional

import torch

from nurec.libs.pose_lm.bindings import (
    RowInPlace,
    StepWorkspace,
    TailSettings,
    fused_reductions,
    fused_reductions_and_tail,
)
from nurec.utils.geometry import matrix_to_rotation_6d, rotation_6d_to_matrix


__all__ = [
    "REDUCTIONS_ENV",
    "TAIL_ENV",
    "PoseLMReductions",
    "PoseLMRowState",
    "PoseLMSettings",
    "PoseLMStash",
    "PoseLMUpdate",
    "compose_row",
    "gradient_and_information",
    "inverse_range",
    "lm_step",
    "lm_step_row_in_place",
    "lm_update_from_stash",
    "pixel_motion_metric",
    "pixel_pitch",
    "prior_matrix",
    "rotate_by_quaternion",
    "row_to_rotation_translation",
    "select_reductions",
    "select_tail",
    "skew",
    "so3_exp",
    "so3_log",
    "stash_reductions",
    "tangent_contributions",
    "torch_reductions",
    "trust_region",
]

POSE_ROW_DIM = 9
TANGENT_DIM = 6

REDUCTIONS_ENV = "NUREC_POSE_LM_REDUCTIONS"  # "torch" forces the torch reductions on CUDA; unset or "auto": the default
ReductionsChoice = Literal["auto", "torch", "fused"]
TAIL_ENV = "NUREC_POSE_LM_TAIL"  # "torch" forces the torch tail after fused reductions; unset or "auto": the default
TailChoice = Literal["auto", "torch", "kernel"]


@dataclass
class PoseLMStash:
    """One rendered camera frame's per-pixel ray data for the pose step (filled in three stages within one step).

    Created by ``CameraFreePoseViewGeometry`` when the world rays are built (``rays``, ``rotations_xyzw``), completed by
    the rays' backward hook (``ray_grads``) and by the training system after the forward (``distance``, ``opacity``).
    Every tensor is detached and flat over the ``height * width`` pixels in row-major order (index ``y * width + x``).
    """

    unique_frame_idx: int
    width: int
    height: int
    rays: torch.Tensor  # (N, 6) world origin and unit direction per pixel, NuRec world space
    rotations_xyzw: torch.Tensor  # (N, 4) per-pixel camera-to-world rotation (rolling-shutter pose), XYZW quaternion
    ray_grads: Optional[torch.Tensor] = None  # (N, 6) dL/d(origin, direction)
    distance: Optional[torch.Tensor] = None  # (N,) rendered (opacity-weighted) hit distance
    opacity: Optional[torch.Tensor] = None  # (N,) rendered opacity of the Gaussians (the sky composite excluded)

    def __post_init__(self) -> None:
        n = self.width * self.height
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"PoseLMStash: resolution {self.width}x{self.height} is empty")
        if tuple(self.rays.shape) != (n, 6):
            raise ValueError(f"PoseLMStash: rays have shape {tuple(self.rays.shape)}, expected ({n}, 6)")
        if tuple(self.rotations_xyzw.shape) != (n, 4):
            raise ValueError(
                f"PoseLMStash: per-pixel rotations have shape {tuple(self.rotations_xyzw.shape)}, expected ({n}, 4)"
            )

    @property
    def n_pixels(self) -> int:
        return self.width * self.height

    def receive_gradient(self, grad: torch.Tensor) -> None:
        """Backward hook on the world-ray tensor: keep the loss gradient of every pixel's ray (one backward only)."""
        if self.ray_grads is not None:
            raise RuntimeError(
                f"PoseLMStash (frame {self.unique_frame_idx}): the world rays received a second gradient; the pose "
                "step supports one backward per rendered frame"
            )
        if tuple(grad.shape) != tuple(self.rays.shape):
            raise RuntimeError(
                f"PoseLMStash (frame {self.unique_frame_idx}): ray gradient shape {tuple(grad.shape)} differs from the "
                f"rays {tuple(self.rays.shape)}"
            )
        self.ray_grads = grad.detach()

    def attach_render(self, distance: torch.Tensor, opacity: torch.Tensor) -> None:
        """The rendered hit distance and opacity of this frame (any shape with ``n_pixels`` elements)."""
        if self.distance is not None or self.opacity is not None:
            raise RuntimeError(f"PoseLMStash (frame {self.unique_frame_idx}): render outputs attached twice")
        for name, value in (("distance", distance), ("opacity", opacity)):
            if value.numel() != self.n_pixels:
                raise RuntimeError(
                    f"PoseLMStash (frame {self.unique_frame_idx}): rendered {name} has {value.numel()} elements, the "
                    f"rays {self.n_pixels} (is the render the frame whose rays were stashed?)"
                )
        self.distance = distance.detach().reshape(-1)
        self.opacity = opacity.detach().reshape(-1)

    @property
    def complete(self) -> bool:
        return self.ray_grads is not None and self.distance is not None and self.opacity is not None


@dataclass(frozen=True)
class PoseLMSettings:
    """The step's constants (``alpha`` comes from the optimizer's scheduled learning rate)."""

    damping: float = 1.0e-2  # lambda: M = kappa H + lambda diag(kappa H) + P
    kappa: float = 8.0  # scale of H relative to the loss curvature (8: the shipped recipe)
    prior_translation_m: float = 1.0e-3  # sigma_t, the run-to-run floor of the corrections (0.1 cm)
    prior_rotation_deg: float = 0.01  # sigma_r, the run-to-run floor (0.01 degrees)
    prior_loss_scale: float = 8.0e-3  # c: per-pixel log-likelihood to loss (0.8 b / 3, b = 0.03)
    trust_region_px: float = 1.0  # tau: RMS pixel motion cap per step
    trust_region_px_early: float = 0.5  # tau while the row has fewer than ``early_visits`` pose steps
    early_visits: int = 1
    min_opacity: float = 0.5  # pixels below this rendered opacity have no surface (sky): no range
    drop_sky: bool = True  # leave pixels without a surface out of g and H

    def __post_init__(self) -> None:
        checks: list[tuple[bool, str]] = [
            (math.isfinite(self.damping) and self.damping >= 0.0, f"damping must be >= 0, got {self.damping}"),
            (math.isfinite(self.kappa) and self.kappa > 0.0, f"kappa must be > 0, got {self.kappa}"),
            (
                math.isfinite(self.prior_translation_m) and self.prior_translation_m > 0.0,
                f"prior_translation_m must be > 0, got {self.prior_translation_m}",
            ),
            (
                math.isfinite(self.prior_rotation_deg) and self.prior_rotation_deg > 0.0,
                f"prior_rotation_deg must be > 0, got {self.prior_rotation_deg}",
            ),
            (
                math.isfinite(self.prior_loss_scale) and self.prior_loss_scale > 0.0,
                f"prior_loss_scale must be > 0 (it keeps the step's matrix invertible), got {self.prior_loss_scale}",
            ),
            (self.trust_region_px > 0.0, f"trust_region_px must be > 0, got {self.trust_region_px}"),
            (self.trust_region_px_early > 0.0, f"trust_region_px_early must be > 0, got {self.trust_region_px_early}"),
            (self.early_visits >= 0, f"early_visits must be >= 0, got {self.early_visits}"),
            (0.0 <= self.min_opacity < 1.0, f"min_opacity must be in [0, 1), got {self.min_opacity}"),
        ]
        problems = [message for ok, message in checks if not ok]
        if problems:
            raise ValueError("PoseLMSettings: " + "; ".join(problems))


@dataclass
class PoseLMUpdate:
    """One frame's pose step. Tensors stay on the device. When ``finite`` is False the row is unchanged and the
    applied step is zero."""

    new_row: torch.Tensor  # (9,) in the row's dtype
    delta: torch.Tensor  # (6,) applied tangent step (tau, omega), float64
    delta_unclipped: torch.Tensor  # (6,) before the trust region
    trust_scale: torch.Tensor  # () factor the trust region applied (1 when inactive)
    rms_px: torch.Tensor  # () RMS pixel motion of the applied step
    gradient: torch.Tensor  # (6,) tangent gradient g
    information: torch.Tensor  # (6, 6) H (without kappa)
    metric: torch.Tensor  # (6, 6) Q: RMS pixel motion squared = delta^T Q delta
    n_used_pixels: torch.Tensor  # () pixels with nonzero weight in g and H
    finite: torch.Tensor  # () bool: every input of the step and the step itself were finite (else the row is unchanged)
    reductions: Literal["torch", "fused"]  # which implementation computed g, H, Q and the count
    tail: Literal["torch", "kernel"]  # which implementation computed the step from g, H, Q (select_tail)


class PoseLMReductions(NamedTuple):
    """The per-pixel part of one frame's step, from either implementation (``stash_reductions``)."""

    gradient: torch.Tensor  # (6,) float64, g = sum_p w_p g_p
    information: torch.Tensor  # (6, 6) float64, H = n sum_p w_p g_p g_p^T
    metric: torch.Tensor  # (6, 6) float64, Q of pixel_motion_metric
    n_used_pixels: torch.Tensor  # () int64, pixels with nonzero weight
    finite: torch.Tensor  # () bool, every entry of g, H and Q is finite
    backend: Literal["torch", "fused"]


# --------------------------------------------------------------------------- #
# SO(3) helpers (float64 recommended)
# --------------------------------------------------------------------------- #


def skew(v: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) with ``skew(a) @ b == a x b``."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    # one stack of the nine entries (row-major), then a view: fewer kernel launches than a stack of row stacks
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rotation vector (..., 3) -> rotation matrix (..., 3, 3) (Rodrigues, Taylor below 1e-4 rad; finite gradients
    at zero)."""
    theta2 = (omega * omega).sum(-1)
    small = theta2 < 1.0e-8
    safe = torch.where(small, 1.0, theta2).sqrt()
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(safe) / safe)
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(safe)) / (safe * safe))
    k = skew(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand(k.shape)
    return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (..., 3, 3) -> rotation vector (..., 3), for angles below pi (corrections are small); finite
    gradients at the identity."""
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos = (trace - 1.0) / 2.0
    vee = torch.stack(
        (
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ),
        dim=-1,
    )
    small = cos > 1.0 - 5.0e-9  # theta below 1e-4 rad
    theta = torch.acos(torch.where(small, 0.0, cos.clamp(-1.0, 1.0)))
    # theta / (2 sin theta) = 1/2 + theta^2 / 12 + ..., theta^2 = 2 (1 - cos) + ...
    factor = torch.where(small, 0.5 + (1.0 - cos) / 6.0, theta / (2.0 * torch.sin(theta)))
    return factor[..., None] * vee


def rotate_by_quaternion(q_xyzw: torch.Tensor, v: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate vectors (..., 3) by unit quaternions (..., 4, XYZW); ``inverse`` applies the transpose rotation."""
    q = q_xyzw / q_xyzw.norm(dim=-1, keepdim=True)
    u = -q[..., :3] if inverse else q[..., :3]
    w = q[..., 3:4]
    uv = torch.linalg.cross(u, v, dim=-1)
    return v + 2.0 * (w * uv + torch.linalg.cross(u, uv, dim=-1))


def _all_finite(*tensors: torch.Tensor) -> torch.Tensor:
    """() bool: every entry of every tensor is finite. ``x - x`` is 0 exactly for a finite float and NaN for an infinite
    or NaN one, so this is ``torch.isfinite(...).all()`` over the concatenation in four launches whatever the count of
    tensors (``torch.isfinite`` alone is four elementwise kernels per tensor)."""
    flat = torch.cat([tensor.reshape(-1) for tensor in tensors])
    return ((flat - flat) == 0).all()


def row_to_rotation_translation(row: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A 9-D pose offset (..., 9) -> (rotation (..., 3, 3), translation (..., 3)) exactly as ``compute_poses_calib``."""
    if row.shape[-1] != POSE_ROW_DIM:
        raise ValueError(f"pose offsets have {POSE_ROW_DIM} entries, got shape {tuple(row.shape)}")
    return rotation_6d_to_matrix(row[..., 3:]), row[..., :3]


def compose_row(row: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """``D(row) @ Exp(delta)`` as a canonical 9-D row: translation ``t + R tau``, rotation ``R exp(omega)``.

    Computed in float64 and returned in the row's dtype; the 6-D part is written through ``matrix_to_rotation_6d``, so
    the rotation's first two rows are orthonormal and the three first-order-inert entries are their exact values.
    """
    if delta.shape[-1] != TANGENT_DIM:
        raise ValueError(f"tangent steps have {TANGENT_DIM} entries, got shape {tuple(delta.shape)}")
    rotation, translation = row_to_rotation_translation(row.to(torch.float64))
    delta64 = delta.to(torch.float64)
    tau, omega = delta64[..., :3], delta64[..., 3:]
    new_translation = translation + (rotation @ tau.unsqueeze(-1)).squeeze(-1)
    new_rotation = rotation @ so3_exp(omega)
    return torch.cat((new_translation, matrix_to_rotation_6d(new_rotation)), dim=-1).to(row.dtype)


# --------------------------------------------------------------------------- #
# Per-pixel quantities
# --------------------------------------------------------------------------- #


def tangent_contributions(rays: torch.Tensor, ray_grads: torch.Tensor, rotations_xyzw: torch.Tensor) -> torch.Tensor:
    """Per-pixel tangent gradients ``g_p = [R_p^T v_o ; R_p^T (d_p x v_d)]`` (N, 6), in the inputs' dtype."""
    if rays.shape != ray_grads.shape or rays.shape[-1] != 6:
        raise ValueError(f"rays {tuple(rays.shape)} and ray gradients {tuple(ray_grads.shape)} must both be (N, 6)")
    v_o, v_d = ray_grads[..., :3], ray_grads[..., 3:]
    directions = rays[..., 3:]
    g_translation = rotate_by_quaternion(rotations_xyzw, v_o, inverse=True)
    g_rotation = rotate_by_quaternion(rotations_xyzw, torch.linalg.cross(directions, v_d, dim=-1), inverse=True)
    return torch.cat((g_translation, g_rotation), dim=-1)


def inverse_range(distance: torch.Tensor, opacity: torch.Tensor, min_opacity: float) -> torch.Tensor:
    """1 / hit range per pixel (the rendered distance is opacity-weighted); 0 where there is no surface."""
    has_surface = (opacity >= min_opacity) & (distance > 0.0)
    safe_distance = torch.where(has_surface, distance, 1.0)
    range_ = safe_distance / opacity.clamp_min(1.0e-6)
    return torch.where(has_surface, 1.0 / range_, 0.0)


def pixel_pitch(directions: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Angle (radians) between each pixel's ray and its grid neighbours, averaged (N,): the camera model's local
    radians per pixel, read from the rays themselves (no camera-model code)."""
    if directions.shape[0] != width * height:
        raise ValueError(f"{directions.shape[0]} directions for a {width}x{height} grid")
    if width < 2 or height < 2:
        raise ValueError(f"pixel pitch needs at least a 2x2 grid, got {width}x{height}")
    d = directions.reshape(height, width, 3)
    horizontal = torch.atan2(
        torch.linalg.cross(d[:, 1:], d[:, :-1], dim=-1).norm(dim=-1), (d[:, 1:] * d[:, :-1]).sum(-1)
    )  # (H, W-1)
    vertical = torch.atan2(torch.linalg.cross(d[1:], d[:-1], dim=-1).norm(dim=-1), (d[1:] * d[:-1]).sum(-1))  # (H-1, W)
    total = torch.zeros(height, width, dtype=d.dtype, device=d.device)
    count = torch.zeros(height, width, dtype=d.dtype, device=d.device)
    total[:, 1:] += horizontal
    total[:, :-1] += horizontal
    count[:, 1:] += 1.0
    count[:, :-1] += 1.0
    total[1:] += vertical
    total[:-1] += vertical
    count[1:] += 1.0
    count[:-1] += 1.0
    return (total / count).reshape(-1)


def pixel_motion_metric(
    directions_camera: torch.Tensor, inverse_range_: torch.Tensor, pitch: torch.Tensor
) -> torch.Tensor:
    """Q (6, 6) with ``delta^T Q delta`` the mean squared pixel motion over the frame for a tangent step ``delta``.

    A step moves the line of sight to the pixel's surface point (camera frame, unit ``d``, range ``z``) by the angle
    ``a = -(I - d d^T) tau / z + d x omega``; dividing by the pixel's angular pitch gives pixels. Pixels without a
    surface (``1/z = 0``) still move with the rotation.
    """
    d = directions_camera.to(torch.float64)
    inv_z = inverse_range_.to(torch.float64)
    weight = 1.0 / pitch.to(torch.float64).clamp_min(1.0e-12) ** 2  # (N,)
    n = d.shape[0]
    eye = torch.eye(3, dtype=torch.float64, device=d.device)
    # sums of w * (I - d d^T) * s for s = 1 / z^2 (translation block) and s = 1 (rotation block)
    w_tt = weight * inv_z * inv_z
    # per-pixel products summed over pixels rather than float64 (3 x N) @ (N x 3) matrix products, for the same reason
    # as in gradient_and_information (about 2 ms per frame as GEMMs on a GPU with slow float64)
    projector_tt = w_tt.sum() * eye - ((d * w_tt[:, None])[:, :, None] * d[:, None, :]).sum(0)
    projector_rr = weight.sum() * eye - ((d * weight[:, None])[:, :, None] * d[:, None, :]).sum(0)
    cross_tr = -skew((d * (weight * inv_z)[:, None]).sum(0))  # sum of w (-[d]x / z)
    top = torch.cat((projector_tt, cross_tr), dim=1)
    bottom = torch.cat((cross_tr.T, projector_rr), dim=1)
    return torch.cat((top, bottom), dim=0) / n


def gradient_and_information(
    contributions: torch.Tensor, weights: torch.Tensor, n_pixels: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``g = sum_p w_p g_p`` (6,) and ``H = n * sum_p w_p g_p g_p^T`` (6, 6), float64.

    The products are formed per pixel and summed in float64 instead of a float64 matrix product: on a workstation GPU
    with 1/64-rate float64 units the (6 x N) @ (N x 6) GEMM over a 518k-pixel frame took about 106 ms per training
    step (the whole step is about 30 ms), the elementwise form is memory-bound and under a
    millisecond, and the two agree to the products' float32 rounding (about 1e-7 relative;
    ``test_gradient_and_information_matches_the_float64_matrix_product``)."""
    weighted = contributions * weights[:, None]  # (N, 6) in the inputs' dtype
    gradient = weighted.to(torch.float64).sum(0)
    products = (weighted[:, :, None] * contributions[:, None, :]).to(torch.float64)  # (N, 6, 6), symmetric per pixel
    information = float(n_pixels) * products.sum(0)
    return gradient, information


def prior_matrix(settings: PoseLMSettings, n_pixels: int, device: torch.device) -> torch.Tensor:
    """``P = (c / n) diag(sigma_t^-2 x 3, sigma_r^-2 x 3)`` (6, 6) float64."""
    sigma_r = math.radians(settings.prior_rotation_deg)
    scale = settings.prior_loss_scale / float(n_pixels)
    diagonal = torch.cat(  # torch.full: no host-to-device copy
        (
            torch.full((3,), scale / settings.prior_translation_m**2, dtype=torch.float64, device=device),
            torch.full((3,), scale / sigma_r**2, dtype=torch.float64, device=device),
        )
    )
    return torch.diag(diagonal)


@functools.lru_cache(maxsize=64)
def _prior_matrix_cached(settings: PoseLMSettings, n_pixels: int, device: torch.device) -> torch.Tensor:
    """``prior_matrix`` built once per (settings, resolution, device): the step reads it, never writes it (the public
    ``prior_matrix`` returns a fresh tensor for callers that might)."""
    return prior_matrix(settings, n_pixels, device)


def _solve(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """``matrix^-1 rhs`` with ``torch.linalg.solve_ex`` (no error check, so no host synchronisation); a singular or
    failed solve returns NaN, which the update's finite guard turns into "row unchanged"."""
    solution, info = torch.linalg.solve_ex(matrix, rhs.unsqueeze(-1))
    solution = solution.squeeze(-1)
    return torch.where(info == 0, solution, float("nan"))


def lm_step(
    gradient: torch.Tensor,
    information: torch.Tensor,
    prior: torch.Tensor,
    *,
    kappa: float,
    damping: float,
    alpha: float | torch.Tensor,
) -> torch.Tensor:
    """``delta = -alpha (kappa H + lambda diag(kappa H) + P)^-1 g`` (6,) float64."""
    curvature = kappa * information.to(torch.float64)
    matrix = curvature + damping * torch.diag(torch.diagonal(curvature)) + prior.to(torch.float64)
    return -alpha * _solve(matrix, gradient.to(torch.float64))


def trust_region(
    delta: torch.Tensor, metric: torch.Tensor, max_rms_px: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale ``delta`` down so its RMS pixel motion ``sqrt(delta^T Q delta)`` is at most ``max_rms_px``.

    A step whose RMS is not finite, a non-finite step or a non-finite metric is clipped to zero (scale 0, RMS 0).
    The metric is checked on its own and not through the RMS: for a zero step against a metric with a NaN or an
    infinity, IEEE arithmetic gives a NaN RMS but a BLAS gemv that skips zero vector entries gives 0, which is what
    torch on the aarch64 CI runner did (2026-10-16); the kernel tail (nurec/libs/pose_lm) applies the same explicit
    rule. Returns (clipped step, scale applied, RMS pixel motion of the clipped step)."""
    delta64 = delta.to(torch.float64)
    metric64 = metric.to(torch.float64)
    rms = torch.sqrt((delta64 @ metric64 @ delta64).clamp_min(0.0))
    limit = (
        max_rms_px.to(dtype=torch.float64, device=delta.device)
        if isinstance(max_rms_px, torch.Tensor)
        else torch.full((), float(max_rms_px), dtype=torch.float64, device=delta.device)
    )
    finite = _all_finite(rms, delta64, metric64)
    scale = torch.where(rms > limit, limit / rms.clamp_min(1.0e-30), 1.0)
    scale = torch.where(finite, scale, 0.0)
    clipped = torch.where(finite, delta64 * scale, 0.0)
    return clipped, scale, torch.where(finite, rms * scale, 0.0)


def select_reductions(stash: PoseLMStash, requested: ReductionsChoice = "auto") -> Literal["torch", "fused"]:
    """Which implementation computes the stash's reductions: ``requested`` unless it is ``"auto"``; for ``"auto"`` the
    fused CUDA pass when the stash is on CUDA, unless ``NUREC_POSE_LM_REDUCTIONS=torch``, and the torch functions on the
    CPU. Raises on an unknown request or environment value, and on ``"fused"`` for a stash that is not on CUDA."""
    if requested not in ("auto", "torch", "fused"):
        raise ValueError(f"pose-LM reductions: unknown choice {requested!r} (auto, torch or fused)")
    environment = os.environ.get(REDUCTIONS_ENV, "auto")
    if environment not in ("auto", "torch"):
        raise ValueError(f"{REDUCTIONS_ENV}={environment!r}: expected 'torch' (force the torch path) or 'auto'")
    if requested == "torch":
        return "torch"
    if requested == "fused":
        if not stash.rays.is_cuda:
            raise ValueError(
                f"pose-LM reductions: the fused pass needs a CUDA stash, frame {stash.unique_frame_idx}'s rays are on "
                f"{stash.rays.device}"
            )
        return "fused"
    return "fused" if stash.rays.is_cuda and environment == "auto" else "torch"


def select_tail(reductions: Literal["torch", "fused"], requested: TailChoice = "auto") -> Literal["torch", "kernel"]:
    """Which implementation computes the step from g, H and Q: ``requested`` unless it is ``"auto"``; for ``"auto"``
    the kernel tail when the reductions are the fused CUDA pass, unless ``NUREC_POSE_LM_TAIL=torch``, else the torch
    tail. Raises on an unknown request or environment value, and on ``"kernel"`` with torch reductions (the kernel
    tail reads the fused pass's sums on the device)."""
    if requested not in ("auto", "torch", "kernel"):
        raise ValueError(f"pose-LM tail: unknown choice {requested!r} (auto, torch or kernel)")
    environment = os.environ.get(TAIL_ENV, "auto")
    if environment not in ("auto", "torch"):
        raise ValueError(f"{TAIL_ENV}={environment!r}: expected 'torch' (force the torch tail) or 'auto'")
    if requested == "kernel" and reductions != "fused":
        raise ValueError(f"pose-LM tail: the kernel tail runs after the fused reductions; got {reductions} reductions")
    if requested == "torch":
        return "torch"
    if requested == "kernel":
        return "kernel"
    return "kernel" if reductions == "fused" and environment == "auto" else "torch"


def torch_reductions(stash: PoseLMStash, settings: PoseLMSettings) -> PoseLMReductions:
    """g, H, Q and the count of used pixels from the torch functions of this module (any device and float dtype)."""
    assert stash.ray_grads is not None and stash.distance is not None and stash.opacity is not None
    contributions = tangent_contributions(stash.rays, stash.ray_grads, stash.rotations_xyzw)
    inv_z = inverse_range(stash.distance, stash.opacity, settings.min_opacity)
    has_surface = inv_z > 0.0
    weights = has_surface.to(contributions.dtype) if settings.drop_sky else torch.ones_like(inv_z)
    gradient, information = gradient_and_information(contributions, weights, stash.n_pixels)
    directions_camera = rotate_by_quaternion(stash.rotations_xyzw, stash.rays[:, 3:], inverse=True)
    metric = pixel_motion_metric(directions_camera, inv_z, pixel_pitch(stash.rays[:, 3:], stash.width, stash.height))
    finite = _all_finite(gradient, information, metric)
    return PoseLMReductions(gradient, information, metric, (weights > 0).sum(), finite, "torch")


def stash_reductions(
    stash: PoseLMStash, settings: PoseLMSettings, requested: ReductionsChoice = "auto"
) -> PoseLMReductions:
    """The stash's reductions from the implementation ``select_reductions`` picks."""
    if not stash.complete:
        missing = [name for name in ("ray_grads", "distance", "opacity") if getattr(stash, name) is None]
        raise RuntimeError(f"PoseLMStash (frame {stash.unique_frame_idx}) is incomplete: missing {missing}")
    if select_reductions(stash, requested) == "torch":
        return torch_reductions(stash, settings)
    assert stash.ray_grads is not None and stash.distance is not None and stash.opacity is not None
    fused = fused_reductions(
        stash.rays,
        stash.ray_grads,
        stash.rotations_xyzw,
        stash.distance,
        stash.opacity,
        width=stash.width,
        height=stash.height,
        min_opacity=settings.min_opacity,
        drop_sky=settings.drop_sky,
    )
    return PoseLMReductions(fused.gradient, fused.information, fused.metric, fused.n_used_pixels, fused.finite, "fused")


def lm_update_from_stash(
    row: torch.Tensor,
    stash: PoseLMStash,
    settings: PoseLMSettings,
    *,
    alpha: float | torch.Tensor,
    early: bool | torch.Tensor,
    reductions: ReductionsChoice = "auto",
    tail: TailChoice = "auto",
) -> PoseLMUpdate:
    """One LM pose step for the stashed frame's row ``row`` (9,).

    ``early`` selects ``trust_region_px_early``; ``reductions`` picks the implementation of the per-pixel part
    (``select_reductions``) and ``tail`` the implementation of the rest (``select_tail``)."""
    if not stash.complete:
        missing = [name for name in ("ray_grads", "distance", "opacity") if getattr(stash, name) is None]
        raise RuntimeError(f"PoseLMStash (frame {stash.unique_frame_idx}) is incomplete: missing {missing}")
    if select_tail(select_reductions(stash, reductions), tail) == "kernel":
        return _kernel_update(row, stash, settings, alpha=alpha, early=early, in_place=None)
    n = stash.n_pixels
    sums = stash_reductions(stash, settings, reductions)
    gradient, information, metric = sums.gradient, sums.information, sums.metric
    device = row.device
    prior = _prior_matrix_cached(settings, n, device)
    delta = lm_step(gradient, information, prior, kappa=settings.kappa, damping=settings.damping, alpha=alpha)
    if isinstance(early, torch.Tensor):
        max_rms = torch.where(
            early.to(device=device, dtype=torch.bool),
            torch.full((), settings.trust_region_px_early, dtype=torch.float64, device=device),
            settings.trust_region_px,
        )
    else:
        max_rms = torch.full(
            (),
            settings.trust_region_px_early if early else settings.trust_region_px,
            dtype=torch.float64,
            device=device,
        )
    # g, H and Q (checked with the reductions) and the solved step must be finite
    finite = sums.finite & _all_finite(delta)
    clipped, scale, rms = trust_region(torch.where(finite, delta, 0.0), metric, max_rms)
    # a non-finite metric makes the trust region return a zero step; the row is kept as it is in any case
    candidate = compose_row(row, clipped)
    finite = finite & _all_finite(candidate)
    return PoseLMUpdate(
        new_row=torch.where(finite, candidate, row),
        delta=clipped,
        delta_unclipped=delta,
        trust_scale=scale,
        rms_px=rms,
        gradient=gradient,
        information=information,
        metric=metric,
        n_used_pixels=sums.n_used_pixels,
        finite=finite,
        reductions=sums.backend,
        tail="torch",
    )


@functools.lru_cache(maxsize=64)
def _tail_settings(settings: PoseLMSettings, n_pixels: int) -> TailSettings:
    """The kernel tail's constants; the prior's diagonal entries are ``prior_matrix``'s, by the same float arithmetic
    (a CPU test checks them bitwise)."""
    sigma_r = math.radians(settings.prior_rotation_deg)
    scale = settings.prior_loss_scale / float(n_pixels)
    return TailSettings(
        kappa=settings.kappa,
        damping=settings.damping,
        prior_translation=scale / settings.prior_translation_m**2,
        prior_rotation=scale / sigma_r**2,
        trust_region_px=settings.trust_region_px,
        trust_region_px_early=settings.trust_region_px_early,
    )


@dataclass(frozen=True)
class PoseLMRowState:
    """The optimizer's view of one row's step: the pose offsets ``parameter`` (n_frames, 9), the stepped row's index,
    the per-row visit counts ``visits`` (n_frames,) int64 and the count of skipped steps ``skipped_non_finite`` () int64.
    ``lm_step_row_in_place`` updates all three."""

    parameter: torch.Tensor
    row_index: int
    visits: torch.Tensor
    skipped_non_finite: torch.Tensor


def _kernel_update(
    row: torch.Tensor,
    stash: PoseLMStash,
    settings: PoseLMSettings,
    *,
    alpha: float | torch.Tensor,
    early: Optional[bool | torch.Tensor],
    in_place: Optional[PoseLMRowState],
    workspace: Optional[StepWorkspace] = None,
) -> PoseLMUpdate:
    """The whole update in the fused reductions' two launches (``select_tail`` chose the kernel tail). Every tensor of
    the result is a view of the kernel's outputs. ``in_place``: the kernel also writes the row, the visit count and the
    skipped count (``early`` is then None: the kernel reads it from the visit count). ``workspace``: the outputs are
    written into these reused tensors instead of new ones."""
    assert stash.ray_grads is not None and stash.distance is not None and stash.opacity is not None
    device = row.device
    sums, tail = fused_reductions_and_tail(
        stash.rays,
        stash.ray_grads,
        stash.rotations_xyzw,
        stash.distance,
        stash.opacity,
        width=stash.width,
        height=stash.height,
        min_opacity=settings.min_opacity,
        drop_sky=settings.drop_sky,
        row=row,
        settings=_tail_settings(settings, stash.n_pixels),
        alpha=alpha.to(device=device, dtype=torch.float64) if isinstance(alpha, torch.Tensor) else alpha,
        early=early.to(device=device, dtype=torch.bool) if isinstance(early, torch.Tensor) else early,
        in_place=(
            None
            if in_place is None
            else RowInPlace(
                parameter=in_place.parameter,
                row_index=in_place.row_index,
                visits=in_place.visits,
                skipped_non_finite=in_place.skipped_non_finite,
                early_visits=settings.early_visits,
            )
        ),
        workspace=workspace,
    )
    if in_place is not None:
        torch.autograd.graph.increment_version(in_place.parameter)  # the kernel wrote it behind autograd's back
    return PoseLMUpdate(
        new_row=tail.new_row,
        delta=tail.delta,
        delta_unclipped=tail.delta_unclipped,
        trust_scale=tail.trust_scale,
        rms_px=tail.rms_px,
        gradient=sums.gradient,
        information=sums.information,
        metric=sums.metric,
        n_used_pixels=sums.n_used_pixels,
        finite=tail.finite,
        reductions="fused",
        tail="kernel",
    )


@torch.no_grad()
def lm_step_row_in_place(
    rows: PoseLMRowState,
    stash: PoseLMStash,
    settings: PoseLMSettings,
    *,
    alpha: float | torch.Tensor,
    reductions: ReductionsChoice = "auto",
    tail: TailChoice = "auto",
    workspace: Optional[StepWorkspace] = None,
) -> PoseLMUpdate:
    """``PoseLM.step``'s update of the stashed frame's row: on the torch tail exactly

        visits = rows.visits[rows.row_index]
        update = lm_update_from_stash(rows.parameter[rows.row_index], stash, settings, alpha=alpha,
                                      early=visits < settings.early_visits, reductions=reductions, tail="torch")
        rows.parameter[rows.row_index] = update.new_row  # the unchanged row when the step was not finite
        rows.visits[rows.row_index] += update.finite.to(torch.int64)
        rows.skipped_non_finite += (~update.finite).to(torch.int64)

    and on the kernel tail the same in the reductions' two launches (the kernel writes the three; ``workspace``, when
    given, receives the kernel's outputs; the torch tail does not use it). Raises when the state's shapes or dtypes
    are off."""
    if not stash.complete:
        missing = [name for name in ("ray_grads", "distance", "opacity") if getattr(stash, name) is None]
        raise RuntimeError(f"PoseLMStash (frame {stash.unique_frame_idx}) is incomplete: missing {missing}")
    parameter, index = rows.parameter, rows.row_index
    if parameter.ndim != 2 or parameter.shape[1] != POSE_ROW_DIM:
        raise ValueError(f"lm_step_row_in_place: the pose offsets have shape {tuple(parameter.shape)}, expected (n, 9)")
    if not 0 <= index < parameter.shape[0]:
        raise ValueError(f"lm_step_row_in_place: row {index} outside the {parameter.shape[0]} pose offsets")
    if rows.visits.dtype != torch.int64 or tuple(rows.visits.shape) != (parameter.shape[0],):
        raise ValueError(
            f"lm_step_row_in_place: visits must be int64 ({parameter.shape[0]},), got {rows.visits.dtype} "
            f"{tuple(rows.visits.shape)}"
        )
    if rows.skipped_non_finite.dtype != torch.int64 or rows.skipped_non_finite.ndim != 0:
        raise ValueError(
            "lm_step_row_in_place: skipped_non_finite must be an int64 scalar, got "
            f"{rows.skipped_non_finite.dtype} {tuple(rows.skipped_non_finite.shape)}"
        )
    if select_tail(select_reductions(stash, reductions), tail) == "kernel":
        return _kernel_update(
            parameter[index], stash, settings, alpha=alpha, early=None, in_place=rows, workspace=workspace
        )
    visits = rows.visits[index]
    update = lm_update_from_stash(
        parameter[index],
        stash,
        settings,
        alpha=alpha,
        early=visits < settings.early_visits,
        reductions=reductions,
        tail="torch",
    )
    parameter[index] = update.new_row  # the unchanged row when the step was not finite
    rows.visits[index] += update.finite.to(torch.int64)
    rows.skipped_non_finite.add_((~update.finite).to(torch.int64))
    return update
