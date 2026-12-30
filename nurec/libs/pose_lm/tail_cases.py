# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random inputs of the pose-LM step's tail and the torch tail on them (test helper).

A case is what the reductions hand the tail (g, H, Q and their finite flag), a pose offset, the settings, alpha and the
early flag. ``torch_tail`` runs the reference: ``lm_update_from_stash`` of nurec/utils/pose_lm.py with the torch tail, its
reductions replaced by the case's (``stash_reductions`` patched), so the very code the training runs is compared, not a
copy of it. ``compare_tail`` measures the kernel tail against it.

Kinds (drawn in turn): well-conditioned H; near-singular H (rank 3 to 5, the damping and the prior keep M invertible);
a zero gradient; a gradient scaled up a million times (trust region far above its limit); NaN or infinite entries of g,
H or Q; a wandered (non-canonical) row; a NaN row; a float32 row pushed past float32's range (only Q's rotation block is
nonzero, so the trust region does not hold the translation back). The step's RMS pixel motion before the trust region is
drawn log-uniformly between 0.03 and 10 pixels, so the trust region is active in about half the cases and the rotation
step falls on both sides of so3_exp's small-angle switch (theta^2 = 1e-8).
"""

from __future__ import annotations

import functools
import math

from dataclasses import dataclass
from typing import Literal
from unittest import mock

import torch

import nurec.utils.pose_lm as pose_lm

from nurec.libs.pose_lm.bindings import FusedTail, TailSettings
from nurec.utils.geometry import matrix_to_rotation_6d
from nurec.utils.pose_lm import PoseLMReductions, PoseLMSettings, PoseLMStash, PoseLMUpdate, so3_exp


KINDS = (
    "well_conditioned",
    "near_singular",
    "well_conditioned",
    "near_singular",
    "zero_gradient",
    "huge_step",
    "nan_gradient",
    "inf_gradient",
    "nan_information",
    "nan_metric",
    "inf_metric",
    "wandered_row",
    "nan_row",
    "overflow_row",
)
NON_FINITE_KINDS = frozenset(
    {"nan_gradient", "inf_gradient", "nan_information", "nan_metric", "inf_metric", "nan_row", "overflow_row"}
)
PIXEL_COUNTS = (960 * 540, 480 * 270, 97 * 61)


@dataclass(frozen=True)
class TailCase:
    index: int
    kind: str
    gradient: torch.Tensor  # (6,) float64
    information: torch.Tensor  # (6, 6) float64
    metric: torch.Tensor  # (6, 6) float64
    row: torch.Tensor  # (9,) float32 or float64
    settings: PoseLMSettings
    n_pixels: int
    alpha: float
    early: bool

    @property
    def sums(self) -> torch.Tensor:
        """(78,) float64 g, H, Q as the fused reductions return them."""
        return torch.cat((self.gradient, self.information.reshape(-1), self.metric.reshape(-1)))

    @property
    def sums_finite(self) -> torch.Tensor:
        return torch.isfinite(self.sums).all()

    def tail_settings(self) -> TailSettings:
        return pose_lm._tail_settings(self.settings, self.n_pixels)


def _log_uniform(gen: torch.Generator, low: float, high: float) -> float:
    return float(10.0 ** (math.log10(low) + (math.log10(high) - math.log10(low)) * torch.rand((), generator=gen)))


def _symmetric(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.T)


def _case(index: int, gen: torch.Generator, row_dtype: torch.dtype) -> TailCase:
    kind = KINDS[index % len(KINDS)]
    if kind == "overflow_row" and row_dtype != torch.float32:
        kind = "huge_step"  # a float64 row does not overflow
    n_pixels = PIXEL_COUNTS[index % len(PIXEL_COUNTS)]
    settings = PoseLMSettings(
        damping=(0.0, 1.0e-2, 0.1)[index % 3],
        kappa=1.0 + 49.0 * float(torch.rand((), generator=gen)),
        prior_translation_m=_log_uniform(gen, 3.0e-4, 3.0e-3),
        prior_rotation_deg=_log_uniform(gen, 3.0e-3, 3.0e-2),
        prior_loss_scale=8.0e-3,
        trust_region_px=(1.0, 2.0)[index % 2],
        trust_region_px_early=0.5,
    )
    # H = n sum_p g_p g_p^T: translation entries of the per-pixel gradients about 1e-6, rotation about 3e-5 (the
    # synthetic stashes' scales), times a data strength between 0.3 and 300 (0.3 and 30 for a rank-deficient H, which
    # keeps M's condition number below about 1e5: see ILL_CONDITIONED for larger ones)
    near_singular = kind == "near_singular"
    rank = int(torch.randint(3, 6, (), generator=gen)) if near_singular else 64
    strength = _log_uniform(gen, 0.3, 30.0 if near_singular else 300.0)
    scales = torch.tensor([1.0e-6] * 3 + [3.0e-5] * 3, dtype=torch.float64) * strength
    samples = torch.randn(6, rank, generator=gen, dtype=torch.float64) * scales[:, None]
    information = _symmetric(float(n_pixels) * samples @ samples.T)
    # Q: translation entries about (1 / (pitch z))^2 = 100^2 pixels^2 / m^2, rotation about (1 / pitch)^2 = 1000^2
    mixing = torch.randn(6, 6, generator=gen, dtype=torch.float64)
    pixel_scales = torch.tensor([100.0] * 3 + [1000.0] * 3, dtype=torch.float64) * _log_uniform(gen, 0.3, 3.0)
    metric = _symmetric(pixel_scales[:, None] * (mixing @ mixing.T + 0.1 * torch.eye(6, dtype=torch.float64)))
    metric = metric * pixel_scales[None, :] / 6.0
    if kind == "overflow_row":
        metric[:3] = 0.0
        metric[:, :3] = 0.0
        information = information * 1.0e-6  # M's translation block is then about the prior's, 0.002 to 0.2
        information[:3, 3:] = 0.0  # no coupling: the rotation step (all the trust region sees) stays small
        information[3:, :3] = 0.0
    # g in the range of the samples plus noise, scaled to an RMS pixel motion before the trust region
    gradient = samples @ torch.randn(rank, generator=gen, dtype=torch.float64) * float(n_pixels) ** 0.5
    gradient = gradient + 0.1 * scales * torch.randn(6, generator=gen, dtype=torch.float64)
    alpha = 0.1 + 0.9 * float(torch.rand((), generator=gen))
    prior = pose_lm.prior_matrix(settings, n_pixels, torch.device("cpu"))
    unit_step = pose_lm.lm_step(
        gradient, information, prior, kappa=settings.kappa, damping=settings.damping, alpha=alpha
    )
    unit_rms = float(torch.sqrt(unit_step @ metric @ unit_step))
    if unit_rms > 0.0:
        gradient = gradient * (_log_uniform(gen, 0.03, 10.0) / unit_rms)
    if kind == "overflow_row":
        # a translation step of 5e37 metres or more along +x, which only the rotation part's trust region scales (by
        # 0.05 at the least): 3.4e38 + 2.5e36 is past float32's largest value
        gradient[:3] = -1.0e38
    elif kind == "zero_gradient":
        gradient = torch.zeros(6, dtype=torch.float64)
    elif kind == "huge_step":
        gradient = gradient * 1.0e6
    elif kind == "nan_gradient":
        gradient[int(torch.randint(0, 6, (), generator=gen))] = float("nan")
    elif kind == "inf_gradient":
        gradient[int(torch.randint(0, 6, (), generator=gen))] = float("-inf")
    elif kind == "nan_information":
        i, j = (int(v) for v in torch.randint(0, 6, (2,), generator=gen))
        information[i, j] = information[j, i] = float("nan")
    elif kind == "nan_metric":
        i, j = (int(v) for v in torch.randint(0, 6, (2,), generator=gen))
        metric[i, j] = metric[j, i] = float("nan")
    elif kind == "inf_metric":
        metric[3, 3] = float("inf")
    rotation = so3_exp(torch.randn(3, generator=gen, dtype=torch.float64) * 0.002)
    translation = torch.randn(3, generator=gen, dtype=torch.float64) * 0.005
    row = torch.cat((translation, matrix_to_rotation_6d(rotation)))
    if kind == "wandered_row":
        row[[3, 6, 7]] += 0.01
    elif kind == "nan_row":
        row[4] = float("nan")
    elif kind == "overflow_row":
        row[0] = 3.4e38
    return TailCase(
        index=index,
        kind=kind,
        gradient=gradient,
        information=information,
        metric=metric,
        row=row.to(row_dtype),
        settings=settings,
        n_pixels=n_pixels,
        alpha=alpha,
        early=bool(index % 4 < 2),
    )


def step_matrix(case: TailCase) -> torch.Tensor:
    """M = kappa H + damping diag(kappa H) + P of the case (float64, on the case's device)."""
    curvature = case.settings.kappa * case.information
    prior = pose_lm.prior_matrix(case.settings, case.n_pixels, case.information.device)
    return curvature + case.settings.damping * torch.diag(torch.diagonal(curvature)) + prior


def ill_conditioned_cases(count: int, seed: int, device: torch.device | str) -> list[TailCase]:
    """Rank-3 H on a 960 x 540 frame at data strengths 1e3 to 1e5, no damping, the prior kept: M's condition number
    is about 1e5 to 1e10, where two backward-stable solves differ by up to cond(M) times the float64 epsilon, which can
    exceed 1e-10. The trust region is off (1e6 pixels) and Q is the identity."""
    gen = torch.Generator().manual_seed(seed)
    cases = []
    for index in range(count):
        n_pixels = PIXEL_COUNTS[0]
        settings = PoseLMSettings(damping=0.0, kappa=10.0, trust_region_px=1.0e6, trust_region_px_early=1.0e6)
        scales = torch.tensor([1.0e-6] * 3 + [3.0e-5] * 3, dtype=torch.float64) * _log_uniform(gen, 1.0e3, 1.0e5)
        samples = torch.randn(6, 3, generator=gen, dtype=torch.float64) * scales[:, None]
        information = _symmetric(float(n_pixels) * samples @ samples.T)
        gradient = samples @ torch.randn(3, generator=gen, dtype=torch.float64) + 1.0e-3 * scales * torch.randn(
            6, generator=gen, dtype=torch.float64
        )
        rotation = so3_exp(torch.randn(3, generator=gen, dtype=torch.float64) * 0.002)
        row = torch.cat((torch.randn(3, generator=gen, dtype=torch.float64) * 0.005, matrix_to_rotation_6d(rotation)))
        cases.append(
            TailCase(
                index=index,
                kind="ill_conditioned",
                gradient=gradient.to(device),
                information=information.to(device),
                metric=torch.eye(6, dtype=torch.float64, device=device),
                row=row.to(device),
                settings=settings,
                n_pixels=n_pixels,
                alpha=0.7,
                early=False,
            )
        )
    return cases


def tail_cases(count: int, seed: int, row_dtype: torch.dtype, device: torch.device | str) -> list[TailCase]:
    """``count`` cases from one seeded CPU generator (the same on every device), moved to ``device``."""
    gen = torch.Generator().manual_seed(seed)
    cases = []
    for index in range(count):
        case = _case(index, gen, row_dtype)
        cases.append(
            TailCase(
                index=case.index,
                kind=case.kind,
                gradient=case.gradient.to(device),
                information=case.information.to(device),
                metric=case.metric.to(device),
                row=case.row.to(device),
                settings=case.settings,
                n_pixels=case.n_pixels,
                alpha=case.alpha,
                early=case.early,
            )
        )
    return cases


@functools.cache
def placeholder_stash(n_pixels: int, device: torch.device) -> PoseLMStash:
    """A complete stash of ``n_pixels`` pixels whose contents are never read (the reductions are patched)."""
    ones = torch.ones(1, 6, dtype=torch.float32, device=device)
    stash = PoseLMStash(
        unique_frame_idx=0,
        width=n_pixels,
        height=1,
        rays=ones.expand(n_pixels, 6),
        rotations_xyzw=ones[:, :4].expand(n_pixels, 4),
        ray_grads=ones.expand(n_pixels, 6),
        distance=ones[0, :1].expand(n_pixels),
        opacity=ones[0, :1].expand(n_pixels),
    )
    return stash


def torch_tail(
    case: TailCase,
    *,
    row: torch.Tensor | None = None,
    alpha: float | torch.Tensor | None = None,
    early: bool | torch.Tensor | None = None,
) -> PoseLMUpdate:
    """The torch tail of ``lm_update_from_stash`` on the case's g, H, Q (the reference)."""
    sums = PoseLMReductions(
        gradient=case.gradient,
        information=case.information,
        metric=case.metric,
        n_used_pixels=torch.zeros((), dtype=torch.int64, device=case.gradient.device),
        finite=case.sums_finite,
        backend="torch",
    )
    stash = placeholder_stash(case.n_pixels, case.gradient.device)
    with mock.patch.object(pose_lm, "stash_reductions", return_value=sums):
        update = pose_lm.lm_update_from_stash(
            case.row if row is None else row,
            stash,
            case.settings,
            alpha=case.alpha if alpha is None else alpha,
            early=case.early if early is None else early,
            reductions="torch",
            tail="torch",
        )
    if update.tail != "torch":
        raise AssertionError(f"case {case.index}: the reference ran the {update.tail} tail")
    return update


Quantity = Literal["new_row", "delta", "delta_unclipped", "trust_scale", "rms_px"]
QUANTITIES: tuple[Quantity, ...] = ("new_row", "delta", "delta_unclipped", "trust_scale", "rms_px")


def relative_error(value: torch.Tensor, expected: torch.Tensor, atol: float) -> float:
    """``max(max |value - expected| - atol, 0) / max |expected|`` over the finite entries, so the bar
    ``max |value - expected| <= rtol max |expected| + atol`` is ``relative_error(...) <= rtol``. Infinity when the
    two differ in where their NaNs or infinities are."""
    value64 = value.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    expected64 = expected.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    # the same non-finite entries: NaN where NaN, the same infinities
    value_nan, expected_nan = torch.isnan(value64), torch.isnan(expected64)
    if not torch.equal(value_nan, expected_nan):
        return math.inf
    value_inf, expected_inf = torch.isinf(value64), torch.isinf(expected64)
    if not torch.equal(value_inf, expected_inf) or not torch.equal(value64[value_inf], expected64[expected_inf]):
        return math.inf
    finite = torch.isfinite(expected64)
    if not bool(finite.any()):
        return 0.0
    difference = float((value64[finite] - expected64[finite]).abs().max())
    excess = max(difference - atol, 0.0)
    if excess == 0.0:
        return 0.0
    scale = float(expected64[finite].abs().max())
    return math.inf if scale == 0.0 else excess / scale


def backward_error(case: TailCase, delta: torch.Tensor) -> float:
    """``max |M delta + alpha g| / (max |M| max |delta| + alpha max |g|)``: how far ``delta`` is from solving the
    step's equations, relative to their size (the float64 rounding, about 1e-16, for a backward-stable solve)."""
    matrix = step_matrix(case)
    residual = matrix @ delta + case.alpha * case.gradient
    scale = matrix.abs().max() * delta.abs().max() + case.alpha * case.gradient.abs().max()
    return float(residual.abs().max() / scale)


def compare_tail(
    kernel: FusedTail | PoseLMUpdate, reference: PoseLMUpdate, *, atol: float = 1.0e-12
) -> dict[str, float]:
    """Each quantity's error (``relative_error``) of the kernel tail against the torch tail, and ``finite_equal`` (1.0
    or 0.0). For a step whose g or H is not finite the unclipped step is only required to be non-finite on the kernel
    side (torch's value there is undefined on CUDA); for a finite solve whose result is non-finite, both must be."""
    errors: dict[str, float] = {}
    reference_finite = bool(reference.finite)
    errors["finite_equal"] = float(bool(kernel.finite) == reference_finite)
    for name in QUANTITIES:
        value, expected = getattr(kernel, name), getattr(reference, name)
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise AssertionError(
                f"{name}: kernel {value.dtype} {tuple(value.shape)}, torch {expected.dtype} {tuple(expected.shape)}"
            )
        if name == "delta_unclipped" and not bool(
            torch.isfinite(reference.gradient).all() and torch.isfinite(reference.information).all()
        ):
            # the solve's inputs are not finite: torch's unclipped step is undefined there (cuSOLVER's LU returns
            # finite garbage for a NaN matrix, LAPACK NaN), so only the kernel's rule is checked: it reports NaN; the
            # applied step is zero on both sides and is compared through new_row, delta and finite
            errors[name] = 0.0 if not bool(torch.isfinite(value).all()) else math.inf
            continue
        if name == "delta_unclipped" and not bool(torch.isfinite(expected).all()):
            errors[name] = 0.0 if not bool(torch.isfinite(value).all()) else math.inf
            continue
        errors[name] = relative_error(value, expected, atol)
    return errors
