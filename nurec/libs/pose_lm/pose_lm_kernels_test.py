# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU tests of the pose-LM step's fused reductions (nurec/libs/pose_lm) and of its kernel tail against the
torch path of nurec/utils/pose_lm.py. NEED A GPU (skip without one).

The tail tests compare the kernel tail, which on the GPU runs only at the end of the fused reductions
(``fused_reductions_and_tail``), with the torch tail on CUDA (the reference as training runs it) fed the same fused
sums: every output to 1e-10 relative (``max |kernel - torch| <= 1e-10 max |torch| + 1e-12`` per quantity) and the
finite flag exactly, on synthetic stashes with varied rows, settings, step sizes and non-finite gradients; a frame of a
very narrow field of view (an ill-conditioned step, held to backward stability instead); the in-place visit and skipped
counts; real stashes through lm_update_from_stash and lm_step_row_in_place; and the update's kernel launches. The
random sums of tail_cases.py (near-singular, overflowing and ill-conditioned cases the reductions cannot produce) are
run through the same tail code on the host by pose_lm_tail_test.py.

The synthetic stash is a rolling-shutter frame: a grid of unit camera rays (80 degree horizontal field of view), a
per-row camera-to-world rotation (0.5 degree turn over the frame, non-unit quaternions so the normalisation is
exercised), random ray gradients, rendered distances and opacities with sky pixels (opacity 0), partial opacities
around the threshold and surfaces. Tolerances: g to 1e-6 of its largest entry, H and Q to 1e-6 of
their largest diagonal entry, the count exactly.
"""

from __future__ import annotations

import math

from collections.abc import Callable

import pytest
import torch

from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

import nurec.utils.pose_lm as pose_lm_module

from nurec.libs.pose_lm.bindings import (
    FusedReductions,
    FusedTail,
    RowInPlace,
    StepWorkspace,
    fused_reductions_and_tail,
    fused_tail,
)
from nurec.libs.pose_lm.tail_cases import (
    QUANTITIES,
    TailCase,
    backward_error,
    compare_tail,
    relative_error,
    step_matrix,
    tail_cases,
    torch_tail,
)
from nurec.utils.geometry import matrix_to_rotation_6d
from nurec.utils.pose_lm import (
    REDUCTIONS_ENV,
    TAIL_ENV,
    PoseLMReductions,
    PoseLMRowState,
    PoseLMSettings,
    PoseLMStash,
    lm_step_row_in_place,
    lm_update_from_stash,
    rotate_by_quaternion,
    so3_exp,
    stash_reductions,
    torch_reductions,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused reductions are CUDA only")

SIZES = [(320, 180), (97, 61), (960, 540), (2, 2), (3, 2)]
TAIL_RTOL = 1.0e-10


def _stash(
    width: int,
    height: int,
    *,
    seed: int,
    sky_fraction: float = 0.25,
    dtype: torch.dtype = torch.float32,
    half_fov_deg: float = 40.0,
) -> PoseLMStash:
    gen = torch.Generator().manual_seed(seed)
    n = width * height
    fx = (width / 2) / math.tan(math.radians(half_fov_deg))
    # off-centre principal point: a grid symmetric about the optical axis makes the cross terms
    # of Q and H (sums of d_x d_y, d_x d_z, d_y d_z) cancel to below the test bar, so a sign or index error in one of
    # them would pass; at 0.3 / 0.65 of the width and height they are of the order of the diagonal.
    xs = (torch.arange(width, dtype=torch.float64) + 0.5 - 0.3 * width) / fx
    ys = (torch.arange(height, dtype=torch.float64) + 0.5 - 0.65 * height) / fx
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    camera = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1).reshape(-1, 3)
    camera = camera / camera.norm(dim=-1, keepdim=True)
    # per-row rotation about one axis: angle theta0 at the top row, + 0.5 degree at the bottom (rolling shutter)
    axis = torch.randn(3, generator=gen, dtype=torch.float64)
    axis = axis / axis.norm()
    rows = torch.arange(height, dtype=torch.float64)[:, None].expand(height, width).reshape(-1)
    angle = 0.7 + math.radians(0.5) * rows / max(height - 1, 1)
    quats = torch.cat((axis * torch.sin(angle / 2)[:, None], torch.cos(angle / 2)[:, None]), dim=-1)
    quats = quats * (0.9 + 0.2 * torch.rand(n, 1, generator=gen, dtype=torch.float64))  # not unit: normalised inside
    directions = rotate_by_quaternion(quats, camera)
    origins = torch.tensor([3.0, -1.0, 0.5], dtype=torch.float64) + 1e-3 * torch.randn(
        n, 3, generator=gen, dtype=torch.float64
    )
    ray_grads = 1e-6 * torch.randn(n, 6, generator=gen, dtype=torch.float64)
    ray_grads[:, 3:] *= 30.0  # direction gradients larger than origin gradients, as in training
    ranges = 2.0 + 40.0 * torch.rand(n, generator=gen, dtype=torch.float64)
    opacity = torch.ones(n, dtype=torch.float64)
    draw = torch.rand(n, generator=gen, dtype=torch.float64)
    opacity[draw < sky_fraction] = 0.0
    partial = (draw >= sky_fraction) & (draw < sky_fraction + 0.1)
    opacity[partial] = 0.3 + 0.4 * torch.rand(int(partial.sum()), generator=gen, dtype=torch.float64)
    device = torch.device("cuda")
    stash = PoseLMStash(
        unique_frame_idx=0,
        width=width,
        height=height,
        rays=torch.cat((origins, directions), dim=-1).to(device=device, dtype=dtype),
        rotations_xyzw=quats.to(device=device, dtype=dtype),
    )
    stash.receive_gradient(ray_grads.to(device=device, dtype=dtype))
    stash.attach_render((ranges * opacity).to(device=device, dtype=dtype), opacity.to(device=device, dtype=dtype))
    return stash


def _assert_agree(fused: PoseLMReductions, reference: PoseLMReductions) -> None:
    assert fused.backend == "fused" and reference.backend == "torch"
    for name in ("gradient", "information", "metric"):
        value, expected = getattr(fused, name), getattr(reference, name)
        assert value.dtype == torch.float64 and value.shape == expected.shape, name
    g_scale = float(reference.gradient.abs().max())
    g_error = float((fused.gradient - reference.gradient).abs().max())
    assert g_error <= 1e-6 * g_scale, (g_error, g_scale)
    for name in ("information", "metric"):
        value, expected = getattr(fused, name), getattr(reference, name)
        scale = float(expected.diagonal().max())
        error = float((value - expected).abs().max())
        assert error <= 1e-6 * scale, (name, error, scale)
        # each 3 x 3 block against its own scale: the translation blocks are 1e-3 to 1e-2 of
        # the rotation blocks, so a scale error confined to one block must not hide under the matrix-wide bar
        for rows, cols, block in (
            (slice(0, 3), slice(0, 3), "tt"),
            (slice(3, 6), slice(3, 6), "rr"),
            (slice(0, 3), slice(3, 6), "tr"),
        ):
            block_scale = float(expected[rows, cols].abs().max())
            if block_scale >= 1e-4 * scale:
                block_error = float((value[rows, cols] - expected[rows, cols]).abs().max())
                assert block_error <= 1e-6 * block_scale, (name, block, block_error, block_scale)
    assert torch.equal(fused.information, fused.information.T) and torch.equal(fused.metric, fused.metric.T)
    assert fused.n_used_pixels.dtype == torch.int64 and int(fused.n_used_pixels) == int(reference.n_used_pixels)
    assert bool(fused.finite) == bool(reference.finite)


@pytest.mark.parametrize("drop_sky", [True, False])
@pytest.mark.parametrize("width, height", SIZES)
def test_fused_reductions_match_the_torch_path(width: int, height: int, drop_sky: bool) -> None:
    stash = _stash(width, height, seed=width + height)
    settings = PoseLMSettings(drop_sky=drop_sky)
    reference = torch_reductions(stash, settings)
    fused = stash_reductions(stash, settings, "fused")
    _assert_agree(fused, reference)
    assert bool(fused.finite)
    assert stash.opacity is not None
    n_sky = int((stash.opacity < settings.min_opacity).sum())
    if width * height > 100:
        assert n_sky > 0, "the stash has no sky pixels: the drop_sky case is not exercised"
    assert int(fused.n_used_pixels) == (stash.n_pixels - n_sky if drop_sky else stash.n_pixels)


def test_fused_reductions_are_deterministic() -> None:
    stash = _stash(320, 180, seed=5)
    first = stash_reductions(stash, PoseLMSettings(), "fused")
    second = stash_reductions(stash, PoseLMSettings(), "fused")
    for name in ("gradient", "information", "metric", "n_used_pixels", "finite"):
        assert torch.equal(getattr(first, name), getattr(second, name)), name


def test_the_update_uses_the_fused_pass_on_cuda_unless_forced(monkeypatch: pytest.MonkeyPatch) -> None:
    """``auto`` on a CUDA stash runs the fused pass, NUREC_POSE_LM_REDUCTIONS=torch the torch functions; the two steps
    agree to the reductions' rounding."""
    monkeypatch.delenv(REDUCTIONS_ENV, raising=False)
    stash = _stash(320, 180, seed=6)
    settings = PoseLMSettings(kappa=5.0)
    row = torch.tensor([0.002, -0.001, 0.003, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device="cuda")
    fused = lm_update_from_stash(row, stash, settings, alpha=0.7, early=torch.tensor(False, device="cuda"))
    reference = lm_update_from_stash(row, stash, settings, alpha=0.7, early=False, reductions="torch")
    assert fused.reductions == "fused" and reference.reductions == "torch"
    assert bool(fused.finite) and bool(reference.finite)
    scale = float(reference.delta_unclipped.abs().max())
    assert float((fused.delta_unclipped - reference.delta_unclipped).abs().max()) <= 1e-4 * scale
    assert float((fused.delta - reference.delta).abs().max()) <= 1e-4 * float(reference.delta.abs().max())
    torch.testing.assert_close(fused.new_row, reference.new_row, rtol=0.0, atol=1e-6)  # float32 rows near 1
    assert int(fused.n_used_pixels) == int(reference.n_used_pixels)
    monkeypatch.setenv(REDUCTIONS_ENV, "torch")
    forced = lm_update_from_stash(row, stash, settings, alpha=0.7, early=False)
    assert forced.reductions == "torch"
    assert torch.equal(forced.delta, reference.delta) and torch.equal(forced.new_row, reference.new_row)


@pytest.mark.parametrize("case", ["nan_gradient", "nan_gradient_on_sky", "inf_direction", "nan_quaternion"])
def test_non_finite_inputs_are_flagged_like_the_torch_path(case: str) -> None:
    stash = _stash(97, 61, seed=7)
    assert stash.ray_grads is not None and stash.opacity is not None
    surface = int(torch.nonzero(stash.opacity >= 0.9)[0, 0])
    sky = int(torch.nonzero(stash.opacity == 0.0)[0, 0])
    if case == "nan_gradient":
        stash.ray_grads[surface, 1] = float("nan")
    elif case == "nan_gradient_on_sky":
        stash.ray_grads[sky, 4] = float("nan")  # weight 0, but 0 * NaN is NaN on both paths
    elif case == "inf_direction":
        stash.rays[surface, 3] = float("inf")
    else:
        stash.rotations_xyzw[surface] = float("nan")
    settings = PoseLMSettings()
    reference = torch_reductions(stash, settings)
    fused = stash_reductions(stash, settings, "fused")
    assert not bool(reference.finite) and not bool(fused.finite)
    assert int(fused.n_used_pixels) == int(reference.n_used_pixels)
    row = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device="cuda")
    update = lm_update_from_stash(row, stash, settings, alpha=0.7, early=False)
    assert update.reductions == "fused" and not bool(update.finite) and torch.equal(update.new_row, row)


def test_the_fused_pass_refuses_a_float64_stash() -> None:
    stash = _stash(32, 18, seed=8, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="must be float32"):
        stash_reductions(stash, PoseLMSettings(), "auto")
    assert torch_reductions(stash, PoseLMSettings()).backend == "torch"  # the torch path takes any float dtype


# --------------------------------------------------------------------------- #
# The kernel tail
# --------------------------------------------------------------------------- #


def _fused_step(
    stash: PoseLMStash,
    row: torch.Tensor,
    settings: PoseLMSettings,
    *,
    alpha: float | torch.Tensor,
    early: bool | torch.Tensor | None,
    in_place: RowInPlace | None = None,
) -> tuple[FusedReductions, FusedTail]:
    """The fused reductions and the kernel tail on one stash, as the optimizer's step calls them."""
    assert stash.ray_grads is not None and stash.distance is not None and stash.opacity is not None
    return fused_reductions_and_tail(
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
        settings=pose_lm_module._tail_settings(settings, stash.n_pixels),
        alpha=alpha,
        early=early,
        in_place=in_place,
    )


def _case_from_sums(
    sums: FusedReductions, row: torch.Tensor, settings: PoseLMSettings, n_pixels: int, *, alpha: float, early: bool
) -> TailCase:
    """The fused reductions' g, H and Q as a tail case, for the torch tail (the reference) on the same sums."""
    return TailCase(
        index=0,
        kind="stash",
        gradient=sums.gradient.clone(),
        information=sums.information.clone(),
        metric=sums.metric.clone(),
        row=row.clone(),
        settings=settings,
        n_pixels=n_pixels,
        alpha=alpha,
        early=early,
    )


_STASH_KINDS = ("plain", "huge_step", "plain", "nan_gradient", "wandered_row", "zero_gradient", "nan_row")


def _stash_tail_case(index: int, row_dtype: torch.dtype) -> tuple[PoseLMStash, torch.Tensor, PoseLMSettings, str]:
    """A synthetic stash, a pose offset and settings for the tail tests: damping, kappa, the ray gradients' scale and
    the trust regions vary (every other case has a trust region of a thousandth of a pixel, which holds its step), and
    the kinds add a large gradient, a zero gradient, a NaN gradient on a surface pixel, a wandered (non-canonical) row
    and a NaN row."""
    gen = torch.Generator().manual_seed(500 + index)
    kind = _STASH_KINDS[index % len(_STASH_KINDS)]
    width, height = ((320, 180), (97, 61), (160, 90))[index % 3]
    stash = _stash(width, height, seed=700 + index, sky_fraction=(0.0, 0.25)[index % 2])
    assert stash.ray_grads is not None and stash.opacity is not None
    stash.ray_grads.mul_(float(10.0 ** (4.0 * float(torch.rand((), generator=gen)) - 2.0)))
    if kind == "huge_step":
        stash.ray_grads.mul_(1.0e4)
    elif kind == "zero_gradient":
        stash.ray_grads.zero_()
    elif kind == "nan_gradient":
        stash.ray_grads[int(torch.nonzero(stash.opacity >= 0.9)[0, 0]), 2] = float("nan")
    settings = PoseLMSettings(
        damping=(0.0, 1.0e-2, 0.1)[index % 3],
        kappa=1.0 + 49.0 * float(torch.rand((), generator=gen)),
        trust_region_px=(1.0, 1.0e-3)[index % 2],
        trust_region_px_early=(0.5, 1.0e-4)[index % 2],
        drop_sky=index % 4 != 3,
    )
    rotation = so3_exp(torch.randn(3, generator=gen, dtype=torch.float64) * 0.002)
    row = torch.cat((torch.randn(3, generator=gen, dtype=torch.float64) * 0.005, matrix_to_rotation_6d(rotation)))
    if kind == "wandered_row":
        row[[3, 6, 7]] += 0.01
    elif kind == "nan_row":
        row[4] = float("nan")
    return stash, row.to(device="cuda", dtype=row_dtype), settings, kind


@pytest.mark.parametrize("row_dtype", [torch.float32, torch.float64])
def test_kernel_tail_matches_the_torch_tail_on_cuda(row_dtype: torch.dtype) -> None:
    """The kernel tail at the end of the fused reductions against the torch tail on the same sums, over 42 synthetic
    stashes (every third with alpha and early as device tensors, as the optimizer passes early)."""
    worst = {name: 0.0 for name in QUANTITIES}
    failures = []
    clipped = unclipped = 0
    for index in range(42):
        stash, row, settings, kind = _stash_tail_case(index, row_dtype)
        alpha_value = 0.1 + 0.9 * ((index * 0.37) % 1.0)
        early_value = index % 4 < 2
        if index % 3 == 0:
            alpha: float | torch.Tensor = torch.tensor(alpha_value, dtype=torch.float64, device="cuda")
            early: bool | torch.Tensor = torch.tensor(early_value, device="cuda")
        else:
            alpha, early = alpha_value, early_value
        sums, kernel = _fused_step(stash, row, settings, alpha=alpha, early=early)
        case = _case_from_sums(sums, row, settings, stash.n_pixels, alpha=alpha_value, early=early_value)
        reference = torch_tail(case, alpha=alpha, early=early)
        assert kernel.new_row.is_cuda and kernel.delta.is_cuda
        errors = compare_tail(kernel, reference)
        if errors["finite_equal"] != 1.0 or any(errors[name] > TAIL_RTOL for name in QUANTITIES):
            failures.append((index, kind, errors))
        for name in QUANTITIES:
            worst[name] = max(worst[name], errors[name])
        assert bool(reference.finite) == (kind not in ("nan_gradient", "nan_row")), (index, kind)
        if bool(reference.finite) and kind != "zero_gradient":
            if float(reference.trust_scale) < 1.0:
                clipped += 1
            else:
                unclipped += 1
    print(
        f"kernel tail vs torch tail on CUDA ({row_dtype}), worst relative errors: {worst}; {clipped} steps held "
        f"by the trust region, {unclipped} not"
    )
    assert not failures, failures[:10]
    assert clipped >= 3 and unclipped >= 3, (clipped, unclipped)


def test_kernel_tail_ill_conditioned_steps_are_backward_stable_on_cuda() -> None:
    """A frame of a 0.05 degree field of view without damping and with large ray gradients: its rays are nearly
    parallel, so H is close to rank deficient, dominates the prior, and M is ill-conditioned. Past cond(M) of about 1e8 the kernel's LU and torch's CUDA solve may differ by more
    than 1e-10; both solve the step's equations to the rounding and differ by at most 1e-10 + 4 cond(M) eps."""
    eps = torch.finfo(torch.float64).eps
    settings = PoseLMSettings(damping=0.0, kappa=10.0, trust_region_px=1.0e6, trust_region_px_early=1.0e6)
    row = torch.tensor([0.002, -0.001, 0.003, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float64, device="cuda")
    conditions = []
    for seed in range(6):
        stash = _stash(320, 180, seed=40 + seed, sky_fraction=0.0, half_fov_deg=0.05)
        assert stash.ray_grads is not None
        stash.ray_grads.mul_(1.0e4)
        sums, kernel = _fused_step(stash, row, settings, alpha=0.7, early=False)
        case = _case_from_sums(sums, row, settings, stash.n_pixels, alpha=0.7, early=False)
        condition = float(torch.linalg.cond(step_matrix(case)))
        conditions.append(condition)
        reference = torch_tail(case)
        assert bool(kernel.finite) and bool(reference.finite)
        assert backward_error(case, kernel.delta_unclipped) <= 1.0e-15, (condition, seed)
        assert backward_error(case, reference.delta_unclipped) <= 1.0e-15, (condition, seed)
        forward = relative_error(kernel.delta_unclipped, reference.delta_unclipped, atol=0.0)
        assert forward <= 1.0e-10 + 4.0 * condition * eps, (condition, forward)
    print(f"narrow-field frames, cond(M): {[f'{value:.1e}' for value in conditions]}")
    assert min(conditions) > 1.0e5, conditions


def test_kernel_tail_in_place_matches_the_optimizer_updates_on_cuda() -> None:
    """The kernel tail in place against the torch tail on the same sums plus the optimizer's three updates, step by
    step (the NaN-gradient stashes are skipped and counted)."""
    n_frames, early_visits = 5, 1
    torch_parameter = torch.zeros(n_frames, 9, dtype=torch.float32, device="cuda")
    torch_visits = torch.zeros(n_frames, dtype=torch.int64, device="cuda")
    torch_skipped = torch.zeros((), dtype=torch.int64, device="cuda")
    kernel_parameter, kernel_visits, kernel_skipped = (
        torch_parameter.clone(),
        torch_visits.clone(),
        torch_skipped.clone(),
    )
    for step in range(21):
        stash, _, settings, kind = _stash_tail_case(step, torch.float32)
        if kind in ("nan_row", "wandered_row"):
            continue  # the rows here are the optimizer's own
        row_index = step % n_frames
        alpha = 0.1 + 0.9 * ((step * 0.37) % 1.0)
        early = torch_visits[row_index] < early_visits
        sums, kernel = _fused_step(
            stash,
            kernel_parameter[row_index],
            settings,
            alpha=alpha,
            early=None,
            in_place=RowInPlace(kernel_parameter, row_index, kernel_visits, kernel_skipped, early_visits),
        )
        case = _case_from_sums(sums, torch_parameter[row_index], settings, stash.n_pixels, alpha=alpha, early=False)
        reference = torch_tail(case, row=torch_parameter[row_index], early=early)
        torch_parameter[row_index] = reference.new_row
        torch_visits[row_index] += reference.finite.to(torch.int64)
        torch_skipped += (~reference.finite).to(torch.int64)
        errors = compare_tail(kernel, reference)
        assert errors["finite_equal"] == 1.0 and all(errors[name] <= TAIL_RTOL for name in QUANTITIES), (step, errors)
        assert torch.equal(kernel.new_row, kernel_parameter[row_index])
        assert torch.equal(kernel_visits, torch_visits) and torch.equal(kernel_skipped, torch_skipped), step
        scale = float(torch_parameter.abs().max())
        assert float((kernel_parameter - torch_parameter).abs().max()) <= TAIL_RTOL * scale + 1e-12, step
    assert int(kernel_skipped) > 0 and int(kernel_visits.sum()) > 0


def test_the_standalone_tail_refuses_cuda_tensors() -> None:
    """On the GPU the tail runs only inside the fused reductions; the standalone tail is the host code of the CPU
    tests."""
    (case,) = tail_cases(1, seed=3, row_dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="standalone tail runs on the CPU"):
        fused_tail(case.sums, case.sums_finite, case.row, case.tail_settings(), alpha=case.alpha, early=case.early)


@pytest.mark.parametrize("drop_sky", [True, False])
@pytest.mark.parametrize("early", [False, True])
def test_the_update_uses_the_kernel_tail_on_cuda_unless_forced(
    monkeypatch: pytest.MonkeyPatch, early: bool, drop_sky: bool
) -> None:
    """A real stash through lm_update_from_stash: "auto" runs the fused reductions and the kernel tail (two launches),
    tail="torch" or NUREC_POSE_LM_TAIL=torch the torch tail on the same fused reductions; the reductions agree bitwise,
    the tails to 1e-10."""
    monkeypatch.delenv(REDUCTIONS_ENV, raising=False)
    monkeypatch.delenv(TAIL_ENV, raising=False)
    stash = _stash(320, 180, seed=9)
    settings = PoseLMSettings(kappa=8.0, drop_sky=drop_sky)
    row = torch.tensor([0.002, -0.001, 0.003, 1e-4, 2e-4, -1e-4, 3e-4, 0.0, 1e-4], device="cuda")
    early_tensor = torch.tensor(early, device="cuda")
    kernel = lm_update_from_stash(row, stash, settings, alpha=0.7, early=early_tensor)
    reference = lm_update_from_stash(row, stash, settings, alpha=0.7, early=early_tensor, tail="torch")
    assert (kernel.reductions, kernel.tail) == ("fused", "kernel")
    assert (reference.reductions, reference.tail) == ("fused", "torch")
    for name in ("gradient", "information", "metric", "n_used_pixels"):
        assert torch.equal(getattr(kernel, name), getattr(reference, name)), name
    assert bool(kernel.finite) and bool(reference.finite)
    errors = compare_tail(kernel, reference)
    print(f"real stash (early {early}, drop_sky {drop_sky}): {errors}")
    assert errors["finite_equal"] == 1.0 and all(errors[name] <= TAIL_RTOL for name in QUANTITIES), errors
    assert not torch.equal(kernel.new_row, row)
    monkeypatch.setenv(TAIL_ENV, "torch")
    forced = lm_update_from_stash(row, stash, settings, alpha=0.7, early=early_tensor)
    assert forced.tail == "torch"
    assert torch.equal(forced.new_row, reference.new_row) and torch.equal(forced.delta, reference.delta)


def test_the_kernel_tail_keeps_the_row_on_a_non_finite_stash() -> None:
    stash = _stash(97, 61, seed=10)
    assert stash.ray_grads is not None and stash.opacity is not None
    stash.ray_grads[int(torch.nonzero(stash.opacity >= 0.9)[0, 0]), 2] = float("nan")
    row = torch.tensor([0.002, -0.001, 0.003, 1e-4, 2e-4, -1e-4, 3e-4, 0.0, 1e-4], device="cuda")
    update = lm_update_from_stash(row, stash, PoseLMSettings(), alpha=0.7, early=False)
    assert update.tail == "kernel" and not bool(update.finite)
    assert torch.equal(update.new_row, row) and not update.delta.any() and float(update.rms_px) == 0.0


def _optimizer_state(n_frames: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pose offsets (the same values on every call), their visit counts and skipped count, as PoseLM keeps them."""
    rows = 1e-3 * torch.randn(n_frames, 9, generator=torch.Generator().manual_seed(3))
    visits = torch.zeros(n_frames, dtype=torch.int64, device="cuda")
    return torch.nn.Parameter(rows.cuda()), visits, torch.zeros((), dtype=torch.int64, device="cuda")


def test_in_place_step_on_cuda_matches_the_torch_step() -> None:
    """lm_step_row_in_place with the kernel tail against the torch tail over a sequence of frames (one with a NaN
    gradient): the parameters to 1e-10, the visit and skipped counts exactly; the kernel path bumps the parameter's
    autograd version like the torch path's row write."""
    settings = PoseLMSettings(kappa=8.0, early_visits=2)
    kernel_state, torch_state = _optimizer_state(4), _optimizer_state(4)
    assert torch.equal(kernel_state[0], torch_state[0])
    for step in range(10):
        row_index = (3 * step) % 4
        stash = _stash(97, 61, seed=100 + step)
        if step == 6:
            assert stash.ray_grads is not None
            stash.ray_grads[5, 1] = float("nan")
        version = kernel_state[0]._version
        kernel = lm_step_row_in_place(
            PoseLMRowState(kernel_state[0], row_index, kernel_state[1], kernel_state[2]), stash, settings, alpha=0.7
        )
        assert kernel.tail == "kernel" and kernel_state[0]._version > version
        reference = lm_step_row_in_place(
            PoseLMRowState(torch_state[0], row_index, torch_state[1], torch_state[2]),
            stash,
            settings,
            alpha=0.7,
            tail="torch",
        )
        assert reference.tail == "torch"
        assert bool(kernel.finite) == bool(reference.finite) == (step != 6)
        scale = float(torch_state[0].abs().max())
        assert float((kernel_state[0] - torch_state[0]).abs().max()) <= TAIL_RTOL * scale + 1e-12, step
        assert torch.equal(kernel_state[1], torch_state[1]) and torch.equal(kernel_state[2], torch_state[2]), step
    assert int(kernel_state[2]) == 1


def _cuda_calls_per_call(fn: Callable[[], object], calls: int = 5) -> dict[str, float]:
    """Per call of ``fn``, from torch.profiler: the GPU kernels that ran, and the host's CUDA runtime/driver calls that
    launch kernels, copy, set memory or synchronise (the one closing synchronise of the measurement excluded)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    events = prof.events()
    device = [event.name for event in events if event.device_type == DeviceType.CUDA]
    runtime = [event.name for event in events if event.device_type == DeviceType.CPU and event.name.startswith("cu")]
    if not device or not runtime:
        raise RuntimeError("torch.profiler recorded no CUDA activity (is CUPTI available in this build?)")
    counts = {
        "gpu_kernels": sum(not name.startswith(("Memcpy", "Memset")) for name in device),
        "gpu_copies_and_memsets": sum(name.startswith(("Memcpy", "Memset")) for name in device),
        "launch_calls": sum("LaunchKernel" in name for name in runtime),
        "copy_and_memset_calls": sum("Memcpy" in name or "Memset" in name for name in runtime),
        "synchronisations": sum("Synchronize" in name for name in runtime) - 1,
    }
    return {name: count / calls for name, count in counts.items()}


def test_the_kernel_step_is_two_launches() -> None:
    """The optimizer's update on the kernel tail runs the reductions' two kernels and nothing else (at most three
    launch calls on the host however the profiler records them; no copy, memset or synchronisation); the torch tail
    is about a hundred launches."""
    settings = PoseLMSettings(kappa=8.0)
    stash = _stash(320, 180, seed=11)
    parameter, visits, skipped = _optimizer_state(4)
    state = PoseLMRowState(parameter, 2, visits, skipped)
    kernel = _cuda_calls_per_call(lambda: lm_step_row_in_place(state, stash, settings, alpha=0.7))
    reference = _cuda_calls_per_call(lambda: lm_step_row_in_place(state, stash, settings, alpha=0.7, tail="torch"))
    print(f"CUDA calls per step: kernel tail {kernel}, torch tail {reference}")
    assert kernel["gpu_kernels"] == 2.0 and kernel["gpu_copies_and_memsets"] == 0.0, kernel
    assert kernel["launch_calls"] <= 3.0 and kernel["copy_and_memset_calls"] == 0.0, kernel
    # the profiler itself records one synchronise around the measurement; the kernel path must add none per call (the
    # torch tail syncs once per call through a host-built tensor, so comparing against it would be vacuous)
    assert kernel["synchronisations"] * 5 <= 1.0 + 1e-9, (kernel, reference)
    assert reference["gpu_kernels"] > 20.0, reference


def test_the_kernel_tail_refuses_rows_it_cannot_take() -> None:
    stash = _stash(32, 18, seed=12)
    settings = PoseLMSettings()
    row = torch.zeros(9, device="cuda")
    with pytest.raises(RuntimeError, match="float32 or float64"):
        lm_update_from_stash(row.half(), stash, settings, alpha=0.7, early=False)
    with pytest.raises(RuntimeError, match="is on cpu"):
        lm_update_from_stash(row.cpu(), stash, settings, alpha=0.7, early=False)
    with pytest.raises(ValueError, match="after the fused reductions"):
        lm_update_from_stash(row, stash, settings, alpha=0.7, early=False, reductions="torch", tail="kernel")
    reference = lm_update_from_stash(row, stash, settings, alpha=0.7, early=False, reductions="torch")
    assert (reference.reductions, reference.tail) == ("torch", "torch")


# --------------------------------------------------------------------------- #
# Strided distance and opacity, reused outputs (StepWorkspace)
# --------------------------------------------------------------------------- #


def _strided_copy(stash: PoseLMStash) -> PoseLMStash:
    """The same frame with the distance as channel 3 of a packed (N, 4) buffer and the opacity as channel 1 of an
    (N, 2) buffer, as the camera render hands them over (stride 4 and 2 views, not contiguous)."""
    assert stash.ray_grads is not None and stash.distance is not None and stash.opacity is not None
    n = stash.n_pixels
    packed = torch.rand(n, 4, generator=torch.Generator().manual_seed(0)).cuda()
    packed[:, 3] = stash.distance
    alphas = torch.full((n, 2), -1.0, device="cuda")
    alphas[:, 1] = stash.opacity
    strided = PoseLMStash(
        unique_frame_idx=stash.unique_frame_idx,
        width=stash.width,
        height=stash.height,
        rays=stash.rays,
        rotations_xyzw=stash.rotations_xyzw,
    )
    strided.receive_gradient(stash.ray_grads)
    strided.attach_render(packed[:, 3], alphas[:, 1])
    assert strided.distance is not None and strided.opacity is not None
    assert strided.distance.stride() == (4,) and strided.opacity.stride() == (2,)
    return strided


def _bitwise_equal(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Same dtype, shape and bytes (NaN payloads included, which torch.equal does not compare equal)."""
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    if not first.is_floating_point():
        return torch.equal(first, second)
    integer = {torch.float64: torch.int64, torch.float32: torch.int32}[first.dtype]
    return torch.equal(first.detach().contiguous().view(integer), second.detach().contiguous().view(integer))


def _assert_updates_equal(first: object, second: object) -> None:
    for name in (
        "new_row",
        "delta",
        "delta_unclipped",
        "trust_scale",
        "rms_px",
        "gradient",
        "information",
        "metric",
        "n_used_pixels",
        "finite",
    ):
        assert _bitwise_equal(getattr(first, name), getattr(second, name)), name


@pytest.mark.parametrize("width, height", [(320, 180), (97, 61)])
def test_strided_distance_and_opacity_give_the_same_bytes(width: int, height: int) -> None:
    """The kernel reads the two 1-D inputs with their stride: the reductions and the whole kernel step equal the
    contiguous inputs' bitwise, and the step is still the two kernels (no copy kernel for the strided views)."""
    stash = _stash(width, height, seed=31)
    strided = _strided_copy(stash)
    settings = PoseLMSettings(kappa=8.0)
    contiguous_sums = stash_reductions(stash, settings, "fused")
    strided_sums = stash_reductions(strided, settings, "fused")
    for name in ("gradient", "information", "metric", "n_used_pixels", "finite"):
        assert torch.equal(getattr(contiguous_sums, name), getattr(strided_sums, name)), name
    row = torch.tensor([0.002, -0.001, 0.003, 1e-4, 2e-4, -1e-4, 3e-4, 0.0, 1e-4], device="cuda")
    early = torch.tensor(False, device="cuda")
    _assert_updates_equal(
        lm_update_from_stash(row, stash, settings, alpha=0.7, early=early),
        lm_update_from_stash(row, strided, settings, alpha=0.7, early=early),
    )
    parameter, visits, skipped = _optimizer_state(4)
    state = PoseLMRowState(parameter, 1, visits, skipped)
    calls = _cuda_calls_per_call(lambda: lm_step_row_in_place(state, strided, settings, alpha=0.7))
    assert calls["gpu_kernels"] == 2.0 and calls["gpu_copies_and_memsets"] == 0.0, calls


def test_workspace_gives_the_same_bytes_as_fresh_outputs() -> None:
    """lm_step_row_in_place with a reused StepWorkspace against fresh outputs over a sequence of frames of two
    resolutions (one frame with a NaN gradient): rows, visit and skipped counts and every output bitwise equal; the
    update's tensors are views of the workspace; still two kernels per step."""
    settings = PoseLMSettings(kappa=8.0, early_visits=2)
    fresh_state, reused_state = _optimizer_state(4), _optimizer_state(4)
    workspaces = {
        (w, h): StepWorkspace.allocate(w * h, torch.device("cuda"), torch.float32) for w, h in ((97, 61), (64, 36))
    }
    for step in range(8):
        size = (97, 61) if step % 3 else (64, 36)
        row_index = (3 * step) % 4
        stash = _stash(*size, seed=200 + step)
        if step == 5:
            assert stash.ray_grads is not None
            stash.ray_grads[7, 2] = float("nan")
        fresh = lm_step_row_in_place(
            PoseLMRowState(fresh_state[0], row_index, fresh_state[1], fresh_state[2]), stash, settings, alpha=0.7
        )
        reused = lm_step_row_in_place(
            PoseLMRowState(reused_state[0], row_index, reused_state[1], reused_state[2]),
            stash,
            settings,
            alpha=0.7,
            workspace=workspaces[size],
        )
        assert reused.tail == "kernel" and reused.new_row.data_ptr() == workspaces[size].tensors[5].data_ptr()
        _assert_updates_equal(fresh, reused)
        for fresh_tensor, reused_tensor in zip(fresh_state, reused_state):
            assert _bitwise_equal(fresh_tensor, reused_tensor), step
    assert int(reused_state[2]) == 1
    with pytest.raises(ValueError, match="allocated for"):
        lm_step_row_in_place(
            PoseLMRowState(reused_state[0], 0, reused_state[1], reused_state[2]),
            _stash(32, 18, seed=1),
            settings,
            alpha=0.7,
            workspace=workspaces[(97, 61)],
        )
    stash = _stash(97, 61, seed=300)
    state = PoseLMRowState(reused_state[0], 2, reused_state[1], reused_state[2])
    calls = _cuda_calls_per_call(
        lambda: lm_step_row_in_place(state, stash, settings, alpha=0.7, workspace=workspaces[(97, 61)])
    )
    assert calls["gpu_kernels"] == 2.0 and calls["gpu_copies_and_memsets"] == 0.0, calls


def test_the_extension_refuses_a_workspace_of_the_wrong_shape() -> None:
    stash = _stash(97, 61, seed=301)
    good = StepWorkspace.allocate(stash.n_pixels, torch.device("cuda"), torch.float32)
    tensors = list(good.tensors)
    tensors[0] = tensors[0][:, :-1].contiguous()  # one block short
    short = StepWorkspace(n_pixels=stash.n_pixels, tensors=tuple(tensors))
    parameter, visits, skipped = _optimizer_state(4)
    with pytest.raises(RuntimeError, match="pose-LM workspace: parts"):
        lm_step_row_in_place(
            PoseLMRowState(parameter, 0, visits, skipped), stash, PoseLMSettings(), alpha=0.7, workspace=short
        )
    float64_row = StepWorkspace.allocate(stash.n_pixels, torch.device("cuda"), torch.float64)
    with pytest.raises(RuntimeError, match="pose-LM workspace: new_row"):
        lm_step_row_in_place(
            PoseLMRowState(parameter, 0, visits, skipped), stash, PoseLMSettings(), alpha=0.7, workspace=float64_row
        )
