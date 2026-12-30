# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the pose-LM step's kernel tail (nurec/libs/pose_lm).

The tail's arithmetic (``TailArgs::operator()`` in pose_lm_cuda.cu) is host and device code; on CPU tensors the
extension runs it on the host. These tests compare that host build with the torch tail of nurec/utils/pose_lm.py on the
CPU: every output to 1e-10 relative (``max |kernel - torch| <= 1e-10 max |torch| + 1e-12``, per quantity), the finite
flag exactly, over the random cases of ``tail_cases.py``; the in-place state updates; and the argument checks. The GPU
build of the same code is compared with the torch tail on CUDA in pose_lm_kernels_test.py.
"""

from __future__ import annotations

import math

from collections.abc import Iterator
from unittest import mock

import pytest
import torch

import nurec.utils.pose_lm as pose_lm

from nurec.libs.pose_lm.bindings import RowInPlace, TailSettings, fused_tail
from nurec.libs.pose_lm.tail_cases import (
    NON_FINITE_KINDS,
    QUANTITIES,
    TailCase,
    backward_error,
    compare_tail,
    ill_conditioned_cases,
    placeholder_stash,
    relative_error,
    step_matrix,
    tail_cases,
    torch_tail,
)
from nurec.utils.pose_lm import PoseLMSettings, lm_step, prior_matrix


RTOL = 1.0e-10
N_CASES = 280


@pytest.fixture(autouse=True, scope="module")
def _cpu_only() -> Iterator[None]:
    """These tests must never touch a GPU (the runner exposes one): fail if anything initialised CUDA."""
    yield
    assert not torch.cuda.is_initialized(), "a CPU test initialised CUDA"


@pytest.mark.parametrize("row_dtype", [torch.float32, torch.float64])
def test_host_tail_matches_the_torch_tail(row_dtype: torch.dtype) -> None:
    cases = tail_cases(N_CASES, seed=11, row_dtype=row_dtype, device="cpu")
    worst = {name: 0.0 for name in QUANTITIES}
    kinds_seen: set[str] = set()
    clipped = unclipped = small_angle = rodrigues = 0
    failures = []
    for case in cases:
        reference = torch_tail(case)
        kernel = fused_tail(
            case.sums, case.sums_finite, case.row, case.tail_settings(), alpha=case.alpha, early=case.early
        )
        errors = compare_tail(kernel, reference)
        kinds_seen.add(case.kind)
        if errors["finite_equal"] != 1.0 or any(errors[name] > RTOL for name in QUANTITIES):
            failures.append((case.index, case.kind, errors))
        for name in QUANTITIES:
            worst[name] = max(worst[name], errors[name])
        assert bool(reference.finite) == (case.kind not in NON_FINITE_KINDS), (case.index, case.kind)
        if bool(reference.finite):
            if float(reference.trust_scale) < 1.0:
                clipped += 1
            else:
                unclipped += 1
            theta2 = float((reference.delta[3:] ** 2).sum())
            if theta2 < 1.0e-8:
                small_angle += 1
            else:
                rodrigues += 1
    print(f"worst relative errors ({row_dtype}): {worst}")
    assert not failures, failures[:10]
    assert kinds_seen >= set(NON_FINITE_KINDS - ({"overflow_row"} if row_dtype == torch.float64 else set()))
    # the cases cover both sides of the trust region and of so3_exp's small-angle switch
    assert clipped >= 20 and unclipped >= 20, (clipped, unclipped)
    assert small_angle >= 10 and rodrigues >= 10, (small_angle, rodrigues)


def test_host_tail_takes_alpha_and_early_as_tensors() -> None:
    for case in tail_cases(28, seed=12, row_dtype=torch.float32, device="cpu"):
        early = torch.tensor(case.early)
        alpha = torch.tensor(case.alpha, dtype=torch.float64)
        reference = torch_tail(case, alpha=alpha, early=early)
        kernel = fused_tail(case.sums, case.sums_finite, case.row, case.tail_settings(), alpha=alpha, early=early)
        errors = compare_tail(kernel, reference)
        assert errors["finite_equal"] == 1.0 and all(errors[name] <= RTOL for name in QUANTITIES), (case.kind, errors)


def test_the_early_flag_selects_the_early_radius() -> None:
    case = next(c for c in tail_cases(14, seed=13, row_dtype=torch.float64, device="cpu") if c.kind == "huge_step")
    for early, radius in ((True, case.settings.trust_region_px_early), (False, case.settings.trust_region_px)):
        kernel = fused_tail(case.sums, case.sums_finite, case.row, case.tail_settings(), alpha=case.alpha, early=early)
        assert float(kernel.trust_scale) < 1.0
        assert abs(float(kernel.rms_px) - radius) <= 1e-12 * radius


def test_tail_settings_carry_the_prior_matrix_bitwise() -> None:
    for settings, n_pixels in (
        (PoseLMSettings(), 960 * 540),
        (PoseLMSettings(prior_translation_m=3.0e-4, prior_rotation_deg=0.03, prior_loss_scale=0.02), 97 * 61),
    ):
        diagonal = prior_matrix(settings, n_pixels, torch.device("cpu")).diagonal()
        tail_settings = pose_lm._tail_settings(settings, n_pixels)
        expected = [tail_settings.prior_translation] * 3 + [tail_settings.prior_rotation] * 3
        assert diagonal.tolist() == expected
        assert (tail_settings.kappa, tail_settings.damping) == (settings.kappa, settings.damping)
        assert tail_settings.trust_region_px == settings.trust_region_px
        assert tail_settings.trust_region_px_early == settings.trust_region_px_early


def test_an_exactly_singular_matrix_gives_a_non_finite_step_and_keeps_the_row() -> None:
    """With no prior and no damping a zero H makes M exactly singular: torch's solve_ex reports it (the step is NaN),
    the kernel's LU sees the zero pivot the same way, and both keep the row and report a zero step."""
    zero = torch.zeros(6, 6, dtype=torch.float64)
    gradient = torch.ones(6, dtype=torch.float64)
    assert not torch.isfinite(lm_step(gradient, zero, zero, kappa=1.0, damping=0.0, alpha=0.5)).any()
    case = TailCase(
        index=0,
        kind="singular",
        gradient=gradient,
        information=zero,
        metric=torch.eye(6, dtype=torch.float64),
        row=torch.tensor([0.01, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32),
        settings=PoseLMSettings(damping=0.0),
        n_pixels=6,
        alpha=0.5,
        early=False,
    )
    with mock.patch.object(pose_lm, "_prior_matrix_cached", return_value=zero):
        reference = torch_tail(case)
    settings = TailSettings(
        kappa=1.0,
        damping=0.0,
        prior_translation=0.0,
        prior_rotation=0.0,
        trust_region_px=1.0,
        trust_region_px_early=0.5,
    )
    kernel = fused_tail(case.sums, case.sums_finite, case.row, settings, alpha=0.5, early=False)
    assert not bool(reference.finite) and not bool(kernel.finite)
    assert torch.isnan(reference.delta_unclipped).all() and torch.isnan(kernel.delta_unclipped).all()
    errors = compare_tail(kernel, reference)
    assert all(errors[name] == 0.0 for name in QUANTITIES), errors
    assert torch.equal(kernel.new_row, case.row) and not kernel.delta.any() and float(kernel.rms_px) == 0.0


def test_ill_conditioned_steps_are_backward_stable() -> None:
    """Past cond(M) of about 1e8 two correct float64 solves can differ by more than 1e-10 (the forward error grows as
    cond(M) eps), so these cases have their own bar: both steps solve M delta = -alpha g to the rounding (backward
    error below 1e-15) and differ by at most 1e-10 + 4 cond(M) eps."""
    eps = torch.finfo(torch.float64).eps
    conditions = []
    for case in ill_conditioned_cases(12, seed=21, device="cpu"):
        condition = float(torch.linalg.cond(step_matrix(case)))
        conditions.append(condition)
        reference = torch_tail(case)
        kernel = fused_tail(case.sums, case.sums_finite, case.row, case.tail_settings(), alpha=case.alpha, early=False)
        assert bool(kernel.finite) and bool(reference.finite)
        assert backward_error(case, kernel.delta_unclipped) <= 1.0e-15, (condition, case.index)
        assert backward_error(case, reference.delta_unclipped) <= 1.0e-15, (condition, case.index)
        forward = relative_error(kernel.delta_unclipped, reference.delta_unclipped, atol=0.0)
        assert forward <= 1.0e-10 + 4.0 * condition * eps, (condition, forward)
    assert max(conditions) > 1.0e9 and min(conditions) > 1.0e5, conditions


@pytest.mark.parametrize("early_visits", [0, 1, 3])
def test_in_place_updates_match_the_optimizer_torch_path(early_visits: int) -> None:
    """The host tail in place against lm_step_row_in_place's torch path on the same state, step by step: the
    parameter, the visit counts and the skipped count agree (the rows to 1e-10, the counts exactly)."""
    cases = tail_cases(42, seed=14, row_dtype=torch.float32, device="cpu")
    n_frames = 5
    torch_parameter = torch.zeros(n_frames, 9, dtype=torch.float32)
    torch_visits = torch.zeros(n_frames, dtype=torch.int64)
    torch_skipped = torch.zeros((), dtype=torch.int64)
    kernel_parameter = torch_parameter.clone()
    kernel_visits = torch_visits.clone()
    kernel_skipped = torch_skipped.clone()
    for step, case in enumerate(cases):
        row_index = step % n_frames
        reference = torch_tail(case, row=torch_parameter[row_index], early=torch_visits[row_index] < early_visits)
        torch_parameter[row_index] = reference.new_row
        torch_visits[row_index] += reference.finite.to(torch.int64)
        torch_skipped += (~reference.finite).to(torch.int64)
        kernel = fused_tail(
            case.sums,
            case.sums_finite,
            kernel_parameter[row_index],
            case.tail_settings(),
            alpha=case.alpha,
            early=None,
            in_place=RowInPlace(kernel_parameter, row_index, kernel_visits, kernel_skipped, early_visits),
        )
        errors = compare_tail(kernel, reference)
        assert errors["finite_equal"] == 1.0 and all(errors[name] <= RTOL for name in QUANTITIES), (step, errors)
        assert torch.equal(kernel.new_row, kernel_parameter[row_index])
        assert torch.equal(kernel_visits, torch_visits) and torch.equal(kernel_skipped, torch_skipped), step
        scale = float(torch_parameter.abs().max())
        assert float((kernel_parameter - torch_parameter).abs().max()) <= RTOL * scale + 1e-12, step
    assert int(kernel_skipped) > 0 and int(kernel_visits.sum()) > 0


def test_the_torch_in_place_step_is_the_optimizer_sequence() -> None:
    """lm_step_row_in_place on the torch tail is lm_update_from_stash followed by the optimizer's three updates
    (bitwise), with the early radius read from the visit count."""
    case = tail_cases(1, seed=15, row_dtype=torch.float32, device="cpu")[0]
    parameter = torch.zeros(3, 9, dtype=torch.float32)
    parameter[1] = case.row
    visits = torch.tensor([0, 2, 0], dtype=torch.int64)
    skipped = torch.zeros((), dtype=torch.int64)
    settings = PoseLMSettings(**{**case.settings.__dict__, "early_visits": 3})
    expected = torch_tail(case, row=parameter[1].clone(), early=torch.tensor(True))
    sums = pose_lm.PoseLMReductions(
        case.gradient, case.information, case.metric, torch.zeros((), dtype=torch.int64), case.sums_finite, "torch"
    )
    with mock.patch.object(pose_lm, "stash_reductions", return_value=sums):
        update = pose_lm.lm_step_row_in_place(
            pose_lm.PoseLMRowState(parameter, 1, visits, skipped),
            placeholder_stash(case.n_pixels, torch.device("cpu")),
            settings,
            alpha=case.alpha,
        )
    assert update.tail == "torch" and update.reductions == "torch"
    assert torch.equal(update.new_row, expected.new_row) and torch.equal(parameter[1], expected.new_row)
    assert torch.equal(update.delta, expected.delta) and torch.equal(update.rms_px, expected.rms_px)
    assert visits.tolist() == [0, 3, 0] and int(skipped) == 0


def _options_case() -> TailCase:
    return tail_cases(1, seed=16, row_dtype=torch.float32, device="cpu")[0]


def test_argument_checks_name_the_problem() -> None:
    case = _options_case()
    settings = case.tail_settings()
    with pytest.raises(ValueError, match="early is required"):
        fused_tail(case.sums, case.sums_finite, case.row, settings, alpha=0.5, early=None)
    parameter = torch.zeros(4, 9, dtype=torch.float32)
    visits = torch.zeros(4, dtype=torch.int64)
    skipped = torch.zeros((), dtype=torch.int64)
    with pytest.raises(ValueError, match="pass early=None"):
        fused_tail(
            case.sums,
            case.sums_finite,
            parameter[1],
            settings,
            alpha=0.5,
            early=True,
            in_place=RowInPlace(parameter, 1, visits, skipped, 1),
        )
    with pytest.raises(RuntimeError, match="the row must be parameter"):
        fused_tail(
            case.sums,
            case.sums_finite,
            parameter[2],
            settings,
            alpha=0.5,
            early=None,
            in_place=RowInPlace(parameter, 1, visits, skipped, 1),
        )
    with pytest.raises(RuntimeError, match="visits must be int64"):
        fused_tail(
            case.sums,
            case.sums_finite,
            parameter[1],
            settings,
            alpha=0.5,
            early=None,
            in_place=RowInPlace(parameter, 1, visits.to(torch.float32), skipped, 1),
        )
    with pytest.raises(RuntimeError, match="outside the 4 pose offsets"):
        fused_tail(
            case.sums,
            case.sums_finite,
            parameter[1],
            settings,
            alpha=0.5,
            early=None,
            in_place=RowInPlace(parameter, 4, visits, skipped, 1),
        )
    with pytest.raises(RuntimeError, match="float32 or float64"):
        fused_tail(case.sums, case.sums_finite, case.row.to(torch.float16), settings, alpha=0.5, early=False)
    with pytest.raises(RuntimeError, match="sums must be"):
        fused_tail(case.sums[:42], case.sums_finite, case.row, settings, alpha=0.5, early=False)
    with pytest.raises(RuntimeError, match="sums must be"):
        fused_tail(case.sums.to(torch.float32), case.sums_finite, case.row, settings, alpha=0.5, early=False)
    with pytest.raises(RuntimeError, match="an alpha tensor must hold one float64"):
        fused_tail(
            case.sums, case.sums_finite, case.row, settings, alpha=torch.tensor(0.5, dtype=torch.float32), early=False
        )
    with pytest.raises(RuntimeError, match="an early tensor must hold one bool"):
        fused_tail(case.sums, case.sums_finite, case.row, settings, alpha=0.5, early=torch.tensor(1))
    with pytest.raises(RuntimeError, match="must be contiguous"):
        fused_tail(case.sums, case.sums_finite, torch.zeros(9, 2)[:, 0], settings, alpha=0.5, early=False)
    assert math.isfinite(
        float(fused_tail(case.sums, case.sums_finite, case.row, settings, alpha=0.5, early=False).rms_px)
    )
