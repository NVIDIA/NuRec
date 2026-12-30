# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the Levenberg-Marquardt pose step's math (nurec/utils/pose_lm.py).

The synthetic scene builds per-pixel world rays exactly as the sensor kernel does (the pose delta through
``compute_poses_calib``; the rolling-shutter pose a lerp of the end translations and a slerp of the end rotations; the
ray origin the interpolated translation and the direction the rotated unit camera ray), so the per-pixel tangent
mapping can be compared with autograd through the real calibration code. Everything runs in float64 on the CPU.
"""

from __future__ import annotations

import math
import sys

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
import torch

from nurec.utils.geometry import matrix_to_rotation_6d, quat_to_so3_matrix, rotation_6d_to_matrix, so3_matrix_to_quat
from nurec.utils.pose_lm import (
    REDUCTIONS_ENV,
    TAIL_ENV,
    PoseLMRowState,
    PoseLMSettings,
    PoseLMStash,
    compose_row,
    gradient_and_information,
    inverse_range,
    lm_step,
    lm_step_row_in_place,
    lm_update_from_stash,
    pixel_motion_metric,
    pixel_pitch,
    prior_matrix,
    rotate_by_quaternion,
    row_to_rotation_translation,
    select_reductions,
    select_tail,
    skew,
    so3_exp,
    so3_log,
    stash_reductions,
    tangent_contributions,
    torch_reductions,
    trust_region,
)
from nurec.utils.sensors.sensors import SensorModelComputations


# One intra-op thread: these are small float64 problems (the Gauss-Newton Jacobian below is thousands of tiny ops), and
# with torch's default of one thread per CPU each op pays OpenMP synchronisation. Under CI's eight parallel tests on
# sixteen CPUs the rolling-shutter Gauss-Newton case ran past the 300 s timeout (2026-10-16); one thread runs the file
# in seconds anywhere.
torch.set_num_threads(1)


DTYPE = torch.float64


@pytest.fixture(autouse=True, scope="module")
def _cpu_only() -> Iterator[None]:
    """These tests must never touch a GPU (the runner exposes one): fail if anything initialised CUDA."""
    yield
    assert not torch.cuda.is_initialized(), "a CPU test initialised CUDA"


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _random_rotation(gen: torch.Generator, max_angle: float) -> torch.Tensor:
    axis = torch.randn(3, generator=gen, dtype=DTYPE)
    axis = axis / axis.norm()
    angle = (torch.rand((), generator=gen, dtype=DTYPE) * 2.0 - 1.0) * max_angle
    return so3_exp(axis * angle)


def _pose(rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    pose = torch.eye(4, dtype=DTYPE)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def _canonical_row(gen: torch.Generator, t_scale: float = 0.005, r_scale: float = 0.002) -> torch.Tensor:
    rotation = so3_exp(torch.randn(3, generator=gen, dtype=DTYPE) * r_scale)
    translation = torch.randn(3, generator=gen, dtype=DTYPE) * t_scale
    return torch.cat((translation, matrix_to_rotation_6d(rotation)))


def _first_order_exp4(xi: torch.Tensor) -> torch.Tensor:
    """[I + [omega]x, tau]: equal to Exp(xi) to first order, with exact derivatives at xi = 0 (no sqrt at zero)."""
    top = torch.cat((torch.eye(3, dtype=xi.dtype) + skew(xi[3:]), xi[:3, None]), dim=1)
    bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=xi.dtype)
    return torch.cat((top, bottom), dim=0)


@dataclass
class _Scene:
    width: int
    height: int
    directions_camera: torch.Tensor  # (N, 3) unit
    alpha: torch.Tensor  # (N,) shutter fraction per pixel (row-based)
    T_startend: torch.Tensor  # (2, 4, 4) recorded start/end poses
    ranges: torch.Tensor  # (N,) distance to the surface along each ray


def _scene(gen: torch.Generator, *, width: int = 24, height: int = 16, rolling_deg: float = 0.0) -> _Scene:
    # pinhole-like grid of unit camera rays, 40 x 27 degree field of view
    fx = (width / 2) / math.tan(math.radians(20.0))
    xs = (torch.arange(width, dtype=DTYPE) + 0.5 - width / 2) / fx
    ys = (torch.arange(height, dtype=DTYPE) + 0.5 - height / 2) / fx
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    directions = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1).reshape(-1, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    rows = torch.arange(height, dtype=DTYPE)[:, None].expand(height, width).reshape(-1)
    alpha = rows / (height - 1)
    start_rotation = _random_rotation(gen, 0.5)
    start = _pose(start_rotation, torch.randn(3, generator=gen, dtype=DTYPE) * 3.0)
    turn = so3_exp(torch.tensor([0.2, 1.0, 0.1], dtype=DTYPE) / math.sqrt(1.05) * math.radians(rolling_deg))
    end = _pose(start_rotation @ turn, start[:3, 3] + torch.tensor([0.0, 0.0, 0.3], dtype=DTYPE))
    ranges = 4.0 + 20.0 * torch.rand(width * height, generator=gen, dtype=DTYPE)
    return _Scene(width, height, directions, alpha, torch.stack((start, end)), ranges)


def _per_pixel_poses(scene: _Scene, T_corrected: torch.Tensor, rolling: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel rotation (N, 3, 3) and translation (N, 3), as the kernel interpolates them (differentiable)."""
    R_s, R_e = T_corrected[0, :3, :3], T_corrected[1, :3, :3]
    t_s, t_e = T_corrected[0, :3, 3], T_corrected[1, :3, 3]
    a = scene.alpha[:, None]
    translations = (1.0 - a) * t_s + a * t_e
    if rolling:
        relative = so3_log(R_s.T @ R_e)  # nonzero: differentiable
        rotations = R_s @ so3_exp(scene.alpha[:, None] * relative)
    else:
        rotations = R_s.expand(scene.alpha.shape[0], 3, 3)
    return rotations, translations


def _rays_and_gradients(
    scene: _Scene, row: torch.Tensor, *, rolling: bool, gen: torch.Generator
) -> dict[str, torch.Tensor]:
    """Rays from the corrected pose, a smooth loss on them, and autograd's row and tangent gradients."""
    row = row.clone().requires_grad_(True)
    xi = torch.zeros(6, dtype=DTYPE, requires_grad=True)
    T_corrected = SensorModelComputations.compute_poses_calib(scene.T_startend, row) @ _first_order_exp4(xi)
    rotations, translations = _per_pixel_poses(scene, T_corrected, rolling)
    directions = (rotations @ scene.directions_camera[:, :, None]).squeeze(-1)
    rays = torch.cat((translations, directions), dim=-1)
    rays.retain_grad()
    n = rays.shape[0]
    targets = rays.detach() + 0.01 * torch.randn(n, 6, generator=gen, dtype=DTYPE)
    weights = torch.rand(n, 6, generator=gen, dtype=DTYPE)
    loss = 0.5 * (weights * (rays - targets) ** 2).sum() + (torch.sin(rays) * 0.01).sum()
    loss.backward()
    assert rays.grad is not None and row.grad is not None and xi.grad is not None
    return {
        "rays": rays.detach(),
        "ray_grads": rays.grad.detach(),
        "rotations": rotations.detach(),
        "row_grad": row.grad.detach(),
        "tangent_grad": xi.grad.detach(),
    }


def _row_to_tangent_jacobian(row: torch.Tensor) -> torch.Tensor:
    """J (6, 9): D(row + dr) = D(row) Exp(J dr) to first order."""
    rotation, translation = row_to_rotation_translation(row)

    def tangent(candidate: torch.Tensor) -> torch.Tensor:
        r_c, t_c = row_to_rotation_translation(candidate)
        relative = rotation.T @ r_c
        omega = 0.5 * torch.stack(
            (
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            )
        )
        return torch.cat((rotation.T @ (t_c - translation), omega))

    jacobian = torch.autograd.functional.jacobian(tangent, row)
    assert isinstance(jacobian, torch.Tensor)
    return jacobian


# --------------------------------------------------------------------------- #
# SO(3), quaternions and the 9-D row
# --------------------------------------------------------------------------- #


def test_so3_exp_log_round_trip() -> None:
    gen = _generator(0)
    for scale in (1e-9, 1e-6, 1e-3, 0.3, 1.0):
        omega = torch.randn(3, generator=gen, dtype=DTYPE) * scale
        omega = omega / max(1.0, omega.norm().item() / 2.5)  # stay below pi
        rotation = so3_exp(omega)
        torch.testing.assert_close(rotation @ rotation.T, torch.eye(3, dtype=DTYPE), atol=1e-14, rtol=0)
        torch.testing.assert_close(so3_log(rotation), omega, atol=1e-12 * max(scale, 1.0), rtol=1e-9)


def test_rotate_by_quaternion_matches_matrix() -> None:
    gen = _generator(1)
    rotations = torch.stack([_random_rotation(gen, 3.0) for _ in range(8)])
    quats = so3_matrix_to_quat(rotations, unbatch=False)
    vectors = torch.randn(8, 3, generator=gen, dtype=DTYPE)
    matrices = quat_to_so3_matrix(quats, unbatch=False)
    torch.testing.assert_close(matrices, rotations, atol=1e-12, rtol=0)
    torch.testing.assert_close(rotate_by_quaternion(quats, vectors), (rotations @ vectors[..., None]).squeeze(-1))
    torch.testing.assert_close(
        rotate_by_quaternion(quats, vectors, inverse=True),
        (rotations.transpose(-1, -2) @ vectors[..., None]).squeeze(-1),
    )


def test_row_round_trip_is_identity_for_canonical_rows() -> None:
    """9-D -> (R, t) -> 9-D is the identity for rows written by the step (canonical 6-D part)."""
    gen = _generator(2)
    for _ in range(10):
        row = _canonical_row(gen)
        rotation, translation = row_to_rotation_translation(row)
        rebuilt = torch.cat((translation, matrix_to_rotation_6d(rotation)))
        torch.testing.assert_close(rebuilt, row, atol=1e-14, rtol=0)
        torch.testing.assert_close(compose_row(row, torch.zeros(6, dtype=DTYPE)), row, atol=1e-14, rtol=0)


def test_compose_row_canonicalises_a_wandered_row_without_moving_the_pose() -> None:
    """A row whose three first-order-inert entries wandered (as Adam leaves them) keeps its pose under a zero step,
    and the written row is canonical."""
    gen = _generator(3)
    row = _canonical_row(gen)
    wandered = row.clone()
    wandered[[3, 6, 7]] += torch.tensor([0.004, -0.003, 0.002], dtype=DTYPE)  # entries 0, 3, 4 of the 6-D part
    rotation_wandered, _ = row_to_rotation_translation(wandered)
    written = compose_row(wandered, torch.zeros(6, dtype=DTYPE))
    rotation_written, translation_written = row_to_rotation_translation(written)
    torch.testing.assert_close(rotation_written, rotation_wandered, atol=1e-14, rtol=0)
    torch.testing.assert_close(translation_written, wandered[:3], atol=0, rtol=0)
    torch.testing.assert_close(written[3:], matrix_to_rotation_6d(rotation_written), atol=1e-14, rtol=0)
    assert not torch.allclose(written[3:], wandered[3:], atol=1e-6)


def test_compose_row_applies_the_step_in_camera_space() -> None:
    """compute_poses_calib(T, compose_row(r, delta)) == compute_poses_calib(T, r) @ Exp(delta) on both shutter ends."""
    gen = _generator(4)
    scene = _scene(gen, rolling_deg=0.4)
    row = _canonical_row(gen)
    delta = torch.cat(
        (torch.randn(3, generator=gen, dtype=DTYPE) * 0.003, torch.randn(3, generator=gen, dtype=DTYPE) * 0.001)
    )
    step = _pose(so3_exp(delta[3:]), delta[:3])
    expected = SensorModelComputations.compute_poses_calib(scene.T_startend, row) @ step
    actual = SensorModelComputations.compute_poses_calib(scene.T_startend, compose_row(row, delta))
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=0)


# --------------------------------------------------------------------------- #
# Tangent mapping against autograd through compute_poses_calib and rotation_6d_to_matrix
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("wandered", [False, True])
def test_summed_tangent_contributions_equal_autograd_global_shutter(wandered: bool) -> None:
    """Global shutter (same start and end rotation, different translations): sum_p g_p is autograd's tangent gradient,
    and J^T sum_p g_p is autograd's gradient of the 9-D row, to rounding."""
    gen = _generator(5)
    scene = _scene(gen, rolling_deg=0.0)
    row = _canonical_row(gen)
    if wandered:
        row[[3, 6, 7]] += torch.tensor([0.01, -0.02, 0.015], dtype=DTYPE)
    result = _rays_and_gradients(scene, row, rolling=False, gen=gen)
    quats = so3_matrix_to_quat(result["rotations"], unbatch=False)
    contributions = tangent_contributions(result["rays"], result["ray_grads"], quats)
    summed = contributions.sum(0)
    torch.testing.assert_close(summed, result["tangent_grad"], rtol=1e-9, atol=1e-12)
    jacobian = _row_to_tangent_jacobian(row)
    torch.testing.assert_close(jacobian.T @ summed, result["row_grad"], rtol=1e-8, atol=1e-11)


def test_summed_tangent_contributions_rolling_shutter_within_the_documented_bound() -> None:
    """Rolling shutter (0.5 degree turn within the frame). The rotation part is exact. With the exact interpolated
    translation Jacobian Rbar_p = (1 - a) R_start + a R_end the summed translation part is exact too; the module's R_p
    in its place errs per pixel by at most |a sin t - sin(a t)| + |a (1 - cos t) - (1 - cos(a t))| (<= t^2 / 8,
    9.5e-6 for 0.5 degrees) times |v_o|, the bound documented in nurec/utils/pose_lm.py."""
    gen = _generator(6)
    scene = _scene(gen, rolling_deg=0.5)
    row = _canonical_row(gen)
    result = _rays_and_gradients(scene, row, rolling=True, gen=gen)
    quats = so3_matrix_to_quat(result["rotations"], unbatch=False)
    contributions = tangent_contributions(result["rays"], result["ray_grads"], quats)
    expected = result["tangent_grad"]
    torch.testing.assert_close(contributions.sum(0)[3:], expected[3:], rtol=1e-9, atol=1e-12)
    # the exact translation Jacobian reproduces autograd
    T_corrected = SensorModelComputations.compute_poses_calib(scene.T_startend, row)
    R_s, R_e = T_corrected[0, :3, :3], T_corrected[1, :3, :3]
    a = scene.alpha[:, None, None]
    r_bar = (1.0 - a) * R_s + a * R_e
    v_o = result["ray_grads"][:, :3]
    exact_translation = (r_bar.transpose(-1, -2) @ v_o[:, :, None]).squeeze(-1)
    torch.testing.assert_close(exact_translation.sum(0), expected[:3], rtol=1e-9, atol=1e-12)
    # per pixel, the module's translation part is within the documented bound
    theta = so3_log(R_s.T @ R_e).norm()
    alpha = scene.alpha
    bound = (alpha * torch.sin(theta) - torch.sin(alpha * theta)).abs() + (
        alpha * (1.0 - torch.cos(theta)) - (1.0 - torch.cos(alpha * theta))
    ).abs()
    assert bound.max() <= theta**2 / 8.0 + 1e-12 and bound.max() < 1.0e-5
    error = (contributions[:, :3] - exact_translation).norm(dim=-1)
    assert (error <= bound * v_o.norm(dim=-1) * (1.0 + 1e-6) + 1e-15).all(), (error / v_o.norm(dim=-1) - bound).max()


def test_gradient_and_information_shapes_and_weights() -> None:
    gen = _generator(7)
    contributions = torch.randn(50, 6, generator=gen, dtype=DTYPE)
    weights = (torch.rand(50, generator=gen, dtype=DTYPE) > 0.3).to(DTYPE)
    gradient, information = gradient_and_information(contributions, weights, n_pixels=50)
    kept = contributions[weights > 0]
    torch.testing.assert_close(gradient, kept.sum(0))
    torch.testing.assert_close(information, 50.0 * kept.T @ kept)
    torch.testing.assert_close(information, information.T)
    assert torch.linalg.eigvalsh(information).min() > -1e-9


# --------------------------------------------------------------------------- #
# The step, damping, prior and trust region
# --------------------------------------------------------------------------- #


def _spd(gen: torch.Generator) -> torch.Tensor:
    a = torch.randn(6, 6, generator=gen, dtype=DTYPE)
    return a @ a.T + 0.5 * torch.eye(6, dtype=DTYPE)


def test_undamped_step_lands_on_the_minimum_of_a_quadratic() -> None:
    """f(x) = 1/2 x^T A x + b^T x with kappa H = A: one step with alpha 1, lambda 0 and no prior reaches -A^-1 b."""
    gen = _generator(8)
    curvature = _spd(gen)
    linear = torch.randn(6, generator=gen, dtype=DTYPE)
    kappa = 2.5
    delta = lm_step(linear, curvature / kappa, torch.zeros(6, 6, dtype=DTYPE), kappa=kappa, damping=0.0, alpha=1.0)
    minimum = -torch.linalg.solve(curvature, linear)
    torch.testing.assert_close(delta, minimum, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(curvature @ delta + linear, torch.zeros(6, dtype=DTYPE), atol=1e-10, rtol=0)


def test_damping_alpha_and_prior_shrink_the_step() -> None:
    gen = _generator(9)
    curvature = _spd(gen)
    linear = torch.randn(6, generator=gen, dtype=DTYPE)
    zero = torch.zeros(6, 6, dtype=DTYPE)
    norms = [
        lm_step(linear, curvature, zero, kappa=1.0, damping=damping, alpha=1.0).norm().item()
        for damping in (0.0, 0.1, 1.0, 10.0)
    ]
    assert all(later < earlier for earlier, later in zip(norms, norms[1:])), norms
    full = lm_step(linear, curvature, zero, kappa=1.0, damping=0.0, alpha=1.0)
    torch.testing.assert_close(lm_step(linear, curvature, zero, kappa=1.0, damping=0.0, alpha=0.7), 0.7 * full)
    with_prior = lm_step(linear, curvature, 5.0 * torch.eye(6, dtype=DTYPE), kappa=1.0, damping=0.0, alpha=1.0)
    assert with_prior.norm() < full.norm()


def test_prior_matrix_sizes() -> None:
    settings = PoseLMSettings(prior_translation_m=1e-3, prior_rotation_deg=0.01, prior_loss_scale=8e-3)
    prior = prior_matrix(settings, n_pixels=1000, device=torch.device("cpu"))
    expected = torch.tensor([8e-6 / 1e-6] * 3 + [8e-6 / math.radians(0.01) ** 2] * 3, dtype=DTYPE)
    torch.testing.assert_close(torch.diagonal(prior), expected)
    torch.testing.assert_close(prior, torch.diag(expected))


def _pinhole_frame(width: int = 64, height: int = 48, half_fov_deg: float = 10.0) -> tuple[torch.Tensor, float]:
    fx = (width / 2) / math.tan(math.radians(half_fov_deg))
    xs = (torch.arange(width, dtype=DTYPE) + 0.5 - width / 2) / fx
    ys = (torch.arange(height, dtype=DTYPE) + 0.5 - height / 2) / fx
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    directions = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1).reshape(-1, 3)
    return directions / directions.norm(dim=-1, keepdim=True), fx


def test_pixel_pitch_of_a_pinhole_grid() -> None:
    directions, fx = _pinhole_frame()
    pitch = pixel_pitch(directions, 64, 48)
    centre = pitch.reshape(48, 64)[24, 32]
    assert abs(centre.item() * fx - 1.0) < 1e-3  # one pixel is 1 / fx radians at the principal point


def test_pixel_motion_metric_matches_reprojected_motion() -> None:
    """sqrt(delta^T Q delta) is the RMS displacement of the pixels' surface points re-projected into the moved camera
    (narrow pinhole, so the local pitch is nearly uniform), half the pixels without a surface (rotation only)."""
    gen = _generator(11)
    width, height = 64, 48
    directions, fx = _pinhole_frame(width, height)
    ranges = 5.0 + 30.0 * torch.rand(width * height, generator=gen, dtype=DTYPE)
    has_surface = torch.rand(width * height, generator=gen, dtype=DTYPE) > 0.5
    inv_z = torch.where(has_surface, 1.0 / ranges, torch.zeros_like(ranges))
    metric = pixel_motion_metric(directions, inv_z, pixel_pitch(directions, width, height))
    delta = torch.tensor([0.004, -0.002, 0.01, 2e-4, -1e-4, 3e-4], dtype=DTYPE)
    rotation = so3_exp(delta[3:])
    points = directions * ranges[:, None]
    moved = (points - delta[:3]) @ rotation  # R^T (P - tau) for each row
    far = directions @ rotation  # points at infinity move with the rotation only
    moved = torch.where(has_surface[:, None], moved, far)
    before = directions[:, :2] / directions[:, 2:] * fx
    after = moved[:, :2] / moved[:, 2:] * fx
    measured = ((after - before) ** 2).sum(-1).mean().sqrt()
    predicted = torch.sqrt(delta @ metric @ delta)
    assert abs(predicted.item() / measured.item() - 1.0) < 0.04, (predicted.item(), measured.item())


def test_trust_region_clips_only_above_the_limit() -> None:
    directions, _ = _pinhole_frame(32, 24)
    inv_z = torch.full((32 * 24,), 0.1, dtype=DTYPE)
    metric = pixel_motion_metric(directions, inv_z, pixel_pitch(directions, 32, 24))
    big = torch.tensor([0.5, 0.0, 0.0, 0.0, 0.02, 0.0], dtype=DTYPE)  # several pixels
    clipped, scale, rms = trust_region(big, metric, 1.0)
    assert scale.item() < 1.0
    torch.testing.assert_close(rms, torch.tensor(1.0, dtype=DTYPE), rtol=1e-12, atol=0)
    torch.testing.assert_close(
        torch.sqrt(clipped @ metric @ clipped), torch.tensor(1.0, dtype=DTYPE), rtol=1e-12, atol=0
    )
    torch.testing.assert_close(clipped / clipped.norm(), big / big.norm())
    small = 1e-4 * big
    unclipped, scale_small, _ = trust_region(small, metric, 1.0)
    assert scale_small.item() == 1.0
    torch.testing.assert_close(unclipped, small, atol=0, rtol=0)
    zero, scale_zero, rms_zero = trust_region(torch.zeros(6, dtype=DTYPE), metric, 0.5)
    assert scale_zero.item() == 1.0 and rms_zero.item() == 0.0 and not zero.any()


def test_inverse_range_uses_the_opacity_weighted_distance() -> None:
    distance = torch.tensor([5.0, 2.0, 0.0, 3.0], dtype=DTYPE)
    opacity = torch.tensor([1.0, 0.5, 0.9, 0.2], dtype=DTYPE)
    inv = inverse_range(distance, opacity, min_opacity=0.5)
    torch.testing.assert_close(inv, torch.tensor([1 / 5.0, 1 / 4.0, 0.0, 0.0], dtype=DTYPE))


# --------------------------------------------------------------------------- #
# The stash and the full update
# --------------------------------------------------------------------------- #


def _stash_for(scene: _Scene, row: torch.Tensor, gen: torch.Generator, *, sky_fraction: float = 0.0) -> PoseLMStash:
    result = _rays_and_gradients(scene, row, rolling=True, gen=gen)
    n = scene.width * scene.height
    stash = PoseLMStash(
        unique_frame_idx=3,
        width=scene.width,
        height=scene.height,
        rays=result["rays"],
        rotations_xyzw=so3_matrix_to_quat(result["rotations"], unbatch=False),
    )
    stash.receive_gradient(result["ray_grads"])
    opacity = torch.ones(n, dtype=DTYPE)
    opacity[torch.rand(n, generator=gen, dtype=DTYPE) < sky_fraction] = 0.0
    stash.attach_render((scene.ranges * opacity).reshape(scene.height, scene.width), opacity)
    return stash


def test_lm_update_from_stash_end_to_end() -> None:
    gen = _generator(12)
    scene = _scene(gen, rolling_deg=0.3)
    row = _canonical_row(gen)
    stash = _stash_for(scene, row, gen, sky_fraction=0.25)
    settings = PoseLMSettings(trust_region_px=1.0, trust_region_px_early=0.5)
    update = lm_update_from_stash(row, stash, settings, alpha=0.7, early=False)
    assert torch.isfinite(update.new_row).all() and update.new_row.dtype == row.dtype
    assert update.rms_px.item() <= 1.0 + 1e-9
    assert stash.opacity is not None and stash.ray_grads is not None
    n_surface = int((stash.opacity >= 0.5).sum())
    assert int(update.n_used_pixels) == n_surface
    # the written row is the composition of the applied step
    torch.testing.assert_close(update.new_row, compose_row(row, update.delta), atol=0, rtol=0)
    # early visits use the tighter trust region
    early = lm_update_from_stash(row, stash, settings, alpha=0.7, early=True)
    assert early.rms_px.item() <= 0.5 + 1e-9
    # the step agrees with the stand-alone pieces
    contributions = tangent_contributions(stash.rays, stash.ray_grads, stash.rotations_xyzw)
    weights = (stash.opacity >= 0.5).to(DTYPE)
    gradient, information = gradient_and_information(contributions, weights, stash.n_pixels)
    torch.testing.assert_close(update.gradient, gradient)
    expected = lm_step(
        gradient,
        information,
        prior_matrix(settings, stash.n_pixels, torch.device("cpu")),
        kappa=settings.kappa,
        damping=settings.damping,
        alpha=0.7,
    )
    torch.testing.assert_close(update.delta_unclipped, expected)
    # keeping the sky pixels uses every pixel
    all_pixels = lm_update_from_stash(row, stash, PoseLMSettings(drop_sky=False), alpha=0.7, early=False)
    assert int(all_pixels.n_used_pixels) == stash.n_pixels


def test_stash_refuses_inconsistent_inputs() -> None:
    n = 6
    rays = torch.zeros(n, 6, dtype=DTYPE)
    quats = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * n, dtype=DTYPE)
    with pytest.raises(ValueError, match="rays have shape"):
        PoseLMStash(unique_frame_idx=0, width=4, height=2, rays=rays, rotations_xyzw=torch.zeros(8, 4))
    stash = PoseLMStash(unique_frame_idx=0, width=3, height=2, rays=rays, rotations_xyzw=quats)
    with pytest.raises(RuntimeError, match="incomplete"):
        lm_update_from_stash(torch.zeros(9, dtype=DTYPE), stash, PoseLMSettings(), alpha=1.0, early=False)
    with pytest.raises(RuntimeError, match="ray gradient shape"):
        stash.receive_gradient(torch.zeros(n, 3, dtype=DTYPE))
    stash.receive_gradient(torch.zeros(n, 6, dtype=DTYPE))
    with pytest.raises(RuntimeError, match="second gradient"):
        stash.receive_gradient(torch.zeros(n, 6, dtype=DTYPE))
    with pytest.raises(RuntimeError, match="rendered distance has 5 elements"):
        stash.attach_render(torch.zeros(5, dtype=DTYPE), torch.zeros(6, dtype=DTYPE))
    stash.attach_render(torch.zeros(2, 3, dtype=DTYPE), torch.zeros(2, 3, dtype=DTYPE))
    assert stash.complete
    with pytest.raises(RuntimeError, match="attached twice"):
        stash.attach_render(torch.zeros(6, dtype=DTYPE), torch.zeros(6, dtype=DTYPE))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"kappa": 0.0}, "kappa"),
        ({"damping": -1.0}, "damping"),
        ({"prior_translation_m": 0.0}, "prior_translation_m"),
        ({"prior_rotation_deg": float("inf")}, "prior_rotation_deg"),
        ({"prior_loss_scale": 0.0}, "prior_loss_scale"),
        ({"trust_region_px": 0.0}, "trust_region_px"),
        ({"min_opacity": 1.0}, "min_opacity"),
    ],
)
def test_settings_refuse_bad_values(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PoseLMSettings(**kwargs)  # type: ignore[arg-type]


def test_rotation_6d_inert_entries_do_not_move_the_rotation() -> None:
    """The three first-order-inert entries of the 6-D part (row entries 3, 6, 7) leave the rotation unchanged to first
    order; the live ones map to the rotation vector (-d5, d2, -d1)."""
    d6 = torch.zeros(6, dtype=DTYPE, requires_grad=True)
    jacobian = torch.autograd.functional.jacobian(lambda x: rotation_6d_to_matrix(x).reshape(-1), d6)
    assert isinstance(jacobian, torch.Tensor)
    for inert in (0, 3, 4):
        assert jacobian[:, inert].abs().max() < 1e-12
    eps = 1e-7
    for index, (axis, sign) in {1: (2, -1.0), 2: (1, 1.0), 5: (0, -1.0)}.items():
        d = torch.zeros(6, dtype=DTYPE)
        d[index] = eps
        omega = so3_log(rotation_6d_to_matrix(d))
        expected = torch.zeros(3, dtype=DTYPE)
        expected[axis] = sign * eps
        torch.testing.assert_close(omega, expected, atol=1e-13, rtol=0)


# --------------------------------------------------------------------------- #
# Non-finite guard
# --------------------------------------------------------------------------- #


def test_non_finite_gradients_leave_the_row_unchanged() -> None:
    gen = _generator(14)
    scene = _scene(gen, rolling_deg=0.2)
    row = _canonical_row(gen)
    row[[3, 6, 7]] += 0.01  # non-canonical: an applied zero step would still rewrite it
    stash = _stash_for(scene, row, gen)
    assert stash.ray_grads is not None
    stash.ray_grads[5, 2] = float("nan")
    update = lm_update_from_stash(row, stash, PoseLMSettings(), alpha=0.7, early=False)
    assert not bool(update.finite)
    assert torch.equal(update.new_row, row)
    assert not update.delta.any() and float(update.rms_px) == 0.0


def test_non_finite_pitch_leaves_the_row_unchanged() -> None:
    gen = _generator(15)
    scene = _scene(gen)
    row = _canonical_row(gen)
    stash = _stash_for(scene, row, gen)
    stash.rays[0, 3:] = float("inf")
    update = lm_update_from_stash(row, stash, PoseLMSettings(), alpha=0.7, early=False)
    assert not bool(update.finite) and torch.equal(update.new_row, row)


def test_a_finite_update_reports_finite() -> None:
    gen = _generator(16)
    scene = _scene(gen, rolling_deg=0.2)
    row = _canonical_row(gen)
    update = lm_update_from_stash(row, _stash_for(scene, row, gen), PoseLMSettings(), alpha=0.7, early=False)
    assert bool(update.finite) and not torch.equal(update.new_row, row)


def test_singular_solve_gives_a_non_finite_step() -> None:
    zero = torch.zeros(6, 6, dtype=DTYPE)
    delta = lm_step(torch.ones(6, dtype=DTYPE), zero, zero, kappa=1.0, damping=0.0, alpha=1.0)
    assert not torch.isfinite(delta).any()


def test_trust_region_clips_a_non_finite_rms_to_zero() -> None:
    metric = torch.eye(6, dtype=DTYPE)
    metric[0, 0] = float("nan")
    step, scale, rms = trust_region(torch.ones(6, dtype=DTYPE), metric, 1.0)
    assert not step.any() and float(scale) == 0.0 and float(rms) == 0.0
    step, scale, _ = trust_region(torch.full((6,), float("nan"), dtype=DTYPE), torch.eye(6, dtype=DTYPE), 1.0)
    assert not step.any() and float(scale) == 0.0


# --------------------------------------------------------------------------- #
# Convention end to end
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rolling_deg", [0.0, 0.5])
def test_exact_gauss_newton_step_through_compose_row_lands_on_a_known_perturbation(rolling_deg: float) -> None:
    """A synthetic frame whose rays are moved by a known rigid camera-space perturbation of the row. The residual is
    the rays' offset from the truth's rays (0.5 |x_p(xi) - x_p*|^2); g comes from the module's per-pixel tangent
    mapping, H is the exact Gauss-Newton matrix sum_p J_p^T J_p from the per-pixel Jacobians, the step is lm_step with
    P = 0 and lambda = 0, written back with compose_row. Lands within 1 percent of the truth: the tangent of g, the sign
    of the step and compose_row's convention agree."""
    gen = _generator(20)
    scene = _scene(gen, rolling_deg=rolling_deg)
    r_true = _canonical_row(gen)
    truth = torch.tensor(
        [0.004, -0.002, 0.003, math.radians(0.05), math.radians(-0.03), math.radians(0.04)], dtype=DTYPE
    )
    r_perturbed = compose_row(r_true, truth)

    def rays_at(row: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        exp = torch.cat(
            (torch.cat((so3_exp(xi[3:]), xi[:3, None]), dim=1), torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=DTYPE))
        )
        T_corrected = SensorModelComputations.compute_poses_calib(scene.T_startend, row) @ exp
        rotations, translations = _per_pixel_poses(scene, T_corrected, rolling_deg > 0.0)
        directions = (rotations @ scene.directions_camera[:, :, None]).squeeze(-1)
        return torch.cat((translations, directions), dim=-1)

    zero = torch.zeros(6, dtype=DTYPE)
    target = rays_at(r_true, zero).detach()
    rays = rays_at(r_perturbed, zero).detach()
    residual = rays - target  # dL/drays for L = 0.5 |rays - target|^2
    jacobian = torch.autograd.functional.jacobian(lambda xi: rays_at(r_perturbed, xi).reshape(-1), zero)
    assert isinstance(jacobian, torch.Tensor)
    gauss_newton = jacobian.T @ jacobian
    T_corrected = SensorModelComputations.compute_poses_calib(scene.T_startend, r_perturbed)
    rotations, _ = _per_pixel_poses(scene, T_corrected, rolling_deg > 0.0)
    gradient = tangent_contributions(rays, residual, so3_matrix_to_quat(rotations, unbatch=False)).sum(0)
    torch.testing.assert_close(gradient, jacobian.T @ residual.reshape(-1), rtol=1e-4, atol=1e-12)
    step = lm_step(gradient, gauss_newton, torch.zeros(6, 6, dtype=DTYPE), kappa=1.0, damping=0.0, alpha=1.0)
    landed = compose_row(r_perturbed, step)
    r0, t0 = row_to_rotation_translation(r_true)
    r1, t1 = row_to_rotation_translation(landed)
    remaining = torch.cat((r0.T @ (t1 - t0), so3_log(r0.T @ r1)))
    assert remaining.norm() <= 0.01 * truth.norm(), (remaining, truth)
    # and the step points the other way from the perturbation (the sign)
    assert float(step @ truth) < 0.0


def test_gradient_and_information_matches_the_float64_matrix_product() -> None:
    """The per-pixel-product form (fast on GPUs with slow float64 units) equals the float64 GEMM it replaced."""
    generator = torch.Generator().manual_seed(7)
    n = 20_000
    contributions = torch.randn(n, 6, generator=generator) * 1.0e-6
    weights = (torch.rand(n, generator=generator) > 0.3).to(torch.float32)
    gradient, information = gradient_and_information(contributions, weights, n)
    g64 = contributions.to(torch.float64)
    w64 = weights.to(torch.float64)
    expected_gradient = (g64 * w64[:, None]).sum(0)
    expected_information = float(n) * ((g64 * w64[:, None]).T @ g64)
    assert gradient.dtype == torch.float64 and information.dtype == torch.float64
    torch.testing.assert_close(gradient, expected_gradient, rtol=1.0e-6, atol=0.0)
    scale = float(expected_information.diagonal().max())
    torch.testing.assert_close(information, expected_information, rtol=1.0e-5, atol=1.0e-6 * scale)
    torch.testing.assert_close(information, information.T, rtol=0.0, atol=0.0)


# --------------------------------------------------------------------------- #
# Reductions dispatch: the torch functions on the CPU, the fused CUDA pass on GPU stashes
# --------------------------------------------------------------------------- #


def test_cpu_stashes_use_the_torch_reductions(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the CPU "auto" and "torch" pick the torch functions, also with the environment forcing torch; "fused" and
    unknown choices or environment values are refused; the CUDA extension is never loaded."""
    gen = _generator(30)
    scene = _scene(gen)
    row = _canonical_row(gen)
    stash = _stash_for(scene, row, gen)
    monkeypatch.delenv(REDUCTIONS_ENV, raising=False)
    assert select_reductions(stash) == "torch" and select_reductions(stash, "torch") == "torch"
    with pytest.raises(ValueError, match="needs a CUDA stash"):
        select_reductions(stash, "fused")
    with pytest.raises(ValueError, match="unknown choice"):
        select_reductions(stash, "kernel")  # type: ignore[arg-type]
    monkeypatch.setenv(REDUCTIONS_ENV, "torch")
    assert select_reductions(stash) == "torch"
    monkeypatch.setenv(REDUCTIONS_ENV, "auto")
    assert select_reductions(stash) == "torch"
    monkeypatch.setenv(REDUCTIONS_ENV, "fused")
    with pytest.raises(ValueError, match=REDUCTIONS_ENV):
        select_reductions(stash)
    monkeypatch.delenv(REDUCTIONS_ENV)
    update = lm_update_from_stash(row, stash, PoseLMSettings(), alpha=0.7, early=False)
    assert update.reductions == "torch"
    assert "nurec.libs.pose_lm.libpose_lm_cuda_cc" not in sys.modules


@pytest.mark.parametrize("drop_sky", [True, False])
def test_torch_reductions_are_the_pieces(drop_sky: bool) -> None:
    """torch_reductions is exactly the stand-alone functions (bitwise), with the count and the finite flag."""
    gen = _generator(31)
    scene = _scene(gen, rolling_deg=0.3)
    row = _canonical_row(gen)
    stash = _stash_for(scene, row, gen, sky_fraction=0.3)
    assert stash.ray_grads is not None and stash.distance is not None and stash.opacity is not None
    settings = PoseLMSettings(drop_sky=drop_sky)
    sums = torch_reductions(stash, settings)
    contributions = tangent_contributions(stash.rays, stash.ray_grads, stash.rotations_xyzw)
    inv_z = inverse_range(stash.distance, stash.opacity, settings.min_opacity)
    weights = (inv_z > 0.0).to(DTYPE) if drop_sky else torch.ones_like(inv_z)
    gradient, information = gradient_and_information(contributions, weights, stash.n_pixels)
    directions_camera = rotate_by_quaternion(stash.rotations_xyzw, stash.rays[:, 3:], inverse=True)
    metric = pixel_motion_metric(directions_camera, inv_z, pixel_pitch(stash.rays[:, 3:], scene.width, scene.height))
    assert torch.equal(sums.gradient, gradient) and torch.equal(sums.information, information)
    assert torch.equal(sums.metric, metric)
    expected_count = int((stash.opacity >= 0.5).sum()) if drop_sky else stash.n_pixels
    assert int(sums.n_used_pixels) == expected_count and sums.n_used_pixels.dtype == torch.int64
    assert bool(sums.finite) and sums.backend == "torch"
    assert stash_reductions(stash, settings).backend == "torch"


def test_torch_reductions_flag_a_non_finite_sky_gradient() -> None:
    """A NaN gradient on a dropped sky pixel still makes g non-finite (0 * NaN), so the step is refused, as before."""
    gen = _generator(32)
    scene = _scene(gen)
    row = _canonical_row(gen)
    stash = _stash_for(scene, row, gen, sky_fraction=0.5)
    assert stash.ray_grads is not None and stash.opacity is not None
    sky = int(torch.nonzero(stash.opacity < 0.5)[0, 0])
    stash.ray_grads[sky, 4] = float("nan")
    assert not bool(torch_reductions(stash, PoseLMSettings()).finite)
    update = lm_update_from_stash(row, stash, PoseLMSettings(), alpha=0.7, early=False)
    assert not bool(update.finite) and torch.equal(update.new_row, row)


# --------------------------------------------------------------------------- #
# Tail dispatch and the in-place step: the torch tail on the CPU, the kernel tail after fused reductions
# --------------------------------------------------------------------------- #


def test_select_tail_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """ "auto" picks the kernel tail exactly after fused reductions, unless NUREC_POSE_LM_TAIL=torch; "kernel" after
    torch reductions, unknown choices and environment values are refused."""
    monkeypatch.delenv(TAIL_ENV, raising=False)
    assert select_tail("fused") == "kernel" and select_tail("fused", "kernel") == "kernel"
    assert select_tail("torch") == "torch"
    assert select_tail("fused", "torch") == "torch"
    with pytest.raises(ValueError, match="runs after the fused reductions"):
        select_tail("torch", "kernel")
    with pytest.raises(ValueError, match="unknown choice"):
        select_tail("fused", "fused")  # type: ignore[arg-type]
    monkeypatch.setenv(TAIL_ENV, "torch")
    assert select_tail("fused") == "torch" and select_tail("fused", "kernel") == "kernel"
    monkeypatch.setenv(TAIL_ENV, "auto")
    assert select_tail("fused") == "kernel"
    monkeypatch.setenv(TAIL_ENV, "kernel")
    with pytest.raises(ValueError, match=TAIL_ENV):
        select_tail("fused")


def test_cpu_updates_use_the_torch_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the CPU the update runs the torch tail and says so; asking for the kernel tail is refused; the CUDA extension
    is never loaded."""
    monkeypatch.delenv(TAIL_ENV, raising=False)
    gen = _generator(40)
    scene = _scene(gen)
    row = _canonical_row(gen)
    stash = _stash_for(scene, row, gen)
    update = lm_update_from_stash(row, stash, PoseLMSettings(), alpha=0.7, early=False)
    assert (update.reductions, update.tail) == ("torch", "torch")
    with pytest.raises(ValueError, match="runs after the fused reductions"):
        lm_update_from_stash(row, stash, PoseLMSettings(), alpha=0.7, early=False, tail="kernel")
    assert "nurec.libs.pose_lm.libpose_lm_cuda_cc" not in sys.modules


@pytest.mark.parametrize("non_finite", [False, True])
def test_in_place_step_is_the_optimizer_sequence(non_finite: bool) -> None:
    """lm_step_row_in_place on the CPU is, bitwise, the update with early = visits < early_visits followed by the row
    write, visits += finite and skipped += not finite (the torch tail's write-back)."""
    gen = _generator(41)
    scene = _scene(gen, rolling_deg=0.2)
    row = _canonical_row(gen).to(torch.float32)
    stash = _stash_for(scene, row.to(DTYPE), gen, sky_fraction=0.2)
    assert stash.ray_grads is not None
    if non_finite:
        stash.ray_grads[3, 4] = float("nan")
    settings = PoseLMSettings(early_visits=2)
    parameter = torch.zeros(4, 9, dtype=torch.float32)
    parameter[2] = row
    visits = torch.tensor([0, 5, 1, 0], dtype=torch.int64)
    skipped = torch.tensor(3, dtype=torch.int64)
    expected = lm_update_from_stash(row, stash, settings, alpha=0.6, early=torch.tensor(True))
    expected_parameter = parameter.clone()
    expected_parameter[2] = expected.new_row
    update = lm_step_row_in_place(PoseLMRowState(parameter, 2, visits, skipped), stash, settings, alpha=0.6)
    assert (update.reductions, update.tail) == ("torch", "torch")
    for name in ("new_row", "delta", "delta_unclipped", "trust_scale", "rms_px", "finite"):
        torch.testing.assert_close(getattr(update, name), getattr(expected, name), rtol=0, atol=0, equal_nan=True)
    assert torch.equal(parameter, expected_parameter)
    assert visits.tolist() == [0, 5, 1 if non_finite else 2, 0] and int(skipped) == (4 if non_finite else 3)
    assert bool(update.finite) != non_finite
    assert "nurec.libs.pose_lm.libpose_lm_cuda_cc" not in sys.modules


def test_in_place_step_refuses_what_it_cannot_do() -> None:
    gen = _generator(42)
    scene = _scene(gen)
    row = _canonical_row(gen)
    stash = _stash_for(scene, row, gen)
    parameter = torch.zeros(3, 9, dtype=DTYPE)
    visits = torch.zeros(3, dtype=torch.int64)
    skipped = torch.zeros((), dtype=torch.int64)
    with pytest.raises(ValueError, match="outside the 3 pose offsets"):
        lm_step_row_in_place(PoseLMRowState(parameter, 3, visits, skipped), stash, PoseLMSettings(), alpha=0.7)
    with pytest.raises(ValueError, match="visits must be int64"):
        lm_step_row_in_place(
            PoseLMRowState(parameter, 0, visits.to(torch.float32), skipped), stash, PoseLMSettings(), alpha=0.7
        )
    with pytest.raises(ValueError, match="skipped_non_finite must be an int64 scalar"):
        lm_step_row_in_place(
            PoseLMRowState(parameter, 0, visits, skipped.reshape(1)), stash, PoseLMSettings(), alpha=0.7
        )
    with pytest.raises(ValueError, match="pose offsets have shape"):
        lm_step_row_in_place(PoseLMRowState(parameter[:, :6], 0, visits, skipped), stash, PoseLMSettings(), alpha=0.7)
