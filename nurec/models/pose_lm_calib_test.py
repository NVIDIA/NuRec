# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU test of the pose-LM ray stash on the real camera view geometry. NEEDS A GPU: the world rays come
from the sensor kernels, which run on CUDA only; skipped without one.

Checks, on a real camera frame of the small clip:
- with the stash off the view geometry builds the rays exactly as before (bit-identical rays with the stash on);
- the stash records the frame; the per-pixel rotations are the kernel's camera-to-world rotations as XYZW quaternions:
  R_p^T d_p is the same camera ray for two frames of the camera whose poses differ by 10 degrees, which the transposed
  rotation or a WXYZ reading would not give;
- the backward hook sees the per-pixel ray gradients, and J^T sum_p g_p equals autograd's gradient of the pose offset
  for a loss on the rays (this checks the tangent mapping on the real kernel);
- FreePoseCalib.configure_optimizers binds a PoseLM optimizer to the camera view geometry's stash and turns it on;
- a PoseLM resumed from its state dict on the production path (fused reductions, in-place kernel tail, side stream)
  continues exactly as an uninterrupted run (synthetic stashes, no clip needed).
"""

from __future__ import annotations

import math

from pathlib import Path
from typing import Any, cast

import pytest
import torch

from python.runfiles import runfiles

from nurec.config.model import CalibConfig
from nurec.config.parse import parse_typed_config
from nurec.config.trainer import TrainerConfig
from nurec.datasets import make as make_dataset
from nurec.datasets.ncore import NCORETrainDataset
from nurec.datasets.summary import DataSourceSummary
from nurec.models.calib import BaseCalib, FreePoseCalib
from nurec.utils.batch import CameraFreePoseViewGeometry, DataBatch, RectSubsampled, RenderingData
from nurec.utils.geometry import matrix_to_rotation_6d, so3_matrix_to_quat
from nurec.utils.misc import unpack_optional
from nurec.utils.optim import PoseLM
from nurec.utils.pose_lm import (
    PoseLMStash,
    rotate_by_quaternion,
    row_to_rotation_translation,
    so3_exp,
    tangent_contributions,
)


RUNFILES = runfiles.Create()
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the sensor ray kernels need a GPU")

_TESTDATA_CONFIG_DIR = Path(__file__).resolve().parent / "testdata"


def _trainer_config() -> TrainerConfig:
    return TrainerConfig(
        max_epochs=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        precision=32,
    )


def _calib_config(optimizer: dict[str, Any], *, lidar: bool) -> CalibConfig:
    return CalibConfig.model_validate(
        {
            "name": "free-pose-calib",
            "start_global_step": 0,
            "enable_torch_compile": False,
            "lidar": {"enabled": lidar},
            "camera": {"enabled": True},
            "optimizer": optimizer,
        }
    )


_ADAM = {"name": "fused_adam", "args": {"lr": 1.0e-4, "eps": 1.0e-15, "betas": [0.9, 0.99], "weight_decay": 1.0e-6}}


@pytest.fixture
def train_dataset() -> NCORETrainDataset:
    path = Path(RUNFILES.Rlocation("test_data_ncore_v4/clipgt-9048443e-c482-4228-8326-5b3dff3be711.json"))
    if not path.exists():
        raise AssertionError(f"Test dataset not found: {path}")
    config = parse_typed_config(
        str(_TESTDATA_CONFIG_DIR / "apps/test_app_config"),
        [
            f'dataset.path="{path}"',
            "dataset.name=ncore",
            "dataset.n_samples_per_epoch=2",
            "dataset.camera_ids=[camera_front_wide_120fov]",
            "dataset.lidar_ids=[lidar_gt_top_p128]",
            "dataset.samplers.batch_sampler.camera_pixel_sampler.subsample=2",
            "dataset.show_progress_bars=False",
            "dataset.n_val_image_subsample=2",
            "out_dir=/doesnt/matter",
        ],
    )
    return cast(NCORETrainDataset, make_dataset(config.dataset.name, config, split="train"))


def _make_calib(train_dataset: NCORETrainDataset, calib_config: CalibConfig) -> FreePoseCalib:
    calib = BaseCalib.factory(
        name=calib_config.name,
        config=calib_config,
        trainer_config=_trainer_config(),
        datasource=DataSourceSummary.from_datasource(train_dataset.datasource),
    )
    assert isinstance(calib, FreePoseCalib)
    return calib


@pytest.fixture
def camera_calib(train_dataset: NCORETrainDataset) -> tuple[FreePoseCalib, DataBatch, DataBatch]:
    cameras = [
        train_dataset.get_camera_data_batch(
            sensor_id="camera_front_wide_120fov",
            sensor_frame_idx=frame,
            sampled_pixels=RectSubsampled.from_subsample(
                width=240, height=135, subsample_factor=2.0, original_width=480, original_height=270
            ),
        )
        for frame in (2, 4)
    ]
    device = torch.device("cuda")
    calib = _make_calib(train_dataset, _calib_config(_ADAM, lidar=True)).to(device)
    geometry = unpack_optional(calib.camera_view_geometry)
    embeds = unpack_optional(geometry.embeds)
    with torch.no_grad():  # a nonzero, non-canonical correction on every row
        embeds.weight.copy_(
            1e-3 * torch.randn(embeds.weight.shape, generator=torch.Generator().manual_seed(0)).to(device)
        )
    return (
        calib,
        DataBatch(camera=cameras[0], lidar=None).to(device=device),
        DataBatch(camera=cameras[1], lidar=None).to(device=device),
    )


def test_configure_optimizers_binds_pose_lm_to_the_camera_stash(train_dataset: NCORETrainDataset) -> None:
    """A pose_lm calibration optimizer is a PoseLM over the camera pose offsets, bound to the geometry's stash, which
    configure_optimizers turns on; with Adam the stash stays off."""
    calib = _make_calib(train_dataset, _calib_config({"name": "pose_lm"}, lidar=False))
    geometry = unpack_optional(calib.camera_view_geometry)
    assert geometry.pose_lm_stash_enabled is False
    optimizers = calib.configure_optimizers()
    assert len(optimizers) == 1
    optimizer = optimizers[0]["optimizer"]
    assert isinstance(optimizer, PoseLM)
    assert optimizer.parameter is unpack_optional(geometry.embeds).weight
    assert optimizer.settings.kappa == 8.0
    assert geometry.pose_lm_stash_enabled is True
    assert optimizer.step() is None  # bound, nothing stashed: a no-op

    adam = _make_calib(train_dataset, _calib_config(_ADAM, lidar=True))
    adam.configure_optimizers()
    assert unpack_optional(adam.camera_view_geometry).pose_lm_stash_enabled is False


def test_stash_off_and_on_give_identical_rays(camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch]) -> None:
    calib, batch, _ = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    assert geometry.pose_lm_stash_enabled is False and geometry.pose_lm_stash is None
    rays_off = unpack_optional(calib(batch).camera).rays.detach().clone()
    assert geometry.pose_lm_stash is None
    geometry.pose_lm_stash_enabled = True
    rays_on = unpack_optional(calib(batch).camera).rays.detach().clone()
    assert torch.equal(rays_off, rays_on)
    assert geometry.pose_lm_stash is not None


def test_hook_gradients_map_to_the_row_gradient(camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch]) -> None:
    """The stash builds the pose chain without autograd, so the row gradient it is compared with comes from the same
    frame and loss with the stash off, where the chain is attached (as for the Adam calibration)."""
    calib, batch, _ = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    geometry.pose_lm_stash_enabled = True
    embeds = unpack_optional(geometry.embeds)
    rendering = unpack_optional(calib(batch).camera)
    stash = unpack_optional(geometry.pose_lm_stash)
    frame = batch.camera.meta[0].unique_frame_idx  # type: ignore[union-attr]
    assert stash.unique_frame_idx == frame
    assert (stash.height, stash.width) == tuple(rendering.rays.shape[1:3])

    weights = torch.randn(rendering.rays.shape, generator=torch.Generator().manual_seed(1)).to(rendering.rays.device)
    loss = (weights * rendering.rays).sum() + 0.5 * (rendering.rays**2).sum()
    loss.backward()
    assert stash.ray_grads is not None
    torch.testing.assert_close(stash.ray_grads.reshape(rendering.rays.shape), weights + rendering.rays.detach())
    detached = embeds.weight.grad is None  # not narrowed by mypy: the attached backward below sets it
    assert detached, "the recorded frame's pose chain is detached"

    geometry.pose_lm_stash_enabled = False
    attached = unpack_optional(calib(batch).camera)
    assert torch.equal(attached.rays.detach(), rendering.rays.detach())
    ((weights * attached.rays).sum() + 0.5 * (attached.rays**2).sum()).backward()

    summed = tangent_contributions(stash.rays.double(), stash.ray_grads.double(), stash.rotations_xyzw.double()).sum(0)
    row = embeds.weight[frame].detach().double()
    rotation, translation = row_to_rotation_translation(row)

    def tangent(candidate: torch.Tensor) -> torch.Tensor:
        r_c, t_c = row_to_rotation_translation(candidate)
        relative = rotation.T @ r_c
        omega = 0.5 * torch.stack(
            (relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1])
        )
        return torch.cat((rotation.T @ (t_c - translation), omega))

    jacobian = cast(torch.Tensor, torch.autograd.functional.jacobian(tangent, row))
    row_grad = unpack_optional(embeds.weight.grad)[frame].double()
    mapped = jacobian.T @ summed
    # float32 rays and kernels: compare relative to the gradient's size
    assert (mapped - row_grad).norm() <= 1e-3 * row_grad.norm(), (mapped, row_grad)
    others = unpack_optional(embeds.weight.grad).clone()
    others[frame] = 0
    assert not others.any(), "only the rendered frame's row receives a gradient"

    taken = geometry.take_pose_lm_stash()
    assert taken is stash and geometry.pose_lm_stash is None


def test_per_pixel_rotations_are_camera_to_world_xyzw(
    camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch],
) -> None:
    """R_p^T d_p is the pixel's camera ray, the same for every frame of the camera. Frame 4's correction is set to a
    10 degree rotation, so the two frames' rotations differ by about 10 degrees: the right convention maps both frames'
    world directions to the same camera rays, the transposed rotation and the WXYZ reading do not."""
    calib, first, second = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    geometry.pose_lm_stash_enabled = True
    embeds = unpack_optional(geometry.embeds)
    second_frame = second.camera.meta[0].unique_frame_idx  # type: ignore[union-attr]
    axis = torch.tensor([0.3, -0.8, 0.5], dtype=torch.float64)
    with torch.no_grad():
        turn = so3_exp(axis / axis.norm() * math.radians(10.0))
        embeds.weight[second_frame, 3:] = matrix_to_rotation_6d(turn).to(embeds.weight)
    stashes = []
    for batch in (first, second):
        calib(batch)
        stashes.append(unpack_optional(geometry.take_pose_lm_stash()))
    q_first, q_second = (stash.rotations_xyzw.double() for stash in stashes)
    d_first, d_second = (stash.rays[:, 3:].double() for stash in stashes)
    camera_first = rotate_by_quaternion(q_first, d_first, inverse=True)
    camera_second = rotate_by_quaternion(q_second, d_second, inverse=True)
    torch.testing.assert_close(camera_first, camera_second, atol=2e-5, rtol=0)
    transposed = (rotate_by_quaternion(q_first, d_first) - rotate_by_quaternion(q_second, d_second)).norm(dim=-1)
    assert transposed.median() > 0.05, "the transposed rotation would also match: the check does not discriminate"
    wxyz_first, wxyz_second = (q.roll(-1, dims=-1) for q in (q_first, q_second))  # read (w, x, y, z) as (x, y, z, w)
    swapped = (
        rotate_by_quaternion(wxyz_first, d_first, inverse=True)
        - rotate_by_quaternion(wxyz_second, d_second, inverse=True)
    ).norm(dim=-1)
    assert swapped.median() > 0.05, "a WXYZ reading would also match: the check does not discriminate"


def test_stash_not_recorded_without_gradients(camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch]) -> None:
    calib, batch, _ = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    geometry.pose_lm_stash_enabled = True
    with torch.no_grad():
        calib(batch)
    assert geometry.pose_lm_stash is None
    unpack_optional(geometry.embeds).weight.requires_grad_(False)
    calib(batch)
    assert geometry.pose_lm_stash is None


def test_several_frames_are_refused_only_when_they_would_be_recorded(
    camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch],
) -> None:
    """The stash holds one frame, so a batch of several camera frames is refused when its frames would be recorded
    (grad mode, the calibration applied, trained rows); a render that records nothing may carry several: no grad mode
    (validation, test, export), the calibration skipped, or frozen rows (before start_global_step)."""
    calib, batch, other = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    embeds = unpack_optional(geometry.embeds)
    geometry.pose_lm_stash_enabled = True
    cameras = [unpack_optional(batch.camera), unpack_optional(other.camera)]
    two = DataBatch(camera=DataBatch.Camera.collate_fn(cameras, device=torch.device("cuda")), lidar=None)
    with torch.no_grad():
        calib(two)
    calib(two, skip_calib=True)
    embeds.weight.requires_grad_(False)
    calib(two)
    embeds.weight.requires_grad_(True)
    assert geometry.pose_lm_stash is None
    with pytest.raises(RuntimeError, match="the pose-LM ray stash holds one frame per step, the batch has 2 camera"):
        calib(two)
    assert geometry.pose_lm_stash is None


def test_steps_before_the_start_step_record_no_frame_and_count_no_visit(
    camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch],
) -> None:
    """Before start_global_step the calibration freezes its rows (BaseCalib.update_step_train_batch_start), so a
    training forward records no frame and PoseLM.step returns before it counts a visit: a frame's first counted visit,
    the one with the early trust region, is its first visit from the start step on."""
    calib, batch, _ = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    embeds = unpack_optional(geometry.embeds)
    frame = int(batch.camera.meta[0].unique_frame_idx)  # type: ignore[union-attr]
    start = embeds.weight.detach().clone()
    geometry.pose_lm_stash_enabled = True
    optimizer = PoseLM([embeds.weight], lr=0.7, kappa=8.0)
    optimizer.bind(embeds.weight, geometry.take_pose_lm_stash, stash_peek=geometry.peek_pose_lm_stash)
    calib.start_global_step = 10
    pose_weights = torch.linspace(0.5, 1.5, 7, device="cuda")
    for global_step in (0, 9):
        calib.update_step_train_batch_start(0, global_step, None)
        assert not embeds.weight.requires_grad
        colour = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 6, device="cuda"))
        _toy_loss(unpack_optional(calib(batch).camera), colour, pose_weights).backward()
        assert geometry.peek_pose_lm_stash() is None
        assert optimizer.steps_without_gradient() is False
        optimizer.step()
    assert "visits" not in optimizer.state[embeds.weight]
    assert torch.equal(embeds.weight.detach(), start)

    calib.update_step_train_batch_start(0, 10, None)
    assert embeds.weight.requires_grad
    colour = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 6, device="cuda"))
    _, stash = _record_frame(calib, batch, colour, pose_weights)
    _attach_packed_render(geometry, frame, stash.n_pixels, seed=3)
    optimizer.step()
    optimizer.synchronize_pending()
    visits = optimizer.state[embeds.weight]["visits"]
    assert int(visits[frame]) == 1 and int(visits.sum()) == 1
    with torch.no_grad():
        embeds.weight.copy_(start)


# --------------------------------------------------------------------------- #
# PoseLM's detached pose chain and side stream on the real view geometry
# --------------------------------------------------------------------------- #


def _toy_loss(rendering: RenderingData, colour: torch.Tensor, pose_weights: torch.Tensor) -> torch.Tensor:
    """A differentiable stand-in for the training losses: two consumers of the rays (as the renderer, the sky and the
    post-processing read views of them) and one of the frame's poses (as the renderer's view matrix and the ground
    loss do), so the ray gradient is a sum and the pose chain has a consumer besides the rays."""
    rays = rendering.rays
    return (
        (rays * colour).sum()
        + 0.5 * (rays[..., 3:] ** 2).sum()
        + (rendering.poses_tquat_startend * pose_weights).sum() * rays[..., 0].mean()
    )


def _attach_packed_render(geometry: CameraFreePoseViewGeometry, frame: int, n_pixels: int, seed: int) -> None:
    """Rendered distance and opacity as the camera render hands them over: the distance is channel 3 of a packed
    RGB + distance buffer (a stride-4 view), the opacity a contiguous column."""
    gen = torch.Generator().manual_seed(seed)
    packed = torch.rand(n_pixels, 4, generator=gen)
    packed[:, 3] = 5.0 + 30.0 * torch.rand(n_pixels, generator=gen)
    opacity = torch.ones(n_pixels)
    opacity[: n_pixels // 5] = 0.0  # some sky
    geometry.attach_pose_lm_render(frame, packed.cuda()[:, 3], opacity.cuda())


def _record_frame(
    calib: FreePoseCalib, batch: DataBatch, colour: torch.Tensor, pose_weights: torch.Tensor
) -> tuple[RenderingData, PoseLMStash]:
    geometry = unpack_optional(calib.camera_view_geometry)
    rendering = unpack_optional(calib(batch).camera)
    _toy_loss(rendering, colour, pose_weights).backward()
    stash = unpack_optional(geometry.peek_pose_lm_stash())
    assert stash.ray_grads is not None
    return rendering, stash


def test_detached_pose_chain_gives_the_attached_ray_gradients(
    camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch],
) -> None:
    """Forward and backward of a real camera frame with the stash off (the pose chain attached, as for the Adam
    calibration) and on (the chain detached, the rays a gradient leaf), same inputs: the rays, the rays' summed
    gradient and another leaf's gradient are bitwise equal; with the stash on the pose offsets get no gradient,
    PoseLM is due through steps_without_gradient, and its step moves the row and counts the visit."""
    calib, batch, _ = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    embeds = unpack_optional(geometry.embeds)
    frame = int(batch.camera.meta[0].unique_frame_idx)  # type: ignore[union-attr]
    start = embeds.weight.detach().clone()
    pose_weights = torch.linspace(0.5, 1.5, 7, device="cuda")
    results = {}
    for recorded in (False, True):
        embeds.weight.grad = None
        colour = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 6, device="cuda"))
        geometry.pose_lm_stash_enabled = recorded
        rendering = unpack_optional(calib(batch).camera)
        received: list[torch.Tensor] = []
        rendering.rays.register_hook(received.append)
        _toy_loss(rendering, colour, pose_weights).backward()
        assert len(received) == 1
        assert (embeds.weight.grad is None) == recorded
        results[recorded] = (
            rendering.rays.detach().clone(),
            received[0].clone(),
            unpack_optional(colour.grad).clone(),
        )
    names = ("rays", "ray gradients", "other leaf gradient")
    for name, attached, detached in zip(names, results[False], results[True]):
        assert torch.equal(attached, detached), name

    stash = unpack_optional(geometry.peek_pose_lm_stash())
    assert stash.ray_grads is not None
    assert torch.equal(stash.ray_grads.reshape(results[True][1].shape), results[True][1])
    optimizer = PoseLM([embeds.weight], lr=0.7, kappa=8.0)
    optimizer.bind(embeds.weight, geometry.take_pose_lm_stash, stash_peek=geometry.peek_pose_lm_stash)
    assert optimizer.steps_without_gradient() is True
    _attach_packed_render(geometry, frame, stash.n_pixels, seed=3)
    assert stash.distance is not None and stash.distance.stride() == (4,)
    optimizer.step()
    optimizer.synchronize_pending()
    assert geometry.pose_lm_stash is None
    assert int(optimizer.state[embeds.weight]["visits"][frame]) == 1
    assert not torch.equal(embeds.weight[frame].detach(), start[frame])
    with torch.no_grad():
        embeds.weight.copy_(start)


def test_side_stream_step_matches_and_the_next_read_waits(
    camera_calib: tuple[FreePoseCalib, DataBatch, DataBatch], caplog: pytest.LogCaptureFixture
) -> None:
    """Six training-like steps of one frame, once with a host synchronisation after every step (the reference, which
    does not depend on the stream ordering) and once as in training, with the side stream kept busy (a spin kernel
    queued ahead of each step's kernels) and only the camera view geometry's wait before it reads the pose: the poses
    each forward used, the final rows and the counts are bitwise equal, so every forward read the row the previous
    step wrote. The periodic read of the skipped count waits too: a non-finite step behind a busy side stream is
    counted and logged."""
    calib, batch, _ = camera_calib
    geometry = unpack_optional(calib.camera_view_geometry)
    embeds = unpack_optional(geometry.embeds)
    frame = int(batch.camera.meta[0].unique_frame_idx)  # type: ignore[union-attr]
    start = embeds.weight.detach().clone()
    geometry.pose_lm_stash_enabled = True
    colour = torch.linspace(-1.0, 1.0, 6, device="cuda")
    pose_weights = torch.linspace(0.5, 1.5, 7, device="cuda")

    def run(busy: bool) -> list[torch.Tensor]:
        with torch.no_grad():
            embeds.weight.copy_(start)
        optimizer = PoseLM([embeds.weight], lr=0.7, kappa=8.0)
        optimizer.bind(embeds.weight, geometry.take_pose_lm_stash, stash_peek=geometry.peek_pose_lm_stash)
        geometry.pose_lm_before_read = optimizer.synchronize_pending
        read: list[torch.Tensor] = []
        for step in range(6):
            embeds.weight.grad = None
            rendering, stash = _record_frame(calib, batch, colour, pose_weights)
            read.append(rendering.poses_tquat_startend.detach().clone())
            _attach_packed_render(geometry, frame, stash.n_pixels, seed=10 + step)
            if busy:
                with torch.cuda.stream(optimizer._side_stream(embeds.weight.device)):
                    torch.cuda._sleep(20_000_000)  # holds the side stream, not the SMs
            optimizer.step()
            if not busy:
                torch.cuda.synchronize()
        optimizer.synchronize_pending()
        read.append(embeds.weight.detach().clone())
        read.append(optimizer.state[embeds.weight]["visits"].clone())
        geometry.pose_lm_before_read = None
        return read

    # A one-off negative control (synchronize_pending replaced by a no-op) made reads 1 to 7 differ from
    # the synchronised reference: the busy side stream does expose a missing wait.
    reference, side = run(False), run(True)
    assert len(reference) == len(side) == 8
    for index, (expected, value) in enumerate(zip(reference, side)):
        assert torch.equal(expected, value), index
    assert int(side[7][frame]) == 6

    # the periodic skipped-count read waits for the side stream
    optimizer = PoseLM([embeds.weight], lr=0.7, kappa=8.0)
    optimizer.NON_FINITE_CHECK_EVERY = 1  # type: ignore[misc]
    optimizer.bind(embeds.weight, geometry.take_pose_lm_stash, stash_peek=geometry.peek_pose_lm_stash)
    _, stash = _record_frame(calib, batch, colour, pose_weights)
    assert stash.ray_grads is not None
    stash.ray_grads[0, 0] = float("nan")
    _attach_packed_render(geometry, frame, stash.n_pixels, seed=30)
    with torch.cuda.stream(optimizer._side_stream(embeds.weight.device)):
        torch.cuda._sleep(50_000_000)
    with caplog.at_level("WARNING", logger="nurec.utils.optim"):
        optimizer.step()
    assert sum("1 pose steps were skipped" in record.getMessage() for record in caplog.records) == 1
    embeds.weight.grad = None


def _synthetic_stash(frame: int, seed: int, width: int = 96, height: int = 64) -> PoseLMStash:
    """A complete float32 CUDA stash of a pinhole frame: one rotation for every pixel, random ray gradients, every
    pixel a surface at 5 to 25 units."""
    gen = torch.Generator().manual_seed(seed)
    fx = (width / 2) / math.tan(math.radians(25.0))
    xs = (torch.arange(width, dtype=torch.float32) + 0.5 - width / 2) / fx
    ys = (torch.arange(height, dtype=torch.float32) + 0.5 - height / 2) / fx
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    directions = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1).reshape(-1, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    n = width * height
    rotation = so3_exp(torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)).to(torch.float32)
    quat = so3_matrix_to_quat(rotation, unbatch=False).expand(n, 4).contiguous()
    rays = torch.cat((torch.tensor([1.0, 2.0, 0.5]).expand(n, 3), directions @ rotation.T), dim=-1)
    device = torch.device("cuda")
    stash = PoseLMStash(
        unique_frame_idx=frame, width=width, height=height, rays=rays.to(device), rotations_xyzw=quat.to(device)
    )
    stash.receive_gradient((1e-4 * torch.randn(n, 6, generator=gen)).to(device))
    stash.attach_render((5.0 + 20.0 * torch.rand(n, generator=gen)).to(device), torch.ones(n, device=device))
    return stash


def test_resumed_pose_lm_continues_like_an_uninterrupted_run_on_the_kernel_tail() -> None:
    """The production step (fused reductions, the in-place kernel tail, the side stream) needs int64 visit and skipped
    counts, and torch's optimizer loading casts them to the pose offsets' float32: PoseLM.step converts them back. A run
    saved after frames 1 and 2 and resumed in a fresh optimizer takes frame 1's second visit with the full trust region
    and ends bitwise where the uninterrupted run ends. The CPU twin (torch tail) is in
    nurec/utils/pose_lm_optim_test.py."""
    device = torch.device("cuda")

    def optimizer_and_queue() -> tuple[torch.nn.Embedding, PoseLM, list[PoseLMStash]]:
        embeds = torch.nn.Embedding(7, 9).to(device)
        torch.nn.init.zeros_(embeds.weight)
        # a tiny early trust region, so a resumed step that took it (visits lost in the cast) would differ visibly
        optimizer = PoseLM([embeds.weight], lr=0.7, kappa=8.0, trust_region_px_early=1e-8)
        queue: list[PoseLMStash] = []
        optimizer.bind(embeds.weight, lambda: queue.pop(0) if queue else None, stash_peek=lambda: None)
        return embeds, optimizer, queue

    embeds, optimizer, queue = optimizer_and_queue()
    for frame, seed in ((1, 7), (2, 8)):
        queue.append(_synthetic_stash(frame, seed))
        optimizer.step()
    assert optimizer.last_update is not None and optimizer.last_update.tail == "kernel"
    state = optimizer.state_dict()  # waits for the side-stream step
    fresh_embeds, fresh, fresh_queue = optimizer_and_queue()
    with torch.no_grad():
        fresh_embeds.weight.copy_(embeds.weight)
    fresh.load_state_dict(state)
    loaded = fresh.state[fresh_embeds.weight]
    assert loaded["visits"].dtype == torch.float32  # torch's loading casts to the parameter dtype
    assert loaded["skipped_non_finite"].dtype == torch.float32
    fresh_queue.append(_synthetic_stash(1, 9))
    fresh.step()
    queue.append(_synthetic_stash(1, 9))
    optimizer.step()
    fresh.synchronize_pending()
    optimizer.synchronize_pending()
    loaded = fresh.state[fresh_embeds.weight]
    assert fresh.last_update is not None and fresh.last_update.tail == "kernel"
    assert loaded["visits"].dtype == torch.int64 and loaded["skipped_non_finite"].dtype == torch.int64
    assert loaded["visits"].tolist() == [0, 2, 1, 0, 0, 0, 0] and int(loaded["skipped_non_finite"]) == 0
    assert bool(fresh.last_update.finite)
    # the second visit of frame 1 takes the full trust region (1 training pixel, not binding here), not the first
    # visit's 1e-8, which would clip this step to a hundredth or less
    assert float(fresh.last_update.trust_scale) == 1.0
    assert float(fresh.last_update.rms_px) > 100 * fresh.settings.trust_region_px_early, fresh.last_update.rms_px
    assert torch.equal(fresh.last_update.rms_px, optimizer.last_update.rms_px)
    assert torch.equal(fresh.last_update.trust_scale, optimizer.last_update.trust_scale)
    assert torch.equal(fresh_embeds.weight.detach(), embeds.weight.detach())
