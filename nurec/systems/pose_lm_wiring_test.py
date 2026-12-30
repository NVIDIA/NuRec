# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pose-LM wiring on the CPU: ``FreePoseCalib.configure_optimizers`` binding PoseLM to the camera view geometry's
ray stash (and refusing more than one rank), and ``GaussiansSystem._pose_lm_attach_render`` handing the camera render's
distance and opacity to the stash, with its refusals. The geometry has no sensor models and the stashes are synthetic,
so no ray kernel runs; the system is a stand-in that carries only the calibration."""

from __future__ import annotations

import contextlib
import math
import re

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from nurec.config.model import CalibConfig
from nurec.config.trainer import TrainerConfig
from nurec.models.calib import FreePoseCalib
from nurec.systems.gaussians import GaussiansSystem
from nurec.utils.batch import CameraFreePoseViewGeometry
from nurec.utils.geometry import so3_matrix_to_quat
from nurec.utils.optim import PoseLM
from nurec.utils.pose_lm import PoseLMStash, so3_exp


N_FRAMES = 6
WIDTH, HEIGHT = 16, 10


def _trainer_config(world_size: int = 1) -> TrainerConfig:
    return TrainerConfig(
        max_epochs=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        precision=32,
        world_size=world_size,
    )


def _calib_config() -> CalibConfig:
    return CalibConfig.model_validate(
        {
            "name": "free-pose-calib",
            "start_global_step": 0,
            "enable_torch_compile": False,
            "lidar": {"enabled": False},
            "camera": {"enabled": True},
            "optimizer": {"name": "pose_lm"},
        }
    )


def _geometry() -> CameraFreePoseViewGeometry:
    poses = torch.eye(4).expand(N_FRAMES, 2, 4, 4).clone()
    return CameraFreePoseViewGeometry(
        T_sensor_world_startend_allviews=poses,
        timestamps_startend_us_allviews=torch.zeros(N_FRAMES, 2, dtype=torch.int64),
        sensor_models={},
        sensor_ids_to_frame_range={"camera_a": range(0, N_FRAMES)},
        enable_calib=True,
    )


def _calib(world_size: int = 1) -> FreePoseCalib:
    return FreePoseCalib(
        config=_calib_config(), trainer_config=_trainer_config(world_size), camera_view_geometry=_geometry()
    )


def _stash(frame: int, *, complete: bool = True) -> PoseLMStash:
    """A synthetic stash of one 16 x 10 frame: unit rays through a pinhole grid, rotated, with random ray gradients and
    distances when ``complete``."""
    gen = torch.Generator().manual_seed(frame)
    fx = (WIDTH / 2) / math.tan(math.radians(25.0))
    xs = (torch.arange(WIDTH, dtype=torch.float32) + 0.5 - WIDTH / 2) / fx
    ys = (torch.arange(HEIGHT, dtype=torch.float32) + 0.5 - HEIGHT / 2) / fx
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    directions = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1).reshape(-1, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    n = WIDTH * HEIGHT
    rotation = so3_exp(torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)).to(torch.float32)
    quat = so3_matrix_to_quat(rotation, unbatch=False).expand(n, 4).contiguous()
    rays = torch.cat((torch.zeros(n, 3), directions @ rotation.T), dim=-1)
    stash = PoseLMStash(unique_frame_idx=frame, width=WIDTH, height=HEIGHT, rays=rays, rotations_xyzw=quat)
    if complete:
        stash.receive_gradient(1e-4 * torch.randn(n, 6, generator=gen))
        stash.attach_render(5.0 + 20.0 * torch.rand(n, generator=gen), torch.ones(n))
    return stash


# --------------------------------------------------------------------------- FreePoseCalib.configure_optimizers


def test_configure_optimizers_binds_pose_lm_to_the_stash_and_steps_only_the_stashed_row() -> None:
    calib = _calib()
    geometry = calib.camera_view_geometry
    assert geometry is not None and geometry.embeds is not None
    assert geometry.pose_lm_stash_enabled is False  # off until an optimizer binds it
    (entry,) = calib.configure_optimizers()
    optimizer = entry["optimizer"]
    assert isinstance(optimizer, PoseLM)
    assert geometry.pose_lm_stash_enabled is True
    assert optimizer.parameter is geometry.embeds.weight
    optimizer.param_groups[0]["lr"] = 0.7
    before = geometry.embeds.weight.detach().clone()
    geometry.pose_lm_stash = _stash(3)
    optimizer.step()
    assert geometry.pose_lm_stash is None  # the step took the stash
    after = geometry.embeds.weight.detach()
    assert not torch.equal(after[3], before[3])
    others = [i for i in range(N_FRAMES) if i != 3]
    assert torch.equal(after[others], before[others])


def test_configure_optimizers_refuses_several_ranks() -> None:
    calib = _calib(world_size=2)
    with pytest.raises(ValueError, match="one rank's ray stash") as refused:
        calib.configure_optimizers()
    # the refusal names every leaf a multi-process run of car2sim_15k sets
    for leaf in (
        "model/calib=free_pose",
        "warmup_cull.enabled=false",
        "convergence_tracker.enabled=false",
        "num_point_cloud_points=850000",
    ):
        assert leaf in str(refused.value), leaf
    assert "trainer.world_size is 2" in str(refused.value)  # the count the parse-time check reads too
    assert calib.camera_view_geometry is not None and calib.camera_view_geometry.pose_lm_stash_enabled is False


# --------------------------------------------------------------------------- GaussiansSystem._pose_lm_attach_render


def _system(geometry: CameraFreePoseViewGeometry) -> Any:
    return SimpleNamespace(model=SimpleNamespace(calib=SimpleNamespace(camera_view_geometry=geometry)))


def _batch(*frames: int) -> Any:
    return SimpleNamespace(
        data=SimpleNamespace(camera=SimpleNamespace(meta=[SimpleNamespace(unique_frame_idx=f) for f in frames]))
    )


def _out(distance: torch.Tensor | None = None) -> Any:
    rendered_distance = torch.full((HEIGHT, WIDTH), 7.0) if distance is None else distance
    return SimpleNamespace(rendered_cam=SimpleNamespace(distance=rendered_distance, opacity=torch.ones(HEIGHT, WIDTH)))


def _attach(geometry: CameraFreePoseViewGeometry, batch: Any, out: Any, *, substitute: bool = False) -> None:
    GaussiansSystem._pose_lm_attach_render(_system(geometry), batch, out, is_substitute_batch=substitute)


def test_attach_render_fills_the_stash_of_this_forward() -> None:
    geometry = _geometry()
    _attach(geometry, _batch(3), SimpleNamespace(rendered_cam=None))  # stash off: a no-op, the render is not read
    geometry.pose_lm_stash_enabled = True
    _attach(geometry, _batch(3), SimpleNamespace(rendered_cam=None))  # no frame recorded this forward: a no-op
    geometry.pose_lm_stash = _stash(3, complete=False)
    _attach(geometry, _batch(3), _out())
    stash = geometry.pose_lm_stash
    assert stash is not None and stash.distance is not None and stash.opacity is not None
    assert stash.distance.shape == (WIDTH * HEIGHT,)
    assert torch.equal(stash.distance, torch.full((WIDTH * HEIGHT,), 7.0))


@pytest.mark.parametrize(
    "batch, out, substitute, message",
    [
        pytest.param(_batch(3), _out(), True, "Harmonizer", id="substitute-batch"),
        pytest.param(_batch(3), SimpleNamespace(rendered_cam=None), False, "enable_distance", id="no-camera-render"),
        pytest.param(
            _batch(3),
            SimpleNamespace(rendered_cam=SimpleNamespace(distance=None, opacity=None)),
            False,
            "enable_distance",
            id="no-distance",
        ),
        pytest.param(_batch(3, 4), _out(), False, "one camera frame", id="two-frames"),
        pytest.param(_batch(4), _out(), False, "not consumed", id="stale-stash"),
        pytest.param(_batch(3), _out(torch.ones(5)), False, "rendered distance has 5 elements", id="wrong-size"),
    ],
)
def test_attach_render_refusals(batch: Any, out: Any, substitute: bool, message: str) -> None:
    geometry = _geometry()
    geometry.pose_lm_stash_enabled = True
    geometry.pose_lm_stash = _stash(3, complete=False)
    with pytest.raises(RuntimeError, match=message):
        _attach(geometry, batch, out, substitute=substitute)


# --------------------------------------------------------------------------- the detached pose chain and the side
# stream: the wiring, the optimizer loop's guard and the ray gradient tap


def _pose_lm_calib(*, precision: Any = 32) -> FreePoseCalib:
    """A pose-LM calibration under the given trainer precision."""
    config = CalibConfig.model_validate(
        {
            "name": "free-pose-calib",
            "start_global_step": 0,
            "enable_torch_compile": False,
            "lidar": {"enabled": False},
            "camera": {"enabled": True},
            "optimizer": {"name": "pose_lm", "args": {}},
        }
    )
    trainer_config = _trainer_config().model_copy(update={"precision": precision})
    return FreePoseCalib(config=config, trainer_config=trainer_config, camera_view_geometry=_geometry())


def test_configure_optimizers_wires_the_side_stream_waits() -> None:
    calib = _pose_lm_calib()
    geometry = calib.camera_view_geometry
    assert geometry is not None and geometry.embeds is not None
    (entry,) = calib.configure_optimizers()
    optimizer = entry["optimizer"]
    assert isinstance(optimizer, PoseLM)
    assert geometry.pose_lm_before_read == optimizer.synchronize_pending
    assert optimizer._stash_peek == geometry.peek_pose_lm_stash
    calls: list[str] = []
    optimizer.synchronize_pending = lambda: calls.append("wait")  # type: ignore[method-assign]
    calib.state_dict()  # a checkpoint of the model waits for the side-stream step's last write
    assert calls == ["wait"]
    calib.configure_optimizers()  # configured again: the old optimizer's hook is replaced, not added to
    calls.clear()
    geometry.embeds.state_dict()
    assert calls == [] and len(geometry.embeds._state_dict_pre_hooks) == 1


@pytest.mark.parametrize("precision", [16, "16", "16-mixed", "16-no-cast"])
def test_pose_lm_refuses_the_gradient_scaler(precision: Any) -> None:
    """Every 16-bit mixed precision scales the loss through a GradScaler ("16-no-cast" too: it runs as "16-mixed" with
    MixedPrecisionNoCastPlugin, which builds one), so the stashed ray gradients would carry the scale; the refusal
    names the precision it saw."""
    calib = _pose_lm_calib(precision=precision)
    with pytest.raises(ValueError, match=re.escape(f"trainer.precision={precision!r}")) as raised:
        calib.configure_optimizers()
    assert "gradient scaler" in str(raised.value) and "model/calib=free_pose" in str(raised.value)
    assert calib.camera_view_geometry is not None and not calib.camera_view_geometry.pose_lm_stash_enabled


@pytest.mark.parametrize("precision", [32, "32", "bf16-mixed"])
def test_pose_lm_runs_without_a_gradient_scaler(precision: Any) -> None:
    """bf16-mixed has no GradScaler on this branch: Lightning's MixedPrecision builds one only for "16-mixed" and
    refuses one for "bf16-mixed", and nurec/run/main.py adds MixedPrecisionNoCastPlugin only for "16-no-cast"."""
    calib = _pose_lm_calib(precision=precision)
    (entry,) = calib.configure_optimizers()
    assert isinstance(entry["optimizer"], PoseLM)
    assert calib.camera_view_geometry is not None and calib.camera_view_geometry.pose_lm_stash_enabled


def test_optimizer_step_due() -> None:
    from nurec.systems.base import optimizer_step_due

    weight = torch.nn.Parameter(torch.zeros(3))
    adam = torch.optim.Adam([weight])
    assert optimizer_step_due(adam) is False  # frozen or untouched: skipped as before
    weight.grad = torch.zeros(3)
    assert optimizer_step_due(adam) is True

    geometry = _geometry()
    assert geometry.embeds is not None
    optimizer = PoseLM([geometry.embeds.weight])
    optimizer.bind(geometry.embeds.weight, geometry.take_pose_lm_stash, stash_peek=geometry.peek_pose_lm_stash)
    geometry.embeds.weight.grad = None
    geometry.pose_lm_stash = None
    assert optimizer_step_due(optimizer) is False
    geometry.pose_lm_stash = _stash(2, complete=False)
    assert optimizer_step_due(optimizer) is False
    geometry.pose_lm_stash = _stash(2)
    # the detached chain leaves the pose offsets without a .grad: the stash's ray gradient decides
    assert optimizer_step_due(optimizer) is True


def test_ray_gradient_tap_hands_the_hook_the_summed_gradient() -> None:
    """The tap against plain autograd through a stand-in pose chain: the hook on the tap's output receives the
    bit-identical summed gradient of three consumers (two of the rays, one of the poses too), another leaf's gradient
    is unchanged, and neither the pose offsets nor the rays' leaf accumulate a gradient."""
    from nurec.utils.batch import _PoseLMRayGradientTap

    gen = torch.Generator().manual_seed(4)
    start = 1e-2 * torch.randn(N_FRAMES, 9, generator=gen)
    pixels = torch.randn(WIDTH * HEIGHT, 6, generator=gen)
    colour = torch.randn(6, generator=gen)
    results = []
    for detach in (False, True):
        embeds = torch.nn.Parameter(start.clone())
        weight = torch.nn.Parameter(colour.clone())
        received: list[torch.Tensor] = []
        with torch.no_grad() if detach else contextlib.nullcontext():
            pose = torch.tanh(embeds[3]) * 2.0  # stand-in for the pose compose and the ray kernel
            rays = pixels * pose[:6] + pose[3:]
        leaf = None
        if detach:
            leaf = rays.detach().requires_grad_(True)
            rays = _PoseLMRayGradientTap.apply(leaf)
        rays.register_hook(received.append)
        loss = (rays * weight).sum() + 0.5 * (rays[:, 3:] ** 2).sum() + (pose.sum() * rays[:, 0]).sum()
        loss.backward()
        assert len(received) == 1
        results.append((received[0].clone(), weight.grad.clone() if weight.grad is not None else None))
        if detach:
            assert embeds.grad is None and leaf is not None and leaf.grad is None
        else:
            assert embeds.grad is not None
    assert torch.equal(results[0][0], results[1][0])
    assert results[0][1] is not None and results[1][1] is not None and torch.equal(results[0][1], results[1][1])
