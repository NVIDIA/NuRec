# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the PoseLM optimizer (nurec/utils/optim.py) on synthetic ray stashes."""

from __future__ import annotations

import math

from collections.abc import Iterator
from typing import Optional

import pytest
import torch

from omegaconf import OmegaConf

from nurec.utils.optim import PoseLM, optim_fns, parse_optimizer
from nurec.utils.pose_lm import PoseLMSettings, PoseLMStash, lm_update_from_stash, so3_exp


@pytest.fixture(autouse=True, scope="module")
def _cpu_only() -> Iterator[None]:
    """These tests must never touch a GPU (the runner exposes one): fail if anything initialised CUDA."""
    yield
    assert not torch.cuda.is_initialized(), "a CPU test initialised CUDA"


N_FRAMES = 7
WIDTH, HEIGHT = 20, 12


def _stash(frame: int, seed: int, *, complete: bool = True) -> PoseLMStash:
    gen = torch.Generator().manual_seed(seed)
    fx = (WIDTH / 2) / math.tan(math.radians(25.0))
    xs = (torch.arange(WIDTH, dtype=torch.float32) + 0.5 - WIDTH / 2) / fx
    ys = (torch.arange(HEIGHT, dtype=torch.float32) + 0.5 - HEIGHT / 2) / fx
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    directions = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1).reshape(-1, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    n = WIDTH * HEIGHT
    rotation = so3_exp(torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)).to(torch.float32)
    from nurec.utils.geometry import so3_matrix_to_quat

    quat = so3_matrix_to_quat(rotation, unbatch=False).expand(n, 4).contiguous()
    rays = torch.cat((torch.tensor([1.0, 2.0, 0.5]).expand(n, 3), directions @ rotation.T), dim=-1)
    stash = PoseLMStash(unique_frame_idx=frame, width=WIDTH, height=HEIGHT, rays=rays, rotations_xyzw=quat)
    if complete:
        stash.receive_gradient(1e-4 * torch.randn(n, 6, generator=gen))
        ranges = 5.0 + 20.0 * torch.rand(n, generator=gen)
        stash.attach_render(ranges, torch.ones(n))
    return stash


class _Source:
    """Hands out one queued stash per step, like CameraFreePoseViewGeometry.take_pose_lm_stash."""

    def __init__(self) -> None:
        self.queue: list[Optional[PoseLMStash]] = []

    def __call__(self) -> Optional[PoseLMStash]:
        return self.queue.pop(0) if self.queue else None


def _optimizer(**kwargs: object) -> tuple[torch.nn.Embedding, PoseLM, _Source]:
    embeds = torch.nn.Embedding(N_FRAMES, 9)
    torch.nn.init.zeros_(embeds.weight)
    optimizer = PoseLM([embeds.weight], **kwargs)  # type: ignore[arg-type]
    source = _Source()
    optimizer.bind(embeds.weight, source, stash_peek=lambda: source.queue[0] if source.queue else None)
    return embeds, optimizer, source


def test_registered_beside_fused_adam() -> None:
    assert optim_fns["pose_lm"] is PoseLM
    assert "fused_adam" in optim_fns


def test_refuses_anything_but_the_camera_pose_offsets() -> None:
    with pytest.raises(ValueError, match="exactly the camera pose offsets"):
        PoseLM([torch.nn.Parameter(torch.zeros(4, 9)), torch.nn.Parameter(torch.zeros(4, 9))])
    with pytest.raises(ValueError, match="exactly the camera pose offsets"):
        PoseLM([torch.nn.Parameter(torch.zeros(4, 3))])
    for alpha in (0.0, 3e-4, 1e-4, 1.5):
        with pytest.raises(ValueError, match="not a learning rate"):
            PoseLM([torch.nn.Parameter(torch.zeros(4, 9))], lr=alpha)
    with pytest.raises(ValueError, match="kappa"):
        PoseLM([torch.nn.Parameter(torch.zeros(4, 9))], kappa=-1.0)
    optimizer = PoseLM([torch.nn.Parameter(torch.zeros(4, 9))])
    with pytest.raises(ValueError, match="not the tensor"):
        optimizer.bind(torch.nn.Parameter(torch.zeros(4, 9)), lambda: None, stash_peek=lambda: None)
    with pytest.raises(RuntimeError, match="not bound"):
        optimizer.step()


def test_no_stash_moves_nothing_and_runs_the_closure() -> None:
    embeds, optimizer, _ = _optimizer()
    before = embeds.weight.detach().clone()
    assert optimizer.step(lambda: torch.tensor(3.0)) == torch.tensor(3.0)
    assert torch.equal(embeds.weight.detach(), before)
    assert optimizer.last_update is None


def test_step_moves_only_the_visited_row_by_the_lm_update() -> None:
    embeds, optimizer, source = _optimizer(lr=0.7, trust_region_px=1.0, trust_region_px_early=0.5)
    with torch.no_grad():
        embeds.weight.normal_(0.0, 1e-3)
    before = embeds.weight.detach().clone()
    stash = _stash(frame=3, seed=0)
    expected = lm_update_from_stash(before[3], stash, optimizer.settings, alpha=0.7, early=True)
    source.queue.append(stash)
    optimizer.step()
    after = embeds.weight.detach()
    torch.testing.assert_close(after[3], expected.new_row)
    others = [i for i in range(N_FRAMES) if i != 3]
    assert torch.equal(after[others], before[others])
    assert int(optimizer.state[embeds.weight]["visits"][3]) == 1
    assert int(optimizer.state[embeds.weight]["visits"].sum()) == 1
    assert optimizer.last_update is not None and float(optimizer.last_update.rms_px) <= 0.5 + 1e-9
    # the second visit of the row uses the full trust region
    row_after_first = embeds.weight[3].detach().clone()
    second_stash = _stash(frame=3, seed=5)
    expected_second = lm_update_from_stash(row_after_first, second_stash, optimizer.settings, alpha=0.7, early=False)
    source.queue.append(second_stash)
    optimizer.step()
    assert int(optimizer.state[embeds.weight]["visits"][3]) == 2
    torch.testing.assert_close(embeds.weight[3].detach(), expected_second.new_row)
    assert float(optimizer.last_update.rms_px) <= 1.0 + 1e-9


def test_alpha_is_the_scheduled_learning_rate() -> None:
    embeds, optimizer, source = _optimizer(lr=0.8, trust_region_px=1e9, trust_region_px_early=1e9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.4)
    stash = _stash(frame=2, seed=1)
    full = lm_update_from_stash(embeds.weight[2].detach(), stash, optimizer.settings, alpha=1.0, early=True)
    source.queue.append(stash)
    optimizer.step()
    scheduler.step()
    assert optimizer.last_update is not None
    torch.testing.assert_close(optimizer.last_update.delta, 0.4 * full.delta)


def test_incomplete_stash_is_refused() -> None:
    _, optimizer, source = _optimizer()
    source.queue.append(_stash(frame=1, seed=2, complete=False))
    with pytest.raises(RuntimeError, match="lacks"):
        optimizer.step()


def test_parse_optimizer_builds_pose_lm_without_batch_scaling() -> None:
    class Calib(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeds = torch.nn.Embedding(N_FRAMES, 9)

    config = OmegaConf.create({"name": "pose_lm", "args": {"lr": 0.6, "kappa": 30.0}})
    optimizer = parse_optimizer(config, Calib(), trainer_config=None)  # type: ignore[arg-type]
    assert isinstance(optimizer, PoseLM)
    assert optimizer.param_groups[0]["lr"] == 0.6
    assert optimizer.settings == PoseLMSettings(kappa=30.0)
    with pytest.raises(ValueError, match="optimizer.params"):
        parse_optimizer(
            OmegaConf.create({"name": "pose_lm", "args": {}, "params": {"embeds": {"args": {"lr": 1.0}}}}),  # type: ignore[arg-type]
            Calib(),
            trainer_config=None,  # type: ignore[arg-type]
        )

    class TwoEmbeddings(Calib):
        def __init__(self) -> None:
            super().__init__()
            self.lidar = torch.nn.Embedding(3, 9)

    with pytest.raises(ValueError, match="lidar"):
        parse_optimizer(OmegaConf.create({"name": "pose_lm", "args": {}}), TwoEmbeddings(), trainer_config=None)  # type: ignore[arg-type]


def test_non_finite_step_is_skipped_counted_and_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    embeds, optimizer, source = _optimizer()
    optimizer.NON_FINITE_CHECK_EVERY = 1  # type: ignore[misc]
    before = embeds.weight.detach().clone()
    for _ in range(2):
        stash = _stash(frame=2, seed=6)
        assert stash.ray_grads is not None
        stash.ray_grads[0, 0] = float("nan")
        source.queue.append(stash)
        with caplog.at_level("WARNING", logger="nurec.utils.optim"):
            optimizer.step()
    assert torch.equal(embeds.weight.detach(), before)
    state = optimizer.state[embeds.weight]
    assert int(state["visits"].sum()) == 0 and int(state["skipped_non_finite"]) == 2
    assert sum("were skipped" in record.getMessage() for record in caplog.records) == 1
    source.queue.append(_stash(frame=2, seed=6))  # a finite visit afterwards is taken and counted
    optimizer.step()
    assert not torch.equal(embeds.weight[2].detach(), before[2]) and int(state["visits"][2]) == 1


def test_resumed_state_keeps_working_after_the_dtype_cast() -> None:
    """torch's optimizer loading casts the visit and skipped counts to the parameter's float32; the in-place step
    refuses anything but int64, so the step converts them back. The resumed run takes the full trust region on the
    second visit of a frame and ends bitwise where an uninterrupted run ends. The GPU twin, on the fused kernel tail
    and the side stream, is in nurec/models/pose_lm_calib_test.py."""
    # a tiny early trust region, so a resumed step that took it (visits lost in the cast) would differ visibly
    settings = {"lr": 0.7, "trust_region_px": 1e9, "trust_region_px_early": 1e-8}
    embeds, optimizer, source = _optimizer(**settings)
    for frame, seed in ((1, 7), (2, 8)):
        source.queue.append(_stash(frame=frame, seed=seed))
        optimizer.step()
    fresh_embeds, fresh, fresh_source = _optimizer(**settings)
    with torch.no_grad():
        fresh_embeds.weight.copy_(embeds.weight)
    fresh.load_state_dict(optimizer.state_dict())
    loaded = fresh.state[fresh_embeds.weight]
    assert loaded["visits"].dtype == torch.float32  # torch's loading casts to the parameter dtype
    assert loaded["skipped_non_finite"].dtype == torch.float32
    row_before = fresh_embeds.weight[1].detach().clone()
    expected = lm_update_from_stash(row_before, _stash(frame=1, seed=9), fresh.settings, alpha=0.7, early=False)
    early = lm_update_from_stash(row_before, _stash(frame=1, seed=9), fresh.settings, alpha=0.7, early=True)
    assert float(expected.trust_scale) == 1.0 and float(early.trust_scale) < 1e-2
    fresh_source.queue.append(_stash(frame=1, seed=9))
    fresh.step()
    source.queue.append(_stash(frame=1, seed=9))
    optimizer.step()
    loaded = fresh.state[fresh_embeds.weight]
    assert loaded["visits"].dtype == torch.int64 and loaded["skipped_non_finite"].dtype == torch.int64
    assert loaded["visits"].tolist() == [0, 2, 1, 0, 0, 0, 0] and int(loaded["skipped_non_finite"]) == 0
    assert fresh.last_update is not None and bool(fresh.last_update.finite)
    assert torch.equal(fresh_embeds.weight[1].detach(), expected.new_row)
    assert torch.equal(fresh_embeds.weight.detach(), embeds.weight.detach())


# --------------------------------------------------------------------------- #
# the detached pose chain and the side stream
# --------------------------------------------------------------------------- #


def test_steps_without_gradient_follows_the_stash() -> None:
    """The detached pose chain leaves the pose offsets without a .grad: the step is due exactly when the stash holds a
    frame whose ray gradient arrived."""
    embeds = torch.nn.Embedding(N_FRAMES, 9)
    torch.nn.init.zeros_(embeds.weight)
    optimizer = PoseLM([embeds.weight])
    with pytest.raises(RuntimeError, match="not bound with stash_peek"):
        optimizer.steps_without_gradient()
    held: list[Optional[PoseLMStash]] = [None]
    optimizer.bind(embeds.weight, lambda: held.pop(), stash_peek=lambda: held[0])
    assert optimizer.steps_without_gradient() is False  # no frame recorded (frozen calibration, skip_calib frame)
    held[0] = _stash(frame=2, seed=1, complete=False)
    assert optimizer.steps_without_gradient() is False  # recorded, but no gradient reached the rays
    held[0] = _stash(frame=2, seed=1)
    assert optimizer.steps_without_gradient() is True
    before = embeds.weight.detach().clone()
    optimizer.step()  # takes the stash through the bound source and moves its row
    assert held == [] and not torch.equal(embeds.weight[2].detach(), before[2])
    assert embeds.weight.grad is None


def test_cpu_step_runs_inline() -> None:
    """The side stream is a CUDA stream: on the CPU the step runs inline and nothing is pending."""
    embeds, optimizer, source = _optimizer()
    source.queue.append(_stash(frame=1, seed=2))
    before = embeds.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(embeds.weight[1].detach(), before[1])
    assert optimizer._stream is None and optimizer._pending is None
    optimizer.synchronize_pending()  # nothing pending: a no-op that touches no CUDA
    assert "state" in optimizer.state_dict()
