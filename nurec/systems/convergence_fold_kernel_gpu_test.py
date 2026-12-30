# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On the GPU (skips without CUDA): the convergence-tracking glue on the kernel fold against the same glue on the torch
fold (``NUREC_TRACKER_FOLD=torch``), end to end.

Two identical fake systems on CUDA (three layers, one of them outside the render) take the same 30 training steps.
The camera radii are gsplat's int32 (1, 1, N, 2) layout, or float32 with an infinite radius. A reorder lands between
the record and the fold at step 7 (the checkpoint callback's sort), a relocation at step 9, an addition at step 11 and
a strategy reorder at step 12. After every step each layer's contribution average must be bitwise equal across the
two glues, and the tags after every refresh. The device operations of one ``after_step`` of both glues are printed;
the kernel glue's is one launch.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

import nurec.systems.convergence_tracking as tracking_module

from nurec.systems.convergence_testing import (
    FakeStrategy,
    FakeTrackedSystem,
    assert_bitwise,
    tracker_config,
    train_step,
)
from nurec.systems.convergence_tracker import FOLD_BACKEND_ENV
from nurec.systems.convergence_tracking import ConvergenceTracking, build_convergence_tracking


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel fold needs a CUDA device")

ROWS = {"background": 1_003, "road": 517, "sky": 64}
RENDERED = ("background", "road")  # sky is folded as unrendered
STEPS = 30


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _build(
    monkeypatch: pytest.MonkeyPatch, *, kernel: bool, radius_type: torch.dtype
) -> tuple[ConvergenceTracking, FakeTrackedSystem]:
    monkeypatch.setattr(tracking_module, "MCMCStrategy", FakeStrategy)
    if kernel:
        monkeypatch.delenv(FOLD_BACKEND_ENV, raising=False)
    else:
        monkeypatch.setenv(FOLD_BACKEND_ENV, "torch")
    system = FakeTrackedSystem(ROWS, device=_device(), seed=11, radius_type=radius_type)
    system.rendered = RENDERED
    system.config_block = tracker_config(refresh_steps=5, window_steps=4, warmup_steps=5, contribution_low_quantile=0.3)
    tracking = build_convergence_tracking(system, system.config_block)
    assert tracking.fold_backend == ("kernel" if kernel else "torch")
    return tracking, system


def _moves(system: FakeTrackedSystem) -> dict[int, tuple[Callable[[], None] | None, Callable[[], None] | None]]:
    def reorder_background() -> None:
        system.reorder("background")

    def relocate() -> None:
        system.relocate("background", 9)

    def add() -> None:
        system.add(("background", "road"), 11, {"background": [3, 5], "road": [0]})

    def reorder_road() -> None:
        system.reorder("road")

    return {7: (reorder_background, None), 9: (None, relocate), 11: (None, add), 12: (None, reorder_road)}


@pytest.mark.parametrize("radius_type", (torch.int32, torch.float32))
def test_the_kernel_glue_is_bitwise_the_torch_glue_through_row_events_and_an_unrendered_layer(
    monkeypatch: pytest.MonkeyPatch, radius_type: torch.dtype
) -> None:
    torch_glue, torch_system = _build(monkeypatch, kernel=False, radius_type=radius_type)
    kernel_glue, kernel_system = _build(monkeypatch, kernel=True, radius_type=radius_type)
    torch_moves, kernel_moves = _moves(torch_system), _moves(kernel_system)
    for step in range(1, STEPS + 1):
        for glue, system, moves in (
            (torch_glue, torch_system, torch_moves),
            (kernel_glue, kernel_system, kernel_moves),
        ):
            before_fold, strategy_work = moves.get(step, (None, None))
            train_step(glue, system, step, before_fold=before_fold, strategy_work=strategy_work)
        for layer in ROWS:
            one, other = torch_glue.tracker(layer), kernel_glue.tracker(layer)
            assert one.rows == other.rows == torch_system.layer_rows(layer), (step, layer)
            assert_bitwise(f"{layer} at {step}", other.contribution_average(), one.contribution_average())
            assert torch.equal(one.tags(), other.tags()), (step, layer)
    assert kernel_glue.fused_launches == STEPS and torch_glue.fused_launches == 0
    assert torch_glue.refreshes == kernel_glue.refreshes == STEPS // 5
    assert bool(kernel_glue.tracker("background").contribution_average().ne(0).any())


def _after_step_operations(glue: ConvergenceTracking, system: FakeTrackedSystem, step: int) -> list[str]:
    """The CUDA kernels one ``after_step`` launches (the record and the visibility hand-over before it)."""
    system.render()
    glue.before_optimizer_step()
    for layer in system.rendered:
        glue.note_layer_visibility(layer, system.visible[layer])
    system.optimiser_step()
    system.step = step
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        glue.after_step(step)
        torch.cuda.synchronize()
    glue.after_strategy(step)
    names = [
        event.name
        for event in prof.events()
        if event.device_type == DeviceType.CUDA and "sync" not in event.name.lower()
    ]
    if not names:
        raise RuntimeError("torch.profiler recorded no CUDA activity (is CUPTI available in this build?)")
    return names


def test_the_kernel_glue_runs_one_launch_per_step_and_the_torch_glue_many(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_glue, torch_system = _build(monkeypatch, kernel=False, radius_type=torch.int32)
    kernel_glue, kernel_system = _build(monkeypatch, kernel=True, radius_type=torch.int32)
    train_step(torch_glue, torch_system, 1)
    train_step(kernel_glue, kernel_system, 1)
    torch_ops = _after_step_operations(torch_glue, torch_system, 3)
    kernel_ops = _after_step_operations(kernel_glue, kernel_system, 3)
    print(
        f"after_step device operations: torch glue {len(torch_ops)} {sorted(set(torch_ops))}; kernel glue {kernel_ops}"
    )
    assert len(kernel_ops) == 1, kernel_ops
    assert len(torch_ops) > len(kernel_ops)
