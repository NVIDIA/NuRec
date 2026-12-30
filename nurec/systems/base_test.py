# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import copy
import json
import logging
import os
import random
import re
import threading
import types

from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from upath import UPath

import nurec.systems.base as base_module

from apps.av.road_mesh.ground_mesh import GroundMeshReconstructionSettings
from nurec.datasets.ncore import NCOREDataSource
from nurec.datasets.track_split import TrackSplitChild, TrackSplitMetadata
from nurec.datasets.tracks import CuboidTracks
from nurec.libs.losses.orchestration.config import (
    AccumulatorLoss,
    LossAccumulatorReturn,
    LossAggregatorBatchReturn,
    LossAggregatorReturn,
    LossReturn,
)
from nurec.models.calib import BaseCalib
from nurec.models.composite import CompositeModel
from nurec.models.gaussians.gaussians_composite import GaussiansComposite
from nurec.models.gaussians.gaussians_model import SHGaussianModel
from nurec.models.gaussians.strategies.mcmc import MCMCStrategy
from nurec.ncore_backends import NCORE_V4_BACKEND, DatasetMetadata, DatasetRequest, ResolvedDataset
from nurec.systems.base import BaseSystem, BaseSystemSO, DDPStrategySO
from nurec.systems.convergence_tracking import CONVERGENCE_TRACKER_CHECKPOINT_KEY, ConvergenceTrackingError
from nurec.systems.gaussians import GaussiansSystem
from nurec.utils.batch import FrameMeta
from nurec.utils.io.artifact_cache import ArtifactCache, publish_existing_usdz
from nurec.utils.io.checkpoint import strip_optimizer_state
from nurec.utils.io.mesh import Mesh
from nurec.utils.metrics import MetricsCollector
from nurec.utils.optim import ParamGroupExponentialLR, SelectiveAdam
from nurec.utils.profiling import _collect_backward_node_owners, backward_nvtx_ranges
from nurec.utils.selective_adam_visibility import prepare_async_visibility_union
from nurec.utils.types import FrameConversion, NamedSerialized, NamedUSDStage, TrackFlags


class _TestSystem(BaseSystemSO):
    def forward(self, batch):
        raise NotImplementedError

    def training_losses(self, batch, batch_local_idx):
        raise NotImplementedError


class _FakeDataSource:
    def get_camera_sensor_ids(self, unique_sensors=True):
        return ["camera_front_wide_120fov"]

    def get_lidar_sensor_ids(self, unique_sensors=True):
        return ["lidar_gt_top_p128"]


@pytest.mark.parametrize("sink", ["disabled", "enabled", "custom", "external"])
def test_gaussian_batch_end_prepares_metrics_only_for_a_consumer(sink, monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["logger_enabled"] = sink == "enabled"
    record = Mock()

    if sink == "external":
        system = types.SimpleNamespace(log=record)
    elif sink == "custom":
        system.__dict__["log"] = record
    else:
        monkeypatch.setattr(base_module.LightningModule, "log", record)

    model = SHGaussianModel.__new__(SHGaussianModel)
    torch.nn.Module.__init__(model)
    model.config = types.SimpleNamespace(
        progressive_training=types.SimpleNamespace(increase_frequency=2, max_n_features=3, increase_step=1)
    )
    model.n_active_features = 1
    if sink != "disabled":
        groups = [{"lr": 3}, {"name": "positions", "lr": 0.25}]
        model.optimizers = [{"optimizer": types.SimpleNamespace(param_groups=groups)}]

    model.update_step_train_batch_end(0, 2, None, system)

    assert model.n_active_features == 2
    expected = [] if sink == "disabled" else [call("n_active_features", 2), call("lr/positions", 0.25)]
    assert record.call_args_list == expected


def test_loss_roots_group_batch_elements_by_loss_name() -> None:
    """Group each batch element's reduced loss under its stable name."""
    first_rgb = torch.tensor(1.0, requires_grad=True)
    first_depth = torch.tensor(2.0, requires_grad=True)
    second_rgb = torch.tensor(3.0, requires_grad=True)
    first_rgb_return = LossReturn(
        name="rgb",
        lambda_=1.0,
        value=first_rgb,
        reduce_fn=lambda value, **_kwargs: value,
    )
    first_depth_return = LossReturn(
        name="depth",
        lambda_=1.0,
        value=first_depth,
        reduce_fn=lambda value, **_kwargs: value,
    )
    second_rgb_return = LossReturn(
        name="rgb",
        lambda_=1.0,
        value=second_rgb,
        reduce_fn=lambda value, **_kwargs: value,
    )
    batch_return = LossAggregatorBatchReturn(
        [
            LossAggregatorReturn(
                {
                    "rgb": first_rgb_return,
                    "depth": first_depth_return,
                }
            ),
            LossAggregatorReturn({"rgb": second_rgb_return}),
        ]
    )

    roots = batch_return.backward_roots()

    assert set(roots) == {"rgb", "depth"}
    assert roots["rgb"][0] is first_rgb_return.reduced_value
    assert roots["rgb"][1] is second_rgb_return.reduced_value
    assert roots["depth"][0] is first_depth_return.reduced_value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_accumulator_backward_attribution_preserves_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    vector = torch.tensor([2.0, 4.0], device="cuda", requires_grad=True)
    ppisp = torch.tensor(3.0, device="cuda", requires_grad=True)
    result = LossAccumulatorReturn(vector, {"rgb": 0, "ground": 1}, {"rgb": 1.0, "ground": 1.0})
    result.append_producer_loss(
        AccumulatorLoss(name="ppisp", value=ppisp, lambda_=0.5, reduce_fn=lambda value, **_: value)
    )
    roots = result.backward_roots()
    total = result.compute_total()
    assert set(roots) == {"rgb", "ground", "ppisp"}
    assert total.grad_fn is not None
    assert _collect_backward_node_owners(roots)[total.grad_fn] == set(result.names)
    pushes = Mock()
    pops = Mock()
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", pushes)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", pops)
    with backward_nvtx_ranges(roots):
        total.backward(retain_graph=True)
    torch.testing.assert_close(vector.grad, torch.ones_like(vector))
    torch.testing.assert_close(ppisp.grad, ppisp.new_tensor(0.5))
    assert pushes.call_count == pops.call_count > 0
    pushes.reset_mock()
    pops.reset_mock()
    total.backward()
    pushes.assert_not_called()
    pops.assert_not_called()


@pytest.mark.parametrize("backend", ["nccl", "gloo"])
def test_setup_distributed_recreates_gaussian_group_after_world(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    events: list[str] = []
    gaussian_groups = iter((object(), object()))
    configured_timeout = object()

    def make_strategy() -> DDPStrategySO:
        # __init__ needs a live cluster environment.
        strategy = object.__new__(DDPStrategySO)
        strategy._timeout = cast(Any, configured_timeout)
        strategy._process_group_backend = backend
        return strategy

    # Assert the world init is delegated to pytorch-lightning, not how it works.
    monkeypatch.setattr(base_module.DDPStrategy, "setup_distributed", lambda _self: events.append("init_world"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def new_group(*, timeout: object, **kwargs: Any) -> object:
        assert kwargs["backend"] == backend
        assert timeout is configured_timeout
        events.append("init_gaussian_group")
        return next(gaussian_groups)

    monkeypatch.setattr(torch.distributed, "new_group", new_group)

    first_strategy = make_strategy()
    second_strategy = make_strategy()
    first_strategy.setup_distributed()
    second_strategy.setup_distributed()

    # The Gaussian group is created after the world.
    assert events == ["init_world", "init_gaussian_group", "init_world", "init_gaussian_group"]
    assert second_strategy.gaussian_process_group is not first_strategy.gaussian_process_group


def test_setup_distributed_single_rank_does_not_create_gaussian_group(monkeypatch: pytest.MonkeyPatch) -> None:
    strategy = object.__new__(DDPStrategySO)
    strategy.gaussian_process_group = cast(Any, object())
    monkeypatch.setattr(base_module.DDPStrategy, "setup_distributed", lambda _self: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    new_group = Mock()
    monkeypatch.setattr(torch.distributed, "new_group", new_group)

    strategy.setup_distributed()

    new_group.assert_not_called()
    assert strategy.gaussian_process_group is None


def test_split_params_and_buffers_returns_contiguous_rank_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(base_module, "reset_incompatible_mcmc_visibility_state", lambda *_args, **_kwargs: None)

    full_states: dict[str, Any] = {"layer.positions": torch.arange(30.0).reshape(10, 3)}
    original_states = copy.deepcopy(full_states)
    strategy = types.SimpleNamespace(sharded_params_and_buffers=["layer.positions"])

    sharded_states = DDPStrategySO.split_params_and_buffers(cast(Any, strategy), full_states)

    positions = sharded_states["layer.positions"]
    assert positions.is_contiguous()
    torch.testing.assert_close(positions, original_states["layer.positions"][1::4])
    torch.testing.assert_close(full_states["layer.positions"], original_states["layer.positions"])


def test_split_optimizer_states_returns_contiguous_rank_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)

    full_states: dict[str, Any] = {
        "state": {
            0: {
                "step": torch.tensor(5.0),
                "exp_avg": torch.arange(30.0).reshape(10, 3),
                "exp_avg_sq": torch.arange(30.0).reshape(10, 3) + 1,
            }
        },
        "param_groups": [{"params": [0]}],
    }
    original_states = copy.deepcopy(full_states)
    strategy = types.SimpleNamespace(sharded_optimizer_state_indices=lambda _optimizer, _states: [0])

    sharded_states = DDPStrategySO.split_optimizer_states(
        cast(Any, strategy), cast(Any, types.SimpleNamespace()), full_states
    )

    for key in ("exp_avg", "exp_avg_sq"):
        moment = sharded_states["state"][0][key]
        assert moment.is_contiguous()
        torch.testing.assert_close(moment, original_states["state"][0][key][1::4])
        torch.testing.assert_close(full_states["state"][0][key], original_states["state"][0][key])
    torch.testing.assert_close(sharded_states["state"][0]["step"], full_states["state"][0]["step"])
    torch.testing.assert_close(full_states["state"][0]["step"], original_states["state"][0]["step"])
    assert full_states["param_groups"] == original_states["param_groups"]


@pytest.mark.parametrize("key", ["nre.rng.global_states", "nurec.rng.global_states"])
def test_checkpoint_load_restores_rank_rng_for_both_key_spellings(key: str) -> None:
    device = torch.device("cpu")
    with base_module.preserve_training_rng_state(device):
        states = []
        for seed in (17, 29):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            states.append(base_module.capture_global_rng_state(device))
        expected_python = random.random()
        expected_numpy = np.random.random(4)
        expected_torch = torch.rand(4)
        # Move all three streams beyond the checkpoint before resuming rank1.
        random.random()
        np.random.random(7)
        torch.rand(7)
        checkpoint = {
            "state_dict": {},
            "trainer.world_size": 2,
            "system.checkpoint.last_checkpoint_step": 11,
            "system.checkpoint.training_step_outputs": {},
            key: states,
        }
        system = types.SimpleNamespace(
            is_trainer_attached=False,
            load_state_dict=Mock(),
            trainer_config=types.SimpleNamespace(world_size=2),
            resume_weights_only=False,
            global_rank=1,
            device=device,
        )

        BaseSystem.on_load_checkpoint(cast(BaseSystem, system), checkpoint)

        assert random.random() == expected_python
        np.testing.assert_array_equal(np.random.random(4), expected_numpy)
        torch.testing.assert_close(torch.rand(4), expected_torch, rtol=0, atol=0)
        assert checkpoint[key] is states


@pytest.mark.parametrize("weights_only", [False, True])
def test_checkpoint_rng_current_key_precedence_and_weights_only_guard(
    monkeypatch: pytest.MonkeyPatch, weights_only: bool
) -> None:
    current_state = object()
    legacy_state = object()
    restore = Mock()
    monkeypatch.setattr(base_module, "restore_global_rng_state", restore)
    checkpoint = {
        "state_dict": {},
        "trainer.world_size": 1,
        "system.checkpoint.last_checkpoint_step": 11,
        "system.checkpoint.training_step_outputs": {},
        "nre.rng.global_states": [current_state],
        "nurec.rng.global_states": [legacy_state],
    }
    system = types.SimpleNamespace(
        is_trainer_attached=False,
        load_state_dict=Mock(),
        trainer_config=types.SimpleNamespace(world_size=1),
        resume_weights_only=weights_only,
        global_rank=0,
        device=torch.device("cpu"),
    )

    BaseSystem.on_load_checkpoint(cast(BaseSystem, system), checkpoint)

    if weights_only:
        restore.assert_not_called()
    else:
        restore.assert_called_once_with(current_state, system.device)


def test_teardown_releases_owned_gaussian_group(monkeypatch: pytest.MonkeyPatch) -> None:
    group = object()
    events: list[str] = []
    model = GaussiansComposite.__new__(GaussiansComposite)
    torch.nn.Module.__init__(model)
    model.gaussian_process_group = cast(Any, group)

    def record_drain() -> None:
        assert model.gaussian_process_group is None
        events.append("drain")

    drain = Mock(side_effect=record_drain)
    model.drain_fused_gather_generation_plan_refresh = drain
    system = types.SimpleNamespace(model=model)
    strategy = object.__new__(DDPStrategySO)
    strategy._model = cast(Any, system)
    strategy.gaussian_process_group = cast(Any, group)
    parent_teardowns: list[object] = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def destroy_process_group(process_group: object) -> None:
        assert process_group is group
        assert model.gaussian_process_group is None
        events.append("destroy")

    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroy_process_group)
    monkeypatch.setattr(base_module.DDPStrategy, "teardown", lambda self: parent_teardowns.append(self))

    strategy.teardown()

    assert events == ["drain", "destroy"]
    drain.assert_called_once_with()
    assert model.gaussian_process_group is None
    assert strategy.gaussian_process_group is None
    assert parent_teardowns == [strategy]


def test_teardown_releases_group_after_partial_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    group = object()
    strategy = object.__new__(DDPStrategySO)
    strategy._model = None
    strategy.gaussian_process_group = cast(Any, group)
    destroyed: list[object] = []
    parent_teardowns: list[object] = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroyed.append)
    monkeypatch.setattr(base_module.DDPStrategy, "teardown", lambda self: parent_teardowns.append(self))

    strategy.teardown()

    assert destroyed == [group]
    assert strategy.gaussian_process_group is None
    assert parent_teardowns == [strategy]


class _SetupSystem(_TestSystem):
    @property
    def trainer(self) -> Any:
        return self.__dict__["_setup_trainer"]

    @trainer.setter
    def trainer(self, value: Any) -> None:
        self.__dict__["_setup_trainer"] = value


def _make_setup_system(group: Any) -> tuple[_SetupSystem, GaussiansComposite]:
    system = object.__new__(_SetupSystem)
    torch.nn.Module.__init__(system)
    model = GaussiansComposite.__new__(GaussiansComposite)
    torch.nn.Module.__init__(model)
    model.gaussian_process_group = None
    system.model = model
    strategy = object.__new__(DDPStrategySO)
    strategy.gaussian_process_group = group
    system.trainer = types.SimpleNamespace(strategy=strategy)
    return system, model


def test_setup_installs_strategy_owned_gaussian_group(monkeypatch: pytest.MonkeyPatch) -> None:
    group = cast(Any, object())
    system, model = _make_setup_system(group)
    parent_setups: list[tuple[str, Any]] = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        BaseSystem,
        "setup",
        lambda self, stage: parent_setups.append((stage, self.model.gaussian_process_group)),
    )

    BaseSystemSO.setup(system, "fit")

    assert model.gaussian_process_group is group
    assert parent_setups == [("fit", group)]


def test_setup_rejects_missing_gaussian_group(monkeypatch: pytest.MonkeyPatch) -> None:
    system, _model = _make_setup_system(None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    parent_setup = Mock()
    monkeypatch.setattr(BaseSystem, "setup", parent_setup)

    with pytest.raises(RuntimeError, match="requires the dedicated process group"):
        BaseSystemSO.setup(system, "fit")

    parent_setup.assert_not_called()


@pytest.mark.parametrize("fail_finalization", [False, True])
@pytest.mark.parametrize("materialize_grad", [True, False], ids=["with-grad", "without-grad"])
def test_training_step_launches_and_resolves_optimizer_preparation_around_backward(
    materialize_grad: bool, fail_finalization: bool
) -> None:
    events: list[str] = []
    parameter = torch.nn.Parameter(torch.ones(()))

    class _Timer:
        def start(self) -> None:
            pass

        def stop(self, force: bool = False) -> None:
            del force

    class _Optimizer:
        param_groups = [{"params": [parameter]}]

        def zero_grad(self) -> None:
            parameter.grad = None

    optimizer = _Optimizer()

    class _Strategy:
        lr_scheduler_configs: list[object] = []

        def reduce_boolean_decision(self, decision: bool, *, all: bool) -> bool:
            del all
            return decision

        def optimizer_step(self, stepped_optimizer, closure) -> None:
            assert stepped_optimizer is optimizer
            del closure
            events.append("optimizer_step")

    strategy = _Strategy()
    progress = types.SimpleNamespace(
        increment_ready=lambda: None,
        increment_completed=lambda: None,
    )
    trainer = types.SimpleNamespace(
        strategy=strategy,
        should_stop=False,
        global_rank=0,
        profiler=types.SimpleNamespace(start=lambda _name: None, stop=lambda _name: None),
        fit_loop=types.SimpleNamespace(
            epoch_loop=types.SimpleNamespace(
                manual_optimization=types.SimpleNamespace(optim_step_progress=progress),
            )
        ),
    )
    pl_optimizer = types.SimpleNamespace(
        optimizer=optimizer,
        _optimizer=optimizer,
        _strategy=strategy,
    )

    def manual_backward(_loss: torch.Tensor) -> None:
        events.append("manual_backward")
        if materialize_grad:
            parameter.grad = torch.ones_like(parameter)

    class LossResult:
        def compute_total(self):
            events.append("finalize")
            if fail_finalization:
                raise RuntimeError("finalization failed")
            return torch.ones((), requires_grad=True)

    harness = types.SimpleNamespace(
        outer_loop_timer=_Timer(),
        inner_loop_timer=_Timer(),
        global_step=0,
        trainer=trainer,
        optimizers=lambda **_kwargs: pl_optimizer,
        training_losses=lambda _batch, _batch_idx: LossResult(),
        on_train_sample_start=lambda sample_index: None,
        on_training_losses_return=lambda _loss: None,
        manual_backward=manual_backward,
        _launch_optimizers_async_preparation=lambda: events.append("launch_optimizers"),
        _prepare_optimizers_after_backward=lambda: events.append("prepare_optimizers"),
        _project_parameters_after_optimizer_step=lambda: events.append("project_parameters"),
    )

    if fail_finalization:
        with pytest.raises(RuntimeError, match="finalization failed"):
            BaseSystem.training_step(cast(Any, harness), batch=cast(Any, None), batch_local_idx=0)
        assert events == ["finalize"]
        return

    BaseSystem.training_step(cast(Any, harness), batch=cast(Any, None), batch_local_idx=0)

    expected = ["finalize", "launch_optimizers", "manual_backward", "prepare_optimizers"]
    if materialize_grad:
        expected.append("optimizer_step")
    expected.append("project_parameters")
    assert events == expected


@pytest.mark.parametrize(("num_samples", "failing_backward"), [(1, None), (3, None), (1, 0), (3, 1), (3, 2)])
def test_training_step_gates_each_forward_and_backward_with_2n_gates(
    num_samples: int, failing_backward: int | None
) -> None:
    events: list[str] = []
    parameter = torch.nn.Parameter(torch.ones(()))
    failure = RuntimeError("backward failed")

    class _Timer:
        def start(self) -> None:
            pass

        def stop(self, force: bool = False) -> None:
            del force

    optimizer = types.SimpleNamespace(
        param_groups=[{"params": [parameter]}],
        zero_grad=lambda: events.append("zero_grad"),
    )

    class _Strategy:
        lr_scheduler_configs: list[object] = []

        def reduce_boolean_decision(self, decision: bool, *, all: bool) -> bool:
            del all
            events.append("gate")
            return decision

        def optimizer_step(self, stepped_optimizer, closure) -> None:
            del stepped_optimizer, closure
            events.append("optimizer_step")

    strategy = _Strategy()
    progress = types.SimpleNamespace(increment_ready=lambda: None, increment_completed=lambda: None)
    trainer = types.SimpleNamespace(
        strategy=strategy,
        should_stop=False,
        global_rank=0,
        profiler=types.SimpleNamespace(start=lambda _name: None, stop=lambda _name: None),
        fit_loop=types.SimpleNamespace(
            epoch_loop=types.SimpleNamespace(
                manual_optimization=types.SimpleNamespace(optim_step_progress=progress),
            )
        ),
    )
    pl_optimizer = types.SimpleNamespace(optimizer=optimizer, _optimizer=optimizer, _strategy=strategy)
    backward_scales: list[float] = []

    def training_losses(sample: int, _batch_idx: int) -> types.SimpleNamespace:
        events.append(f"forward{sample}")
        return types.SimpleNamespace(compute_total=lambda: torch.ones((), requires_grad=True))

    def manual_backward(loss: torch.Tensor) -> None:
        events.append("backward")
        backward_scales.append(float(loss))
        if failing_backward == len(backward_scales) - 1:
            raise failure
        parameter.grad = torch.ones_like(parameter)

    harness = types.SimpleNamespace(
        outer_loop_timer=_Timer(),
        inner_loop_timer=_Timer(),
        global_step=0,
        trainer=trainer,
        optimizers=lambda **_kwargs: pl_optimizer,
        training_losses=training_losses,
        on_train_sample_start=lambda sample_index: events.append(f"sample_start{sample_index}"),
        on_training_losses_return=lambda _loss: None,
        manual_backward=manual_backward,
        _launch_optimizers_async_preparation=lambda: events.append("launch"),
        _prepare_optimizers_after_backward=lambda: events.append("prepare"),
        _project_parameters_after_optimizer_step=lambda: None,
    )

    samples = list(range(num_samples))
    batch = samples if num_samples > 1 else samples[0]
    if failing_backward is None:
        BaseSystem.training_step(cast(Any, harness), batch=cast(Any, batch), batch_local_idx=0)
    else:
        with pytest.raises(RuntimeError) as caught:
            BaseSystem.training_step(cast(Any, harness), batch=cast(Any, batch), batch_local_idx=0)
        assert caught.value is failure

    observed_samples = num_samples if failing_backward is None else failing_backward + 1
    expected = ["zero_grad"]
    for sample in range(observed_samples):
        expected += [
            f"sample_start{sample}",
            f"forward{sample}",
            "gate",
            "launch",
            "backward",
        ]
        if sample != failing_backward:
            expected.append("prepare")
            if sample == num_samples - 1:
                expected.append("optimizer_step")
        expected.append("gate")
    assert events == expected
    assert events.count("gate") == 2 * observed_samples
    assert backward_scales == pytest.approx([1.0 / num_samples] * observed_samples)


class _TwoRankCollective:
    """Thread-backed boolean all-reduce that pairs calls by order, like a WORLD collective."""

    def __init__(self, timeout: float) -> None:
        self._barrier = threading.Barrier(2, timeout=timeout)
        self._votes = [False, False]

    def reduce_any(self, rank: int, decision: bool) -> bool:
        self._votes[rank] = decision
        self._barrier.wait()
        result = any(self._votes)
        # Keep the next call's vote from overwriting this one before every rank reads it.
        self._barrier.wait()
        return result


def _run_two_rank_training_step(fault_rank: int, fault_point: str) -> dict[int, BaseException | None]:
    collective = _TwoRankCollective(timeout=2.0)
    outcomes: dict[int, BaseException | None] = {}

    def run_rank(rank: int) -> None:
        parameter = torch.nn.Parameter(torch.ones(()))
        calls = {"forward": 0, "launch": 0, "prepare": 0}

        def maybe_fail(point: str) -> None:
            calls[point] += 1
            # The first launch/prepare and the second forward all sit between two accumulation samples.
            nth = 2 if point == "forward" else 1
            if rank == fault_rank and point == fault_point and calls[point] == nth:
                raise ValueError(f"injected {point} failure")

        class _Timer:
            def start(self) -> None:
                pass

            def stop(self, force: bool = False) -> None:
                del force

        class _Strategy:
            lr_scheduler_configs: list[object] = []

            def reduce_boolean_decision(self, decision: bool, *, all: bool) -> bool:
                del all
                return collective.reduce_any(rank, decision)

            def optimizer_step(self, stepped_optimizer, closure) -> None:
                del stepped_optimizer, closure

        strategy = _Strategy()
        optimizer = types.SimpleNamespace(
            param_groups=[{"params": [parameter]}],
            zero_grad=lambda: setattr(parameter, "grad", None),
        )
        progress = types.SimpleNamespace(increment_ready=lambda: None, increment_completed=lambda: None)
        trainer = types.SimpleNamespace(
            strategy=strategy,
            should_stop=False,
            global_rank=rank,
            profiler=types.SimpleNamespace(start=lambda _name: None, stop=lambda _name: None),
            fit_loop=types.SimpleNamespace(
                epoch_loop=types.SimpleNamespace(
                    manual_optimization=types.SimpleNamespace(optim_step_progress=progress),
                )
            ),
        )
        pl_optimizer = types.SimpleNamespace(optimizer=optimizer, _optimizer=optimizer, _strategy=strategy)

        def training_losses(_sample: int, _batch_idx: int) -> types.SimpleNamespace:
            # Mirrors GaussiansSystem.forward's coordinated MCMC publication check.
            with base_module.BroadcastExceptions(cast(Any, trainer)):
                pass
            maybe_fail("forward")
            return types.SimpleNamespace(compute_total=lambda: torch.ones((), requires_grad=True))

        def manual_backward(_loss: torch.Tensor) -> None:
            parameter.grad = torch.ones_like(parameter)

        harness = types.SimpleNamespace(
            outer_loop_timer=_Timer(),
            inner_loop_timer=_Timer(),
            global_step=0,
            trainer=trainer,
            optimizers=lambda **_kwargs: pl_optimizer,
            training_losses=training_losses,
            on_train_sample_start=lambda sample_index: None,
            on_training_losses_return=lambda _loss: None,
            manual_backward=manual_backward,
            _launch_optimizers_async_preparation=lambda: maybe_fail("launch"),
            _prepare_optimizers_after_backward=lambda: maybe_fail("prepare"),
            _project_parameters_after_optimizer_step=lambda: None,
        )

        try:
            BaseSystem.training_step(cast(Any, harness), batch=cast(Any, [0, 1]), batch_local_idx=0)
            outcomes[rank] = None
        except BaseException as error:
            outcomes[rank] = error

    threads = [threading.Thread(target=run_rank, args=(rank,), daemon=True) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in threads), "ranks deadlocked in training_step"
    return outcomes


@pytest.mark.parametrize("fault_point", ["prepare", "launch", "forward"])
@pytest.mark.parametrize("fault_rank", [0, 1])
def test_training_step_rank_local_accumulation_failure_aborts_all_ranks(fault_rank: int, fault_point: str) -> None:
    outcomes = _run_two_rank_training_step(fault_rank, fault_point)

    peer_rank = 1 - fault_rank
    assert isinstance(outcomes[fault_rank], ValueError), outcomes
    assert str(outcomes[fault_rank]) == f"injected {fault_point} failure"
    assert isinstance(outcomes[peer_rank], RuntimeError), outcomes
    assert "Aborting training due to exception in another rank" in str(outcomes[peer_rank])


def _run_training_step_with_scheduler(
    *,
    scheduler: object,
    interval: str,
    frequency: int,
    batch_local_idx: int,
    epoch_steps: tuple[int, int] | None,
    is_last_batch: bool = False,
    current_epoch: int = 0,
) -> None:
    parameter = torch.nn.Parameter(torch.ones(()))

    class _Timer:
        def start(self) -> None:
            pass

        def stop(self, force: bool = False) -> None:
            del force

    optimizer = types.SimpleNamespace(
        param_groups=[{"params": [parameter]}],
        zero_grad=lambda: setattr(parameter, "grad", None),
    )
    scheduler_config = types.SimpleNamespace(
        scheduler=scheduler,
        interval=interval,
        frequency=frequency,
        monitor="metric",
        strict=True,
    )

    class _Strategy:
        lr_scheduler_configs = [scheduler_config]

        @staticmethod
        def reduce_boolean_decision(decision: bool, *, all: bool) -> bool:
            del all
            return decision

    progress = types.SimpleNamespace(increment_ready=lambda: None, increment_completed=lambda: None)
    trainer = types.SimpleNamespace(
        strategy=_Strategy(),
        should_stop=False,
        global_rank=0,
        is_last_batch=is_last_batch,
        current_epoch=current_epoch,
        callback_metrics={"metric": torch.tensor(1.0)},
        profiler=types.SimpleNamespace(start=lambda _name: None, stop=lambda _name: None),
        fit_loop=types.SimpleNamespace(
            epoch_loop=types.SimpleNamespace(
                manual_optimization=types.SimpleNamespace(optim_step_progress=progress),
            )
        ),
    )
    pl_optimizer = types.SimpleNamespace(optimizer=optimizer, _optimizer=optimizer, _strategy=None)
    harness = types.SimpleNamespace(
        outer_loop_timer=_Timer(),
        inner_loop_timer=_Timer(),
        global_step=0,
        trainer=trainer,
        optimizers=lambda **_kwargs: pl_optimizer,
        training_losses=lambda _batch, _batch_idx: types.SimpleNamespace(
            compute_total=lambda: torch.ones((), requires_grad=True)
        ),
        on_train_sample_start=lambda sample_index: None,
        on_training_losses_return=lambda _loss: None,
        manual_backward=lambda _loss: setattr(parameter, "grad", torch.ones_like(parameter)),
        _launch_optimizers_async_preparation=lambda: None,
        _prepare_optimizers_after_backward=lambda: None,
        _project_parameters_after_optimizer_step=lambda: None,
        _lr_scheduler_epoch_steps=epoch_steps,
    )

    BaseSystem.training_step(cast(Any, harness), batch=cast(Any, None), batch_local_idx=batch_local_idx)


@pytest.mark.parametrize(("batch_local_idx", "expected_calls"), [(0, 3), (1, 3), (2, 4)])
def test_training_step_accelerates_step_lr_scheduler(batch_local_idx: int, expected_calls: int) -> None:
    scheduler = Mock()
    _run_training_step_with_scheduler(
        scheduler=scheduler,
        interval="step",
        frequency=1,
        batch_local_idx=batch_local_idx,
        epoch_steps=(10, 3),
    )
    assert scheduler.step.call_count == expected_calls


def test_training_step_preserves_step_scheduler_frequency_without_update() -> None:
    scheduler = Mock()
    _run_training_step_with_scheduler(
        scheduler=scheduler,
        interval="step",
        frequency=2,
        batch_local_idx=0,
        epoch_steps=None,
    )
    scheduler.step.assert_not_called()


def test_training_step_keeps_epoch_scheduler_unscaled() -> None:
    scheduler = Mock()
    _run_training_step_with_scheduler(
        scheduler=scheduler,
        interval="epoch",
        frequency=1,
        batch_local_idx=0,
        epoch_steps=(10, 3),
        is_last_batch=True,
    )
    scheduler.step.assert_called_once_with()


def test_training_step_rejects_accelerated_reduce_on_plateau() -> None:
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    with pytest.raises(RuntimeError, match="ReduceLROnPlateau"):
        _run_training_step_with_scheduler(
            scheduler=scheduler,
            interval="step",
            frequency=1,
            batch_local_idx=0,
            epoch_steps=(10, 3),
        )


def test_training_step_allows_single_reduce_on_plateau_update() -> None:
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    _run_training_step_with_scheduler(
        scheduler=scheduler,
        interval="step",
        frequency=2,
        batch_local_idx=1,
        epoch_steps=(4, 3),
    )
    assert scheduler.best == pytest.approx(1.0)


_ACCUMULATION_INITIAL = torch.tensor([0.5, -0.25])
_ACCUMULATION_SAMPLES = [
    torch.tensor([1.0, 2.0]),
    torch.tensor([-3.0, 0.5]),
    torch.tensor([0.25, -1.0]),
    torch.tensor([2.0, 2.0]),
    torch.tensor([-1.0, 4.0]),
]


def _accumulation_loss(parameter: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    return ((parameter * sample).sum() - 1.0) ** 2


def _make_accumulation_optimizer(parameter: torch.nn.Parameter) -> torch.optim.Optimizer:
    return torch.optim.SGD([parameter], lr=0.1)


def _make_accumulation_harness(parameter: torch.nn.Parameter) -> tuple[Any, list[str]]:
    events: list[str] = []
    optimizer = _make_accumulation_optimizer(parameter)

    class _Timer:
        def start(self) -> None:
            pass

        def stop(self, force: bool = False) -> None:
            del force

    scheduler_config = types.SimpleNamespace(
        scheduler=types.SimpleNamespace(step=lambda: events.append("scheduler_step")),
        interval="step",
        frequency=1,
    )

    class _Strategy:
        lr_scheduler_configs = [scheduler_config]

        @staticmethod
        def reduce_boolean_decision(decision: bool, *, all: bool) -> bool:
            del all
            return decision

        @staticmethod
        def optimizer_step(stepped_optimizer, closure) -> None:
            del closure
            stepped_optimizer.step()
            events.append("optimizer_step")

    strategy = _Strategy()
    progress = types.SimpleNamespace(increment_ready=lambda: None, increment_completed=lambda: None)
    trainer = types.SimpleNamespace(
        strategy=strategy,
        should_stop=False,
        global_rank=0,
        profiler=types.SimpleNamespace(start=lambda _name: None, stop=lambda _name: None),
        fit_loop=types.SimpleNamespace(
            epoch_loop=types.SimpleNamespace(
                manual_optimization=types.SimpleNamespace(optim_step_progress=progress),
            )
        ),
    )
    pl_optimizer = types.SimpleNamespace(optimizer=optimizer, _optimizer=optimizer, _strategy=strategy)

    def training_losses(sample: torch.Tensor, _batch_idx: int) -> types.SimpleNamespace:
        events.append("forward")
        return types.SimpleNamespace(compute_total=lambda: _accumulation_loss(parameter, sample))

    def manual_backward(loss: torch.Tensor) -> None:
        events.append("backward")
        loss.backward()

    harness = types.SimpleNamespace(
        outer_loop_timer=_Timer(),
        inner_loop_timer=_Timer(),
        global_step=0,
        trainer=trainer,
        optimizers=lambda **_kwargs: pl_optimizer,
        training_losses=training_losses,
        on_train_sample_start=lambda sample_index: None,
        on_training_losses_return=lambda _loss: None,
        manual_backward=manual_backward,
        _launch_optimizers_async_preparation=lambda: None,
        _prepare_optimizers_after_backward=lambda: None,
        _project_parameters_after_optimizer_step=lambda: None,
        _lr_scheduler_epoch_steps=None,
    )
    return cast(Any, harness), events


def _mean_loss_reference(groups: list[list[torch.Tensor]]) -> torch.Tensor:
    parameter = torch.nn.Parameter(_ACCUMULATION_INITIAL.clone())
    optimizer = _make_accumulation_optimizer(parameter)
    for group in groups:
        optimizer.zero_grad()
        torch.stack([_accumulation_loss(parameter, sample) for sample in group]).mean().backward()
        optimizer.step()
    return parameter.detach()


def test_training_step_matches_single_update_on_mean_loss() -> None:
    parameter = torch.nn.Parameter(_ACCUMULATION_INITIAL.clone())
    harness, events = _make_accumulation_harness(parameter)
    group = _ACCUMULATION_SAMPLES[:2]

    BaseSystem.training_step(harness, batch=cast(Any, group), batch_local_idx=0)

    torch.testing.assert_close(parameter.detach(), _mean_loss_reference([group]))
    assert events == ["forward", "backward", "forward", "backward", "optimizer_step", "scheduler_step"]


def test_training_step_normalizes_short_final_group_by_its_own_size() -> None:
    parameter = torch.nn.Parameter(_ACCUMULATION_INITIAL.clone())
    harness, events = _make_accumulation_harness(parameter)
    groups = [_ACCUMULATION_SAMPLES[:3], _ACCUMULATION_SAMPLES[3:]]

    for batch_local_idx, group in enumerate(groups):
        BaseSystem.training_step(harness, batch=cast(Any, group), batch_local_idx=batch_local_idx)

    torch.testing.assert_close(parameter.detach(), _mean_loss_reference(groups))
    assert events == [
        *(["forward", "backward"] * 3),
        "optimizer_step",
        "scheduler_step",
        *(["forward", "backward"] * 2),
        "optimizer_step",
        "scheduler_step",
    ]


@pytest.mark.parametrize("as_list", [False, True], ids=["bare-sample", "one-item-list"])
def test_training_step_single_sample_update_is_unchanged(as_list: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    parameter = torch.nn.Parameter(_ACCUMULATION_INITIAL.clone())
    harness, events = _make_accumulation_harness(parameter)
    sample = _ACCUMULATION_SAMPLES[0]
    gate_exits: list[object] = []
    original_exit = base_module.BroadcastExceptions.__exit__

    def count_broadcast_exceptions_blocks(self, exc_type, exc_val, exc_tb):
        gate_exits.append(exc_type)
        return original_exit(self, exc_type, exc_val, exc_tb)

    monkeypatch.setattr(base_module.BroadcastExceptions, "__exit__", count_broadcast_exceptions_blocks)

    BaseSystem.training_step(harness, batch=cast(Any, [sample] if as_list else sample), batch_local_idx=0)

    torch.testing.assert_close(parameter.detach(), _mean_loss_reference([[sample]]))
    assert events == ["forward", "backward", "optimizer_step", "scheduler_step"]
    assert gate_exits == [None, None]


def _make_final_epoch_harness(
    *,
    is_trainer_attached: bool = True,
    should_stop: bool = False,
    global_step: int = 0,
    max_steps: int = -1,
    current_epoch: int = 0,
    max_epochs: int | None = None,
) -> Any:
    trainer = types.SimpleNamespace(
        should_stop=should_stop,
        global_step=global_step,
        max_steps=max_steps,
        current_epoch=current_epoch,
        max_epochs=max_epochs,
    )
    return cast(Any, types.SimpleNamespace(is_trainer_attached=is_trainer_attached, trainer=trainer))


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, False),
        ({"is_trainer_attached": False, "should_stop": True}, False),
        ({"should_stop": True}, True),
        ({"global_step": 30, "max_steps": 30}, True),
        ({"global_step": 29, "max_steps": 30}, False),
        ({"global_step": 30, "max_steps": -1}, False),
        ({"current_epoch": 4, "max_epochs": 5}, True),
        ({"current_epoch": 3, "max_epochs": 5}, False),
        ({"current_epoch": 99, "max_epochs": None}, False),
        ({"current_epoch": 99, "max_epochs": -1}, False),
    ],
    ids=[
        "no-limits",
        "trainer-detached",
        "should-stop",
        "max-steps-reached",
        "max-steps-pending",
        "max-steps-unset",
        "max-epochs-reached",
        "max-epochs-pending",
        "max-epochs-none",
        "max-epochs-unset",
    ],
)
def test_is_final_train_epoch(kwargs: dict[str, Any], expected: bool) -> None:
    harness = _make_final_epoch_harness(**kwargs)

    assert BaseSystem._is_final_train_epoch(harness) is expected


def test_validation_start_creates_metrics_only_output_directory(tmp_path: Path, monkeypatch):
    system = object.__new__(_TestSystem)
    monkeypatch.setattr(_TestSystem, "global_step", 30_000, raising=False)
    system.__dict__["out_dir"] = str(tmp_path)
    system.__dict__["run_id"] = "metrics-only"
    system.__dict__["config"] = types.SimpleNamespace(
        test=types.SimpleNamespace(separate_val_dir_per_step=True),
    )
    system.__dict__["harmonizer_config"] = types.SimpleNamespace(
        inference=types.SimpleNamespace(enabled=False),
    )
    BaseSystem.on_validation_start(system)

    assert Path(system.val_dir) == tmp_path / "metrics-only" / "val" / "030000"
    assert Path(system.val_dir).is_dir()


def test_publish_existing_usdz_preserves_bytes(tmp_path):
    source = tmp_path / "000001.usdz"
    destination = tmp_path / "last.usdz"
    source.write_bytes(b"artifact")

    publish_existing_usdz(source, destination)

    assert destination.read_bytes() == source.read_bytes()
    assert destination.stat().st_ino == source.stat().st_ino


def test_publish_existing_usdz_isolated_from_numbered_artifact_rewrite(tmp_path):
    source = tmp_path / "000001.usdz"
    destination = tmp_path / "last.usdz"
    source.write_bytes(b"new artifact")
    destination.write_bytes(b"old artifact")

    publish_existing_usdz(source, destination)
    retry = tmp_path / ".000001.usdz.retry.tmp"
    retry.write_bytes(b"retried artifact")
    os.replace(retry, source)

    assert source.read_bytes() == b"retried artifact"
    assert destination.read_bytes() == b"new artifact"
    assert not list(tmp_path.glob(".last.usdz.*.tmp"))


def test_publish_existing_usdz_failure_preserves_previous_artifact(tmp_path, monkeypatch):
    source = tmp_path / "000001.usdz"
    destination = tmp_path / "last.usdz"
    source.write_bytes(b"new artifact")
    destination.write_bytes(b"old artifact")
    monkeypatch.setattr("nurec.utils.io.artifact_cache.os.link", Mock(side_effect=OSError("link failed")))

    with pytest.raises(OSError, match="link failed"):
        publish_existing_usdz(source, destination)

    assert destination.read_bytes() == b"old artifact"
    assert not list(tmp_path.glob(".last.usdz.*.tmp"))


def test_publish_existing_usdz_replace_failure_cleans_temporary_file(tmp_path, monkeypatch):
    source = tmp_path / "000001.usdz"
    destination = tmp_path / "last.usdz"
    source.write_bytes(b"new artifact")
    destination.write_bytes(b"old artifact")
    monkeypatch.setattr("nurec.utils.io.artifact_cache.os.replace", Mock(side_effect=OSError("replace failed")))

    with pytest.raises(OSError, match="replace failed"):
        publish_existing_usdz(source, destination)

    assert destination.read_bytes() == b"old artifact"
    assert not list(tmp_path.glob(".last.usdz.*.tmp"))


def test_start_ppisp_report_submit_failure_shuts_down_executor(monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = object()
    system.__dict__["_ppisp_report_future"] = None
    system.__dict__["_ppisp_report_executor"] = None
    executor = Mock()
    executor.submit.side_effect = RuntimeError("submit failed")
    executor.shutdown.side_effect = RuntimeError("shutdown failed")
    monkeypatch.setattr(base_module, "get_ppisp_from_model", Mock(return_value=object()))
    monkeypatch.setattr(base_module, "ThreadPoolExecutor", Mock(return_value=executor))

    with pytest.raises(RuntimeError, match="submit failed"):
        system._start_ppisp_report_export_rank_zero()

    executor.shutdown.assert_called_once_with(wait=True)
    assert system._ppisp_report_executor is None
    assert system._ppisp_report_future is None


def test_start_ppisp_report_executor_creation_failure_leaves_clean_state(monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = object()
    system.__dict__["_ppisp_report_future"] = None
    system.__dict__["_ppisp_report_executor"] = None
    monkeypatch.setattr(base_module, "get_ppisp_from_model", Mock(return_value=object()))
    monkeypatch.setattr(
        base_module,
        "ThreadPoolExecutor",
        Mock(side_effect=RuntimeError("executor creation failed")),
    )

    with pytest.raises(RuntimeError, match="executor creation failed"):
        system._start_ppisp_report_export_rank_zero()

    assert system._ppisp_report_executor is None
    assert system._ppisp_report_future is None


def test_start_ppisp_report_without_ppisp_skips_executor(monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = object()
    system.__dict__["_ppisp_report_future"] = None
    system.__dict__["_ppisp_report_executor"] = None
    executor_factory = Mock()
    monkeypatch.setattr(base_module, "get_ppisp_from_model", Mock(return_value=None))
    monkeypatch.setattr(base_module, "ThreadPoolExecutor", executor_factory)

    system._start_ppisp_report_export_rank_zero()

    executor_factory.assert_not_called()


def test_train_end_publishes_final_artifact_before_reporting_executor_failure(monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = object()
    system.__dict__["artifact_cache"] = types.SimpleNamespace(
        artifact_config=types.SimpleNamespace(enabled=True),
    )
    system.__dict__["_ppisp_report_future"] = None
    system.__dict__["_ppisp_report_executor"] = None
    write_last = Mock()
    monkeypatch.setattr(BaseSystem, "on_train_end", Mock())
    monkeypatch.setattr(base_module, "get_ppisp_from_model", Mock(return_value=object()))
    monkeypatch.setattr(
        base_module,
        "ThreadPoolExecutor",
        Mock(side_effect=RuntimeError("executor creation failed")),
    )
    monkeypatch.setattr(_TestSystem, "_write_last_artifact_rank_zero", write_last)

    with pytest.raises(RuntimeError, match="executor creation failed"):
        BaseSystemSO.on_train_end(system)

    write_last.assert_called_once_with()


def test_final_checkpoint_publication_does_not_start_ppisp_worker(tmp_path, monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["out_dir"] = str(tmp_path)
    system.__dict__["run_id"] = "run"
    system.__dict__["artifact_cache"] = object()
    system.__dict__["checkpoint_every_n_train_steps"] = 1
    system.__dict__["last_checkpoint_step"] = 7
    system.__dict__["_fabric"] = None
    system.__dict__["_jit_is_scripting"] = False
    system.__dict__["_trainer"] = types.SimpleNamespace(global_step=7, max_steps=7)
    populate = Mock()
    start_report = Mock(side_effect=AssertionError("worker started during checkpoint hook"))
    monkeypatch.setattr(_TestSystem, "populate_artifact_cache", populate)
    monkeypatch.setattr(_TestSystem, "_start_ppisp_report_export_rank_zero", start_report)
    monkeypatch.setattr(
        base_module,
        "write_artifact_cache",
        lambda _cache, path: path.write_bytes(b"artifact"),
    )

    system._populate_and_save_artifacts_rank_zero({})

    populate.assert_called_once_with({})
    start_report.assert_not_called()
    assert (tmp_path / "run" / "artifacts" / "000007.usdz").read_bytes() == b"artifact"


def test_failed_artifact_population_does_not_reuse_previous_numbered_artifact(tmp_path, monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["out_dir"] = str(tmp_path)
    system.__dict__["run_id"] = "run"
    system.__dict__["artifact_cache"] = object()
    previous_artifact = tmp_path / "run" / "artifacts" / "000006.usdz"
    previous_artifact.parent.mkdir(parents=True)
    previous_artifact.write_bytes(b"stale")
    system.__dict__["_last_step_artifact_path"] = previous_artifact
    monkeypatch.setattr(
        _TestSystem,
        "populate_artifact_cache",
        Mock(side_effect=OSError("population failed")),
    )

    with pytest.raises(OSError, match="population failed"):
        system._populate_and_save_artifacts_rank_zero({})

    monkeypatch.setattr(
        base_module,
        "write_artifact_cache",
        lambda _cache, path: path.write_bytes(b"fresh"),
    )
    system._write_last_artifact_rank_zero()

    assert system._last_step_artifact_path is None
    assert (previous_artifact.parent / "last.usdz").read_bytes() == b"fresh"


def test_failed_numbered_artifact_is_not_reused_as_last(tmp_path, monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["out_dir"] = str(tmp_path)
    system.__dict__["run_id"] = "run"
    system.__dict__["artifact_cache"] = object()
    system.__dict__["checkpoint_every_n_train_steps"] = 1
    system.__dict__["last_checkpoint_step"] = 7
    system.__dict__["_last_step_artifact_path"] = None
    system.__dict__["_ppisp_report_future"] = None
    system.__dict__["_ppisp_report_executor"] = None
    system.__dict__["_fabric"] = None
    system.__dict__["_jit_is_scripting"] = False
    system.__dict__["_trainer"] = types.SimpleNamespace(global_step=7, max_steps=7)
    monkeypatch.setattr(_TestSystem, "populate_artifact_cache", Mock())
    monkeypatch.setattr(
        base_module,
        "write_artifact_cache",
        Mock(side_effect=OSError("write failed")),
    )

    with pytest.raises(OSError, match="write failed"):
        system._populate_and_save_artifacts_rank_zero({})

    assert system._last_step_artifact_path is None


def test_train_end_joins_ppisp_worker_when_artifact_write_fails(monkeypatch):
    system = object.__new__(_TestSystem)
    system.__dict__["artifact_cache"] = types.SimpleNamespace(
        artifact_config=types.SimpleNamespace(enabled=True),
    )
    report_future = Mock()
    report_future.result.side_effect = BaseException("report failed")
    report_executor = Mock()
    report_executor.shutdown.side_effect = RuntimeError("shutdown failed")
    system.__dict__["_ppisp_report_future"] = report_future
    system.__dict__["_ppisp_report_executor"] = report_executor
    monkeypatch.setattr(BaseSystem, "on_train_end", Mock())
    monkeypatch.setattr(
        _TestSystem,
        "_write_last_artifact_rank_zero",
        Mock(side_effect=OSError("artifact failed")),
    )

    with pytest.raises(OSError, match="artifact failed"):
        BaseSystemSO.on_train_end(system)

    report_executor.shutdown.assert_called_once_with(wait=True)
    assert system._ppisp_report_executor is None
    assert system._ppisp_report_future is None


def _make_ground_mesh_config(**overrides):
    values = {
        "step_frame": 1,
        "lidar_ids": None,
        "camera_ids": None,
        "min_ray_length": 0.1,
        "ground_compat_max_distance": 0.5,
        "ground_compat_max_angle_deg": 60.0,
        "z_offset": 0.0,
        "num_plane_hypotheses": 100,
        "plane_max_distance": 0.3,
        "plane_max_angle_deg": 30,
        "plane_min_eval_points": 1000,
        "plane_max_eval_points": 10000,
        "plane_min_inliers": 1000,
        "enable_plane_extension": False,
        "voxel_size": 0.1,
        "min_points_per_voxel": 1,
        "smoothing_passes": 10,
        "colored": False,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _make_ground_mesh_settings(**overrides) -> GroundMeshReconstructionSettings:
    return GroundMeshReconstructionSettings.from_mapping(_make_ground_mesh_config(**overrides))


def test_collect_metric_with_lidar_metadata_uses_per_lidar_bucket():
    system = object.__new__(_TestSystem)
    system.__dict__["datamodule"] = types.SimpleNamespace(get_datasource=lambda: _FakeDataSource())
    system.__dict__["logger_enabled"] = False
    system.__dict__["_validation_metrics_collector"] = MetricsCollector(
        train_config_name="test_config",
        mode="val",
        run_id="test_run",
    )

    frame_meta = FrameMeta(unique_sensor_idx=0, unique_frame_idx=7, training_frame_idx=-1)

    _TestSystem.collect_metric(
        system,
        "test/raydrop_accuracy",
        0.25,
        is_lidar=True,
        frame_meta=frame_meta,
        sequence_id="test_sequence",
    )

    sequence_samples = system._validation_metrics_collector._samples.per_sequence["test_sequence"]
    assert sequence_samples.per_camera == {}
    assert set(sequence_samples.per_lidar) == {"lidar_gt_top_p128"}

    metric_samples = sequence_samples.per_lidar["lidar_gt_top_p128"]["test/raydrop_accuracy"]
    assert len(metric_samples) == 1
    assert metric_samples[0].value == 0.25
    assert metric_samples[0].unique_frame_idx == 7


def test_artifact_ground_mesh_config_defaults_to_delaunay():
    from nurec.config.checkpoint import ArtifactConfig

    ground = ArtifactConfig().mesh.ground
    assert ground.mesh_topology == "delaunay"
    assert GroundMeshReconstructionSettings.from_mapping(ground).mesh_topology == "delaunay"


@pytest.mark.parametrize("mesh_topology", [None, "grid"])
def test_populate_artifact_cache_forwards_mesh_topology(
    monkeypatch: pytest.MonkeyPatch, mesh_topology: str | None
) -> None:
    """Explicit grid and the omitted default both reach reconstruction."""
    from nurec.config.checkpoint import ArtifactConfig

    captured: list[str] = []

    def fake_reconstruct(**kwargs):
        captured.append(kwargs["mesh_topology"])
        vertices = np.zeros((3, 3), dtype=np.float32)
        triangles = np.zeros((1, 3), dtype=np.int32)
        return vertices, triangles, vertices, None, None, None, None, None, None

    monkeypatch.setattr(base_module, "reconstruct_ground_mesh_from_points", fake_reconstruct)
    monkeypatch.setattr(
        base_module,
        "serialize_mesh",
        lambda **_kwargs: [NamedSerialized(filename="mesh_ground.ply", serialized=b"ok")],
    )
    monkeypatch.setattr(base_module, "get_nominal_ground_point_under_lidar", lambda *_args, **_kwargs: np.zeros(3))
    monkeypatch.setattr(base_module, "rig_trajectories_time_range", lambda _rig: types.SimpleNamespace(start=0))

    datasource = object.__new__(base_module.NCOREDataSource)
    datasource.world_to_nurec = types.SimpleNamespace(inverse=lambda: np.eye(4))
    datasource.get_track_split_metadata = lambda: None
    datasource.get_semantic_classes_map = lambda **_kwargs: None
    monkeypatch.setattr(datasource, "get_point_clouds", lambda **_kwargs: iter(()))
    monkeypatch.setattr(datasource, "get_rig_trajectories", lambda: None)

    ground_kwargs: dict[str, Any] = {"enabled": True}
    if mesh_topology is not None:
        ground_kwargs["mesh_topology"] = mesh_topology
    artifact_config = ArtifactConfig(
        enabled=False,
        checkpoint=ArtifactConfig.ArtifactCheckpointConfig(enabled=False),
        parsed_config=ArtifactConfig.ParsedConfigConfig(enabled=False),
        mesh=ArtifactConfig.MeshConfig(ground=ArtifactConfig.MeshConfig.GroundMeshConfig(**ground_kwargs)),
        rig_trajectories=ArtifactConfig.RigTrajectoriesConfig(enabled=False),
        firing_patterns=ArtifactConfig.FiringPatternsConfig(enabled=False),
        sequence_tracks=ArtifactConfig.SequenceTracksConfig(enabled=False),
    )
    system = object.__new__(_TestSystem)
    system.__dict__["datamodule"] = types.SimpleNamespace(get_datasource=lambda: datasource)
    system.__dict__["model"] = types.SimpleNamespace()
    system.__dict__["dataset_path"] = "not-a-file"
    system.__dict__["cached_config"] = types.SimpleNamespace()
    artifact_cache = ArtifactCache(artifact_config=artifact_config)
    artifact_cache.datasource_summary = NamedSerialized(filename="datasource_summary.json", serialized="{}")
    system.__dict__["artifact_cache"] = artifact_cache

    _TestSystem.populate_artifact_cache(system, {})

    assert captured == ["delaunay" if mesh_topology is None else mesh_topology]


def test_get_cached_ground_mesh_artifact_reuses_matching_mesh_without_colors():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)

    model = object.__new__(GaussiansComposite)
    model.gaussians_nodes = {
        "road": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(vertices=vertices, faces=faces, colors=colors),
            ground_mesh_artifact_settings=_make_ground_mesh_settings(),
        )
    }
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = model

    mesh = _TestSystem._get_cached_ground_mesh_artifact(system, _make_ground_mesh_config(colored=False))

    assert mesh is not None
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)
    assert mesh.colors is None


def test_get_cached_ground_mesh_artifact_reuses_matching_mesh_with_colors():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)

    model = object.__new__(GaussiansComposite)
    model.gaussians_nodes = {
        "road": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(vertices=vertices, faces=faces, colors=colors),
            ground_mesh_artifact_settings=_make_ground_mesh_settings(),
        )
    }
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = model

    mesh = _TestSystem._get_cached_ground_mesh_artifact(system, _make_ground_mesh_config(colored=True))

    assert mesh is not None
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)
    np.testing.assert_array_equal(mesh.colors, colors)


def test_get_cached_ground_mesh_artifact_rejects_missing_colors_when_required():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    model = object.__new__(GaussiansComposite)
    model.gaussians_nodes = {
        "road": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(vertices=vertices, faces=faces, colors=None),
            ground_mesh_artifact_settings=_make_ground_mesh_settings(),
        )
    }
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = model

    assert _TestSystem._get_cached_ground_mesh_artifact(system, _make_ground_mesh_config(colored=True)) is None


def test_get_cached_ground_mesh_artifact_rejects_mismatched_settings():
    model = object.__new__(GaussiansComposite)
    model.gaussians_nodes = {
        "road": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(
                vertices=np.zeros((3, 3), dtype=np.float32), faces=np.zeros((1, 3), dtype=np.int32)
            ),
            ground_mesh_artifact_settings=_make_ground_mesh_settings(voxel_size=0.2),
        )
    }
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = model

    assert _TestSystem._get_cached_ground_mesh_artifact(system, _make_ground_mesh_config(voxel_size=0.1)) is None


def test_get_cached_ground_mesh_artifact_rejects_mismatched_z_offset():
    model = object.__new__(GaussiansComposite)
    model.gaussians_nodes = {
        "road": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(
                vertices=np.zeros((3, 3), dtype=np.float32), faces=np.zeros((1, 3), dtype=np.int32)
            ),
            ground_mesh_artifact_settings=_make_ground_mesh_settings(z_offset=-0.3),
        )
    }
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = model

    assert _TestSystem._get_cached_ground_mesh_artifact(system, _make_ground_mesh_config(z_offset=0.0)) is None


def test_get_cached_ground_mesh_artifact_picks_largest_when_multiple_match():
    small_vertices = np.zeros((3, 3), dtype=np.float32)
    small_faces = np.zeros((1, 3), dtype=np.int32)
    large_vertices = np.zeros((10, 3), dtype=np.float32)
    large_faces = np.zeros((4, 3), dtype=np.int32)
    settings = _make_ground_mesh_settings()

    model = object.__new__(GaussiansComposite)
    model.gaussians_nodes = {
        "first": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(vertices=small_vertices, faces=small_faces),
            ground_mesh_artifact_settings=settings,
        ),
        "second": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(vertices=large_vertices, faces=large_faces),
            ground_mesh_artifact_settings=settings,
        ),
    }
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = model

    mesh = _TestSystem._get_cached_ground_mesh_artifact(system, _make_ground_mesh_config(colored=False))

    assert mesh is not None
    assert len(mesh.vertices) == 10
    assert len(mesh.faces) == 4


def test_get_cached_ground_mesh_artifact_prefers_colored_when_shapes_tie():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    colors = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    settings = _make_ground_mesh_settings()

    model = object.__new__(GaussiansComposite)
    model.gaussians_nodes = {
        "uncolored": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(vertices=vertices, faces=faces, colors=None),
            ground_mesh_artifact_settings=settings,
        ),
        "colored": types.SimpleNamespace(
            ground_mesh_artifact=Mesh(vertices=vertices, faces=faces, colors=colors),
            ground_mesh_artifact_settings=settings,
        ),
    }
    system = object.__new__(_TestSystem)
    system.__dict__["model"] = model

    mesh = _TestSystem._get_cached_ground_mesh_artifact(system, _make_ground_mesh_config(colored=True))

    assert mesh is not None
    np.testing.assert_array_equal(mesh.colors, colors)


class _RecordingOptimizer:
    """Minimal optimizer stand-in recording load_state_dict calls.

    Only needs the surface DDPStrategySO.load_optimizer_state_dict touches: an empty ``state``
    (for the device-transfer no-op) and a recordable ``load_state_dict``.
    """

    def __init__(self):
        self.state: dict = {}
        self.loaded_state = None

    def load_state_dict(self, state_dict):
        self.loaded_state = state_dict


def _legacy_selective_state(name: str, value: float) -> dict[str, Any]:
    return {
        "state": {
            0: {
                "step": torch.tensor(7.0),
                "exp_avg": torch.tensor([[value]]),
                "exp_avg_sq": torch.tensor([[value + 1.0]]),
            }
        },
        "param_groups": [
            {
                "params": [0],
                "name": name,
                "lr": value,
            }
        ],
    }


def test_legacy_selective_adam_migration_preserves_unrelated_unnamed_state(monkeypatch):
    monkeypatch.setattr("nurec.utils.optim.has_adam", lambda: True)
    names = ["road.positions", "road.densities", "road.scales", "road.rotations"]
    optimizer = SelectiveAdam([{"params": [torch.nn.Parameter(torch.zeros(2, 1))], "name": name} for name in names])
    unrelated = _RecordingOptimizer()
    unrelated.param_groups = [{"params": []}]
    unrelated_state = {"state": {}, "param_groups": [{"params": []}]}
    legacy = [_legacy_selective_state(name, float(index + 1)) for index, name in enumerate(names)]

    migrated = base_module.migrate_legacy_selective_adam_states(
        [cast(Any, unrelated), optimizer], [unrelated_state, *legacy]
    )

    assert migrated[0] == unrelated_state
    merged = migrated[1]
    assert [group["name"] for group in merged["param_groups"]] == names
    assert [group["params"] for group in merged["param_groups"]] == [[0], [1], [2], [3]]
    assert [merged["state"][index]["exp_avg"].item() for index in range(4)] == [1.0, 2.0, 3.0, 4.0]


def test_consolidated_selective_adam_checkpoint_passes_through_unchanged(monkeypatch):
    monkeypatch.setattr("nurec.utils.optim.has_adam", lambda: True)
    names = ["road.positions", "road.densities", "road.scales", "road.rotations"]

    def make_optimizer() -> SelectiveAdam:
        return SelectiveAdam([{"params": [torch.nn.Parameter(torch.zeros(2, 1))], "name": name} for name in names])

    source = make_optimizer()
    # The last group stays cold: Adam creates state lazily and a checkpoint may omit it.
    for index, group in enumerate(source.param_groups[:-1]):
        source.state[group["params"][0]] = {
            "step": torch.tensor(5.0),
            "exp_avg": torch.full((2, 1), float(index + 1)),
            "exp_avg_sq": torch.full((2, 1), float(index + 2)),
        }
    saved = copy.deepcopy(source.state_dict())

    passthrough = base_module.migrate_legacy_selective_adam_states([make_optimizer()], [saved])

    assert len(passthrough) == 1
    assert passthrough[0]["param_groups"] == saved["param_groups"]
    assert passthrough[0]["state"].keys() == saved["state"].keys()

    resumed = make_optimizer()
    strategy = base_module.SingleDeviceStrategySO(device=torch.device("cpu"))
    strategy.optimizers = [resumed]
    strategy.load_optimizer_state_dict({"optimizer_states": [saved]})

    for source_group, resumed_group in zip(source.param_groups[:-1], resumed.param_groups[:-1], strict=True):
        source_state = source.state[source_group["params"][0]]
        resumed_state = resumed.state[resumed_group["params"][0]]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(resumed_state[key], source_state[key])
    assert resumed.param_groups[-1]["params"][0] not in resumed.state


def test_legacy_migration_rejects_short_trailing_and_mismatched_checkpoints(monkeypatch):
    monkeypatch.setattr("nurec.utils.optim.has_adam", lambda: True)
    names = ["road.positions", "road.densities", "road.scales", "road.rotations"]
    optimizer = SelectiveAdam([{"params": [torch.nn.Parameter(torch.zeros(2, 1))], "name": name} for name in names])
    legacy = [_legacy_selective_state(name, float(index + 1)) for index, name in enumerate(names)]
    unrelated = _RecordingOptimizer()
    unrelated.param_groups = [{"params": []}]
    unrelated_state = {"state": {}, "param_groups": [{"params": []}]}

    # The migration consumed every state, so a later optimizer finds none left.
    with pytest.raises(ValueError, match="fewer optimizer states"):
        base_module.migrate_legacy_selective_adam_states([optimizer, cast(Any, unrelated)], legacy)

    # A migration happened, so leftover states cannot be ignored.
    with pytest.raises(ValueError, match="unmatched optimizer states"):
        base_module.migrate_legacy_selective_adam_states([optimizer], [*legacy, unrelated_state])

    # Without any migration the list passes through and the strategy rejects the count mismatch.
    strategy = base_module.SingleDeviceStrategySO(device=torch.device("cpu"))
    strategy.optimizers = [cast(Any, unrelated)]
    with pytest.raises(ValueError, match="optimizer count mismatch"):
        strategy.load_optimizer_state_dict({"optimizer_states": [unrelated_state, unrelated_state]})
    assert unrelated.loaded_state is None


@pytest.fixture
def four_name_legacy_migration(monkeypatch):
    monkeypatch.setattr("nurec.utils.optim.has_adam", lambda: True)
    names = ["road.positions", "road.densities", "road.scales", "road.rotations"]
    optimizer = SelectiveAdam([{"params": [torch.nn.Parameter(torch.zeros(2, 1))], "name": name} for name in names])
    legacy = [_legacy_selective_state(name, float(index + 1)) for index, name in enumerate(names)]
    return optimizer, legacy


def _wrong_group_name(optimizer, legacy):
    legacy[2]["param_groups"][0]["name"] = "road.wrong"


def _corrupted_position_name(optimizer, legacy):
    legacy[0]["param_groups"][0]["name"] = "road.corrupted_positions"


def _missing_position_name(optimizer, legacy):
    legacy[0]["param_groups"][0].pop("name")


def _missing_fourth_group_list(optimizer, legacy):
    densities = legacy.pop(1)
    legacy[0]["param_groups"].append(dict(densities["param_groups"][0], params=[1]))
    legacy[0]["state"][1] = densities["state"][0]
    legacy.append({"state": {}})


def _duplicate_parameter_ids(optimizer, legacy):
    optimizer.param_groups[0]["params"].append(torch.nn.Parameter(torch.zeros(2, 1)))
    legacy[0]["param_groups"][0]["params"] = [0, 0]


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        pytest.param(_wrong_group_name, "Malformed legacy SelectiveAdam migration", id="wrong-group-name"),
        pytest.param(
            _corrupted_position_name, "Malformed legacy SelectiveAdam migration", id="corrupted-position-name"
        ),
        pytest.param(_missing_position_name, "Malformed legacy SelectiveAdam migration", id="missing-position-name"),
        pytest.param(
            _missing_fourth_group_list, "Malformed legacy SelectiveAdam migration", id="missing-fourth-group-list"
        ),
        pytest.param(_duplicate_parameter_ids, "Duplicate legacy optimizer parameter id", id="duplicate-parameter-ids"),
    ],
)
def test_malformed_legacy_migration_is_rejected_atomically(four_name_legacy_migration, corrupt, message):
    optimizer, legacy = four_name_legacy_migration
    corrupt(optimizer, legacy)
    original = copy.deepcopy(legacy)

    with pytest.raises(ValueError, match=message):
        base_module.migrate_legacy_selective_adam_states([optimizer], legacy)

    assert legacy == original


def test_legacy_migration_preserves_cold_group_in_warmed_general_optimizer(monkeypatch):
    monkeypatch.setattr("nurec.utils.optim.has_adam", lambda: True)
    names = [
        "road.positions",
        "road.densities",
        "road.scales",
        "road.features_albedo",
        "road.camera_extra_signal",
    ]
    optimizer = SelectiveAdam([{"params": [torch.nn.Parameter(torch.zeros(2, 1))], "name": name} for name in names])
    legacy = [_legacy_selective_state(name, float(index + 1)) for index, name in enumerate(names[:3])]
    warmed = _legacy_selective_state(names[3], 4.0)
    cold_group = {
        "params": [1],
        "name": names[4],
        "lr": 5.0,
    }
    warmed["param_groups"].append(cold_group)
    legacy.append(warmed)

    migrated = base_module.migrate_legacy_selective_adam_states([optimizer], legacy)

    assert len(migrated) == 1
    assert [group["params"] for group in migrated[0]["param_groups"]] == [[0], [1], [2], [3], [4]]
    assert set(migrated[0]["state"]) == {0, 1, 2, 3}


@pytest.mark.parametrize(("rank", "expected_rows"), [(0, [0, 2, 4]), (1, [1, 3])])
def test_split_optimizer_states_shards_warm_rows_and_preserves_cold_state(monkeypatch, rank, expected_rows):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(base_module.BaseModel, "is_sharded", staticmethod(lambda _parameter: True))
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(5, 1)) for _ in range(2)])
    checkpoint = optimizer.state_dict()
    warm_id, cold_id = checkpoint["param_groups"][0]["params"]
    rows = torch.arange(5.0).unsqueeze(1)
    checkpoint["state"][warm_id] = {"step": torch.tensor(7.0), "exp_avg": rows, "exp_avg_sq": rows + 10}
    strategy = types.SimpleNamespace(
        sharded_optimizer_state_indices=DDPStrategySO._present_sharded_optimizer_state_indices,
    )

    split = DDPStrategySO.split_optimizer_states(cast(DDPStrategySO, strategy), optimizer, checkpoint)

    assert cold_id not in split["state"]
    state = split["state"][warm_id]
    expected = torch.tensor(expected_rows, dtype=rows.dtype).unsqueeze(1)
    assert torch.equal(state["exp_avg"], expected)
    assert torch.equal(state["exp_avg_sq"], expected + 10)
    assert torch.equal(state["step"], torch.tensor(7.0))
    assert checkpoint["state"][warm_id]["exp_avg"].shape == (5, 1)


@pytest.mark.parametrize(
    ("local_warm", "peer_counts", "uneven"),
    [
        ((True, False), (2, 0), None),
        ((False, False), (0, 0), None),
        ((True, False), (0, 0), "['0 (first)']"),
        ((False, False), (2, 0), "['0 (first)']"),
        ((True, True), (2, 0), "['1 (second)']"),
    ],
)
def test_ddp_optimizer_state_requires_rank_uniform_sharded_state(monkeypatch, local_warm, peer_counts, uneven):
    parameters = [torch.nn.Parameter(torch.zeros(3, 1)) for _ in range(2)]
    optimizer = torch.optim.Adam(
        [{"params": [parameter], "name": name} for parameter, name in zip(parameters, ("first", "second"), strict=True)]
    )
    for parameter, warm in zip(parameters, local_warm, strict=True):
        if warm:
            parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    strategy = object.__new__(DDPStrategySO)
    strategy._lightning_module = types.SimpleNamespace()
    strategy.gaussian_process_group = object()
    strategy.sharded_optimizer_state_indices = types.MethodType(
        lambda _self, optimizer, state: DDPStrategySO._present_sharded_optimizer_state_indices(optimizer, state),
        strategy,
    )
    gathered = []

    def all_reduce(tensor, op, group):
        assert op == torch.distributed.ReduceOp.MAX
        assert group is strategy.gaussian_process_group
        peer = torch.tensor(peer_counts, dtype=tensor.dtype)
        tensor.copy_(torch.maximum(tensor, torch.cat([peer, -peer])))

    def all_gather(states, **_kwargs):
        gathered.append(sorted(states))
        return states

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(base_module.BaseModel, "is_sharded", staticmethod(lambda _parameter: True))
    monkeypatch.setattr(DDPStrategySO, "root_device", property(lambda _self: torch.device("cpu")))
    monkeypatch.setattr(base_module.DDPStrategy, "optimizer_state", lambda _self, optimizer: optimizer.state_dict())
    monkeypatch.setattr(base_module, "distributed_all_gather_gaussian_parameters", all_gather)

    if uneven is None:
        saved = strategy.optimizer_state(optimizer)
        warm_indices = [index for index, warm in enumerate(local_warm) if warm]
        assert sorted(saved["state"]) == warm_indices
        assert gathered == [[f"{index}/{key}" for index in warm_indices for key in ("exp_avg", "exp_avg_sq")]]
    else:
        with pytest.raises(ValueError, match=re.escape(f"differs between ranks for state indices {uneven}:")):
            strategy.optimizer_state(optimizer)
        assert gathered == []


@pytest.mark.parametrize("strategy_kind", ["single", "ddp"])
def test_legacy_migration_ddp_split_load_save_and_continue_with_cold_group(monkeypatch, strategy_kind):
    assert torch.cuda.is_available()
    declared_names = [
        "road.positions",
        "road.densities",
        "road.scales",
        "road.features_albedo",
        "road.features_specular",
        "road.rotations",
        "road.extra_signal",
        "road.camera_extra_signal",
        "road.lidar_extra_signal",
    ]
    active_names = [name for name in declared_names if name not in {"road.extra_signal", "road.lidar_extra_signal"}]
    widths = (3, 1, 3, 3, 45, 4, 20)
    generator = torch.Generator(device="cuda").manual_seed(36)
    initial = [torch.randn(11, width, device="cuda", generator=generator) for width in widths]

    def groups(values):
        return [
            {
                "params": [torch.nn.Parameter(value.clone())],
                "name": name,
                "lr": 1e-3 * (index + 1),
                "mask_mode": "dense",
            }
            for index, (name, value) in enumerate(zip(active_names, values, strict=True))
        ]

    legacy_groups = groups(initial)
    legacy_optimizers = [
        SelectiveAdam(partition, betas=(0.9, 0.99), eps=1e-15, selective_enabled=False)
        for partition in (legacy_groups[:1], legacy_groups[1:2], legacy_groups[2:3], legacy_groups[3:])
    ]
    legacy_scheduler = torch.optim.lr_scheduler.ExponentialLR(legacy_optimizers[0], gamma=0.5)
    first_gradients = [torch.full_like(value, 0.01 * (index + 1)) for index, value in enumerate(initial)]
    for group, gradient in zip(legacy_groups[:-1], first_gradients[:-1], strict=True):
        group["params"][0].grad = gradient
    for optimizer in legacy_optimizers:
        optimizer.step()
    legacy_scheduler.step()

    merged_groups = groups([group["params"][0].detach() for group in legacy_groups])
    merged = SelectiveAdam(merged_groups, betas=(0.9, 0.99), eps=1e-15, selective_enabled=False)
    merged_scheduler = ParamGroupExponentialLR(merged, gamma=0.9, param_group_name="road.positions")
    checkpoint = {"optimizer_states": [optimizer.state_dict() for optimizer in legacy_optimizers]}

    strategy = object.__new__(DDPStrategySO)
    strategy._optimizers = [merged]
    strategy._lightning_module = types.SimpleNamespace()
    strategy.gaussian_process_group = None
    strategy.sharded_optimizer_state_indices = types.MethodType(
        lambda _self, optimizer, state: DDPStrategySO._present_sharded_optimizer_state_indices(optimizer, state),
        strategy,
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(base_module.BaseModel, "is_sharded", staticmethod(lambda _parameter: True))
    monkeypatch.setattr(DDPStrategySO, "root_device", property(lambda _self: torch.device("cuda")))

    if strategy_kind == "single":
        strategy = base_module.SingleDeviceStrategySO(device=torch.device("cuda"))
        strategy.optimizers = [merged]
    strategy.load_optimizer_state_dict(checkpoint)
    merged_scheduler.load_state_dict(legacy_scheduler.state_dict())

    assert len(declared_names) == 9
    assert len(merged.param_groups) == 7
    assert len(merged.state) == 6
    for legacy_group, merged_group in zip(legacy_groups[:-1], merged.param_groups[:-1], strict=True):
        legacy_parameter = legacy_group["params"][0]
        merged_parameter = merged_group["params"][0]
        legacy_state = next(
            optimizer.state[legacy_parameter] for optimizer in legacy_optimizers if legacy_parameter in optimizer.state
        )
        merged_state = merged.state[merged_parameter]
        assert torch.equal(legacy_parameter, merged_parameter)
        assert torch.equal(legacy_state["exp_avg"], merged_state["exp_avg"])
        assert torch.equal(legacy_state["exp_avg_sq"], merged_state["exp_avg_sq"])
        assert legacy_state["step"].item() == merged_state["step"].item() == 1
    assert merged_groups[-1]["params"][0] not in merged.state

    second_gradients = [torch.full_like(value, 0.02 * (index + 1)) for index, value in enumerate(initial)]
    for group, gradient in zip(legacy_groups[:-1], second_gradients[:-1], strict=True):
        group["params"][0].grad = gradient
    for group, gradient in zip(merged.param_groups[:-1], second_gradients[:-1], strict=True):
        group["params"][0].grad = gradient.clone()
    for optimizer in legacy_optimizers:
        optimizer.step()
    merged.step()
    legacy_scheduler.step()
    merged_scheduler.step()
    torch.cuda.synchronize()

    for legacy_group, merged_group in zip(legacy_groups[:-1], merged.param_groups[:-1], strict=True):
        legacy_parameter = legacy_group["params"][0]
        merged_parameter = merged_group["params"][0]
        legacy_state = next(
            optimizer.state[legacy_parameter] for optimizer in legacy_optimizers if legacy_parameter in optimizer.state
        )
        merged_state = merged.state[merged_parameter]
        assert torch.equal(legacy_parameter, merged_parameter)
        assert torch.equal(legacy_state["exp_avg"], merged_state["exp_avg"])
        assert torch.equal(legacy_state["exp_avg_sq"], merged_state["exp_avg_sq"])
        assert legacy_state["step"].item() == merged_state["step"].item() == 2
    assert [group["lr"] for group in merged.param_groups] == pytest.approx(
        [group["lr"] for optimizer in legacy_optimizers for group in optimizer.param_groups]
    )

    monkeypatch.setattr(base_module.DDPStrategy, "optimizer_state", lambda _self, optimizer: optimizer.state_dict())
    monkeypatch.setattr(
        base_module,
        "distributed_all_gather_gaussian_parameters",
        lambda states, **_kwargs: states,
    )
    saved = strategy.optimizer_state(merged)
    cold_state_index = saved["param_groups"][-1]["params"][0]
    assert cold_state_index not in saved["state"]
    assert len(saved["state"]) == 6


def test_load_optimizer_state_dict_mismatch_raises_before_loading(monkeypatch):
    """A checkpoint/model optimizer-count mismatch must raise and restore no optimizer state.

    Guards against zip() silently truncating and positionally misaligning states.
    """
    strategy = object.__new__(DDPStrategySO)
    opt_a, opt_b = _RecordingOptimizer(), _RecordingOptimizer()
    strategy._optimizers = [opt_a, opt_b]  # 2 optimizers

    import lightning_fabric.utilities.optimizer as lf_opt

    moved: list = []
    monkeypatch.setattr(lf_opt, "_optimizer_to_device", lambda opt, device: moved.append(opt))

    checkpoint = {"optimizer_states": [{"step": 1}]}  # only 1 state -> mismatch

    with pytest.raises(ValueError, match="2 optimizers.*1 optimizer states"):
        DDPStrategySO.load_optimizer_state_dict(strategy, checkpoint)

    # No optimizer state restored (no positional partial load) and no device transfer performed.
    assert opt_a.loaded_state is None
    assert opt_b.loaded_state is None
    assert moved == []


def test_load_optimizer_state_dict_matching_loads_all_and_transfers(monkeypatch):
    """Matching optimizer counts restore every state and run the per-optimizer device transfer."""
    strategy = object.__new__(DDPStrategySO)
    opt_a, opt_b = _RecordingOptimizer(), _RecordingOptimizer()
    strategy._optimizers = [opt_a, opt_b]
    strategy._lightning_module = types.SimpleNamespace()
    # Passthrough split (instance attribute shadows the sharding method) so the state each
    # optimizer receives is exactly the checkpoint entry.
    strategy.split_optimizer_states = lambda opt, state: state

    monkeypatch.setattr(DDPStrategySO, "root_device", property(lambda self: torch.device("cpu")))

    import lightning_fabric.utilities.optimizer as lf_opt

    moved: list = []
    monkeypatch.setattr(lf_opt, "_optimizer_to_device", lambda opt, device: moved.append((opt, device)))

    states = [{"step": 1}, {"step": 2}]
    checkpoint = {"optimizer_states": states}

    DDPStrategySO.load_optimizer_state_dict(strategy, checkpoint)

    # Every state loaded into the matching optimizer.
    assert opt_a.loaded_state == states[0]
    assert opt_b.loaded_state == states[1]
    # Device transfer invoked once per optimizer, with the strategy's root device.
    assert [opt for opt, _ in moved] == [opt_a, opt_b]
    assert all(device == torch.device("cpu") for _, device in moved)


class _ArtifactCalib(BaseCalib):
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.offset = 1.0

    @property
    def params(self):
        return []

    def forward(self, data_batch, skip_calib=False, global_step_for_prober=None):
        raise NotImplementedError

    def apply_to_rig_trajectories(self, rig_trajectories):
        copied = types.SimpleNamespace(
            rig_trajectories=[
                types.SimpleNamespace(
                    T_rig_world_timestamps_us=rig_trajectories.rig_trajectories[0]
                    .T_rig_world_timestamps_us.detach()
                    .clone(),
                )
            ],
            baked_offset=self.offset,
        )
        return copied


class _RigDataSource(NCOREDataSource):
    def __init__(self) -> None:
        self.source_rig = types.SimpleNamespace(
            rig_trajectories=[types.SimpleNamespace(T_rig_world_timestamps_us=torch.tensor([1_000_000, 2_000_000]))],
            baked_offset=0.0,
        )

        self.lidar_sensors = {"lidar_fu": Mock()}
        self.resolved_dataset = ResolvedDataset(
            backend=NCORE_V4_BACKEND,
            request=DatasetRequest(metadata_path=UPath("unused.json")),
            metadata=DatasetMetadata(
                sequence_id="test",
                time_range_start_us=1_000_000,
                time_range_end_us=2_000_000,
                dataset_paths=(),
            ),
        )

    def get_track_split_metadata(self):
        return None

    def get_semantic_classes_map(self, **kwargs):
        return {}

    def get_rig_trajectories(self):
        return self.source_rig


def test_populate_artifact_cache_bakes_and_refreshes_rig_json_and_usd(monkeypatch):
    datasource = _RigDataSource()
    calib = _ArtifactCalib()
    system = object.__new__(_TestSystem)
    system.__dict__["datamodule"] = types.SimpleNamespace(get_datasource=lambda: datasource)
    system.__dict__["model"] = types.SimpleNamespace(calib=calib)
    system.__dict__["dataset_path"] = None
    system.__dict__["cached_config"] = types.SimpleNamespace()

    artifact_config = types.SimpleNamespace(
        checkpoint=types.SimpleNamespace(enabled=False),
        parsed_config=types.SimpleNamespace(enabled=False),
        nrend=types.SimpleNamespace(enabled=False),
        rig_trajectories=types.SimpleNamespace(enabled=True, add_default_cameras=True),
        firing_patterns=types.SimpleNamespace(enabled=False),
    )
    artifact_cache = ArtifactCache(artifact_config=artifact_config)
    original_summary = NamedSerialized(filename="datasource_summary.json", serialized="original")
    artifact_cache.datasource_summary = original_summary
    system.__dict__["artifact_cache"] = artifact_cache

    serialized_inputs = []

    def fake_serialize(rig_trajectories, *, usd_timestamp_offset, add_default_cameras):
        serialized_inputs.append(rig_trajectories)
        assert usd_timestamp_offset == 1_000_000
        assert add_default_cameras is True
        value = str(rig_trajectories.baked_offset)
        return [
            NamedSerialized(filename="rig_trajectories.json", serialized=f"json:{value}"),
            NamedSerialized(filename="rig_trajectories.usda", serialized=f"usd:{value}"),
        ]

    monkeypatch.setattr("nurec.systems.base.serialize_rig_trajectories", fake_serialize)

    _TestSystem.populate_artifact_cache(system, {})
    assert [member.serialized for member in artifact_cache.rig_trajectories] == ["json:1.0", "usd:1.0"]
    assert serialized_inputs[-1] is not datasource.source_rig
    assert datasource.source_rig.baked_offset == 0.0
    assert artifact_cache.datasource_summary is original_summary

    calib.offset = 2.0
    _TestSystem.populate_artifact_cache(system, {})
    assert [member.serialized for member in artifact_cache.rig_trajectories] == ["json:2.0", "usd:2.0"]
    assert len(serialized_inputs) == 2
    assert datasource.source_rig.baked_offset == 0.0
    assert artifact_cache.datasource_summary is original_summary


def test_populate_artifact_cache_serializes_firing_patterns_independently(monkeypatch):
    """A model-free lidar pattern does not depend on rig-trajectory artifact export."""
    datasource = _RigDataSource()
    system = object.__new__(_TestSystem)
    system.__dict__["datamodule"] = types.SimpleNamespace(get_datasource=lambda: datasource)
    system.__dict__["model"] = types.SimpleNamespace(calib=_ArtifactCalib())
    system.__dict__["dataset_path"] = None
    system.__dict__["cached_config"] = types.SimpleNamespace()

    artifact_config = types.SimpleNamespace(
        checkpoint=types.SimpleNamespace(enabled=False),
        parsed_config=types.SimpleNamespace(enabled=False),
        nrend=types.SimpleNamespace(enabled=False),
        rig_trajectories=types.SimpleNamespace(enabled=False, add_default_cameras=True),
        firing_patterns=types.SimpleNamespace(enabled=True, include_modeled_lidars=False),
    )
    artifact_cache = ArtifactCache(artifact_config=artifact_config)
    # Pre-set so the summary block, which does not understand this stub, is skipped.
    artifact_cache.datasource_summary = NamedSerialized(filename="datasource_summary.json", serialized="{}")
    system.__dict__["artifact_cache"] = artifact_cache

    seen = []

    def fake_serialize_patterns(rig_trajectories, lidar_sensors, dataset, *, include_modeled_lidars, recover):
        assert include_modeled_lidars is False
        assert recover == datasource.get_firing_patterns
        seen.append((rig_trajectories, lidar_sensors, dataset))
        return [NamedSerialized(filename="firing_patterns/lidar_fu.npz", serialized=b"npz")]

    monkeypatch.setattr("nurec.lidar.firing_patterns.io.serialize_firing_patterns", fake_serialize_patterns)

    _TestSystem.populate_artifact_cache(system, {})

    assert [member.filename for member in artifact_cache.firing_patterns] == ["firing_patterns/lidar_fu.npz"]
    # Calibrated sensor inventory.
    assert seen[-1][0] is not datasource.source_rig
    assert seen[-1][1] is datasource.lidar_sensors
    assert seen[-1][2] is datasource.resolved_dataset
    assert seen[-1][2].backend is datasource.resolved_dataset.backend

    # One export per artifact cache.
    _TestSystem.populate_artifact_cache(system, {})
    assert len(seen) == 1


def test_populate_artifact_cache_skips_firing_patterns_when_disabled(monkeypatch):
    datasource = _RigDataSource()
    system = object.__new__(_TestSystem)
    system.__dict__["datamodule"] = types.SimpleNamespace(get_datasource=lambda: datasource)
    system.__dict__["model"] = types.SimpleNamespace(calib=_ArtifactCalib())
    system.__dict__["dataset_path"] = None
    system.__dict__["cached_config"] = types.SimpleNamespace()

    artifact_config = types.SimpleNamespace(
        checkpoint=types.SimpleNamespace(enabled=False),
        parsed_config=types.SimpleNamespace(enabled=False),
        nrend=types.SimpleNamespace(enabled=False),
        rig_trajectories=types.SimpleNamespace(enabled=True, add_default_cameras=True),
        firing_patterns=types.SimpleNamespace(enabled=False),
    )
    artifact_cache = ArtifactCache(artifact_config=artifact_config)
    artifact_cache.datasource_summary = NamedSerialized(filename="datasource_summary.json", serialized="{}")
    system.__dict__["artifact_cache"] = artifact_cache

    monkeypatch.setattr(
        "nurec.systems.base.serialize_rig_trajectories",
        lambda rig_trajectories, **_: [NamedSerialized(filename="rig_trajectories.json", serialized="{}")],
    )

    def fail(*_args, **_kwargs):
        raise AssertionError("firing patterns must not be measured when the export is disabled")

    monkeypatch.setattr("nurec.lidar.firing_patterns.io.serialize_firing_patterns", fail)

    _TestSystem.populate_artifact_cache(system, {})
    assert artifact_cache.firing_patterns is None


def _sequence_export_tracks(
    entries: list[tuple[str, str, TrackFlags, float]],
    timestamps: list[list[int]] | None = None,
) -> CuboidTracks:
    poses = []
    for _, _, _, x in entries:
        pose = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
        pose[:, 0, 3] = x
        poses.append(pose)
    return CuboidTracks.Factory.from_numpy(
        tracks_id=[entry[0] for entry in entries],
        tracks_poses=poses,
        tracks_timestamps_us=[np.array(ts, dtype=np.int64) for ts in timestamps or [[0, 1000]] * len(entries)],
        tracks_label_class=[entry[1] for entry in entries],
        tracks_flags=[entry[2] for entry in entries],
        cuboids_dims=[np.array([0.5, 0.6, 0.7], dtype=np.float32) for _ in entries],
        # Track subsetting uses the production CUDA packed-ops implementation.
        device=torch.device("cuda"),
    )


def _sequence_export_system(monkeypatch, datasource_tracks, model_tracks, *, controllable_only=False, splits=None):
    class TrackDataSource:
        world_to_nurec = FrameConversion.from_origin_scale_axis(
            target_origin=np.array([10.0, 0.0, 0.0], dtype=np.float32),
            target_scale=1.0,
            target_axis=[0, 1, 2],
        )
        cuboidtracks_dynamic = datasource_tracks

        def get_cuboid_tracks(self, *, dynamic_only, world_frame):
            assert dynamic_only is False and world_frame is True
            return datasource_tracks

        def get_track_split_metadata(self):
            return splits

        def get_semantic_classes_map(self, **_kwargs):
            return {}

    class TrackModel(CompositeModel):
        def get_updated_cuboid_tracks(self):
            return model_tracks

    monkeypatch.setattr(base_module, "NCOREDataSource", TrackDataSource)
    config = types.SimpleNamespace(
        checkpoint=types.SimpleNamespace(enabled=False),
        parsed_config=types.SimpleNamespace(enabled=False),
        mesh=types.SimpleNamespace(generic=types.SimpleNamespace(enabled=False, mesh_path=None)),
        sequence_tracks=types.SimpleNamespace(enabled=True, controllable_only=controllable_only),
    )
    cache = ArtifactCache(artifact_config=config)
    cache.datasource_summary = NamedSerialized(filename="datasource_summary.json", serialized="{}")
    cache.meshes = []
    system = types.SimpleNamespace(
        datamodule=types.SimpleNamespace(get_datasource=TrackDataSource),
        model=TrackModel(),
        dataset_path="/nonexistent-sequence-export-test-dataset",
        artifact_cache=cache,
    )
    _TestSystem.populate_artifact_cache(system, {})
    return system


def _sequence_export_contents(system):
    artifacts = system.artifact_cache.sequence_tracks
    json_artifact = next(item for item in artifacts if item.filename == "sequence_tracks.json")
    usd_artifact = next(item for item in artifacts if item.filename == "sequence_tracks.usda")
    assert isinstance(json_artifact, NamedSerialized)
    assert isinstance(usd_artifact, NamedUSDStage)
    return json.loads(json_artifact.serialized)["dummy_chunk_id"], usd_artifact.stage


@pytest.mark.parametrize("controllable_only", [False, True])
def test_sequence_export_includes_model_only_barriers_and_optimized_tracks(monkeypatch, controllable_only):
    source = _sequence_export_tracks(
        [
            ("vehicle@capture", "automobile", TrackFlags.DYNAMIC, 99.0),
            ("raw@capture", "other", TrackFlags.NONE, 88.0),
        ]
    )
    model = _sequence_export_tracks(
        [
            ("cone@construction", "cone", TrackFlags.NONE, 1.0),
            ("vehicle", "automobile", TrackFlags.DYNAMIC, 2.0),
            ("barrier@construction", "barrier", TrackFlags.NONE, 3.0),
            ("pole@construction", "pole", TrackFlags.NONE, 4.0),
        ]
    )
    source_flags, model_flags = source.tracks_flags.clone(), model.tracks_flags.clone()
    system = _sequence_export_system(monkeypatch, source, model, controllable_only=controllable_only)
    data, stage = _sequence_export_contents(system)
    tracks = data["tracks_data"]
    expected_ids = ([] if controllable_only else ["raw"]) + ["cone", "vehicle", "barrier", "pole"]
    assert tracks["tracks_id"] == expected_ids
    for track_id, label, flag, x in [
        ("cone", "cone", "CONTROLLABLE", 11.0),
        ("vehicle", "automobile", "DYNAMIC|CONTROLLABLE", 12.0),
        ("barrier", "barrier", "CONTROLLABLE", 13.0),
        ("pole", "pole", "CONTROLLABLE", 14.0),
    ]:
        idx = tracks["tracks_id"].index(track_id)
        assert tracks["tracks_label_class"][idx] == label
        assert tracks["tracks_flags"][idx] == flag
        assert tracks["tracks_timestamps_us"][idx] == [0, 1000]
        np.testing.assert_allclose(np.array(tracks["tracks_poses"][idx])[:, 0], [x, x])
        np.testing.assert_allclose(data["cuboidtracks_data"]["cuboids_dims"][idx], [0.5, 0.6, 0.7])
    usd_tracks = {
        prim.GetAttribute("primvars:trackUId").Get(): prim
        for prim in stage.Traverse()
        if prim.HasAttribute("primvars:trackUId")
    }
    assert set(usd_tracks) == {"cone", "vehicle", "barrier", "pole"}
    assert usd_tracks["barrier"].GetAttribute("semantic:Semantics:params:semanticData").Get() == "barrier"
    torch.testing.assert_close(source.tracks_flags, source_flags)
    torch.testing.assert_close(model.tracks_flags, model_flags)
    _TestSystem.populate_artifact_cache(system, {})
    assert _sequence_export_contents(system)[0] == data


@pytest.mark.parametrize("controllable_only", [False, True])
def test_sequence_export_matches_padded_numeric_ids_without_rewriting_output_ids(monkeypatch, controllable_only):
    source = _sequence_export_tracks(
        [
            ("0007@construction", "barrier", TrackFlags.NONE, 99.0),
            ("9@capture", "automobile", TrackFlags.DYNAMIC, 98.0),
            ("0012@capture", "other", TrackFlags.NONE, 88.0),
            ("p007@capture", "other", TrackFlags.NONE, 77.0),
        ]
    )
    model = _sequence_export_tracks(
        [
            ("7", "cone", TrackFlags.NONE, 1.0),
            ("0009@capture", "automobile", TrackFlags.DYNAMIC, 2.0),
        ]
    )
    system = _sequence_export_system(monkeypatch, source, model, controllable_only=controllable_only)
    data, stage = _sequence_export_contents(system)
    tracks = data["tracks_data"]
    expected_ids = ([] if controllable_only else ["0012", "p007"]) + ["7", "0009"]
    assert tracks["tracks_id"] == expected_ids
    cone_index = tracks["tracks_id"].index("7")
    assert tracks["tracks_label_class"][cone_index] == "cone"
    assert tracks["tracks_flags"][cone_index] == "CONTROLLABLE"
    np.testing.assert_allclose(np.array(tracks["tracks_poses"][cone_index])[:, 0], [11.0, 11.0])
    usd_tracks = {
        prim.GetAttribute("primvars:trackUId").Get(): prim
        for prim in stage.Traverse()
        if prim.HasAttribute("primvars:trackUId")
    }
    assert set(usd_tracks) == {"7", "0009"}
    assert usd_tracks["7"].GetAttribute("semantic:Semantics:params:semanticData").Get() == "cone"
    assert source.tracks_id == ["0007@construction", "9@capture", "0012@capture", "p007@capture"]
    assert model.tracks_id == ["7", "0009@capture"]


@pytest.mark.parametrize("controllable_only", [False, True])
def test_sequence_export_keeps_legacy_last_source_variant_without_duplicate_actor(monkeypatch, controllable_only):
    source = _sequence_export_tracks([("46@capture", "automobile", TrackFlags.DYNAMIC, 99.0)])
    model = _sequence_export_tracks(
        [
            ("46@camera", "automobile", TrackFlags.DYNAMIC, 1.0),
            ("46@lidar", "automobile", TrackFlags.DYNAMIC, 2.0),
        ]
    )
    system = _sequence_export_system(monkeypatch, source, model, controllable_only=controllable_only)
    data, stage = _sequence_export_contents(system)
    assert data["tracks_data"]["tracks_id"] == ["46"]
    np.testing.assert_allclose(np.array(data["tracks_data"]["tracks_poses"][0])[:, 0], [12.0, 12.0])
    usd_ids = [
        prim.GetAttribute("primvars:trackUId").Get()
        for prim in stage.Traverse()
        if prim.HasAttribute("primvars:trackUId")
    ]
    assert usd_ids == ["46"]
    assert model.tracks_id == ["46@camera", "46@lidar"]


@pytest.mark.parametrize("controllable_only", [False, True])
def test_sequence_export_preserves_split_parent_and_model_only_barrier(monkeypatch, controllable_only):
    entries = [
        ("7__split00@capture", "person", TrackFlags.DYNAMIC, 1.0),
        ("7__split01@capture", "person", TrackFlags.DYNAMIC, 2.0),
    ]
    source = _sequence_export_tracks(entries, [[0, 1000], [1000, 2000]])
    model = _sequence_export_tracks(
        [(track_id.split("@")[0], label, flag, x) for track_id, label, flag, x in entries]
        + [("cone@construction", "cone", TrackFlags.NONE, 3.0)],
        [[0, 1000], [1000, 2000], [0, 2000]],
    )
    splits = TrackSplitMetadata(
        children=[TrackSplitChild("7@capture", entries[idx][0], idx * 1000, (idx + 1) * 1000, idx) for idx in range(2)]
    )
    system = _sequence_export_system(monkeypatch, source, model, controllable_only=controllable_only, splits=splits)
    data, stage = _sequence_export_contents(system)
    assert data["tracks_data"]["tracks_id"] == ["7", "cone"]
    assert data["tracks_data"]["tracks_timestamps_us"] == [[0, 1000, 2000], [0, 2000]]
    assert {
        prim.GetAttribute("primvars:trackUId").Get()
        for prim in stage.Traverse()
        if prim.HasAttribute("primvars:trackUId")
    } == {"7", "cone"}


@pytest.mark.parametrize("controllable_only", [False, True])
@pytest.mark.parametrize("empty_source", [False, True])
def test_sequence_export_handles_empty_source_or_model(monkeypatch, controllable_only, empty_source):
    populated = _sequence_export_tracks([("cone", "cone", TrackFlags.NONE, 1.0)])
    empty = _sequence_export_tracks([])
    source, model = (empty, populated) if empty_source else (populated, empty)
    system = _sequence_export_system(monkeypatch, source, model, controllable_only=controllable_only)
    data, stage = _sequence_export_contents(system)
    assert data["tracks_data"]["tracks_id"] == (["cone"] if empty_source or not controllable_only else [])
    assert sum(prim.HasAttribute("primvars:trackUId") for prim in stage.Traverse()) == int(empty_source)


@pytest.mark.parametrize("controllable_only", [False, True])
def test_sequence_export_handles_no_tracks(monkeypatch, controllable_only):
    empty = _sequence_export_tracks([])
    system = _sequence_export_system(monkeypatch, empty, empty, controllable_only=controllable_only)
    data, stage = _sequence_export_contents(system)
    assert data["tracks_data"]["tracks_id"] == []
    assert not any(prim.HasAttribute("primvars:trackUId") for prim in stage.Traverse())


# --- the PPISP temporal filter is applied from the Gaussian system's batch end, after the optimizer update ---


def test_the_batch_end_applies_the_due_ppisp_temporal_filters_after_the_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """GaussiansSystem.on_train_batch_end hands the model and the completed update count (global_step, which counts the
    step's optimizer update by then) to the PPISP temporal filter on every training step, whatever the batch holds."""
    calls: list[tuple[Any, int]] = []
    monkeypatch.setattr(
        "nurec.systems.gaussians.apply_due_ppisp_temporal_filters",
        lambda model, completed_steps: calls.append((model, completed_steps)),
    )
    monkeypatch.setattr(BaseSystemSO, "on_train_batch_end", lambda self, *args: None)
    monkeypatch.setattr(GaussiansSystem, "global_step", property(lambda self: 13000))
    monkeypatch.setattr(GaussiansSystem, "current_epoch", property(lambda self: 0))
    monkeypatch.setattr(GaussiansSystem, "_mcmc_exception_context", lambda self: contextlib.nullcontext())
    monkeypatch.setattr(GaussiansSystem, "_should_collect_garbage", lambda self: False)
    monkeypatch.setattr(GaussiansSystem, "_apply_training_constraints", lambda self: None)
    model = types.SimpleNamespace(raise_if_publication_failed=lambda: None, update_step_train_batch_end=lambda *_: None)
    system = object.__new__(GaussiansSystem)
    system.__dict__["model"] = model
    system.on_train_batch_end(None, None, 0)
    assert calls == [(model, 13000)]


# --- the convergence tracker reads the step's visibility union whatever the Gaussian optimizer ---


class _VisibilityNotes:
    """Stands in for the convergence tracking: records the per-layer masks the system hands over."""

    def __init__(self) -> None:
        self.notes: list[tuple[str, torch.Tensor]] = []

    def note_layer_visibility(self, node_id: str, layer_vis: torch.Tensor) -> None:
        self.notes.append((node_id, layer_vis.clone()))


def _visibility_system(
    tracking: _VisibilityNotes | None, *, distillation: bool = False, rows: dict[str, int] | None = None
) -> GaussiansSystem:
    """A GaussiansSystem double with what the visibility staging reads: the layers' row counts (no layer has
    SelectiveAdam), the distillation flag and the tracking."""
    nodes = {
        node_id: types.SimpleNamespace(get_num_gaussians=lambda count=count: count, optimizers=[])
        for node_id, count in (rows or {}).items()
    }
    system = object.__new__(GaussiansSystem)
    system.__dict__["model"] = types.SimpleNamespace(controller_distillation_active=distillation, gaussians_nodes=nodes)
    system.__dict__["_convergence_tracking"] = tracking
    system.__dict__["_pending_selective_adam_visibility"] = None
    system.__dict__["_selective_adam_no_visibility_warned"] = False
    return system


def test_the_visibility_union_is_built_for_selective_adam_or_the_tracker() -> None:
    """The forward builds the union when a SelectiveAdam layer or the convergence tracker reads it, whatever the
    optimizer, and never under controller distillation."""
    tracking = _VisibilityNotes()
    assert _visibility_system(None)._prepares_visibility_union(["background"])
    assert _visibility_system(tracking)._prepares_visibility_union([])
    assert not _visibility_system(None)._prepares_visibility_union([])
    assert not _visibility_system(tracking, distillation=True)._prepares_visibility_union(["background"])


def test_without_selective_adam_the_tracker_gets_every_layers_slice_of_the_union() -> None:
    tracking = _VisibilityNotes()
    system = _visibility_system(tracking, rows={"background": 3, "road": 2})
    visibility = torch.tensor([True, False, True, False, True])
    system._stage_selective_adam_visibility(
        visibility, node_ids=("background", "road"), selective_layer_ids=frozenset()
    )
    assert [node_id for node_id, _ in tracking.notes] == ["background", "road"]
    assert torch.equal(tracking.notes[0][1], visibility[:3]) and torch.equal(tracking.notes[1][1], visibility[3:])


def test_a_dense_fallback_union_is_refused_when_the_tracker_reads_it(caplog: pytest.LogCaptureFixture) -> None:
    """Without a visibility source the union falls back to every row visible. SelectiveAdam alone still warns and
    updates densely; the tracker would fold the radii of rows the camera did not render, so it is refused."""
    missing = prepare_async_visibility_union(
        [], element_count=5, device=torch.device("cpu"), local_ranges=None, positive_only=False
    )
    assert missing.local_source_missing
    with pytest.raises(ConvergenceTrackingError, match="fell back to every row visible"):
        _visibility_system(_VisibilityNotes())._stage_pending_selective_adam_visibility(
            missing, node_ids=("background",), selective_layer_ids=[]
        )
    with caplog.at_level(logging.WARNING, logger="nurec.systems.gaussians"):
        _visibility_system(None)._stage_pending_selective_adam_visibility(
            missing, node_ids=("background",), selective_layer_ids=["background"]
        )
    assert "Falling back to a dense all-visible update" in caplog.text


# --- the convergence tracker's state travels with the checkpoint ---


def _checkpoint_system(tracking: Any = None) -> GaussiansSystem:
    system = object.__new__(GaussiansSystem)
    base_module.LightningModule.__init__(system)
    system.__dict__["_raise_if_publication_failed"] = lambda: None
    system.__dict__["_convergence_tracking"] = tracking
    system.__dict__["model"] = types.SimpleNamespace(
        controller_distillation_active=False, _distillation_start_step=-1, gaussians_nodes={}
    )
    system.__dict__["resume_weights_only"] = False
    return system


def test_the_tracker_state_is_saved_with_the_checkpoint_and_a_loaded_one_kept_for_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseSystemSO, "on_save_checkpoint", lambda self, checkpoint: None)
    monkeypatch.setattr(BaseSystem, "on_load_checkpoint", lambda self, checkpoint: None)
    state = {"version": 1}
    checkpoint: dict[str, Any] = {}
    _checkpoint_system(types.SimpleNamespace(state_dict=lambda: state)).on_save_checkpoint(cast(Any, checkpoint))
    assert checkpoint[CONVERGENCE_TRACKER_CHECKPOINT_KEY] is state
    assert checkpoint["nre.gaussians.fixed_teacher"] == {"version": 1, "active": False}
    untracked: dict[str, Any] = {}
    _checkpoint_system().on_save_checkpoint(cast(Any, untracked))
    assert CONVERGENCE_TRACKER_CHECKPOINT_KEY not in untracked

    loading = _checkpoint_system()
    loading.on_load_checkpoint(cast(Any, checkpoint))
    assert loading._convergence_tracker_resume_state is state
    assert not loading._restored_fixed_teacher
    loading.model._distillation_start_step = 10
    loading.on_load_checkpoint(
        cast(
            Any,
            {
                CONVERGENCE_TRACKER_CHECKPOINT_KEY: state,
                "nre.gaussians.fixed_teacher": {"version": 1, "active": True},
                "global_step": 10,
            },
        )
    )
    assert loading._convergence_tracker_resume_state is state
    assert loading._restored_fixed_teacher
    loading.on_load_checkpoint(cast(Any, {}))
    assert loading._convergence_tracker_resume_state is None
    assert not loading._restored_fixed_teacher


def test_the_loaded_tracker_state_is_dropped_once_the_tracking_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    def create(system: GaussiansSystem) -> None:
        seen.append(system._convergence_tracker_resume_state)

    monkeypatch.setattr("nurec.systems.gaussians.create_convergence_tracking", create)
    system = _checkpoint_system()
    system.__dict__["config"] = object()
    system.__dict__["model"] = types.SimpleNamespace()
    system.__dict__["_convergence_tracker_resume_state"] = {"version": 1}
    system._bind_convergence_tracking()
    assert seen == [{"version": 1}] and system._convergence_tracker_resume_state is None


@pytest.mark.parametrize("restart_reason", [None, "the checkpoint holds no tracker state"])
def test_the_warmup_cull_gets_the_contribution_and_the_tracker_s_restart_reason(
    monkeypatch: pytest.MonkeyPatch, restart_reason: str | None
) -> None:
    """The system installs the tracker's contribution on a strategy with a warm-up cull, with the tracking's restart
    reason: the strategy refuses a resume inside the warm-up only when the reason is set, so it must arrive as is."""
    tracking = types.SimpleNamespace(contribution=lambda layer: None, donor_gate=None, restart_reason=restart_reason)
    monkeypatch.setattr("nurec.systems.gaussians.create_convergence_tracking", lambda system: tracking)
    strategy = Mock(spec=MCMCStrategy)
    system = _checkpoint_system()
    system.__dict__["config"] = object()
    system.__dict__["model"] = types.SimpleNamespace(gaussians_strategy=strategy)
    system._bind_convergence_tracking()
    assert system._convergence_tracking is tracking
    strategy.set_cull_signal_provider.assert_called_once_with(tracking.contribution, restart_reason=restart_reason)
    strategy.set_source_ineligible_rows_provider.assert_not_called()


def test_the_artifact_strip_drops_the_convergence_tracker_state() -> None:
    checkpoint: dict[str, Any] = {
        CONVERGENCE_TRACKER_CHECKPOINT_KEY: {},
        "state_dict": {},
        "loops": {},
        "optimizer_states": [],
    }
    assert set(strip_optimizer_state(cast(Any, checkpoint))) == {"state_dict"}


@pytest.mark.parametrize("adam_w_mode", [False, True])
def test_native_fused_factory_checkpoint_resume_preserves_update_and_scheduler(adam_w_mode):
    """Restore an FP32 Apex checkpoint through the production single-device strategy."""
    from nurec.config.optim import OptimizerConfig
    from nurec.utils.optim import parse_optimizer

    assert torch.cuda.is_available()
    trainer = types.SimpleNamespace(world_size=1, views_per_step=1, batch_size_scaling_factor=1, relative_lr=False)

    def construct(backend, values):
        model = torch.nn.Module()
        for name, value in zip(("warm", "cold", "empty"), values, strict=True):
            model.register_parameter(name, torch.nn.Parameter(value.clone()))
        config = OptimizerConfig(
            name=backend,
            args={
                "lr": 0.01,
                "betas": [0.9, 0.99],
                "eps": 1e-8,
                "adam_w_mode": adam_w_mode,
                "weight_decay": 0.125,
            },
        )
        optimizer = parse_optimizer(config, model, trainer)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5)
        strategy = base_module.SingleDeviceStrategySO(device=torch.device("cuda"))
        strategy.optimizers = [optimizer]
        return model, optimizer, scheduler, strategy

    values = (torch.linspace(-1.0, 1.0, 8, device="cuda"), torch.ones(3, device="cuda"), torch.empty(0, device="cuda"))
    model, apex_optimizer, scheduler, source_strategy = construct("fused_adam", values)
    model.warm.grad = torch.full_like(model.warm, 0.125)
    apex_optimizer.step()
    scheduler.step()
    saved_values = [parameter.detach().clone() for parameter in model.parameters()]
    checkpoint = {"optimizer_states": [copy.deepcopy(source_strategy.optimizer_state(apex_optimizer))]}
    scheduler_state = copy.deepcopy(scheduler.state_dict())

    native_model, native, native_scheduler, native_strategy = construct("gsplat_fused_adam", saved_values)
    native_strategy.load_optimizer_state_dict(checkpoint)
    native_scheduler.load_state_dict(scheduler_state)
    assert native.param_groups[0]["adam_w_mode"] is adam_w_mode
    assert native.param_groups[0]["weight_decay"] == apex_optimizer.param_groups[0]["weight_decay"] == 0.125
    assert native.param_groups[0]["step"] == apex_optimizer.param_groups[0]["step"]
    assert native_scheduler.state_dict() == scheduler.state_dict()
    assert not native.state.get(native_model.cold)
    assert not native.state.get(native_model.empty)
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(native.state[native_model.warm][key], apex_optimizer.state[model.warm][key])

    resumed_model, resumed, resumed_scheduler, resumed_strategy = construct("gsplat_fused_adam", saved_values)
    native_checkpoint = {"optimizer_states": [copy.deepcopy(native_strategy.optimizer_state(native))]}
    resumed_strategy.load_optimizer_state_dict(native_checkpoint)
    resumed_scheduler.load_state_dict(native_scheduler.state_dict())
    assert resumed.param_groups[0]["weight_decay"] == 0.125
    for current_model, optimizer, current_scheduler in (
        (model, apex_optimizer, scheduler),
        (native_model, native, native_scheduler),
        (resumed_model, resumed, resumed_scheduler),
    ):
        current_model.warm.grad = torch.full_like(current_model.warm, -0.25)
        current_model.cold.grad = torch.full_like(current_model.cold, 0.375)
        optimizer.step()
        current_scheduler.step()
    torch.cuda.synchronize()
    for reference_parameter, native_parameter, resumed_parameter in zip(
        model.parameters(), native_model.parameters(), resumed_model.parameters(), strict=True
    ):
        assert torch.equal(reference_parameter, native_parameter)
        assert torch.equal(native_parameter, resumed_parameter)
        for key in ("exp_avg", "exp_avg_sq"):
            if reference_parameter.numel():
                assert torch.equal(apex_optimizer.state[reference_parameter][key], native.state[native_parameter][key])
                assert torch.equal(native.state[native_parameter][key], resumed.state[resumed_parameter][key])
    assert native.param_groups[0]["step"] == apex_optimizer.param_groups[0]["step"]
    assert resumed.param_groups[0]["step"] == native.param_groups[0]["step"]
    assert scheduler.state_dict() == native_scheduler.state_dict() == resumed_scheduler.state_dict()

    invalid = copy.deepcopy(native_checkpoint)
    invalid["optimizer_states"][0]["state"][0]["exp_avg"] = invalid["optimizer_states"][0]["state"][0]["exp_avg"].half()
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        resumed_strategy.load_optimizer_state_dict(invalid)


def test_teardown_clears_gaussian_group_when_drain_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    group = object()
    model = GaussiansComposite.__new__(GaussiansComposite)
    torch.nn.Module.__init__(model)
    model.gaussian_process_group = cast(Any, group)
    model.drain_fused_gather_generation_plan_refresh = Mock(side_effect=RuntimeError("drain failed"))
    system = types.SimpleNamespace(model=model)
    strategy = object.__new__(DDPStrategySO)
    strategy._model = cast(Any, system)
    strategy.gaussian_process_group = cast(Any, group)
    destroyed: list[object] = []
    parent_teardowns: list[object] = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroyed.append)
    monkeypatch.setattr(base_module.DDPStrategy, "teardown", lambda self: parent_teardowns.append(self))

    with pytest.raises(RuntimeError, match="drain failed"):
        strategy.teardown()

    assert model.gaussian_process_group is None
    assert strategy.gaussian_process_group is None
    assert destroyed == [group]
    assert parent_teardowns == [strategy]
