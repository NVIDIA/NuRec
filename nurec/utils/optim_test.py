# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SelectiveAdam helpers and the real CUDA-backed wrapper.

Pure helper tests run on CPU. Tests that call ``SelectiveAdam.step()`` use the
actual gsplat fused CUDA adam kernel and self-skip when CUDA or gsplat's adam
kernel is unavailable.
"""

import copy
import logging

from types import SimpleNamespace
from typing import Any, Literal, cast, get_args

import gsplat.optimizers
import gsplat.optimizers.selective_adam as gsplat_adam_module
import pytest
import torch
import torch.nn as nn

import nurec.utils.optim as optim_module

from nurec.config.optim import OptimizerConfig, SchedulerConfig
from nurec.config.trainer import TrainerConfig
from nurec.utils.optim import (
    ParamGroupExponentialLR,
    SelectiveAdam,
    classify_gaussian_optimizer_group,
    lr_scheduler_step_update_count,
    optim_fns,
)


class TestLRSchedulerStepUpdateCount:
    def test_equal_epoch_lengths_preserve_frequency(self) -> None:
        assert [
            lr_scheduler_step_update_count(
                batch_local_idx=batch_idx,
                frequency=2,
                configured_steps_per_epoch=6,
                effective_steps_per_epoch=6,
            )
            for batch_idx in range(6)
        ] == [0, 1, 0, 1, 0, 1]

    @pytest.mark.parametrize(
        ("frequency", "expected"),
        [
            (1, [3, 3, 4]),
            (2, [1, 2, 2]),
        ],
    )
    def test_short_epoch_reaches_configured_scheduler_position(self, frequency: int, expected: list[int]) -> None:
        assert [
            lr_scheduler_step_update_count(
                batch_local_idx=batch_idx,
                frequency=frequency,
                configured_steps_per_epoch=10,
                effective_steps_per_epoch=3,
            )
            for batch_idx in range(3)
        ] == expected

    @pytest.mark.parametrize(
        "overrides",
        [
            {"batch_local_idx": -1},
            {"frequency": 0},
            {"configured_steps_per_epoch": 0},
            {"effective_steps_per_epoch": 0},
        ],
    )
    def test_rejects_non_positive_inputs(self, overrides: dict[str, int]) -> None:
        kwargs = {
            "batch_local_idx": 0,
            "frequency": 1,
            "configured_steps_per_epoch": 1,
            "effective_steps_per_epoch": 1,
        }
        kwargs.update(overrides)
        with pytest.raises(ValueError):
            lr_scheduler_step_update_count(**kwargs)

    def test_real_scheduler_reaches_same_trajectory_across_resume(self) -> None:
        def make_optimizer_and_scheduler():
            parameter = torch.nn.Parameter(torch.ones(()))
            optimizer = torch.optim.SGD([parameter], lr=1.0)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
            return parameter, optimizer, scheduler

        def advance(parameter, optimizer, scheduler, batch_indices: list[int]) -> None:
            for batch_idx in batch_indices:
                parameter.grad = torch.ones_like(parameter)
                optimizer.step()
                for _ in range(
                    lr_scheduler_step_update_count(
                        batch_local_idx=batch_idx,
                        frequency=1,
                        configured_steps_per_epoch=10,
                        effective_steps_per_epoch=3,
                    )
                ):
                    scheduler.step()

        full_parameter, full_optimizer, full_scheduler = make_optimizer_and_scheduler()
        advance(full_parameter, full_optimizer, full_scheduler, [0, 1, 2])

        resumed_parameter, resumed_optimizer, resumed_scheduler = make_optimizer_and_scheduler()
        advance(resumed_parameter, resumed_optimizer, resumed_scheduler, [0])
        optimizer_state = resumed_optimizer.state_dict()
        scheduler_state = resumed_scheduler.state_dict()

        restored_parameter, restored_optimizer, restored_scheduler = make_optimizer_and_scheduler()
        restored_optimizer.load_state_dict(optimizer_state)
        restored_scheduler.load_state_dict(scheduler_state)
        advance(restored_parameter, restored_optimizer, restored_scheduler, [1, 2])

        assert full_scheduler.last_epoch == restored_scheduler.last_epoch == 10
        assert full_scheduler.get_last_lr() == pytest.approx(restored_scheduler.get_last_lr())
        assert full_scheduler.get_last_lr() == pytest.approx([0.9**10])


def test_param_group_exponential_lr_preserves_non_position_groups() -> None:
    positions = nn.Parameter(torch.zeros(2, 3))
    densities = nn.Parameter(torch.zeros(2, 1))
    optimizer = torch.optim.Adam(
        [
            {"params": [positions], "name": "road.positions", "lr": 0.1},
            {"params": [densities], "name": "road.densities", "lr": 0.2},
        ]
    )
    scheduler = ParamGroupExponentialLR(optimizer, gamma=0.5, param_group_name="road.positions")

    scheduler.step()
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([0.05, 0.2])

    scheduler.step(4)
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([0.00625, 0.2])

    restored = ParamGroupExponentialLR(optimizer, gamma=0.9, param_group_name="road.positions")
    restored.load_state_dict(scheduler.state_dict())
    assert restored.param_group_name == "road.positions"
    assert restored.param_group_index == 0


def test_param_group_exponential_lr_migrates_legacy_scheduler_state() -> None:
    legacy_parameter = nn.Parameter(torch.zeros(2, 3))
    legacy_optimizer = torch.optim.Adam([{"params": [legacy_parameter], "lr": 0.1}])
    legacy_scheduler = torch.optim.lr_scheduler.ExponentialLR(legacy_optimizer, gamma=0.5)
    legacy_optimizer.step()
    legacy_scheduler.step()

    positions = nn.Parameter(torch.zeros(2, 3))
    densities = nn.Parameter(torch.zeros(2, 1))
    optimizer = torch.optim.Adam(
        [
            {"params": [positions], "name": "road.positions", "lr": 0.1},
            {"params": [densities], "name": "road.densities", "lr": 0.2},
        ]
    )
    scheduler = ParamGroupExponentialLR(optimizer, gamma=0.9, param_group_name="road.positions")

    legacy_state = legacy_scheduler.state_dict()
    legacy_state["param_group_name"] = "road.densities"
    legacy_state["param_group_index"] = 1
    scheduler.load_state_dict(legacy_state)

    assert scheduler.gamma == 0.5
    assert scheduler.param_group_name == "road.positions"
    assert scheduler.param_group_index == 0
    assert scheduler.base_lrs == pytest.approx([0.1, 0.2])
    assert scheduler._last_lr == pytest.approx([0.05, 0.2])
    optimizer.param_groups[1]["lr"] = 0.3
    scheduler.step(4)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    "scheduler_config",
    [
        SchedulerConfig(name="ConstantLR", interval="step", args={"factor": 0.5, "total_iters": 2}),
        SchedulerConfig(
            name="SequentialLR",
            interval="step",
            schedulers=[SchedulerConfig(name="ExponentialLR", interval="step", args={"gamma": 0.9})],
            milestones=[],
        ),
    ],
    ids=["ConstantLR", "SequentialLR"],
)
def test_param_group_scheduler_rejects_non_exponential(scheduler_config: SchedulerConfig) -> None:
    optimizer = torch.optim.SGD([{"params": [nn.Parameter(torch.zeros(1))], "name": "positions"}], lr=0.1)

    with pytest.raises(NotImplementedError, match="cannot be restricted to parameter group"):
        optim_module.parse_scheduler_config(
            scheduler_config, optimizer, _factory_trainer_config(), param_group_name="positions"
        )


def test_standard_gaussian_configs_construct_one_optimizer(monkeypatch) -> None:
    monkeypatch.setattr(optim_module, "has_adam", lambda: True)
    model = nn.Module()
    model.positions = nn.Parameter(torch.zeros(2, 3))
    model.densities = nn.Parameter(torch.zeros(2, 1))
    model.scales = nn.Parameter(torch.zeros(2, 3))
    model.rotations = nn.Parameter(torch.zeros(2, 4))
    scheduler = SimpleNamespace(
        name="ExponentialLR",
        interval="step",
        args={"gamma": 0.9},
        schedulers=None,
    )

    def optimizer_config(parameter_name: str, *, with_scheduler: bool = False):
        return SimpleNamespace(
            name="selective_adam",
            args={"lr": 0.01, "betas": [0.9, 0.99], "eps": 1e-15},
            params={parameter_name: {"args": {"lr": 0.001}}},
            scheduler=scheduler if with_scheduler else None,
        )

    config = SimpleNamespace(
        optimizers=[
            optimizer_config("positions", with_scheduler=True),
            optimizer_config("densities"),
            optimizer_config("scales"),
            optimizer_config("rotations"),
        ]
    )
    trainer = SimpleNamespace(
        world_size=1,
        views_per_step=1,
        training_step_scaling_factor=1,
        batch_size_scaling_factor=1,
        relative_lr=False,
    )

    configured = optim_module.configure_optimizers(
        cast(Any, config),
        cast(Any, trainer),
        model,
        "road",
        consolidate_selective_adam=True,
    )

    assert len(configured) == 1
    optimizer = configured[0]["optimizer"]
    assert [group["name"] for group in optimizer.param_groups] == [
        "road.positions",
        "road.densities",
        "road.scales",
        "road.rotations",
    ]
    lr_scheduler = configured[0]["lr_scheduler"]["scheduler"]
    assert isinstance(lr_scheduler, ParamGroupExponentialLR)
    assert lr_scheduler.param_group_name == "road.positions"
    assert lr_scheduler.param_group_index == 0
    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(0.001)
        assert list(group["betas"]) == pytest.approx([0.9, 0.99])
        assert group["eps"] == pytest.approx(1e-15, rel=1e-6, abs=0)
    before = [group["lr"] for group in optimizer.param_groups]
    lr_scheduler.step()
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([before[0] * 0.9, *before[1:]])


def test_consolidation_flag_off_preserves_four_optimizer_topology(monkeypatch) -> None:
    monkeypatch.setattr(optim_module, "has_adam", lambda: True)
    model = nn.Module()
    for name, width in (("positions", 3), ("densities", 1), ("scales", 3), ("rotations", 4)):
        setattr(model, name, nn.Parameter(torch.zeros(2, width)))
    scheduler = SimpleNamespace(name="ExponentialLR", interval="step", args={"gamma": 0.9}, schedulers=None)

    configs = []
    for index, name in enumerate(("positions", "densities", "scales", "rotations")):
        configs.append(
            SimpleNamespace(
                name="selective_adam",
                args={"lr": 0.01, "betas": [0.9, 0.99], "eps": 1e-15},
                params={name: {"args": {"lr": 0.001}}},
                scheduler=scheduler if index == 0 else None,
            )
        )
    trainer = SimpleNamespace(
        world_size=1,
        views_per_step=1,
        training_step_scaling_factor=1,
        batch_size_scaling_factor=1,
        relative_lr=False,
    )

    configured = optim_module.configure_optimizers(
        cast(Any, SimpleNamespace(optimizers=configs)),
        cast(Any, trainer),
        model,
        "road",
        consolidate_selective_adam=False,
    )

    assert len(configured) == 4


def test_consolidation_eligibility_rejects_nonstandard_ownership() -> None:
    def group(name: str, rows: int = 5, *, device: str = "cpu", count: int = 1):
        return {
            "name": f"road.{name}",
            "params": [nn.Parameter(torch.zeros(rows, 1, device=device)) for _ in range(count)],
        }

    valid = [group(name) for name in ("positions", "densities", "scales", "rotations")]
    assert optim_module._eligible_consolidated_param_groups(valid, "road")
    assert not optim_module._eligible_consolidated_param_groups([group("positions", count=2), *valid[1:]], "road")
    assert not optim_module._eligible_consolidated_param_groups(
        [valid[0], group("densities", rows=4), *valid[2:]], "road"
    )
    assert not optim_module._eligible_consolidated_param_groups(
        [valid[0], group("densities", device="meta"), *valid[2:]], "road"
    )
    assert not optim_module._eligible_consolidated_param_groups([*valid[:3], group("camera_exposure")], "road")


def _standard_consolidation_configs() -> list[SimpleNamespace]:
    """Four selective_adam configs that satisfy every consolidation guard."""
    scheduler = SimpleNamespace(name="ExponentialLR", schedulers=None)
    return [
        SimpleNamespace(
            name="selective_adam",
            args={"lr": 0.01},
            params={name: {}},
            scheduler=scheduler if index == 0 else None,
        )
        for index, name in enumerate(("positions", "densities", "scales", "rotations"))
    ]


@pytest.mark.parametrize("other_backend", ["fused_adam", "gsplat_fused_adam"])
def test_consolidation_config_rejects_mixed_optimizer_and_custom_scheduler(other_backend: str) -> None:
    configs = _standard_consolidation_configs()
    assert optim_module._standard_selective_adam_configs(cast(Any, configs))

    configs[3].name = other_backend
    assert not optim_module._standard_selective_adam_configs(cast(Any, configs))
    assert other_backend in str(optim_module._selective_adam_consolidation_blocker(cast(Any, configs)))
    configs[3].name = "selective_adam"
    configs[0].scheduler = SimpleNamespace(name="CosineAnnealingLR", schedulers=None)
    assert not optim_module._standard_selective_adam_configs(cast(Any, configs))
    assert "found CosineAnnealingLR" in str(optim_module._selective_adam_consolidation_blocker(cast(Any, configs)))


def _move_scheduler_to_second_config(configs: list[SimpleNamespace]) -> None:
    configs[0].scheduler, configs[1].scheduler = None, configs[0].scheduler


def _chain_first_scheduler(configs: list[SimpleNamespace]) -> None:
    configs[0].scheduler = SimpleNamespace(name="ExponentialLR", schedulers=[configs[0].scheduler])


@pytest.mark.parametrize(
    ("violate", "reason"),
    [
        pytest.param(
            lambda configs: setattr(configs[3], "args", {"lr": 0.01, "eps": 1e-8}),
            "optimizer args differ",
            id="unequal-args",
        ),
        pytest.param(
            _move_scheduler_to_second_config, "found schedulers on configs [1]", id="scheduler-not-on-positions"
        ),
        pytest.param(_chain_first_scheduler, "found ExponentialLR with nested schedulers", id="chained-scheduler"),
        pytest.param(
            lambda configs: setattr(configs[1], "params", {"scales": {}}),
            "top-level parameters are not",
            id="wrong-group-order",
        ),
        pytest.param(
            lambda configs: setattr(configs[3], "params", {"rotations": {}, "scales": {}}),
            "top-level parameters are not",
            id="fourth-overlaps",
        ),
        pytest.param(lambda configs: configs.pop(), "found 3", id="three-configs"),
    ],
)
def test_consolidation_config_rejects_each_guard(violate, reason: str) -> None:
    configs = _standard_consolidation_configs()
    assert optim_module._standard_selective_adam_configs(cast(Any, configs))

    violate(configs)

    assert not optim_module._standard_selective_adam_configs(cast(Any, configs))
    assert reason in str(optim_module._selective_adam_consolidation_blocker(cast(Any, configs)))


def test_declined_consolidation_is_logged(monkeypatch, caplog) -> None:
    monkeypatch.setattr(optim_module, "has_adam", lambda: True)
    model = nn.Module()
    model.positions = nn.Parameter(torch.zeros(2, 3))
    configs = [
        SimpleNamespace(name="selective_adam", args={"lr": 0.01}, params={name: {}}, scheduler=None)
        for name in ("positions", "densities", "scales", "rotations")
    ]

    with caplog.at_level(logging.WARNING, logger=optim_module.__name__):
        configured = optim_module._configure_consolidated_selective_adam(
            cast(Any, configs), cast(Any, SimpleNamespace()), model, "road"
        )

    assert configured is None
    assert "Optimizer/road: SelectiveAdam consolidation declined" in caplog.text
    assert "found schedulers on configs []" in caplog.text


def test_layer_without_selective_adam_declines_silently(caplog) -> None:
    configs = [
        SimpleNamespace(name="fused_adam", args={"lr": 0.01}, params={name: {}}, scheduler=None)
        for name in ("positions", "densities", "scales", "rotations")
    ]

    with caplog.at_level(logging.WARNING, logger=optim_module.__name__):
        configured = optim_module._configure_consolidated_selective_adam(
            cast(Any, configs), cast(Any, SimpleNamespace()), nn.Module(), "road"
        )

    assert configured is None
    assert not caplog.records


class TestClassifyGaussianOptimizerGroup:
    """Tests for classify_gaussian_optimizer_group."""

    def test_densities_suffix_is_density(self):
        """Classify density parameter groups so density selective flags are applied."""
        assert classify_gaussian_optimizer_group([{"name": "dynamic_rigids.densities"}]) == "density"

    def test_scales_suffix_is_scale(self):
        """Classify scale parameter groups so scale selective flags are applied."""
        assert classify_gaussian_optimizer_group([{"name": "road.scales"}]) == "scale"

    def test_other_suffix_is_general(self):
        """Treat position, rotation, and feature groups as general selective parameters."""
        assert classify_gaussian_optimizer_group([{"name": "background.means"}]) == "general"
        assert classify_gaussian_optimizer_group([{"name": "background.rotations"}]) == "general"

    def test_bare_suffix_without_dot(self):
        """Support optimizer group names that are already bare parameter names."""
        # rsplit on a name with no '.' still yields the whole token as the suffix.
        assert classify_gaussian_optimizer_group([{"name": "densities"}]) == "density"
        assert classify_gaussian_optimizer_group([{"name": "scales"}]) == "scale"

    def test_empty_param_groups_is_general(self):
        """Fall back to general behavior when an optimizer has no named groups."""
        assert classify_gaussian_optimizer_group([]) == "general"

    def test_missing_name_key_is_general(self):
        """Fall back to general behavior when the group lacks a name field."""
        assert classify_gaussian_optimizer_group([{}]) == "general"

    def test_none_name_is_general(self):
        """Fall back to general behavior when the group name is explicitly None."""
        assert classify_gaussian_optimizer_group([{"name": None}]) == "general"

    def test_empty_name_is_general(self):
        """Fall back to general behavior when the group name is empty."""
        assert classify_gaussian_optimizer_group([{"name": ""}]) == "general"

    def test_only_first_group_is_inspected(self):
        """Document that one optimizer is expected to contain one Gaussian parameter kind."""
        # All groups in a single optimizer share the same Gaussian kind; the
        # classifier only reads the first group's name.
        groups = [{"name": "road.scales"}, {"name": "road.densities"}]
        assert classify_gaussian_optimizer_group(groups) == "scale"


class TestOptimFnsRegistry:
    """Tests for the optim_fns name -> optimizer registry."""

    def test_selective_adam_maps_to_wrapper(self):
        """Ensure config name ``selective_adam`` instantiates the local PL wrapper."""
        assert optim_fns["selective_adam"] is SelectiveAdam

    def test_known_optimizer_names_present(self):
        """Keep the optimizer registry compatible with existing config names."""
        assert set(optim_fns) >= {"fused_adam", "selective_adam", "adam", "adamw", "sgd"}

    def test_torch_builtin_mappings(self):
        """Verify non-Gaussian optimizer aliases still point at PyTorch implementations."""
        assert optim_fns["adam"] is torch.optim.Adam
        assert optim_fns["adamw"] is torch.optim.AdamW
        assert optim_fns["sgd"] is torch.optim.SGD


def test_selective_adam_checkpoint_preserves_warm_and_lazy_empty_state() -> None:
    _skip_without_real_kernel()
    warm = nn.Parameter(torch.zeros(3, 2, device="cuda"))
    inactive = nn.Parameter(torch.empty(0, 0, device="cuda"))
    groups = [
        {"params": [warm], "name": "road.features_specular", "mask_mode": "dense"},
        {"params": [inactive], "name": "road.extra_signal", "mask_mode": "dense"},
    ]
    source = SelectiveAdam(groups, lr=0.01)
    source.state[warm] = {
        "step": torch.tensor(17.0),
        "exp_avg": torch.full_like(warm, 2.0),
        "exp_avg_sq": torch.full_like(warm, 3.0),
    }
    source.state[inactive] = {}
    checkpoint = source.state_dict()

    def destination() -> tuple[SelectiveAdam, nn.Parameter, nn.Parameter]:
        new_warm = nn.Parameter(torch.ones_like(warm))
        new_inactive = nn.Parameter(torch.empty_like(inactive))
        optimizer = SelectiveAdam(
            [
                {"params": [new_warm], "name": "road.features_specular", "mask_mode": "dense"},
                {"params": [new_inactive], "name": "road.extra_signal", "mask_mode": "dense"},
            ],
            lr=0.01,
        )
        optimizer.state[new_inactive] = {}
        return optimizer, new_warm, new_inactive

    restored, restored_warm, restored_inactive = destination()
    restored.load_state_dict(checkpoint)
    assert torch.equal(restored.state[restored_warm]["step"], torch.tensor(17.0))
    assert torch.equal(restored.state[restored_warm]["exp_avg"], torch.full_like(warm, 2.0))
    assert torch.equal(restored.state[restored_warm]["exp_avg_sq"], torch.full_like(warm, 3.0))
    # Optimizer.state is a defaultdict, so index access would create the entry it asserts on.
    assert dict(restored.state).get(restored_inactive) == {}

    restored_warm.data.copy_(warm)
    for parameter in (warm, restored_warm):
        parameter.grad = torch.full_like(parameter, 0.01)
    source.set_visibility(None)
    restored.set_visibility(None)
    source.step()
    restored.step()

    torch.testing.assert_close(restored_warm, warm)
    for name in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(restored.state[restored_warm][name], source.state[warm][name])
    assert dict(source.state).get(inactive) == {}
    assert dict(restored.state).get(restored_inactive) == {}


def _skip_without_real_kernel() -> None:
    """Skip tests that require the real gsplat fused CUDA adam kernel."""
    if not torch.cuda.is_available():
        pytest.skip("SelectiveAdam CUDA tests require torch.cuda.is_available()")
    if not optim_module.has_adam():
        pytest.skip("SelectiveAdam CUDA tests require gsplat's compiled adam kernel")


def _make_optimizer(
    n: int = 4,
    d: int = 3,
    selective_enabled: bool = True,
    lr: float = 0.1,
) -> tuple[SelectiveAdam, nn.Parameter]:
    """Build a SelectiveAdam over a single CUDA ``[n, d]`` parameter."""
    _skip_without_real_kernel()
    param = nn.Parameter(torch.zeros(n, d, device="cuda"))
    return SelectiveAdam([param], lr=lr, selective_enabled=selective_enabled), param


def _ones_grad(param: nn.Parameter) -> None:
    param.grad = torch.ones_like(param)


@pytest.mark.parametrize(
    "mask_modes",
    [
        ("dense", "dense", "dense", "dense"),
        ("visibility", "dense", "dense", "visibility"),
    ],
)
def test_consolidated_optimizer_matches_four_object_updates_exactly(mask_modes) -> None:
    _skip_without_real_kernel()
    widths = (3, 1, 3, 4)
    names = ("positions", "densities", "scales", "rotations")
    generator = torch.Generator(device="cuda").manual_seed(360)
    initial = [torch.randn(37, width, device="cuda", generator=generator) for width in widths]
    gradients = [torch.randn_like(value) for value in initial]

    def groups(values):
        return [
            {
                "params": [nn.Parameter(value.clone())],
                "name": f"road.{name}",
                "mask_mode": mask_mode,
                "lr": 0.001 * (index + 1),
            }
            for index, (value, name, mask_mode) in enumerate(zip(values, names, mask_modes))
        ]

    split_groups = groups(initial)
    merged_groups = groups(initial)
    split = [SelectiveAdam([group], betas=(0.9, 0.99), eps=1e-15) for group in split_groups]
    merged = SelectiveAdam(merged_groups, betas=(0.9, 0.99), eps=1e-15)
    for optimizer, mask_mode in zip(split, mask_modes):
        optimizer.param_groups[0]["mask_mode"] = mask_mode
    for group, mask_mode in zip(merged.param_groups, mask_modes):
        group["mask_mode"] = mask_mode
    visibility = torch.arange(37, device="cuda") % 3 != 0

    for _ in range(3):
        for group, gradient in zip(split_groups, gradients):
            group["params"][0].grad = gradient.clone()
        for group, gradient in zip(merged_groups, gradients):
            group["params"][0].grad = gradient.clone()
        for optimizer in split:
            if optimizer.needs_visibility():
                optimizer.set_visibility(visibility)
            optimizer.step()
        if merged.needs_visibility():
            merged.set_visibility(visibility)
        merged.step()

    torch.cuda.synchronize()
    for split_group, merged_group in zip(split_groups, merged_groups):
        split_parameter = split_group["params"][0]
        merged_parameter = merged_group["params"][0]
        assert torch.equal(split_parameter, merged_parameter)
        split_state = next(
            optimizer.state[split_parameter] for optimizer in split if split_parameter in optimizer.state
        )
        merged_state = merged.state[merged_parameter]
        assert split_state["step"].item() == 3
        assert torch.equal(split_state["step"], merged_state["step"])
        assert torch.equal(split_state["exp_avg"], merged_state["exp_avg"])
        assert torch.equal(split_state["exp_avg_sq"], merged_state["exp_avg_sq"])


@pytest.mark.parametrize("use_closure", [False, True])
@pytest.mark.parametrize("mask_mode", ["dense", "visibility"])
def test_zero_width_group_is_skipped_and_other_groups_update(mask_mode, use_closure) -> None:
    _skip_without_real_kernel()
    positions = nn.Parameter(torch.zeros(4, 3, device="cuda"))
    extra_signal = nn.Parameter(torch.zeros(4, 0, device="cuda"))
    optimizer = SelectiveAdam(
        [
            {"params": [positions], "name": "rigids.positions", "mask_mode": mask_mode},
            {"params": [extra_signal], "name": "rigids.extra_signal", "mask_mode": mask_mode},
        ],
        lr=0.1,
    )
    if optimizer.needs_visibility():
        optimizer.set_visibility(torch.ones(4, dtype=torch.bool, device="cuda"))
    if use_closure:

        def closure() -> torch.Tensor:
            loss = positions.sum() + extra_signal.sum()
            loss.backward()
            return loss

        optimizer.step(closure)
    else:
        _ones_grad(positions)
        _ones_grad(extra_signal)
        optimizer.step()
    assert extra_signal.grad is None
    assert not torch.equal(positions, torch.zeros_like(positions))
    assert extra_signal not in optimizer.state or not optimizer.state[extra_signal]


class TestSelectiveAdamConstruction:
    """Construction-guard behavior."""

    def test_raises_without_compiled_kernel(self, monkeypatch):
        """Fail at construction when gsplat's fused Adam kernel is unavailable."""
        monkeypatch.setattr(optim_module, "has_adam", lambda: False)
        with pytest.raises(RuntimeError, match="fused CUDA adam kernel"):
            SelectiveAdam([nn.Parameter(torch.zeros(4, 3))])

    def test_constructs_when_kernel_available(self):
        """Verify the wrapper initializes its mask state when the real kernel exists."""
        opt, _ = _make_optimizer(selective_enabled=True)
        assert isinstance(opt, SelectiveAdam)
        assert opt.selective_enabled is True
        assert opt._visibility is None

    def test_dense_step_runs_real_kernel(self):
        """Smoke-test the dense path against the real CUDA kernel."""
        opt, param = _make_optimizer(selective_enabled=False)
        before = param.detach().clone()
        _ones_grad(param)
        opt.step()
        torch.cuda.synchronize()
        assert not torch.equal(param.detach(), before)

    def test_selective_enabled_updates_every_group(self, monkeypatch):
        monkeypatch.setattr(optim_module, "has_adam", lambda: True)
        groups = [
            {"params": [nn.Parameter(torch.zeros(5, 3))]},
            {"params": [nn.Parameter(torch.zeros(4, 4))]},
        ]
        optimizer = SelectiveAdam(groups, selective_enabled=True)

        optimizer.selective_enabled = False
        assert [group["mask_mode"] for group in optimizer.param_groups] == [
            "dense",
            "dense",
        ]
        assert optimizer.selective_enabled is False

        optimizer.selective_enabled = True
        assert [group["mask_mode"] for group in optimizer.param_groups] == [
            "visibility",
            "visibility",
        ]
        assert optimizer.selective_enabled is True

    def test_set_group_selective_writes_one_group_and_rejects_non_bool(self):
        groups = [{"mask_mode": "dense"}, {"mask_mode": "dense"}]

        SelectiveAdam.set_group_selective(groups[0], True)
        assert [group["mask_mode"] for group in groups] == ["visibility", "dense"]

        SelectiveAdam.set_group_selective(groups[0], False)
        assert [group["mask_mode"] for group in groups] == ["dense", "dense"]

        with pytest.raises(TypeError, match="selective_enabled must be bool"):
            SelectiveAdam.set_group_selective(groups[1], 1)
        assert groups[1]["mask_mode"] == "dense"


class TestSelectiveAdamNumGaussians:
    """_num_gaussians reports the shared leading dimension that gates empty layers."""

    def test_reports_leading_dim(self, monkeypatch):
        """Report the Gaussian count from a populated layer's parameters."""
        monkeypatch.setattr(optim_module, "has_adam", lambda: True)
        opt = SelectiveAdam([nn.Parameter(torch.zeros(5, 3))], selective_enabled=True)
        assert opt._num_gaussians() == 5

    def test_zero_for_empty_param(self, monkeypatch):
        """Report zero when a layer has been emptied (leading dim 0)."""
        monkeypatch.setattr(optim_module, "has_adam", lambda: True)
        opt = SelectiveAdam([nn.Parameter(torch.zeros(0, 3))], selective_enabled=True)
        assert opt._num_gaussians() == 0


class TestSelectiveAdamEmptyLayerNoOp:
    """A zero-Gaussian layer is a no-op instead of raising for a missing mask.

    Densification/relocation can prune a selective layer to empty; requiring a visibility
    mask for it would abort training. These tests are CPU-only: the empty-layer guard returns
    before gsplat's CUDA kernel is reached, so no GPU is required (``has_adam`` is mocked True).
    """

    def _empty_optimizer(self, monkeypatch, selective_enabled: bool = True) -> SelectiveAdam:
        monkeypatch.setattr(optim_module, "has_adam", lambda: True)
        return SelectiveAdam([nn.Parameter(torch.zeros(0, 3))], lr=0.1, selective_enabled=selective_enabled)

    def test_selective_empty_layer_step_is_noop(self, monkeypatch):
        """Selective mode must not raise when the layer has no Gaussians and no mask."""
        opt = self._empty_optimizer(monkeypatch, selective_enabled=True)
        assert opt.step() is None
        assert opt._visibility is None

    def test_selective_empty_layer_with_empty_mask_is_noop(self, monkeypatch):
        """An (empty) slice staged for an empty layer is consumed and cleared, not raised."""
        opt = self._empty_optimizer(monkeypatch, selective_enabled=True)
        opt.set_visibility(torch.empty(0))
        assert opt.step() is None
        assert opt._visibility is None

    def test_dense_empty_layer_step_is_noop(self, monkeypatch):
        """Dense mode also short-circuits an empty layer before the kernel."""
        opt = self._empty_optimizer(monkeypatch, selective_enabled=False)
        assert opt.step() is None

    def test_empty_layer_runs_closure_and_returns_loss(self, monkeypatch):
        """The no-op path still honors the optimizer.step(closure) contract."""
        opt = self._empty_optimizer(monkeypatch, selective_enabled=True)
        sentinel = torch.tensor(2.5)
        observed = {"grad_enabled": None}

        def closure():
            observed["grad_enabled"] = torch.is_grad_enabled()
            return sentinel

        assert opt.step(closure) is sentinel
        # step() is @torch.no_grad(), but the closure must still run with grad enabled.
        assert observed["grad_enabled"] is True

    def test_nonempty_layer_without_mask_still_raises(self, monkeypatch):
        """The guard must not mask the real error: a populated layer needs a mask."""
        monkeypatch.setattr(optim_module, "has_adam", lambda: True)
        groups = [{"params": [nn.Parameter(torch.zeros(4, 3))], "name": "background.means"}]
        opt = SelectiveAdam(groups, selective_enabled=True)
        with pytest.raises(RuntimeError, match=r"background\.means.*selective_enabled=False"):
            opt.step()


class TestSelectiveAdamMaskLifecycle:
    """set_visibility stores a mask; step consumes (clears) it exactly once."""

    def test_set_visibility_stores_mask(self):
        """Verify callers can stage a visibility mask for the next optimizer step."""
        opt, _ = _make_optimizer(selective_enabled=True)
        vis = torch.tensor([True, False, True, True], device="cuda")
        opt.set_visibility(vis)
        assert opt._visibility is vis

    def test_set_visibility_normalizes_numeric_mask(self):
        """Convert numeric visibility to the Boolean mask required by gsplat."""
        opt, _ = _make_optimizer(selective_enabled=True)
        opt.set_visibility(torch.tensor([1.0, 0.0, 1.0, 1.0], device="cuda"))
        assert opt._visibility is not None
        assert opt._visibility.dtype == torch.bool
        assert torch.equal(opt._visibility, torch.tensor([True, False, True, True], device="cuda"))

    def test_accumulate_visibility_unions_without_mutating_sources(self):
        """Accumulated masks OR together; sources may be shared views and must stay untouched."""
        opt, _ = _make_optimizer(selective_enabled=True)
        first = torch.tensor([True, False, False, False], device="cuda")
        second = torch.tensor([0.0, 1.0, 0.0, 0.0], device="cuda")
        opt.accumulate_visibility(first)
        opt.accumulate_visibility(second)
        assert torch.equal(opt._visibility, torch.tensor([True, True, False, False], device="cuda"))
        assert torch.equal(first, torch.tensor([True, False, False, False], device="cuda"))

        opt.zero_grad()
        assert opt._visibility is None
        assert opt._visibility_staged is False

    def test_step_consumes_and_clears_mask(self):
        """Ensure a staged mask is one-shot state and cannot leak into later steps."""
        opt, param = _make_optimizer(selective_enabled=True)
        _ones_grad(param)
        opt.set_visibility(torch.tensor([1.0, 0.0, 1.0, 1.0], device="cuda"))
        opt.step()
        assert opt._visibility is None

    def test_boolean_mask_reaches_gsplat_without_another_conversion(self, monkeypatch):
        """A shared Boolean view must reach every fused optimizer without a new tensor."""
        opt, param = _make_optimizer(selective_enabled=True)
        _ones_grad(param)
        visibility = torch.tensor([True, False, True, False], device="cuda")
        captured = {}

        def capture_mask(*args):
            captured["mask"] = args[4]

        monkeypatch.setattr(gsplat_adam_module, "adam", capture_mask)
        opt.set_visibility(visibility)
        opt.step()

        assert captured["mask"] is visibility


class TestSelectiveAdamSelectivePath:
    """selective_enabled=True branch."""

    def test_step_without_mask_raises(self):
        """Selective mode should fail loudly if no per-step visibility was provided."""
        opt, _ = _make_optimizer(selective_enabled=True)
        with pytest.raises(RuntimeError, match="no visibility mask"):
            opt.step()

    def test_step_with_empty_mask_raises(self):
        """Treat empty visibility tensors like missing masks in selective mode."""
        opt, _ = _make_optimizer(selective_enabled=True)
        opt.set_visibility(torch.empty(0, device="cuda"))
        with pytest.raises(RuntimeError, match="no visibility mask"):
            opt.step()

    def test_real_kernel_respects_and_does_not_mutate_shared_mask(self):
        """Prove NuRec's current gsplat call leaves shared mask storage unchanged."""
        opt, param = _make_optimizer(selective_enabled=True)
        before = param.detach().clone()
        _ones_grad(param)

        # Match the per-layer views shared by GaussiansSystem: this contiguous Boolean slice
        # starts inside a larger allocation, so checking the full backing tensor catches writes
        # both within the mask and outside the view.
        visibility_backing = torch.tensor(
            [False, True, False, True, False, True],
            dtype=torch.bool,
            device="cuda",
        )
        visibility = visibility_backing[1:5]
        assert visibility.is_contiguous()
        assert visibility.storage_offset() > 0
        backing_before = visibility_backing.clone()
        visibility_before = visibility.clone()

        opt.set_visibility(visibility)
        opt.step()
        torch.cuda.synchronize()

        assert torch.equal(visibility_backing, backing_before)
        assert torch.equal(visibility, visibility_before)
        after = param.detach()
        assert not torch.equal(after[0], before[0])
        assert torch.equal(after[1], before[1])
        assert not torch.equal(after[2], before[2])
        assert torch.equal(after[3], before[3])

    def test_selective_step_does_not_retain_visibility_reference(self):
        """The wrapper must not hold the visibility tensor after the step consumes it."""
        opt, param = _make_optimizer(selective_enabled=True)
        _ones_grad(param)
        opt.set_visibility(torch.tensor([1.0, 0.0, 1.0, 1.0], device="cuda"))
        opt.step()
        # The one-shot mask slot is cleared and no other attribute pins the mask.
        assert opt._visibility is None
        assert not hasattr(opt, "last_visibility")


class TestSelectiveAdamDensePath:
    """selective_enabled=False branch behaves like plain Adam (dense)."""

    def test_stored_mask_ignored_updates_all_rows(self):
        """Dense mode should update every row even if a restrictive mask was staged."""
        opt, param = _make_optimizer(n=4, selective_enabled=False)
        before = param.detach().clone()
        _ones_grad(param)
        opt.set_visibility(torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda"))  # must be ignored
        opt.step()
        torch.cuda.synchronize()
        assert torch.all(param.detach() != before)

    def test_dense_path_matches_all_visible_selective_path_over_multiple_steps(self):
        """Dense mode should be numerically equivalent to selective mode with all rows visible."""
        dense_opt, dense_param = _make_optimizer(n=3, d=2, selective_enabled=False, lr=0.05)
        selective_opt, selective_param = _make_optimizer(n=3, d=2, selective_enabled=True, lr=0.05)
        initial = torch.tensor(
            [[0.0, 0.5], [1.0, -1.0], [2.0, -2.0]],
            device="cuda",
        )
        dense_param.data.copy_(initial)
        selective_param.data.copy_(initial)

        gradients = [
            torch.tensor([[1.0, -2.0], [0.5, 0.25], [-1.5, 3.0]], device="cuda"),
            torch.tensor([[-0.25, 0.75], [2.0, -0.5], [1.0, -1.0]], device="cuda"),
        ]
        ignored_mask = torch.tensor([1.0, 0.0, 0.0], device="cuda")
        all_visible_mask = torch.ones(3, device="cuda")
        for grad in gradients:
            dense_param.grad = grad.clone()
            selective_param.grad = grad.clone()

            # Dense mode ignores any staged visibility.
            dense_opt.set_visibility(ignored_mask)
            dense_opt.step()

            # The equivalent selective path is the same kernel with every row visible.
            selective_opt.set_visibility(all_visible_mask)
            selective_opt.step()

        torch.cuda.synchronize()
        assert torch.allclose(dense_param.detach(), selective_param.detach(), rtol=1e-5, atol=1e-6)

        dense_state = dense_opt.state[dense_param]
        selective_state = selective_opt.state[selective_param]
        assert torch.allclose(dense_state["exp_avg"], selective_state["exp_avg"], rtol=1e-5, atol=1e-6)
        assert torch.allclose(
            dense_state["exp_avg_sq"],
            selective_state["exp_avg_sq"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_dense_step_after_selective_updates_all_rows(self):
        """Flipping selective→dense should update every row regardless of a stored mask."""
        opt, param = _make_optimizer(selective_enabled=True)
        _ones_grad(param)
        opt.set_visibility(torch.tensor([1.0, 0.0, 1.0, 1.0], device="cuda"))
        opt.step()
        # Flip to dense and step again: the stored mask must be ignored and all rows move.
        opt.selective_enabled = False
        before = param.detach().clone()
        _ones_grad(param)
        opt.set_visibility(torch.tensor([1.0, 0.0, 1.0, 1.0], device="cuda"))
        opt.step()
        torch.cuda.synchronize()
        assert torch.all(param.detach() != before)


class TestSelectiveAdamClosureAndZeroGrad:
    """Closure execution and zero_grad semantics."""

    def test_closure_runs_under_grad_and_loss_returned(self):
        """Match PyTorch/Lightning optimizer.step(closure) expectations."""
        opt, param = _make_optimizer(selective_enabled=False)
        _ones_grad(param)
        sentinel = torch.tensor(1.23, device="cuda")
        observed = {"grad_enabled": None}

        def closure():
            observed["grad_enabled"] = torch.is_grad_enabled()
            return sentinel

        loss = opt.step(closure)
        assert loss is sentinel
        # step() is @torch.no_grad(), but the closure must run with grad enabled.
        assert observed["grad_enabled"] is True

    def test_step_without_closure_returns_none(self):
        """Keep the no-closure step return value compatible with standard optimizers."""
        opt, param = _make_optimizer(selective_enabled=False)
        _ones_grad(param)
        assert opt.step() is None

    def test_zero_grad_always_sets_to_none(self):
        """Mirror FusedAdam's zero_grad behavior even if callers request zero tensors."""
        opt, _ = _make_optimizer(selective_enabled=False)
        param = opt.param_groups[0]["params"][0]
        param.grad = torch.ones_like(param)
        # Even when explicitly asked not to, the wrapper forces set_to_none=True.
        opt.zero_grad(set_to_none=False)
        assert param.grad is None


class TestSelectiveAdamMultiStep:
    """Multi-step selective behavior with one mask consumed per optimizer step."""

    def test_selective_mask_must_be_reset_each_step(self):
        """Require a fresh mask for every selective step; the prior mask must not persist."""
        opt, param = _make_optimizer(n=4, selective_enabled=True)

        first_mask = torch.tensor([1.0, 0.0, 0.0, 1.0], device="cuda")
        _ones_grad(param)
        opt.set_visibility(first_mask)
        opt.step()
        torch.cuda.synchronize()
        assert opt._visibility is None

        param.grad = torch.ones_like(param)
        with pytest.raises(RuntimeError, match="no visibility mask"):
            opt.step()

        second_mask = torch.tensor([0.0, 1.0, 1.0, 0.0], device="cuda")
        before_second_step = param.detach().clone()
        param.grad = torch.ones_like(param)
        opt.set_visibility(second_mask)
        opt.step()
        torch.cuda.synchronize()

        after_second_step = param.detach()
        assert torch.equal(after_second_step[0], before_second_step[0])
        assert not torch.equal(after_second_step[1], before_second_step[1])
        assert not torch.equal(after_second_step[2], before_second_step[2])
        assert torch.equal(after_second_step[3], before_second_step[3])
        assert opt._visibility is None


def _factory_trainer_config(
    *, world_size: int = 1, batch_size_scaling_factor: float = 1.0, relative_lr: bool = False
) -> TrainerConfig:
    """Build a complete trainer config for optimizer factory tests."""
    return TrainerConfig(
        max_epochs=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        precision=32,
        world_size=world_size,
        device_count=world_size,
        batch_size_scaling_factor=batch_size_scaling_factor,
        relative_lr=relative_lr,
    )


def test_every_optimizer_config_name_has_a_factory() -> None:
    """Every dispatcher indexes optim_fns by config name, so the Literal and the registry must agree."""
    names = get_args(OptimizerConfig.model_fields["name"].annotation)
    assert set(names) <= set(optim_fns)


@pytest.mark.parametrize("backend", ["fused_adam", "gsplat_fused_adam"])
def test_fused_factory_routing_preserves_scaling(
    monkeypatch, backend: Literal["fused_adam", "gsplat_fused_adam"]
) -> None:
    calls = []

    def selected(params, **kwargs):
        calls.append((params, kwargs))
        return object()

    def wrong_backend(*args, **kwargs):
        pytest.fail("Selected the other FusedAdam backend")

    monkeypatch.setitem(optim_module.optim_fns, "fused_adam", selected if backend == "fused_adam" else wrong_backend)
    monkeypatch.setattr(
        gsplat.optimizers, "FusedAdam", selected if backend == "gsplat_fused_adam" else wrong_backend, raising=False
    )
    model = nn.Linear(2, 1, bias=False)
    config = OptimizerConfig(
        name=backend,
        args={"lr": 0.01, "betas": [0.9, 0.99], "adam_w_mode": False},
        params={"weight": {"args": {"lr": 0.002}}},
    )
    trainer = _factory_trainer_config(world_size=2, batch_size_scaling_factor=2, relative_lr=True)
    optim_module.parse_optimizer(config, model, trainer, "layer")
    groups, args = calls[0]
    assert args["lr"] == pytest.approx(0.02)
    assert args["betas"] == pytest.approx([0.9**4, 0.99**4])
    assert args["adam_w_mode"] is False
    assert groups[0]["lr"] == pytest.approx(0.004)
    assert groups[0]["name"] == "layer.weight"
    assert groups[0]["params"][0] is model.weight
    assert config.args["lr"] == 0.01
    assert config.params is not None
    assert config.params["weight"]["args"]["lr"] == 0.002


def test_legacy_fused_factory_does_not_require_native_export(monkeypatch) -> None:
    monkeypatch.delattr(gsplat.optimizers, "FusedAdam", raising=False)
    calls = []
    monkeypatch.setitem(optim_module.optim_fns, "fused_adam", lambda params, **kwargs: calls.append((params, kwargs)))
    model = nn.Linear(2, 1, bias=False).half()
    config = OptimizerConfig(name="fused_adam", args={"lr": 0.01, "betas": [0.9, 0.99], "capturable": True})
    trainer = _factory_trainer_config(world_size=1, batch_size_scaling_factor=1, relative_lr=False)
    optim_module.parse_optimizer(config, model, trainer)
    assert calls[0][0][0].dtype == torch.float16
    assert calls[0][1]["capturable"] is True
    config.name = "gsplat_fused_adam"
    with pytest.raises(ImportError):
        optim_module.parse_optimizer(config, model, trainer)


def test_gsplat_fused_factory_restores_checkpoint_with_delayed_gradient() -> None:
    """Resume updates through the factory with a lazily initialized parameter."""
    _skip_without_real_kernel()
    config = OptimizerConfig(name="gsplat_fused_adam", args={"lr": 0.01, "betas": [0.9, 0.99]})
    trainer = _factory_trainer_config(world_size=1, batch_size_scaling_factor=1, relative_lr=False)
    model = nn.Linear(2, 1, device="cuda")
    optimizer = optim_module.parse_optimizer(config, model, trainer)
    assert isinstance(optimizer, gsplat.optimizers.FusedAdam)

    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = None
    optimizer.step()
    assert not optimizer.state.get(model.bias)

    checkpoint = copy.deepcopy(optimizer.state_dict())
    restored_model = copy.deepcopy(model)
    restored_optimizer = optim_module.parse_optimizer(config, restored_model, trainer)
    assert isinstance(restored_optimizer, gsplat.optimizers.FusedAdam)
    restored_optimizer.load_state_dict(checkpoint)
    assert not restored_optimizer.state.get(restored_model.bias)

    for current_model, current_optimizer in ((model, optimizer), (restored_model, restored_optimizer)):
        current_model.weight.grad = torch.full_like(current_model.weight, 0.5)
        current_model.bias.grad = torch.ones_like(current_model.bias)
        current_optimizer.step()
    torch.cuda.synchronize()

    assert torch.equal(model.weight, restored_model.weight)
    assert torch.equal(model.bias, restored_model.bias)
    expected_state = optimizer.state_dict()
    actual_state = restored_optimizer.state_dict()
    assert actual_state["param_groups"] == expected_state["param_groups"]
    assert actual_state["state"].keys() == expected_state["state"].keys()
    for parameter_id, expected in expected_state["state"].items():
        actual = actual_state["state"][parameter_id]
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(actual[key], value)
            else:
                assert actual[key] == value
