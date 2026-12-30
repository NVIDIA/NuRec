# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from nurec.config.trainer_testing import make_trainer_config
from nurec.utils.trainer import (
    adjust_betas_for_batch_size,
    adjust_gamma_for_world_size,
    adjust_gaussian_count_for_world_size,
    adjust_learning_rate_for_batch_size,
    adjust_num_workers_for_world_size,
    adjust_step_for_world_size,
    effective_batch_size,
)


@pytest.fixture(autouse=True)
def _no_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    # TrainerConfig.model_post_init reads SLURM variables; keep the tests independent of the host.
    monkeypatch.delenv("SLURM_NTASKS_PER_NODE", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)


@pytest.mark.parametrize("views_per_step", [1.0, 4.0, 24 / 7])
def test_views_per_step_survives_a_configuration_round_trip(views_per_step: float) -> None:
    config = make_trainer_config(views_per_step=views_per_step)
    restored = type(config).model_validate(config.model_dump())
    assert restored.views_per_step == views_per_step
    assert config.to_dictconfig().views_per_step == views_per_step
    assert adjust_step_for_world_size(restored, 1001) == adjust_step_for_world_size(config, 1001)


@pytest.mark.parametrize("value", [0.0, 0.5, float("nan"), float("inf")])
def test_views_per_step_rejects_invalid_values(value: float) -> None:
    with pytest.raises(ValueError):
        make_trainer_config(views_per_step=value)


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_default_views_per_step_reproduces_world_size_scaling(world_size: int) -> None:
    """With views_per_step omitted the results equal the world_size-only formulas bit for bit."""
    config = make_trainer_config(world_size=world_size)

    assert effective_batch_size(config) == world_size
    assert adjust_step_for_world_size(config, 1001) == int(math.ceil(1001 / (world_size * 1.0)))
    assert adjust_gamma_for_world_size(config, 0.99) == pow(0.99, world_size * 1.0)
    assert adjust_learning_rate_for_batch_size(config, 1e-3) == 1e-3 * math.sqrt(world_size * 1.0)
    assert adjust_betas_for_batch_size(config, [0.9, 0.999]) == [
        math.pow(0.9, world_size),
        math.pow(0.999, world_size),
    ]


@pytest.mark.parametrize("views_per_step", [1.0, 6.0, 24 / 7])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_adjustments_scale_with_world_size_times_views_per_step(world_size: int, views_per_step: float) -> None:
    config = make_trainer_config(
        world_size=world_size,
        views_per_step=views_per_step,
        batch_size_scaling_factor=0.5,
        training_step_scaling_factor=2.0,
    )
    views = world_size * views_per_step

    assert effective_batch_size(config) == views
    assert adjust_step_for_world_size(config, 1001) == math.ceil(1001 / (views * 2.0))
    assert adjust_step_for_world_size(config, -1) == -1
    assert adjust_gamma_for_world_size(config, 0.99) == pytest.approx(0.99 ** (views * 2.0))
    assert adjust_learning_rate_for_batch_size(config, 1e-3) == pytest.approx(1e-3 * math.sqrt(views * 0.5))
    assert adjust_betas_for_batch_size(config, [0.9, 0.999]) == pytest.approx(
        [0.9 ** (views * 0.5), 0.999 ** (views * 0.5)]
    )


@pytest.mark.parametrize("views_per_step", [1.0, 6.0])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_relative_flags_disable_step_and_lr_scaling_but_not_gamma_and_betas(
    world_size: int, views_per_step: float
) -> None:
    """``relative_schedule`` gates the step and ``relative_lr`` gates the learning rate. Gamma and the
    betas read neither flag: they always scale with world_size * views_per_step."""
    config = make_trainer_config(
        world_size=world_size, views_per_step=views_per_step, relative_lr=False, relative_schedule=False
    )
    views = world_size * views_per_step

    assert adjust_step_for_world_size(config, 1001) == 1001
    assert adjust_learning_rate_for_batch_size(config, 1e-3) == 1e-3
    assert adjust_gamma_for_world_size(config, 0.99) == pytest.approx(0.99**views)
    assert adjust_betas_for_batch_size(config, [0.9, 0.999]) == pytest.approx([0.9**views, 0.999**views])


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_gaussian_count_and_num_workers_ignore_views_per_step(world_size: int) -> None:
    """Gaussian ownership and data-loader workers are split over the ranks only."""
    default = make_trainer_config(world_size=world_size)
    with_views = make_trainer_config(world_size=world_size, views_per_step=6.0)

    for count in (0, 7, 1001):
        assert adjust_gaussian_count_for_world_size(with_views, count) == adjust_gaussian_count_for_world_size(
            default, count
        )
    # Rank 0 takes the remainder first.
    assert adjust_gaussian_count_for_world_size(with_views, 1001) == 1001 // world_size + (1001 % world_size > 0)
    for num_workers in (0, 6, 9):
        assert adjust_num_workers_for_world_size(with_views, num_workers) == math.ceil(num_workers / world_size)
