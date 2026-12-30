# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``create_profiler`` scales its step range with the typed trainer configuration of the run."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from omegaconf import DictConfig, OmegaConf

from nurec.config.trainer import TrainerConfig
from nurec.config.trainer_testing import make_trainer_config
from nurec.utils.profiling import create_profiler


@pytest.fixture(autouse=True)
def _no_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    # TrainerConfig.model_post_init reads SLURM variables; keep the tests independent of the host.
    monkeypatch.delenv("SLURM_NTASKS_PER_NODE", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)


def _dumped_config(trainer_config: TrainerConfig, out_dir: Path, start_step: int, num_steps: int) -> DictConfig:
    """The parts of a dumped run configuration that ``create_profiler`` reads, with profiling enabled."""
    return OmegaConf.create(
        {
            "out_dir": str(out_dir),
            "run_id": "run",
            "dataset": {"n_samples_per_epoch": 30000},
            "trainer": trainer_config.to_dictconfig(),
            "profiling": {
                "enabled": True,
                "params": {
                    "start_step": start_step,
                    "num_steps": num_steps,
                    "activities": {"cpu": True, "cuda": False},
                    "record_shapes": False,
                    "profile_memory": False,
                    "with_flops": False,
                    "with_stack": False,
                    "with_modules": False,
                    "output_dir": "profiling",
                    "export_to_chrome": False,
                    "emit_nvtx": False,
                },
            },
        }
    )


@pytest.mark.parametrize(
    ("world_size", "views_per_step", "expected"),
    [
        # One rank and one view per step: the configured range, as before the views per step existed.
        (1, 1.0, (800, 400)),
        # Two ranks: the range is divided by the world size, as before.
        (2, 1.0, (400, 200)),
        # Four views per step: frames 800 to 1200 are steps 200 to 300.
        (1, 4.0, (200, 100)),
        (2, 4.0, (100, 50)),
    ],
)
def test_create_profiler_scales_the_steps_with_the_saved_trainer_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world_size: int, views_per_step: float, expected: tuple[int, int]
) -> None:
    trainer_config = make_trainer_config(world_size=world_size, views_per_step=views_per_step)
    config = _dumped_config(trainer_config, tmp_path, start_step=800, num_steps=400)
    assert config.trainer.views_per_step == views_per_step
    monkeypatch.setattr("pytorch_lightning.profilers.PyTorchProfiler", Mock())

    create_profiler(config)

    assert (config.profiling.params.start_step, config.profiling.params.num_steps) == expected
