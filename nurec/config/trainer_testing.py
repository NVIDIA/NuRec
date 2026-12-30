# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test support: a minimal valid ``TrainerConfig``."""

from typing import Any

from nurec.config.trainer import TrainerConfig


def make_trainer_config(*, world_size: int = 1, views_per_step: float = 1.0, **overrides: Any) -> TrainerConfig:
    """A single-node ``TrainerConfig`` with ``world_size`` devices; ``overrides`` replace any other field.

    ``TrainerConfig`` reads the SLURM environment, so callers clear ``SLURM_NTASKS_PER_NODE`` / ``SLURM_NNODES``.
    """
    kwargs: dict[str, Any] = dict(
        world_size=world_size,
        views_per_step=views_per_step,
        num_nodes=1,
        device_count=world_size,
        max_epochs=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        precision="32",
    )
    kwargs.update(overrides)
    return TrainerConfig(**kwargs)
