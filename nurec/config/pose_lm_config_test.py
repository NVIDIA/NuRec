# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``model.calib.optimizer`` with the Levenberg-Marquardt pose step through the real Hydra composition.

car2sim_6cam keeps Adam unless ``model/calib=free_pose_lm`` is selected; every PoseLM argument is a leaf and an unknown
leaf, Adam's arguments under ``pose_lm`` and lidar calibration with ``pose_lm`` are refused at parse time.
"""

from __future__ import annotations

from typing import Any

import pytest

from pydantic import ValidationError

from nurec.config.model import CalibConfig
from nurec.config.optim import OptimizerConfig, PoseLMOptimizerArgs, PoseLMOptimizerConfig
from nurec.config.parse import parse_typed_config


CAR2SIM_CONFIG = "configs/apps/prod/Hyperion-8.1/car2sim_6cam"
PLACEHOLDER_PATH_ARGS = ["dataset.path=/does/not/matter", "out_dir=/does/not/matter", "++logger.run_id=pose_lm"]


def _calib(extra: list[str]) -> CalibConfig:
    calib = parse_typed_config(CAR2SIM_CONFIG, PLACEHOLDER_PATH_ARGS + extra).model.calib
    assert calib is not None
    return calib


def test_recipe_default_is_unchanged() -> None:
    calib = _calib([])
    assert isinstance(calib.optimizer, OptimizerConfig)
    assert calib.optimizer.name == "fused_adam"
    assert calib.optimizer.args == {"lr": 0.0001, "eps": 1.0e-15, "betas": [0.9, 0.99], "weight_decay": 1.0e-6}


def test_free_pose_lm_group_selects_pose_lm_with_the_schema_defaults() -> None:
    calib = _calib(["model/calib=free_pose_lm"])
    assert calib.name == "free-pose-calib" and calib.camera.enabled and not calib.lidar.enabled
    assert isinstance(calib.optimizer, PoseLMOptimizerConfig)
    args = calib.optimizer.args
    # the yaml repeats the schema defaults
    assert args == PoseLMOptimizerArgs()
    assert (args.lr, args.damping, args.trust_region_px, args.trust_region_px_early) == (0.7, 0.01, 1.0, 0.5)
    assert (args.prior_translation_m, args.prior_rotation_deg) == (0.001, 0.01)
    assert calib.scheduler is not None and calib.scheduler.name == "SequentialLR"
    # Flat alpha after the start gate: the third scheduler is a constant factor of one, not free_pose's cosine.
    schedulers = calib.to_dictconfig()["scheduler"]["schedulers"]
    assert [entry["name"] for entry in schedulers] == ["ConstantLR", "LinearLR", "ConstantLR"]
    assert schedulers[2]["args"]["factor"] == 1.0 and "min_factor" not in schedulers[2]["args"]
    plain: dict[str, Any] = calib.to_dictconfig()["optimizer"]
    assert plain["name"] == "pose_lm" and plain["args"]["kappa"] == 8.0


def test_leaf_overrides() -> None:
    calib = _calib(
        [
            "model/calib=free_pose_lm",
            "model.calib.optimizer.args.kappa=35.5",
            "model.calib.optimizer.args.min_opacity=0.6",
            "model.calib.optimizer.args.lr=0.5",
        ]
    )
    assert isinstance(calib.optimizer, PoseLMOptimizerConfig)
    assert (calib.optimizer.args.kappa, calib.optimizer.args.min_opacity, calib.optimizer.args.lr) == (35.5, 0.6, 0.5)


@pytest.mark.parametrize(
    "extra, message",
    [
        (["model/calib=free_pose_lm", "+model.calib.optimizer.args.kapa=3"], "kapa"),
        (["model/calib=free_pose_lm", "model.calib.optimizer.args.kappa=0"], "kappa"),
        # the per-frame information filter was removed: its leaf is unknown
        (["model/calib=free_pose_lm", "+model.calib.optimizer.args.filter_gamma=0.6"], "filter_gamma"),
        (["model/calib=free_pose_lm", "model.calib.lidar.enabled=true"], "lidar.enabled=false"),
        (["model/calib=free_pose_lm", "model.calib.optimizer.args.lr=3e-4"], "not a learning rate"),
        (["model/calib=free_pose_lm", "model.calib.optimizer.args.lr=1.5"], "not a learning rate"),
        # switching only the name keeps Adam's arguments, which pose_lm does not take
        (["model.calib.optimizer.name=pose_lm"], "eps"),
    ],
)
def test_bad_leaves_are_refused(extra: list[str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _calib(extra)


@pytest.mark.parametrize("leaf", ["detach_pose_chain", "side_stream"])
def test_removed_run_switches_are_unknown_leaves(leaf: str) -> None:
    """The detached pose chain and the side stream are how the step always runs: their former leaves are refused."""
    with pytest.raises(ValidationError, match=leaf):
        _calib(["model/calib=free_pose_lm", f"+model.calib.optimizer.args.{leaf}=true"])


def test_unknown_optimizer_name_is_refused() -> None:
    with pytest.raises(ValidationError, match="pose_lm"):
        CalibConfig.model_validate(
            {
                "name": "free-pose-calib",
                "lidar": {"enabled": False},
                "camera": {"enabled": True},
                "optimizer": {"name": "x"},
            }
        )
