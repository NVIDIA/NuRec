# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Car2Sim one- and two-mile long-reconstruction presets compose and scale with route length."""

from typing import Any, cast

import pytest

from omegaconf import OmegaConf

from nurec.config.parse import parse_typed_config


ROOT = "configs/apps/prod/Hyperion-8.1/long-reconstructions"
OVERRIDES = [
    "dataset.path=/does/not/matter",
    "out_dir=/does/not/matter",
    "++logger.run_id=gemx_masked_config_test",
]


def _compose(name: str) -> dict[str, Any]:
    config = OmegaConf.to_container(parse_typed_config(f"{ROOT}/{name}", OVERRIDES).to_dictconfig(), resolve=True)
    assert isinstance(config, dict)
    return cast(dict[str, Any], config)


@pytest.fixture(scope="module")
def configs() -> dict[str, dict[str, Any]]:
    names = ("car2sim_1mile", "car2sim_2mile")
    return {name: _compose(name) for name in names}


@pytest.mark.parametrize("miles", [1, 2])
def test_visibility_masks_are_enabled(configs: dict[str, dict[str, Any]], miles: int) -> None:
    preset = configs[f"car2sim_{miles}mile"]
    model = preset["model"]
    assert model["strategy"]["name"] == "mcmc"
    assert model["strategy"]["perturb"]["visible_only_layer_ids"] == ["dynamic_rigids"]
    assert model["strategy"]["relocate"]["opacity_only_layer_ids"] == ["dynamic_rigids"]
    assert model["strategy"]["relocate"]["max_invisible_steps"] > 0
    assert model["gaussian_selective"] and model["gaussian_density_selective"] and model["gaussian_scale_selective"]
    rigid_optimizers = model["layers"]["dynamic_rigids"]["optimizers"]
    assert [optimizer["name"] for optimizer in rigid_optimizers] == ["selective_adam", "selective_adam"]
    sampler = preset["dataset"]["samplers"]["batch_sampler"]
    assert not sampler["camera_frame_sampler"]["ego_motion_weighting"]["enabled"]
    assert not sampler["lidar_frame_sampler"]["ego_motion_weighting"]["enabled"]
    assert model["layers"]["dynamic_rigids"]["tracks_calib"]["name"] == "elevation-aware-unicycle-tracks-calib"
    assert model["layers"]["dynamic_rigids"]["fourier_features_dim"] == 20
    deformables = model["layers"]["dynamic_deformables"]
    assert deformables["initialization"]["name"] == "body-tracks"
    assert deformables["name"] == "motion-basis-deformable-gaussians"


@pytest.mark.parametrize("miles", [1, 2])
def test_track_calibration_schedule_follows_its_start(configs: dict[str, dict[str, Any]], miles: int) -> None:
    preset = configs[f"car2sim_{miles}mile"]
    total = preset["dataset"]["n_samples_per_epoch"] * preset["trainer"]["max_epochs"]
    for layer_id in ("dynamic_rigids", "dynamic_deformables"):
        calib = preset["model"]["layers"][layer_id]["tracks_calib"]
        start = calib["start_global_step"]
        assert start == 3500 * miles
        assert calib["scheduler"]["milestones"] == [start, start]
        assert calib["scheduler"]["schedulers"][0]["args"]["total_iters"] == start
        assert calib["scheduler"]["schedulers"][2]["args"]["T_max"] == total - start


def test_two_mile_doubles_route_length_values(configs: dict[str, dict[str, Any]]) -> None:
    one, two = configs["car2sim_1mile"], configs["car2sim_2mile"]
    paths = [
        "dataset.n_samples_per_epoch",
        "model.post_processing.b.scheduler_warmup_steps",
        "model.strategy.add.start_iteration",
        "model.strategy.add.frequency",
        "model.strategy.relocate.frequency",
        "model.strategy.relocate.end_iteration",
        "model.layers.dynamic_rigids.initialization.num_point_cloud_points_in_layer",
        "model.layers.dynamic_deformables.initialization.body_total_point_limit",
        "model.layers.background.progressive_training.increase_frequency",
        "model.layers.dynamic_rigids.tracks_calib.start_global_step",
        "loss.semantic.start_step",
        "loss.node_semantic_gaussians.start_step",
        "loss.depth_normal_consistency.start_step",
    ]
    for path in paths:
        assert OmegaConf.select(OmegaConf.create(two), path) == 2 * OmegaConf.select(OmegaConf.create(one), path), path
    freeze = "model.layers.dynamic_rigids.fourier_freeze_until_step"
    assert OmegaConf.select(OmegaConf.create(two), freeze) == 2 * OmegaConf.select(OmegaConf.create(one), freeze)
