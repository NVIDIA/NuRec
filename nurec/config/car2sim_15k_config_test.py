# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The car2sim_15k preset through the real Hydra composition: the leaves of the 15k recipe, and car2sim_6cam untouched.

Leaves the preset does not change are compared against ``classic_base``, car2sim_6cam with the four option groups the
preset pins (the classic 30k recipe it was measured against); ``base`` is car2sim_6cam as it is, the TamingGS recipe.

The resolved preset and both bases are also written to the test's undeclared outputs (``car2sim_15k.parsed.yaml``,
``car2sim_6cam.parsed.yaml``, ``car2sim_6cam_classic.parsed.yaml``), so a reviewer can compare them leaf by leaf with
each other or a run's ``parsed.yaml``.
"""

from __future__ import annotations

import os
import re

from pathlib import Path

import pytest

from omegaconf import OmegaConf

from nurec.config.model import (
    OFF_RECIPE_CULL_LEAVES,
    ActiveTileMaskStrategy,
    BaseMCMCStrategyConfig,
    LidarCollectMode,
    MCMCStrategyConfig,
    PPISPPostProcessingConfig,
    TamingGSMCMCStrategyConfig,
)
from nurec.config.nurec import NuRecConfig
from nurec.config.optim import OptimizerConfig, PoseLMOptimizerConfig
from nurec.config.parse import dump_config, parse_typed_config
from nurec.repo_root import __reporoot__
from nurec.utils.trainer import adjust_step_for_world_size


PRESET = "configs/apps/prod/Hyperion-8.1/car2sim_15k"
BASE = "configs/apps/prod/Hyperion-8.1/car2sim_6cam"
LIDAR = "configs/apps/prod/Hyperion-8.1/car2sim_lidar"
PLACEHOLDER_ARGS = ["dataset.path=/does/not/matter", "out_dir=/does/not/matter", "++logger.run_id=car2sim_15k"]


@pytest.fixture(scope="module")
def preset() -> NuRecConfig:
    return parse_typed_config(PRESET, PLACEHOLDER_ARGS)


@pytest.fixture(scope="module")
def base() -> NuRecConfig:
    return parse_typed_config(BASE, PLACEHOLDER_ARGS)


# The four option groups the preset pins (see its defaults list), as override entries of a composed config.
CLASSIC_BASE_OVERRIDES = (
    "strategy: mcmc",
    "mcmc_schedule: densify_20000_to_35000",
    'mcmc_max_gaussians: "2000000"',
    'samples_per_epoch: "30000"',
)


@pytest.fixture(scope="module")
def classic_base(tmp_path_factory: pytest.TempPathFactory) -> NuRecConfig:
    """car2sim_6cam with the four option groups the preset pins: the classic 30k recipe the preset was measured against,
    which car2sim_6cam itself no longer trains (it selects the TamingGS recipe, 27000 samples per epoch). The leaves the
    preset leaves alone are compared against this base, since the schedules derived from the number of samples per
    epoch (the ExponentialLR decays) differ between the preset and the TamingGS base."""
    config = tmp_path_factory.mktemp("classic_base") / "car2sim_6cam_classic.yaml"
    config.write_text(
        "# @package _global_\ndefaults:\n  - /apps/prod/Hyperion-8.1/car2sim_6cam\n"
        + "".join(f"  - override /apps/prod/Hyperion-8.1/options/{entry}\n" for entry in CLASSIC_BASE_OVERRIDES)
        + "  - _self_\n"
    )
    return parse_typed_config(str(config), PLACEHOLDER_ARGS)


def _albedo_lr(config: NuRecConfig) -> float:
    optimizers = config.model.layers["dynamic_rigids"].to_dictconfig()["optimizers"]
    return float(optimizers[1]["params"]["features_albedo"]["args"]["lr"])


def test_the_preset_compresses_the_schedule_and_keeps_the_half_resolution_render(preset: NuRecConfig) -> None:
    assert preset.trainer.training_step_scaling_factor == 2
    sampler = preset.to_dictconfig()["dataset"]["samplers"]["batch_sampler"]["camera_pixel_sampler"]
    assert sampler["resolution"]["mode"] == "relative" and sampler["resolution"]["subsample"] == 2


def test_the_preset_steps_camera_poses_with_the_lm_step(preset: NuRecConfig) -> None:
    calib = preset.model.calib
    assert calib is not None and calib.camera.enabled and not calib.lidar.enabled
    assert isinstance(calib.optimizer, PoseLMOptimizerConfig)
    assert calib.optimizer.args.kappa == 8.0 and calib.optimizer.args.lr == 0.7
    schedulers = calib.to_dictconfig()["scheduler"]["schedulers"]
    assert [entry["name"] for entry in schedulers] == ["ConstantLR", "LinearLR", "ConstantLR"]


def test_the_preset_starts_the_background_large_and_culls_it(preset: NuRecConfig) -> None:
    background = preset.model.layers["background"].to_dictconfig()
    assert background["initialization"]["num_point_cloud_points"] == 5_000_000
    strategy = preset.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig)
    cull = strategy.warmup_cull
    assert cull.enabled and cull.layers == ["background"] and cull.cull_step == 3564 and cull.keep_n == 1_200_000


def test_the_preset_culls_before_the_first_addition_and_the_donor_gate(preset: NuRecConfig) -> None:
    """The cull's config step is trainer step 1782 at the preset's step scaling (one process), and the order the
    preset's header relies on holds in trainer steps: the cull, then the addition start (additions run from the first
    addition step after it), then the donor gate, all inside the run. A change to the step scaling or the densify
    schedule that breaks the order fails here."""
    strategy = preset.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig)
    trainer = preset.trainer
    assert trainer.world_size == 1 and trainer.relative_schedule
    raw_cull_step = strategy.warmup_cull.cull_step
    assert raw_cull_step is not None
    cull = adjust_step_for_world_size(trainer, raw_cull_step)
    addition_start = adjust_step_for_world_size(trainer, strategy.add.start_iteration)
    donor_gate = preset.system.convergence_tracker.donor_from_step  # a trainer step
    assert donor_gate is not None
    samples_per_epoch = preset.to_dictconfig()["dataset"]["n_samples_per_epoch"]
    last = trainer.max_epochs * adjust_step_for_world_size(trainer, samples_per_epoch)  # as BaseSystem sets max_steps
    assert (cull, addition_start, donor_gate, last) == (1782, 2000, 2500, 15_000)
    assert cull < addition_start < donor_gate < last


def test_the_preset_runs_the_tracker_with_the_donor_gate(preset: NuRecConfig) -> None:
    tracker = preset.to_dictconfig()["system"]["convergence_tracker"]
    assert tracker["enabled"]
    assert (tracker["contribution_low_quantile"], tracker["donor_min_pool_share"]) == (0.9, 0.08)
    assert tracker["donor_from_step"] == 2500
    assert [rule["low_contribution"] for rule in tracker["donor_exclude_rules"]] == [True]
    assert list(tracker["donor_layers"]) == ["background", "dynamic_rigids", "dynamic_deformables"]


def test_the_preset_trains_the_rigid_colour_features_at_the_twenty_band_rate(
    preset: NuRecConfig, base: NuRecConfig
) -> None:
    assert _albedo_lr(preset) == pytest.approx(0.0025 / 4)
    assert _albedo_lr(base) == pytest.approx(0.0025)


def test_the_preset_trains_the_classic_mcmc_recipe_it_was_measured_with(
    preset: NuRecConfig, base: NuRecConfig, classic_base: NuRecConfig
) -> None:
    """car2sim_6cam selects the TamingGS MCMC recipe; the preset pins the classic one: strategy mcmc, schedule
    densify_20000_to_35000 (its addition start moved to 4000 below), 2 M Gaussians and 30000 samples per epoch."""
    classic = classic_base.model.strategy
    assert isinstance(classic, MCMCStrategyConfig) and classic.add.max_n_gaussians == 2_000_000
    assert classic.add.start_iteration == 20000 and classic.add.end_iteration == 35_000
    assert classic_base.to_dictconfig()["dataset"]["n_samples_per_epoch"] == 30_000
    strategy = preset.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig) and strategy.name == "mcmc"
    assert strategy.add.max_n_gaussians == 2_000_000
    assert (strategy.add.end_iteration, strategy.relocate.end_iteration) == (35_000, 35_000)
    # the cadence leaves taminggs_450_to_27000 sets to 450, as the classic strategy option sets them
    assert (strategy.add.frequency, strategy.relocate.start_iteration, strategy.relocate.frequency) == (100, 500, 100)
    assert preset.to_dictconfig()["dataset"]["n_samples_per_epoch"] == 30_000
    # The whole strategy is classic_base's apart from the preset's own leaves: the earlier addition start and the
    # warm-up cull. A leaf the pin misses, now or after a change of either recipe, fails here.
    own_leaves: dict = {
        "add": {"start_iteration"},
        "warmup_cull": True,
    }
    assert strategy.model_dump(exclude=own_leaves) == classic.model_dump(exclude=own_leaves)
    assert isinstance(base.model.strategy, TamingGSMCMCStrategyConfig)
    assert base.to_dictconfig()["dataset"]["n_samples_per_epoch"] == 27_000


def test_the_preset_adds_rows_early_and_unfreezes_the_rigid_colour_bands_early(
    preset: NuRecConfig, base: NuRecConfig
) -> None:
    assert isinstance(preset.model.strategy, MCMCStrategyConfig) and preset.model.strategy.add.start_iteration == 4000
    assert preset.model.layers["dynamic_rigids"].to_dictconfig()["fourier_freeze_until_step"] == 2500
    # car2sim_6cam trains the TamingGS MCMC recipe, whose additions start at step 450.
    assert isinstance(base.model.strategy, TamingGSMCMCStrategyConfig)
    assert base.model.strategy.add.start_iteration == 450
    assert base.model.layers["dynamic_rigids"].to_dictconfig()["fourier_freeze_until_step"] == 10000


def _background_optimizers(config: NuRecConfig) -> list:
    return list(config.model.layers["background"].to_dictconfig()["optimizers"])


def test_the_preset_anneals_the_background_density_and_scale_rates_over_the_last_third(
    preset: NuRecConfig, base: NuRecConfig
) -> None:
    optimizers = _background_optimizers(preset)
    assert [list(entry["params"]) for entry in optimizers[1:3]] == [["densities"], ["scales"]]
    for entry in optimizers[1:3]:
        scheduler = entry["scheduler"]
        assert scheduler["name"] == "SequentialLR" and scheduler["interval"] == "step"
        assert list(scheduler["milestones"]) == [20000]
        constant, decay = scheduler["schedulers"]
        assert constant["name"] == "ConstantLR" and constant["args"] == {"factor": 1.0, "total_iters": 20000}
        assert decay["name"] == "ExponentialLR" and decay["args"]["gamma"] == pytest.approx(0.1 ** (1.0 / 10000))
    # positions and the colour group are the base option's
    assert optimizers[0]["params"]["positions"]["args"]["lr"] == pytest.approx(5.06e-5)
    assert optimizers[3]["params"]["features_albedo"]["args"]["lr"] == pytest.approx(0.00025)
    assert optimizers[1]["params"]["densities"]["args"]["lr"] == pytest.approx(0.05)
    for entry in _background_optimizers(base)[1:3]:
        assert entry.get("scheduler") is None


def test_the_preset_doubles_the_opacity_regulariser(
    preset: NuRecConfig, base: NuRecConfig, classic_base: NuRecConfig
) -> None:
    term = preset.to_dictconfig()["loss"]["gaussian_density"]
    classic_term = classic_base.to_dictconfig()["loss"]["gaussian_density"]
    assert term["lambda_"] == pytest.approx(0.01)
    assert classic_term["lambda_"] == pytest.approx(0.005)
    assert base.to_dictconfig()["loss"]["gaussian_density"]["lambda_"] == pytest.approx(0.005)
    # the rest of the term is classic_base's (the road layer weight included)
    assert {key: value for key, value in term.items() if key != "lambda_"} == {
        key: value for key, value in classic_term.items() if key != "lambda_"
    }


def test_car2sim_6cam_is_untouched(base: NuRecConfig) -> None:
    assert base.trainer.training_step_scaling_factor == 1
    strategy = base.model.strategy
    assert isinstance(strategy, TamingGSMCMCStrategyConfig) and not strategy.warmup_cull.enabled
    calib = base.model.calib
    assert calib is not None and calib.optimizer is not None and calib.optimizer.name == "fused_adam"
    background = base.model.layers["background"].to_dictconfig()
    assert background["initialization"]["num_point_cloud_points"] == 850_000


def test_the_preset_masks_tiles_with_the_lidar_overlap_strategy(preset: NuRecConfig) -> None:
    """The preset masks tiles with the lidar overlap strategy, the recipe the lidar tile stamping acts on."""
    tile_mask = preset.model.renderer.active_tile_mask
    assert tile_mask.enabled is True and tile_mask.strategy is ActiveTileMaskStrategy.VALID_CAMERA_LIDAR_OVERLAP


def test_the_preset_turns_on_the_geometry_only_lidar_collect_and_its_render_allows_it(
    preset: NuRecConfig, base: NuRecConfig
) -> None:
    """model.lidar_collect is geometry_only in the preset (full in car2sim_6cam), and the
    preset's lidar render is the one the leaf needs (GaussiansComposite._check_lidar_collect_geometry_only
    refuses the leaf otherwise): gsplat, depth only, and no extra signal of non-zero width behind an enabled
    lidar gate."""
    assert preset.model.lidar_collect is LidarCollectMode.GEOMETRY_ONLY
    assert base.model.lidar_collect is LidarCollectMode.FULL
    renderer = preset.model.renderer
    assert renderer.name in ("3dgut-gsplat", "3dgs-gsplat")
    lidar = renderer.outputs.lidar
    assert lidar.enable_features is False
    for name, layer in preset.model.layers.items():
        particle = layer.to_dictconfig()["particle"]
        if lidar.enable_extended_features:
            assert particle["extra_signal_dim"] == 0, name
        if lidar.enable_sensor_features:
            assert particle["lidar_extra_signal_dim"] == 0, name
    overridden = parse_typed_config(PRESET, [*PLACEHOLDER_ARGS, "model.lidar_collect=full"])
    assert overridden.model.lidar_collect is LidarCollectMode.FULL


def test_the_lidar_collect_leaf_takes_the_value_and_the_name(preset: NuRecConfig, tmp_path: Path) -> None:
    """OmegaConf writes an enum member by its name, so a saved parsed.yaml may hold GEOMETRY_ONLY: the leaf takes the
    name as well as the value (ModelConfig._normalize_lidar_collect), and the dumped preset holds one of the two."""
    for form in ("geometry_only", "GEOMETRY_ONLY"):
        config = parse_typed_config(PRESET, [*PLACEHOLDER_ARGS, f"model.lidar_collect={form}"])
        assert config.model.lidar_collect is LidarCollectMode.GEOMETRY_ONLY, form
    target = tmp_path / "car2sim_15k.parsed.yaml"
    dump_config(str(target), preset)
    assert OmegaConf.load(target).model.lidar_collect in ("geometry_only", "GEOMETRY_ONLY")


def test_the_resolved_configs_are_written_for_review(
    preset: NuRecConfig, base: NuRecConfig, classic_base: NuRecConfig
) -> None:
    outputs = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if outputs is None:
        pytest.skip("not run under Bazel: no undeclared outputs directory")
    for name, config in (("car2sim_15k", preset), ("car2sim_6cam", base), ("car2sim_6cam_classic", classic_base)):
        target = Path(outputs) / f"{name}.parsed.yaml"
        dump_config(str(target), config)
        assert target.stat().st_size > 0


def _ppisp(config: NuRecConfig) -> PPISPPostProcessingConfig:
    post_processing = config.model.post_processing
    assert post_processing is not None
    ppisp = post_processing["b"]
    assert isinstance(ppisp, PPISPPostProcessingConfig)
    return ppisp


def test_the_preset_doubles_the_ppisp_rate_and_filters_the_per_frame_parameters_late(
    preset: NuRecConfig, base: NuRecConfig, classic_base: NuRecConfig
) -> None:
    ppisp = _ppisp(preset)
    assert ppisp.ppisp_lr == pytest.approx(0.004)
    tf = ppisp.temporal_filter
    assert tf is not None
    assert (tf.steps_before_end, tf.window, tf.kind, tf.apply_to) == ([2000, 0], 5, "median", "both")
    # the rest of the PPISP block is classic_base's (and car2sim_6cam's: the strategy pin does not reach it)
    classic = _ppisp(classic_base)
    assert ppisp.model_dump(exclude={"ppisp_lr", "temporal_filter"}) == classic.model_dump(
        exclude={"ppisp_lr", "temporal_filter"}
    )
    assert classic.ppisp_lr == pytest.approx(0.002) and classic.temporal_filter is None
    assert classic.model_dump() == _ppisp(base).model_dump()


def test_the_preset_doubles_the_background_scale_rate_and_keeps_its_late_anneal(
    preset: NuRecConfig, classic_base: NuRecConfig
) -> None:
    optimizers = _background_optimizers(preset)
    assert list(optimizers[2]["params"]) == ["scales"]
    assert optimizers[2]["params"]["scales"]["args"]["lr"] == pytest.approx(0.01)
    assert optimizers[2]["scheduler"]["name"] == "SequentialLR"
    base_optimizers = _background_optimizers(classic_base)
    assert base_optimizers[2]["params"]["scales"]["args"]["lr"] == pytest.approx(0.005)
    # every other group is the base's (the density and scale schedulers aside, asserted above)
    assert optimizers[0] == base_optimizers[0] and optimizers[3] == base_optimizers[3]
    assert optimizers[1]["params"] == base_optimizers[1]["params"]


def _layer_optimizers(config: NuRecConfig, layer: str) -> list:
    return list(config.model.layers[layer].to_dictconfig()["optimizers"])


def test_the_preset_anneals_the_rigid_appearance_rates_over_the_last_third(
    preset: NuRecConfig, classic_base: NuRecConfig
) -> None:
    optimizers = _layer_optimizers(preset, "dynamic_rigids")
    base_optimizers = _layer_optimizers(classic_base, "dynamic_rigids")
    assert len(optimizers) == 2 and list(optimizers[0]["params"]) == ["positions"]
    appearance = optimizers[1]
    assert set(appearance["params"]) == {
        "densities",
        "features_albedo",
        "features_specular",
        "rotations",
        "scales",
        "extra_signal",
        "camera_extra_signal",
        "lidar_extra_signal",
    }
    scheduler = appearance["scheduler"]
    assert scheduler["name"] == "SequentialLR" and scheduler["interval"] == "step"
    assert list(scheduler["milestones"]) == [20000]  # global step: raw step 10000
    constant, decay = scheduler["schedulers"]
    assert constant["name"] == "ConstantLR" and constant["args"] == {"factor": 1.0, "total_iters": 20000}
    assert decay["name"] == "ExponentialLR" and decay["args"]["gamma"] == pytest.approx(0.1 ** (1.0 / 10000))
    # the position group and every rate but the albedo one are position_lr_4e-5's, car2sim_6cam's option (whose albedo
    # rate is 4x the 20-band option's)
    assert optimizers[0] == base_optimizers[0]
    assert base_optimizers[1].get("scheduler") is None
    rates = {name: entry["args"]["lr"] for name, entry in appearance["params"].items()}
    base_rates = {name: entry["args"]["lr"] for name, entry in base_optimizers[1]["params"].items()}
    assert rates == {**base_rates, "features_albedo": pytest.approx(0.0025 / 4)}


def test_the_preset_doubles_the_deformable_scale_rate(preset: NuRecConfig, classic_base: NuRecConfig) -> None:
    optimizers = _layer_optimizers(preset, "dynamic_deformables")
    base_optimizers = _layer_optimizers(classic_base, "dynamic_deformables")
    assert [list(entry["params"]) for entry in optimizers][:3] == [["positions"], ["densities"], ["scales"]]
    assert optimizers[2]["params"]["scales"]["args"]["lr"] == pytest.approx(0.01)
    assert base_optimizers[2]["params"]["scales"]["args"]["lr"] == pytest.approx(0.005)
    # everything else is the layer's default list, as car2sim_6cam resolves it
    assert len(optimizers) == len(base_optimizers)
    for index, (entry, base_entry) in enumerate(zip(optimizers, base_optimizers)):
        if index != 2:
            assert entry == base_entry
    assert {key: value for key, value in optimizers[2].items() if key != "params"} == {
        key: value for key, value in base_optimizers[2].items() if key != "params"
    }


def test_the_preset_keeps_the_allocator_cache_clear_after_every_event(preset: NuRecConfig, base: NuRecConfig) -> None:
    """The research recipe kept the allocator cache across events (2 to 4 s per run); the preset keeps the default."""
    assert isinstance(preset.model.strategy, MCMCStrategyConfig)
    assert isinstance(base.model.strategy, BaseMCMCStrategyConfig)
    assert preset.model.strategy.enforce_empty_cache_after_parameter_update is True
    assert base.model.strategy.enforce_empty_cache_after_parameter_update is True


def test_the_preset_calibration_is_the_pose_lm_option(preset: NuRecConfig) -> None:
    """The preset's resolved calibration is the free_pose_lm option's, with nothing added by the preset's body."""
    calib = preset.model.calib
    assert calib is not None and isinstance(calib.optimizer, PoseLMOptimizerConfig)
    option = parse_typed_config(BASE, PLACEHOLDER_ARGS + ["model/calib=free_pose_lm"]).model.calib
    assert option is not None and isinstance(option.optimizer, PoseLMOptimizerConfig)
    assert calib.model_dump() == option.model_dump()


def test_the_preset_composes_with_adam_calibration() -> None:
    """Swapping the calibration group back to Adam (model/calib=free_pose, for a run on more than one process, which
    the pose-LM step refuses) composes without Hydra deletions: no pose-LM argument stays behind."""
    calib = parse_typed_config(PRESET, PLACEHOLDER_ARGS + ["model/calib=free_pose"]).model.calib
    assert calib is not None and isinstance(calib.optimizer, OptimizerConfig)
    assert calib.optimizer.name == "fused_adam"
    assert set(calib.optimizer.args) == {"lr", "eps", "betas", "weight_decay"}


def test_the_preset_tracks_the_culled_and_gated_layers_only(preset: NuRecConfig, base: NuRecConfig) -> None:
    tracker = preset.to_dictconfig()["system"]["convergence_tracker"]
    assert list(tracker["layers"]) == ["background", "dynamic_rigids", "dynamic_deformables"]
    off = base.to_dictconfig()["system"]["convergence_tracker"]
    assert off["layers"] is None and off["enabled"] is False


def test_a_multi_process_training_run_of_the_preset_is_refused_at_parse_time() -> None:
    """The warm-up cull, the convergence tracker and the pose-LM step each read one rank's render or ray stash, so a
    training run of the preset with two processes is refused when the config is parsed, with the three leaves named;
    validation on two processes is not (nothing culls, folds or steps poses there). trainer.world_size counts the
    processes of every node, which the parse-time and run-time checks both read: TrainerConfig refuses a world size
    that is not num_nodes x device_count, so one process on two nodes never reaches them."""
    with pytest.raises(ValueError, match="run in one process only") as refusal:
        parse_typed_config(PRESET, PLACEHOLDER_ARGS + ["trainer.world_size=2"])
    message = str(refusal.value)
    for leaf in (
        "model.strategy.warmup_cull.enabled=true",
        "system.convergence_tracker.enabled=true",
        "model.calib.optimizer.name=pose_lm",
    ):
        assert leaf in message
    assert "trainer.world_size=1" in message and "car2sim_6cam" in message
    with pytest.raises(ValueError, match=r"not equal to the product of 'trainer.num_nodes' \(2\)"):
        parse_typed_config(PRESET, PLACEHOLDER_ARGS + ["trainer.num_nodes=2"])
    validation = parse_typed_config(PRESET, PLACEHOLDER_ARGS + ["trainer.world_size=2", "mode=val"])
    assert validation.mode == "val" and validation.trainer.world_size == 2
    assert parse_typed_config(BASE, PLACEHOLDER_ARGS + ["trainer.world_size=2"]).trainer.world_size == 2


def test_the_tracker_on_a_strategy_other_than_classic_mcmc_is_refused_at_parse_time() -> None:
    """The convergence tracker follows the classic MCMC strategy's rows only: on car2sim_6cam's TamingGS strategy a
    training run is refused when the config is parsed, naming both leaves, instead of at train start after the data and
    the model are loaded; validation of such a config is not refused (only training builds the tracker)."""
    tracker_on = ["+system.convergence_tracker.enabled=true"]
    with pytest.raises(ValueError, match="follows the classic MCMC strategy") as refusal:
        parse_typed_config(BASE, PLACEHOLDER_ARGS + tracker_on)
    message = str(refusal.value)
    for leaf in ("system.convergence_tracker.enabled=false", "model.strategy.name=mcmc", "'taminggs_mcmc'"):
        assert leaf in message, leaf
    validation = parse_typed_config(BASE, PLACEHOLDER_ARGS + tracker_on + ["mode=val"])
    assert validation.system.convergence_tracker.enabled and validation.mode == "val"


@pytest.mark.parametrize(
    ("leaves", "message"),
    [
        (["system.convergence_tracker.enabled=false"], "system.convergence_tracker.enabled is false"),
        (
            [
                "system.convergence_tracker.layers=[dynamic_rigids,dynamic_deformables]",
                "system.convergence_tracker.donor_layers=[dynamic_rigids,dynamic_deformables]",
            ],
            r"culls \['background'\], which system.convergence_tracker.layers .* leaves untracked",
        ),
    ],
    ids=["tracker_off", "culled_layer_untracked"],
)
def test_a_training_cull_without_its_tracker_is_refused_at_parse_time(leaves: list[str], message: str) -> None:
    """The cull ranks rows by the tracker's contribution average: a training run of the preset with the tracker off,
    or with a culled layer the tracker leaves out, is refused when the config is parsed, before the data is loaded and
    the 5 M-point background is built. Validation of the same config is not refused (nothing culls there)."""
    with pytest.raises(ValueError, match=message) as refusal:
        parse_typed_config(PRESET, PLACEHOLDER_ARGS + leaves)
    if leaves == ["system.convergence_tracker.enabled=false"]:
        assert "model.strategy.warmup_cull.enabled=false" in str(refusal.value)
    validation = parse_typed_config(PRESET, PLACEHOLDER_ARGS + leaves + ["mode=val"])
    strategy = validation.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig) and strategy.warmup_cull.enabled and validation.mode == "val"


def test_car2sim_lidar_trains_car2sim_6cam_s_taminggs_strategy(base: NuRecConfig) -> None:
    """car2sim_lidar composes the car2sim alias, which resolves to car2sim_6cam, so it trains car2sim_6cam's TamingGS
    MCMC recipe, strategy and samples per epoch alike, and none of the 15k recipe."""
    lidar = parse_typed_config(LIDAR, PLACEHOLDER_ARGS)
    assert isinstance(lidar.model.strategy, TamingGSMCMCStrategyConfig)
    assert lidar.model.strategy.model_dump() == base.model.strategy.model_dump()
    assert lidar.to_dictconfig()["dataset"]["n_samples_per_epoch"] == 27_000
    assert lidar.trainer.training_step_scaling_factor == 1 and not lidar.model.strategy.warmup_cull.enabled


# --- the preset's choices are option groups, so a derived config can swap or drop each one ---

# The preset as it was written before its choices moved into option groups: car2sim_6cam with the option groups that
# existed then and the preset's own leaves set in the body. The option groups must resolve to exactly this config.
LEAVES_FORM = """# @package _global_
defaults:
  - /apps/prod/Hyperion-8.1/car2sim_6cam
  - /apps/prod/Hyperion-8.1/options/dynamic_deformables_optimizer: scale_lr_1e-2
  - override /apps/prod/Hyperion-8.1/options/strategy: mcmc
  - override /apps/prod/Hyperion-8.1/options/mcmc_schedule: densify_20000_to_35000
  - override /apps/prod/Hyperion-8.1/options/mcmc_max_gaussians: "2000000"
  - override /apps/prod/Hyperion-8.1/options/samples_per_epoch: "30000"
  - override /apps/prod/Hyperion-8.1/options/dynamic_rigids_optimizer: \
position_lr_4e-5_albedo_div4_late_appearance_anneal
  - override /apps/prod/Hyperion-8.1/options/dynamic_rigids_fourier_freeze: "2500"
  - override /apps/prod/Hyperion-8.1/options/background_optimizer: \
instant_nurec_position_lr_5.06e-5_albedo_lr_2.5e-4_late_density_scale_anneal_scale_lr_1e-2
  - override /model/calib: free_pose_lm
  - _self_

trainer:
  training_step_scaling_factor: 2

model:
  lidar_collect: geometry_only
  layers:
    background:
      initialization:
        num_point_cloud_points: 5_000_000
  post_processing:
    b:
      ppisp_lr: 0.004
      temporal_filter:
        steps_before_end: [2000, 0]
        window: 5
        kind: median
  strategy:
    add:
      start_iteration: 4000
    warmup_cull:
      enabled: true
      layers: [background]
      cull_step: 3564
      keep_n: 1_200_000

loss:
  gaussian_density:
    lambda_: 0.01

system:
  convergence_tracker:
    enabled: true
    contribution_low_quantile: 0.9
    donor_min_pool_share: 0.08
    donor_from_step: 2500
    donor_exclude_rules:
      - low_contribution: true
    donor_layers: [background, dynamic_rigids, dynamic_deformables]
    layers: [background, dynamic_rigids, dynamic_deformables]
"""


def _write_config(directory: Path, name: str, text: str) -> str:
    path = directory / name
    path.write_text(text)
    return str(path)


def _derived(directory: Path, *entries: str) -> NuRecConfig:
    """A config deriving from the preset with the given defaults-list entries after it."""
    text = "# @package _global_\ndefaults:\n  - /apps/prod/Hyperion-8.1/car2sim_15k\n"
    text += "".join(f"  - {entry}\n" for entry in entries) + "  - _self_\n"
    return parse_typed_config(_write_config(directory, "derived.yaml", text), PLACEHOLDER_ARGS)


def test_the_option_groups_resolve_to_the_preset_s_former_body_leaves(preset: NuRecConfig, tmp_path: Path) -> None:
    """Moving the preset's choices into option groups changed no resolved leaf: the whole config equals the preset
    written with its choices as body leaves (the name of the config file aside)."""
    leaves_form = parse_typed_config(_write_config(tmp_path, "leaves_form.yaml", LEAVES_FORM), PLACEHOLDER_ARGS)
    assert leaves_form.train_config_name != preset.train_config_name
    name = {"train_config_name"}
    assert preset.model_dump(exclude=name) == leaves_form.model_dump(exclude=name)


def test_the_preset_s_body_sets_nothing() -> None:
    """Every choice of the preset is an option group in its defaults list, so a derived config's group override is
    never overridden by the preset's body (Hydra merges a config's body after its defaults)."""
    text = (__reporoot__ / f"{PRESET}.yaml").read_text()
    lines = text[text.index("defaults:\n") :].splitlines()
    body = [line for line in lines[1:] if line.strip() and not line.startswith((" ", "#"))]
    assert body == [], body


def test_a_derived_config_swaps_the_background_start(tmp_path: Path) -> None:
    derived = _derived(tmp_path, 'override /apps/prod/Hyperion-8.1/options/background_init_points: "2000000"')
    initialization = derived.model.layers["background"].to_dictconfig()["initialization"]
    assert initialization["num_point_cloud_points"] == 2_000_000
    strategy = derived.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig) and strategy.warmup_cull.enabled


@pytest.mark.parametrize(
    "schedule, add_start, add_frequency, add_end",
    [("densify_20000_to_35000", 20_000, 100, 35_000), ("taminggs_450_to_27000", 450, 450, 27_000)],
)
def test_a_derived_config_swaps_the_mcmc_schedule_whole(
    tmp_path: Path, schedule: str, add_start: int, add_frequency: int, add_end: int
) -> None:
    """The schedule option's addition start is honoured, not the preset's 4000 on top of the other option's leaves."""
    derived = _derived(tmp_path, f"override /apps/prod/Hyperion-8.1/options/mcmc_schedule: {schedule}")
    strategy = derived.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig)
    assert (strategy.add.start_iteration, strategy.add.frequency, strategy.add.end_iteration) == (
        add_start,
        add_frequency,
        add_end,
    )


def _background_start(config: NuRecConfig) -> tuple[int, int]:
    """The background's point-cloud start and its whole start (with the near and far points)."""
    initialization = config.model.layers["background"].to_dictconfig()["initialization"]
    keys = ("num_point_cloud_points", "num_near_points", "num_far_points")
    return initialization["num_point_cloud_points"], sum(initialization[key] for key in keys)


def test_a_derived_config_drops_the_cull_and_the_tracker(tmp_path: Path) -> None:
    """The off-recipe remedy as option groups: no cull, no tracker, and the 850 k background start, which (with the
    near and far points) sits below the shared pool's cap, so the additions still add rows."""
    derived = _derived(
        tmp_path,
        "override /apps/prod/Hyperion-8.1/options/warmup_cull: null",
        "override /apps/prod/Hyperion-8.1/options/convergence_tracker: null",
        'override /apps/prod/Hyperion-8.1/options/background_init_points: "850000"',
    )
    strategy = derived.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig) and not strategy.warmup_cull.enabled
    assert not derived.system.convergence_tracker.enabled
    assert strategy.add.start_iteration == 4000
    points, start = _background_start(derived)
    assert points == 850_000 and start < strategy.add.max_n_gaussians


def test_the_off_recipe_remedy_is_a_command_line_of_leaves(preset: NuRecConfig) -> None:
    """Every leaf the off-recipe remedy names (the refusals of a multi-process, TamingGS or distilled run print it) is
    a command-line override of the preset, which cannot swap an option group; together they give no cull, no tracker
    and a background start below the pool's cap. The preset alone starts above it, which the cull shrinks."""
    leaves = re.findall(r"([\w.]+=\w+) \(", OFF_RECIPE_CULL_LEAVES)
    assert [leaf.split("=")[0].rsplit(".", 1)[-1] for leaf in leaves] == [
        "enabled",
        "enabled",
        "num_point_cloud_points",
    ]
    off_recipe = parse_typed_config(PRESET, [*PLACEHOLDER_ARGS, *leaves])
    strategy = off_recipe.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig) and not strategy.warmup_cull.enabled
    assert not off_recipe.system.convergence_tracker.enabled
    assert _background_start(off_recipe)[1] < strategy.add.max_n_gaussians
    assert _background_start(preset)[1] > strategy.add.max_n_gaussians


def test_a_command_line_leaf_override_reaches_a_group_s_leaf() -> None:
    """A command line cannot name a Hyperion-8.1 option group (Hydra's override grammar refuses the dotted directory
    name, on every preset, as on main), so a run changes one of the preset's choices by its leaf; a derived config
    swaps the group (the tests above)."""
    with pytest.raises(Exception, match="mismatched input 'Hyperion-8.1'"):
        parse_typed_config(PRESET, [*PLACEHOLDER_ARGS, "apps/prod/Hyperion-8.1/options/background_init_points=2000000"])
    overridden = parse_typed_config(
        PRESET, [*PLACEHOLDER_ARGS, "model.layers.background.initialization.num_point_cloud_points=2000000"]
    )
    initialization = overridden.model.layers["background"].to_dictconfig()["initialization"]
    assert initialization["num_point_cloud_points"] == 2_000_000
