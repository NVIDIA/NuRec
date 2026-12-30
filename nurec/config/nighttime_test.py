# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omegaconf import OmegaConf

from nurec.config import nighttime
from nurec.config.parse import dump_config, parse_typed_config, parse_untyped_config
from nurec.repo_root import __reporoot__
from nurec.utils.solar_daytime import Daytime


def metadata(hour: int) -> dict:
    timestamp = int(datetime.fromisoformat(f"2025-04-22T{hour:02}:00:00+00:00").timestamp() * 1_000_000)
    return {
        "nv-utc-start-timestamp-us": timestamp,
        "nv-utc-end-timestamp-us": timestamp + 20_000_000,
        "nv-gps-coordinates": [
            {"sequence_timestamp_us": 0, "latitude_deg": 37.33757, "longitude_deg": -121.88758},
            {"sequence_timestamp_us": 20_000_000, "latitude_deg": 37.33758, "longitude_deg": -121.88759},
        ],
    }


@pytest.fixture
def ncore(monkeypatch):
    loader = SimpleNamespace(
        generic_meta_data=metadata(8), sequence_timestamp_interval_us=SimpleNamespace(start=0, stop=20_000_001)
    )
    resolved = SimpleNamespace(
        metadata=SimpleNamespace(sequence_id="clip", time_range_start_us=0, time_range_end_us=20_000_001),
        create_sequence_loader=Mock(return_value=loader),
    )
    resolve = Mock(return_value=resolved)
    monkeypatch.setattr(nighttime, "resolve_dataset", resolve)
    return loader, resolve


@pytest.fixture
def base_config(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(
        "defaults:\n  - _self_\n  - /nighttime: null\n"
        "mode: train\nresume: null\n"
        "dataset: {name: ncore, path: clip.json}\n"
        "trainer: {training_step_scaling_factor: 1.0, batch_size_scaling_factor: 1.0}\n"
        "derived_steps: ${trainer.training_step_scaling_factor}\n"
    )
    return str(path)


@pytest.mark.parametrize("hour,expected", [(8, 1.25), (16, 1.0)])
def test_night_overlay_and_day_baseline(base_config, ncore, hour, expected):
    loader, resolve = ncore
    loader.generic_meta_data = metadata(hour)
    overrides = nighttime.select_nighttime_overrides(base_config, [], "mock_car2sim")
    config = parse_untyped_config(base_config, overrides)
    assert config.trainer.training_step_scaling_factor == expected
    assert config.derived_steps == expected
    assert config.trainer.batch_size_scaling_factor == (0.75 if hour == 8 else 1.0)
    assert str(resolve.call_args.args[0].metadata_path) == "clip.json"


def test_cli_precedence_and_saved_config_replay(base_config, ncore, tmp_path):
    overrides = nighttime.select_nighttime_overrides(
        base_config, ["trainer.training_step_scaling_factor=2.0"], "mock_car2sim"
    )
    config = parse_untyped_config(base_config, overrides)
    assert config.trainer.training_step_scaling_factor == config.derived_steps == 2.0
    assert config.trainer.batch_size_scaling_factor == 0.75
    parsed = tmp_path / "parsed.yaml"
    OmegaConf.save(config, parsed)
    ncore[1].reset_mock()
    assert parse_untyped_config(str(parsed), []) == config
    ncore[1].assert_not_called()


@pytest.mark.parametrize("overrides", [["mode=val"], ["mode=test"], ["resume=checkpoint.ckpt"]])
def test_resume_and_evaluation_do_not_reselect(base_config, ncore, overrides):
    overrides = nighttime.select_nighttime_overrides(base_config, overrides, "mock_car2sim")
    config = parse_untyped_config(base_config, overrides)
    assert config.trainer.training_step_scaling_factor == 1.0
    ncore[1].assert_not_called()


def test_selection_is_opt_in(base_config, ncore):
    overrides = nighttime.select_nighttime_overrides(base_config, [], None)
    config = parse_untyped_config(base_config, overrides)
    assert config.trainer.training_step_scaling_factor == 1.0
    ncore[1].assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {**metadata(8), "nv-utc-start-timestamp-us": True},
        {**metadata(8), "nv-utc-end-timestamp-us": 0},
        {**metadata(8), "nv-gps-coordinates": []},
        {**metadata(8), "nv-gps-coordinates": [{"latitude_deg": 91, "longitude_deg": 0}]},
    ],
)
def test_missing_or_invalid_metadata_keeps_base(base_config, ncore, caplog, invalid):
    ncore[0].generic_meta_data = invalid
    overrides = nighttime.select_nighttime_overrides(base_config, [], "mock_car2sim")
    config = parse_untyped_config(base_config, overrides)
    assert config.trainer.training_step_scaling_factor == 1.0
    assert "keeping base config" in caplog.text


def test_dateline_location_uses_shorter_arc():
    data = metadata(0)
    data["nv-gps-coordinates"] = [
        {"latitude_deg": 0, "longitude_deg": 179.9},
        {"latitude_deg": 0, "longitude_deg": -179.9},
    ]
    assert nighttime.classify_metadata(data) == Daytime.DAYTIME


@pytest.mark.parametrize(
    "hour,hours,seek,duration,full_night,selected_night",
    [
        (12, 6, 0, 20, False, True),  # Before sunrise in an otherwise daytime archive.
        (12, 2, 5400, 20, True, False),  # After sunrise in an otherwise nighttime archive.
        (0, 4, 10800, 20, False, True),  # After sunset.
        (0, 8, 3600, 20, True, False),  # Before sunset.
    ],
)
def test_night_selection_uses_training_window(
    base_config, ncore, hour, hours, seek, duration, full_night, selected_night
):
    loader, resolve = ncore
    loader.generic_meta_data = metadata(hour)
    length = hours * 3600 * 1_000_000
    loader.generic_meta_data["nv-utc-end-timestamp-us"] = loader.generic_meta_data["nv-utc-start-timestamp-us"] + length
    loader.generic_meta_data["nv-gps-coordinates"][-1]["sequence_timestamp_us"] = length
    loader.sequence_timestamp_interval_us.stop = length + 1
    resolve.return_value.metadata.time_range_end_us = length + 1
    assert (nighttime.classify_metadata(loader.generic_meta_data) == Daytime.NIGHTTIME) is full_night
    overrides = nighttime.select_nighttime_overrides(
        base_config, [f"+dataset.seek_offset_sec={seek}", f"+dataset.duration_sec={duration}"], "mock_car2sim"
    )
    assert ("nighttime=mock_car2sim" in overrides) is selected_night


@pytest.mark.parametrize(
    "seek,duration,manifest_start,expected_start,expected_end",
    [
        (5, 10, 0, 5_000_000, 14_999_999),
        (5, None, 0, 5_000_000, 20_000_000),
        (5, 0, 0, 5_000_000, 20_000_000),
        (5, 100, 0, 5_000_000, 20_000_000),
        (-5, 10, 0, 0, 4_999_999),
        (None, None, 5_000_000, 5_000_000, 20_000_000),
    ],
)
def test_training_window_utc_and_gps(
    base_config, ncore, monkeypatch, seek, duration, manifest_start, expected_start, expected_end
):
    loader, resolve = ncore
    # A nonzero recording clock, with GPS samples one second outside the pose bounds.
    origin = 4_000_000_000
    loader.sequence_timestamp_interval_us = SimpleNamespace(start=origin, stop=origin + 20_000_001)
    resolve.return_value.metadata.time_range_start_us = origin + manifest_start
    resolve.return_value.metadata.time_range_end_us = origin + 20_000_001
    loader.generic_meta_data["nv-gps-coordinates"] = [
        {"sequence_timestamp_us": origin - 1_000_000, "latitude_deg": 10, "longitude_deg": 179},
        {"sequence_timestamp_us": origin + 21_000_000, "latitude_deg": 12, "longitude_deg": -179},
    ]
    classify = Mock(return_value=Daytime.NIGHTTIME)
    monkeypatch.setattr(nighttime, "classify_clip", classify)
    config = parse_untyped_config(base_config, ["+dataset.seek_offset_sec=null", "+dataset.duration_sec=null"])
    config.dataset.seek_offset_sec = seek
    config.dataset.duration_sec = duration
    assert nighttime.use_nighttime_config(config)
    start, end, lat, lon = classify.call_args.args
    utc_start = datetime(2025, 4, 22, 8, tzinfo=timezone.utc)
    assert start == utc_start + timedelta(microseconds=expected_start)
    assert end == utc_start + timedelta(microseconds=expected_end)
    fraction = ((expected_start + expected_end) / 2 + 1_000_000) / 22_000_000
    assert lat == pytest.approx(10 + 2 * fraction)
    assert lon == pytest.approx((179 + 2 * fraction + 180) % 360 - 180)


@pytest.mark.parametrize("seek,duration", [(30, None), (-30, 1), (0, -1), (float("nan"), 10)])
def test_invalid_training_window_keeps_base(base_config, ncore, caplog, seek, duration):
    config = parse_untyped_config(base_config, ["+dataset.seek_offset_sec=null", "+dataset.duration_sec=null"])
    config.dataset.seek_offset_sec = seek
    config.dataset.duration_sec = duration
    assert not nighttime.use_nighttime_config(config)
    assert "keeping base config" in caplog.text


def test_cropped_window_requires_gps_timestamps_but_full_archive_does_not(base_config, ncore, caplog):
    for position in ncore[0].generic_meta_data["nv-gps-coordinates"]:
        del position["sequence_timestamp_us"]
    config = parse_untyped_config(base_config, ["+dataset.duration_sec=null"])
    assert nighttime.use_nighttime_config(config)
    config.dataset.duration_sec = 5
    assert not nighttime.use_nighttime_config(config)
    assert "keeping base config" in caplog.text


@pytest.mark.parametrize("preset", ["car2sim", "car2sim_lidarfree"])
@pytest.mark.parametrize("path_kind", ["registry", "repo_relative", "absolute"])
def test_mock_overlay_validates_with_production_presets(ncore, tmp_path, preset, path_kind):
    config_name = f"apps/prod/Hyperion-8.1/{preset}.yaml"
    if path_kind == "repo_relative":
        config_name = f"configs/{config_name}"
    elif path_kind == "absolute":
        config_name = str(__reporoot__ / "configs" / config_name)
    overrides = nighttime.select_nighttime_overrides(
        config_name,
        ["dataset.path=/does/not/matter", f"out_dir={tmp_path}", "mode=train"],
        "mock_car2sim",
    )
    config = parse_typed_config(config_name, overrides)
    assert config.trainer.training_step_scaling_factor == 1.25
    assert config.trainer.batch_size_scaling_factor == 0.75


def test_explicit_group_selection_uses_normal_parser(base_config, ncore):
    config = parse_untyped_config(base_config, ["nighttime=mock_car2sim"])
    assert config.trainer.training_step_scaling_factor == config.derived_steps == 1.25
    ncore[1].assert_not_called()


def test_explicit_group_override_takes_precedence(base_config, ncore):
    args = ["~nighttime"]
    overrides = nighttime.select_nighttime_overrides(base_config, args, "mock_car2sim")
    config = parse_untyped_config(base_config, overrides)
    assert config.trainer.training_step_scaling_factor == config.derived_steps == 1.0
    assert args == ["~nighttime"]
    ncore[1].assert_not_called()


@pytest.mark.parametrize("selection", ["day", "missing", "disabled"])
def test_legacy_yaml_without_nighttime_group(base_config, ncore, selection):
    """Old configs retain their recipe while nighttime selection is inactive."""
    path = Path(base_config)
    path.write_text(path.read_text().replace("  - /nighttime: null\n", ""))
    ncore[0].generic_meta_data = {} if selection == "missing" else metadata(16 if selection == "day" else 8)
    args = ["trainer.training_step_scaling_factor=2.0"]
    expected = parse_untyped_config(base_config, args)
    overrides = nighttime.select_nighttime_overrides(
        base_config, args, None if selection == "disabled" else "mock_car2sim"
    )
    actual = parse_untyped_config(base_config, overrides)
    assert overrides == args
    assert actual == expected
    if selection == "disabled":
        ncore[1].assert_not_called()


@pytest.mark.parametrize("mode,resume", [("train", "checkpoint.ckpt"), ("val", None), ("test", None)])
def test_saved_legacy_yaml_does_not_reselect(base_config, ncore, tmp_path, mode, resume):
    saved = tmp_path / "old_parsed.yaml"
    config = parse_untyped_config(base_config, [])
    config.mode, config.resume = mode, resume
    OmegaConf.save(config, saved)
    args = nighttime.select_nighttime_overrides(str(saved), [], "mock_car2sim")
    assert args == []
    assert parse_untyped_config(str(saved), args) == config
    ncore[1].assert_not_called()


@pytest.mark.parametrize("group", ["nighttime=mock_car2sim", "+nighttime@_global_=mock_car2sim", "~nighttime"])
def test_explicit_nighttime_group_skips_automatic_selection(base_config, ncore, group):
    args = [group]
    assert nighttime.select_nighttime_overrides(base_config, args, "mock_car2sim") == args
    assert parse_untyped_config(base_config, args).trainer.training_step_scaling_factor == (
        1.0 if group.startswith("~") else 1.25
    )
    ncore[1].assert_not_called()


def test_disabled_selection_does_not_parse_config(monkeypatch):
    parse = Mock(side_effect=AssertionError("Disabled night routing must not inspect the old config"))
    monkeypatch.setattr(nighttime, "parse_untyped_config", parse)
    args = ["mode=train"]
    assert nighttime.select_nighttime_overrides("old-config.yaml", args, None) == args
    parse.assert_not_called()


@pytest.mark.parametrize(
    "preset", ["car2sim", "car2sim_6cam", "car2sim_lidarfree", "car2sim_lidarfree_rwd", "car2sim_lidarfree_ssr"]
)
@pytest.mark.parametrize("selection", ["night", "day", "missing", "disabled"])
def test_night_capacity_preserves_production_recipe(ncore, tmp_path, preset, selection):
    ncore[0].generic_meta_data = {} if selection == "missing" else metadata(16 if selection == "day" else 8)
    config_name = f"apps/prod/Hyperion-8.1/{preset}.yaml"
    args = [
        "dataset.path=/does/not/matter",
        f"out_dir={tmp_path}",
        "mode=train",
        "++logger.run_id=night-capacity-test",
    ]
    base = parse_typed_config(config_name, args)
    overrides = nighttime.select_nighttime_overrides(
        config_name, args, None if selection == "disabled" else "car2sim_night"
    )
    actual = parse_typed_config(config_name, overrides)
    expected = OmegaConf.to_container(base.to_dictconfig(), resolve=True, enum_to_str=True)
    if selection == "night":
        for layer, dimension in (("background", 20), ("road", 3), ("dynamic_rigids", 20)):
            expected["model"]["layers"][layer]["fourier_features_dim"] = dimension
    else:
        assert overrides == args
    # Also protects LiDAR-free initialization, specialized light layers, optimizer
    # schedules, cameras, losses and training budgets from accidental replacement.
    assert OmegaConf.to_container(actual.to_dictconfig(), resolve=True, enum_to_str=True) == expected


def test_night_capacity_cli_precedence_and_saved_replay(ncore, tmp_path):
    config_name = "apps/prod/Hyperion-8.1/car2sim.yaml"
    args = [
        "dataset.path=/does/not/matter",
        f"out_dir={tmp_path}",
        "mode=train",
        "model.layers.background.fourier_features_dim=33",
    ]
    overrides = nighttime.select_nighttime_overrides(config_name, args, "car2sim_night")
    config = parse_typed_config(config_name, overrides)
    assert [config.model.layers[layer].fourier_features_dim for layer in ("background", "road", "dynamic_rigids")] == [
        33,
        3,
        20,
    ]
    saved = tmp_path / "parsed.yaml"
    OmegaConf.save(config.to_dictconfig(), saved, resolve=True)
    ncore[1].reset_mock()
    replay = parse_typed_config(str(saved), [])
    assert replay.model.layers == config.model.layers
    ncore[1].assert_not_called()


@pytest.mark.parametrize("selection", ["night", "historical", "day", "missing"])
def test_auto_resume_original_command_preserves_saved_capacity(ncore, tmp_path, selection):
    config_name = "apps/prod/Hyperion-8.1/car2sim.yaml"
    ncore[0].generic_meta_data = {} if selection == "missing" else metadata(16 if selection == "day" else 8)
    args = ["dataset.path=/mocked", f"out_dir={tmp_path}", "mode=train", "resume=auto", "++logger.run_id=resume-night"]
    fresh = parse_typed_config(config_name, nighttime.select_nighttime_overrides(config_name, args, "car2sim_night"))
    if selection == "historical":
        # The checkpoint may have been created before the current preset changed.
        fresh.model.layers["background"].fourier_features_dim = 17
        fresh.model.layers["road"].fourier_features_dim = 9
    saved = Path(fresh.config_dir) / "parsed.yaml"
    saved.parent.mkdir(parents=True)
    dump_config(str(saved), fresh)
    checkpoint = Path(fresh.ckpt_dir) / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    ncore[1].reset_mock()
    ncore[1].side_effect = AssertionError("Resume must use saved settings without rereading metadata")

    resumed = parse_typed_config(config_name, nighttime.select_nighttime_overrides(config_name, args, "car2sim_night"))
    assert resumed.resume == str(checkpoint)
    assert resumed.model.layers == fresh.model.layers
    ncore[1].assert_not_called()

    # Explicit CLI values retain precedence, as they do during fresh training.
    changed_args = [*args, "model.layers.background.fourier_features_dim=33"]
    changed = parse_typed_config(
        config_name, nighttime.select_nighttime_overrides(config_name, changed_args, "car2sim_night")
    )
    assert changed.model.layers["background"].fourier_features_dim == 33
    assert changed.model.layers["road"] == fresh.model.layers["road"]

    # Saved-config replay also works after a checkpoint is moved on its own.
    detached = tmp_path / "detached"
    detached.mkdir()
    checkpoint.rename(detached / "last.ckpt")
    replay_args = ["resume=auto", f"ckpt_dir={detached}"]
    replay = parse_typed_config(
        str(saved), nighttime.select_nighttime_overrides(str(saved), replay_args, "car2sim_night")
    )
    assert replay.model.layers == fresh.model.layers
    assert replay.resume == str(detached / "last.ckpt")


@pytest.mark.parametrize("saved_contents", [None, "model: [", "model: {}", "[]"])
def test_auto_resume_does_not_guess_without_saved_capacity(base_config, ncore, tmp_path, saved_contents):
    checkpoint = tmp_path / "output" / "auto-night" / "checkpoints" / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    if saved_contents is not None:
        saved = checkpoint.parent.parent / "config" / "parsed.yaml"
        saved.parent.mkdir()
        saved.write_text(saved_contents)
    args = ["resume=auto", f"+out_dir={tmp_path / 'output'}", "+logger.run_id=auto-night"]
    with pytest.raises(ValueError, match="saved.*config|saved.*configuration"):
        nighttime.select_nighttime_overrides(base_config, args, "mock_car2sim")
    ncore[1].assert_not_called()


@pytest.mark.parametrize(
    "preset", ["car2sim", "car2sim_6cam", "car2sim_lidarfree", "car2sim_lidarfree_rwd", "car2sim_lidarfree_ssr"]
)
@pytest.mark.parametrize("checkpoint_exists", [False, True])
def test_auto_resume_preserves_night_capacity_for_production_recipes(
    ncore, tmp_path, monkeypatch, preset, checkpoint_exists
):
    # Production presets load sensor JSON relative to the working directory.
    (tmp_path / "nurec").symlink_to(__reporoot__ / "nurec", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "output" / "auto-night" / "checkpoints" / "last.ckpt"
    config_name = f"apps/prod/Hyperion-8.1/{preset}.yaml"
    args = [
        "dataset.path=/does/not/matter",
        f"out_dir={tmp_path / 'output'}",
        "mode=train",
        "resume=auto",
        "++logger.run_id=auto-night",
    ]
    if checkpoint_exists:
        fresh = parse_typed_config(
            config_name, nighttime.select_nighttime_overrides(config_name, args, "car2sim_night")
        )
        Path(fresh.config_dir).mkdir(parents=True)
        dump_config(str(Path(fresh.config_dir) / "parsed.yaml"), fresh)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        ncore[1].reset_mock()
    overrides = nighttime.select_nighttime_overrides(config_name, args, "car2sim_night")
    config = parse_typed_config(config_name, overrides)
    assert [config.model.layers[layer].fourier_features_dim for layer in ("background", "road", "dynamic_rigids")] == [
        20,
        3,
        20,
    ]
    if checkpoint_exists:
        assert config.resume == str(checkpoint)
        assert config.model.layers == fresh.model.layers
        ncore[1].assert_not_called()
    else:
        assert config.resume is None
        ncore[1].assert_called_once()


@pytest.mark.parametrize("location", ["cwd", "custom", "symlink"])
@pytest.mark.parametrize("checkpoint_exists", [False, True])
def test_auto_resume_respects_checkpoint_search_locations(
    base_config, ncore, tmp_path, monkeypatch, location, checkpoint_exists
):
    checkpoint = tmp_path / "original-run" / "checkpoints" / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    monkeypatch.chdir(checkpoint.parent if location == "cwd" else tmp_path)
    if checkpoint_exists:
        checkpoint.touch()
        saved = checkpoint.parent.parent / "config" / "parsed.yaml"
        saved.parent.mkdir()
        saved_config = parse_untyped_config(base_config, [])
        saved_config.trainer.training_step_scaling_factor = 1.5
        OmegaConf.save(saved_config, saved)
        if location == "symlink":
            (tmp_path / "last.ckpt").symlink_to(checkpoint)
    args = ["resume=auto", f"+out_dir={tmp_path / 'output'}", "+logger.run_id=auto-night"]
    if location == "custom":
        args.append(f"+ckpt_dir={checkpoint.parent}")
    overrides = nighttime.select_nighttime_overrides(base_config, args, "mock_car2sim")
    assert ("nighttime=mock_car2sim" in overrides) is not checkpoint_exists
    if checkpoint_exists:
        assert parse_untyped_config(base_config, overrides).trainer.training_step_scaling_factor == 1.5
        ncore[1].assert_not_called()


@pytest.mark.parametrize("env_name", [None, "NUREC_ENV_RUN_ID", "NRE_ENV_RUN_ID"])
def test_auto_resume_keeps_same_generated_run_id(base_config, ncore, tmp_path, monkeypatch, env_name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NUREC_ENV_RUN_ID", raising=False)
    monkeypatch.delenv("NRE_ENV_RUN_ID", raising=False)
    if env_name:
        monkeypatch.setenv(env_name, "environment-run")
        checkpoint = tmp_path / "output" / "environment-run" / "checkpoints" / "last.ckpt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        saved = checkpoint.parent.parent / "config" / "parsed.yaml"
        saved.parent.mkdir()
        OmegaConf.save(parse_untyped_config(base_config, []), saved)
    args = ["resume=auto", f"+out_dir={tmp_path / 'output'}", "+logger.run_id='<generate>'"]
    overrides = nighttime.select_nighttime_overrides(base_config, args, "mock_car2sim")
    config = parse_untyped_config(base_config, overrides)
    run_id = config.logger.run_id
    assert run_id != "<generate>"
    assert nighttime.BaseLoggerConfig(run_id=run_id).run_id == run_id
    assert ("nighttime=mock_car2sim" in overrides) is (env_name is None)
    if env_name:
        assert run_id == "environment-run"
        ncore[1].assert_not_called()


@pytest.mark.parametrize("path_kind", ["registry", "repo_relative", "absolute"])
@pytest.mark.parametrize("extension", ["", ".yaml"])
def test_night_selection_accepts_supported_config_path_forms(ncore, path_kind, extension):
    config_name = f"apps/prod/Hyperion-8.1/car2sim_6cam{extension}"
    if path_kind == "repo_relative":
        config_name = f"./configs/{config_name}"
    elif path_kind == "absolute":
        config_name = str(__reporoot__ / "configs" / config_name)
    args = ["dataset.path=/does/not/matter", "mode=train"]
    overrides = nighttime.select_nighttime_overrides(config_name, args, "car2sim_night")
    actual = parse_untyped_config(config_name, overrides)
    assert [actual.model.layers[name].fourier_features_dim for name in ("background", "road", "dynamic_rigids")] == [
        20,
        3,
        20,
    ]


@pytest.mark.parametrize(
    "config_name",
    [
        "apps/prod/Hyperion-8.1/car2sim_8cam.yaml",
        "configs/apps/prod/Hyperion-8.1/car2sim_4cam.yaml",
        "apps/prod/Hyperion-8.1/car2sim_15k.yaml",
        "apps/prod/Hyperion-8.1/car2sim_lidar.yaml",
        "apps/prod/Hyperion-8.1/sqa_default.yaml",
        "apps/prod/Hyperion-10/car2sim_6cam_unstructured_lidar.yaml",
        "experimental/rig_calib_parity/baseline.yaml",
    ],
)
@pytest.mark.parametrize("selection", ["night", "day", "missing", "disabled"])
def test_c_selection_rejects_unsupported_recipes_before_metadata(ncore, config_name, selection):
    ncore[0].generic_meta_data = {} if selection == "missing" else metadata(16 if selection == "day" else 8)
    args = ["dataset.path=/does/not/matter", "mode=train"]
    if selection == "disabled":
        assert nighttime.select_nighttime_overrides(config_name, args, None) == args
    else:
        with pytest.raises(ValueError, match="Supported configs:.*car2sim_6cam.yaml"):
            nighttime.select_nighttime_overrides(config_name, args, "car2sim_night")
    ncore[1].assert_not_called()


def test_c_selection_does_not_accept_custom_config_with_supported_basename(base_config, tmp_path, ncore):
    path = tmp_path / "car2sim.yaml"
    path.write_text(Path(base_config).read_text())
    with pytest.raises(ValueError, match="does not support training config"):
        nighttime.select_nighttime_overrides(str(path), [], "car2sim_night")
    ncore[1].assert_not_called()


@pytest.mark.parametrize("mode,resume", [("train", "checkpoint.ckpt"), ("val", None), ("test", None)])
def test_c_scope_does_not_restrict_saved_resume_and_evaluation(base_config, ncore, mode, resume):
    config = parse_untyped_config(base_config, [])
    config.mode, config.resume = mode, resume
    OmegaConf.save(config, base_config)
    assert nighttime.select_nighttime_overrides(base_config, [], "car2sim_night") == []
    ncore[1].assert_not_called()


@pytest.mark.parametrize("checkpoint_exists", [False, True])
def test_c_scope_checks_only_fresh_auto_resume(base_config, tmp_path, monkeypatch, ncore, checkpoint_exists):
    monkeypatch.chdir(tmp_path)
    if checkpoint_exists:
        (tmp_path / "last.ckpt").touch()
    args = ["resume=auto", f"+out_dir={tmp_path / 'output'}", "+logger.run_id=auto-night"]
    if checkpoint_exists:
        with pytest.raises(ValueError, match="Cannot restore.*saved configuration"):
            nighttime.select_nighttime_overrides(base_config, args, "car2sim_night")
    else:
        with pytest.raises(ValueError, match="does not support training config"):
            nighttime.select_nighttime_overrides(base_config, args, "car2sim_night")
    ncore[1].assert_not_called()


@pytest.mark.parametrize("group", ["nighttime=mock_car2sim", "~nighttime"])
def test_explicit_group_bypasses_automatic_c_scope(base_config, ncore, group):
    args = [group]
    assert nighttime.select_nighttime_overrides(base_config, args, "car2sim_night") == args
    ncore[1].assert_not_called()
