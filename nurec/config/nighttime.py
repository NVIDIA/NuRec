# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select a nighttime training overlay from NCore GPS/UTC metadata."""

import json
import logging

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from upath import UPath
from yaml import YAMLError

from nurec.config.logger import GENERATE, BaseLoggerConfig
from nurec.config.nurec import SENTINEL, resolve_auto_resume_path
from nurec.config.parse import parse_untyped_config
from nurec.ncore_backends import DatasetRequest, resolve_dataset
from nurec.repo_root import __reporoot__
from nurec.utils.solar_daytime import Daytime, classify_clip


logger = logging.getLogger(__name__)


def _validate_car2sim_night_config(config_name: str) -> None:
    """Limit automatic car2sim_night selection to the supported production entrypoints."""
    config_root = __reporoot__ / "configs"
    path = Path(config_name)
    if not path.is_absolute():
        path = (__reporoot__ if path.parts[0] == "configs" else config_root) / path
    if not path.suffix:
        path = path.with_suffix(".yaml")
    supported = [
        f"apps/prod/Hyperion-8.1/{name}.yaml"
        for name in ("car2sim", "car2sim_6cam", "car2sim_lidarfree", "car2sim_lidarfree_rwd", "car2sim_lidarfree_ssr")
    ]
    if path.resolve() not in {(config_root / name).resolve() for name in supported}:
        raise ValueError(
            f"--night-config=car2sim_night does not support training config {config_name!r}. "
            f"Supported configs: {', '.join(supported)}. Omit --night-config to keep the base recipe."
        )


def classify_metadata(
    metadata: Mapping,
    *,
    sequence_range_us: tuple[int, int] | None = None,
    selected_range_us: tuple[int, int] | None = None,
) -> Daytime:
    """Classify the selected half-open interval using NDAS UTC/GPS metadata."""
    start = metadata["nv-utc-start-timestamp-us"]
    end = metadata["nv-utc-end-timestamp-us"]
    if type(start) is not int or type(end) is not int:
        raise ValueError("UTC bounds must be integer Unix microseconds")
    positions = metadata["nv-gps-coordinates"]
    if not isinstance(positions, list) or not positions:
        raise ValueError("Missing GPS coordinates")
    coordinates = []
    for position in (positions[0], positions[-1]):
        lat, lon = position["latitude_deg"], position["longitude_deg"]
        if (
            isinstance(lat, bool)
            or isinstance(lon, bool)
            or not isfinite(lat)
            or not isfinite(lon)
            or not -90 <= lat <= 90
            or not -180 <= lon <= 180
        ):
            raise ValueError("Invalid WGS84 coordinates")
        coordinates.append((lat, lon))
    # Approximate the midpoint location, including clips crossing the date line.
    (lat0, lon0), (lat1, lon1) = coordinates
    location_fraction = 0.5
    if selected_range_us is not None:
        if sequence_range_us is None:
            raise ValueError("Archive bounds are required for a selected time interval")
        sequence_start, sequence_stop = sequence_range_us
        selected_start = max(selected_range_us[0], sequence_start)
        selected_stop = min(selected_range_us[1], sequence_stop)
        if selected_start >= selected_stop or end < start:
            raise ValueError("Invalid selected time interval or UTC bounds")
        if (selected_start, selected_stop) != sequence_range_us:
            # UTC metadata describes first/last poses; NCore intervals are half-open.
            sequence_duration = sequence_stop - 1 - sequence_start
            utc_duration = end - start
            start, end = (
                start + round((timestamp - sequence_start) / sequence_duration * utc_duration)
                for timestamp in (selected_start, selected_stop - 1)
            )
            gps_start, gps_end = (position["sequence_timestamp_us"] for position in (positions[0], positions[-1]))
            if type(gps_start) is not int or type(gps_end) is not int or gps_end < gps_start:
                raise ValueError("Invalid GPS sample timestamps")
            # GPS samples can be outside the archive bounds; they are not UTC anchors.
            midpoint = (selected_start + selected_stop - 1) / 2
            location_fraction = (
                min(1.0, max(0.0, (midpoint - gps_start) / (gps_end - gps_start))) if gps_end > gps_start else 0.0
            )
    latitude = lat0 + location_fraction * (lat1 - lat0)
    longitude = (lon0 + location_fraction * ((lon1 - lon0 + 180) % 360 - 180) + 180) % 360 - 180
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return classify_clip(
        epoch + timedelta(microseconds=start), epoch + timedelta(microseconds=end), latitude, longitude
    )


def use_nighttime_config(config: DictConfig) -> bool:
    """Inspect the training window's metadata before training config validation."""
    if config.get("mode") not in ("train", "trainval") or config.get("resume") is not None:
        logger.info("Nighttime selection skipped for validation, export or resume")
        return False
    dataset = config.dataset
    if dataset.name != "ncore":
        raise ValueError("--night-config requires an NCore dataset")
    resolved = resolve_dataset(
        DatasetRequest(
            metadata_path=UPath(dataset.path),
            open_consolidated=dataset.get("open_consolidated", True),
            loader_max_workers=dataset.get("cuboid_loading_max_workers", 0),
            poses_component_group=dataset.get("poses_component_group", "default"),
            intrinsics_component_group=dataset.get("intrinsics_component_group", "default"),
            masks_component_group=dataset.get("masks_component_group", "default"),
            cuboids_component_group=dataset.get("cuboids_component_group", "default"),
        )
    )
    loader = resolved.create_sequence_loader()
    try:
        start = resolved.metadata.time_range_start_us
        stop = resolved.metadata.time_range_end_us
        # Match NCOREDataSource's seek/duration semantics, including zero as unbounded.
        if seek := dataset.get("seek_offset_sec"):
            start += int(seek * 1_000_000)
        if duration := dataset.get("duration_sec"):
            stop = min(stop, start + int(duration * 1_000_000))
        interval = loader.sequence_timestamp_interval_us
        daytime = classify_metadata(
            loader.generic_meta_data,
            sequence_range_us=(interval.start, interval.stop),
            selected_range_us=(start, stop),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        logger.warning("GPS/UTC metadata unavailable for %s; keeping base config: %s", dataset.path, error)
        return False
    logger.info("Clip %s classified as %s", resolved.metadata.sequence_id, daytime.value)
    return daytime == Daytime.NIGHTTIME


def _saved_nighttime_overrides(checkpoint: str, night_config: str) -> list[str]:
    """Restore only night-controlled fields from the checkpoint's saved configuration."""
    saved_path = Path(checkpoint).resolve().parent.parent / "config" / "parsed.yaml"
    overlay = OmegaConf.load(__reporoot__ / "configs" / "nighttime" / f"{night_config}.yaml")
    if not isinstance(overlay, DictConfig):
        raise ValueError(f"Nighttime overlay {night_config} must be a mapping")

    def restore_fields(node: DictConfig, saved: DictConfig, prefix: str = "") -> list[str]:
        result = []
        for name, value in node.items_ex(resolve=False):
            if not isinstance(name, str):
                raise ValueError("Nighttime overlay field names must be strings")
            key = f"{prefix}.{name}" if prefix else name
            if isinstance(value, DictConfig):
                result.extend(restore_fields(value, saved, key))
            else:
                missing = object()
                saved_value = OmegaConf.select(saved, key, default=missing, throw_on_missing=True)
                if saved_value is missing:
                    raise ValueError(f"Missing saved field {key}")
                if OmegaConf.is_config(saved_value):
                    saved_value = OmegaConf.to_container(saved_value, resolve=True)
                result.append(f"++{key}={json.dumps(saved_value, allow_nan=False)}")
        return result

    try:
        saved = OmegaConf.load(saved_path)
        if not isinstance(saved, DictConfig):
            raise ValueError("Saved configuration must be a mapping")
        result = restore_fields(overlay, saved)
    except (OSError, ValueError, TypeError, OmegaConfBaseException, YAMLError) as error:
        raise ValueError(
            f"Cannot restore nighttime settings from saved configuration {saved_path}: {error}. "
            "Resume with --config-name=/path/to/the/original/parsed.yaml."
        ) from error
    logger.info("Restoring nighttime-controlled settings from %s", saved_path)
    return result


def select_nighttime_overrides(
    config_name: str, hydra_args: list[str] | tuple[str, ...], night_config: str | None
) -> list[str]:
    """Select an opt-in nighttime overlay; older commands remain unchanged."""
    overrides = list(hydra_args)
    # Omission is the backwards-compatible off switch. An explicit Hydra group
    # selection/removal also wins over automatic metadata-based selection.
    if night_config is None or any(
        arg.partition("=")[0].lstrip("+~/").partition("@")[0] == "nighttime" for arg in overrides
    ):
        return overrides
    config = parse_untyped_config(config_name, overrides)
    if config.get("mode") in ("train", "trainval") and config.get("resume") == "auto":
        requested_run_id = config.logger.get("run_id", GENERATE)
        run_id = BaseLoggerConfig(run_id=requested_run_id).run_id
        # Freeze generated/environment-derived IDs so the later typed parse checks
        # the same checkpoint location instead of generating another run ID.
        if requested_run_id == GENERATE:
            overrides.append(f"++logger.run_id={json.dumps(run_id)}")
        config.resume, _ = resolve_auto_resume_path(config.get("ckpt_dir", SENTINEL), config.out_dir, run_id)
        if config.resume is not None and config.get("train_config_name", SENTINEL) == SENTINEL:
            # A saved parsed.yaml already contains the selected settings. Original
            # recipe commands need those settings restored before parsed.yaml is
            # overwritten at startup. Explicit CLI values still take precedence.
            return [*_saved_nighttime_overrides(config.resume, night_config), *overrides]
    if night_config == "car2sim_night" and config.get("mode") in ("train", "trainval") and config.get("resume") is None:
        _validate_car2sim_night_config(config_name)
    if use_nighttime_config(config):
        overrides.insert(0, f"nighttime={night_config}")
    return overrides
