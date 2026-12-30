# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from pathlib import Path
from typing import Literal, cast
from unittest.mock import Mock, patch

import pytest

from upath import UPath

import ncore.data.v4
import ncore.geometry

from nurec.ncore_backends import (
    DatasetRequest,
    UnsupportedDatasetError,
    registered_backend_names,
    resolve_dataset,
)
from nurec.ncore_backends.ncore_v4 import NCORE_V4_BACKEND, NCoreV4Backend


def _write_metadata(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "sequence_id": "public-sequence",
                "sequence_timestamp_interval_us": {"start": 10, "stop": 20},
                "version": "v4.0",
                "component_stores": [{"path": "components.zarr"}],
            }
        )
    )


def test_public_backend_is_registered_by_default(tmp_path: Path) -> None:
    metadata_path = tmp_path / "sequence.json"
    _write_metadata(metadata_path)

    resolved = resolve_dataset(DatasetRequest(metadata_path=UPath(metadata_path)))

    assert registered_backend_names() == ("ncore-v4",)
    assert resolved.backend.name == "ncore-v4"
    assert resolved.metadata.sequence_id == "public-sequence"
    assert resolved.metadata.time_range_start_us == 10
    assert resolved.metadata.time_range_end_us == 20
    assert resolved.metadata.dataset_paths == (UPath(tmp_path / "components.zarr"),)


@pytest.mark.parametrize(
    "metadata",
    [
        {"version": "v5.0", "sequence_timestamp_interval_us": {}, "component_stores": []},
        {"sequence_id": "unversioned"},
    ],
)
def test_public_backend_does_not_claim_other_manifests(tmp_path: Path, metadata: dict[str, object]) -> None:
    metadata_path = tmp_path / "sequence.json"
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(UnsupportedDatasetError, match="No registered NCore backend recognized"):
        resolve_dataset(DatasetRequest(metadata_path=UPath(metadata_path)))


@pytest.mark.parametrize("missing_field", ["timestamp", "store_path"])
def test_invalid_public_metadata_raises_value_error(tmp_path: Path, missing_field: str) -> None:
    metadata_path = tmp_path / "sequence.json"
    timestamp_interval = {"start": 10, "stop": 20}
    component_stores = [{"path": "components.zarr"}]
    metadata = {
        "sequence_id": "public-sequence",
        "sequence_timestamp_interval_us": timestamp_interval,
        "version": "v4.0",
        "component_stores": component_stores,
    }
    if missing_field == "timestamp":
        del timestamp_interval["start"]
    else:
        del component_stores[0]["path"]
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="Invalid NCore dataset metadata"):
        resolve_dataset(DatasetRequest(metadata_path=UPath(metadata_path)))


@pytest.mark.parametrize("null_field", ["sequence_timestamp_interval_us", "component_stores"])
def test_null_public_metadata_raises_value_error(tmp_path: Path, null_field: str) -> None:
    metadata_path = tmp_path / "sequence.json"
    metadata: dict[str, object] = {
        "sequence_id": "public-sequence",
        "sequence_timestamp_interval_us": {"start": 10, "stop": 20},
        "version": "v4.0",
        "component_stores": [{"path": "components.zarr"}],
    }
    metadata[null_field] = None
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="Invalid NCore dataset metadata"):
        resolve_dataset(DatasetRequest(metadata_path=UPath(metadata_path)))


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("sequence_id", 123),
        ("sequence_timestamp_interval_us", {"start": "10", "stop": 20}),
        ("component_stores", [{"path": 123}]),
    ],
)
def test_wrongly_typed_public_metadata_raises_value_error(
    tmp_path: Path,
    field: str,
    invalid_value: object,
) -> None:
    metadata_path = tmp_path / "sequence.json"
    metadata: dict[str, object] = {
        "sequence_id": "public-sequence",
        "sequence_timestamp_interval_us": {"start": 10, "stop": 20},
        "version": "v4.0",
        "component_stores": [{"path": "components.zarr"}],
    }
    metadata[field] = invalid_value
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="Invalid NCore dataset metadata"):
        resolve_dataset(DatasetRequest(metadata_path=UPath(metadata_path)))


def test_resolved_dataset_constructs_public_loader(tmp_path: Path) -> None:
    metadata_path = tmp_path / "sequence.json"
    _write_metadata(metadata_path)
    resolved = resolve_dataset(DatasetRequest(metadata_path=UPath(metadata_path), open_consolidated=False))
    component_reader = Mock()
    sequence_loader = Mock()

    with (
        patch.object(
            ncore.data.v4,
            "SequenceComponentGroupsReader",
            return_value=component_reader,
        ) as reader_type,
        patch("ncore.data.v4.SequenceLoaderV4", return_value=sequence_loader) as loader_type,
    ):
        result = resolved.create_sequence_loader()

    assert result is sequence_loader
    reader_type.assert_called_once_with([UPath(tmp_path / "components.zarr")], open_consolidated=False)
    loader_type.assert_called_once_with(
        component_reader,
        poses_component_group_name="default",
        intrinsics_component_group_name="default",
        masks_component_group_name="default",
        cuboids_component_group_name="default",
        motion_compensator_parameters=ncore.geometry.MotionCompensator.Parameters(
            ncore.geometry.MotionCompensator.Parameters.Method.INTERPOLATED
        ),
    )


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("exact", ncore.geometry.MotionCompensator.Parameters.Method.EXACT),
        ("interpolated", ncore.geometry.MotionCompensator.Parameters.Method.INTERPOLATED),
    ],
)
def test_motion_compensation_method_reaches_the_loader(
    tmp_path: Path,
    method: Literal["exact", "interpolated"],
    expected: ncore.geometry.MotionCompensator.Parameters.Method,
) -> None:
    """The requested motion compensation method configures the point clouds of the opened sequence."""
    metadata_path = tmp_path / "sequence.json"
    _write_metadata(metadata_path)
    resolved = resolve_dataset(DatasetRequest(metadata_path=UPath(metadata_path), motion_compensation_method=method))

    with (
        patch.object(ncore.data.v4, "SequenceComponentGroupsReader"),
        patch("ncore.data.v4.SequenceLoaderV4") as loader_type,
    ):
        resolved.create_sequence_loader()

    parameters = loader_type.call_args.kwargs["motion_compensator_parameters"]
    assert parameters.method is expected
    assert parameters == ncore.geometry.MotionCompensator.Parameters(expected)


def test_default_motion_compensation_is_interpolated() -> None:
    request = DatasetRequest(metadata_path=UPath("unused.json"))
    assert request.motion_compensation_method == "interpolated"
    # without a tolerance, NCore's default applies
    assert request.motion_compensator_parameters() == ncore.geometry.MotionCompensator.Parameters(
        ncore.geometry.MotionCompensator.Parameters.Method.INTERPOLATED
    )


def test_interpolation_tolerance_reaches_the_loader(tmp_path: Path) -> None:
    metadata_path = tmp_path / "sequence.json"
    _write_metadata(metadata_path)
    resolved = resolve_dataset(
        DatasetRequest(metadata_path=UPath(metadata_path), motion_compensation_interpolation_tolerance_m=3e-4)
    )

    with (
        patch.object(ncore.data.v4, "SequenceComponentGroupsReader"),
        patch("ncore.data.v4.SequenceLoaderV4") as loader_type,
    ):
        resolved.create_sequence_loader()

    parameters = loader_type.call_args.kwargs["motion_compensator_parameters"]
    assert parameters.method is ncore.geometry.MotionCompensator.Parameters.Method.INTERPOLATED
    assert parameters.interpolation_tolerance == 3e-4


def test_public_loader_is_one_sequence_part() -> None:
    loader = Mock(spec=ncore.data.v4.SequenceLoaderV4)
    loader.sequence_id = "public-sequence"

    part = NCORE_V4_BACKEND.get_sequence_part_info(loader)

    assert part.base_name == "public-sequence"
    assert part.part_index == 0
    assert part.part_count == 1


def test_absent_firing_pattern_loader_returns_none() -> None:
    request = DatasetRequest(metadata_path=UPath("unused.json"))
    assert NCORE_V4_BACKEND.get_lidar_firing_pattern_templates(request, "front") is None


def test_internal_pattern_loader_is_explicit_and_idempotent() -> None:
    loader = Mock(return_value=None)
    backend = NCoreV4Backend()
    backend.register_firing_pattern_loader(loader)
    backend.register_firing_pattern_loader(loader)
    with pytest.raises(ValueError, match="already registered"):
        backend.register_firing_pattern_loader(Mock())


def test_loading_a_sequence_does_not_open_pattern_components() -> None:
    pattern_loader = Mock(side_effect=AssertionError("duplicate optional component"))
    backend = NCoreV4Backend(pattern_loader)
    request = DatasetRequest(metadata_path=UPath("unused.json"))
    with (
        patch("ncore.data.v4.SequenceComponentGroupsReader"),
        patch("ncore.data.v4.SequenceLoaderV4") as sequence_loader,
    ):
        assert backend.create_sequence_loader(request, []) is sequence_loader.return_value
    pattern_loader.assert_not_called()


def test_backend_reads_by_dataset_and_sensor_id_without_a_sensor() -> None:
    patterns = Mock()
    loader = Mock(return_value=patterns)
    backend = NCoreV4Backend(loader)
    request = DatasetRequest(metadata_path=UPath("unused.json"))
    assert backend.get_lidar_firing_pattern_templates(request, "front") is patterns
    loader.assert_called_once_with(request, "front")


def test_lidar_model_parameters_reject_unsupported_sensors_with_type_error() -> None:
    # TypeError, not ValueError: the CW/CCW fallback of get_lidar_model_parameters_with_fallbacks only handles the
    # ValueError of NCore's parameter validation, so unsupported sensors must not reach it
    with pytest.raises(TypeError, match="Unsupported NCore lidar sensor type"):
        NCORE_V4_BACKEND.get_lidar_model_parameters(cast(ncore.data.LidarSensorProtocol, object()))
