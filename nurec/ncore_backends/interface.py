# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed contract implemented by NCore dataset backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, Protocol

import numpy as np

from PIL import Image
from upath import UPath

import ncore.data
import ncore.geometry

from nurec.lidar.firing_patterns.schema import LidarFiringPatternTemplatesData


MetadataValue = bool | float | int | str | list[float]
JsonObject = Mapping[str, object]


class UnsupportedBackendOperationError(ValueError):
    """Raised when a dataset backend cannot provide an optional operation."""


class DatasetRequest(NamedTuple):
    """Common inputs used to resolve and open an NCore dataset."""

    metadata_path: UPath
    open_consolidated: bool = True
    loader_max_workers: int | None = None
    poses_component_group: str = "default"
    intrinsics_component_group: str = "default"
    masks_component_group: str | None = "default"
    cuboids_component_group: str | None = "default"
    # How lidar / radar point clouds are motion-compensated (NCore's MotionCompensator.Parameters.Method):
    # "interpolated" (default, ~5x faster) or "exact"
    motion_compensation_method: Literal["exact", "interpolated"] = "interpolated"
    # Maximum deviation of the interpolated from the exact motion compensation (in meters, NCore's
    # MotionCompensator.Parameters.interpolation_tolerance); None for NCore's default
    motion_compensation_interpolation_tolerance_m: float | None = None

    def motion_compensator_parameters(self) -> ncore.geometry.MotionCompensator.Parameters:
        """NCore motion compensator parameters of the requested motion compensation."""
        method = ncore.geometry.MotionCompensator.Parameters.Method[self.motion_compensation_method.upper()]
        if self.motion_compensation_interpolation_tolerance_m is None:
            return ncore.geometry.MotionCompensator.Parameters(method)
        return ncore.geometry.MotionCompensator.Parameters(
            method, interpolation_tolerance=self.motion_compensation_interpolation_tolerance_m
        )


@dataclass(frozen=True)
class DatasetMetadata:
    """Format-neutral dataset metadata needed by shared NuRec code."""

    sequence_id: str
    time_range_start_us: int
    time_range_end_us: int
    dataset_paths: tuple[UPath, ...]


@dataclass(frozen=True)
class SequencePartInfo:
    """Identity of one independently processed part of a sequence."""

    base_name: str
    part_index: int
    part_count: int


@dataclass(frozen=True)
class ResolvedDataset:
    """A dataset request matched to the backend that understands it."""

    backend: DatasetBackend
    request: DatasetRequest
    metadata: DatasetMetadata

    def create_sequence_loader(self) -> ncore.data.SequenceLoaderProtocol:
        return self.backend.create_sequence_loader(self.request, self.metadata.dataset_paths)


class DatasetBackend(Protocol):
    """Operations a registered NCore dataset implementation may provide."""

    name: str

    def recognizes(self, manifest: JsonObject) -> bool: ...

    def resolve_metadata(
        self,
        request: DatasetRequest,
        manifest: JsonObject,
    ) -> DatasetMetadata: ...

    def create_sequence_loader(
        self,
        request: DatasetRequest,
        dataset_paths: Sequence[UPath],
    ) -> ncore.data.SequenceLoaderProtocol: ...

    def get_sequence_part_info(self, sequence_loader: ncore.data.SequenceLoaderProtocol) -> SequencePartInfo: ...

    def get_camera_mask_and_resolution(
        self,
        camera_sensor: ncore.data.CameraSensorProtocol,
    ) -> tuple[Image.Image | None, np.ndarray]: ...

    def get_lidar_dynamic_flag(
        self,
        lidar_sensor: ncore.data.LidarSensorProtocol,
        frame_idx: int,
    ) -> np.ndarray | None: ...

    def get_lidar_model_parameters(
        self,
        lidar_sensor: ncore.data.LidarSensorProtocol,
    ) -> ncore.data.ConcreteLidarModelParametersUnion | None: ...

    def get_lidar_model_metadata(
        self,
        lidar_sensor: ncore.data.LidarSensorProtocol,
    ) -> dict[str, MetadataValue]: ...

    def get_lidar_firing_pattern_templates(
        self,
        request: DatasetRequest,
        sensor_id: str,
    ) -> LidarFiringPatternTemplatesData | None:
        """Read native templates by dataset and sensor identifier.

        Args:
            request: Resolved dataset request identifying the sequence manifest.
            sensor_id: Native component instance name, equal to the logical lidar ID.

        Returns:
            Validated templates, or ``None`` when the component is absent or its
            observations are insufficient to establish a repeating cycle.

        Raises:
            UnsupportedBackendOperationError: If the backend or component version
                does not support native firing patterns.
            ValueError: If native data is invalid or explicitly not repeatable.
            OSError: If the manifest or component store cannot be read.
        """
        ...


class ShardDataLoaderProtocol(Protocol):
    """Minimal loader interface used to locate associated auxiliary stores."""

    def get_sequence_id(self) -> str: ...

    def get_shard_paths(self) -> Sequence[Path | UPath]: ...
