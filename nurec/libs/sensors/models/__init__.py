# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stateful LiDAR models, frames, and shared return types."""

from nurec.libs.sensors.kernels.common.pose import DynamicPose, Pose, Trajectory
from nurec.libs.sensors.models.common import (
    Frame,
    ImagePointsReturn,
    PixelsReturn,
    SensorAnglesReturn,
    SensorRayReturn,
    WorldPointsToImagePointsReturn,
    WorldPointsToPixelsReturn,
    WorldPointsToSensorAnglesReturn,
    WorldRaysReturn,
)
from nurec.libs.sensors.models.lidars import (
    LidarFrame,
    LidarFrameSet,
    LidarModel,
    # Re-exported Layer 0 types
    LidarProjection,
    RowOffsetStructuredSpinningLidarModel,
    RowOffsetStructuredSpinningLidarProjection,
)


__all__ = [
    # Pose types (from nurec.libs.geometry)
    "Pose",
    "Trajectory",
    "DynamicPose",
    # LiDAR models
    "LidarModel",
    "RowOffsetStructuredSpinningLidarModel",
    # LiDAR projection types (re-exported from Layer 0)
    "LidarProjection",
    "RowOffsetStructuredSpinningLidarProjection",
    # Frame types
    "Frame",
    "LidarFrame",
    "LidarFrameSet",
    # Return types
    "ImagePointsReturn",
    "PixelsReturn",
    "WorldPointsToImagePointsReturn",
    "WorldPointsToPixelsReturn",
    "WorldRaysReturn",
    "SensorAnglesReturn",
    "SensorRayReturn",
    "WorldPointsToSensorAnglesReturn",
]
