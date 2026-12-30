<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Multi-LiDAR Reconstruction

Settings that apply when `dataset.lidar_ids` lists more than one LiDAR. The
sampler rule and LiDAR selection live in
[LiDAR selection for reconstruction](../SKILL.md#lidar-selection-for-reconstruction).

## Mixed LiDAR types

Mixed LiDAR types need no extra setting: NuRec uses each LiDAR's model
parameters as the converter stored them. Leave
`dataset.lidar_model_parameter_nominal_values` unset -- it replaces the stored
model with a bundled nominal one, scalar for every LiDAR or keyed by `lidar_id`.

## Single-LiDAR features

Two NuRec features consume exactly one LiDAR. A multi-LiDAR run that enables
either should set that feature's own LiDAR setting to one of the selected ids:

- **Ground mesh** -- `checkpoint.artifact.mesh.ground.lidar_ids` for the mesh
  export and `model.layers.road.initialization.lidar_ids` for ground-mesh road
  initialization. Left unset, each falls back to the first LiDAR in sorted id
  order, which may not be the unit you want; listing more than one raises
  `"Ground mesh reconstruction supports exactly one LiDAR sensor"`.
- **car2sim traffic-cone layer** -- `model.layers.cones.initialization.lidar_id`.
  Left unset, it takes every training LiDAR and raises
  `"Multiple training LiDAR sensors; set the cone initializer's lidar_id"`.

## Initialization point budget

Raise the initialization point budget for a multi-LiDAR run to at least a
floor set by the added observation volume, not the LiDAR count. The background layer's initializer seeds from every training
LiDAR, but draws its `num_point_cloud_points` (1,000,000 in
`configs/model/gaussians/initialization/lidar_rig_trajectory.yaml`) uniformly at
random from their merged eligible points: the points left after the
initializer's filters (`non_dynamic_points_only` and `step_frame` in the same
file) and its camera coloring. Each LiDAR's share of the budget therefore
follows its eligible point count. Probe the selected LiDARs' point counts:

```python
import math
from pathlib import Path
from ncore.data.v4 import LidarSensorComponent, SequenceComponentGroupsReader

DEFAULT_POINTS = 1_000_000  # inherited num_point_cloud_points
SELECTED_LIDAR_IDS = ["<lidar0>", "<lidar1>", ...]  # the selected dataset.lidar_ids

reader = SequenceComponentGroupsReader([Path("<data.ncore_path>")])
lidar_readers = reader.open_component_readers(LidarSensorComponent.Reader)

# Valid closest returns (row 0 of the return valid mask) summed over each LiDAR's frames.
points = {
    lidar_id: sum(
        int(lidar_readers[lidar_id].get_frame_ray_bundle_return_valid_mask(int(end_us))[0].sum())
        for _, end_us in lidar_readers[lidar_id].frames_timestamps_us
    )
    for lidar_id in SELECTED_LIDAR_IDS
}
floor = math.ceil(DEFAULT_POINTS * sum(points.values()) / max(points.values()))
```

Set `model.layers.background.initialization.num_point_cloud_points` to `floor`,
with a comment giving that reason. This floor samples every LiDAR's points at
the rate a run on the densest LiDAR alone would. Regions several LiDARs overlap
need no extra budget, because each contributing LiDAR supplies points there.
The floor is not a quality target: the default can be undersized even for a
single LiDAR, so a larger budget may improve quality on any rig. Go above the
floor only when the operator asks, since a larger budget starts training with
more Gaussians, and so more GPU memory.

The probe's counts approximate the eligible counts when the initializer's
filters remove a similar fraction of every selected LiDAR's points; they
overstate a LiDAR whose points fall outside camera view. After launch, compare
NuRec's `Original number of points` log line, the merged eligible count before
sampling, with `sum(points)`. A large gap means the filters removed a large
share of the points, though not which LiDAR lost them.
