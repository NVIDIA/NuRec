# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-call camera ray preparation, generation and per-view bundle assembly.

Only fixed calibration can come from a model-owned cache. Poses, exposure bounds,
frame IDs and rays are prepared on each invocation on its current CUDA stream."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from nurec.libs.vren.interface import generate_world_rays_from_camera_models, generate_world_rays_shutter_pose_batch
from nurec.render.render_batch_types import _CameraBatchInputs, _CameraRayInputGroup
from nurec.render.utils import frame_transform_poses, transform_intrinsics_to_resolution
from nurec.utils.batch import FrameMeta, RenderingData


if TYPE_CHECKING:
    from nurec.render.render import RayBundle


def _resolve_camera_intrinsics(requests, static_inputs):
    """Adjust intrinsics to the output size, reusing fixed calibration when cached."""
    resolved = {}
    intrinsics = []
    for request in requests:
        if request.prepared_camera is not None:
            camera = request.prepared_camera
            if static_inputs is None or camera.owner is not static_inputs.prepared_owner:
                raise ValueError("Prepared camera belongs to a different renderable")
            if tuple(request.resolution) != camera.requested_resolution:
                raise ValueError("Prepared camera resolution changed; prepare a replacement")
            intrinsics.append(camera.intrinsics)
            continue
        # Repeated frames of one camera need only one resolution conversion within this call.
        key = (id(request.camera_intrinsics), tuple(request.resolution))
        if key not in resolved:
            resolved[key] = (
                static_inputs.normalize(request.camera_intrinsics, request.resolution)
                if static_inputs is not None
                else transform_intrinsics_to_resolution(request.camera_intrinsics, request.resolution)
            )
        intrinsics.append(resolved[key])
    return tuple(intrinsics)


def _pack_camera_poses(requests, world_to_nurec, device) -> torch.Tensor:
    """Upload and transform all start/end poses together, returning (views, 2, 7) float32 data."""
    # Flatten pairs as [view0 start, view0 end, view1 start, view1 end, ...] before one batched transform.
    endpoints = [
        pose
        for request in requests
        for pose in (
            request.camera_to_world.start_pose_tquat_sensor_world,
            request.camera_to_world.end_pose_tquat_sensor_world,
        )
    ]
    if len({pose.device for pose in endpoints}) != 1:
        raise ValueError("Camera batch pose endpoints must all reside on the same device")
    poses = torch.stack(endpoints, dim=0).to(dtype=torch.float32)
    if poses.device.type == "cpu" and device.type == "cuda":
        poses = poses.pin_memory()
    poses = poses.to(device=device, non_blocking=True)
    return frame_transform_poses(world_to_nurec, poses, is_tquat=True).reshape(len(requests), 2, 7)


def _pack_camera_timestamps(requests, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep (views, 2) microsecond exposure bounds on the CPU and upload one device copy."""
    timestamps_cpu = torch.tensor(
        [[r.camera_to_world.start_timestamp_us, r.camera_to_world.end_timestamp_us] for r in requests],
        dtype=torch.int64,
        device="cpu",
        pin_memory=device.type == "cuda",
    )
    return timestamps_cpu, timestamps_cpu.to(device=device, non_blocking=True)


def _pack_camera_frame_ids(requests, device) -> torch.Tensor:
    """Upload (views, 2) int32 [sensor, unique frame] indices, using -1 for missing identities."""
    frame_ids = torch.tensor(
        [
            [
                request.unique_sensor_idx if request.unique_sensor_idx is not None else -1,
                request.unique_frame_idx if request.unique_frame_idx is not None else -1,
            ]
            for request in requests
        ],
        dtype=torch.int32,
        device="cpu",
        pin_memory=device.type == "cuda",
    )
    return frame_ids.to(device=device, non_blocking=True)


def _compatible_camera_groups(intrinsics) -> dict[tuple[type, int, int], list[int]]:
    """Group view positions by camera parameter type and output size for ray generation."""
    compatible: dict[tuple[type, int, int], list[int]] = {}
    for index, parameters in enumerate(intrinsics):
        width, height = map(int, parameters.resolution)
        compatible.setdefault((type(parameters), width, height), []).append(index)
    return compatible


def _select_camera_pose_rows(poses, timestamps, indices):
    """Keep existing views when every camera is compatible; otherwise gather this group's rows."""
    if len(indices) == len(poses):
        return poses, timestamps
    device_indices = torch.tensor(indices, device=poses.device, dtype=torch.int64)
    return poses.index_select(0, device_indices), timestamps.index_select(0, device_indices)


@torch.autocast(device_type="cuda", enabled=False)
def _prepare_camera_inputs(requests, world_to_nurec, device, static_inputs=None) -> _CameraBatchInputs:
    """Pack this call's poses, exposure bounds and IDs; retain only fixed calibration in caches.

    Preparation and ray generation run on the same current stream. The renderer
    calls this inside its measured interval, including all current-frame work.
    """
    intrinsics = _resolve_camera_intrinsics(requests, static_inputs)
    poses = _pack_camera_poses(requests, world_to_nurec, device)
    timestamps_cpu, timestamps = _pack_camera_timestamps(requests, device)
    frame_ids = _pack_camera_frame_ids(requests, device)
    groups = _prepare_ray_groups(intrinsics, poses, timestamps, device, static_inputs, requests)
    return _CameraBatchInputs(tuple(requests), intrinsics, timestamps_cpu, frame_ids, groups)


def _prepare_ray_groups(intrinsics, poses, timestamps, device, static_inputs, requests):
    """Select calibration and pose rows, grouping multiple views by lens type and size."""
    if len(intrinsics) == 1:
        parameters = intrinsics[0]
        width, height = map(int, parameters.resolution)
        # The sole entry maps the camera type and size to view index 0.
        compatible = (((type(parameters), width, height), (0,)),)
    else:
        compatible = _compatible_camera_groups(intrinsics).items()
    groups = []
    for (_, width, height), indices in compatible:
        group_poses, group_timestamps = _select_camera_pose_rows(poses, timestamps, indices)
        camera_models, model_indices = None, None
        if static_inputs is not None and device.type == "cuda":
            prepared = [requests[index].prepared_camera for index in indices]
            if all(camera is not None for camera in prepared):
                camera_models, model_indices = static_inputs.models_prepared(prepared, device)
            else:
                camera_models, model_indices = static_inputs.models([intrinsics[index] for index in indices], device)
        groups.append(
            _CameraRayInputGroup(
                tuple(indices), width, height, group_poses, group_timestamps, camera_models, model_indices
            )
        )
    return tuple(groups)


def _generate_camera_group_rays(group, intrinsics):
    """Generate fresh rays and rolling-shutter times for one lens/resolution group."""
    if group.camera_models is None:
        rays, timestamps = generate_world_rays_shutter_pose_batch(
            [intrinsics[index] for index in group.indices], group.poses, group.timestamps
        )
    else:
        assert group.model_indices is not None
        with torch.cuda.nvtx.range("nurec.render.camera_batch.rays/from_camera_models"):
            rays, timestamps = generate_world_rays_from_camera_models(
                group.camera_models, group.model_indices, group.poses, group.timestamps
            )
    return (
        rays.reshape(len(group.indices), group.height, group.width, 6),
        timestamps.reshape(len(group.indices), group.height, group.width, 1),
    )


def _camera_frame_meta(prepared, request_index) -> FrameMeta:
    """Combine one view's Python training IDs with device-resident source-frame identity slices."""
    request = prepared.requests[request_index]
    return FrameMeta(
        unique_sensor_idx=request.unique_sensor_idx if request.unique_sensor_idx is not None else -1,
        unique_frame_idx=request.unique_frame_idx if request.unique_frame_idx is not None else -1,
        training_frame_idx=request.training_frame_idx if request.training_frame_idx is not None else -1,
        unique_frame_idx_tensor=(
            prepared.frame_ids[request_index, 1:2]
            if request.unique_frame_idx is not None and request.unique_frame_idx != -1
            else None
        ),
    )


@torch.autocast(device_type="cuda", enabled=False)
def _build_ray_bundles(bundle_type: type[RayBundle], inputs: _CameraBatchInputs) -> list[RayBundle]:
    """Generate ray groups, restoring view order only when multiple requests can be regrouped."""
    if len(inputs.requests) == 1:
        return _build_ray_group(bundle_type, inputs.groups[0], inputs)
    result: list[RayBundle | None] = [None] * len(inputs.requests)
    for group in inputs.groups:
        # Compatibility groups can reorder views, so place each bundle at its original request index.
        bundles = _build_ray_group(bundle_type, group, inputs)
        for request_index, bundle in zip(group.indices, bundles, strict=True):
            result[request_index] = bundle
    # cast narrows the type without copying bundles or their shared tensor storage.
    return [cast("RayBundle", bundle) for bundle in result]


def _build_ray_group(
    bundle_type: type[RayBundle], group: _CameraRayInputGroup, prepared: _CameraBatchInputs
) -> list[RayBundle]:
    """Generate one compatible group's rays and wrap each view with its own metadata."""
    rays, timestamps = _generate_camera_group_rays(group, prepared.intrinsics)
    bundles = []
    for group_index, request_index in enumerate(group.indices):
        # Slices i:i+1 keep the expected single-view batch dimension and share the generated storage.
        data = RenderingData(
            rays=rays[group_index : group_index + 1],
            sensor_model_parameters=[prepared.intrinsics[request_index]],
            poses_tquat_startend=group.poses[group_index : group_index + 1],
            timestamps_startend_us=group.timestamps[group_index : group_index + 1],
            rays_timestamps_us=timestamps[group_index : group_index + 1],
            timestamps_startend_us_cpu=prepared.timestamps_cpu[request_index : request_index + 1],
            camera_batch_metadata=prepared.metadata,
            camera_batch_index=request_index if prepared.metadata is not None else None,
        )
        bundles.append(bundle_type(rendering_data=data, frame_meta=_camera_frame_meta(prepared, request_index)))
    return bundles
