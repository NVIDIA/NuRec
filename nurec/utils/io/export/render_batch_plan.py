# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure batch scheduling and per-batch camera request construction."""

from __future__ import annotations

import logging

from itertools import chain
from typing import Any

from nurec.render.render import CameraFrameRequest
from nurec.utils.io.export.render_batch_types import (
    BatchAxis,
    BatchSelection,
    CameraBatchState,
    FrameRequestOptions,
    RenderBatch,
)
from nurec.utils.io.export.render_helpers import select_frame_indices


log = logging.getLogger(__name__)


def prepare_camera_batch_states(renderable, calib_provider, selection: BatchSelection) -> list[CameraBatchState]:
    """Validate the batch size and prepare shared camera data in the requested camera order."""
    if selection.batch_size < 1:
        raise ValueError("Batch rendering requires a positive batch size")
    return [
        _prepare_camera_batch_state(renderable, calib_provider, selection, camera_id)
        for camera_id in selection.camera_ids
    ]


def _prepare_camera_batch_state(renderable, calib_provider, selection, camera_id) -> CameraBatchState:
    """Load calibration, resolve output size and validate the selected frames for one camera.

    Populate the renderer's static camera cache and retain the resulting output
    resolution. Per-frame poses and exposure timestamps are resolved later.
    """
    calibration = calib_provider.get_camera_calibration(camera_id)
    width, native_height = map(int, calibration.camera_model_parameters.resolution)
    if min(width, native_height) <= 0:
        raise ValueError(f"Camera {camera_id!r} has invalid native resolution")
    resolution = _requested_resolution(width, native_height, selection)
    if min(resolution) <= 0 or (selection.image_scale is not None and min(resolution) < 2):
        raise ValueError(f"Camera {camera_id!r} has invalid render resolution {resolution}")
    # Retain a fixed snapshot once; current-frame requests share its calibration handle.
    prepared = renderable.prepare_camera_inputs([(calibration.camera_model_parameters, resolution)])[0]
    normalized = prepared.intrinsics
    try:
        indices = select_frame_indices(
            selection.frame_index, calib_provider.get_num_camera_frames(camera_id), selection.frame_step
        )
    except ValueError as error:
        raise ValueError(f"Camera {camera_id}: {error}") from error
    log.info("Camera %s: %d selected frames, output %s", camera_id, len(indices), normalized.resolution)
    # Keep the requested size (possibly width=1) separately from the actual normalized pixel dimensions.
    output_width, output_height = map(int, normalized.resolution)
    return CameraBatchState(camera_id, calibration, resolution, (output_width, output_height), indices, prepared)


def _requested_resolution(width: int, height: int, selection: BatchSelection) -> tuple[int, int]:
    """Apply the height or scale override, otherwise retain the native resolution.

    A height-only request uses width=1 as the renderer's aspect-ratio sentinel.
    Scale overrides produce integer pixel dimensions for both axes.
    """
    if selection.height is not None:
        return 1, selection.height
    if selection.image_scale is not None:
        return int(width * selection.image_scale), int(height * selection.image_scale)
    return width, height


def plan_camera_batches(states: list[CameraBatchState], batch_size: int) -> list[RenderBatch]:
    """Plan single-view batches camera by camera and larger camera groups frame by frame.

    Batch size one visits every selected frame of each camera in the requested
    camera order. Larger batches visit source-frame indices in ascending order,
    include only cameras selecting that frame, and retain incomplete camera groups.
    """
    groups: list[tuple[tuple[CameraBatchState, ...], tuple[int, ...]]] = []
    if batch_size == 1:
        for state in states:
            for frame in state.frame_indices:
                groups.append(((state,), (frame,)))
        return _index_batches(BatchAxis.CAMERA, groups)
    # Flatten all selected camera ranges, remove duplicate indices, then visit the union in frame order.
    for frame in sorted(set(chain.from_iterable(state.frame_indices for state in states))):
        # Camera ranges can differ in length or stride; retain only those selecting this frame, in camera order.
        selected = [state for state in states if frame in state.frame_indices]
        for offset in range(0, len(selected), batch_size):
            cameras = tuple(selected[offset : offset + batch_size])
            # Repeat the source-frame index once per camera so the two tuples align request by request.
            groups.append((cameras, (frame,) * len(cameras)))
    return _index_batches(BatchAxis.CAMERA, groups)


def plan_frame_batches(states: list[CameraBatchState], batch_size: int) -> list[RenderBatch]:
    """Chunk each camera's selected frame sequence into batches, retaining partial tails.

    Repeat the camera state for each request and preserve its source-frame index.
    Selected frames retain the configured stride; they need not be adjacent source frames.
    """
    groups = []
    for state in states:
        frames = tuple(state.frame_indices)
        for offset in range(0, len(frames), batch_size):
            selected = frames[offset : offset + batch_size]
            # Repeat the same camera state for each selected frame; this shares the state rather than copying it.
            groups.append(((state,) * len(selected), selected))
    return _index_batches(BatchAxis.FRAME, groups)


def _index_batches(axis: BatchAxis, groups) -> list[RenderBatch]:
    """Assign a stable zero-based group index and construct the ordered render plans.

    Calls with the same ordered camera-member tuple reuse an index across frames.
    Different membership or tuple length, including partial tails, gets a separate index.
    """
    identifiers: dict[tuple[str, ...], int] = {}
    plans = []
    for cameras, frames in groups:
        # The tuple is a dictionary key: camera order and repeated entries both contribute to group identity.
        members = tuple(camera.camera_id for camera in cameras)
        if members not in identifiers:
            identifiers[members] = len(identifiers)
        plans.append(RenderBatch(identifiers[members], axis, cameras, frames))
    return plans


def prepare_static_groups(renderable, batches: list[RenderBatch]) -> None:
    """Populate the renderer's static camera cache once per distinct ordered camera group.

    Repeated calls can reuse calibration and resolution data. This preparation
    does not resolve per-frame poses, timestamps or actor snapshots.
    """
    prepared = set()
    for batch in batches:
        if batch.camera_ids not in prepared:
            prepared.add(batch.camera_ids)
            # Preserve request order, including repeated cameras in frame batches, when preparing static inputs.
            renderable.prepare_camera_inputs(
                [(camera.calibration.camera_model_parameters, camera.requested_resolution) for camera in batch.cameras]
            )


def build_camera_requests(batch: RenderBatch, calib_provider, options: FrameRequestOptions) -> list[CameraFrameRequest]:
    """Build the current batch in plan order, then attach each request's actor snapshot.

    Every entry retains its own pose and exposure interval, for both camera and
    frame batching. Resolve all camera requests before sampling actor tracks.
    """
    # Pair each camera entry with its source frame; strict zip rejects plans whose tuple lengths disagree.
    requests = [
        _build_camera_request(camera, frame, calib_provider, options)
        for camera, frame in zip(batch.cameras, batch.frame_indices, strict=True)
    ]
    for request in requests:
        request.actors_snapshot = _actor_snapshot(request.frame_start_us, request.frame_end_us, options)
    return requests


def _build_camera_request(camera, frame, calib_provider, options) -> CameraFrameRequest:
    """Resolve one camera/frame pose, validate its exposure bounds and set training indices.

    Combine that frame data with the camera's shared calibration and requested
    resolution. The caller attaches the actor snapshot after building all requests.
    """
    pose = calib_provider.get_camera_view_pose(camera.camera_id, frame)
    start_us, end_us = pose.start_timestamp_us, pose.end_timestamp_us
    if start_us < options.rendering_clip_start_us or end_us > options.rendering_clip_end_us:
        raise ValueError(
            f"Camera {camera.camera_id}, frame {frame}: capture timestamp range ({start_us}, {end_us}) "
            f"is outside rendering clip ({options.rendering_clip_start_us}, {options.rendering_clip_end_us})."
        )
    # Training-view reproduction needs the artifact's unique frame index rather than the camera-local index.
    unique_frame = (
        calib_provider.get_unique_frame_index(camera.camera_id, frame) if options.replicate_training_views else None
    )
    return CameraFrameRequest(
        camera_intrinsics=camera.calibration.camera_model_parameters,
        camera_to_world=pose,
        resolution=camera.requested_resolution,
        unique_sensor_idx=camera.calibration.unique_sensor_idx,
        unique_frame_idx=unique_frame,
        training_frame_idx=_training_frame_index(unique_frame, options.training_frame_mapping),
        actors_snapshot=None,
        frame_start_us=start_us,
        frame_end_us=end_us,
        prepared_camera=camera.prepared_camera,
    )


def _training_frame_index(unique_frame, mapping) -> int | None:
    """Map an artifact's unique frame index to its optional training-frame index.

    A missing index/map or negative mapping entry means no training-frame override.
    Reject an index outside the mapping instead of silently using an incorrect view.
    """
    if unique_frame is None or mapping is None:
        return None
    if not 0 <= unique_frame < len(mapping):
        raise ValueError(f"Unique frame index {unique_frame} is outside the training-frame mapping")
    mapped = int(mapping[unique_frame])
    return mapped if mapped >= 0 else None


def _actor_snapshot(start_us, end_us, options: FrameRequestOptions) -> Any:
    """Sample actor tracks over this request's exposure and optionally apply the demo edit.

    Timestamps are in microseconds. Return None when no override tracks are
    supplied, allowing the renderer to use the model's actor state.
    """
    if options.actor_tracks is None:
        return None
    from nurec.utils.io.export.render import manipulate_actor_poses

    snapshot = options.actor_tracks.get_snapshot_at_frame(start_us, end_us)
    return manipulate_actor_poses(snapshot) if options.demo_actor_transform else snapshot
