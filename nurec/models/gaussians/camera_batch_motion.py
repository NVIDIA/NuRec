# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera-indexed rolling-shutter track interpolation for inference.

CPU metadata identifies each camera's time window and ray grid. GPU kernels
cull, estimate timestamps and interpolate all camera/track pairs together.
"""

from __future__ import annotations

import math

from typing import TYPE_CHECKING, cast

import torch

from ncore.data import ShutterType
from nurec.models.gaussians.collect.collector_slang import CollectorFunction, SlangGaussianParameterCollector
from nurec.models.gaussians.gaussians_model import BaseGaussianModel
from nurec.utils.camera_batch_metadata import CameraBatchParameterCache, get_camera_batch_metadata
from nurec.utils.tensor_views import cat_views_or_copy


if TYPE_CHECKING:
    from nurec.models.gaussians.collect import TracksFrustumCullData
    from nurec.models.gaussians.gaussians_model import RigidGaussianModel
    from nurec.utils.batch import RenderingData


def _prepare_motion_metadata(owner, rendering_data, frustum_culls, windows, prepared_metadata, n_tracks, device):
    """Validate ray grids and prepare this call's motion sampling rows on the render device.

    Each int64 row records pixel offset, resolution, sampling strides, exposure
    bounds, default query time, duration and validity flags. Existing invocation metadata
    is reused only when its ray sampling and frustum-margin contract matches.
    """
    batch_size = len(rendering_data)
    stride = owner.tracks_timestamp_estimation_ray_stride if not owner.training else 1
    row_stride = math.isqrt(stride)
    col_stride = -(-stride // row_stride)
    global_shutters = tuple(
        not owner.training
        and bool(rd.sensor_model_parameters)
        and getattr(rd.sensor_model_parameters[0], "shutter_type", None) == ShutterType.GLOBAL
        for rd in rendering_data
    )
    estimate_ray_times = tuple(
        rd.rays_timestamps_us is not None and not global_shutter
        for rd, global_shutter in zip(rendering_data, global_shutters, strict=True)
    )
    prepared_motion = (
        prepared_metadata is not None
        and stride in prepared_metadata.motion_tables
        and all(frustum is not None and frustum.margin_rad == math.radians(5.0) for frustum in frustum_culls)
        and prepared_metadata.motion_global_shutters == global_shutters
        and all(
            global_shutter or rd.rays_timestamps_us is not None
            for rd, global_shutter in zip(rendering_data, global_shutters, strict=True)
        )
    )
    metadata_values = []
    margins = []
    ray_offset = 0
    max_sampled_rays = 0
    for rd, frustum, (start, end), global_shutter, estimate_ray_time in zip(
        rendering_data, frustum_culls, windows, global_shutters, estimate_ray_times, strict=True
    ):
        if rd.rays.ndim != 4 or rd.rays.shape[0] != 1 or rd.rays.shape[-1] != 6:
            raise ValueError("Camera motion expects a single H-by-W ray grid per camera.")
        height, width = rd.rays.shape[1:3]
        if frustum is not None and (
            frustum.rays.data_ptr() != rd.rays.data_ptr()
            or frustum.rays_height != height
            or frustum.rays_width != width
        ):
            raise ValueError("Camera frustum culling must reference that camera's full ray grid.")
        if not prepared_motion:
            metadata_values.append(
                [
                    ray_offset,
                    width,
                    height,
                    row_stride,
                    col_stride,
                    start,
                    end,
                    start if global_shutter else (start + end) // 2,
                    end - start,
                    int(frustum is not None),
                    int(estimate_ray_time),
                ]
            )
            margins.append(frustum.margin_rad if frustum is not None else 0.0)
        ray_offset += height * width
        max_sampled_rays = max(max_sampled_rays, -(-height // row_stride) * -(-width // col_stride))
    if ray_offset > torch.iinfo(torch.int32).max or batch_size * n_tracks > torch.iinfo(torch.int32).max:
        raise ValueError("Camera motion batch exceeds the supported 32-bit indexing range.")
    if prepared_motion:
        metadata = prepared_metadata.motion_tables[stride]
        frustum_margins = prepared_metadata.motion_margins
    else:
        metadata = torch.tensor(metadata_values, dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)
        frustum_margins = torch.tensor(margins, dtype=torch.float32, pin_memory=True).to(device, non_blocking=True)

    return metadata, frustum_margins, max_sampled_rays, any(estimate_ray_times)


def _pack_motion_rays(rendering_data, device):
    """Return flattened rays and timestamps, aliasing adjacent batch storage when possible.

    Missing timestamp grids use zero placeholders that the validity flags keep
    kernels from reading. Both returned tensors retain their backing allocations.
    """
    # RayBundle already packs compatible cameras into adjacent storage.
    # Reuse it directly; independent or reordered grids retain one batch copy.
    # Missing timestamp grids are never read; motion metadata supplies their default query time.
    with torch.cuda.nvtx.range("GaussiansComposite/camera_batch/motion/ray_views"):
        rays = cat_views_or_copy([rd.rays.reshape(-1, 6) for rd in rendering_data]).contiguous()
        timestamp_parts = []
        placeholder = None
        for rd in rendering_data:
            if rd.rays_timestamps_us is None:
                if placeholder is None:
                    placeholder = torch.zeros(1, dtype=torch.int64, device=device)
                timestamp_parts.append(placeholder.expand(rd.rays.numel() // 6))
            else:
                timestamp_parts.append(rd.rays_timestamps_us.reshape(-1))
        ray_timestamps = cat_views_or_copy(timestamp_parts).contiguous()
    return rays, ray_timestamps


def _estimate_track_times(
    module, rendering_data, motion_data, metadata, frustum_margins, max_sampled_rays, *, estimate_timestamps
):
    """Accumulate per-view/per-track ray-time offsets after independent frustum culling.

    Return int64 [views*tracks,2]: summed (ray timestamp - default query time)
    offsets in microseconds, and hit counts. Views without timestamp rays and
    global-shutter views retain zero counts and use their default query time.
    """
    tracks_poses, tracks_timestamps, tracks_packinfo, cuboid_dims, _ = motion_data
    batch_size, n_tracks = len(rendering_data), tracks_packinfo.shape[0]
    total_tracks = batch_size * n_tracks
    device = tracks_poses.device
    sums = torch.zeros((total_tracks, 2), device=device, dtype=torch.int64)
    if estimate_timestamps:
        rays, ray_timestamps = _pack_motion_rays(rendering_data, device)
        active_indices = torch.empty(total_tracks, device=device, dtype=torch.int32)
        active_count = torch.zeros(batch_size, device=device, dtype=torch.int32)
        module.build_active_tracks_indices_camera_batch.fn_handle(
            (128, 1, 1),
            (-(-n_tracks // 128), batch_size, 1),
            active_indices,
            active_count,
            tracks_poses,
            tracks_timestamps,
            tracks_packinfo,
            cuboid_dims,
            rays,
            metadata,
            frustum_margins,
        )
        timestamp_blocks = max(1, min(n_tracks * -(-max_sampled_rays // 256), 2048))
        module.estimate_tracks_timestamps_camera_batch.fn_handle(
            (256, 1, 1),
            (timestamp_blocks, batch_size, 1),
            sums,
            rays,
            ray_timestamps,
            tracks_poses,
            tracks_timestamps,
            tracks_packinfo,
            cuboid_dims,
            active_indices,
            active_count,
            metadata,
            timestamp_blocks,
        )

    return sums


def _static_track_states(tracks_poses, n_tracks, batch_size, windows, prepared_metadata):
    """Broadcast fixed track poses while keeping per-view exposure midpoints in microseconds."""
    device = tracks_poses.device
    expected = 2 * n_tracks
    if tracks_poses.shape[0] != expected:
        raise ValueError(
            "Static interpolation requires two pose samples per owner track: "
            f"expected {expected} poses for {n_tracks} tracks, got {tracks_poses.shape[0]}"
        )
    midpoints = (
        prepared_metadata.frame_timestamps_us
        if prepared_metadata is not None
        else torch.tensor(
            [(start + end) // 2 for start, end in windows],
            dtype=torch.int64,
            pin_memory=device.type == "cuda",
        ).to(device, non_blocking=True)
    )
    return (
        tracks_poses[None, ::2].expand(batch_size, -1, -1),
        torch.ones((batch_size, n_tracks), device=device, dtype=torch.bool),
        midpoints[:, None].expand(-1, n_tracks),
    )


def _interpolate_track_states(owner, module, motion_data, metadata, sums, batch_size, parameter_cache):
    """Resolve track poses/visibility using this call's ray estimates and split-clip boundaries.

    Outputs are [views,tracks,7] float32 poses, [views,tracks] bool keep flags,
    and int64 microsecond timestamps on the input track device.
    """
    tracks_poses, tracks_timestamps, tracks_packinfo, _, max_gap = motion_data
    device, n_tracks = tracks_poses.device, tracks_packinfo.shape[0]
    total_tracks = batch_size * n_tracks
    poses = torch.empty((total_tracks, 7), device=device, dtype=torch.float32)
    keep = torch.empty(total_tracks, device=device, dtype=torch.bool)
    timestamps = torch.empty(total_tracks, device=device, dtype=torch.int64)
    fetcher = module.CameraBatchTimestampsFetcher(
        sums_and_counts=sums, camera_metadata=metadata, tracks_per_camera=n_tracks
    )
    module.interpolate_tracks_poses_camera_batch.fn_handle(
        (512, 1, 1),
        (-(-total_tracks // 512), 1, 1),
        total_tracks,
        CollectorFunction._fwd_param_raw(poses),
        keep,
        timestamps,
        CollectorFunction._fwd_param_raw(tracks_poses),
        tracks_timestamps,
        (
            parameter_cache.repeat_rows("motion_packinfo", tracks_packinfo, batch_size)
            if parameter_cache is not None
            else tracks_packinfo.repeat(batch_size, 1)
        ),
        fetcher,
        (
            parameter_cache.repeat_rows("motion_max_gap", max_gap, batch_size)
            if parameter_cache is not None
            else max_gap.repeat(batch_size)
        ),
    )
    poses = poses.view(batch_size, n_tracks, 7)
    keep = keep.view(batch_size, n_tracks)
    timestamps = timestamps.view(batch_size, n_tracks)
    if owner._split_boundary_track_indices.numel() > 0:
        default_timestamps = metadata[:, 7:8]
        boundary_inside = (default_timestamps >= owner._split_internal_start_timestamps_us[None]) & (
            default_timestamps < owner._split_internal_end_timestamps_us[None]
        )
        keep[:, owner._split_boundary_track_indices] &= boundary_inside
    return poses, keep, timestamps


@torch.no_grad()
@torch.cuda.nvtx.range("GaussiansComposite/camera_batch/motion")
def interpolate_camera_batch(
    owner: RigidGaussianModel,
    rendering_data: list[RenderingData],
    motion_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    frustum_culls: list[TracksFrustumCullData | None],
    parameter_cache: CameraBatchParameterCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return poses, visibility and resolved timestamps with leading camera axis.

    Track tables remain shared. Per-camera SE(3), shutter timing, temporal culling,
    sampled rays, frustum margins and endpoint tolerances retain their scalar
    meanings. This inference-only helper does not alter interpolation for training
    or the individual-camera renderer.
    """
    if not rendering_data or len(rendering_data) != len(frustum_culls):
        raise ValueError("Camera motion requires matching nonempty camera and frustum lists.")
    tracks_poses, tracks_timestamps, tracks_packinfo, cuboid_dims, max_gap = (
        tensor.contiguous() for tensor in motion_data
    )
    device = tracks_poses.device
    batch_size = len(rendering_data)
    n_tracks = tracks_packinfo.shape[0]
    prepared_metadata = get_camera_batch_metadata(rendering_data)
    windows = (
        prepared_metadata.frame_windows_cpu
        if prepared_metadata is not None
        else [BaseGaussianModel.get_frame_window(rd) for rd in rendering_data]
    )
    if n_tracks == 0:
        return (
            torch.empty((batch_size, 0, 7), device=device, dtype=torch.float32),
            torch.empty((batch_size, 0), device=device, dtype=torch.bool),
            torch.empty((batch_size, 0), device=device, dtype=torch.int64),
        )
    if owner.is_static:
        return _static_track_states(tracks_poses, n_tracks, batch_size, windows, prepared_metadata)

    metadata, frustum_margins, max_sampled_rays, estimate_timestamps = _prepare_motion_metadata(
        owner, rendering_data, frustum_culls, windows, prepared_metadata, n_tracks, device
    )
    # Camera-batched motion is selected only for the Slang collection backend.
    module = cast(SlangGaussianParameterCollector, owner.collector)._get_default_slang_module()
    sums = _estimate_track_times(
        module,
        rendering_data,
        (tracks_poses, tracks_timestamps, tracks_packinfo, cuboid_dims, max_gap),
        metadata,
        frustum_margins,
        max_sampled_rays,
        estimate_timestamps=estimate_timestamps,
    )
    return _interpolate_track_states(
        owner,
        module,
        (tracks_poses, tracks_timestamps, tracks_packinfo, cuboid_dims, max_gap),
        metadata,
        sums,
        batch_size,
        parameter_cache,
    )
