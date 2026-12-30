# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact scalar/batched motion parity with independent camera shutter times."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import slangtorch
import torch

from ncore.data import ShutterType
from nurec.libs.slang_gaussians.interface import slang_collector
from nurec.models.gaussians import collect
from nurec.models.gaussians.camera_batch_motion import interpolate_camera_batch
from nurec.models.gaussians.collect.collector_slang import SlangGaussianParameterCollector
from nurec.models.gaussians.gaussians_model import BaseGaussianModel, RigidGaussianModel


_BASE = 1_234_567_890_000_000


def _fixture(*, stride=1, static=False, split=False, missing_timestamps=False, frame_batch=False):
    """Construct independent view inputs and track data for motion parity tests."""
    device = torch.device("cuda")
    module = slangtorch.util.wrapModule(slang_collector)
    collector = SlangGaussianParameterCollector.__new__(SlangGaussianParameterCollector)
    collector.run_validation = True
    collector.layer_handlers = [SimpleNamespace(kernels=[SimpleNamespace(slang_module=module)])]
    owner = SimpleNamespace(
        collector=collector,
        is_static=static,
        training=False,
        tracks_timestamp_estimation_ray_stride=stride,
        config=SimpleNamespace(tracks_timestamp_interpolation_cache=False),
        get_frame_timestamp=BaseGaussianModel.get_frame_timestamp,
        nearest_neighbor_track_for_lidar=False,
        _split_boundary_track_indices=torch.tensor([0, 1] if split else [], device=device, dtype=torch.int64),
        _split_internal_start_timestamps_us=torch.tensor(
            [_BASE, _BASE + 400] if split else [], device=device, dtype=torch.int64
        ),
        _split_internal_end_timestamps_us=torch.tensor(
            [_BASE + 400, _BASE + 1000] if split else [], device=device, dtype=torch.int64
        ),
    )
    poses = []
    times = []
    for track in range(4):
        for sample, timestamp in enumerate([0, 500, 1000]):
            angle = (sample - 1) * (track + 1) * 0.12
            poses.append(
                [
                    (-1.5 + track) + sample * 0.1,
                    (track % 2 - 0.5) * 0.5,
                    4.0 + track,
                    0,
                    0,
                    torch.sin(torch.tensor(angle / 2)).item(),
                    torch.cos(torch.tensor(angle / 2)).item(),
                ]
            )
            times.append(_BASE + timestamp)
    pose_tensor = torch.tensor(poses, dtype=torch.float32, device=device)
    timestamp_tensor = torch.tensor(times, dtype=torch.int64, device=device)
    packinfo = torch.tensor([[0, 3], [3, 3], [6, 3], [9, 3], [12, 0]], device=device, dtype=torch.int32)
    if static:
        pose_tensor = pose_tensor.reshape(4, 3, 7)[:, :2].reshape(8, 7).contiguous()
        timestamp_tensor = timestamp_tensor.reshape(4, 3)[:, :2].reshape(8).contiguous()
        packinfo = torch.tensor([[0, 2], [2, 2], [4, 2], [6, 2]], device=device, dtype=torch.int32)
    motion = (
        pose_tensor,
        timestamp_tensor,
        packinfo,
        torch.tensor([[1.7, 1.5, 2.0]] * len(packinfo), device=device, dtype=torch.float32),
        torch.full((len(packinfo),), 50, device=device, dtype=torch.int64),
    )
    cameras = []
    for index, (height, width, start, end) in enumerate([(9, 13, 120, 480), (7, 11, 450, 970), (8, 14, 980, 1100)]):
        if frame_batch:
            height, width = 9, 13
        yy, xx = torch.meshgrid(
            torch.linspace(-0.6, 0.6, height, device=device),
            torch.linspace(-0.8, 0.8, width, device=device),
            indexing="ij",
        )
        directions = torch.nn.functional.normalize(torch.stack([xx, yy, torch.ones_like(xx)], dim=-1), dim=-1)
        origins = torch.zeros_like(directions)
        origins[..., 0] = index * 0.7
        rays = torch.cat([origins, directions], dim=-1)[None]
        row_times = torch.linspace(start, end, height, device=device).to(torch.int64) + _BASE
        if index == 1:
            row_times = row_times.flip(0)
        ray_times = row_times[None, :, None, None].expand(1, height, width, 1).contiguous()
        cameras.append(
            SimpleNamespace(
                rays=rays,
                rays_timestamps_us=None if missing_timestamps and index == 1 else ray_times,
                timestamps_startend_us_cpu=torch.tensor([[_BASE + start, _BASE + end]], dtype=torch.int64),
                sensor_model_parameters=None,
                rays_timestamp_layout=None,
                h=height,
                w=width,
            )
        )
    return owner, cameras, motion


def _frustums(cameras, enabled):
    """Construct per-view frustum inputs referencing each view's own ray grid."""
    return [
        collect.TracksFrustumCullData(
            rays=rd.rays.view(-1, 6), rays_height=rd.h, rays_width=rd.w, margin_rad=0.02 + index * 0.01
        )
        if enabled
        else None
        for index, rd in enumerate(cameras)
    ]


@pytest.mark.parametrize("frustums", [(True, True), (True, False), (False, True)])
@torch.no_grad()
def test_track_culling_matches_fixed_visibility_for_scalar_and_batch(frustums):
    """Check fixed visibility, time rejection, empty tracks and a keyframe-only intersection."""
    device = torch.device("cuda")
    module = slangtorch.util.wrapModule(slang_collector)
    centers = [
        [(0, 0, 4)] * 3,  # Visible only to the first camera.
        [(20, 0, 4)] * 3,  # Outside both camera frustums.
        [(0, 0, -4)] * 3,  # Behind both cameras.
        [(-8, 0, 4), (0, 0, 4), (-8, 0, 4)],  # Only the interior keyframe enters camera zero.
        [(0, 0, 4)] * 3,  # Outside the exposure's time range.
        [],  # Empty tracks must never be emitted.
        [(4, 0, 4)] * 3,  # Zero-radius sphere tangent to camera zero's right plane.
        [(10, 0, 4)] * 3,  # Visible only to the second camera.
    ]
    poses, timestamps, packinfo = [], [], []
    for track, samples in enumerate(centers):
        packinfo.append([len(poses), len(samples)])
        for sample, center in enumerate(samples):
            poses.append([*center, 0, 0, 0, 1])
            timestamps.append(_BASE + sample * 500 - (2000 if track == 4 else 0))
    poses = torch.tensor(poses, device=device, dtype=torch.float32)
    timestamps = torch.tensor(timestamps, device=device, dtype=torch.int64)
    packinfo = torch.tensor(packinfo, device=device, dtype=torch.int32)
    dimensions = torch.full((8, 3), 0.2, device=device)
    dimensions[6] = 0
    rays, metadata = [], []
    offset = 0
    for index, (height, width) in enumerate([(2, 2), (3, 4)]):
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=device),
            torch.linspace(-1, 1, width, device=device),
            indexing="ij",
        )
        directions = torch.nn.functional.normalize(torch.stack([xx, yy, torch.ones_like(xx)], dim=-1), dim=-1)
        origins = torch.zeros_like(directions)
        origins[..., 0] = index * 10
        rays.append(torch.cat([origins, directions], dim=-1).reshape(-1, 6))
        metadata.append([offset, width, height, 1, 1, _BASE, _BASE + 1000, _BASE + 500, 1000, int(frustums[index]), 1])
        offset += height * width
    margins = torch.zeros(2, device=device)
    batch_indices = torch.full((16,), -1, device=device, dtype=torch.int32)
    batch_counts = torch.zeros(2, device=device, dtype=torch.int32)
    module.build_active_tracks_indices_camera_batch.fn_handle(
        (128, 1, 1),
        (1, 2, 1),
        batch_indices,
        batch_counts,
        poses,
        timestamps,
        packinfo,
        dimensions,
        torch.cat(rays),
        torch.tensor(metadata, device=device, dtype=torch.int64),
        margins,
    )
    for camera, enabled in enumerate(frustums):
        scalar_indices = torch.full((8,), -1, device=device, dtype=torch.int32)
        scalar_count = torch.zeros(1, device=device, dtype=torch.int32)
        if enabled:
            height, width = [(2, 2), (3, 4)][camera]
            module.build_active_tracks_indices_time_frustum.fn_handle(
                (128, 1, 1),
                (1, 1, 1),
                scalar_indices,
                scalar_count,
                poses,
                timestamps,
                packinfo,
                dimensions,
                rays[camera],
                _BASE,
                _BASE + 1000,
                height,
                width,
                0.0,
            )
        else:
            module.build_active_tracks_indices_time_only.fn_handle(
                (128, 1, 1),
                (1, 1, 1),
                scalar_indices,
                scalar_count,
                timestamps,
                packinfo,
                _BASE,
                _BASE + 1000,
            )
        expected = ([0, 3, 6] if camera == 0 else [7]) if enabled else [0, 1, 2, 3, 6, 7]
        actual_scalar = scalar_indices[: scalar_count.item()].sort().values.tolist()
        actual_batch = batch_indices[camera * 8 : camera * 8 + batch_counts[camera].item()].sort().values.tolist()
        assert actual_scalar == expected
        assert actual_batch == expected


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("stride", [1, 7])
@pytest.mark.parametrize("frustum", [False, True])
@pytest.mark.parametrize("missing_timestamps", [False, True])
@torch.no_grad()
def test_motion_matches_scalar_for_camera_times_and_ray_grids(cache, stride, frustum, missing_timestamps):
    """Verify motion matches scalar for camera times and ray grids."""
    owner, cameras, motion = _fixture(stride=stride, missing_timestamps=missing_timestamps)
    owner.config.tracks_timestamp_interpolation_cache = cache
    for rd in cameras:
        rd.rays_timestamp_layout = "rows"
    frustums = _frustums(cameras, frustum)
    expected = [
        RigidGaussianModel._get_interpolated_poses(owner, rd, cull, *motion, False)
        for rd, cull in zip(cameras, frustums, strict=True)
    ]
    result = interpolate_camera_batch(owner, cameras, motion, frustums)
    for i in range(3):
        torch.testing.assert_close(result[i], torch.stack([entry[i] for entry in expected]), rtol=0, atol=0)
    # Camera permutations must only permute the output, including empty tracks
    # and queries clamped beyond a track endpoint.
    order = [2, 0, 1]
    reversed_result = interpolate_camera_batch(owner, [cameras[i] for i in order], motion, [frustums[i] for i in order])
    for i in range(3):
        torch.testing.assert_close(reversed_result[i], result[i][order], rtol=0, atol=0)


@pytest.mark.parametrize("static,split", [(True, False), (False, True)])
@pytest.mark.parametrize("global_shutter", [False, True])
@torch.no_grad()
def test_motion_preserves_static_and_split_boundary_behavior(static, split, global_shutter):
    """Verify motion preserves static and split boundary behavior."""
    owner, cameras, motion = _fixture(static=static, split=split)
    if global_shutter:
        for rd in cameras:
            rd.sensor_model_parameters = [SimpleNamespace(shutter_type=ShutterType.GLOBAL)]
    frustums = _frustums(cameras, True)
    expected = [
        RigidGaussianModel._get_interpolated_poses(owner, rd, cull, *motion, False)
        for rd, cull in zip(cameras, frustums, strict=True)
    ]
    result = interpolate_camera_batch(owner, cameras, motion, frustums)
    for i in range(3):
        torch.testing.assert_close(result[i], torch.stack([entry[i] for entry in expected]), rtol=0, atol=0)


@torch.no_grad()
def test_motion_empty_owner_and_all_global_timestamps():
    """Verify motion empty owner and all global timestamps."""
    owner, cameras, motion = _fixture()
    for rd in cameras:
        rd.rays_timestamps_us = None
    frustums = [None] * len(cameras)
    expected = [RigidGaussianModel._get_interpolated_poses(owner, rd, None, *motion, False) for rd in cameras]
    result = interpolate_camera_batch(owner, cameras, motion, frustums)
    for i in range(3):
        torch.testing.assert_close(result[i], torch.stack([entry[i] for entry in expected]), rtol=0, atol=0)
    empty_motion = tuple(tensor[:0] for tensor in motion)
    result = interpolate_camera_batch(owner, cameras, empty_motion, frustums)
    assert result[0].shape == (3, 0, 7)
    assert result[1].shape == result[2].shape == (3, 0)


@torch.no_grad()
def test_motion_prepared_metadata_and_immutable_parameter_cache_match_fallback(monkeypatch):
    """Verify motion prepared metadata and immutable parameter cache match fallback."""
    import nurec.models.gaussians.camera_batch_motion as motion_module

    from nurec.utils.camera_batch_metadata import (
        CameraBatchFrameSpec,
        CameraBatchParameterCache,
        prepare_camera_batch_metadata,
    )

    owner, cameras, motion = _fixture(stride=7)
    frustums = [
        collect.TracksFrustumCullData(rays=rd.rays.view(-1, 6), rays_height=rd.h, rays_width=rd.w) for rd in cameras
    ]
    expected = interpolate_camera_batch(owner, cameras, motion, frustums)
    specs = [CameraBatchFrameSpec(rd.w, rd.h, *BaseGaussianModel.get_frame_window(rd), 0, -1) for rd in cameras]
    metadata = prepare_camera_batch_metadata([specs], device=torch.device("cuda"), motion_ray_strides=(7,))[0]
    for index, rd in enumerate(cameras):
        rd.camera_batch_metadata, rd.camera_batch_index = metadata, index
    cache = CameraBatchParameterCache()
    first = interpolate_camera_batch(owner, cameras, motion, frustums, parameter_cache=cache)
    # No host tensor construction is needed once per-frame metadata is prepared.
    monkeypatch.setattr(
        motion_module.torch, "tensor", lambda *_args, **_kwargs: pytest.fail("Unexpected metadata upload")
    )
    second = interpolate_camera_batch(owner, cameras, motion, frustums, parameter_cache=cache)
    for original, prepared, reused in zip(expected, first, second, strict=True):
        torch.testing.assert_close(prepared, original, rtol=0, atol=0)
        torch.testing.assert_close(reused, original, rtol=0, atol=0)


@pytest.mark.parametrize("frame_batch", [False, True], ids=["cameras", "frames"])
@pytest.mark.parametrize("global_shutters", [(True, True, True), (True, False, True)], ids=["global", "mixed"])
@pytest.mark.parametrize("missing_timestamps", [False, True])
@pytest.mark.parametrize("preparation", ["none", "uploaded", "cached", "stale"])
@torch.no_grad()
def test_global_shutter_motion_matches_scalar_at_frame_start(
    frame_batch, global_shutters, missing_timestamps, preparation, monkeypatch
):
    """Preserve global frame-start poses, no-hit timestamps and split ownership in camera/frame groups."""
    import nurec.models.gaussians.camera_batch_motion as motion_module

    from nurec.utils.camera_batch_metadata import (
        CameraBatchFrameSpec,
        prepare_cached_camera_batch_metadata,
        prepare_camera_batch_metadata,
    )

    owner, cameras, motion = _fixture(stride=7, split=True, frame_batch=frame_batch)
    # The first exposure [120,480] straddles the outgoing/incoming asset boundary at 300.
    owner._split_internal_start_timestamps_us[1] = _BASE + 300
    owner._split_internal_end_timestamps_us[0] = _BASE + 300
    # This nonempty track is missed by every ray, exercising the default timestamp independently of hits.
    motion[0][9:12, 0] = 100.0
    for rd, global_shutter in zip(cameras, global_shutters, strict=True):
        rd.sensor_model_parameters = [
            SimpleNamespace(shutter_type=ShutterType.GLOBAL if global_shutter else ShutterType.ROLLING_TOP_TO_BOTTOM)
        ]
        if global_shutter:
            if missing_timestamps:
                rd.rays_timestamps_us = None
            else:
                rd.rays_timestamps_us.fill_(BaseGaussianModel.get_frame_window(rd)[0])
    frustums = [
        collect.TracksFrustumCullData(rays=rd.rays.view(-1, 6), rays_height=rd.h, rays_width=rd.w) for rd in cameras
    ]
    expected = [
        RigidGaussianModel._get_interpolated_poses(owner, rd, cull, *motion, False)
        for rd, cull in zip(cameras, frustums, strict=True)
    ]
    if preparation != "none":
        specs = [
            CameraBatchFrameSpec(
                rd.w,
                rd.h,
                *BaseGaussianModel.get_frame_window(rd),
                0,
                -1,
                global_shutter=global_shutter if preparation != "stale" else False,
            )
            for rd, global_shutter in zip(cameras, global_shutters, strict=True)
        ]
        if preparation == "cached":
            metadata = prepare_cached_camera_batch_metadata(
                specs, OrderedDict(), device="cuda", motion_ray_strides=(7,)
            )
        else:
            metadata = prepare_camera_batch_metadata([specs], device="cuda", motion_ray_strides=(7,))[0]
        for index, rd in enumerate(cameras):
            rd.camera_batch_metadata, rd.camera_batch_index = metadata, index
    with monkeypatch.context() as checks:
        if all(global_shutters):
            checks.setattr(
                motion_module,
                "_pack_motion_rays",
                lambda *_args: pytest.fail("Global shutter must bypass ray timestamp estimation"),
            )
        if preparation in ("uploaded", "cached"):
            checks.setattr(
                motion_module.torch,
                "tensor",
                lambda *_args, **_kwargs: pytest.fail("Prepared shutter metadata must not be reuploaded"),
            )
        actual = interpolate_camera_batch(owner, cameras, motion, frustums)
    for index in range(3):
        torch.testing.assert_close(actual[index], torch.stack([entry[index] for entry in expected]), rtol=0, atol=0)
    assert actual[1][0, :2].tolist() == [True, False]
    for index, global_shutter in enumerate(global_shutters):
        if global_shutter:
            # Track 3 has no ray hits, but must still use frame start rather than midpoint.
            assert actual[2][index, 3].item() == BaseGaussianModel.get_frame_window(cameras[index])[0]
