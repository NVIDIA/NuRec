# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Initialize tracked geometry from the body collection.

Tracks without body observations use the configured native fallback.
"""

from __future__ import annotations

import hashlib
import logging

from dataclasses import dataclass

import numpy as np
import point_cloud_utils as pcu
import torch

from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from torch import nn

from nurec.datasets.summary import DataSourceSummary
from nurec.datasets.track_split import TrackSplitResolver
from nurec.datasets.tracks import CuboidTracks
from nurec.models.gaussians.body_motion_math import (
    fit_motion,
    initial_radii,
    sample_surface,
    segment_pose_rows,
)
from nurec.models.gaussians.initializations import BaseInitialization, DynamicTracksInitialization
from nurec.utils.body_data import BodyTrack
from nurec.utils.types import FrameConversion, PointCloud


log = logging.getLogger(__name__)
JOINT_NAMES = (
    "LeftFoot",
    "RightFoot",
    "LeftShin",
    "RightShin",
    "LeftLeg",
    "RightLeg",
    "LeftHand",
    "RightHand",
    "LeftForeArm",
    "RightForeArm",
    "Chest",
    "HeadEnd",
)
FIELDS = ("positions", "rotations", "scales", "densities", "features_albedo", "features_specular")


@dataclass(frozen=True)
class BodySegmentSeed:
    track: BodyTrack
    source_row: int
    canonical_pose: np.ndarray
    rotations: np.ndarray
    translations: np.ndarray
    anchors: np.ndarray


def interpolate_cuboids(tracks, index, times):
    """Same linear translation / quaternion SLERP as the native rigid path."""
    offset, count = tracks.tracks_packinfo[index].cpu().tolist()
    stamps = tracks.tracks_timestamps_us[offset : offset + count].cpu().numpy()
    poses = tracks.tracks_poses.matrix()[offset : offset + count].cpu().numpy().astype(np.float64)
    query = np.clip(np.asarray(times) - stamps[0], 0, stamps[-1] - stamps[0])
    local_times = stamps - stamps[0]
    if count == 1:
        return np.broadcast_to(poses[0], (len(query), 4, 4)).copy()
    result = np.broadcast_to(np.eye(4), (len(query), 4, 4)).copy()
    result[:, :3, :3] = Slerp(local_times, Rotation.from_matrix(poses[:, :3, :3]))(query).as_matrix()
    for axis in range(3):
        result[:, axis, 3] = np.interp(query, local_times, poses[:, axis, 3])
    return result


def parent_sample_poses(tracks, index, times, sibling_indices):
    """Use the source-time sibling pose when borrowing an endpoint mesh.

    Clamping an outside observation to this child's endpoint would retain the
    parent's world displacement inside its canonical geometry. Localize at the
    observation's own parent pose, then let the target child carry that geometry.
    """
    result = np.empty((len(times), 4, 4), dtype=np.float64)
    selected = []
    for timestamp in times:
        candidates = []
        for sibling in sibling_indices:
            offset, count = tracks.tracks_packinfo[sibling].cpu().tolist()
            start, end = tracks.tracks_timestamps_us[[offset, offset + count - 1]].cpu().tolist()
            distance = max(start - int(timestamp), 0) + max(int(timestamp) - end, 0)
            candidates.append((distance, sibling != index, sibling))
        selected.append(min(candidates)[2])
    selected = np.asarray(selected)
    for sibling in np.unique(selected):
        rows = np.flatnonzero(selected == sibling)
        result[rows] = interpolate_cuboids(tracks, int(sibling), np.asarray(times)[rows])
    return result


def initial_affinity_logits(positions: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """The established SoM spatial prior, stored as trainable softmax logits.

    Keep torch.cdist's default computation path: changing this to direct
    subtraction changes the legacy initialization under TF32.
    """
    return 10.0 * torch.exp(-torch.cdist(positions, anchors))


def color_surface(source, vertices_world, faces, surface_world, timestamp):
    """Use closest RGB cameras with mesh self-occlusion and ego-mask checks.

    Unseen points receive the nearest observed surface color.
    """
    # Absolute source coordinates may be ECEF. Keep projection in float64 and
    # recenter before PCU's float32 rays so centimetre geometry remains resolved.
    world_surface = np.asarray(surface_world, dtype=np.float64)
    origin = np.asarray(vertices_world, dtype=np.float64).mean(axis=0)
    vertices = np.ascontiguousarray(np.asarray(vertices_world, dtype=np.float64) - origin, dtype=np.float32)
    surface = np.ascontiguousarray(world_surface - origin, dtype=np.float32)
    intersector = pcu.RayMeshIntersector(vertices, np.ascontiguousarray(faces, dtype=np.int32))
    colors = np.full((len(surface), 3), 127, dtype=np.uint8)
    best = np.full(len(surface), np.inf)
    for camera_id, sensor in source.camera_sensors.items():
        index = sensor.get_closest_frame_index(int(timestamp))
        if index not in source.camera_frame_ranges[camera_id]:
            continue
        camera_times = np.asarray(sensor.frames_timestamps_us[index])
        if abs(int(camera_times[-1]) - int(timestamp)) > 50_000:
            continue
        poses = sensor.get_frames_T_source_sensor("world", index, frame_timepoint=None)
        projection = source.camera_models[camera_id].world_points_to_image_points_shutter_pose(
            torch.from_numpy(world_surface), poses[0], poses[1], return_valid_indices=True
        )
        ids = np.asarray(projection.valid_indices, dtype=np.int64)
        pixels = np.asarray(projection.image_points).astype(np.int64)
        if not len(ids):
            continue
        center = np.asarray(np.linalg.inv(poses[1])[:3, 3] - origin, dtype=np.float32)
        directions = np.ascontiguousarray(surface[ids] - center)
        distance = np.linalg.norm(directions, axis=-1)
        directions /= np.maximum(distance[:, None], 1e-8)
        # PCU's shared (3,) origin path is unreliable for batched rays in the
        # pinned runtime; give every ray an explicit contiguous origin.
        origins = np.ascontiguousarray(np.broadcast_to(center, directions.shape))
        hit, _, depth = intersector.intersect_rays(origins, directions)
        visible = (hit >= 0) & (np.abs(depth - distance) < 0.015)
        mask = source.cameras_valid_pixels_ego_masks[camera_id].unpacked()
        visible &= np.asarray(mask)[pixels[:, 1], pixels[:, 0]]
        footprint = np.asarray(source.cameras_all_footprints[camera_id])[pixels[:, 1], pixels[:, 0]] * distance
        take = visible & (footprint < best[ids])
        image = source.decode_image_cpu(sensor.get_frame_handle(index))
        colors[ids[take]] = image[pixels[take, 1], pixels[take, 0], :3]
        best[ids[take]] = footprint[take]
    observed = np.isfinite(best)
    if not observed.any():
        log.warning("No visible body surface colors at %s; using neutral colors", timestamp)
    if observed.any() and not observed.all():
        nearest = cKDTree(surface[observed]).query(surface[~observed])[1]
        colors[~observed] = colors[observed][nearest]
    return colors


def prepare_body_segment(
    track: BodyTrack,
    cuboid_tracks: CuboidTracks,
    index: int,
    sibling_indices: list[int],
    world_to_nurec,
    *,
    knot_period_us: int,
) -> BodySegmentSeed | None:
    """Plan a child independently, preserving source-time parent localization."""
    offset, count = cuboid_tracks.tracks_packinfo[index].cpu().tolist()
    start, end = cuboid_tracks.tracks_timestamps_us[[offset, offset + count - 1]].cpu().tolist()
    rows = segment_pose_rows(track.timestamps_us, start, end)
    if not len(rows):
        return None

    sample_times = track.timestamps_us[rows]
    outside_segment = not start <= int(sample_times[0]) <= end
    poses = parent_sample_poses(cuboid_tracks, index, sample_times, sibling_indices)
    fit_times = np.array([start], dtype=np.int64) if outside_segment else sample_times
    selected = [track.joint_names.index(name) for name in JOINT_NAMES]
    positions_world = track.joints_world[rows][:, selected]
    normalized = world_to_nurec.transform_points(positions_world.reshape(-1, 3)).reshape(positions_world.shape)
    local_joints = np.einsum("tji,tbj->tbi", poses[:, :3, :3], normalized - poses[:, None, :3, 3])
    local_rotations = (
        poses[:, None, :3, :3].swapaxes(-1, -2)
        @ world_to_nurec.matrix[:3, :3]
        @ track.joint_rotations_world[rows][:, selected]
    )
    knots = max(2, int(np.ceil((end - start) / knot_period_us)) + 1)
    knot_times = np.linspace(start, end, knots)
    source_row = int(rows[0])
    gap_rows = np.flatnonzero((np.diff(track.frame_indices[rows]) != 1) | (np.diff(track.segment_ids[rows]) != 0))
    holds = [(fit_times[row], fit_times[row + 1], int(row)) for row in gap_rows]
    if fit_times[0] > start:
        holds.insert(0, (start, fit_times[0], 0))
    if fit_times[-1] < end:
        holds.append((fit_times[-1], end, len(fit_times) - 1))
    rotations, translations, anchors = fit_motion(fit_times, local_joints, local_rotations, knot_times, holds)
    return BodySegmentSeed(track, source_row, poses[0], rotations, translations, anchors)


class BodyTracksInitialization(DynamicTracksInitialization):
    """Pose/mesh seeds for supported segments, native fallback for remaining tracks."""

    @torch.no_grad()
    def initialize_from_datasource(
        self, datasource: DataSourceSummary, cuboid_tracks: CuboidTracks | None = None, **kwargs
    ) -> None:
        if cuboid_tracks is None or self.gaussian_config.name != "motion-basis-deformable-gaussians":
            raise ValueError("body-tracks initialization requires motion-basis-deformable-gaussians representation")
        if self.gaussian_config.motion_basis.num_bases != len(JOINT_NAMES):
            raise ValueError(f"Body initialization requires exactly {len(JOINT_NAMES)} motion bases")
        fallback_initializer = self.config.get("body_fallback_initializer", "lidar-dynamic-tracks")
        if fallback_initializer not in ("lidar-dynamic-tracks", "camera-dynamic-tracks"):
            raise ValueError(f"Unsupported body fallback initializer: {fallback_initializer}")
        points_per_segment = self.config.body_points_per_segment
        shell_std = self.config.body_shell_std_m
        total_limit = self.config.body_total_point_limit
        if points_per_segment < 1 or total_limit < 1 or not np.isfinite(shell_std) or shell_std < 0:
            raise ValueError("Body points/budget must be positive and normal jitter must be finite and nonnegative")
        if self.config.scale_multiplier <= 0:
            raise ValueError("Body initialization requires a positive scale multiplier")

        source = datasource.datasource
        world_to_nurec = FrameConversion(matrix=source.world_to_nurec.matrix.astype(np.float64))
        # The composite and split metadata use IDs without the source suffix.
        # Keep original identities in storage and normalize only this lookup.
        tracks: dict[str, BodyTrack] = {}
        for source_id, track in datasource.get_body_tracks().items():
            native_id = DataSourceSummary._clean_track_id_str(source_id)
            if native_id in tracks:
                raise ValueError(f"Ambiguous body track ID {native_id!r}: multiple source tracks normalize to it")
            tracks[native_id] = track
        resolver = TrackSplitResolver(datasource.get_track_split_metadata())
        siblings: dict[str, list[int]] = {}
        for index, name in enumerate(cuboid_tracks.tracks_id):
            siblings.setdefault(resolver.to_parent_track_id(name), []).append(index)
        eligible: dict[int, BodySegmentSeed] = {}
        for index, name in enumerate(cuboid_tracks.tracks_id):
            parent = resolver.to_parent_track_id(name)
            track = tracks.get(parent)
            if track is None:
                continue
            seed = prepare_body_segment(
                track,
                cuboid_tracks,
                index,
                siblings[parent],
                world_to_nurec,
                knot_period_us=self.gaussian_config.motion_basis.knot_period_us,
            )
            if seed is not None:
                eligible[index] = seed

        parts: dict[str, list[torch.Tensor]] = {key: [] for key in FIELDS}
        ids = []
        fallback = [index for index in range(cuboid_tracks.n_tracks) if index not in eligible]
        if fallback:
            # This budget controls only the fallback pool. Mesh seeds are never
            # downsampled by the legacy 300k fallback cap.
            fallback_config = self.config.copy()
            fallback_config.name = fallback_initializer
            fallback_config.num_point_cloud_points_in_layer = int(self.config.get("body_fallback_point_limit", 300_000))
            if fallback_config.num_point_cloud_points_in_layer < 1:
                raise ValueError("Body fallback budget must be positive")
            baseline = DynamicTracksInitialization(
                fallback_config,
                self.gaussian_config,
                self.trainer_config,
                self.labels_to_ignore,
                self.labels_to_use,
            ).to(self.device)
            baseline.initialize_from_datasource(
                datasource, cuboid_tracks=CuboidTracks.Ops.subset_from_indices(cuboid_tracks, fallback)
            )
            for key in FIELDS:
                parts[key].append(getattr(baseline, key).detach())
            remap = torch.tensor(fallback, dtype=torch.int32, device=self.device)
            ids.append(remap[torch.vstack(baseline.gaussian_cuboid_ids).long()])
            del baseline

        offset = ids[0].numel() if fallback else 0
        requested = offset + len(eligible) * points_per_segment

        def retained(end):
            # Round cumulative counts so segment quotas add up to the exact cap.
            return end if requested <= total_limit else (end * total_limit + requested // 2) // requested

        if fallback and requested > total_limit:
            # Group by segment and shuffle within each group before taking its proportional share.
            rng = np.random.default_rng(self.config.get("body_seed", 123))
            order = np.lexsort((rng.random(offset), ids[0].flatten().cpu().numpy()))
            keep = np.diff(retained(np.arange(offset + 1, dtype=np.int64))).astype(bool)
            rows = torch.as_tensor(np.sort(order[keep]), device=self.device)
            ids[0] = ids[0][rows]
            for chunks in parts.values():
                chunks[0] = chunks[0][rows]

        self.body_motion: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for index, seed in eligible.items():
            count = retained(offset + points_per_segment) - retained(offset)
            offset += points_per_segment
            self.body_motion[index] = seed.rotations, seed.translations, seed.anchors
            if count == 0:
                continue
            track = seed.track
            world_mesh = np.asarray(track.vertices_world[seed.source_row], dtype=np.float64)
            random_seed = int.from_bytes(
                hashlib.sha256(
                    f"{self.config.get('body_seed', 123)}:{cuboid_tracks.tracks_id[index]}".encode()
                ).digest()[:8],
                "little",
            )
            points, surface = sample_surface(
                world_mesh, track.faces, count, np.random.default_rng(random_seed), shell_std
            )
            colors = color_surface(source, world_mesh, track.faces, surface, int(track.timestamps_us[seed.source_row]))
            points = world_to_nurec.transform_points(points).reshape(-1, 3)
            points = (points - seed.canonical_pose[:3, 3]) @ seed.canonical_pose[:3, :3]
            tensor = torch.as_tensor(points, dtype=torch.float32, device=self.device)
            radii = torch.as_tensor(initial_radii(points), dtype=torch.float32, device=self.device)
            self.init_from_positions(tensor, observation_scale=radii / self.config.scale_multiplier)
            self.init_additional_buffers(
                PointCloud(xyz_start=tensor, xyz_end=tensor, color=torch.as_tensor(colors, device=self.device))
            )
            for key in FIELDS:
                parts[key].append(getattr(self, key).detach())
            ids.append(torch.full((len(points), 1), index, dtype=torch.int32, device=self.device))
        if not ids:
            raise ValueError("No tracks to initialize")
        for key in FIELDS:
            setattr(self, key, nn.Parameter(torch.cat(parts[key]).contiguous()))
        self.gaussian_cuboid_ids = ids
        if self.get_num_gaussians() > total_limit:
            raise ValueError("Body mesh plus fallback initialization exceeds the total layer point budget")
        log.info(
            "Body initialization: %d body segments, %d fallback segments",
            len(eligible),
            len(fallback),
        )

    @torch.no_grad()
    def initialize_motion_bases(self, model) -> None:
        field = model.motion_basis_field
        for index, (rotations, translations, anchors) in self.body_motion.items():
            offset, count = int(field.track_knot_offsets[index]), int(field.track_num_knots[index])
            if count != len(rotations):
                raise ValueError("Body initializer/model motion knot mismatch")
            field.rotation_6d[offset : offset + count].copy_(torch.as_tensor(rotations).to(field.rotation_6d))
            field.translations[offset : offset + count].copy_(torch.as_tensor(translations).to(field.translations))
            rows = model.gaussian_cuboid_ids == index
            model.motion_basis_coefficients[rows] = initial_affinity_logits(
                model.positions[rows], torch.as_tensor(anchors).to(model.positions)
            )


BaseInitialization.register_to_gaussian_initialization_factory("body-tracks", BodyTracksInitialization)
