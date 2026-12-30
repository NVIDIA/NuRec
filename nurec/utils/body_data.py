# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final filtered body geometry exchanged through auxiliary data.

Positions use metres; ``*_world`` arrays use the source sequence's world frame.
Preparing these arrays may require a body model; reading them never does. Source
quality flags describe the *unaligned* observation, not its corrected geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class BodyTrack:
    """Final body samples for one original track observed by one camera.

    ``segment_ids`` explicitly identifies contiguous source prompt segments.
    Missing prompts must never be synthesized or removed from this boundary
    information. A track may cover one storage shard or an assembled timeline.
    Stored frame and segment indices belong to the prepared input. Assembly may
    offset them to keep indices increasing, preserving gaps and separating inputs.
    Joint rotation matrices are FK rotation gauges, with scale removed, in source world axes.
    ``crop_valid`` includes both source image bounds and whole-crop visibility.
    """

    STATIC_ARRAYS: ClassVar[tuple[str, ...]] = ("joint_parents", "faces")
    FRAME_ARRAYS: ClassVar[tuple[str, ...]] = (
        "timestamps_us",
        "frame_indices",
        "segment_ids",
        "joints_world",
        "joint_rotations_world",
        "vertices_world",
        "joints_camera",
        "detector_scores",
        "projection_valid",
        "crop_valid",
    )

    track_id: str
    camera_id: str
    timestamps_us: np.ndarray
    frame_indices: np.ndarray
    segment_ids: np.ndarray
    joint_names: tuple[str, ...]
    joint_parents: np.ndarray
    joints_world: np.ndarray
    joint_rotations_world: np.ndarray
    vertices_world: np.ndarray
    faces: np.ndarray
    joints_camera: np.ndarray
    detector_scores: np.ndarray
    projection_valid: np.ndarray
    crop_valid: np.ndarray

    def __post_init__(self) -> None:
        validate_body_track(self)


def validate_body_track(track: BodyTrack) -> None:
    """Reject ambiguous identities, broken topology and invalid final geometry."""
    if not isinstance(track.track_id, str) or not track.track_id:
        raise ValueError("body track_id must be a nonempty source identity")
    if not isinstance(track.camera_id, str) or not track.camera_id:
        raise ValueError("body camera_id must be nonempty")
    for name in BodyTrack.FRAME_ARRAYS + BodyTrack.STATIC_ARRAYS:
        if not isinstance(getattr(track, name), np.ndarray):
            raise ValueError(f"body {name} must be a numpy array")
    times = track.timestamps_us
    if times.ndim != 1 or times.size == 0 or times.dtype != np.int64 or np.any(np.diff(times) <= 0):
        raise ValueError("body timestamps_us must be nonempty, strictly increasing int64 exposure-end timestamps")
    count = len(times)
    joints = len(track.joint_names)
    if joints == 0 or len(set(track.joint_names)) != joints or any(not n for n in track.joint_names):
        raise ValueError("body joint_names must be nonempty and unique")
    for name in ("frame_indices", "segment_ids"):
        value = getattr(track, name)
        if value.shape != (count,) or value.dtype != np.int64 or np.any(value < 0):
            raise ValueError(f"body {name} must contain one nonnegative int64 per frame")
    if np.any(np.diff(track.frame_indices) <= 0) or np.any(np.diff(track.segment_ids) < 0):
        raise ValueError("body frame indices must increase and segment IDs must be monotone")
    if np.any((np.diff(track.frame_indices) != 1) & (np.diff(track.segment_ids) == 0)):
        raise ValueError("body missing source frames must split prompt segments")
    parents = track.joint_parents
    if parents.shape != (joints,) or parents.dtype.kind not in "iu":
        raise ValueError("body joint_parents must contain one integer per joint")
    if np.any(parents < -1) or np.any(parents >= np.arange(joints)) or np.count_nonzero(parents == -1) != 1:
        raise ValueError("body joint hierarchy must have one root and topologically ordered parents")
    vertices = track.vertices_world
    if vertices.ndim != 3 or vertices.shape[0] != count or vertices.shape[2] != 3 or vertices.shape[1] < 3:
        raise ValueError("body vertices_world must have shape (frames, vertices >= 3, 3)")
    faces = track.faces
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0 or faces.dtype.kind not in "iu":
        raise ValueError("body faces must be nonempty integer triangles")
    if np.any(faces < 0) or np.any(faces >= vertices.shape[1]):
        raise ValueError("body faces reference vertices outside the mesh")
    for name, shape in (
        ("joints_world", (count, joints, 3)),
        ("joint_rotations_world", (count, joints, 3, 3)),
        ("joints_camera", (count, joints, 3)),
        ("vertices_world", vertices.shape),
    ):
        value = getattr(track, name)
        if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError(f"body {name} must contain finite floating point geometry of shape {shape}")
    rotations = track.joint_rotations_world.astype(np.float64)
    if not np.allclose(rotations @ rotations.swapaxes(-1, -2), np.eye(3), atol=2e-4, rtol=0) or not np.allclose(
        np.linalg.det(rotations), 1, atol=2e-4, rtol=0
    ):
        raise ValueError("body joint_rotations_world must be proper rotation matrices with scale removed")
    for name in ("projection_valid", "crop_valid"):
        value = getattr(track, name)
        if value.shape != (count, joints) or value.dtype != np.bool_:
            raise ValueError(f"body {name} must contain one boolean per source joint")
    scores = track.detector_scores
    if scores.shape != (count, joints) or scores.dtype.kind != "f" or np.isinf(scores).any():
        raise ValueError("body detector_scores must contain floating point source scores (NaN means unavailable)")
