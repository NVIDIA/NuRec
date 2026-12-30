# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the preparation/training boundary, independent of GEM-X."""

from dataclasses import replace

import numpy as np
import pytest

from nurec.utils.body_data import BodyTrack


def make_track(times=(100, 200), frames=(0, 1), segments=(0, 0)):
    count = len(times)
    return BodyTrack(
        track_id="actor/原始..id",
        camera_id="camera_front_wide_120fov",
        timestamps_us=np.array(times, dtype=np.int64),
        frame_indices=np.array(frames, dtype=np.int64),
        segment_ids=np.array(segments, dtype=np.int64),
        joint_names=("Hips", "HeadEnd"),
        joint_parents=np.array([-1, 0], dtype=np.int64),
        joints_world=np.zeros((count, 2, 3)),
        joints_camera=np.ones((count, 2, 3)),
        joint_rotations_world=np.broadcast_to(np.eye(3), (count, 2, 3, 3)).copy(),
        vertices_world=np.broadcast_to(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), (count, 3, 3)).copy(),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        detector_scores=np.full((count, 2), 0.8),
        projection_valid=np.ones((count, 2), dtype=bool),
        crop_valid=np.ones((count, 2), dtype=bool),
    )


def test_missing_prompts_must_be_explicit_segment_boundaries():
    with pytest.raises(ValueError, match="missing source frames"):
        make_track((100, 300), (0, 2), (0, 0))


def test_nonfinite_final_geometry_is_rejected():
    track = make_track()
    invalid = track.vertices_world.copy()
    invalid.flat[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        replace(track, vertices_world=invalid)


def test_scaled_joint_gauges_are_rejected():
    track = make_track()
    with pytest.raises(ValueError, match="proper rotation"):
        replace(track, joint_rotations_world=track.joint_rotations_world * 1.1)
