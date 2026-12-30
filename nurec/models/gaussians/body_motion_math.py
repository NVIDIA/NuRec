# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical helpers for body mesh and Shape-of-Motion initialization."""

import numpy as np

from scipy.spatial import cKDTree


def segment_pose_rows(times, start, end):
    """Use in-segment observations, or borrow the nearest same-parent pose."""
    times = np.asarray(times)
    rows = np.flatnonzero((times >= start) & (times <= end))
    if len(times) and not len(rows):
        distance = np.maximum(start - times, 0) + np.maximum(times - end, 0)
        rows = np.array([int(np.argmin(distance))], dtype=np.int64)
    return rows


def sample_surface(vertices, faces, count, rng, shell_std_m):
    """Area-uniform barycentric sampling, followed by bounded normal jitter."""
    triangles = vertices[faces]
    crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(crosses, axis=-1)
    if not np.isfinite(areas).all() or areas.sum() <= 0 or count < 1 or shell_std_m < 0:
        raise ValueError("Invalid mesh, point count or shell width")
    selected = rng.choice(len(faces), count, p=areas / areas.sum())
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, 0])
    bary = np.column_stack((1 - root, root * (1 - uv[:, 1]), root * uv[:, 1]))
    surface = np.einsum("ni,nij->nj", bary, triangles[selected])
    normals = crosses[selected] / areas[selected, None]
    offsets = np.clip(rng.normal(0, shell_std_m, count), -2 * shell_std_m, 2 * shell_std_m)
    return surface + normals * offsets[:, None], surface


def initial_radii(positions):
    """Canonical isotropic sizes: mean three-neighbor spacing, robust clamp."""
    if len(positions) < 2:
        return np.full((len(positions), 1), 0.02)
    distance = cKDTree(positions).query(positions, k=min(4, len(positions)))[0][:, 1:].mean(-1)
    return np.clip(distance, max(1e-4, np.quantile(distance, 0.05)), max(1e-4, np.quantile(distance, 0.95)))[:, None]


def interpolation_weights(timestamps, knot_times):
    """Match MotionBasisResidualField's uniform-time linear interpolation."""
    times = np.asarray(timestamps, dtype=np.float64)
    fraction = np.clip((times - knot_times[0]) / max(1.0, knot_times[-1] - knot_times[0]), 0, 1)
    u = fraction * (len(knot_times) - 1)
    return np.maximum(1 - np.abs(u[:, None] - np.arange(len(knot_times))), 0)


def decode_rotation6d(value):
    rows = value.reshape(*value.shape[:-1], 2, 3) + np.eye(3)[:2]
    first = rows[..., 0, :] / np.maximum(np.linalg.norm(rows[..., 0, :], axis=-1, keepdims=True), 1e-12)
    second = rows[..., 1, :] - (first * rows[..., 1, :]).sum(-1, keepdims=True) * first
    second /= np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-12)
    return np.stack((first, second, np.cross(first, second)), axis=-2)


def fit_motion(times, positions, orientations, knot_times, holds):
    """Fit uniform knots with first-pose identity and segment-local pose holds.

    Holds are ordered (start, end, observation_row) tuples and must cover any
    interval between the first knot and the first observation.
    Tie every knot cell intersecting a hold. This can extend holds into adjacent
    observations by one cell; overlapping cells retain the earlier pose, with
    canonical identity taking priority. Holds are in cuboid-local coordinates.
    """
    tied = np.zeros(len(knot_times) - 1, dtype=bool)
    held_cells = []
    for start, end, row in holds:
        lower = max(0, int(np.searchsorted(knot_times, start, side="right")) - 1)
        upper = min(len(knot_times) - 1, int(np.searchsorted(knot_times, end, side="left")))
        tied[lower:upper] = True
        held_cells.append((lower, row))
    inverse = np.r_[0, np.cumsum(~tied)]
    grouping = np.eye(int(inverse.max()) + 1)[inverse]
    weights = interpolation_weights(times, knot_times)
    reference = weights[0]
    # The first observation is at the first knot or within the leading hold.
    fixed = {int(np.argmax(reference @ grouping)): 0}
    for lower, row in held_cells:
        fixed.setdefault(int(inverse[lower]), row)
    free = np.array([i for i in range(grouping.shape[1]) if i not in fixed], dtype=np.int64)
    smooth = np.diff(np.eye(len(knot_times)), n=2, axis=0)
    design = np.concatenate((weights @ grouping, 1e-3 * smooth @ grouping))

    def solve(target):
        flat = target.reshape(len(times), -1)
        rhs = np.concatenate((flat, np.zeros((len(smooth), flat.shape[1]))))
        values = np.zeros((grouping.shape[1], flat.shape[1]))
        for group, row in fixed.items():
            values[group] = flat[row]
        if len(free):
            values[free] = np.linalg.lstsq(design[:, free], rhs - design @ values, rcond=None)[0]
        return (grouping @ values).reshape(len(knot_times), *target.shape[1:])

    relative = orientations @ orientations[0].swapaxes(-1, -2)
    rotation_targets = (relative[..., :2, :] - np.eye(3)[:2]).reshape(len(times), -1, 6)
    rotation_targets[0] = 0
    rotations = solve(rotation_targets)
    fitted_rotations = decode_rotation6d(np.einsum("tk,kbd->tbd", weights, rotations))
    anchors = positions[0]
    translation_targets = positions - np.einsum("tbij,bj->tbi", fitted_rotations, anchors)
    translation_targets[0] = 0
    translations = solve(translation_targets)
    if not all(np.isfinite(x).all() for x in (rotations, translations)):
        raise ValueError("Nonfinite fitted motion")
    return rotations, translations, anchors
