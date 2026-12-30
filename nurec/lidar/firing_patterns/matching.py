# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Match a frame's returns to the rays of a firing pattern, and find the rays it dropped.

A return matches a ray when both its direction and its in-frame time land close to the ray's:
without time, the passes of a scan that crosses its own path would match each other.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import numpy.typing as npt

from scipy.spatial import cKDTree

from nurec.lidar.firing_patterns.templates import LidarFiringPatternTemplate


def unit(dirs: npt.ArrayLike) -> npt.NDArray[np.float64]:
    d = np.asarray(dirs, dtype=np.float64)
    return d / np.clip(np.linalg.norm(d, axis=1, keepdims=True), 1e-9, None)


def to_deg(chord: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Chord between two unit vectors -> the angle between them, in degrees."""
    return np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)))


def to_chord(angle_deg: float) -> float:
    return 2.0 * np.sin(np.deg2rad(angle_deg) / 2.0)


# Directions closer than this are one direction fired again, e.g. renormalized differently; far
# below any lidar's angular resolution.
SAME_DIRECTION_DEG = 1e-3


def shot_spacing_deg(dirs: npt.NDArray[np.float64], sample: int = 20_000) -> float:
    """Median angle to the nearest other direction, measured from every ``len // sample``-th one.

    A direction fired more than once counts once, its repeats within ``SAME_DIRECTION_DEG`` of
    each other: they are told apart by time.

    Raises:
        ValueError: If every ray shares one direction.
    """
    distinct = np.unique(dirs, axis=0)
    if len(distinct) >= 2:
        probes = distinct[:: max(len(distinct) // sample, 1)]
        chords = cKDTree(distinct).query(probes, k=min(8, len(distinct)))[0]
        # The nearest neighbour further than a repeat; a probe with only repeats in reach has none.
        spacing = np.where(chords > to_chord(SAME_DIRECTION_DEG), chords, np.inf).min(axis=1)
        if np.isfinite(spacing).any():
            return float(np.median(to_deg(spacing[np.isfinite(spacing)])))
    raise ValueError("every ray shares one direction, so there is no shot spacing to match within")


def embed(
    unit_dirs: npt.NDArray[np.float64], offsets_us: npt.ArrayLike, tolerance_deg: float, time_scale_us: float
) -> npt.NDArray[np.float64]:
    """Points where a direction ``tolerance_deg`` off and a time ``time_scale_us`` off are equally far."""
    scale = to_chord(tolerance_deg) / time_scale_us
    return np.column_stack([unit_dirs, np.asarray(offsets_us, dtype=np.float64) * scale])


def time_scale_us(dirs: npt.NDArray[np.float64], offsets_us: npt.NDArray[np.int64], tolerance_deg: float) -> float:
    """Half the shortest time the scan takes to come back to a direction.

    Matching must tell apart two passes of a scan that crosses its own path, but not split one
    ray's repeats.
    """
    pairs = cKDTree(dirs).query_pairs(to_chord(tolerance_deg), output_type="ndarray")
    if len(pairs) == 0:
        return max(float(offsets_us.max()), 1.0)  # never revisits a direction: time costs nothing
    gaps = np.sort(np.abs(offsets_us[pairs[:, 0]] - offsets_us[pairs[:, 1]])).astype(np.float64)
    # A pass doubling back at a turnaround is microseconds apart where a revisit is milliseconds;
    # cut at the widest ratio jump between the two rather than at a fixed percentile. A few pairs
    # still count: a spinning unit's revolution overlaps itself by only a column or two.
    lower = np.maximum(gaps[: max(len(gaps) // 2, 2)], 1.0)
    revisit = gaps[0]
    if len(lower) > 1:
        step = int(np.argmax(np.diff(np.log(lower))))
        if lower[step + 1] > 3.0 * lower[step]:
            revisit = lower[step + 1]
    return max(float(revisit) / 2.0, 1.0)


class RayMatcher:
    """Matches returns to a set of rays, within half their shot spacing: as wide as matching can
    go before it reaches a neighbour."""

    def __init__(self, directions: npt.ArrayLike, offsets_us: npt.ArrayLike):
        self.directions = unit(directions)
        self.offsets_us = np.asarray(offsets_us, dtype=np.int64)
        self.tolerance_deg = 0.5 * shot_spacing_deg(self.directions)
        self.time_scale_us = time_scale_us(self.directions, self.offsets_us, self.tolerance_deg)

    @classmethod
    def of(cls, template: LidarFiringPatternTemplate) -> RayMatcher:
        return cls(template.directions_sensor, template.timestamp_offsets_us)

    @cached_property
    def _tree(self) -> cKDTree:
        return cKDTree(self._points(self.directions, self.offsets_us))

    def _points(self, dirs: npt.ArrayLike, offsets_us: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return embed(unit(dirs), offsets_us, self.tolerance_deg, self.time_scale_us)

    def explained(
        self, dirs: npt.NDArray, offsets_us: npt.NDArray, workers: int = 1, sample: int | None = None
    ) -> float:
        """Fraction of a frame's returns that land on one of the rays, estimated from every
        ``len // sample``-th return when ``sample`` is given."""
        step = 1 if sample is None else max(len(dirs) // sample, 1)
        dist, _ = self._tree.query(self._points(dirs[::step], offsets_us[::step]), workers=workers)
        return float((dist <= to_chord(self.tolerance_deg)).mean())

    def dropped(self, dirs: npt.NDArray, offsets_us: npt.NDArray, workers: int = 1) -> npt.NDArray[np.bool_]:
        """Per ray, whether no return of the frame lands on it. Pass every return of the frame."""
        if len(dirs) == 0:
            return np.ones(len(self.directions), dtype=bool)
        returns = cKDTree(self._points(dirs, offsets_us))
        dist, _ = returns.query(self._points(self.directions, self.offsets_us), workers=workers)
        return dist > to_chord(self.tolerance_deg)
