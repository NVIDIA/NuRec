# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from nurec.lidar.firing_patterns.matching import RayMatcher


def _scan():
    """A row of rays 0.1 deg apart, fired 50 us apart."""
    az = np.deg2rad(0.1 * np.arange(200))
    return np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=1), 50 * np.arange(200, dtype=np.int64)


def test_drops_the_rays_no_return_lands_on():
    dirs, offsets = _scan()
    matcher = RayMatcher(dirs, offsets)
    returned = np.arange(0, 200, 3)
    dropped = matcher.dropped(dirs[returned], offsets[returned])
    np.testing.assert_array_equal(np.flatnonzero(~dropped), returned)
    assert matcher.explained(dirs[returned], offsets[returned]) == 1.0


def test_a_frame_without_returns_drops_every_ray():
    dirs, offsets = _scan()
    assert RayMatcher(dirs, offsets).dropped(np.empty((0, 3)), np.empty(0)).all()


def test_a_scan_crossing_itself_a_few_times_keeps_the_passes_apart():
    dirs, offsets = _scan()
    # Five directions fired again at the end of the frame, as a revolution overlapping itself.
    again = np.arange(5)
    dirs = np.concatenate([dirs, dirs[again]])
    offsets = np.concatenate([offsets, 20_000 + 50 * again])
    first_pass = np.arange(200)
    dropped = RayMatcher(dirs, offsets).dropped(dirs[first_pass], offsets[first_pass])
    np.testing.assert_array_equal(np.flatnonzero(dropped), 200 + again)


def test_a_scan_firing_its_whole_row_twice_keeps_the_passes_apart():
    dirs, offsets = _scan()
    # Every direction fired again 20 ms later, so most rays share their direction with another.
    first_pass = np.arange(200)
    dirs = np.concatenate([dirs, dirs])
    offsets = np.concatenate([offsets, 20_000 + offsets])
    for dtype in (np.float64, np.float32):
        dropped = RayMatcher(dirs.astype(dtype), offsets).dropped(dirs[first_pass], offsets[first_pass])
        np.testing.assert_array_equal(np.flatnonzero(dropped), 200 + first_pass)


def test_a_scan_firing_its_whole_row_again_a_hair_off_keeps_the_passes_apart():
    dirs, offsets = _scan()
    # The second pass lands 1e-5 deg off, as a direction renormalized differently would.
    first_pass = np.arange(200)

    def lifted(d, deg):
        d = d + np.deg2rad(deg) * np.array([0.0, 0.0, 1.0])
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    all_dirs = np.concatenate([dirs, lifted(dirs, 1e-5)])
    # Returns land a little off their rays, as real ones do.
    returns = lifted(dirs[first_pass], 0.01)
    dropped = RayMatcher(all_dirs, np.concatenate([offsets, 20_000 + offsets])).dropped(returns, offsets[first_pass])
    np.testing.assert_array_equal(np.flatnonzero(dropped), 200 + first_pass)


def test_refuses_rays_that_all_share_one_direction():
    with pytest.raises(ValueError, match="one direction"):
        RayMatcher(np.tile([[1.0, 0.0, 0.0]], (4, 1)), 10 * np.arange(4))
