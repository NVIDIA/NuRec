# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timedelta, timezone

import pytest

from nurec.utils.solar_daytime import Daytime, classify_clip, solar_elevation_deg


@pytest.mark.parametrize(
    "instant,latitude,longitude,expected",
    [
        ("2025-04-22T16:25:34+00:00", 37.33757, -121.88758, Daytime.DAYTIME),
        ("2025-04-22T08:00:00+00:00", 37.33757, -121.88758, Daytime.NIGHTTIME),
        ("2025-06-21T00:00:00+00:00", 80, 0, Daytime.DAYTIME),
        ("2025-12-21T12:00:00+00:00", 80, 0, Daytime.NIGHTTIME),
        ("2025-03-20T00:00:00+00:00", 0, 180, Daytime.DAYTIME),
    ],
)
def test_day_night_and_polar_conditions(instant, latitude, longitude, expected):
    instant = datetime.fromisoformat(instant)
    assert classify_clip(instant, instant, latitude, longitude) == expected


def test_sunrise_boundary_and_clip_midpoint():
    # NOAA-style sunrise at the equator on the equinox is close to 06:04 UTC.
    start = datetime(2025, 3, 20, 6, 3, tzinfo=timezone.utc)
    end = start + timedelta(minutes=4)
    assert classify_clip(start, start, 0, 0) == Daytime.NIGHTTIME
    assert classify_clip(start, end, 0, 0) == Daytime.DAYTIME
    assert solar_elevation_deg(start, 0, 0) < -0.833 < solar_elevation_deg(end, 0, 0)


def test_midpoint_across_utc_date_boundary():
    start = datetime(2025, 3, 19, 23, 59, tzinfo=timezone.utc)
    assert classify_clip(start, start + timedelta(minutes=2), 0, 180) == Daytime.DAYTIME


def test_invalid_inputs():
    instant = datetime(2025, 3, 20, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="timezone-aware"):
        classify_clip(instant.replace(tzinfo=None), instant, 0, 0)
    with pytest.raises(ValueError, match="precedes"):
        classify_clip(instant, instant - timedelta(seconds=1), 0, 0)
    with pytest.raises(ValueError, match="latitude"):
        classify_clip(instant, instant, float("nan"), 0)
