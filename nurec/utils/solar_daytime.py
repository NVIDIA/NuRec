# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify a clip using conventional sunrise and sunset.

Solar position uses the NOAA/Meeus equations documented at
https://gml.noaa.gov/grad/solcalc/calcdetails.html (NOAA calculation spreadsheets).
The conventional sunrise/set boundary is geometric solar-centre elevation
-0.833 degrees: approximately 16 arcminutes solar radius plus 34 arcminutes
standard atmospheric refraction.
"""

import math

from datetime import datetime, timezone
from enum import Enum


class Daytime(str, Enum):
    DAYTIME = "daytime"
    NIGHTTIME = "nighttime"


SUNRISE_ELEVATION_DEG = -0.833


def solar_elevation_deg(instant: datetime, latitude: float, longitude: float) -> float:
    """Geometric solar-centre elevation; coordinates in degrees north/east.

    Intended for contemporary automotive recordings (1900 through 2100).
    UTC arithmetic naturally handles date-line crossings and polar conditions.
    This is a conventional astronomical estimate, not observed illumination.
    """
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("Capture timestamps must be timezone-aware")
    instant = instant.astimezone(timezone.utc)
    if not 1900 <= instant.year <= 2100:
        raise ValueError("Solar calculation supports years 1900 through 2100")
    if not math.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Invalid latitude")
    if not math.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ValueError("Invalid longitude")

    sin, cos, tan, rad = math.sin, math.cos, math.tan, math.radians
    # Julian centuries since J2000; timestamp is UTC Unix seconds.
    t = (instant.timestamp() / 86400.0 + 2440587.5 - 2451545.0) / 36525.0
    mean_long = (280.46646 + t * (36000.76983 + 0.0003032 * t)) % 360
    mean_anomaly = rad(357.52911 + t * (35999.05029 - 0.0001537 * t))
    eccentricity = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    centre = (
        sin(mean_anomaly) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + sin(2 * mean_anomaly) * (0.019993 - 0.000101 * t)
        + sin(3 * mean_anomaly) * 0.000289
    )
    omega = rad(125.04 - 1934.136 * t)
    apparent_long = rad(mean_long + centre - 0.00569 - 0.00478 * sin(omega))
    obliquity = rad(23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60 + 0.00256 * cos(omega))
    declination = math.asin(sin(obliquity) * sin(apparent_long))
    y = tan(obliquity / 2) ** 2
    mean_long_rad = rad(mean_long)
    equation_of_time = 4 * math.degrees(
        y * sin(2 * mean_long_rad)
        - 2 * eccentricity * sin(mean_anomaly)
        + 4 * eccentricity * y * sin(mean_anomaly) * cos(2 * mean_long_rad)
        - 0.5 * y * y * sin(4 * mean_long_rad)
        - 1.25 * eccentricity * eccentricity * sin(2 * mean_anomaly)
    )
    minutes = instant.hour * 60 + instant.minute + (instant.second + instant.microsecond / 1e6) / 60
    solar_minutes = (minutes + equation_of_time + 4 * longitude) % 1440
    hour_angle = rad(solar_minutes / 4 - 180)
    sin_elevation = sin(rad(latitude)) * sin(declination) + cos(rad(latitude)) * cos(declination) * cos(hour_angle)
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_elevation))))


def classify_clip(start_utc: datetime, end_utc: datetime, latitude: float, longitude: float) -> Daytime:
    """Return daytime iff midpoint solar elevation is >= -0.833 degrees.

    The threshold crossings define conventional sunrise and sunset. Computing
    elevation directly avoids a timezone database and searching adjacent dates
    for rise/set events. Exact threshold equality is defined as daytime.
    """
    for value in (start_utc, end_utc):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Capture timestamps must be timezone-aware")
    start_utc, end_utc = start_utc.astimezone(timezone.utc), end_utc.astimezone(timezone.utc)
    if end_utc < start_utc:
        raise ValueError("Clip end precedes start")
    midpoint = start_utc + (end_utc - start_utc) / 2
    elevation = solar_elevation_deg(midpoint, latitude, longitude)
    return Daytime.DAYTIME if elevation >= SUNRISE_ELEVATION_DEG else Daytime.NIGHTTIME
