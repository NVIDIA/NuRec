# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU-accelerated camera and LiDAR projection.

`kernels.cameras` and `kernels.lidars` provide Slang kernels with Python bindings.
`models.lidars` provides stateful LiDAR models and frames. Stateful camera models
are available in `gsplat.sensors.models`.

Example usage:
    from nurec.libs.sensors.kernels import cameras

    image_points, valid = cameras.camera_rays_to_image_points(
        camera_rays, projection, external_distortion
    )
"""

from nurec.libs.sensors import kernels, models


__all__ = [
    "kernels",
    "models",
]
