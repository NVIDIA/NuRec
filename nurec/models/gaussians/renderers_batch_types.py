# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed records exchanged between camera batch preparation, rasterization and output assembly.

These dataclasses describe tensor layouts, ownership and per-view ordering; they
do not prepare camera requests, launch GPU work or modify renderer state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import torch

from nurec.utils.batch import RenderingData
from nurec.utils.types import ExtraSignal


if TYPE_CHECKING:
    import gsplat

    from nurec.models.gaussians.renderers import RequestedOutputs
    from nurec.models.gaussians.renderers_batch_raster import _GaussianBatchPacker


@dataclass
class _BatchGeometry:
    """Current-frame geometry and camera transforms, retaining their original floating dtypes."""

    # Packing owner retains source tensors and the optional device padding map for this invocation.
    packer: _GaussianBatchPacker
    # (views, padded Gaussians, 3) centers on the render device.
    means: torch.Tensor
    # (views, padded Gaussians, 4) rotations on the render device.
    quats: torch.Tensor
    # (views, padded Gaussians, 3) scales on the render device.
    scales: torch.Tensor
    # (views, padded Gaussians) opacity; padding entries are masked to zero.
    opacities: torch.Tensor
    # (views, 1, 4, 4) world-to-camera start matrices; storage may alias prepared views.
    viewmats: torch.Tensor
    # Optional matching end matrices; None when shutter interpolation is unnecessary.
    viewmats_rs: torch.Tensor | None
    # (views, 1, 3, 3) intrinsic matrices on the same device; storage may be shared.
    intrinsics: torch.Tensor


@dataclass
class _BatchProjection:
    """Invocation-owned projection outputs and native lens settings for the raster stage."""

    # (views, 1, padded Gaussians, 2) integer projected radii; padded entries are zero.
    radii: torch.Tensor
    # (views, 1, padded Gaussians, 2) projected centers, with the geometry floating dtype/device.
    means2d: torch.Tensor
    # (views, 1, padded Gaussians) projected depth, with the geometry floating dtype/device.
    depths: torch.Tensor
    # (views, 1, padded Gaussians) device bool projection-validity mask.
    valid: torch.Tensor
    # (views*padded Gaussians, 3, 4) float32 device parameters written by projection for rasterization.
    packed_params: torch.Tensor
    # Optional batched owner retains int32 selectors (views,) and float32 CUDA polynomials (views,6),
    # angular limits (views,) in radians, and linear terms (views,3), all in flattened view order.
    # Calls keep the cache's same object alive through rasterization; None selects a non-FTheta model.
    ftheta_coeffs: gsplat.FThetaCameraDistortionBatchedParams | None
    # Native unscented-transform settings; reused from the request or default constructed.
    ut_params: Any
    # Native camera-model enum shared by all compatible views.
    camera_model: Any


@dataclass
class _FeatureInputs:
    """Packed shading inputs and channel interpretation for one compatible group."""

    # Device coefficients (views,N,K,3) for SH, or direct values (views,N,channels); dtype is retained.
    colors: torch.Tensor
    # Optional extra coefficients/values with the same view/Gaussian ordering and original dtype/device.
    extra: torch.Tensor | None
    # Color spherical-harmonic degree; None selects direct values.
    degree: int | None
    # Extra-signal spherical-harmonic degree; None selects direct values.
    extra_degree: int | None
    # Number of primary color channels; zero when color output is disabled.
    primary_channels: int
    # Number of extra-signal channels; zero when absent.
    extra_channels: int
    # Render-mode gates controlling color, depth, and ray-hit distance respectively.
    has_color: bool
    has_depth: bool
    hit_distance: bool
    # Optional (views,1,4,4) end matrices, shared with geometry only when SH directions need them.
    sh_viewmats_rs: torch.Tensor | None


@dataclass
class _BatchFeatures:
    """Invocation-owned projected channels with their raster output interpretation."""

    # (views,1,padded Gaussians,channels) floating features on the render device.
    values: torch.Tensor
    # Counts of leading color channels and following extra-signal channels; depth, if present, is last.
    primary_channels: int
    extra_channels: int


@dataclass
class _BatchTiles:
    """Invocation-owned device intersection/sort results passed unchanged to rasterization."""

    # (views,1,padded Gaussians) native integer tile-hit counts.
    per_gaussian: torch.Tensor
    # Native integer sorted Gaussian/intersection indices on the render device.
    flatten_ids: torch.Tensor
    # (views,1,tile rows,tile columns) native integer offsets into sorted intersections.
    offsets: torch.Tensor
    # Resolved square raster tile edge length in pixels.
    tile_size: int


@dataclass
class _ProjectionInputs:
    """Per-view camera projection settings owned by the batch implementation."""

    # Output width in pixels.
    width: int
    # Output height in pixels.
    height: int
    # GSplat sensor tag: pinhole, fisheye, ftheta or lidar.
    camera_model: Any
    # (4, 4) floating world-to-sensor matrix on the render device; may view batched storage.
    viewmat: torch.Tensor
    # Optional (4, 4) end-of-exposure matrix on the same device; None for global shutter.
    viewmat_rs: torch.Tensor | None
    # Sensor-specific GSplat arguments, including device intrinsics and optional full-image rays.
    sensor_kwargs: dict[str, Any]
    # Optional host/device windshield calibration accepted by the sensor adapter.
    external_distortion: Any
    # GSplat shutter enum controlling per-pixel pose/time interpolation.
    shutter_type: Any
    # Maximum camera/LiDAR range in model-space distance units.
    far_plane: float
    # Configured camera raster mode, or classic for structured LiDAR.
    rasterize_mode: str
    # Whether projection uses the unscented transform and 3D Gaussian evaluation.
    use_3dgut: bool


@dataclass
class _PreparedRender:
    """One view's raster request and output interpretation, with no raster work performed yet."""

    # GSplat keyword arguments; tensor values retain their current-frame storage and device.
    raster_kwargs: dict[str, Any]
    # Resolved sensor output gates controlling colors, distance, normals and extra features.
    outputs: dict[str, bool]
    # Ordered extra-signal names, channel counts and activation callables.
    extra_ray_signal_infos: tuple[list[str], list[int], list[Callable]]


@dataclass
class _RenderedBuffers:
    """Invocation-owned outputs whose per-view slices share the batch's tensor storage."""

    # Optional (views, pixels, 3) radiance on the render device; dtype follows raster output.
    rgb: torch.Tensor | None
    # (views, pixels) accumulated opacity on the render device; dtype follows raster output.
    opacity: torch.Tensor
    # Optional (views, pixels) distance in model-space units on the render device.
    distance: torch.Tensor | None
    # Optional (views, pixels, 3) rendered normals on the render device.
    normal: torch.Tensor | None
    # Optional activated signals with flattened view-major pixel rows on the render device.
    extra_signals: ExtraSignal | None
    # Optional (views, padded Gaussians) float32 visibility; result extraction removes padding.
    visibility: torch.Tensor | None
    # Optional float32 visibility before active-tile masking, with the same shape/device.
    frustum_visibility: torch.Tensor | None


@dataclass
class _BatchRenderInputs:
    """Invocation-owned references required by either camera batching or scalar rendering."""

    # Per-view ray/pose/calibration data in caller order; tensor storage remains owned by each view.
    rendering_data: list[RenderingData]
    # Collected per-view Gaussian dictionaries with original tensor dtypes/devices and no copies.
    gaussian_parameters: list[dict[str, torch.Tensor]]
    # Requested spherical-harmonic degree shared by the invocation.
    n_active_features: int
    # Ordered extra-signal names, channel widths and activation functions shared by the invocation.
    extra_ray_signal_infos: tuple[list[str], list[int], list[Callable]]
    # Per-view lists of original FrameMeta identities, passed through unchanged on scalar fallback.
    frame_meta: list
    # Optional per-view Fourier snapshots in caller order; None retains the renderer's existing state.
    fourier_folds: list | None
    # Optional per-call narrowing of configured output gates; None retains every configured output.
    requested_outputs: RequestedOutputs | None = None
