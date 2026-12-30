# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-view camera request preparation for compatible Gaussian render batches.

Fixed calibration caches remain renderer-owned. Current view matrices, channel
options and Fourier parameters are resolved inside each measured render call."""

from __future__ import annotations

import logging
import math

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, cast

import gsplat
import torch

from gsplat.geometry.functional.pose import se3pose_to_inverse_matrix

from ncore.data import ConcreteCameraModelParametersUnion
from nurec.config.model import TileSizeStrategy
from nurec.models.gaussians.renderers_batch_types import _PreparedRender, _ProjectionInputs
from nurec.utils.batch import RenderingData
from nurec.utils.misc import get_union_types
from nurec.utils.ncore_types import require_concrete_external_distortion_parameters
from nurec.utils.profiling import ScopedTimer
from nurec.utils.tensor_views import cat_views_or_copy


def _upload_camera_batch_metadata(values, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Upload small immutable batch metadata without synchronizing prior GPU work."""
    # Pinned host staging permits an asynchronous upload on the current CUDA stream.
    return torch.tensor(values, dtype=dtype, pin_memory=device.type == "cuda").to(device, non_blocking=True)


def _prepare_batch_renders(renderer, inputs):
    """Prepare eligible camera views only, retaining None for scalar-renderer fallback requests."""
    # Only camera candidates participate in pose inversion; LiDAR and unsupported modes stay on render().
    indices = [index for index, item in enumerate(inputs.rendering_data) if _can_batch_view(renderer, item)]
    matrices = _build_camera_batch_viewmats([inputs.rendering_data[index] for index in indices]) if indices else []
    viewmats = dict(zip(indices, matrices, strict=True))
    prepared = []
    for index, item in enumerate(inputs.rendering_data):
        if index not in viewmats:
            prepared.append(None)
            continue
        if inputs.fourier_folds is not None:
            renderer._fourier_fold_ref = inputs.fourier_folds[index]
        prepared.append(
            _prepare_camera_render(
                renderer,
                item,
                inputs.gaussian_parameters[index],
                inputs.n_active_features,
                inputs.extra_ray_signal_infos,
                viewmats[index],
                requested_outputs=inputs.requested_outputs,
            )
        )
    return prepared


def _build_camera_batch_viewmats(rendering_data: list[RenderingData]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Invert all start/end poses together; return per-view matrices sharing the output storage."""
    # Reassemble consecutive pose slices as one view where possible, avoiding duplicate uploads/copies.
    poses = cat_views_or_copy([item.poses_tquat_startend for item in rendering_data]).reshape(-1, 7).contiguous()
    with (
        torch.cuda.nvtx.range(f"GSplatRenderer/render_batch/viewmats(cameras={len(rendering_data)})"),
        ScopedTimer("GSplatRenderer/render_batch/viewmats"),
    ):
        matrices = se3pose_to_inverse_matrix(poses[..., :3], poses[..., 3:]).reshape(-1, 2, 4, 4)
    # Each pair shares the batched inversion output and preserves its start/end ordering.
    return [(item[0], item[1]) for item in matrices.unbind(0)]


def _camera_batch_fourier_phases(folds, indices) -> torch.Tensor | None:
    """Gather device-resident per-view Fourier phases, or defer to request values if any are absent."""
    if folds is None:
        return None
    # Use group indices to preserve each view's own phase after compatibility regrouping.
    phases = [folds[index].get("theta_tensor") if folds[index] is not None else None for index in indices]
    if any(value is None for value in phases):
        return None
    # Reuse consecutive device phase slices; otherwise concatenate only this small per-view vector.
    # The preceding absence check guarantees every phase is a tensor.
    return cat_views_or_copy(cast(list[torch.Tensor], phases)).contiguous()


# Each store holds at most 64 calibrations or ordered calibration groups, matching the model's fixed-camera caches.
_PREPARED_FTHETA_CACHE_CAPACITY = 64


@dataclass(frozen=True)
class _PreparedFThetaTable:
    """Keep identity-keyed calibration and native storage alive until the cache entry is released."""

    # Immutable scalar coefficients in view order; strong ownership prevents id() key reuse.
    parameters: tuple[Any, ...]
    # Native batched object owns ordered CUDA arrays: int32 selectors [V], float32
    # polynomials [V,6], angular limits [V] in radians, and linear distortion [V,3].
    native: gsplat.FThetaCameraDistortionBatchedParams


def _prepared_ftheta_caches(renderer):
    """Return bounded renderer-owned LRU stores for calibration/device adapters and ordered native calibration groups."""
    adapters = getattr(renderer, "_prepared_ftheta_adapters", None)
    tables = getattr(renderer, "_prepared_ftheta_tables", None)
    if not isinstance(adapters, OrderedDict):
        adapters = renderer._prepared_ftheta_adapters = OrderedDict(adapters or {})
    if not isinstance(tables, OrderedDict):
        tables = renderer._prepared_ftheta_tables = OrderedDict(tables or {})
    return adapters, tables


def _remember_prepared_ftheta(cache, key, value):
    """Retain a most-recently-used entry; eviction releases only the cache's ownership."""
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > _PREPARED_FTHETA_CACHE_CAPACITY:
        # Callers retain native batched objects independently of the cache.
        cache.popitem(last=False)


def _prepare_ftheta_table(parameters, device):
    """Prepare ordered calibration and retain its tensor owner through renderer-cache eviction."""
    native = gsplat.prepare_ftheta_parameters(parameters, device=device)
    return _PreparedFThetaTable(tuple(parameters), native)


def _ftheta_adapter_key(calibration, device) -> tuple[int, torch.device]:
    """Identify a fixed calibration and the resolved device owning its cached intrinsics."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return id(calibration), device


def _ftheta_table_key(parameters, device):
    """Identify immutable prepared calibration objects in view order and their consuming CUDA stream."""
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    return (tuple(id(value) for value in parameters), device, None if stream is None else stream.cuda_stream)


def prepare_static_ftheta(renderer, cameras, device):
    """Prewarm fixed FTheta adapters and native calibration groups before the CLI's measured render calls.

    Camera handles contain immutable calibration snapshots. Current poses,
    timestamps, Gaussian states and rays are deliberately absent from this API.
    Adapter and ordered-table stores each retain at most 64 most-recently-used
    entries. Eviction never invalidates a caller-owned prepared camera handle.
    """
    from nurec.models.gaussians.renderers import SensorModelParametersAdapter
    from nurec.models.gaussians.renderers_batch import _external_distortion_key

    adapters, tables = _prepared_ftheta_caches(renderer)
    groups = {}
    for camera in cameras:
        calibration = camera.intrinsics
        adapter_key = _ftheta_adapter_key(calibration, device)
        device = adapter_key[1]
        if adapter_key not in adapters:
            adapter = SensorModelParametersAdapter.factory(
                calibration, device, renderer._camera_sensor_tensors, cache_intrinsics=False
            )
            if adapter.get_camera_model_name() != "ftheta":
                continue
            # Retaining the snapshot prevents identity reuse and keeps its fixed coefficients alive.
            _remember_prepared_ftheta(adapters, adapter_key, (calibration, adapter.get_gsplat_sensor_params()))
        adapters.move_to_end(adapter_key)
        coefficients = adapters[adapter_key][1]["ftheta_coeffs"]
        external = _external_camera_distortion(calibration, device)
        external_key, reason = _external_distortion_key(external)
        shutter = (
            renderer._get_rolling_shutter_type(calibration)
            if renderer._has_rolling_shutter(calibration)
            else gsplat.RollingShutterType.GLOBAL
        )
        # Projection groups require the same image size, shutter direction and windshield model.
        key = (tuple(calibration.resolution), shutter, external_key, id(calibration) if reason else None)
        groups.setdefault(key, []).append(coefficients)
    for parameters in groups.values():
        key = _ftheta_table_key(parameters, device)
        if key not in tables:
            _remember_prepared_ftheta(tables, key, _prepare_ftheta_table(parameters, device))
        tables.move_to_end(key)


def _camera_batch_ftheta_coeffs(renderer, requests):
    """Reuse model-owned calibration tensors, preparing a snapshot for unprepared direct callers."""
    if requests[0].get("camera_model") != "ftheta":
        return None
    parameters = [item["ftheta_coeffs"] for item in requests]
    device = requests[0]["means"].device
    key = _ftheta_table_key(parameters, device)
    adapters, tables = _prepared_ftheta_caches(renderer)
    if key in tables:
        tables.move_to_end(key)
        return tables[key].native
    # An unforeseen compatible subgroup is cached only when all entries are immutable prepared snapshots.
    prepared_ids = {id(item[1]["ftheta_coeffs"]) for item in adapters.values()}
    value = _prepare_ftheta_table(parameters, device)
    if all(id(parameter) in prepared_ids for parameter in parameters):
        _remember_prepared_ftheta(tables, key, value)
    return value.native


def _prepare_camera_projection(
    renderer, rendering_data, sensor, device, batch_viewmats: tuple[torch.Tensor, torch.Tensor]
) -> _ProjectionInputs:
    """Resolve this view's lens, shutter interval and raster settings from its required start/end view matrices."""
    from nurec.models.gaussians.renderers import SensorModelParametersAdapter

    sensor_params = sensor
    viewmat_rs = None
    camera_params = cast(ConcreteCameraModelParametersUnion, sensor_params)
    width = rendering_data.w
    height = rendering_data.h
    adapters = getattr(renderer, "_prepared_ftheta_adapters", {})
    adapter_key = _ftheta_adapter_key(camera_params, device)
    device = adapter_key[1]
    prepared = adapters.get(adapter_key)
    if prepared is None:
        sensor_adapter = SensorModelParametersAdapter.factory(
            camera_params, device, renderer._camera_sensor_tensors, cache_intrinsics=False
        )
        camera_model = sensor_adapter.get_camera_model_name()
        gsplat_sensor_params = sensor_adapter.get_gsplat_sensor_params()
    else:
        adapters, _ = _prepared_ftheta_caches(renderer)
        adapters.move_to_end(adapter_key)
        camera_model = "ftheta"
        # Copy the small dictionary before attaching current-frame rays; tensors/calibration remain shared.
        gsplat_sensor_params = dict(prepared[1])
    external_distortion_params = _external_camera_distortion(camera_params, device)

    # Each camera view uses its own start/end matrices from the batched pose inversion.
    viewmat, viewmat_end = batch_viewmats

    if renderer.use_rays:
        gsplat_sensor_params["rays"] = rendering_data.rays[0]  # (H, W, 6)
    use_3dgut = renderer._use_3dgut
    rolling_shutter_type = gsplat.RollingShutterType.GLOBAL
    if renderer._has_rolling_shutter(camera_params):
        viewmat_rs = viewmat_end
        rolling_shutter_type = renderer._get_rolling_shutter_type(camera_params)

    far_plane = float(renderer.config.culling.far_clip_distance_camera)

    rasterize_mode = renderer.config.rasterize_mode
    return _ProjectionInputs(
        width,
        height,
        camera_model,
        viewmat,
        viewmat_rs,
        gsplat_sensor_params,
        external_distortion_params,
        rolling_shutter_type,
        far_plane,
        rasterize_mode,
        use_3dgut,
    )


def _external_camera_distortion(camera_params, device):
    """Convert optional windshield calibration to the existing GSplat distortion representation."""
    from nurec.models.gaussians.renderers import ExternalDistortionAdapter

    parameters = require_concrete_external_distortion_parameters(camera_params.external_distortion_parameters)
    if parameters is None:
        return None
    return ExternalDistortionAdapter.factory(parameters, device).get_distortion_params()


def _render_sh_degree(renderer, colors, n_active_features, enable_features):
    """Resolve spherical-harmonic degree or direct RGB, checking the requested coefficient count."""
    colors_shape = colors.shape
    is_rgb_only = colors_shape[-1] == 3 and len(colors_shape) == 2
    if enable_features and not is_rgb_only:
        n_stored_bands = colors_shape[1]  # (N, K, 3) -> K bands
        n_requested_bands = (n_active_features + 1) ** 2
        assert n_requested_bands <= n_stored_bands, (
            f"Feature dimension mismatch: requested sh_degree={n_active_features} "
            f"({n_requested_bands} bands), but stored features only have {n_stored_bands} bands "
            f"(sh_degree={int(math.sqrt(n_stored_bands)) - 1}). "
            f"Cannot use more features than stored in model."
        )
    return None if is_rgb_only else (n_active_features if enable_features else None)


def _projection_options(renderer, projection):
    """Build unscented-transform options and reject unsupported standard-projection lens/shutter combinations."""
    proj = renderer.config.projection
    if projection.use_3dgut:
        ut_params = gsplat.rendering.UnscentedTransformParameters(
            alpha=float(proj.ut_alpha),
            beta=float(proj.ut_beta),
            kappa=float(proj.ut_kappa),
            in_image_margin_factor=float(proj.image_margin_factor),
            require_all_sigma_points_valid=proj.ut_require_all_sigma_points,
        )
    else:
        if renderer.use_rays:
            raise NotImplementedError("Ray input in 3dGS mode isn't supported")
        if projection.camera_model == "ftheta":
            raise NotImplementedError("GSplat doesn't support ftheta camera model 3dGS mode")
        if projection.shutter_type != gsplat.RollingShutterType.GLOBAL:
            raise NotImplementedError("GSplat doesn't support rolling shutter type other than GLOBAL in 3dGS mode")
        ut_params = None
    return dict(
        ut_params=ut_params,
        with_ut=projection.use_3dgut,
        with_eval3d=projection.use_3dgut,
        eps2d=renderer.config.projection.min_projected_ray_radius**2,
    )


def _render_execution_options(renderer, projection, outputs):
    """Resolve raster mode, output channels and supported packing settings from renderer configuration."""
    packed, sparse_grad = renderer.config.packed, renderer.config.sparse_grad
    if (packed or sparse_grad) and projection.use_3dgut:
        logging.getLogger(__name__).warning(
            "sparse_grad requested but 3DGUT in gsplat currently doesn't support packed=True. "
        )
        packed = sparse_grad = False
    if renderer.config.renderer_config == "mixed_batch":
        renderer_config = gsplat.RendererConfig_MixedBatch()
    elif renderer.config.renderer_config == "parallel_batch":
        renderer_config = gsplat.RendererConfig_ParallelBatch()
    else:
        raise ValueError(f"Unknown renderer_config: {renderer.config.renderer_config!r}")
    expected_distance = renderer.config.distance_mode_camera == "expected"
    depth = ("Ed" if expected_distance else "d") if projection.use_3dgut else "D"
    rgb_with_depth = f"RGB-{depth}" if projection.use_3dgut else "RGB+D"
    mode = rgb_with_depth if outputs["enable_distance"] else "RGB"
    return dict(
        packed=packed,
        sparse_grad=sparse_grad,
        absgrad=renderer.config.absgrad,
        renderer_config=renderer_config,
        render_mode=mode if outputs["enable_features"] else depth,
        global_z_order=not projection.use_3dgut,
        tile_size=None if renderer.config.tiling.strategy == TileSizeStrategy.RESOLUTION else renderer.tile_size,
    )


def _build_raster_request(renderer, projection, gaussians, degree, outputs, extra, extra_degree, rendering_data):
    """Assemble GSplat keyword arguments, preserving per-view tensor layouts and optional output gates."""
    sensor_kwargs = projection.sensor_kwargs if projection.use_3dgut else {"Ks": projection.sensor_kwargs["Ks"]}
    viewmat_rs = projection.viewmat_rs if projection.use_3dgut else None
    mask = rendering_data.active_tile_mask
    return dict(
        **sensor_kwargs,
        **_projection_options(renderer, projection),
        **_render_execution_options(renderer, projection, outputs),
        means=gaussians.means.unsqueeze(0),
        quats=gaussians.quats.unsqueeze(0),
        scales=gaussians.scales.unsqueeze(0),
        opacities=gaussians.opacities.unsqueeze(0),
        colors=gaussians.colors if degree is not None else gaussians.colors.unsqueeze(0),
        viewmats=projection.viewmat.unsqueeze(0).unsqueeze(0),
        width=projection.width,
        height=projection.height,
        near_plane=float(renderer.config.culling.near_clip_distance),
        far_plane=projection.far_plane,
        radius_clip=float(renderer.config.radius_clip),
        sh_degree=degree,
        rasterize_mode=projection.rasterize_mode,
        camera_model=projection.camera_model,
        external_distortion_coeffs=projection.external_distortion if projection.use_3dgut else None,
        rolling_shutter=projection.shutter_type,
        viewmats_rs=viewmat_rs.unsqueeze(0).unsqueeze(0) if viewmat_rs is not None else None,
        return_normals=outputs["enable_normals"] and projection.use_3dgut,
        extra_signals=extra,
        extra_signals_sh_degree=extra_degree,
        masks=None if mask is None else mask.unsqueeze(1).contiguous(),
    )


def _prepare_fold_kwargs(renderer, gaussian_parameters, requested_outputs=None):
    """Attach this view's Fourier phase and row range; reject a collected fold the renderer cannot honor."""
    extra_signal_dim = gaussian_parameters["extra_signal"].shape[-1]
    render_kwargs = {}
    fold_supported = renderer.band0_fold_supported(
        is_camera=True,
        features_dim=int(gaussian_parameters["features"].shape[-1]),
        extra_signal_dim=extra_signal_dim,
        sensor_extra_signal_dim=int(gaussian_parameters["camera_extra_signal"].shape[-1]),
        **({"requested_outputs": requested_outputs} if requested_outputs is not None else {}),
    )
    fold = getattr(renderer, "_fourier_fold_ref", None)
    if fold is not None and fold_supported:
        ratio = (fold["frame_timestamp_us"] - fold["timestamps_us_min"]) / (
            fold["timestamps_us_max"] - fold["timestamps_us_min"]
        )
        time_embed = ratio * (fold["remap_max"] - fold["remap_min"]) + fold["remap_min"]
        render_kwargs["fourier_albedo"] = fold["albedo"]
        render_kwargs["fourier_theta"] = 2.0 * math.pi * time_embed
        render_kwargs["fourier_row_range"] = (fold["start"], fold["start"] + fold["size"])

    if getattr(renderer, "_fourier_fold_ref", None) is not None and "fourier_theta" not in render_kwargs:
        raise AssertionError(
            "fold divergence: _fourier_fold_ref is set (a band-0 fold was folded "
            "out of the collect) but this render did not honor it, so band-0 would "
            "render stale. The fold ref must only be installed on a renderer whose "
            "band0_fold_supported() answered True for this sensor."
        )
    return render_kwargs


def _can_batch_view(renderer, item):
    """Reserve inference-only 3DGUT camera views for either explicit or internally generated rays."""
    if torch.is_grad_enabled() or not renderer._use_3dgut or renderer.config.camera_tiling_mode != "plain":
        return False
    sensor = item.sensor_model_parameters[0]
    return (
        not item.rays_in_camera_space
        and sensor is not None
        and isinstance(sensor, get_union_types(ConcreteCameraModelParametersUnion))
    )


def _prepare_camera_render(
    renderer,
    rendering_data,
    gaussian_parameters,
    n_active_features,
    extra_ray_signal_infos,
    batch_viewmats,
    requested_outputs=None,
):
    """Prepare only camera batch inputs; single-view and LiDAR rendering use separate preparation paths."""
    assert rendering_data.b == 1, "Camera batch members must contain one view"
    sensor = rendering_data.sensor_model_parameters[0]
    device = rendering_data.rays[0].device
    if renderer.config.active_tile_mask.enabled and rendering_data.active_tile_mask is None:
        renderer._warn_missing_active_tile_mask_once()
    outputs = renderer._camera_outputs if requested_outputs is None else renderer._output_gates(True, requested_outputs)
    projection = _prepare_camera_projection(renderer, rendering_data, sensor, device, batch_viewmats)
    gaussians = renderer._extract_gaussian_parameters(gaussian_parameters, device)
    degree = _render_sh_degree(renderer, gaussians.colors, n_active_features, outputs["enable_features"])
    extra, extra_degree = _prepare_extra_signals(renderer, gaussian_parameters, outputs)
    kwargs = _build_raster_request(
        renderer, projection, gaussians, degree, outputs, extra, extra_degree, rendering_data
    )
    kwargs.update(_prepare_fold_kwargs(renderer, gaussian_parameters, requested_outputs))
    return _PreparedRender(kwargs, outputs, extra_ray_signal_infos)


def _prepare_extra_signals(renderer, gaussian_parameters, outputs):
    """Pack enabled camera/shared features as direct channels or spherical-harmonic coefficients."""
    from nurec.models.gaussians.renderers import _concatenate_extra_signals

    parts = []
    if outputs["enable_extended_features"] and gaussian_parameters["extra_signal"].shape[-1] > 0:
        parts.append(gaussian_parameters["extra_signal"])
    if outputs["enable_sensor_extended_features"] and gaussian_parameters["camera_extra_signal"].shape[-1] > 0:
        parts.append(gaussian_parameters["camera_extra_signal"])
    if not parts:
        return None, None
    extra = _concatenate_extra_signals(parts)
    degree = renderer._extra_signals_sh_degree
    if degree is not None:
        # SH coefficients use (Gaussians,bands,3); direct channels retain a singleton scene dimension.
        return extra.reshape(extra.shape[0], extra.shape[-1] // 3, 3), degree
    return extra.unsqueeze(0), None
