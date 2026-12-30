# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera batch orchestration, compatibility grouping, scalar fallback and output assembly.

Per-view request preparation and native batched rasterization live in separate
modules. The GSplatRenderer.render implementation remains independent."""

from __future__ import annotations

import logging

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Optional, cast

import gsplat
import torch

from nurec.models.gaussians import renderers_batch_prepare, renderers_batch_raster
from nurec.models.gaussians.renderers_batch_types import _BatchRenderInputs, _RenderedBuffers
from nurec.utils.profiling import ScopedTimer
from nurec.utils.types import ExtraSignal, GaussiansRenderReturn


if TYPE_CHECKING:
    from nurec.models.gaussians.renderers import GSplatRenderer


log = logging.getLogger("nurec.models.gaussians.renderers")


def render_batch(
    renderer: GSplatRenderer,
    rendering_data,
    gaussian_parameters,
    n_active_features,
    extra_ray_signal_infos,
    frame_meta,
    fourier_folds=None,
    requested_outputs=None,
) -> list[GaussiansRenderReturn]:
    """Render compatible camera groups; use the scalar renderer for every other view.

    All current-frame work remains inside the caller's render timing. Optional
    Fourier snapshots follow input view order and are restored on every exit.
    """
    count = len(rendering_data)
    if len(gaussian_parameters) != count or len(frame_meta) != count:
        raise ValueError("Camera render inputs must have equal lengths.")
    if fourier_folds is not None and len(fourier_folds) != count:
        raise ValueError("Fourier fold snapshots must match the camera count.")
    renderer.last_camera_batch_sizes = []
    if not count:
        return []
    inputs = _BatchRenderInputs(
        rendering_data,
        gaussian_parameters,
        n_active_features,
        extra_ray_signal_infos,
        frame_meta,
        fourier_folds,
        requested_outputs,
    )
    with _restore_fourier_fold(renderer):
        prepared = renderers_batch_prepare._prepare_batch_renders(renderer, inputs)
        results = _rasterize_prepared_groups(renderer, prepared, inputs)
        log.info("Camera rasterization batch sizes: %s", renderer.last_camera_batch_sizes)
        return results


def _group_prepared_renders(prepared):
    """Group compatible cameras, retaining a singleton group for each scalar-renderer fallback."""
    groups = {}
    for index, item in enumerate(prepared):
        key, reason = (
            _camera_batch_key(item.raster_kwargs) if item is not None else ((), "unsupported camera batch path")
        )
        if reason is not None:
            log.info("View %d uses the original scalar renderer: %s", index, reason)
            key = ("singleton", index)
        # Group members retain original view indices, including independent frame/Fourier identities.
        groups.setdefault(key, []).append(index)
    return groups.values()


def _rasterize_prepared_groups(renderer, prepared, inputs):
    """Render a single view directly or group multiple views and restore their input order."""
    if len(prepared) == 1:
        renderer.last_camera_batch_sizes.append(1)
        # The group renderer retains eligibility checks and the scalar fallback.
        return _render_prepared_group(renderer, prepared, inputs, (0,))
    results = [None] * len(prepared)
    for indices in _group_prepared_renders(prepared):
        renderer.last_camera_batch_sizes.append(len(indices))
        group = [prepared[index] for index in indices]
        outputs = _render_prepared_group(renderer, group, inputs, indices)
        for index, output in zip(indices, outputs, strict=True):
            results[index] = output
    return results


def _render_prepared_group(renderer, group, inputs, indices):
    """Run compatible groups at any size; preserve the scalar fallback for unsupported views."""
    # Unsupported requests receive singleton groups, but a compatible singleton still uses the batch kernels.
    if group[0] is None or _camera_batch_key(group[0].raster_kwargs)[1] is not None:
        return [_render_single_view(renderer, inputs, indices[0])]
    requests = [item.raster_kwargs for item in group]
    with torch.cuda.nvtx.range(f"GSplatRenderer/render_batch(cameras={len(group)})"):
        outputs = renderers_batch_raster._rasterize_camera_batch(
            requests,
            ftheta_coeffs=renderers_batch_prepare._camera_batch_ftheta_coeffs(renderer, requests),
            fourier_phases=renderers_batch_prepare._camera_batch_fourier_phases(inputs.fourier_folds, indices),
        )
        return _finish_camera_batch(renderer, group, outputs)


def _camera_batch_key(request: dict[str, Any]) -> tuple[tuple[Any, ...], str | None]:
    """Return the exact raster compatibility key, or the reason this view must render alone."""
    if torch.is_grad_enabled():
        return (), "camera batching is inference-only"
    if not request["with_ut"] or not request["with_eval3d"]:
        return (), "batching requires 3DGUT"
    if request["camera_model"] == "lidar":
        return (), "camera batching does not batch lidar"
    external, reason = _external_distortion_key(request.get("external_distortion_coeffs"))
    if reason is not None:
        return (), reason
    reason = _camera_batch_layout_reason(request)
    if reason is not None:
        return (), reason
    mode = request["render_mode"]
    primary = request["colors"].shape[-1] if gsplat.rendering.render_mode_has_color(mode) else 0
    extra = request.get("extra_signals")
    extra_channels = extra.shape[-1] if extra is not None else 0
    channels = primary + extra_channels + int(gsplat.rendering.render_mode_has_depth_channel(mode))
    if channels not in (1, 3, 4):
        return (), f"{channels} feature channels require the singleton chunk planner"
    return _camera_batch_settings_key(request, primary, extra_channels, external), None


def _finish_camera_batch(renderer, prepared, outputs):
    """Convert shared batch buffers once, then expose each view's outputs without copying images."""
    shared = outputs[0][2]["_camera_batch_buffers"]
    meta = dict(
        radii=shared["radii"],
        tiles_per_gauss=shared["tiles_per_gauss"],
        normals=shared["normals"],
        render_extra_signals=shared["extra"],
    )
    with (
        torch.cuda.nvtx.range(f"GSplatRenderer/render_batch/parse_outputs(cameras={len(prepared)})"),
        ScopedTimer("GSplatRenderer/render_batch/parse_outputs"),
    ):
        buffers = _finish_render_buffers(renderer, prepared[0], shared["colors"], shared["alphas"], meta)
    return [
        _take_render_result(buffers, index, item.raster_kwargs["means"].shape[-2])
        for index, item in enumerate(prepared)
    ]


@contextmanager
def _restore_fourier_fold(renderer: GSplatRenderer):
    """Restore renderer-owned Fourier state after all views, including preparation/raster failures."""
    missing = object()
    previous_fold = getattr(renderer, "_fourier_fold_ref", missing)
    try:
        yield
    finally:
        if previous_fold is missing:
            if hasattr(renderer, "_fourier_fold_ref"):
                delattr(renderer, "_fourier_fold_ref")
        else:
            renderer._fourier_fold_ref = cast(dict[str, Any] | None, previous_fold)


def _external_distortion_key(external_distortion):
    """Compare all host windshield coefficients; unsupported/device-valued calibration falls back."""
    external_distortion_key: tuple[Any, ...] = ()
    if external_distortion is not None:
        # GSplat accepts one host windshield calibration per GPU launch. Six
        # frames of the same camera can share it, but different calibrations
        # (including inverse polynomials and reference direction) must split.
        try:
            polynomials = tuple(
                getattr(external_distortion, name)
                for name in ("horizontal_poly", "vertical_poly", "horizontal_poly_inverse", "vertical_poly_inverse")
            )
            if any(
                not isinstance(poly, torch.Tensor) or poly.device.type != "cpu" or poly.ndim != 1
                for poly in polynomials
            ):
                return (), "windshield batching requires host calibration vectors"
            external_distortion_key = (
                "bivariate-windshield",
                int(external_distortion.reference_poly),
                *(tuple(poly.tolist()) for poly in polynomials),
            )
        except (AttributeError, TypeError, RuntimeError):
            return (), "unsupported external distortion uses the singleton path"
    return external_distortion_key, None


def _camera_batch_layout_reason(request):
    """Reject empty, sparse, gradient, distributed or unsupported raster layouts before grouping."""
    if request["means"].shape[-2] == 0:
        return "an empty Gaussian state uses the singleton path"
    if request.get("segments") is not None or request["packed"] or request["sparse_grad"] or request["absgrad"]:
        return "sparse, packed and gradient rendering require the singleton path"
    if request.get("macro_tile") or request.get("distributed"):
        return "macro-tile and distributed rendering require the singleton path"
    if request["rasterize_mode"] != "classic":
        return "batching currently requires classic 3DGUT rasterization"
    return None


def _camera_batch_settings_key(request, primary, extra_channels, external_distortion_key):
    """Group only matching raster sizes, lens/shutter settings, channel layouts, dtypes and optional inputs."""
    mode = request["render_mode"]
    extra = request.get("extra_signals")
    tile_size = gsplat.rendering._resolve_tile_size(request["tile_size"], True, request["width"], request["height"])
    # Include numerical/layout constraints required by one launch; per-view poses, states and phases stay independent.
    key = (
        request["width"],
        request["height"],
        tile_size,
        mode,
        primary,
        extra_channels,
        request["camera_model"],
        request.get("rays") is not None,
        external_distortion_key,
        request["rolling_shutter"],
        request["return_normals"],
        type(request["renderer_config"]),
        request["means"].device,
        request["means"].dtype,
        request["sh_degree"],
        request["colors"].dtype,
        request["colors"].shape[-2] if request["sh_degree"] is not None else None,
        request.get("extra_signals_sh_degree"),
        extra.dtype if extra is not None else None,
        extra.shape[-2] if extra is not None and request.get("extra_signals_sh_degree") is not None else None,
        request["viewmats_rs"] is not None,
        request.get("masks") is not None,
        tuple(request["fourier_albedo"].shape[-2:]) if request.get("fourier_albedo") is not None else None,
        tuple(
            (name, tuple(request[name].shape[-1:]) if request.get(name) is not None else None)
            for name in ("radial_coeffs", "tangential_coeffs", "thin_prism_coeffs")
        ),
    )
    return key


def _render_visibility(renderer, meta, active_tile_mask, packed, sparse):
    """Derive per-Gaussian visibility and optional pre-mask visibility, retaining sparse/packed limitations."""
    visibility = None
    radii = meta.get("radii")
    if radii is not None:
        if radii.ndim > 1:
            radii = radii.amax(dim=-1)
        visibility = radii.reshape(-1) > 0
    frustum_visibility: Optional[torch.Tensor] = None
    if active_tile_mask is not None and not packed:
        tiles_per_gauss = meta.get("tiles_per_gauss")
        if tiles_per_gauss is not None:
            active_vis = tiles_per_gauss.reshape(-1) > 0
            frustum_visibility = visibility if visibility is not None else torch.ones_like(active_vis)
            visibility = active_vis if visibility is None else (visibility & active_vis)
        elif not renderer._warned_missing_tiles_per_gauss:
            renderer._warned_missing_tiles_per_gauss = True
            logging.getLogger(__name__).warning(
                "[tile_mask] active_tile_mask is set and packed=False, but gsplat returned no "
                "meta['tiles_per_gauss']; mask-aware visibility (SelectiveAdam skipping and "
                "regularizer filtering) is unavailable and visibility stays frustum-only. "
                "Rendering itself still honors the mask. This usually means the pinned gsplat "
                "build renamed or gated that meta key -- check the gsplat pin."
            )
    elif active_tile_mask is not None and not renderer._warned_packed_active_tile_mask:
        renderer._warned_packed_active_tile_mask = True
        logging.getLogger(__name__).warning(
            "[tile_mask] active_tile_mask is set but the renderer runs with packed=True; "
            "mask-aware visibility (SelectiveAdam skipping and regularizer filtering) is "
            "unavailable because tiles_per_gauss is (nnz,) rather than per-Gaussian in "
            "packed mode. Rendering itself still honors the mask. Set packed: false (the "
            "3dgut active-tiling path does so automatically) to get mask-aware visibility."
        )

    if visibility is not None:
        visibility = visibility.float().contiguous()
    if frustum_visibility is not None:
        frustum_visibility = frustum_visibility.float().contiguous()
    if sparse:
        return None, None
    return visibility, frustum_visibility


def _finish_render_buffers(renderer, prepared, colors, alphas, meta):
    """Convert raster channels to flat per-view buffers, applying activations and radiance clipping once."""
    request, outputs = prepared.raster_kwargs, prepared.outputs
    count, pixels = colors.shape[0], request["width"] * request["height"]
    rgb = colors[..., :3].reshape(count, pixels, 3) if outputs["enable_features"] else None
    distance = None
    if outputs["enable_distance"] or not outputs["enable_features"]:
        distance = colors[..., 3 if outputs["enable_features"] else 0].reshape(count, pixels)
    normal = meta.get("normals") if outputs["enable_normals"] else None
    normal = normal.reshape(count, pixels, 3) if normal is not None and normal.numel() else None
    extra = None
    if request.get("extra_signals") is not None:
        extra = meta.get("render_extra_signals")
        assert extra is not None, "gsplat should have returned meta.render_extra_signals"
    signals = (
        ExtraSignal.from_packed_tensor(extra.reshape(-1, extra.shape[-1]), prepared.extra_ray_signal_infos)
        if extra is not None
        else None
    )
    visibility, frustum = _render_visibility(
        renderer, meta, request.get("masks"), request["packed"], request.get("segments") is not None
    )
    if rgb is not None and renderer._clamp_rgb:
        rgb = rgb.clamp(0.0, 1.0)
    return _RenderedBuffers(
        rgb,
        alphas.reshape(count, pixels),
        distance,
        normal,
        signals,
        visibility.reshape(count, -1) if visibility is not None else None,
        frustum.reshape(count, -1) if frustum is not None else None,
    )


def _take_render_result(buffers, index, gaussian_count) -> GaussiansRenderReturn:
    """Expose one view's shared output slices and discard padded Gaussian visibility entries."""
    pixels = buffers.opacity.shape[-1]
    extra = None
    if buffers.extra_signals is not None:
        # Extra signals use flattened view-major pixels; select the same view span as the image buffers.
        extra = ExtraSignal.from_tuple(
            tuple(
                value[index * pixels : (index + 1) * pixels] if value is not None else None
                for value in buffers.extra_signals.to_tuple()
            )
        )
    return GaussiansRenderReturn(
        rgb=buffers.rgb[index] if buffers.rgb is not None else None,
        opacity=buffers.opacity[index],
        distance=buffers.distance[index] if buffers.distance is not None else None,
        normal=buffers.normal[index] if buffers.normal is not None else None,
        extra_ray_signals=extra,
        visibility=buffers.visibility[index, :gaussian_count] if buffers.visibility is not None else None,
        frustum_visibility=buffers.frustum_visibility[index, :gaussian_count]
        if buffers.frustum_visibility is not None
        else None,
    )


def _render_single_view(renderer, inputs: _BatchRenderInputs, index: int):
    """Pass one view and its Fourier snapshot directly to the scalar renderer."""
    if inputs.fourier_folds is not None:
        renderer._fourier_fold_ref = inputs.fourier_folds[index]
    return renderer.render(
        inputs.rendering_data[index],
        inputs.gaussian_parameters[index],
        inputs.n_active_features,
        inputs.extra_ray_signal_infos,
        frame_meta=inputs.frame_meta[index],
        **({"requested_outputs": inputs.requested_outputs} if inputs.requested_outputs is not None else {}),
    )
