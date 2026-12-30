# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native batched Gaussian packing, projection, shading, sorting and rasterization.

Workspace tensors belong to the current invocation. Consecutive input views and
shared Fourier volumes retain their storage whenever the native layouts allow it."""

from __future__ import annotations

import math

from typing import Any

import gsplat
import gsplat.cuda._wrapper as gsplat_cuda
import torch

from nurec.models.gaussians import renderers_batch_prepare
from nurec.models.gaussians.renderers_batch_types import (
    _BatchFeatures,
    _BatchGeometry,
    _BatchProjection,
    _BatchTiles,
    _FeatureInputs,
)
from nurec.utils.profiling import ScopedTimer
from nurec.utils.tensor_views import cat_views_or_copy, stack_views_or_copy


def _prepare_camera_batch(
    requests, *, ftheta_coeffs: gsplat.FThetaCameraDistortionBatchedParams | None = None, fourier_phases=None
):
    """Prepare current geometry, projected features and sorted tiles in the existing execution order."""
    geometry = _pack_batch_geometry(requests)
    projection = _project_batch_geometry(geometry, ftheta_coeffs)
    features = _evaluate_batch_features(geometry, projection, fourier_phases)
    tiles = _intersect_batch_tiles(geometry, projection)
    return dict(
        counts=geometry.packer.counts,
        means=geometry.means,
        quats=geometry.quats,
        scales=geometry.scales,
        opacities=geometry.opacities,
        viewmats=geometry.viewmats,
        viewmats_rs=geometry.viewmats_rs,
        intrinsics=geometry.intrinsics,
        radial_coeffs=geometry.packer.per_image("radial_coeffs"),
        tangential_coeffs=geometry.packer.per_image("tangential_coeffs"),
        thin_prism_coeffs=geometry.packer.per_image("thin_prism_coeffs"),
        features=features.values,
        packed_params=projection.packed_params,
        flatten_ids=tiles.flatten_ids,
        offsets=tiles.offsets,
        radii=projection.radii,
        tiles_per_gauss=tiles.per_gaussian,
        tile_size=tiles.tile_size,
        ftheta_coeffs=projection.ftheta_coeffs,
        ut_params=projection.ut_params,
        camera_model=projection.camera_model,
        primary_channels=features.primary_channels,
        extra_channels=features.extra_channels,
    )


def _rasterize_camera_batch(
    requests, *, ftheta_coeffs: gsplat.FThetaCameraDistortionBatchedParams | None = None, fourier_phases=None
):
    """Prepare, rasterize and expose per-view results without retaining per-call data for reuse."""
    with ScopedTimer("GSplatRenderer/render_batch/prepare"):
        first = _prepare_camera_batch(requests, ftheta_coeffs=ftheta_coeffs, fourier_phases=fourier_phases)
    colors, alphas, normals = _launch_batch_raster(requests, first)
    colors, extra = _split_batch_channels(requests[0], first, colors, alphas)
    return _slice_batch_outputs(first, colors, alphas, extra, normals)


class _GaussianBatchPacker:
    """Invocation-owned Gaussian packing; source views are reused when consecutive.

    requests retains input dictionaries in view order. counts records original
    Gaussian counts; batch_size is the view count and n is the padded row count.
    device is the common CUDA device. row_ids is an optional (batch_size*n,)
    int64 gather map; row_mask is an optional (batch_size,n) bool validity mask.
    Both tensors live on device for this call only; None means padding is unnecessary.
    """

    def __init__(self, requests):
        """Compute one gather/validity map for views with unequal Gaussian counts."""
        counts = [item["means"].shape[-2] for item in requests]
        batch_size, n = len(requests), max(counts)
        device = requests[0]["means"].device

        # Packing uses one concatenation per attribute. If Gaussian counts differ,
        # one batched gather pads the rows; a batched validity mask excludes padding.
        row_ids = row_mask = None
        if min(counts) != n:
            count_tensor = renderers_batch_prepare._upload_camera_batch_metadata(
                counts, device=device, dtype=torch.int64
            )
            rows = torch.arange(n, device=device).unsqueeze(0)
            starts = count_tensor.cumsum(0) - count_tensor
            row_ids = (rows.minimum(count_tensor[:, None] - 1) + starts[:, None]).flatten()
            row_mask = rows < count_tensor[:, None]

        self.requests = requests
        self.counts, self.batch_size, self.n = counts, batch_size, n
        self.device, self.row_ids, self.row_mask = device, row_ids, row_mask

    def pack(self, values: list[torch.Tensor]) -> torch.Tensor:
        """Reuse consecutive tensor views, or concatenate and pad Gaussian rows without changing their values."""
        first = values[0]
        if self.row_ids is None and first.is_contiguous():
            storage = first.untyped_storage().data_ptr()
            # All inputs must be consecutive slices of one allocation before rebuilding a zero-copy batch view.
            if all(
                value.shape == first.shape
                and value.is_contiguous()
                and value.untyped_storage().data_ptr() == storage
                and value.storage_offset() == first.storage_offset() + index * first.numel()
                for index, value in enumerate(values)
            ):
                return first.as_strided((self.batch_size, *first.shape), (first.numel(), *first.stride()))
        packed = torch.cat(values, dim=0)
        if self.row_ids is not None:
            packed = packed.index_select(0, self.row_ids)
        return packed.reshape(self.batch_size, self.n, *packed.shape[1:]).contiguous()

    def geometry(self, name):
        """Pack a per-Gaussian attribute, removing only its existing singleton scene dimension."""
        return self.pack([item[name].squeeze(0) for item in self.requests])

    def per_image(self, name):
        """Reassemble per-view tensors, sharing consecutive storage and retaining optional absence."""
        if self.requests[0].get(name) is None:
            return None
        return cat_views_or_copy([item[name] for item in self.requests]).contiguous()


def _pack_batch_geometry(requests):
    """Pack current Gaussian states and camera matrices, masking only padded Gaussian rows."""
    packer = _GaussianBatchPacker(requests)
    means, quats, scales = (packer.geometry(name) for name in ("means", "quats", "scales"))
    opacities = packer.geometry("opacities")
    if packer.row_mask is not None:
        opacities = opacities * packer.row_mask
    viewmats = packer.per_image("viewmats")
    assert viewmats is not None
    viewmats_rs = packer.per_image("viewmats_rs")
    intrinsics = packer.per_image("Ks")
    assert intrinsics is not None
    return _BatchGeometry(packer, means, quats, scales, opacities, viewmats, viewmats_rs, intrinsics)


def _project_batch_geometry(geometry: _BatchGeometry, ftheta_coeffs: gsplat.FThetaCameraDistortionBatchedParams | None):
    """Project every view in one launch, retaining per-view lens coefficients and shutter transforms."""
    requests = geometry.packer.requests
    request = requests[0]
    batch_size, n, device = geometry.packer.batch_size, geometry.packer.n, geometry.packer.device
    row_mask = geometry.packer.row_mask
    packed_params = torch.empty((batch_size * n, 3, 4), dtype=torch.float32, device=device)
    camera_model = gsplat_cuda._make_lazy_cuda_obj(f"CameraModelType.{request['camera_model'].upper()}")
    if request["camera_model"] == "ftheta":
        if ftheta_coeffs is None:
            # The native batched object retains all calibration tensors through projection and rasterization.
            ftheta_coeffs = renderers_batch_prepare._prepare_ftheta_table(
                [item["ftheta_coeffs"] for item in requests], device
            ).native
    else:
        ftheta_coeffs = None
    ut_params = request.get("ut_params")
    if ut_params is None:
        ut_params = gsplat.rendering.UnscentedTransformParameters()

    with (
        torch.cuda.nvtx.range(f"GSplatRenderer/render_batch/projection(cameras={batch_size})"),
        ScopedTimer("GSplatRenderer/render_batch/projection"),
    ):
        radii, means2d, depths, _, _ = _launch_batch_projection(
            geometry, request, packed_params, camera_model, ut_params, ftheta_coeffs
        )
        if row_mask is not None:
            radii = radii * row_mask[:, None, :, None]
        valid = (radii > 0).all(dim=-1)
    return _BatchProjection(radii, means2d, depths, valid, packed_params, ftheta_coeffs, ut_params, camera_model)


def _launch_batch_projection(geometry, request, packed_params, camera_model, ut_params, ftheta_coeffs):
    """Project with the retained batched owner in the native calibration argument."""
    per_image = geometry.packer.per_image
    return gsplat_cuda._make_lazy_cuda_func("projection_ut_3dgs_fused_with_packed_params")(
        means=geometry.means,
        quats=geometry.quats,
        scales=geometry.scales,
        opacities=geometry.opacities,
        viewmats0=geometry.viewmats,
        viewmats1=geometry.viewmats_rs,
        Ks=geometry.intrinsics,
        image_width=request["width"],
        image_height=request["height"],
        eps2d=request["eps2d"],
        near_plane=request["near_plane"],
        far_plane=request["far_plane"],
        radius_clip=request["radius_clip"],
        calc_compensations=False,
        camera_model=camera_model,
        global_z_order=request["global_z_order"],
        ut_params=ut_params,
        rs_type=request["rolling_shutter"],
        radial_coeffs=per_image("radial_coeffs"),
        tangential_coeffs=per_image("tangential_coeffs"),
        thin_prism_coeffs=per_image("thin_prism_coeffs"),
        ftheta_coeffs=ftheta_coeffs,
        lidar_coeffs=None,
        external_distortion_params=request.get("external_distortion_coeffs"),
        packed_params=packed_params,
    )


def _pack_feature_inputs(geometry: _BatchGeometry):
    """Pack color/extra coefficients and derive the exact channel and shutter-direction requirements."""
    requests = geometry.packer.requests
    request = requests[0]
    counts, viewmats_rs = geometry.packer.counts, geometry.viewmats_rs
    mode = request["render_mode"]
    has_color = gsplat.rendering.render_mode_has_color(mode)
    has_depth = gsplat.rendering.render_mode_has_depth_channel(mode)
    hit_distance = gsplat.rendering.render_mode_has_hit_distance(mode)
    degree = request["sh_degree"]
    colors = geometry.packer.pack(
        [
            item["colors"] if degree is not None else item["colors"].reshape(count, -1)
            for item, count in zip(requests, counts, strict=True)
        ]
    )
    extra_degree = request.get("extra_signals_sh_degree")
    extra = request.get("extra_signals")
    if extra is not None:
        extra = geometry.packer.pack(
            [
                item["extra_signals"] if extra_degree is not None else item["extra_signals"].reshape(count, -1)
                for item, count in zip(requests, counts, strict=True)
            ]
        )
    primary_channels = colors.shape[-1] if has_color else 0
    extra_channels = extra.shape[-1] if extra is not None else 0
    needs_dirs = (has_color and (degree or 0) > 0) or (extra is not None and (extra_degree or 0) > 0)
    sh_viewmats_rs = viewmats_rs if needs_dirs else None
    return _FeatureInputs(
        colors,
        extra,
        degree,
        extra_degree,
        primary_channels,
        extra_channels,
        has_color,
        has_depth,
        hit_distance,
        sh_viewmats_rs,
    )


def _fused_batch_features(geometry: _BatchGeometry, projection: _BatchProjection, inputs: _FeatureInputs):
    """Evaluate spherical harmonics and assemble color/extra/depth channels in one native launch."""
    means, viewmats = geometry.means, geometry.viewmats
    batch_size, n = geometry.packer.batch_size, geometry.packer.n
    colors, extra, degree = inputs.colors, inputs.extra, inputs.degree
    primary_channels, extra_channels = inputs.primary_channels, inputs.extra_channels
    has_depth, hit_distance = inputs.has_depth, inputs.hit_distance
    sh_viewmats_rs, depths, valid = inputs.sh_viewmats_rs, projection.depths, projection.valid
    # The same fused fp16/fp32 SH evaluator as singleton rendering.
    # Only the coefficient lookup gains a scene-batch dimension.
    features = means.new_empty((batch_size, 1, n, primary_channels + extra_channels + int(has_depth)))
    gsplat_cuda._make_lazy_cuda_func("assemble_proj_features_unpacked_fwd")(
        degrees_to_use=degree,
        B=batch_size,
        C=1,
        N=n,
        Dc=primary_channels,
        E=extra_channels,
        color_post=2,
        extra_post=0,
        has_depth=has_depth,
        depth_is_zero=hit_distance,
        extra_has_c=False,
        means=means,
        viewmats=viewmats,
        viewmats_rs=sh_viewmats_rs,
        coeffs=colors,
        extra=extra,
        depths=depths if has_depth and not hit_distance else None,
        masks=valid,
        out=features,
        relu_mask=None,
    )
    return features


def _project_batch_colors(
    geometry: _BatchGeometry, projection: _BatchProjection, inputs: _FeatureInputs, fourier_phases
):
    """Evaluate color SH with shared or per-state Fourier volumes, retaining direct RGB views."""
    if inputs.degree is None:
        return inputs.colors.unsqueeze(1)
    requests = geometry.packer.requests
    fourier_albedo = None
    theta = None
    row_range = None
    if requests[0].get("fourier_albedo") is not None:
        volumes = [item["fourier_albedo"] for item in requests]
        ranges = [item["fourier_row_range"] for item in requests]
        first = volumes[0]
        if all(row_range_i == ranges[0] for row_range_i in ranges):
            # One window of the collected Gaussians for every state. Frames of one artifact share a single
            # [R,F,D] volume; distinct volumes of equal size stack to [B,R,F,D].
            row_range = ranges[0]
            shared = all(
                volume.data_ptr() == first.data_ptr()
                and volume.shape == first.shape
                and volume.stride() == first.stride()
                for volume in volumes
            )
            fourier_albedo = first.contiguous() if shared else torch.stack(volumes)
        else:
            # Distinct scenes: each volume covers all of its own Gaussians, and the batch pads every scene to
            # the common row count with zero-opacity Gaussians, so zero-padding the volumes is invisible.
            rows = geometry.means.shape[-2]
            if any(item["means"].shape[-2] != end or start != 0 for item, (start, end) in zip(requests, ranges)):
                raise ValueError("Batched Fourier with differing row ranges requires each volume to cover its scene")
            fourier_albedo = torch.stack(
                [torch.nn.functional.pad(v, (0, 0, 0, 0, 0, rows - v.shape[0])) for v in volumes]
            )
            row_range = (0, rows)
        theta = fourier_phases if fourier_phases is not None else [item["fourier_theta"] for item in requests]
    colors = gsplat.spherical_harmonics_with_batched_coeffs(
        inputs.degree,
        geometry.means,
        geometry.viewmats,
        inputs.colors,
        projection.valid,
        inputs.sh_viewmats_rs,
        fourier_albedo=fourier_albedo,
        fourier_theta=theta,
        fourier_row_range=row_range,
    )
    return torch.clamp_min(colors + 0.5, 0.0)


def _separate_batch_features(
    geometry: _BatchGeometry, projection: _BatchProjection, inputs: _FeatureInputs, fourier_phases
):
    """Assemble separately evaluated color, optional extra SH, and depth channels in raster order."""
    parts = []
    if inputs.has_color:
        parts.append(_project_batch_colors(geometry, projection, inputs, fourier_phases))
    if inputs.extra is not None:
        if inputs.extra_degree is None:
            projected_extra = inputs.extra.unsqueeze(1)
        else:
            projected_extra = (
                gsplat_cuda._make_lazy_cuda_func("spherical_harmonics_with_batched_coeffs_fwd")(
                    degrees_to_use=inputs.extra_degree,
                    means=geometry.means,
                    viewmats=geometry.viewmats,
                    coeffs=inputs.extra,
                    masks=projection.valid,
                    viewmats_rs=inputs.sh_viewmats_rs,
                )
                + 0.5
            )
        parts.append(projected_extra)
    if inputs.has_depth:
        parts.append((torch.zeros_like(projection.depths) if inputs.hit_distance else projection.depths).unsqueeze(-1))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def _evaluate_batch_features(geometry: _BatchGeometry, projection: _BatchProjection, fourier_phases):
    """Choose the existing fused or separate shading path inside the same feature profiling stage."""
    inputs = _pack_feature_inputs(geometry)
    request = geometry.packer.requests[0]
    # The fused evaluator supports color SH with optional direct float32 extras, without Fourier replacement.
    fused = (
        request.get("fourier_albedo") is None
        and inputs.has_color
        and inputs.degree is not None
        and (inputs.extra is None or (inputs.extra_degree is None and inputs.extra.dtype == torch.float32))
        and geometry.means.dtype == torch.float32
    )
    with (
        torch.cuda.nvtx.range(f"GSplatRenderer/render_batch/SH(cameras={geometry.packer.batch_size})"),
        ScopedTimer("GSplatRenderer/render_batch/features"),
    ):
        values = (
            _fused_batch_features(geometry, projection, inputs)
            if fused
            else _separate_batch_features(geometry, projection, inputs, fourier_phases)
        )
    return _BatchFeatures(values, inputs.primary_channels, inputs.extra_channels)


def _intersect_batch_tiles(geometry: _BatchGeometry, projection: _BatchProjection):
    """Intersect projected bounds with active tiles and sort all views in one native call."""
    request = geometry.packer.requests[0]
    batch_size, n = geometry.packer.batch_size, geometry.packer.n
    means2d, radii, depths = projection.means2d, projection.radii, projection.depths
    tile_size = gsplat.rendering._resolve_tile_size(request["tile_size"], True, request["width"], request["height"])
    tile_width = math.ceil(request["width"] / tile_size)
    tile_height = math.ceil(request["height"] / tile_size)
    mask = geometry.packer.per_image("masks")
    if mask is not None:
        mask = mask.reshape(batch_size, tile_height, tile_width)
    with (
        torch.cuda.nvtx.range(f"GSplatRenderer/render_batch/intersect_sort(cameras={batch_size})"),
        ScopedTimer("GSplatRenderer/render_batch/intersect_sort"),
    ):
        tiles_per_gauss, _, flatten_ids, offsets = gsplat_cuda._make_lazy_cuda_func("intersect_tile_with_offsets")(
            means2d=means2d.reshape(batch_size, n, 2),
            radii=radii.reshape(batch_size, n, 2),
            depths=depths.reshape(batch_size, n),
            conics=None,
            opacities=None,
            image_ids=None,
            gaussian_ids=None,
            n_images=batch_size,
            tile_size=tile_size,
            tile_width=tile_width,
            tile_height=tile_height,
            sort=True,
            segmented=False,
            tile_mask=mask,
        )
    return _BatchTiles(
        tiles_per_gauss.reshape(batch_size, 1, n),
        flatten_ids,
        offsets.reshape(batch_size, 1, tile_height, tile_width),
        tile_size,
    )


def _launch_batch_raster(requests, first):
    """Rasterize with shared NRE ray storage or GSplat-generated rays from prepared calibration."""
    request = requests[0]
    # Other NRE stages still consume RenderingData rays. Only explicit raster input is optional here.
    # Consecutive input slices share storage; GSplat mode avoids assembling this full-image argument.
    rays = None
    if request.get("rays") is not None:
        rays = (
            stack_views_or_copy([item["rays"].reshape(request["height"], request["width"], 6) for item in requests])
            .unsqueeze(1)
            .contiguous()
        )
    # The same batched owner survives projection and rasterization, including internally generated rays.
    mode = request["render_mode"]
    with (
        torch.cuda.nvtx.range(f"GSplatRenderer/render_batch/rasterization(cameras={len(requests)})"),
        ScopedTimer("GSplatRenderer/render_batch/rasterization"),
    ):
        render_colors, render_alphas, _, _, normals = gsplat_cuda._make_lazy_cuda_func(
            "rasterize_to_pixels_from_world_3dgs_with_packed_params"
        )(
            means=first["means"],
            quats=first["quats"],
            scales=first["scales"],
            packed_params=first["packed_params"],
            colors=first["features"],
            opacities=first["opacities"].unsqueeze(1),
            backgrounds=None,
            masks=None,
            image_width=request["width"],
            image_height=request["height"],
            tile_size=first["tile_size"],
            viewmats0=first["viewmats"],
            viewmats1=first["viewmats_rs"],
            Ks=first["intrinsics"],
            camera_model=first["camera_model"],
            ut_params=first["ut_params"],
            rs_type=request["rolling_shutter"],
            rays=rays,
            radial_coeffs=first["radial_coeffs"],
            tangential_coeffs=first["tangential_coeffs"],
            thin_prism_coeffs=first["thin_prism_coeffs"],
            ftheta_coeffs=first["ftheta_coeffs"],
            lidar_coeffs=None,
            external_distortion_params=request.get("external_distortion_coeffs"),
            tile_offsets=first["offsets"],
            flatten_ids=first["flatten_ids"],
            return_sample_counts=False,
            use_hit_distance=gsplat.rendering.render_mode_has_hit_distance(mode),
            return_normals=request["return_normals"],
            renderer_config=gsplat.rendering._renderer_config_type(request["renderer_config"]),
            return_last_ids=False,
            unsafe_masked_tile_outputs=False,
        )
    return render_colors, render_alphas, normals


def _split_batch_channels(request, first, render_colors, render_alphas):
    """Separate extra channels and apply expected-depth normalization in the existing order."""
    mode = request["render_mode"]
    primary = first["primary_channels"]
    extras = first["extra_channels"]
    rendered_extra = render_colors[..., primary : primary + extras] if extras else None
    has_depth = gsplat.rendering.render_mode_has_depth_channel(mode)
    expected_depth = gsplat.rendering.render_mode_has_expected_depth(mode)
    if extras and has_depth:
        depth = render_colors[..., -1:]
        if expected_depth:
            depth = depth / render_alphas.clamp_min(1e-10)
        render_colors = torch.cat((render_colors[..., :primary], depth), dim=-1)
    elif extras:
        render_colors = render_colors[..., :primary]
    elif expected_depth:
        depth = render_colors[..., -1:] / render_alphas.clamp_min(1e-10)
        render_colors = torch.cat((render_colors[..., :-1], depth), dim=-1)
    return render_colors, rendered_extra


def _slice_batch_outputs(first, render_colors, render_alphas, rendered_extra, normals):
    """Return views retaining shared raster buffers and trimming only padded per-Gaussian metadata."""
    buffers: dict[str, Any] = {
        "colors": render_colors,
        "alphas": render_alphas,
        "radii": first["radii"],
        "tiles_per_gauss": first["tiles_per_gauss"],
        "extra": rendered_extra,
        "normals": normals,
    }
    outputs = []
    for index, count in enumerate(first["counts"]):
        meta: dict[str, Any] = {
            "radii": first["radii"][index : index + 1, :, :count],
            "tiles_per_gauss": first["tiles_per_gauss"][index : index + 1, :, :count],
            "_camera_batch_buffers": buffers,
        }
        if rendered_extra is not None:
            meta["render_extra_signals"] = rendered_extra[index : index + 1]
        if normals is not None and normals.numel() > 0:
            meta["normals"] = normals[index : index + 1]
        # Slices retain their common output allocation; no persistent scratch buffers can overwrite later results.
        outputs.append((render_colors[index : index + 1], render_alphas[index : index + 1], meta))
    return outputs
