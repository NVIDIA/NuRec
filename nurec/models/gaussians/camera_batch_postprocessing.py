# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flattened inference finishing for multiple independently calibrated cameras."""

from __future__ import annotations

import logging

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import fields
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from nurec.models.post_processing import (
    BilateralGridPerCamera,
    BilateralGridPerFrame,
    DinoV2PEPostProcessing,
    PPISPLegacyPostProcessing,
    PPISPPostProcessing,
)
from nurec.models.post_processings.ppisp_batch import apply_camera_batch
from nurec.utils.batch import DataAndRenderingBatch, RectSubsampled
from nurec.utils.camera_batch_metadata import PreparedCameraBatchLayout, get_camera_batch_metadata
from nurec.utils.profiling import ScopedTimer
from nurec.utils.tensor_views import cat_views_or_copy
from nurec.utils.types import ExtraSignal, GaussiansCompositeReturn, GaussiansRenderReturn


if TYPE_CHECKING:
    from nurec.models.gaussians.gaussians_composite import GaussiansComposite


log = logging.getLogger(__name__)


def _cat_optional(values: Sequence[torch.Tensor | None], name: str) -> torch.Tensor | None:
    """Concatenate matching optional outputs, preserving adjacent shared storage when possible."""
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError(f"Camera batching requires matching optional output fields ({name}).")
    return cat_views_or_copy([value for value in values if value is not None], dim=0).contiguous()


def _combine(outputs: Sequence[GaussiansCompositeReturn]) -> GaussiansCompositeReturn:
    """Flatten per-view pixel outputs in caller order while retaining optional-channel consistency."""
    cameras = []
    for output in outputs:
        assert output.rendered_cam is not None
        cameras.append(output.rendered_cam)
    values: dict[str, Any] = {
        name: _cat_optional([getattr(camera, name) for camera in cameras], name)
        for name in ("rgb", "opacity", "distance", "normal")
    }
    if any(camera.extra_ray_signals is not None for camera in cameras):
        # Gather each optional channel across views without losing absent-channel consistency.
        values["extra_ray_signals"] = ExtraSignal(
            **{
                field.name: _cat_optional(
                    [
                        getattr(camera.extra_ray_signals, field.name) if camera.extra_ray_signals is not None else None
                        for camera in cameras
                    ],
                    field.name,
                )
                for field in fields(ExtraSignal)
            }
        )
    return GaussiansCompositeReturn(rendered_cam=GaussiansRenderReturn(**values))


def _pixel_layout(
    batches: Sequence[DataAndRenderingBatch],
) -> list[tuple[int, int, int, int, int, int, int, int, int]]:
    """Build ordered pixel ranges, crop geometry and sensor/training IDs for post-processing kernels."""
    layout = []
    offset = 0
    for batch in batches:
        assert batch.rendering is not None and batch.rendering.camera is not None
        assert batch.data.camera is not None and len(batch.data.camera.meta) == 1
        camera = batch.rendering.camera
        meta = batch.data.camera.meta[0]
        subsample = meta.subsample
        if subsample is None:
            subsample = RectSubsampled.from_subsample(
                original_width=camera.w, original_height=camera.h, width=camera.w, height=camera.h
            )
        if not isinstance(subsample, RectSubsampled):
            raise ValueError("Camera batch postprocessing requires rectangular camera samples.")
        width, height = subsample.downsampled_resolution()
        count = camera.h * camera.w
        if subsample.width * subsample.height != count:
            raise ValueError("Camera postprocessing crop does not match the rendered pixel count.")
        layout.append(
            (
                offset,
                count,
                subsample.width,
                subsample.i,
                subsample.j,
                width,
                height,
                meta.unique_sensor_idx,
                meta.training_frame_idx,
            )
        )
        offset += count
    return layout


def _pixel_coordinates(layout, device, metadata_tensor=None):
    """Build crop-aware coordinates, reusing the prepared layout upload when available."""
    device = torch.device(device)
    if metadata_tensor is None:
        table_cpu = torch.tensor(layout, dtype=torch.int64, pin_memory=device.type == "cuda")
        table = table_cpu.to(device=device, non_blocking=True)
    elif isinstance(metadata_tensor, PreparedCameraBatchLayout):
        table = metadata_tensor.tensor_for(layout, device)
    else:
        table = metadata_tensor
    count = sum(row[1] for row in layout)
    camera_ids = torch.repeat_interleave(
        torch.arange(len(layout), device=device),
        table[:, 1],
        output_size=count,
    )
    # Convert flattened pixel indices to crop-local coordinates, then add crop origins.
    local = torch.arange(count, device=device) - table[:, 0][camera_ids]
    widths = table[:, 2][camera_ids]
    coords = (
        torch.stack(
            (
                local.remainder(widths) + table[:, 3][camera_ids],
                local.div(widths, rounding_mode="floor") + table[:, 4][camera_ids],
            ),
            dim=-1,
        ).float()
        + 0.5
    )
    return coords


def _apply_postprocessing(post_processings, output, layout, metadata_tensor=None) -> None:
    """Use the differentiable stage interface and retain the fused inference PPISP path."""
    camera = output.rendered_cam
    assert camera is not None
    pixel_coords = None
    resolutions = [(row[5], row[6]) for row in layout]
    sensors = [row[7] for row in layout]
    frames = [row[8] for row in layout]
    row_counts = [row[1] for row in layout]
    # Keep the stages' vectorized equal-size path for uniform camera groups.
    rows_per_view = row_counts[0] if row_counts and all(count == row_counts[0] for count in row_counts) else row_counts
    for stage in post_processings:
        with (
            torch.cuda.nvtx.range(f"GaussiansComposite/camera_batch/postprocessing/{stage.__class__.__name__}"),
            ScopedTimer(f"GaussiansComposite/post_processing/post_processing/{stage.__class__.__name__}"),
        ):
            if isinstance(stage, DinoV2PEPostProcessing):
                extras = camera.extra_ray_signals
                if stage.config.test_no_pe_map or extras is None or extras.dinov2_feats is None:
                    continue
                device = extras.dinov2_feats.device
            elif isinstance(
                stage, (PPISPPostProcessing, PPISPLegacyPostProcessing, BilateralGridPerCamera, BilateralGridPerFrame)
            ):
                if camera.rgb is None:
                    continue
                device = camera.rgb.device
                if isinstance(stage, PPISPPostProcessing):
                    # Keep Michael's native no-grad kernel and its prepared-layout ownership.
                    camera.rgb = apply_camera_batch(stage.ppisp, camera.rgb, layout, metadata_tensor=metadata_tensor)
                    continue
            else:
                raise ValueError(f"Camera batching does not support postprocessing {type(stage).__name__}.")

            if pixel_coords is None:
                pixel_coords = _pixel_coordinates(layout, device, metadata_tensor)
            stage.forward_batched(
                output,
                pixel_coords=pixel_coords,
                resolutions=resolutions,
                training_frame_idxs=frames,
                unique_sensor_idxs=sensors,
                rows_per_view=rows_per_view,
            )


def _black_inactive_tiles(model, batches, rgb) -> None:
    # A group shares tile geometry, not calibration, pose, or timestamp.
    """Expand compatible tile masks together and black only inactive pixels in the combined RGB tensor."""
    groups = defaultdict(list)
    masks: list[torch.Tensor | None] = [None] * len(batches)
    counts = []
    for index, batch in enumerate(batches):
        camera = batch.rendering.camera
        counts.append(camera.h * camera.w)
        mask = camera.active_tile_mask
        if mask is None:
            continue
        geometry = model._active_camera_tile_size(camera.w, camera.h)
        if geometry is None:
            log.warning("[tile_mask] Camera renderer exposes no tile geometry; skipping inactive-tile blacking.")
            continue
        tile_h, tile_w = geometry
        covered = mask.shape[0] * min(mask.shape[1] * tile_h, camera.h) * min(mask.shape[2] * tile_w, camera.w)
        if covered != counts[-1]:
            log.warning("[tile_mask] Active tile mask does not cover this camera; skipping inactive-tile blacking.")
            continue
        key = (camera.h, camera.w, tile_h, tile_w, tuple(mask.shape[1:]))
        groups[key].append((index, mask))
    if not groups:
        return
    for (height, width, tile_h, tile_w, _), entries in groups.items():
        expanded = torch.cat([mask for _, mask in entries], dim=0)
        expanded = expanded.repeat_interleave(tile_h, dim=1).repeat_interleave(tile_w, dim=2)
        expanded = expanded[:, :height, :width].reshape(len(entries), -1)
        for row, (index, _) in enumerate(entries):
            masks[index] = expanded[row]
    all_active = None
    if any(mask is None for mask in masks):
        all_active = torch.ones(max(counts), device=rgb.device, dtype=torch.bool)
    pixel_mask = torch.cat(
        # A missing mask guarantees the shared all-active fallback was allocated above.
        [
            mask if mask is not None else cast(torch.Tensor, all_active)[:count]
            for mask, count in zip(masks, counts, strict=True)
        ]
    )
    rgb.masked_fill_(~pixel_mask[:, None], 0.0)


def finish_camera_batch(
    model: GaussiansComposite,
    batches: Sequence[DataAndRenderingBatch],
    outputs: Sequence[GaussiansCompositeReturn],
    *,
    enable_pp: bool = True,
    clamp_output: bool = True,
    render_background: bool = True,
) -> list[GaussiansCompositeReturn]:
    """Finish inference views together while keeping each view's output metadata.

    Python loops only assemble metadata and tensor views. GPU image operations
    operate on concatenated pixels (tile expansion groups share tile geometry).
    """
    if len(batches) != len(outputs):
        raise ValueError("Camera batches and outputs must have matching lengths.")
    if not outputs:
        return []
    if model.training or torch.is_grad_enabled():
        raise RuntimeError("Camera batch finishing is inference-only.")
    rendering_data = []
    for batch in batches:
        assert batch.rendering is not None and batch.rendering.camera is not None
        rendering_data.append(batch.rendering.camera)
    with torch.cuda.nvtx.range("GaussiansComposite/camera_batch/combine"):
        output = _combine(outputs)
    camera = output.rendered_cam
    assert camera is not None
    if camera.normal is not None:
        camera.normal = F.normalize(camera.normal, dim=-1)
    if render_background:
        with (
            torch.cuda.nvtx.range("GaussiansComposite/camera_batch/background"),
            ScopedTimer(f"GaussiansComposite/background/{model.background.__class__.__name__}"),
        ):
            directions = cat_views_or_copy([rd.rays.reshape(-1, 6)[:, 3:] for rd in rendering_data])
            model.background(directions, output, False)
    if camera.rgb is not None:
        _black_inactive_tiles(model, batches, camera.rgb)
    if enable_pp and len(model.post_processings):
        with torch.cuda.nvtx.range("GaussiansComposite/camera_batch/postprocessing"):
            with ScopedTimer("GaussiansComposite/post_processing/subsample"):
                layout = _pixel_layout(batches)
            prepared = get_camera_batch_metadata(rendering_data)
            # Cropped/general callers may carry full-frame metadata. Use it only
            # when CPU layout rows (including camera/frame IDs) match exactly.
            metadata_tensor = (
                prepared.prepared_postprocessing_layout
                if prepared is not None and prepared.postprocessing_layout_rows == tuple(layout)
                else None
            )
            _apply_postprocessing(model.post_processings, output, layout, metadata_tensor)
    if clamp_output and model.saturate_radiance and camera.rgb is not None:
        with torch.cuda.nvtx.range("GaussiansComposite/camera_batch/clamp"):
            camera.rgb = camera.rgb.clamp(0.0, 1.0)

    offset = 0
    for rd, original in zip(rendering_data, outputs, strict=True):
        assert original.rendered_cam is not None
        count = rd.h * rd.w
        # Slice each optional pixel channel back into its owning view without copying.
        values: dict[str, Any] = {
            name: value[offset : offset + count] if value is not None else None
            for name in ("rgb", "opacity", "distance", "normal")
            for value in (getattr(camera, name),)
        }
        if camera.extra_ray_signals is not None:
            # Constant-color backgrounds store a broadcast RGB vector, whereas
            # environment/MLP backgrounds store one RGB row per pixel.
            values["extra_ray_signals"] = ExtraSignal(
                **{
                    field.name: (
                        value
                        if value is None or (field.name == "rgb_background" and value.ndim == 1)
                        else value[offset : offset + count]
                    )
                    for field in fields(ExtraSignal)
                    for value in (getattr(camera.extra_ray_signals, field.name),)
                }
            )
        sliced = GaussiansRenderReturn(**values)
        for name in GaussiansRenderReturn._SCENE_LEVEL_FIELDS:
            setattr(sliced, name, getattr(original.rendered_cam, name))
        original.rendered_cam = sliced
        offset += count
    return list(outputs)
