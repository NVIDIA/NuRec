# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image conversion, output selection and bounded asynchronous disk saving."""

from __future__ import annotations

import json
import logging

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import torch

from nurec.utils.io.export.render_batch_types import BatchAxis, ImageExportOptions, RenderBatch
from nurec.utils.io.export.render_helpers import CameraOutputSubdir
from nurec.utils.tensor_views import cat_views_or_copy
from nurec.utils.visualize import scalar2img, sem2img


log = logging.getLogger(__name__)


def build_batch_export_names(batches: list[RenderBatch]) -> dict[int, str]:
    """Generate each group label once for metrics, captures and image metadata."""
    names = {}
    for batch in batches:
        if batch.batch_idx not in names:
            names[batch.batch_idx] = f"{batch.axis.name.lower()}-batch-{batch.batch_idx:03d}"
    return names


@dataclass
class _CameraOutputState:
    """Exporter-owned paths, image records and selected CPU samples for one camera."""

    # Output channel -> primary image directory.
    output_dirs: dict
    # Output channel -> optional diagnostic image directory.
    extra_dirs: dict
    # Primary image provenance records in export order.
    output_timestamps: list = field(default_factory=list)
    # Diagnostic image provenance records in export order.
    extra_timestamps: list = field(default_factory=list)
    # min/max -> (owned CPU image sample, render plan), retained until final export.
    best_samples: dict = field(default_factory=dict)
    # Suppress repeated warnings about semantic IDs outside the color lookup table.
    semantics_clip_warned: bool = False


class _ColorBatchDownloader:
    """Quantize and download selected RGB images together; return owned CPU bytes."""

    def __init__(self) -> None:
        """Own reusable CPU download buffers, keyed by source device and dtype."""
        # Device/dtype -> owned CPU uint8 [pixel_capacity, 3] storage reused after each download.
        self._buffers: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def download(self, frames) -> list[np.ndarray | None]:
        """Quantize compatible images together and return independent CPU arrays for asynchronous saves."""
        images: list[np.ndarray | None] = [None] * len(frames)
        groups: dict[tuple[torch.device, torch.dtype], list[tuple[int, torch.Tensor]]] = {}
        for index, frame in enumerate(frames):
            color = frame.color_image
            if color is not None:
                groups.setdefault((color.device, color.dtype), []).append((index, color))
        for key, entries in groups.items():
            colors = cat_views_or_copy([color.reshape(-1, 3) for _, color in entries], dim=0)
            packed_u8 = (colors * 255).clamp(0, 255).to(torch.uint8)
            buffer = self._buffers.get(key)
            if buffer is None or buffer.shape[0] < packed_u8.shape[0]:
                buffer = torch.empty_like(packed_u8, device="cpu", pin_memory=packed_u8.is_cuda)
                self._buffers[key] = buffer
            downloaded = buffer[: packed_u8.shape[0]]
            downloaded.copy_(packed_u8)
            pixels = downloaded.numpy()
            offset = 0
            for index, color in entries:
                count = color.shape[0] * color.shape[1]
                # Queued saves and retained extrema must outlive scratch reuse.
                images[index] = pixels[offset : offset + count].reshape(tuple(color.shape)).copy()
                offset += count
        return images


def _prepare_images(frame, camera, pose, *, settings, output_state, color_u8) -> dict:
    """Convert requested output channels and apply annotations after render timing has ended."""
    images = _colorize_images(frame, settings, output_state, camera.camera_id, color_u8)
    overlay = _prepare_overlay(camera, pose, settings)
    return {kind: _decorate_image(image, overlay, camera, pose, settings) for kind, image in images.items()}


def _colorize_images(frame, settings, state, camera_id, color_u8) -> dict:
    """Create CPU display images only for the enabled render outputs."""
    images = {}
    if settings.render_options.color_image and frame.color_image is not None:
        assert color_u8 is not None, "Color output must be prepared by the batch downloader"
        images[CameraOutputSubdir.COLOR] = color_u8
    if settings.render_options.distance_image and frame.distance_image is not None:
        images[CameraOutputSubdir.DISTANCE_COLORIZED] = scalar2img(
            frame.distance_image.cpu().numpy(), vmin=0.0, vmax=settings.colorization_max_distance, cmap="turbo"
        )
    if settings.render_options.semantic_image and frame.semantic_image is not None:
        images[CameraOutputSubdir.SEMANTICS_COLORIZED] = _colorize_semantics(frame, settings, state, camera_id)
    return images


def _colorize_semantics(frame, settings, state, camera_id):
    """Map semantic IDs to RGB, black invalid labels, and warn once when clipping oversized IDs."""
    lut = settings.class_color_lut
    assert lut is not None
    semantics = frame.semantic_image.cpu().numpy().astype(np.int64)
    if not semantics.size or int(semantics.max()) < 0:
        return np.zeros((*semantics.shape, 3), dtype=np.uint8)
    if int(semantics.max()) >= len(lut) and not state.semantics_clip_warned:
        log.warning("Camera %s: semantic class IDs exceed the visualization LUT; clipping.", camera_id)
        state.semantics_clip_warned = True
    colored = sem2img(np.clip(semantics, 0, len(lut) - 1), lut)
    colored[semantics < 0] = 0
    return colored


def _prepare_overlay(camera, pose, settings):
    """Sample overlay actors at this view's exposure and project boxes using its calibration and pose."""
    from nurec.utils.io.export.render import _compute_bbox_overlay

    tracks = settings.actor_tracks_to_overlay
    snapshot = (
        tracks.get_snapshot_at_frame(pose.start_timestamp_us, pose.end_timestamp_us) if tracks is not None else None
    )
    width, height = camera.output_resolution
    return _compute_bbox_overlay(
        render_bboxes=settings.render_bboxes,
        overlay_actors_snapshot=snapshot,
        camera_model_parameters=camera.calibration.camera_model_parameters,
        camera_to_world=pose,
        image_width=width,
        image_height=height,
        bbox_color=settings.bbox_color,
    )


def _decorate_image(image, overlay, camera, pose, settings):
    """Apply precomputed boxes and optional track labels to a CPU image."""
    from nurec.utils.io.export.render import _TRACK_LABEL_COLOR, _apply_precomputed_bbox_overlay

    image = _apply_precomputed_bbox_overlay(image, overlay)
    if settings.label_labeler is not None:
        image = settings.label_labeler.overlay(
            image=image,
            camera_model_parameters=camera.calibration.camera_model_parameters,
            camera_to_world=torch.stack([pose.start_pose_tquat_sensor_world, pose.end_pose_tquat_sensor_world], dim=0),
            frame_start_us=pose.start_timestamp_us,
            frame_end_us=pose.end_timestamp_us,
            box_color_rgb=_TRACK_LABEL_COLOR,
        )
    return image


class ImageExporter:
    def __init__(self, cameras, settings: ImageExportOptions, iterations: int, batch_names: dict[int, str]) -> None:
        """Own per-camera export state and scratch downloads; create output directories before rendering."""
        self.settings = settings
        self.batch_names = batch_names
        self.iterations = iterations
        self.cameras = {camera.camera_id: camera for camera in cameras}
        self.states = {camera.camera_id: self._create_output_state(camera) for camera in cameras}
        self.downloader = _ColorBatchDownloader()
        # Ordered disk-write completions retain their input CPU images until workers finish.
        self.pending_saves: list[Future] = []
        # Worker pool exists only inside this exporter's context-manager lifetime.
        self.executor: ThreadPoolExecutor | None = None

    def __enter__(self):
        """Start disk workers for CPU image encoding and writing; GPU rendering stays on the caller."""
        self.executor = ThreadPoolExecutor(max_workers=self.settings.save_workers)
        return self

    def __exit__(self, error_type, error, traceback):
        """Finish selected extrema and metadata on success, then join workers even after an error."""
        try:
            if error_type is None:
                self._save_extrema()
                for future in self.pending_saves:
                    future.result()
                self._write_timestamps()
        finally:
            self.executor.shutdown(wait=True)

    def _create_output_state(self, camera) -> _CameraOutputState:
        """Create only requested image-channel directories and initialize per-camera export records."""
        options = self.settings.render_options
        kinds = [
            kind
            for kind, enabled in (
                (CameraOutputSubdir.COLOR, options.color_image),
                (CameraOutputSubdir.DISTANCE_COLORIZED, options.distance_image),
                (CameraOutputSubdir.SEMANTICS_COLORIZED, options.semantic_image),
            )
            if enabled
        ]
        primary = {kind: self.settings.output_dir / kind / camera.camera_id for kind in kinds}
        extra = {
            kind: self.settings.output_dir / f"{kind.value}-extra" / camera.camera_id
            for kind in kinds
            if self.settings.save_modes
        }
        for directory in (*primary.values(), *extra.values()):
            directory.mkdir(parents=True, exist_ok=True)
        return _CameraOutputState(primary, extra)

    def export(self, batch, requests, result) -> None:
        """Select retained outputs, download their colors together, and queue their disk writes."""
        measurement = result.measurement
        pending = self._select_outputs(batch, requests, result)
        with torch.cuda.nvtx.range(
            f"nurec.render.image_copy(batch={self.batch_names[batch.batch_idx]}, frame={batch.frame_index}, iteration={measurement.iteration})"
        ):
            colors = (
                self.downloader.download([item[2] for item in pending])
                if self.settings.render_options.color_image
                else [None] * len(pending)
            )
        for (camera, request, frame, improved, source_frame), color in zip(pending, colors, strict=True):
            self._export_frame(batch, camera, request, frame, improved, source_frame, color, measurement)

    def _select_outputs(self, batch, requests, result) -> list:
        """Keep final/explicit iterations and valid new CUDA extrema in request order."""
        measurement = result.measurement
        primary = measurement.iteration == self.iterations
        extra = "all-iterations" in self.settings.save_modes or (
            "last-iteration" in self.settings.save_modes and primary
        )
        pending = []
        for camera, request, frame, source in zip(
            batch.cameras, requests, result.frames, batch.frame_indices, strict=True
        ):
            state = self.states[camera.camera_id]
            improved = [mode for mode in ("min", "max") if self._improves(state, mode, measurement)]
            if primary or extra or improved:
                pending.append((camera, request, frame, improved, source))
        return pending

    def _improves(self, state, mode, measurement) -> bool:
        """Accept a new minimum or maximum only when CUDA timing is valid and that mode is enabled."""
        if not measurement.valid or mode not in self.settings.save_modes:
            return False
        if mode not in state.best_samples:
            return True
        previous = state.best_samples[mode][0].cuda_ms
        return measurement.cuda_ms < previous if mode == "min" else measurement.cuda_ms > previous

    def _export_frame(self, batch, camera, request, frame, improved, source_frame, color, measurement) -> None:
        """Prepare CPU images and retain/save the selected sample with its original source-frame identity."""
        from nurec.utils.io.export.render import CameraRenderSample

        state = self.states[camera.camera_id]
        scope = (
            "image_prepare"
            if self.settings.render_options.distance_image or self.settings.render_options.semantic_image
            else "image_prepare_cpu"
        )
        with torch.cuda.nvtx.range(
            f"nurec.render.{scope}(camera={camera.camera_id}, frame={batch.frame_index}, iteration={measurement.iteration})"
        ):
            images = _prepare_images(
                frame, camera, request.camera_to_world, settings=self.settings, output_state=state, color_u8=color
            )
        sample = CameraRenderSample(
            source_frame, measurement.iteration, images, request.camera_to_world, measurement.cuda_ms, measurement.valid
        )
        primary = measurement.iteration == self.iterations
        if primary:
            self._save_sample(camera, sample, batch)
        if "all-iterations" in self.settings.save_modes or ("last-iteration" in self.settings.save_modes and primary):
            self._save_sample(camera, sample, batch, extra=True)
        for mode in improved:
            state.best_samples[mode] = sample, batch

    def _save_sample(self, camera, sample, batch, *, extra=False, selection="") -> None:
        """Queue encoding and disk writes with bounded pending CPU images; surface earlier worker errors."""
        from nurec.utils.io.export.render import _save_rendered_frame_to_disk

        state = self.states[camera.camera_id]
        timestamps = state.extra_timestamps if extra else state.output_timestamps
        filename = self._filename(camera, sample, len(timestamps), extra, selection)
        timestamps.append(self._timestamp(sample, batch, filename, len(timestamps)))
        directories = state.extra_dirs if extra else state.output_dirs
        for kind, image in sample.images.items():
            while len(self.pending_saves) >= self.settings.max_pending_save_tasks:
                self.pending_saves.pop(0).result()
            path = directories[kind] / filename
            log.info("Saving image to %s", path)
            # Export calls run inside __enter__/__exit__, while the worker pool is alive.
            self.pending_saves.append(
                cast(ThreadPoolExecutor, self.executor).submit(_save_rendered_frame_to_disk, image, str(path))
            )

    def _filename(self, camera, sample, index, extra, selection) -> str:
        """Build deterministic primary or diagnostic filenames under the selected naming policy."""
        if extra:
            width, height = camera.output_resolution
            suffix = f"-{selection}" if selection else ""
            stem = f"render-{width}x{height}-frame-{sample.frame_index}-iteration-{sample.iteration}{suffix}"
        elif self.settings.frame_naming == "frame-end-timestamp":
            stem = f"{sample.camera_to_world.end_timestamp_us:020d}"
        elif self.settings.frame_naming == "contiguous-output-index":
            stem = f"{index:06d}"
        else:
            raise ValueError(f"Invalid frame naming scheme: {self.settings.frame_naming}")
        return f"{stem}.{self.settings.image_format}"

    def _timestamp(self, sample, batch, filename, output_index) -> dict:
        """Describe an exported image and its whole-call timing without treating a group index as a frame."""
        return dict(
            file_name=filename,
            render_frame_idx=output_index,
            source_frame_idx=sample.frame_index,
            iteration=sample.iteration,
            cuda_ms=sample.cuda_ms,
            valid=sample.valid,
            timing_scope=f"{batch.axis.name.lower()}_batch_call",
            batch_id=self.batch_names[batch.batch_idx],
            camera_batch_size=len(batch.cameras) if batch.axis is BatchAxis.CAMERA else 1,
            frame_batch_size=len(batch.cameras) if batch.axis is BatchAxis.FRAME else 1,
            frame_start_timestamp_us=sample.camera_to_world.start_timestamp_us,
            frame_end_timestamp_us=sample.camera_to_world.end_timestamp_us,
        )

    def _save_extrema(self) -> None:
        """Queue each retained minimum/maximum image once when successful rendering ends."""
        for camera_id, state in self.states.items():
            for mode in ("min", "max"):
                if mode in state.best_samples:
                    sample, batch = state.best_samples[mode]
                    self._save_sample(self.cameras[camera_id], sample, batch, extra=True, selection=mode)

    def _write_timestamps(self) -> None:
        """Write ordered image provenance alongside every enabled output channel."""
        for state in self.states.values():
            for directories, timestamps in (
                (state.output_dirs, state.output_timestamps),
                (state.extra_dirs, state.extra_timestamps),
            ):
                for directory in directories.values():
                    (directory / "timestamps.json").write_text(json.dumps(timestamps, indent=2))
