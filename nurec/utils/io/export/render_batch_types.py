# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selection, execution and export settings for direct batch rendering."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

from nurec.render import ActorTracks, CameraFrame, CameraRenderOptions, TrackLabeler
from nurec.render.render_camera_calibration import PreparedCameraInputs
from nurec.utils.types import RigTrajectories


class BatchAxis(IntEnum):
    """Dimension varied within a render call; export uses the lowercase member name."""

    # Different cameras at the same source-frame index; timestamps remain camera-specific.
    CAMERA = 0
    # Different source-frame indices of one camera; each retains its own pose and timestamps.
    FRAME = 1


@dataclass(frozen=True)
class BatchSelection:
    """CLI selection settings; concrete per-camera frame ranges are resolved during planning."""

    # Artifact camera identifiers in the requested order; this order determines grouping.
    camera_ids: list[str]
    # The exclusive batching dimension: cameras or consecutive selected frames.
    axis: BatchAxis
    # Maximum requests per planned call, before renderer compatibility splits; at least 1.
    batch_size: int
    # CLI selector: "all", a single index ("10"), or an inclusive range ("10-20").
    frame_index: str
    # Positive stride starting at the selector's first frame; "10-20" with 2 selects 10,12,...,20.
    frame_step: int
    # Optional target height in pixels, preserving aspect ratio; exclusive with image_scale.
    height: int | None
    # Optional positive scale applied to native width/height; neither override means native size.
    image_scale: float | None

    @property
    def timing_scope(self) -> str:
        """Exported timing scope: "camera_batch_call" or "frame_batch_call"."""
        return f"{self.axis.name.lower()}_batch_call"


@dataclass(frozen=True)
class CameraBatchState:
    """Camera data shared by its planned render calls; contains no per-frame poses."""

    # Artifact sensor identifier used for calibration/pose lookup and output directory names.
    camera_id: str
    # Original camera calibration and training sensor index, shared across its frames.
    calibration: RigTrajectories.CameraCalibration
    # (width, height) in pixels passed to rendering; width=1 denotes a height-only request.
    requested_resolution: tuple[int, int]
    # Actual normalized (width, height) in pixels, used for validation and export.
    output_resolution: tuple[int, int]
    # Validated source-frame range for this camera, including the selected stride.
    frame_indices: range
    # Optional fixed calibration snapshot shared by this camera's requests; None supports external legacy planners.
    prepared_camera: PreparedCameraInputs | None = None


@dataclass(frozen=True)
class RenderBatch:
    """One planned call, with aligned camera and source-frame entries in request order."""

    # Zero-based ordered camera-member group index, reused across source-frame calls.
    # Export labels are generated once separately; full and partial groups have distinct indices.
    batch_idx: int
    # Batching dimension, matching the selection that produced this plan.
    axis: BatchAxis
    # Camera states in request/output order; frame batches repeat the same camera state.
    cameras: tuple[CameraBatchState, ...]
    # Source-frame index for each cameras entry; camera batches repeat the same index.
    frame_indices: tuple[int, ...]

    @property
    def frame_index(self) -> int:
        """First source-frame index, used as this call's metrics/capture anchor."""
        return self.frame_indices[0]

    @property
    def camera_ids(self) -> tuple[str, ...]:
        """Ordered artifact identifiers, including repeated names for frame batches."""
        return tuple(camera.camera_id for camera in self.cameras)


@dataclass(frozen=True)
class FrameRequestOptions:
    """Settings used to build current-batch poses, timestamps and actor snapshots."""

    # Look up artifact unique-frame IDs to select the corresponding training view.
    replicate_training_views: bool
    # Optional 1-D map from unique-frame ID to training-frame index; negative means unmapped.
    training_frame_mapping: np.ndarray | None
    # Earliest allowed capture start timestamp, in microseconds.
    rendering_clip_start_us: int
    # Latest allowed capture end timestamp, in microseconds.
    rendering_clip_end_us: int
    # Optional tracks sampled at each request's exposure interval; None uses model defaults.
    actor_tracks: ActorTracks | None
    # Apply the CLI demonstration transform to each generated actor snapshot.
    demo_actor_transform: bool


@dataclass(frozen=True)
class BatchRunOptions:
    """Rendering, warm-up, measurement and capture policy for every planned call."""

    # Number of unreported warm-up calls for each camera's first selected batch.
    warmup_frames: int
    # Measured/output-producing repetitions of each planned batch; the last supplies primary images.
    iterations: int
    # Requested renderer outputs and rendering features, shared by every call.
    render_options: CameraRenderOptions
    # Measure wall times and retain report samples; warm-up calls are never reported.
    report: bool
    # Retain rendered frames and CUDA samples for image export; false for --save none.
    save_outputs: bool
    # Optional capture controller activated around each batch; None disables that capture hook.
    nsight_capture: Any = None


@dataclass(frozen=True)
class ImageExportOptions:
    """Image conversion, annotations, naming and disk-output policy."""

    # Root for camera image directories, timestamps and batch metrics.
    output_dir: Path
    # Extra-output policy: min/max CUDA extrema, last-iteration, or all-iterations.
    # An empty set still saves primary images; {"none"} disables the exporter entirely.
    save_modes: set[str]
    # Primary-image naming: "contiguous-output-index" or "frame-end-timestamp".
    frame_naming: str
    # Encoded image format and filename extension, e.g. "png" or "jpg".
    image_format: str
    # Maximum queued image-save futures before waiting, bounding retained CPU images.
    max_pending_save_tasks: int
    # Number of worker threads for encoding and writing images.
    save_workers: int
    # Output channels to convert/export, matching the options used for rendering.
    render_options: CameraRenderOptions
    # Optional tracks sampled per exposure for box overlays; separate from scene edits.
    actor_tracks_to_overlay: ActorTracks | None
    # Bounding-box overlay source: "none", "artifact", or "model".
    render_bboxes: str
    # Bounding-box RGB color as three integer channel values in [0, 255].
    bbox_color: tuple[int, int, int]
    # Optional track-label overlay renderer; None omits label annotations.
    label_labeler: TrackLabeler | None
    # Optional (class_count, 3) uint8 RGB lookup table; required for semantic image export.
    class_color_lut: np.ndarray | None
    # Upper bound in meters for distance-image visualization; does not clip rendering.
    colorization_max_distance: float


@dataclass(frozen=True)
class BatchMeasurement:
    """Timing of one complete batch call, never divided by its number of views."""

    # One-based repetition number within this planned batch; excludes warm-up calls.
    iteration: int
    # Actual renderer subgroup sizes, e.g. [6] or [5, 1] after compatibility splits.
    raster_batch_sizes: list[int]
    # CPU wall time around the render call, excluding the timer completion wait; zero without report.
    render_time_ms: float
    # CUDA-event duration of the whole batch, including CPU submission gaps; invalid samples store zero.
    cuda_ms: float
    # True when the CUDA-event duration is finite and positive; controls CUDA aggregates/extrema.
    valid: bool


@dataclass(frozen=True)
class BatchRenderResult:
    """Rendered outputs and optional timing passed to metrics and image export."""

    # CameraFrame outputs aligned with RenderBatch.cameras; empty if neither report nor saving is enabled.
    frames: list[CameraFrame]
    # Timing for metrics/export, or None if both reporting and image saving are disabled.
    measurement: BatchMeasurement | None
