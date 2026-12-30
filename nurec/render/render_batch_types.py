# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera view requests and invocation-owned batch data.

These records carry fixed calibration references and current-frame inputs; they
do not prepare rays, retain frame data across calls, or execute rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from ncore.data import ConcreteCameraModelParametersUnion
from nurec.libs.vren.interface import CameraModelBatch
from nurec.render.actors import ActorsSnapshot
from nurec.utils.camera_batch_metadata import CameraBatchMetadata


if TYPE_CHECKING:
    from nurec.render.render import PoseRange
    from nurec.render.render_camera_calibration import PreparedCameraInputs


@dataclass
class CameraFrameRequest:
    """One camera view in an inference batch, with its own timing and training IDs.

    These fields have the same meaning as the arguments of
    :meth:`RenderableModel.render_camera_frame`.
    """

    # Fixed lens/intrinsic calibration; rendering adjusts it to the requested resolution.
    camera_intrinsics: ConcreteCameraModelParametersUnion
    # This view's start/end camera-to-world poses and exposure timestamps.
    camera_to_world: PoseRange
    # Requested (width, height) in pixels; width=1 supports a height-only resize request.
    resolution: Tuple[int, int]
    # Training sensor index, or None for a view without a training-camera identity.
    unique_sensor_idx: Optional[int] = None
    # Frame index in the complete source dataset, including held-out frames.
    unique_frame_idx: Optional[int] = None
    # Training-only parameter slot for post-processing, or None when unavailable.
    training_frame_idx: Optional[int] = None
    # Optional per-view actor override, applied before rendering this view.
    actors_snapshot: Optional[ActorsSnapshot] = None
    # Microsecond exposure bounds supplied to actor editing for this view.
    frame_start_us: int = 0
    frame_end_us: int = 0
    # Optional model-owned fixed-calibration snapshot; None preserves value-validated camera preparation.
    # Reprepare after changing camera calibration/resolution; frame data always comes from this request.
    prepared_camera: PreparedCameraInputs | None = None


@dataclass(frozen=True)
class _CameraRayInputGroup:
    """Views with one camera parameter type and resolution, ready for one ray-generation call."""

    # Positions in the original request list, used to restore order after compatibility grouping.
    indices: tuple[int, ...]
    # Common output dimensions in pixels.
    width: int
    height: int
    # (views, 2, 7) float32 start/end poses already transformed into NuRec coordinates.
    poses: torch.Tensor
    # (views, 2) int64 exposure start/end timestamps, in microseconds on the target device.
    timestamps: torch.Tensor
    # Optional packed GPU calibration table; None selects camera construction during ray generation.
    camera_models: CameraModelBatch | None = None
    # Optional (views,) int64 GPU indices selecting rows in camera_models, allowing repeated cameras.
    model_indices: torch.Tensor | None = None


@dataclass(frozen=True)
class _CameraBatchInputs:
    """Private frame data prepared and consumed on the current stream in one call.

    Tensor storage belongs to this invocation; camera-model tables may be shared
    with the model-owned fixed calibration cache. No inputs escape for reuse.
    """

    # Current view requests, in the order required for metadata and returned ray bundles.
    requests: tuple[CameraFrameRequest, ...]
    # Resolution-adjusted camera parameters, aligned with requests.
    intrinsics: tuple[ConcreteCameraModelParametersUnion, ...]
    # (views, 2) CPU int64 start/end exposure timestamps in microseconds.
    timestamps_cpu: torch.Tensor
    # (views, 2) target-device int32 [sensor, source-frame] IDs; -1 means unavailable.
    frame_ids: torch.Tensor
    # Compatible ray-generation groups retaining indices into the original view order.
    groups: tuple[_CameraRayInputGroup, ...]
    # Optional per-call collection/post-processing metadata, in original view order.
    metadata: CameraBatchMetadata | None = None
