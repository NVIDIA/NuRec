# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference-only, indexed camera batching for the pinned PPISP implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from nurec.utils.camera_batch_metadata import PreparedCameraBatchLayout


def apply_camera_batch(
    module: Any,
    rgb: torch.Tensor,
    metadata: Sequence[tuple[int, int, int, int, int, int, int, int, int]],
    *,
    metadata_tensor: torch.Tensor | PreparedCameraBatchLayout | None = None,
) -> torch.Tensor:
    """Apply PPISP once to concatenated camera pixels.

    Each metadata row is (offset, count, crop_width, crop_x, crop_y,
    sensor_width, sensor_height, camera_index, frame_index). Coordinates follow
    RectSubsampled.pixel_coordinates, including its pixel-center convention.
    PreparedCameraBatchLayout reuses immutable uploaded rows after checking CPU
    identity and storage version, without a GPU readback. Raw metadata tensors
    are checked against the rows on every call; CUDA inputs require a synchronous
    readback for that validation.
    """
    if torch.is_grad_enabled():
        raise RuntimeError("Batched PPISP is inference-only; disable gradient recording.")
    scheduler = module._ppisp_scheduler
    controller_trained = (
        module.config.use_controller
        and module.config.controller_activation_ratio < 1.0
        and (
            len(module.controllers) > 0
            if scheduler is None
            else module._controller_activation_step >= 0 and scheduler.last_epoch >= module._controller_activation_step
        )
    )
    if controller_trained:
        raise ValueError("Camera batching does not support a trained PPISP controller.")
    offset = 0
    for row in metadata:
        start, count, width, _, _, sensor_width, sensor_height, camera, frame = row
        if start != offset or count < 0 or width <= 0 or min(sensor_width, sensor_height) <= 0:
            raise ValueError(f"Invalid camera batch pixel layout: {row}")
        if not 0 <= camera < module.num_cameras:
            raise ValueError(f"Invalid PPISP camera index: {camera}")
        if frame != -1 and not 0 <= frame < module.num_frames:
            raise ValueError(f"Invalid PPISP frame index: {frame}")
        offset += count
    if rgb.ndim != 2 or rgb.shape != (offset, 3):
        raise ValueError("PPISP RGB must contain exactly the pixels described by the camera batch.")
    if not metadata:
        return rgb
    from . import libppisp_batch_cc  # type: ignore[attr-defined]

    if metadata_tensor is None:
        # General callers retain an asynchronous upload; prepared CLI groups reuse
        # their invocation-owned device table without a host/device transfer.
        layout_cpu = torch.tensor(metadata, dtype=torch.int64, pin_memory=rgb.is_cuda)
        layout = layout_cpu.to(device=rgb.device, non_blocking=True)
    elif isinstance(metadata_tensor, PreparedCameraBatchLayout):
        layout = metadata_tensor.tensor_for(metadata, rgb.device)
    else:
        if (
            metadata_tensor.device != rgb.device
            or metadata_tensor.dtype != torch.int64
            or metadata_tensor.shape != (len(metadata), 9)
            or not metadata_tensor.is_contiguous()
        ):
            raise ValueError("Prepared PPISP metadata must be contiguous int64 rows on the RGB device.")
        # Raw tensors have no preparation provenance; validate the rows the kernel will index.
        if tuple(map(tuple, metadata_tensor.cpu().tolist())) != tuple(map(tuple, metadata)):
            raise ValueError("Prepared PPISP metadata tensor must match the current metadata rows.")
        layout = metadata_tensor
    return libppisp_batch_cc.forward(
        module.exposure_params.float().contiguous(),
        module.vignetting_params.float().contiguous(),
        module.color_params.float().contiguous(),
        module.crf_params.float().contiguous(),
        rgb.float().contiguous(),
        layout,
        max(row[1] for row in metadata),
    )
