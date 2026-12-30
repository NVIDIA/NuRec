# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib

from pathlib import Path

import cv2
import numpy as np
import torch

from torch._prims_common import DeviceLikeType

from nurec.metrics.metric import BaseMetric, MetricResult
from nurec.metrics.types import MetricType
from nurec.metrics.utils import AggregationMethod, aggregate_tensors


class LpasMetric(BaseMetric):
    """Estimate Learned Perceptual Artifact Score (LPAS) for each rendered RGB frame.

    The checkpoint uses a DINOv2-small encoder to extract image features and a trained
    regression head to predict severity from the frame alone. Scores range from 0 to 1,
    with higher values indicating more severe artifacts.
    """

    _WIDTH = 448
    _HEIGHT = 252

    def __init__(
        self,
        checkpoint: Path | str,
        device: DeviceLikeType = "cpu",
        aggregation_methods: list[AggregationMethod] | AggregationMethod = AggregationMethod.MEAN,
    ):
        super().__init__(device, aggregation_methods)
        if AggregationMethod.WEIGHTED_MEAN in self.aggregation_methods():
            raise ValueError("Render quality does not supply frame weights")
        with Path(checkpoint).open("rb") as stream:
            self.checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            self._model = torch.jit.load(stream, map_location=device).eval()

    @classmethod
    def prepare_frame(cls, rgb: np.ndarray) -> torch.Tensor:
        """Resize one decoded uint8 RGB frame with the checkpoint's reference interpolation."""
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("expected a nonempty uint8 RGB image")
        return torch.from_numpy(cv2.resize(rgb, (cls._WIDTH, cls._HEIGHT), interpolation=cv2.INTER_AREA))

    def validate_inputs(self, frames: torch.Tensor) -> None:
        if not isinstance(frames, torch.Tensor) or frames.dtype != torch.uint8:
            raise ValueError("expected a batch of uint8 RGB frames")
        if frames.ndim != 4 or frames.shape[0] == 0 or frames.shape[1:] != (self._HEIGHT, self._WIDTH, 3):
            raise ValueError("expected a nonempty batch of 252 x 448 RGB frames in NHWC order")

    @torch.inference_mode()
    def _compute(self, frames: torch.Tensor) -> MetricResult:
        output = self._model(frames.to(self.device))
        if not isinstance(output, (tuple, list)) or not output:
            raise ValueError(f"unexpected checkpoint output container: {type(output).__name__}")
        severity = output[0]
        if (
            not isinstance(severity, torch.Tensor)
            or not severity.is_floating_point()
            or severity.shape != (len(frames),)
        ):
            raise ValueError("unexpected checkpoint severity tensor: expected one floating-point score per frame")
        if not ((severity >= 0) & (severity <= 1)).all():
            raise ValueError("checkpoint must return one finite severity in [0, 1] per frame")
        return MetricResult(values={"severity": severity})

    def aggregate(self) -> dict[AggregationMethod, MetricResult]:
        if not self._values:
            return {}
        # Each batch can contain a different number of frames.
        frames = [score for result in self._values for score in result["severity"].unbind()]
        return {
            method: MetricResult(values={"severity": aggregate_tensors(frames, method=method)})
            for method in self.aggregation_methods()
        }

    def to(self, device: DeviceLikeType) -> LpasMetric:
        super().to(device)
        self._model.to(device)
        return self

    def type(self) -> MetricType:
        return MetricType.LPAS

    def metadata(self) -> dict[str, str]:
        return {"checkpoint_sha256": self.checkpoint_sha256}

    def reset(self) -> None:
        self.clear()
