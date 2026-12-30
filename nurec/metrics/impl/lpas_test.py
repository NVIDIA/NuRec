# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from nurec.metrics import LpasMetric, MetricFactory, MetricType
from nurec.metrics.utils import AggregationMethod


class RedChannelSeverity(torch.nn.Module):
    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        severity = rgb[:, 0, 0, 0].float() / 255
        return severity, torch.zeros_like(severity, dtype=torch.long)


class ConstantSeverity(torch.nn.Module):
    def __init__(self, score: float):
        super().__init__()
        self.score = score

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor]:
        return (torch.full((rgb.size(0),), self.score, device=rgb.device),)


@pytest.mark.parametrize("score", [float("nan"), -0.01, 1.01])
def test_invalid_checkpoint_severity(tmp_path, score):
    ckpt = tmp_path / "invalid.pt"
    torch.jit.script(ConstantSeverity(score)).save(str(ckpt))
    with pytest.raises(ValueError, match="finite severity"):
        LpasMetric(ckpt).compute(torch.zeros((1, 252, 448, 3), dtype=torch.uint8))


def test_prepare_frame_averages_pixels():
    rgb = np.zeros((1008, 1792, 3), dtype=np.uint8)
    rgb[::4, ::4, 0] = 255
    resized = LpasMetric.prepare_frame(rgb)
    assert resized.shape == (252, 448, 3)
    assert (resized[..., 0] == 16).all() and (resized[..., 1:] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_move_after_accumulating_scores(tmp_path):
    ckpt = tmp_path / "metric.pt"
    torch.jit.script(RedChannelSeverity()).save(str(ckpt))
    metric = LpasMetric(ckpt)
    frame = torch.full((1, 252, 448, 3), 255, dtype=torch.uint8)
    metric.append(metric.compute(frame))
    metric.to("cuda")
    assert metric.values()[0]["severity"].is_cuda
    metric.append(metric.compute(torch.zeros_like(frame)))
    torch.testing.assert_close(metric.aggregate()[AggregationMethod.MEAN]["severity"], torch.tensor(0.5, device="cuda"))


def test_scores_and_aggregate_across_unequal_batches(tmp_path):
    ckpt = tmp_path / "metric.pt"
    torch.jit.script(RedChannelSeverity()).save(str(ckpt))
    metric = MetricFactory[MetricType.LPAS](checkpoint=ckpt)
    assert isinstance(metric, LpasMetric)
    assert metric.type() is MetricType.LPAS
    rgb = np.zeros((103, 201, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    red = metric.prepare_frame(rgb)
    black = torch.zeros_like(red)
    for batch in (torch.stack([red, black]), black.unsqueeze(0)):
        metric.append(metric.compute(batch))
    torch.testing.assert_close(metric.values()[0]["severity"], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(metric.aggregate()[AggregationMethod.MEAN]["severity"], torch.tensor(1 / 3))
    with pytest.raises(ValueError, match="uint8 RGB"):
        metric.compute(red.unsqueeze(0).float())
    metric.reset()
    assert metric.aggregate() == {}
