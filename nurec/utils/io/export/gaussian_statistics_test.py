# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Class-label normalisation for the Gaussian statistics export."""

from types import SimpleNamespace
from typing import Any, cast

import torch

from omegaconf import OmegaConf

from nurec.utils.io.export.gaussian_statistics import classLabelsAsList, computeGaussianStatistics


def test_class_labels_from_a_config_node() -> None:
    node = OmegaConf.create(["car", "truck"])

    assert classLabelsAsList(node) == ["car", "truck"]


def test_class_labels_from_a_plain_list() -> None:
    """A config parsed from a written parsed.yaml yields a plain list, which must not raise."""
    assert classLabelsAsList(["car", "truck"]) == ["car", "truck"]


def test_class_labels_when_absent() -> None:
    assert classLabelsAsList(None) == []
    assert classLabelsAsList([]) == []
    assert classLabelsAsList(OmegaConf.create([])) == []


class _Node:
    def __init__(self, positions: torch.Tensor) -> None:
        self.positions = positions

    def get_num_gaussians(self) -> int:
        return self.positions.shape[0]

    def get_scales(self, preactivation: bool = False) -> torch.Tensor:
        return torch.ones_like(self.positions)


def test_lidar_only_layers_stay_out_of_the_overall_statistics() -> None:
    camera = _Node(torch.tensor([[0.0, 0.0, 0.0], [10.0, 10.0, 1.0]]))
    lidar = _Node(torch.tensor([[-500.0, -500.0, 0.0], [500.0, 500.0, 1.0], [0.0, 0.0, 0.0]]))
    model = SimpleNamespace(
        gaussians_nodes={"background": camera, "background_depth": lidar},
        config=SimpleNamespace(
            layers={
                "background": SimpleNamespace(class_labels=None),
                "background_depth": SimpleNamespace(class_labels=None),
            },
            lidar_layers=["background_depth"],
        ),
        scene_extent=1.0,
    )
    system = SimpleNamespace(model=model, get_ncore_semantic_classes_map=lambda: None, datamodule=None)

    statistics = computeGaussianStatistics(cast(Any, system), tile_size_m=5.0)

    assert statistics["per_layer"]["background_depth"]["num_gaussians"] == 3
    assert statistics["per_layer"]["background_depth"]["lidar_only"]
    assert not statistics["per_layer"]["background"]["lidar_only"]
    overall = statistics["overall"]
    assert overall["total_gaussians"] == 2
    assert overall["num_layers"] == 1
    assert overall["lidar_only_layers"] == ["background_depth"]
    assert overall["spatial_extent_m"] == {"x": 10.0, "y": 10.0, "z": 1.0}
