# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from nurec.instant_nurec.primitives.kelvin_primitive import (
    KelvinInstantNuRecPrimitive,
    KelvinSemanticClass,
    KelvinStaticLayer,
)
from nurec.utils.types import GaussiansRenderReturn


@pytest.mark.parametrize(
    ("confidence", "has_semantics", "expected"),
    [
        (None, True, [KelvinSemanticClass.SKY, KelvinSemanticClass.OTHERS, KelvinSemanticClass.ROAD]),
        (
            [1.0, 2.0, 3.0, -2.0, 2.0, -1.0],
            True,
            [KelvinSemanticClass.SKY, KelvinSemanticClass.SKY, KelvinSemanticClass.OTHERS],
        ),
        (None, False, None),
    ],
)
def test_voxelize_selects_first_maximum_confidence_semantic_class(confidence, has_semantics, expected) -> None:
    layer = KelvinStaticLayer.random(6, device=torch.device("cpu"))
    layer.positions = torch.tensor([[2.0, 0, 0], [0.0, 0, 0], [2.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    if has_semantics:
        layer.semantic_class = torch.tensor(
            [
                KelvinSemanticClass.ROAD,
                KelvinSemanticClass.SKY,
                KelvinSemanticClass.OTHERS,
                KelvinSemanticClass.OTHERS,
                KelvinSemanticClass.ROAD,
                KelvinSemanticClass.SKY,
            ],
            dtype=torch.uint8,
        ).unsqueeze(-1)

    result = layer.voxelize(1.0, None if confidence is None else torch.tensor(confidence))

    if expected is None:
        assert result.semantic_class is None
    else:
        assert result.semantic_class is not None
        assert result.semantic_class.dtype == torch.uint8
        assert result.semantic_class.squeeze(-1).tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="voxel semantic repeatability requires CUDA")
@pytest.mark.parametrize("deterministic", [False, True])
def test_voxelize_semantics_are_repeatable_across_cuda_blocks(deterministic: bool) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    num_voxels = 32
    layer = KelvinStaticLayer.random(8192, device=device)
    voxel_ids = torch.arange(len(layer), device=device) % num_voxels
    layer.positions = torch.zeros(len(layer), 3, device=device)
    layer.positions[:, 0] = voxel_ids.float()
    first_labels = torch.tensor(
        [KelvinSemanticClass.ROAD, KelvinSemanticClass.SKY, KelvinSemanticClass.OTHERS, KelvinSemanticClass.EGO] * 8,
        dtype=torch.uint8,
        device=device,
    )
    labels = (first_labels[voxel_ids] + 1) % len(KelvinSemanticClass)
    labels[:num_voxels] = first_labels
    layer.semantic_class = labels.unsqueeze(-1)
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic)
        for _ in range(10):
            result = layer.voxelize(1.0)
            assert result.semantic_class is not None
            torch.testing.assert_close(result.semantic_class, first_labels.unsqueeze(-1), rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)


def test_postprocess_rendering_uses_shared_cubemap_sampler() -> None:
    primitive = KelvinInstantNuRecPrimitive.random(1, use_2dgs=True, device=torch.device("cpu"))
    primitive.affine_matrix = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]])
    ray_directions = torch.tensor([[0.2, 0.3, 0.9], [-0.4, 0.8, 0.1]])
    rendering_data = cast(
        Any,
        SimpleNamespace(
            rays=torch.cat([torch.zeros_like(ray_directions), ray_directions], dim=-1),
            _rays_is_sky=None,
        ),
    )
    output = GaussiansRenderReturn(
        rgb=torch.zeros((2, 3)),
        opacity=torch.zeros(2),
        distance=torch.zeros(2),
    )
    sampled_sky = torch.tensor([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4]])

    with patch(
        "nurec.instant_nurec.primitives.kelvin_primitive.sample_cubemap_seamless", return_value=sampled_sky
    ) as sampler:
        result = primitive.postprocess_rendering(output, rendering_data, unique_sensor_idx=0)

    torch.testing.assert_close(result.rgb, sampled_sky)
    sampler.assert_called_once()
    torch.testing.assert_close(sampler.call_args.args[0], primitive.sky_cubemap)
    torch.testing.assert_close(
        sampler.call_args.args[1],
        torch.stack([ray_directions[:, 0], -ray_directions[:, 1], ray_directions[:, 2]], dim=-1),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cubemap sampling requires CUDA")
def test_postprocess_rendering_samples_constant_cubemap_on_cuda() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    primitive = KelvinInstantNuRecPrimitive.random(1, use_2dgs=True, device=device)
    sky_color = torch.tensor([0.125, 0.25, 0.5], device=device)
    sky_cubemap = sky_color.expand(6, 4, 4, 3).clone()
    primitive.sky_cubemap = sky_cubemap
    primitive.affine_matrix = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]],
        device=device,
    )
    ray_directions = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 1.0]],
        device=device,
    )
    rendering_data = cast(
        Any,
        SimpleNamespace(
            rays=torch.cat([torch.zeros_like(ray_directions), ray_directions], dim=-1),
            _rays_is_sky=None,
        ),
    )
    foreground_rgb = torch.tensor(
        [[0.0, 0.1, 0.2], [0.2, 0.0, 0.1], [0.1, 0.2, 0.0]],
        device=device,
    )
    opacity = torch.tensor([0.0, 0.25, 0.5], device=device)
    output = GaussiansRenderReturn(
        rgb=foreground_rgb.clone(),
        opacity=opacity,
        distance=torch.zeros(3, device=device),
    )

    result = primitive.postprocess_rendering(output, rendering_data, unique_sensor_idx=0)

    expected = foreground_rgb + (1.0 - opacity[:, None]) * sky_color
    result_rgb = result.rgb
    assert result_rgb is not None
    assert result_rgb.device == sky_cubemap.device == device
    torch.testing.assert_close(result_rgb, expected, atol=2e-6, rtol=0)
