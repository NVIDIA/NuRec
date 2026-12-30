# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity of camera-batched deformation inputs with independent owner tables."""

from types import SimpleNamespace

import pytest
import torch

from nurec.models.gaussians import collect
from nurec.models.gaussians.camera_batch_collection import _deform_batch
from nurec.models.gaussians.gaussians_model import DeformableGaussianModel
from nurec.models.input_embedding import IndividualRemapTimeInputEmbedding, WeightedInstanceInputEmbedding
from nurec.utils.camera_batch_metadata import CameraBatchParameterCache


class _EmbeddingProbe(torch.nn.Module):
    """Expose all real contraction/instance/time embedding components to the test."""

    def __init__(self, instance, time):
        """Initialize the test double and retain its configured inputs and recorded calls."""
        super().__init__()
        self.feature_volume = SimpleNamespace(instance_input_embedding=instance, time_input_embedding=time)
        self.inputs = []

    def forward(self, embeddings):
        """Return deterministic deformation features and retain the input embeddings for inspection."""
        self.inputs.append(embeddings)
        return {
            "positions": embeddings[:, :3] + embeddings[:, 3:4] * embeddings[:, 4:5],
            "rotations": torch.cat((embeddings[:, :3], embeddings[:, 4:5]), dim=-1),
        }


@pytest.mark.parametrize("contraction", [None, 2.0, float("inf")])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@torch.no_grad()
def test_deform_batch_preserves_owner_aabbs_weights_and_timestamps(contraction, index_dtype):
    """Every camera must index replicated owner tables, including AABB bounds."""
    device = torch.device("cuda")
    batch_size, rows, tracks = 3, 7, 3
    generator = torch.Generator(device=device).manual_seed(183)
    collector = collect.CreateGaussianParameterCollector(
        collect.LayersConfig(
            layers=[
                collect.LayerConfigSH(
                    rotation_activation=collect.RotationActivation.NORMALIZE,
                    scale_activation=collect.ScaleActivation.EXP,
                    density_activation=collect.DensityActivation.SIGMOID,
                    fourier_features_dim=1,
                    embed_config=None,
                )
            ],
            extra_signal_dim=20,
            camera_extra_signal_dim=0,
            lidar_extra_signal_dim=0,
            albedo_dim=3,
            specular_dim=45,
            sh_features_dtype="fp16",
        )
    )
    # Avoid loading a whole artifact: keep the concrete embedding types used by
    # production, with deliberately distinct owner rows.
    instance = object.__new__(WeightedInstanceInputEmbedding)
    torch.nn.Module.__init__(instance)
    instance.embedding = torch.nn.Embedding(tracks, 1, _weight=torch.tensor([[-0.7], [0.25], [1.1]], device=device))
    time = object.__new__(IndividualRemapTimeInputEmbedding)
    torch.nn.Module.__init__(time)
    time.timestamps_us_ranges = torch.tensor([[10, 900], [-120, 340], [1700, 2900]], device=device, dtype=torch.int64)
    time.remap_min, time.remap_max = -1.0, 1.0
    network = _EmbeddingProbe(instance, time)
    blb = torch.tensor([[-2.0, -1.0, -0.5], [1.0, -4.0, 2.0], [10.0, -2.0, -5.0]], device=device)
    trf = blb + torch.tensor([[4.0, 2.0, 1.0], [3.0, 8.0, 5.0], [10.0, 3.0, 7.0]], device=device)
    contractor = SimpleNamespace(
        aabb=SimpleNamespace(blb=blb, trf=trf), degree=contraction, is_merf=contraction == float("inf")
    )
    node = SimpleNamespace(
        use_deform_network=True,
        collector=collector,
        deform_network=network,
        get_scene_contractor=lambda: contractor,
        _replaced_track_indices={1},
        _inserted_track_indices={2},
        config=SimpleNamespace(
            deform_network=SimpleNamespace(deform_rotations=True, rotations_from_identity=True, deform_scales=False)
        ),
    )
    base_ids = torch.tensor([2, 0, 1, 1, 2, 0, 2], device=device, dtype=index_dtype)
    positions = torch.randn(batch_size, rows, 3, generator=generator, device=device) * 4
    timestamps = torch.tensor([[50, -50, 2700], [700, 120, 1800], [-5, 600, 4000]], device=device, dtype=torch.int64)
    reference_embeddings = []
    reference_positions = []
    reference_rotations = []
    rigid_mask = base_ids != 0
    for index in range(batch_size):
        embeddings = DeformableGaussianModel._compute_deform_embeddings(
            node, positions[index], base_ids, timestamps[index]
        )
        reference_embeddings.append(embeddings)
        deformation = network(embeddings)
        deformation["positions"][rigid_mask] = 0
        deformation["rotations"][rigid_mask] = 0
        reference_positions.append(deformation["positions"])
        reference_rotations.append(deformation["rotations"])
    network.inputs.clear()
    ids = (base_ids[None] + torch.arange(batch_size, device=device, dtype=index_dtype)[:, None] * tracks).flatten()
    layer = SimpleNamespace(
        positions=positions.reshape(-1, 3),
        rotations=torch.zeros(batch_size * rows, 4, device=device),
        tracks_ids=ids,
    )
    deformation_positions, deformation_rotations = _deform_batch(node, layer, timestamps.flatten(), batch_size, tracks)
    assert len(network.inputs) == 1
    torch.testing.assert_close(network.inputs[0], torch.cat(reference_embeddings), rtol=0, atol=0)
    torch.testing.assert_close(deformation_positions, torch.cat(reference_positions), rtol=0, atol=0)
    torch.testing.assert_close(deformation_rotations, torch.cat(reference_rotations), rtol=0, atol=0)

    cache = CameraBatchParameterCache()
    for _ in range(2):
        cached_positions, cached_rotations = _deform_batch(
            node, layer, timestamps.flatten(), batch_size, tracks, parameter_cache=cache
        )
        torch.testing.assert_close(cached_positions, deformation_positions, rtol=0, atol=0)
        torch.testing.assert_close(cached_rotations, deformation_rotations, rtol=0, atol=0)
        torch.testing.assert_close(network.inputs[-1], torch.cat(reference_embeddings), rtol=0, atol=0)
