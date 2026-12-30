# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import torch
import yaml

from click.testing import CliRunner

from nurec.models.gaussians.utils import Asset
from nurec.utils.io.export import construction_assets as module


def test_export_construction_assets_uses_reusable_metadata_and_does_not_overwrite(tmp_path, monkeypatch):
    artifact_path = tmp_path / "last.usdz"
    artifact_path.write_bytes(b"source artifact sentinel")
    asset = Asset.from_tensors(
        positions=torch.tensor([[0.1, 0.2, 0.3]]),
        rotations=torch.tensor([[1.0, 0, 0, 0]]),
        scales=torch.tensor([[-2.0, -3, -4]]),
        densities=torch.tensor([[0.5]]),
        features_albedo=torch.tensor([[0.1, 0.2, 0.3]]),
        features_specular=torch.arange(45, dtype=torch.float32).reshape(1, 45),
    )
    source = SimpleNamespace(tracks_id=["7"], tracks_label_class=["cone"], cuboids_dims=torch.tensor([[0.4, 0.4, 0.8]]))
    model = Mock()
    model.get_construction_actor_asset.return_value = asset, source
    load = Mock(return_value=model)
    monkeypatch.setattr(module, "Artifact", lambda path: path)
    monkeypatch.setattr(module.RenderableModel, "load_from_artifact", load)
    output_dir = tmp_path / "assets"
    args = ["--artifact-path", str(artifact_path), "--actor-id", "7", "--output-dir", str(output_dir)]
    result = CliRunner().invoke(module.export_construction_assets, args)
    assert result.exit_code == 0, result.exception
    metadata = yaml.safe_load((output_dir / "metadata.yaml").read_text())
    assert metadata["assets"]["7"]["label_class"] == "cone"
    ply_path = output_dir / metadata["assets"]["7"]["ply_file"]
    loaded = Asset(ply_path, device="cpu")
    torch.testing.assert_close(loaded.positions, asset.positions, atol=0, rtol=0)
    torch.testing.assert_close(loaded.features_specular, asset.features_specular, atol=0, rtol=0)
    assert artifact_path.read_bytes() == b"source artifact sentinel"
    before = ply_path.read_bytes()
    again = CliRunner().invoke(module.export_construction_assets, args)
    assert again.exit_code != 0
    assert "already exists" in again.output
    assert ply_path.read_bytes() == before
    assert load.call_count == 1
