# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extract recorded construction appearance for downstream scene-clone exporters."""

from pathlib import Path

import click
import torch
import yaml

from nurec.artifact import Artifact
from nurec.models.gaussians.utils import write_ply_3dgs
from nurec.render import RenderableModel


@click.command("export-construction-assets")
@click.option("--artifact-path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--actor-id", "actor_ids", multiple=True, required=True, help="Recorded construction actor ID; repeatable."
)
@click.option("--output-dir", type=click.Path(path_type=Path), required=True, help="New directory; never overwritten.")
@torch.no_grad()
def export_construction_assets(artifact_path: Path, actor_ids: tuple[str, ...], output_dir: Path) -> None:
    """Export selected cones/poles/barriers as normalized PLYs and metadata.yaml.

    No training data or retraining is required. The metadata uses the same schema
    as export-external-assets; the source artifact is not modified. These assets
    contain RGB Gaussian appearance, not learned LiDAR/semantic signal channels.
    """
    if output_dir.exists():
        raise click.ClickException(f"Output directory already exists: {output_dir}")
    model = RenderableModel.load_from_artifact(Artifact(artifact_path))
    extracted = {}
    for actor_id in actor_ids:
        asset, track = model.get_construction_actor_asset(actor_id)
        canonical_id = track.tracks_id[0]
        if canonical_id in extracted:
            raise click.ClickException(f"Duplicate construction actor ID: {actor_id}")
        extracted[canonical_id] = (asset, track)

    output_dir.mkdir(parents=True)
    metadata: dict[str, dict[str, object]] = {"assets": {}}
    for actor_id, (asset, track) in extracted.items():
        ply_file = f"{actor_id}/{actor_id}.ply"
        write_ply_3dgs(
            output_dir / ply_file,
            asset.positions,
            asset.rotations,
            asset.scales,
            asset.densities,
            asset.features_albedo,
            asset.features_specular,
        )
        metadata["assets"][actor_id] = {
            "ply_file": ply_file,
            "label_class": track.tracks_label_class[0],
            "cuboids_dims": track.cuboids_dims[0].cpu().tolist(),
            "source_actor_id": actor_id,
            "source_kind": "recorded_construction",
        }
    with (output_dir / "metadata.yaml").open("w") as stream:
        yaml.safe_dump(metadata, stream, sort_keys=False)
    click.echo(f"Exported {len(extracted)} construction assets to {output_dir}")
