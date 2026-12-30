# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Literal

import numpy as np

import nurec.instant_nurec.predict.export_usdz as export_usdz

from nurec.config.checkpoint import ArtifactConfig
from nurec.instant_nurec.predict.export_usdz import build_flat_grid_ground_mesh
from nurec.utils.io.mesh import Mesh


def test_flat_grid_ground_mesh_covers_square_with_local_triangles() -> None:
    vertices, triangles = build_flat_grid_ground_mesh()

    assert vertices.shape == (101 * 101, 3)
    assert triangles.shape == (100 * 100 * 2, 3)
    assert np.allclose(vertices[:, 2], 0.0)
    assert vertices[:, 0].min() == np.float32(-500.0)
    assert vertices[:, 0].max() == np.float32(500.0)
    assert vertices[:, 1].min() == np.float32(-500.0)
    assert vertices[:, 1].max() == np.float32(500.0)

    corners = vertices[triangles, :2]
    edge_lengths = np.linalg.norm(corners[:, [1, 2, 0], :] - corners, axis=2)
    assert edge_lengths.max() <= np.float32(10.0) * np.sqrt(np.float32(2.0)) + np.float32(1e-3)


def test_build_artifact_cache_uses_lattice_only_for_grid(monkeypatch: Any) -> None:
    lattice_vertices = np.zeros((3, 3), dtype=np.float32)
    lattice_triangles = np.zeros((1, 3), dtype=np.int32)
    delaunay_vertices = np.ones((4, 3), dtype=np.float32)
    delaunay_triangles = np.ones((2, 3), dtype=np.int32)
    grid_calls: list[bool] = []
    delaunay_calls: list[dict[str, object]] = []

    def fake_grid() -> tuple[np.ndarray, np.ndarray]:
        grid_calls.append(True)
        return lattice_vertices, lattice_triangles

    class FakeDelaunay:
        def __init__(self, **kwargs: object) -> None:
            delaunay_calls.append(kwargs)

        def build_mesh_from_points(self, points: np.ndarray) -> tuple[None, np.ndarray, np.ndarray, None]:
            assert points.shape == (10000, 3)
            return None, delaunay_triangles, delaunay_vertices, None

    class Metadata:
        scene_id: str | None = None

    class Primitive:
        def device(self) -> str:
            return "cpu"

        def rigid_transform(self, transform: object) -> object:
            return self

    class WorldBase:
        def to(self, device: str) -> str:
            return device

    class Rig:
        T_world_base = WorldBase()

    monkeypatch.setattr(export_usdz, "build_flat_grid_ground_mesh", fake_grid)
    monkeypatch.setattr(export_usdz, "DelaunayElevationMeshingAlgorithm", FakeDelaunay)
    monkeypatch.setattr(export_usdz, "get_metadata", lambda *args, **kwargs: Metadata())
    monkeypatch.setattr(export_usdz, "serialize_metadata", lambda *args, **kwargs: None)
    monkeypatch.setattr(export_usdz, "transform_rig_trajectories", lambda rig, left_transform: rig)
    monkeypatch.setattr(export_usdz, "move_data_to_device", lambda data, device: data)

    def run(topology: Literal["delaunay", "grid"] | None) -> np.ndarray:
        grid_calls.clear()
        delaunay_calls.clear()
        captured: dict[str, np.ndarray] = {}

        def fake_serialize_mesh(**kwargs: object) -> str:
            mesh = kwargs["mesh"]
            assert isinstance(mesh, Mesh)
            captured["vertices"] = mesh.vertices
            return "mesh"

        monkeypatch.setattr(export_usdz, "serialize_mesh", fake_serialize_mesh)
        if topology is None:
            ground = ArtifactConfig.MeshConfig.GroundMeshConfig(enabled=True)
        else:
            ground = ArtifactConfig.MeshConfig.GroundMeshConfig(enabled=True, mesh_topology=topology)
        config = ArtifactConfig(
            checkpoint=ArtifactConfig.ArtifactCheckpointConfig(enabled=False),
            parsed_config=ArtifactConfig.ParsedConfigConfig(enabled=False),
            rig_trajectories=ArtifactConfig.RigTrajectoriesConfig(enabled=False),
            sequence_tracks=ArtifactConfig.SequenceTracksConfig(enabled=False),
            mesh=ArtifactConfig.MeshConfig(ground=ground),
        )
        export_usdz.build_artifact_cache(
            config,
            Primitive(),  # type: ignore[arg-type]
            Rig(),  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            {"ncore_json_path": "sequence.ncore.json", "sequence_id": "seq"},
        )
        return captured["vertices"]

    assert run("grid") is lattice_vertices
    assert grid_calls == [True]
    assert delaunay_calls == []

    assert run("delaunay") is delaunay_vertices
    assert grid_calls == []
    assert delaunay_calls == [{"enable_downsampling": False, "mesh_topology": "delaunay"}]

    assert run(None) is delaunay_vertices
    assert grid_calls == []
    assert delaunay_calls == [{"enable_downsampling": False, "mesh_topology": "delaunay"}]
