# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check scene loading and shared-scene camera batches through real CUDA rendering."""

import contextlib
import gc
import io
import json
import math
import warnings
import weakref
import zipfile

from collections import OrderedDict
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

from omegaconf import OmegaConf

import nurec.grpc.serve as serve
import nurec.models.gaussians.renderers as gaussian_renderers
import nurec.render.render as render

from ncore.data import OpenCVPinholeCameraModelParameters, RowOffsetStructuredSpinningLidarModelParameters, ShutterType
from nurec.artifact import SEMANTIC_CLASS_NAMES_FILENAME, Artifact
from nurec.config.model import ModelConfig, SkyEnvMapBackgroundConfig
from nurec.config.trainer import TrainerConfig
from nurec.datasets.summary import DataSourceSummary
from nurec.datasets.tracks import CuboidTracks, TrackFlags
from nurec.grpc.cache_keys import BackendCacheKey, SceneCacheKey
from nurec.grpc.pose import grpc_pose_to_tquat, tquat_to_grpc_pose
from nurec.grpc.protos.sensorsim_pb2 import (
    BatchCameraRenderRequest,
    BatchCameraRenderRequestItem,
    CameraRenderProduct,
    CameraRenderRequest,
    CameraSpec,
    DynamicObject,
    ImageFormat,
    LidarRenderRequest,
    PosePair,
    RGBRenderRequest,
)
from nurec.grpc.serve import Backend, BackendCache, PreparedBackend, SensorSimService, _CameraBatchDispatch
from nurec.models.background import SkyEnvMapBackground
from nurec.models.gaussians.construction_barriers_model import ConstructionBarriersGaussianModel
from nurec.models.gaussians.gaussians_composite import GaussiansComposite
from nurec.models.gaussians.gaussians_model import RigidGaussianModel, SHGaussianModel
from nurec.models.post_processing import PPISPLegacyPostProcessing
from nurec.render.render import CameraFrame, CameraRenderOptions, LidarRayBundle, PoseRange, RayBundle
from nurec.utils.batch import RectSubsampled
from nurec.utils.geometry import quat_mult_xyzw
from nurec.utils.lidar_model import LidarModelBundle
from nurec.utils.types import FrameConversion, RigTrajectories


@pytest.fixture
def dynamic_artifact(tmp_path: Path) -> Artifact:
    """Export three Gaussians on one moving track, with per-track Fourier appearance."""
    return _export_dynamic_artifact(tmp_path, ppisp=False)


@pytest.fixture
def ppisp_artifact(tmp_path: Path) -> Artifact:
    """Export the dynamic scene with legacy PPISP whose vignetting depends on pixel position."""
    return _export_dynamic_artifact(tmp_path, ppisp=True)


@pytest.fixture
def fourier_fold_artifact(tmp_path: Path) -> Artifact:
    """Export the dynamic scene plus a static layer with holistic Fourier appearance, which the renderer folds."""
    return _export_dynamic_artifact(tmp_path, ppisp=False, static_fourier=True)


@pytest.fixture
def semantic_artifact(tmp_path: Path) -> Artifact:
    """Export the foldable scene with the 20-class camera semantic head production configs train."""
    return _export_dynamic_artifact(tmp_path, ppisp=False, static_fourier=True, semantic_classes=20)


@pytest.fixture
def visibility_artifact(tmp_path: Path) -> Artifact:
    """Export a dynamic vehicle, a static rigid, two recorded barriers and a background."""
    return _export_dynamic_artifact(tmp_path, ppisp=False, static_fourier=True, static_rigid=True, construction=True)


def _semantic_head_config(semantic_classes: int) -> dict:
    """The layer's ``extra_signal`` entry for a camera semantic head, or none without classes."""
    if not semantic_classes:
        return {}
    head = {"n_signal_dim": semantic_classes, "sensor_type": "camera", "activation": "none"}
    return {"extra_signal": {"semantic_logits": head}}


def _semantic_logits(class_ids: list[int], semantic_classes: int) -> torch.Tensor:
    """One row of logits per Gaussian, peaked on its class; zero-width without a semantic head."""
    if not semantic_classes:
        return torch.empty(len(class_ids), 0)
    return 4.0 * torch.eye(semantic_classes)[class_ids]


def _static_fourier_layer_config(semantic_classes: int) -> dict:
    return {
        **_semantic_head_config(semantic_classes),
        "name": "sh-gaussians",
        "density_activation": "sigmoid",
        "scale_activation": "exp",
        "rotation_activation": "normalize",
        "fourier_features_dim": 3,
        "time_embed": {"name": "holistic-remap-time-input-embedding", "remap_min": 0, "remap_max": 1},
        "progressive_training": {
            "init_n_features": 0,
            "max_n_features": 3,
            "increase_frequency": 1000,
            "increase_step": 1,
        },
        "particle": {
            "radiance_sph_degree": 3,
            "radiance_sph_O0": True,
            "density_kernel_planar": False,
            "density_kernel_degree": 2,
            "density_kernel_min_response": 0.0113,
            "ray_spread_filter_enabled": False,
            "extra_signal_dim": 0,
            "camera_extra_signal_dim": semantic_classes,
            "lidar_extra_signal_dim": 0,
            "lidar_extra_signal_sph_degree": 0,
        },
        "initialization": {"name": "random", "local_debug_dir": None, "scale_multiplier": 1.0},
        "tracks": {"is_standalone": True},
    }


def _export_dynamic_artifact(
    tmp_path: Path,
    ppisp: bool,
    static_fourier: bool = False,
    semantic_classes: int = 0,
    *,
    actor_density_logit: float = 8.0,
    static_rigid: bool = False,
    construction: bool = False,
) -> Artifact:
    camera = OpenCVPinholeCameraModelParameters(
        resolution=np.array([16, 16], dtype=np.uint64),
        focal_length=np.array([16, 16], dtype=np.float32),
        principal_point=np.array([8, 8], dtype=np.float32),
        radial_coeffs=np.zeros(6, dtype=np.float32),
        tangential_coeffs=np.zeros(2, dtype=np.float32),
        thin_prism_coeffs=np.zeros(4, dtype=np.float32),
        shutter_type=ShutterType.GLOBAL,
    )
    lidar = RowOffsetStructuredSpinningLidarModelParameters(
        spinning_frequency_hz=10.0,
        spinning_direction="ccw",
        n_rows=4,
        n_columns=8,
        row_elevations_rad=np.linspace(0.1, -0.1, 4).astype(np.float32),
        column_azimuths_rad=np.linspace(-0.1, 0.1, 8).astype(np.float32),
        row_azimuth_offsets_rad=np.zeros(4, dtype=np.float32),
    )
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    poses[:, 0, 3] = 5.0
    poses[1, 1, 3] = 0.5
    tracks = CuboidTracks.Factory.from_numpy(
        ["car"],
        [poses],
        [np.array([0, 1_000_000], dtype=np.int64)],
        ["automobile"],
        [TrackFlags.DYNAMIC],
        [np.array([2.0, 2.0, 2.0], dtype=np.float32)],
        device=torch.device("cpu"),
    )
    all_tracks = tracks
    if static_rigid:
        static_poses = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
        static_poses[:, :3, 3] = [5.0, 1.7, 0.0]
        static_tracks = CuboidTracks.Factory.from_numpy(
            ["parked"],
            [static_poses],
            [np.array([0, 1_000_000], dtype=np.int64)],
            ["automobile"],
            [TrackFlags.CONTROLLABLE],
            [np.array([2.0, 2.0, 2.0], dtype=np.float32)],
            device=torch.device("cpu"),
        )
        all_tracks = CuboidTracks.Ops.concatenate([tracks, static_tracks])
    rig = RigTrajectories(
        T_world_base=torch.eye(4, dtype=torch.float64),
        world_to_nurec=FrameConversion(matrix=np.eye(4, dtype=np.float32)),
        rig_trajectories=[
            RigTrajectories.RigTrajectory(
                sequence_id="scene",
                rig_bbox=None,
                cameras_frame_timestamps_us={"camera": torch.tensor([[0, 0], [1_000_000, 1_000_000]])},
                lidars_frame_timestamps_us={"lidar": torch.tensor([[0, 100_000], [800_000, 900_000]])},
                T_rig_worlds=torch.eye(4, dtype=torch.float64).repeat(2, 1, 1),
                T_rig_world_timestamps_us=torch.tensor([0, 1_000_000]),
            )
        ],
        camera_calibrations=OrderedDict(
            camera=RigTrajectories.CameraCalibration(
                sequence_id="scene",
                logical_sensor_name="camera",
                unique_sensor_idx=0,
                T_sensor_rig=torch.eye(4),
                camera_model_parameters=camera,
            )
        ),
        lidar_calibrations=OrderedDict(
            lidar=RigTrajectories.LidarCalibration(
                sequence_id="scene",
                logical_sensor_name="lidar",
                unique_sensor_idx=0,
                T_sensor_rig=torch.eye(4),
                lidar_model_parameters=lidar,
            )
        ),
    )
    summary = DataSourceSummary.State(
        n_frames_per_camera=np.array([2], dtype=np.int32),
        n_training_frames_per_camera=np.array([2], dtype=np.int32),
        n_frames_per_lidar=np.array([2], dtype=np.int32),
        sequence_tracks_all={"scene": all_tracks},
        sequence_tracks_dynamic={"scene": tracks},
        rig_trajectories=rig,
        xform_matrices=np.zeros((0, 4), dtype=np.float32),
        aabb_blb=np.array([[-10, -10, -10]], dtype=np.float32),
        aabb_trf=np.array([[10, 10, 10]], dtype=np.float32),
    )
    config = ModelConfig.model_validate(
        OmegaConf.create(
            {
                "name": "gaussians-composite",
                "train_num_rays": 1,
                "calib": {"name": "skip-calib", "camera": {"enabled": False}, "lidar": {"enabled": False}},
                "background": {"name": "skip-background"},
                "renderer": {"name": "3dgut-gsplat"},
                "strategy": {
                    "name": "mcmc",
                    **(
                        {
                            "independent_layer_max_n_gaussians": {"barriers": 100},
                            "cuboid_grouped_layer_ids": ["barriers"],
                        }
                        if construction
                        else {}
                    ),
                },
                "post_processing": {"main": {"name": "ppisp-post-processing-legacy"}} if ppisp else {},
                "layers": {
                    **({"static": _static_fourier_layer_config(semantic_classes)} if static_fourier else {}),
                    "dynamic_rigids": {
                        **_semantic_head_config(semantic_classes),
                        "name": "rigid-gaussians",
                        "density_activation": "sigmoid",
                        "scale_activation": "exp",
                        "rotation_activation": "normalize",
                        "fourier_features_dim": 3,
                        "fourier_freeze_until_step": 10,
                        "time_embed": {"name": "individual-remap-time-input-embedding", "remap_min": 0, "remap_max": 1},
                        "progressive_training": {
                            "init_n_features": 0,
                            "max_n_features": 3,
                            "increase_frequency": 1000,
                            "increase_step": 1,
                        },
                        "particle": {
                            "radiance_sph_degree": 3,
                            "radiance_sph_O0": True,
                            "density_kernel_planar": False,
                            "density_kernel_degree": 2,
                            "density_kernel_min_response": 0.0113,
                            "ray_spread_filter_enabled": False,
                            "extra_signal_dim": 0,
                            "camera_extra_signal_dim": semantic_classes,
                            "lidar_extra_signal_dim": 0,
                            "lidar_extra_signal_sph_degree": 0,
                        },
                        "initialization": {"name": "random", "local_debug_dir": None, "scale_multiplier": 1.0},
                        "tracks": {"is_dynamic": True},
                        "tracks_calib": {"name": "skip-tracks-calib", "visualize": False},
                        "optimize_track_albedo": False,
                        "optimize_track_scale": False,
                        "track_albedo": {},
                        "track_scale": {},
                    },
                    **(
                        {
                            "static_rigids": {
                                **_static_fourier_layer_config(semantic_classes),
                                "name": "rigid-gaussians",
                                "time_embed": {
                                    "name": "individual-remap-time-input-embedding",
                                    "remap_min": 0,
                                    "remap_max": 1,
                                },
                                "tracks": {"is_dynamic": False},
                                "tracks_calib": {"name": "skip-tracks-calib", "visualize": False},
                                "is_static": True,
                                "optimize_track_albedo": False,
                                "optimize_track_scale": False,
                                "track_albedo": {},
                                "track_scale": {},
                            }
                        }
                        if static_rigid
                        else {}
                    ),
                    **(
                        {
                            "barriers": {
                                **_static_fourier_layer_config(semantic_classes),
                                "name": "construction-barriers-gaussians",
                                "fourier_features_dim": 1,
                                "time_embed": None,
                            }
                        }
                        if construction
                        else {}
                    ),
                },
            }
        )
    )
    trainer = TrainerConfig(
        max_epochs=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        precision="32",
    )
    model = GaussiansComposite(config, trainer, DataSourceSummary(state=summary, datasource=None), False)
    node = model.gaussians_nodes["dynamic_rigids"]
    assert isinstance(node, SHGaussianModel)
    for name, tensor in {
        "positions": torch.tensor([[0.0, -0.3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.3, 0.0]]),
        "rotations": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1),
        "scales": torch.full((3, 3), -0.5),
        "densities": torch.full((3, 1), actor_density_logit),
        "features_albedo": torch.tensor([[[0.5, 0.3, 0.7], [0.1, 0.05, 0.1], [0.05, 0.1, 0.05]]]).repeat(3, 1, 1),
        "features_specular": torch.zeros(3, 45),
        "extra_signal": torch.empty(3, 0),
        "camera_extra_signal": _semantic_logits([1, 2, 3], semantic_classes),
        "lidar_extra_signal": torch.empty(3, 0),
    }.items():
        setattr(node, name, torch.nn.Parameter(tensor))
    node.gaussian_cuboid_ids = torch.nn.Buffer(torch.zeros(3, dtype=torch.int32))
    node.n_active_features = 0
    if static_fourier:
        static = model.gaussians_nodes["static"]
        assert isinstance(static, SHGaussianModel)
        for name, tensor in {
            "positions": torch.tensor([[5.0, 0.0, -1.5], [5.0, 0.0, 1.5]]),
            "rotations": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
            "scales": torch.full((2, 3), -0.5),
            "densities": torch.full((2, 1), 8.0),
            "features_albedo": torch.tensor([[[0.4, 0.4, 0.4], [0.3, -0.2, 0.1], [-0.1, 0.2, 0.3]]]).repeat(2, 1, 1),
            "features_specular": torch.zeros(2, 45),
            "extra_signal": torch.empty(2, 0),
            "camera_extra_signal": _semantic_logits([4, 5], semantic_classes),
            "lidar_extra_signal": torch.empty(2, 0),
        }.items():
            setattr(static, name, torch.nn.Parameter(tensor))
        static.n_active_features = 0
    if static_rigid:
        rigid = model.gaussians_nodes["static_rigids"]
        assert isinstance(rigid, RigidGaussianModel) and rigid.is_static
        for name, tensor in {
            "positions": torch.tensor([[0.0, 0.0, -0.2], [0.0, 0.0, 0.2]]),
            "rotations": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
            "scales": torch.full((2, 3), -0.8),
            "densities": torch.full((2, 1), 8.0),
            "features_albedo": torch.tensor([[[0.9, 0.15, 0.15], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]).repeat(2, 1, 1),
            "features_specular": torch.zeros(2, 45),
            "extra_signal": torch.empty(2, 0),
            "camera_extra_signal": _semantic_logits([6, 7], semantic_classes),
            "lidar_extra_signal": torch.empty(2, 0),
        }.items():
            setattr(rigid, name, torch.nn.Parameter(tensor))
        rigid.gaussian_cuboid_ids = torch.nn.Buffer(torch.zeros(2, dtype=torch.int32))
        rigid.n_active_features = 0
    if construction:
        barriers = model.gaussians_nodes["barriers"]
        assert isinstance(barriers, ConstructionBarriersGaussianModel)
        barriers._cuboid_records = [
            {
                "track_id": track_id,
                "class_id": class_id,
                "center_nurec": [5.0, -1.7, z],
                "dimensions_m": [1.2, 1.2, 1.2],
                "rotation_nurec": np.eye(3).tolist(),
            }
            for track_id, class_id, z in ((7, 12, 1.0), (11, 13, -1.0))
        ]
        for name, tensor in {
            "positions": torch.tensor([[5.0, -1.7, 0.8], [5.0, -1.7, 1.2], [5.0, -1.7, -1.2], [5.0, -1.7, -0.8]]),
            "rotations": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1),
            "scales": torch.full((4, 3), -0.8),
            "densities": torch.full((4, 1), 8.0),
            "features_albedo": torch.tensor([[0.1, 0.9, 0.2], [0.1, 0.9, 0.2], [0.1, 0.2, 0.9], [0.1, 0.2, 0.9]]),
            "features_specular": torch.zeros(4, 45),
            "extra_signal": torch.empty(4, 0),
            "camera_extra_signal": _semantic_logits([8, 9, 10, 11], semantic_classes),
            "lidar_extra_signal": torch.empty(4, 0),
        }.items():
            setattr(barriers, name, torch.nn.Parameter(tensor))
        barriers.barrier_object_id = torch.nn.Buffer(torch.tensor([7, 7, 11, 11], dtype=torch.int64))
        barriers.n_active_features = 0
    if ppisp:
        post_processing = model.post_processings[0]
        assert isinstance(post_processing, PPISPLegacyPostProcessing)
        post_processing.ppisp.vignetting_params.data[..., 2] = -0.5
    checkpoint = io.BytesIO()
    torch.save(
        {"state_dict": {f"model.{key}": value for key, value in model.state_dict().items()}, "load_in_place": False},
        checkpoint,
    )
    path = tmp_path / "scene.usdz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("metadata.yaml", "scene_id: scene\n")
        archive.writestr(
            "parsed_config.yaml",
            OmegaConf.to_yaml(
                OmegaConf.create(
                    {
                        "model": config.model_dump(),
                        "trainer": trainer.model_dump(),
                    }
                )
            ),
        )
        archive.writestr("datasource_summary.json", summary.to_json())
        archive.writestr("rig_trajectories.json", rig.to_json())
        archive.writestr("checkpoint.ckpt", checkpoint.getvalue())
        if semantic_classes:
            names = [f"class_{class_id}" for class_id in range(semantic_classes)]
            archive.writestr(SEMANTIC_CLASS_NAMES_FILENAME, json.dumps(names))
    return Artifact(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
@pytest.mark.parametrize("explicit_intrinsics,edit_actors", [(False, False), (True, False), (True, True)])
def test_shared_camera_batch_matches_sequential_rendering(
    dynamic_artifact: Artifact, explicit_intrinsics: bool, edit_actors: bool
) -> None:
    key = BackendCacheKey(SceneCacheKey(scene_id="scene"), dynamic_artifact.sha256_footprint)
    backend = Backend.from_artifact(dynamic_artifact, Backend.RendererType.DEFAULT, 1, backend_cache_key=key)
    model = backend.renderable_model._model
    assert isinstance(model, GaussiansComposite)
    intrinsics = (
        next(backend.camera_bank.get_available_cameras()).intrinsics
        if explicit_intrinsics
        else CameraSpec(logical_id="camera")
    )
    actor_start = tquat_to_grpc_pose(torch.tensor([5.0, -0.2, 0.0, 0.0, 0.0, 0.0, 1.0]))
    actor_end = tquat_to_grpc_pose(torch.tensor([5.0, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0]))
    actors = (
        [DynamicObject(track_id="car", pose_pair=PosePair(start_pose=actor_start, end_pose=actor_end))]
        if edit_actors
        else []
    )
    reference_images: list[torch.Tensor] = []
    for timestamp, resolution in ((250_000, 16), (750_000, 16), (750_000, 8), (250_000, 16)):
        requests = []
        for offset in (-0.5, 0.5):
            pose = tquat_to_grpc_pose(torch.tensor([0.0, offset, 0.0, 0.0, 2**-0.5, 0.0, 2**-0.5]))
            requests.append(
                CameraRenderRequest(
                    scene_id="scene",
                    camera_intrinsics=intrinsics,
                    sensor_pose=PosePair(start_pose=pose, end_pose=pose),
                    resolution_h=resolution,
                    resolution_w=resolution,
                    frame_start_us=timestamp,
                    frame_end_us=timestamp + 10_000,
                    dynamic_objects=actors,
                )
            )
        expected: list[torch.Tensor] = []
        for request in requests:
            image = backend.render_camera_request(request, enable_editing_actors=edit_actors)[0].color_image
            assert image is not None and image.count_nonzero() > 0
            assert image.shape == (resolution, resolution, 3)
            expected.append(image)
        with (
            mock.patch.object(model, "_collect_sensor", wraps=model._collect_sensor) as collect,
            mock.patch.object(
                gaussian_renderers.gsplat, "rasterization", wraps=gaussian_renderers.gsplat.rasterization
            ) as rasterize,
        ):
            frames, dispatch, _ = backend.render_camera_batch_shared_scene(requests, enable_editing_actors=edit_actors)
        assert dispatch == _CameraBatchDispatch.NATIVE_BATCHED_RAYS
        assert collect.call_count == 1
        assert rasterize.call_count == 1
        assert frames is not None and len(frames) == len(requests)
        for frame, image in zip(frames, expected):
            torch.testing.assert_close(frame.color_image, image)
        assert not torch.equal(expected[0], expected[1])
        reference_images.append(expected[0])
        reversed_frames, _, _ = backend.render_camera_batch_shared_scene(
            list(reversed(requests)), enable_editing_actors=edit_actors
        )
        assert reversed_frames is not None
        for frame, image in zip(reversed_frames, reversed(expected)):
            torch.testing.assert_close(frame.color_image, image)
    assert not torch.equal(reference_images[0], reference_images[1])
    torch.testing.assert_close(reference_images[0], reference_images[-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_camera_render_request_issues_no_host_sync(ppisp_artifact: Artifact) -> None:
    key = BackendCacheKey(SceneCacheKey(scene_id="scene"), ppisp_artifact.sha256_footprint)
    backend = Backend.from_artifact(ppisp_artifact, Backend.RendererType.DEFAULT, 1, backend_cache_key=key)
    pose = tquat_to_grpc_pose(torch.tensor([0.0, 0.0, 0.0, 0.0, 2**-0.5, 0.0, 2**-0.5]))
    request = CameraRenderRequest(
        scene_id="scene",
        camera_intrinsics=CameraSpec(logical_id="camera"),
        sensor_pose=PosePair(start_pose=pose, end_pose=pose),
        resolution_h=16,
        resolution_w=16,
        frame_start_us=250_000,
        frame_end_us=260_000,
    )
    backend.render_camera_request(request)
    torch.cuda.synchronize()
    _assert_renders_without_host_sync(backend, request)


def _assert_renders_without_host_sync(backend: Backend, request: CameraRenderRequest) -> None:
    # Sync debug mode does not report device-wide or event synchronization, so spy on those.
    with (
        warnings.catch_warnings(record=True) as caught,
        mock.patch.object(torch.cuda, "synchronize", wraps=torch.cuda.synchronize) as device_sync,
        mock.patch.object(
            torch.cuda.Event, "synchronize", autospec=True, side_effect=torch.cuda.Event.synchronize
        ) as event_sync,
    ):
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            backend.render_camera_request(request)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    assert [str(w.message) for w in caught if "called a synchronizing CUDA operation" in str(w.message)] == []
    assert device_sync.call_count == 0
    assert event_sync.call_count == 0


def _backend_and_request(artifact: Artifact) -> tuple[Backend, CameraRenderRequest]:
    key = BackendCacheKey(SceneCacheKey(scene_id="scene"), artifact.sha256_footprint)
    backend = Backend.from_artifact(artifact, Backend.RendererType.DEFAULT, 1, backend_cache_key=key)
    pose = tquat_to_grpc_pose(torch.tensor([0.0, 0.0, 0.0, 0.0, 2**-0.5, 0.0, 2**-0.5]))
    request = CameraRenderRequest(
        scene_id="scene",
        camera_intrinsics=CameraSpec(logical_id="camera"),
        sensor_pose=PosePair(start_pose=pose, end_pose=pose),
        resolution_h=16,
        resolution_w=16,
        frame_start_us=250_000,
        frame_end_us=260_000,
    )
    return backend, request


def _color(backend: Backend, request: CameraRenderRequest) -> torch.Tensor:
    image = backend.render_camera_request(request)[0].color_image
    assert image is not None
    return image


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_tile_local_camera_batch_matches_stored_rays_with_sky_and_ppisp(ppisp_artifact: Artifact) -> None:
    backend, request = _backend_and_request(ppisp_artifact)
    model = backend.renderable_model._model
    assert isinstance(model, GaussiansComposite)
    assert isinstance(model.post_processings[0], PPISPLegacyPostProcessing)
    background = SkyEnvMapBackground(
        SkyEnvMapBackgroundConfig(
            name="sky-env-map",
            envmap_type="cubemap",
            width=8,
            height=8,
            min_grad_updates=0,
            should_inpaint=False,
            inpaint_threshold=0.05,
            inpaint_kernel_size=1,
        ),
        model.trainer_config,
    )
    background.to(backend.renderable_model.device).eval()
    with torch.no_grad():
        background.textures.copy_(
            torch.linspace(0.1, 0.9, background.textures.numel(), device=background.textures.device).reshape_as(
                background.textures
            )
        )
    model.background = background

    base_pose = grpc_pose_to_tquat(request.sensor_pose.start_pose)
    requests = []
    for offset, yaw in ((-0.5, 0.0), (0.5, 0.6)):
        pose = base_pose.clone()
        pose[1] = offset
        yaw_quat = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
        pose[3:] = quat_mult_xyzw(yaw_quat, pose[3:])
        view = CameraRenderRequest()
        view.CopyFrom(request)
        view.sensor_pose.start_pose.CopyFrom(tquat_to_grpc_pose(pose))
        view.sensor_pose.end_pose.CopyFrom(view.sensor_pose.start_pose)
        requests.append(view)

    stored, stored_dispatch, _ = backend.render_camera_batch_shared_scene(requests)
    local, local_dispatch, _ = backend.render_camera_batch_shared_scene(requests, tile_local_rays=True)
    assert stored_dispatch == _CameraBatchDispatch.NATIVE_BATCHED_RAYS
    assert local_dispatch == _CameraBatchDispatch.NATIVE_TILE_LOCAL_RAYS
    assert stored is not None and local is not None
    assert len(stored) == len(local) == len(requests)
    for actual, expected in zip(local, stored, strict=True):
        assert actual.color_image is not None and expected.color_image is not None
        assert actual.color_image.shape == (16, 16, 3)
        torch.testing.assert_close(actual.color_image, expected.color_image, rtol=1e-4, atol=1e-5)
    first, second = stored[0].color_image, stored[1].color_image
    assert first is not None and second is not None
    assert not torch.equal(first, second)

    with torch.no_grad():
        background.textures.zero_()
    black_sky, _, _ = backend.render_camera_batch_shared_scene(requests)
    assert black_sky is not None
    black = black_sky[0].color_image
    assert black is not None
    assert not torch.allclose(first, black)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_camera_snapshot_removes_and_restores_actor_without_stale_state(
    fourier_fold_artifact: Artifact, tmp_path: Path
) -> None:
    backend, request = _backend_and_request(fourier_fold_artifact)

    def render_frame() -> torch.Tensor:
        frame, _, _, receipt = backend.render_camera_request(request, enable_editing_actors=True)
        acknowledged = request.actor_snapshot_present or request.HasField("actor_snapshot_scope")
        assert receipt == ("owned-candidates-v1" if acknowledged else "")
        assert frame.color_image is not None
        return frame.color_image.clone()

    background_dir = tmp_path / "background-reference"
    background_dir.mkdir()
    # Encode zero actor opacity before any renderer cache is created.
    background_artifact = _export_dynamic_artifact(
        background_dir, ppisp=False, static_fourier=True, actor_density_logit=float("-inf")
    )
    background_backend, background_request = _backend_and_request(background_artifact)
    expected_background = _color(background_backend, background_request)

    baseline = render_frame()
    request.actor_snapshot_present = True
    hidden = render_frame()
    torch.testing.assert_close(hidden, expected_background, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(hidden, baseline, rtol=1e-5, atol=1e-6)

    actor_pose = tquat_to_grpc_pose(torch.tensor([5.0, 0.125, 0.0, 0.0, 0.0, 0.0, 1.0]))
    actor = request.dynamic_objects.add(track_id="car")
    actor.pose_pair.start_pose.CopyFrom(actor_pose)
    actor.pose_pair.end_pose.CopyFrom(actor_pose)
    visible = render_frame()
    assert not torch.allclose(visible, hidden, rtol=1e-5, atol=1e-6)
    request.ClearField("dynamic_objects")
    torch.testing.assert_close(render_frame(), hidden, rtol=1e-5, atol=1e-6)
    request.ClearField("actor_snapshot_present")
    torch.testing.assert_close(render_frame(), baseline, rtol=1e-5, atol=1e-6)

    request.actor_snapshot_present = True
    request.actor_snapshot_scope.SetInParent()
    torch.testing.assert_close(render_frame(), baseline, rtol=1e-5, atol=1e-6)
    actor = request.dynamic_objects.add(track_id="car")
    actor.pose_pair.start_pose.CopyFrom(actor_pose)
    actor.pose_pair.end_pose.CopyFrom(actor_pose)
    torch.testing.assert_close(render_frame(), visible, rtol=1e-5, atol=1e-6)
    request.ClearField("dynamic_objects")
    request.actor_snapshot_scope.track_ids.append("car")
    request.actor_snapshot_scope.required_track_ids.append("car")
    torch.testing.assert_close(render_frame(), hidden, rtol=1e-5, atol=1e-6)
    request.actor_snapshot_scope.required_track_ids.append("missing")
    with pytest.raises(ValueError, match="not candidates"):
        render_frame()
    request.actor_snapshot_scope.track_ids.append("missing")
    with pytest.raises(ValueError, match="absent from the model"):
        render_frame()

    request.ClearField("actor_snapshot_scope")
    actor = request.dynamic_objects.add(track_id="car")
    actor.pose_pair.start_pose.CopyFrom(actor_pose)
    actor.pose_pair.end_pose.CopyFrom(actor_pose)
    torch.testing.assert_close(render_frame(), visible, rtol=1e-5, atol=1e-6)
    request.ClearField("actor_snapshot_present")
    torch.testing.assert_close(render_frame(), visible, rtol=1e-5, atol=1e-6)
    request.ClearField("dynamic_objects")
    torch.testing.assert_close(render_frame(), baseline, rtol=1e-5, atol=1e-6)


def _listed_pose(
    request: CameraRenderRequest | LidarRenderRequest, track_id: str, xyz: tuple[float, float, float]
) -> None:
    pose = tquat_to_grpc_pose(torch.tensor([*xyz, 0.0, 0.0, 0.0, 1.0]))
    actor = request.dynamic_objects.add(track_id=track_id)
    actor.pose_pair.start_pose.CopyFrom(pose)
    actor.pose_pair.end_pose.CopyFrom(pose)


def _camera_snapshot_image(backend: Backend, request: CameraRenderRequest, receipt: str) -> torch.Tensor:
    frame, _, _, applied = backend.render_camera_request(request, enable_editing_actors=True)
    assert applied == receipt
    assert frame.color_image is not None and frame.color_image.shape == (16, 16, 3)
    return frame.color_image.clone()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_public_camera_static_rigid_hide_and_listed_pose_restore(visibility_artifact: Artifact) -> None:
    backend, request = _backend_and_request(visibility_artifact)
    model = backend.renderable_model._model
    assert isinstance(model, GaussiansComposite)
    assert isinstance(model.gaussians_nodes["static_rigids"], RigidGaussianModel)
    assert model.gaussians_nodes["static_rigids"].is_static
    assert backend.renderable_model.actor_track_ids() == {"car", "parked", "7", "11"}
    assert {obj.id for obj in backend.get_dynamic_objects()} == {"car", "7", "11"}

    baseline = _camera_snapshot_image(backend, request, "")
    request.actor_snapshot_present = True
    request.actor_snapshot_scope.track_ids.append("parked")
    request.actor_snapshot_scope.required_track_ids.append("parked")
    hidden = _camera_snapshot_image(backend, request, "owned-candidates-v1")
    assert not torch.allclose(hidden, baseline, rtol=1e-5, atol=1e-6)

    _listed_pose(request, "parked", (5.0, 1.7, 0.0))
    restored = _camera_snapshot_image(backend, request, "owned-candidates-v1")
    torch.testing.assert_close(restored, baseline, rtol=1e-5, atol=1e-6)
    request.ClearField("dynamic_objects")
    torch.testing.assert_close(
        _camera_snapshot_image(backend, request, "owned-candidates-v1"), hidden, rtol=1e-5, atol=1e-6
    )
    request.ClearField("actor_snapshot_scope")
    request.ClearField("actor_snapshot_present")
    torch.testing.assert_close(_camera_snapshot_image(backend, request, ""), baseline, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_public_camera_construction_full_scoped_and_legacy_visibility(visibility_artifact: Artifact) -> None:
    backend, request = _backend_and_request(visibility_artifact)
    model = backend.renderable_model._model
    assert isinstance(model, GaussiansComposite)
    barriers = model.gaussians_nodes["barriers"]
    assert isinstance(barriers, ConstructionBarriersGaussianModel)
    assert barriers.barrier_object_id.tolist() == [7, 7, 11, 11]
    assert set(model.get_construction_actor_tracks_by_layer()["barriers"].tracks_id) == {"7", "11"}
    assert backend.renderable_model.actor_track_ids() == {"car", "parked", "7", "11"}

    original_apply = barriers.apply_actor_transforms
    calls = []

    def capture(*args, **kwargs):
        result, kept_rows = original_apply(*args, **kwargs)
        calls.append((result, kept_rows))
        return result, kept_rows

    def render_edit(receipt: str, ids: list[int], positions: list[list[float]]) -> torch.Tensor:
        calls.clear()
        image = _camera_snapshot_image(backend, request, receipt)
        assert len(calls) == 1
        result, kept_rows = calls[0]
        assert result["barrier_object_id"].tolist() == ids
        assert kept_rows.tolist() == [i for i, track_id in enumerate((7, 7, 11, 11)) if track_id in ids]
        torch.testing.assert_close(
            result["positions"].cpu(),
            torch.tensor(positions, dtype=torch.float32).reshape(-1, 3),
            rtol=1e-5,
            atol=1e-5,
        )
        return image

    seven = [[5.0, -1.7, 0.8], [5.0, -1.7, 1.2]]
    eleven = [[5.0, -1.7, -1.2], [5.0, -1.7, -0.8]]
    moved_seven = [[5.0, -0.9, 0.8], [5.0, -0.9, 1.2]]
    baseline = _camera_snapshot_image(backend, request, "")
    with mock.patch.object(barriers, "apply_actor_transforms", side_effect=capture):
        # A complete empty snapshot controls every owner, including both barriers.
        request.actor_snapshot_present = True
        full_empty = render_edit("owned-candidates-v1", [], [])
        assert not torch.allclose(full_empty, baseline, rtol=1e-5, atol=1e-6)

        # A present but empty scope controls no IDs, even with an out-of-scope pose.
        request.actor_snapshot_scope.SetInParent()
        _listed_pose(request, "7", (5.0, -0.9, 1.0))
        moved = render_edit("owned-candidates-v1", [7, 7, 11, 11], moved_seven + eleven)
        assert not torch.allclose(moved, baseline, rtol=1e-5, atol=1e-6)

        # Only omitted scoped 11 disappears; listed 7 still moves outside the scope.
        request.actor_snapshot_scope.track_ids.append("11")
        request.actor_snapshot_scope.required_track_ids.append("11")
        moved_subset = render_edit("owned-candidates-v1", [7, 7], moved_seven)
        assert not torch.allclose(moved_subset, moved, rtol=1e-5, atol=1e-6)
        request.ClearField("dynamic_objects")
        hidden_eleven = render_edit("owned-candidates-v1", [7, 7], seven)
        assert not torch.allclose(hidden_eleven, baseline, rtol=1e-5, atol=1e-6)

        # An unmarked barrier edit retains the original listed-only behavior.
        request.ClearField("actor_snapshot_scope")
        request.ClearField("actor_snapshot_present")
        _listed_pose(request, "7", (5.0, -0.9, 1.0))
        torch.testing.assert_close(render_edit("", [7, 7], moved_seven), moved_subset, rtol=1e-5, atol=1e-6)
        request.ClearField("dynamic_objects")
        torch.testing.assert_close(_camera_snapshot_image(backend, request, ""), baseline, rtol=1e-5, atol=1e-6)

        # A legacy vehicle-only request must leave both barrier actors untouched.
        _listed_pose(request, "car", (5.0, 0.8, 0.0))
        calls.clear()
        legacy_vehicle = _camera_snapshot_image(backend, request, "")
        assert calls == []
        assert not torch.allclose(legacy_vehicle, baseline, rtol=1e-5, atol=1e-6)
        request.ClearField("dynamic_objects")
        torch.testing.assert_close(_camera_snapshot_image(backend, request, ""), baseline, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_public_lidar_scoped_static_and_construction_visibility(visibility_artifact: Artifact) -> None:
    backend, _ = _backend_and_request(visibility_artifact)
    pose = tquat_to_grpc_pose(torch.tensor([0.0, 1.7, 0.0, 0.0, 0.0, 0.0, 1.0]))
    request = LidarRenderRequest(
        scene_id="scene",
        lidar_id="lidar",
        sensor_pose=PosePair(start_pose=pose, end_pose=pose),
        frame_start_us=250_000,
        frame_end_us=350_000,
    )
    request.render_filter.opacity_threshold = 0.01
    request.render_filter.enable_distance_filter = False

    def render_points(receipt: str) -> np.ndarray:
        response = backend.render_lidar_request(request, enable_editing_actors=True)
        assert response.actor_snapshot_applied == receipt
        points = np.frombuffer(response.point_xyzs_buffer, dtype="<f4").reshape(-1, 3).copy()
        assert len(points) == response.num_points
        return points

    baseline = render_points("")
    assert len(baseline) > 0
    request.actor_snapshot_present = True
    request.actor_snapshot_scope.track_ids.append("parked")
    request.actor_snapshot_scope.required_track_ids.append("parked")
    hidden = render_points("owned-candidates-v1")
    assert hidden.shape != baseline.shape or not np.allclose(hidden, baseline, rtol=1e-5, atol=1e-5)
    _listed_pose(request, "parked", (5.0, 1.7, 0.0))
    np.testing.assert_allclose(render_points("owned-candidates-v1"), baseline, rtol=1e-5, atol=1e-5)
    request.ClearField("dynamic_objects")
    request.ClearField("actor_snapshot_scope")
    request.ClearField("actor_snapshot_present")
    np.testing.assert_allclose(render_points(""), baseline, rtol=1e-5, atol=1e-5)

    barrier_pose = tquat_to_grpc_pose(torch.tensor([0.0, -1.7, 1.0, 0.0, 0.0, 0.0, 1.0]))
    request.sensor_pose.start_pose.CopyFrom(barrier_pose)
    request.sensor_pose.end_pose.CopyFrom(barrier_pose)
    baseline_barrier = render_points("")
    assert len(baseline_barrier) > 0
    request.actor_snapshot_present = True
    request.actor_snapshot_scope.track_ids.append("7")
    request.actor_snapshot_scope.required_track_ids.append("7")
    hidden_barrier = render_points("owned-candidates-v1")
    assert hidden_barrier.shape != baseline_barrier.shape or not np.allclose(
        hidden_barrier, baseline_barrier, rtol=1e-5, atol=1e-5
    )
    _listed_pose(request, "7", (5.0, -1.7, 1.0))
    np.testing.assert_allclose(render_points("owned-candidates-v1"), baseline_barrier, rtol=1e-5, atol=1e-5)
    request.ClearField("dynamic_objects")
    request.ClearField("actor_snapshot_scope")
    request.ClearField("actor_snapshot_present")
    np.testing.assert_allclose(render_points(""), baseline_barrier, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_snapshot_camera_batch_matches_each_sequential_render(fourier_fold_artifact: Artifact) -> None:
    backend, request = _backend_and_request(fourier_fold_artifact)
    actor_pose = tquat_to_grpc_pose(torch.tensor([5.0, 0.125, 0.0, 0.0, 0.0, 0.0, 1.0]))

    for mode in ("full_empty", "empty_scope", "empty_scope_pose", "legacy", "scoped_pose"):
        requests = [CameraRenderRequest.FromString(request.SerializeToString()) for _ in range(2)]
        for item in requests:
            if mode != "legacy":
                item.actor_snapshot_present = True
            if mode in ("empty_scope", "empty_scope_pose", "scoped_pose"):
                item.actor_snapshot_scope.SetInParent()
            if mode in ("empty_scope_pose", "legacy", "scoped_pose"):
                actor = item.dynamic_objects.add(track_id="car")
                actor.pose_pair.start_pose.CopyFrom(actor_pose)
                actor.pose_pair.end_pose.CopyFrom(actor_pose)
            if mode == "scoped_pose":
                item.actor_snapshot_scope.track_ids.append("car")
                item.actor_snapshot_scope.required_track_ids.append("car")

        expected = [backend.render_camera_request(item, enable_editing_actors=True) for item in requests]
        frames, dispatch, receipts = backend.render_camera_batch_shared_scene(requests, enable_editing_actors=True)
        assert dispatch == _CameraBatchDispatch.NATIVE_BATCHED_RAYS
        assert frames is not None and len(frames) == len(expected)
        assert receipts == [result[3] for result in expected]
        for frame, (reference, _, _, _) in zip(frames, expected):
            torch.testing.assert_close(frame.color_image, reference.color_image)

    legacy = CameraRenderRequest.FromString(request.SerializeToString())
    actor = legacy.dynamic_objects.add(track_id="car")
    actor.pose_pair.start_pose.CopyFrom(actor_pose)
    actor.pose_pair.end_pose.CopyFrom(actor_pose)
    full = CameraRenderRequest.FromString(legacy.SerializeToString())
    full.actor_snapshot_present = True
    frames, dispatch, receipts = backend.render_camera_batch_shared_scene([legacy, full], enable_editing_actors=True)
    assert frames is None
    assert dispatch == _CameraBatchDispatch.SEQUENTIAL_ACTOR_OVERRIDES_MISMATCH
    assert receipts == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_repeated_camera_render_reuses_image_points_and_pixel_coordinates(ppisp_artifact: Artifact) -> None:
    backend, request = _backend_and_request(ppisp_artifact)
    with mock.patch.object(
        RectSubsampled, "pixel_coordinates", autospec=True, side_effect=RectSubsampled.pixel_coordinates
    ) as cold_pixel_coordinates:
        first = _color(backend, request)
    assert cold_pixel_coordinates.call_count == 1
    with (
        mock.patch("nurec.grpc.serve.generate_image_points", wraps=serve.generate_image_points) as serve_points,
        mock.patch("nurec.render.render.generate_image_points", wraps=render.generate_image_points) as render_points,
        mock.patch.object(
            RectSubsampled, "pixel_coordinates", autospec=True, side_effect=RectSubsampled.pixel_coordinates
        ) as pixel_coordinates,
    ):
        repeated = [_color(backend, request) for _ in range(2)]
    assert serve_points.call_count == 0
    assert render_points.call_count == 0
    assert pixel_coordinates.call_count == 0
    fresh_backend, _ = _backend_and_request(ppisp_artifact)
    fresh = _color(fresh_backend, request)
    for image in repeated:
        torch.testing.assert_close(image, first, rtol=0, atol=0)
    torch.testing.assert_close(fresh, first, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_folded_fourier_render_issues_no_host_sync_and_matches_scalar_theta(fourier_fold_artifact: Artifact) -> None:
    backend, request = _backend_and_request(fourier_fold_artifact)
    _color(backend, request)
    torch.cuda.synchronize()
    rasterization = gaussian_renderers.gsplat.rasterization
    thetas: list[torch.Tensor] = []

    def tensor_theta(*args, **kwargs):
        thetas.append(kwargs["fourier_theta"])
        return rasterization(*args, **kwargs)

    def scalar_theta(*args, **kwargs):
        return rasterization(*args, **{**kwargs, "fourier_theta": kwargs["fourier_theta"].item()})

    images = []
    for start_us in (250_000, 600_000):
        phase = CameraRenderRequest()
        phase.CopyFrom(request)
        phase.frame_start_us, phase.frame_end_us = start_us, start_us + 10_000
        with mock.patch.object(gaussian_renderers.gsplat, "rasterization", side_effect=tensor_theta):
            _assert_renders_without_host_sync(backend, phase)
            image = _color(backend, phase)
        with mock.patch.object(gaussian_renderers.gsplat, "rasterization", side_effect=scalar_theta):
            torch.testing.assert_close(_color(backend, phase), image, rtol=0, atol=0)
        images.append(image)
    values = [theta.item() for theta in thetas]
    assert len(values) == 4 and values[0] == values[1] != values[2] == values[3] and 0.0 not in values
    assert not torch.equal(images[0], images[1])


class _BlendSpy:
    """Record what each ``gsplat.rasterization`` call blended.

    gsplat blends colours, extra signals and distance as one tensor, whose width selects the
    rasterization kernel instance, and returns the extra signals apart from the colours.
    """

    def __init__(self) -> None:
        self._rasterization = gaussian_renderers.gsplat.rasterization
        self.channels: list[int] = []
        self.folded: list[bool] = []

    def __call__(self, *args, **kwargs):
        colors, alphas, meta = self._rasterization(*args, **kwargs)
        extra_signals = meta.get("render_extra_signals")
        self.channels.append(colors.shape[-1] + (0 if extra_signals is None else extra_signals.shape[-1]))
        self.folded.append("fourier_theta" in kwargs)
        return colors, alphas, meta


def _render_products(
    backend: Backend, request: CameraRenderRequest, *products: CameraRenderProduct
) -> tuple[CameraFrame, _BlendSpy]:
    product_request = CameraRenderRequest()
    product_request.CopyFrom(request)
    product_request.render_products.extend(products)
    spy = _BlendSpy()
    with mock.patch.object(gaussian_renderers.gsplat, "rasterization", side_effect=spy):
        frame = backend.render_camera_request(product_request)[0]
    return frame, spy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_camera_request_blends_only_the_products_it_asks_for(semantic_artifact: Artifact) -> None:
    color = CameraRenderProduct.CAMERA_RENDER_PRODUCT_COLOR
    distance = CameraRenderProduct.CAMERA_RENDER_PRODUCT_DISTANCE_COLORIZED
    semantics = CameraRenderProduct.CAMERA_RENDER_PRODUCT_SEMANTICS_COLORIZED
    backend, request = _backend_and_request(semantic_artifact)
    model = backend.renderable_model._model
    assert isinstance(model, GaussiansComposite)
    # The one loaded backend can serve every product of the scene.
    camera_gates = model.config.renderer.outputs.camera
    assert camera_gates.enable_distance and camera_gates.enable_sensor_features

    _render_products(backend, request)  # the cold frame fills the static-layer cache
    color_only, spy = _render_products(backend, request)  # no products listed means colour
    assert spy.channels == [3] and spy.folded == [True]
    assert color_only.color_image is not None and color_only.color_image.count_nonzero() > 0
    assert color_only.distance_image is None and color_only.semantic_image is None

    with_distance, spy = _render_products(backend, request, color, distance)
    assert spy.channels == [4] and spy.folded == [True]
    assert with_distance.distance_image is not None and with_distance.distance_image.max() > 0

    everything, spy = _render_products(backend, request, color, distance, semantics)
    # Extra signals keep the dense collect: gsplat's band-0 fold does not carry them.
    assert spy.channels == [24] and spy.folded == [False]
    assert everything.distance_image is not None and everything.semantic_image is not None
    assert everything.semantic_image.unique().numel() > 1
    torch.testing.assert_close(everything.distance_image, with_distance.distance_image)

    # A semantic frame renders every gated output (see GSplatRenderer._output_gates); only what
    # was asked for comes back.
    semantics_only, spy = _render_products(backend, request, semantics)
    assert spy.channels == [24]
    assert semantics_only.color_image is None and semantics_only.distance_image is None
    assert semantics_only.semantic_image is not None
    assert torch.equal(semantics_only.semantic_image, everything.semantic_image)

    # Asking for more on one frame leaves no trace on the next, and never changes the colours.
    again, spy = _render_products(backend, request, color)
    assert spy.channels == [3] and spy.folded == [True]
    torch.testing.assert_close(again.color_image, color_only.color_image, rtol=0, atol=0)
    torch.testing.assert_close(with_distance.color_image, color_only.color_image)
    torch.testing.assert_close(everything.color_image, color_only.color_image)

    spy = _BlendSpy()
    with mock.patch.object(gaussian_renderers.gsplat, "rasterization", side_effect=spy):
        frames, dispatch, _ = backend.render_camera_batch_shared_scene([request, request])
    assert dispatch == _CameraBatchDispatch.NATIVE_BATCHED_RAYS and frames is not None
    assert spy.channels == [3]
    torch.testing.assert_close(frames[0].color_image, color_only.color_image)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_cuda_ipc_and_rdma_frames_blend_color_only(semantic_artifact: Artifact) -> None:
    """Buffer delivery carries colour alone, so every RPC that uses it renders 3 channels.

    The native CUDA IPC and RDMA managers are mocks: the render is real, the delivery is not.
    """
    backend, request = _backend_and_request(semantic_artifact)
    service = SensorSimService(None, artifacts_glob=None, ray_chunk_size=1)
    ipc, rdma = mock.MagicMock(), mock.MagicMock()
    ipc.layout.return_value = (request.resolution_w, request.resolution_h, False)
    ipc.reserve_batch.return_value = [0, 1]
    ipc.write_render_hwc_f32.return_value = 0
    rdma.rdma_write_render_hwc_f32.return_value = 3 * request.resolution_h * request.resolution_w
    rdma.cuda_device = service._ipc_device_index = torch.cuda.current_device()
    service._get_ipc_mgr = mock.MagicMock(return_value=ipc)  # type: ignore[method-assign]
    service._get_rdma_mgr = mock.MagicMock(return_value=rdma)  # type: ignore[method-assign]

    fields: dict[str, Any] = {
        "scene_id": request.scene_id,
        "camera_intrinsics": request.camera_intrinsics,
        "sensor_pose": request.sensor_pose,
        "resolution_h": request.resolution_h,
        "resolution_w": request.resolution_w,
        "frame_start_us": request.frame_start_us,
        "frame_end_us": request.frame_end_us,
        "image_format": ImageFormat.RGB_UINT8_PLANAR,
    }
    over_ipc = {**fields, "use_cuda_ipc": True, "ipc_session_id": "session"}
    over_rdma = {**fields, "use_rdma": True, "rdma_session_id": "session", "rdma_buffer_id": 0}

    def camera_batch(prefer_camera_batching: bool) -> BatchCameraRenderRequest:
        items = [
            BatchCameraRenderRequestItem(camera_name=name, request=CameraRenderRequest(**over_ipc))
            for name in ("left", "right")
        ]
        return BatchCameraRenderRequest(items=items, prefer_camera_batching=prefer_camera_batching)

    context = mock.MagicMock()
    # Each RPC with the channel width of every rasterization it is expected to run.
    renders = {
        "render_camera over CUDA IPC": (lambda: service.render_camera(CameraRenderRequest(**over_ipc), context), [3]),
        "render_camera over RDMA": (lambda: service.render_camera(CameraRenderRequest(**over_rdma), context), [3]),
        "render_rgb over CUDA IPC": (lambda: service.render_rgb(RGBRenderRequest(**over_ipc), context), [3]),
        "render_rgb over RDMA": (lambda: service.render_rgb(RGBRenderRequest(**over_rdma), context), [3]),
        "shared-scene camera batch over CUDA IPC": (
            lambda: service.batch_render_camera(camera_batch(prefer_camera_batching=True), context),
            [3],
        ),
        "sequential camera batch over CUDA IPC": (
            lambda: service.batch_render_camera(camera_batch(prefer_camera_batching=False), context),
            [3, 3],
        ),
    }
    with mock.patch.object(service, "get_backend", return_value=contextlib.nullcontext(backend)):
        for name, (render, channels) in renders.items():
            spy = _BlendSpy()
            with mock.patch.object(gaussian_renderers.gsplat, "rasterization", side_effect=spy):
                render()
            assert spy.channels == channels, name
    context.abort.assert_not_called()
    # Every frame reached its transport: two single IPC frames, two RDMA frames, two IPC batches.
    assert ipc.write_render_hwc_f32.call_count == 2
    assert rdma.rdma_write_render_hwc_f32.call_count == 2
    assert [[buffer[0] for buffer in call.args[1]] for call in ipc.write_reserved_buffers.call_args_list] == [
        [0, 1],
        [0, 1],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_camera_render_cache_follows_resolution_and_stream(ppisp_artifact: Artifact) -> None:
    backend, request = _backend_and_request(ppisp_artifact)
    small = CameraRenderRequest()
    small.CopyFrom(request)
    small.resolution_h = small.resolution_w = 8
    side = torch.cuda.Stream()

    def on_side(target: Backend, req: CameraRenderRequest) -> torch.Tensor:
        with torch.cuda.stream(side):
            image = _color(target, req)
        side.synchronize()
        return image

    for render_fn, req in ((_color, request), (_color, small), (on_side, request), (_color, request)):
        expected = render_fn(_backend_and_request(ppisp_artifact)[0], req)
        torch.testing.assert_close(render_fn(backend, req), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rendering required")
def test_prepared_backend_matches_synchronous_camera_and_lidar(dynamic_artifact: Artifact) -> None:
    artifact = dynamic_artifact
    key = BackendCacheKey(SceneCacheKey(scene_id="scene"), artifact.sha256_footprint)
    prepared = PreparedBackend.from_artifact(artifact, Backend.RendererType.DEFAULT, 1, backend_cache_key=key)
    assert prepared.renderable_model.device.type == "cpu"
    assert isinstance(prepared.renderable_model._model, GaussiansComposite)
    assert prepared.renderable_model._model.cuboid_track_devices() == {torch.device("cpu")}
    activated = prepared.activate()
    synchronous = Backend.from_artifact(artifact, Backend.RendererType.DEFAULT, 1, backend_cache_key=key)
    rig = RigTrajectories.from_dict(artifact.rig_trajectories)
    camera = rig.camera_calibrations["camera"].camera_model_parameters
    lidar = rig.lidar_calibrations["lidar"].lidar_model_parameters
    assert lidar is not None
    camera_pose = torch.tensor([0.0, 0.0, 0.0, 0.0, 2**-0.5, 0.0, 2**-0.5])
    lidar_pose = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    reference_images: list[torch.Tensor] = []
    for timestamp in (250_000, 750_000):
        camera_rays = RayBundle.build(
            camera, PoseRange(camera_pose, camera_pose, timestamp, timestamp), activated.world_to_nurec
        )
        lidar_rays = LidarRayBundle.build(
            LidarModelBundle.load_from_config(lidar.to_dict()),
            PoseRange(lidar_pose, lidar_pose, timestamp, timestamp + 100_000),
            activated.world_to_nurec,
        )
        images = [
            backend.renderable_model.render_camera_frame_from_ray_bundle(
                camera_rays, CameraRenderOptions(color_image=True, opacity_image=True)
            )
            for backend in (activated, synchronous)
        ]
        actual, expected = images
        assert actual.color_image is not None and expected.color_image is not None
        assert actual.opacity_image is not None and expected.opacity_image is not None
        assert actual.color_image.count_nonzero() > 0
        assert actual.opacity_image.max() > 0.1
        torch.testing.assert_close(actual.color_image, expected.color_image)
        torch.testing.assert_close(actual.opacity_image, expected.opacity_image)
        reference_images.append(expected.color_image)
        scans = [
            backend.renderable_model.render_lidar_frame_from_ray_bundle(
                lidar_rays, opacity_threshold=0.01, enable_distance_filter=False
            )
            for backend in (activated, synchronous)
        ]
        assert scans[0].point_positions.numel() > 0
        torch.testing.assert_close(scans[0].point_positions, scans[1].point_positions)
    assert not torch.equal(*reference_images)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA model required")
def test_eager_eviction_releases_real_model_before_activation(dynamic_artifact: Artifact) -> None:
    key = BackendCacheKey(SceneCacheKey(scene_id="scene"), dynamic_artifact.sha256_footprint)
    backend = Backend.from_artifact(dynamic_artifact, Backend.RendererType.DEFAULT, 1, backend_cache_key=key)
    assert isinstance(backend.renderable_model._model, GaussiansComposite)
    parameter = weakref.ref(backend.renderable_model._model.gaussians_nodes["dynamic_rigids"].positions)
    cache = BackendCache(maxsize=1)
    cache.put(key.key_hash, backend)
    cache.checkin(backend)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del backend
        reservation = cache.reserve("replacement", scene_id="scene")
        assert cache.evict_reserved_spare(reservation)
        assert parameter() is None
        cache.release_reservation(reservation)
    finally:
        if was_enabled:
            gc.enable()
