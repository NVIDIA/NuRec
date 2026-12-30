# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import os
import unittest

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from omegaconf import OmegaConf

import nurec.render.render as render_module

from nurec.datasets.track_split import TrackSplitChild, TrackSplitMetadata, TrackSplitResolver
from nurec.datasets.tracks import CuboidTracks, TrackFlags
from nurec.models.gaussians.renderers import RequestedOutputs
from nurec.render.actors import ActorsSnapshot
from nurec.render.render import (
    CameraFrame,
    CameraFrameRequest,
    CameraRenderOptions,
    CpuPreparationUnsupportedError,
    LidarRayBundle,
    RayBundle,
    RenderableModel,
)
from nurec.utils.batch import FrameMeta, RenderingData
from nurec.utils.types import ExtraSignal, FrameConversion, GaussiansCompositeReturn, GaussiansRenderReturn


class _ModelOwnedActorFixture(torch.nn.Module):
    """Actor registry can contain objects excluded from training datasource tracks."""

    def __init__(self, actors: CuboidTracks):
        super().__init__()
        self.positions = torch.nn.Parameter(torch.empty((0, 3), device=actors.device))
        self.cuboid_tracks = CuboidTracks.Factory.empty(device=actors.device)
        self.actors = actors

    def get_updated_cuboid_tracks(self) -> CuboidTracks:
        return self.actors

    def get_actor_edit_cuboid_tracks(self, *, include_static: bool = False) -> CuboidTracks:
        return self.actors


def _clone_test_source():
    return CuboidTracks.Factory.from_numpy(
        tracks_id=["7"],
        tracks_poses=[np.stack([np.eye(4, dtype=np.float32)] * 2)],
        tracks_timestamps_us=[np.array([100, 1000], dtype=np.int64)],
        tracks_label_class=["cone"],
        tracks_flags=[TrackFlags.CONTROLLABLE],
        cuboids_dims=[np.array([0.4, 0.4, 0.8], dtype=np.float32)],
        device=torch.device("cpu"),
    )


def test_construction_clone_preserves_class_size_and_source_without_crf_inverse():
    source = _clone_test_source()
    requested = CuboidTracks.Ops.clone(source)
    requested.tracks_data.tracks_id = ["cone-copy-1"]
    requested.tracks_data.tracks_flags |= TrackFlags.DYNAMIC
    model = _ModelOwnedActorFixture(source).eval()
    model.insert_asset = Mock(return_value=True)
    renderable = RenderableModel(cast(Any, model))
    asset = object()
    with (
        patch("nurec.render.render.GaussiansComposite", _ModelOwnedActorFixture),
        patch.object(renderable, "get_construction_actor_asset", return_value=(asset, source)),
        patch.object(renderable, "insert_asset", side_effect=AssertionError("Do not apply external-asset CRF")),
    ):
        assert renderable.clone_construction_actor("7", requested)
    inserted_asset, inserted_tracks, offset = model.insert_asset.call_args.args
    assert inserted_asset is asset
    assert inserted_tracks.tracks_id == ["cone-copy-1"]
    assert inserted_tracks.tracks_label_class == ["cone"]
    assert inserted_tracks.tracks_flags.tolist() == [TrackFlags.CONTROLLABLE.value]
    assert requested.get_mask_flags_all(TrackFlags.DYNAMIC).all()
    torch.testing.assert_close(offset, torch.zeros(3))
    torch.testing.assert_close(inserted_tracks.cuboids_dims, source.cuboids_dims)
    assert source.tracks_id == ["7"]
    assert model.insert_asset.call_args.kwargs == {}


@pytest.mark.parametrize("invalid", ["duplicate", "alias", "empty", "label", "size", "training"])
def test_construction_clone_rejects_invalid_request_before_insertion(invalid):
    source = _clone_test_source()
    requested = CuboidTracks.Ops.clone(source)
    requested.tracks_data.tracks_id = ["copy"]
    if invalid in ("duplicate", "alias", "empty"):
        requested.tracks_data.tracks_id = [{"duplicate": "7", "alias": "0007@detector", "empty": ""}[invalid]]
    elif invalid == "label":
        requested.tracks_data.tracks_label_class = ["automobile"]
    elif invalid == "size":
        requested.cuboids_dims.mul_(2)
    model = _ModelOwnedActorFixture(source)
    model.train(invalid == "training")
    model.insert_asset = Mock()
    renderable = RenderableModel(cast(Any, model))
    with (
        patch("nurec.render.render.GaussiansComposite", _ModelOwnedActorFixture),
        patch.object(renderable, "get_construction_actor_asset", return_value=(object(), source)),
        pytest.raises(ValueError),
    ):
        renderable.clone_construction_actor("7", requested)
    model.insert_asset.assert_not_called()


def test_empty_actor_snapshot_preserves_original_scene():
    model = _ModelOwnedActorFixture(CuboidTracks.Factory.empty(device=torch.device("cpu")))
    renderable = RenderableModel(model, _world_to_nurec=FrameConversion(matrix=np.eye(4, dtype=np.float32)))
    with (
        patch("nurec.render.render.CompositeModel", _ModelOwnedActorFixture),
        patch.object(renderable, "_resolve_actors_snapshot_to_internal_tracks") as resolve,
    ):
        edited = renderable._edit_actors(ActorsSnapshot.empty(), 100, 200)
    assert edited is None
    resolve.assert_not_called()


@pytest.mark.parametrize("sensor", ["camera", "lidar"])
@pytest.mark.parametrize("snapshot", [None, ActorsSnapshot.empty()], ids=["no-snapshot", "empty-snapshot"])
def test_empty_actor_snapshot_uses_original_camera_and_lidar_render_path(sensor, snapshot):
    model = _ModelOwnedActorFixture(CuboidTracks.Factory.empty(device=torch.device("cpu")))
    renderable = RenderableModel(model, _world_to_nurec=FrameConversion(matrix=np.eye(4, dtype=np.float32)))
    rendered = GaussiansRenderReturn(opacity=torch.ones(1), distance=torch.ones(1))
    timestamps = torch.tensor([[100, 200]], dtype=torch.int64)
    rendering_data = RenderingData(
        rays=torch.tensor([[[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]]]),
        sensor_model_parameters=[None],
        poses_tquat_startend=torch.zeros(1, 2, 7),
        timestamps_startend_us=timestamps,
        timestamps_startend_us_cpu=timestamps,
    )
    frame_meta = FrameMeta(unique_sensor_idx=0, unique_frame_idx=-1, training_frame_idx=-1)
    ray_bundle = (
        RayBundle(rendering_data=rendering_data, frame_meta=frame_meta)
        if sensor == "camera"
        else LidarRayBundle(
            rendering_data=rendering_data,
            frame_meta=frame_meta,
            T_nurec_sensor_end=torch.eye(4),
            model_elements=torch.empty(0, dtype=torch.int64),
        )
    )
    with (
        patch("nurec.render.render.CompositeModel", _ModelOwnedActorFixture),
        patch("nurec.render.render.GaussiansComposite", _ModelOwnedActorFixture),
        patch.object(
            model, "forward", return_value=GaussiansCompositeReturn(rendered_cam=rendered, rendered_lidar=rendered)
        ) as forward,
    ):
        if sensor == "camera":
            result = renderable._render_volume_from_ray_bundle(cast(Any, ray_bundle), actors_snapshot=snapshot)
            assert result is rendered
        else:
            lidar_result = renderable.render_lidar_frame_from_ray_bundle(
                cast(LidarRayBundle, ray_bundle), actors_snapshot=snapshot, enable_distance_filter=False
            )
            torch.testing.assert_close(lidar_result.point_positions, torch.tensor([[1.0, 0.0, 0.0]]))
    forward.assert_called_once()
    assert forward.call_args.kwargs["edited_cuboid_tracks"] is None


def test_nonempty_snapshot_resolving_to_no_active_tracks_preserves_legacy_fallback():
    model = _ModelOwnedActorFixture(CuboidTracks.Factory.empty(device=torch.device("cpu")))
    renderable = RenderableModel(model, _world_to_nurec=FrameConversion(matrix=np.eye(4, dtype=np.float32)))
    snapshot = ActorsSnapshot(
        actor_ids=["inactive_parent"],
        actor_poses=torch.tensor([[[0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]]], dtype=torch.float32),
    )
    with (
        patch("nurec.render.render.CompositeModel", _ModelOwnedActorFixture),
        patch.object(renderable, "_resolve_actors_snapshot_to_internal_tracks", return_value=ActorsSnapshot.empty()),
    ):
        edited = renderable._edit_actors(snapshot, 100, 200)
    assert edited is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cuboid track subsetting requires CUDA packed ops")
@pytest.mark.parametrize("metadata_registry", [False, True], ids=["generic-composite", "gaussians-composite"])
def test_model_only_barrier_actors_resolve_in_snapshot_order_and_world_frame(metadata_registry):
    actors = CuboidTracks.Factory.from_numpy(
        tracks_id=["46", "81"],
        tracks_poses=[np.stack([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)]) for _ in range(2)],
        tracks_timestamps_us=[np.array([100, 1000], dtype=np.int64) for _ in range(2)],
        tracks_label_class=["cone", "pole"],
        tracks_flags=[TrackFlags.CONTROLLABLE, TrackFlags.CONTROLLABLE],
        cuboids_dims=[np.array([0.4, 0.4, 0.8]), np.array([0.2, 0.2, 1.5])],
    )
    model = _ModelOwnedActorFixture(actors)
    transform = np.eye(4, dtype=np.float32)
    transform[0, 3] = -10
    renderable = RenderableModel(model, _world_to_nurec=FrameConversion(matrix=transform))
    snapshot = ActorsSnapshot(
        actor_ids=["81", "46"],
        actor_poses=torch.tensor(
            [[[12, 0, 0, 0, 0, 0, 1], [13, 0, 0, 0, 0, 0, 1]], [[11, 0, 0, 0, 0, 0, 1], [11, 0, 0, 0, 0, 0, 1]]],
            dtype=torch.float32,
        ),
    )
    with (
        patch("nurec.render.render.CompositeModel", _ModelOwnedActorFixture),
        patch("nurec.render.render.GaussiansComposite", _ModelOwnedActorFixture)
        if metadata_registry
        else nullcontext(),
        patch.object(model, "get_actor_edit_cuboid_tracks", wraps=model.get_actor_edit_cuboid_tracks) as metadata,
        patch.object(model, "get_updated_cuboid_tracks", wraps=model.get_updated_cuboid_tracks) as calibrated,
    ):
        edited = renderable._edit_actors(snapshot, 200, 300)
        assert metadata.call_count == int(metadata_registry)
        assert calibrated.call_count == int(not metadata_registry)
        advertised = renderable.get_actor_tracks()
        assert calibrated.call_count == int(not metadata_registry) + 1
    assert model.cuboid_tracks.n_tracks == 0
    assert edited is not None
    assert edited.tracks_id == ["81", "46"]
    assert edited.tracks_label_class == ["pole", "cone"]
    torch.testing.assert_close(edited.tracks_poses.vec()[:, 0], torch.tensor([2.0, 3.0, 1.0, 1.0], device="cuda"))
    assert edited.tracks_timestamps_us.tolist() == [200, 300, 200, 300]
    assert advertised.known_track_ids() == ["46", "81"]


class TestCameraBatchRequests(unittest.TestCase):
    def test_frame_metadata_preserves_each_views_shutter_policy(self):
        """Select motion timing from the resolved calibration for each requested view."""
        from ncore.data import ShutterType
        from nurec.render.render_batch import _camera_batch_frame_specs

        requests = [
            CameraFrameRequest(
                cast(Any, object()),
                cast(Any, SimpleNamespace(start_timestamp_us=100, end_timestamp_us=500)),
                (16, 8),
            )
            for _ in range(2)
        ]
        inputs = SimpleNamespace(
            requests=requests,
            intrinsics=[
                SimpleNamespace(resolution=(16, 8), shutter_type=shutter)
                for shutter in (ShutterType.GLOBAL, ShutterType.ROLLING_TOP_TO_BOTTOM)
            ],
        )
        specs = _camera_batch_frame_specs(inputs)
        self.assertEqual([spec.global_shutter for spec in specs], [True, False])
        self.assertEqual([(spec.start_us, spec.end_us) for spec in specs], [(100, 500), (100, 500)])

    def test_single_request_uses_batch_preparation_and_resets_batch_metrics(self):
        """An explicit one-view batch uses batch orchestration, while an empty call clears metrics."""
        import nurec.render.render_batch as module

        renderable = RenderableModel(cast(Any, object()))
        renderable._last_camera_batch_sizes = (6,)
        request = CameraFrameRequest(
            camera_intrinsics=cast(Any, object()),
            camera_to_world=cast(Any, object()),
            resolution=(16, 8),
            unique_sensor_idx=7,
            unique_frame_idx=29,
            training_frame_idx=19,
            frame_start_us=111,
            frame_end_us=121,
        )
        options = CameraRenderOptions()
        expected = CameraFrame(color_image=torch.zeros(8, 16, 3))
        with (
            patch.object(module, "_require_camera_batch_model"),
            patch.object(module, "_camera_batch_render_options", return_value=options),
            patch.object(module, "_prepare_camera_ray_bundles", return_value=["bundle"]) as prepare,
            patch.object(module, "_camera_batch_actor_edits", return_value=[None]),
            patch.object(module, "_render_camera_ray_bundles", return_value=[expected]) as render,
            patch.object(renderable, "render_camera_frame", side_effect=AssertionError("scalar fallback")),
        ):
            actual = renderable.render_camera_frames([request], options)
        self.assertEqual(actual, [expected])
        prepare.assert_called_once_with(renderable, [request])
        render.assert_called_once_with(renderable, ["bundle"], [None], options, actor_scope_track_ids=[None])
        self.assertEqual(renderable.render_camera_frames([]), [])
        self.assertEqual(renderable.last_camera_batch_sizes, [])

    def test_single_render_does_not_consult_static_camera_cache(self):
        """The scalar API converts intrinsics and uses uncached scalar ray construction."""
        import nurec.render.render as module

        renderable = RenderableModel(cast(Any, object()))
        renderable._world_to_nurec = cast(Any, object())
        intrinsics, normalized, pose, bundle = (object() for _ in range(4))
        with (
            patch.object(renderable._static_camera_inputs, "normalize", side_effect=AssertionError("cache used")),
            patch.object(module, "transform_intrinsics_to_resolution", return_value=normalized) as convert,
            patch.object(RayBundle, "build", return_value=bundle) as build,
            patch.object(renderable, "render_camera_frame_from_ray_bundle", return_value="frame"),
        ):
            self.assertEqual(renderable.render_camera_frame(intrinsics, pose, (16, 8)), "frame")
        convert.assert_called_once_with(intrinsics, (16, 8))
        build.assert_called_once_with(normalized, pose, renderable._world_to_nurec, None, None, None)

    def test_multi_view_calls_prepare_again_before_ray_generation(self):
        """Each render prepares fresh frame inputs and metadata before building rays."""
        import nurec.render.render_batch as module
        import nurec.render.render_batch_rays as ray_module

        class FakeGaussian:
            def parameters(self):
                """Provide a device reference for the renderable wrapper."""
                yield torch.zeros(1)

        renderable = RenderableModel(cast(Any, FakeGaussian()))
        renderable._world_to_nurec = cast(Any, object())
        requests = [CameraFrameRequest(cast(Any, object()), cast(Any, object()), (16, 8)) for _ in range(6)]
        inputs = [object(), object()]
        events = []

        def prepare(selected, conversion, device, cache):
            """Record fresh per-call preparation without executing GPU kernels."""
            self.assertEqual(selected, requests)
            events.append("prepare")
            return inputs[events.count("prepare") - 1]

        def attach(model, current):
            """Verify metadata is attached to this invocation's inputs."""
            self.assertIs(current, inputs[events.count("prepare") - 1])
            events.append("metadata")
            return current

        def build(bundle_type, current):
            """Stop at ray generation after checking preparation order."""
            self.assertIs(current, inputs[events.count("prepare") - 1])
            events.append("rays")
            raise RuntimeError("stop after rays")

        with (
            patch.object(module, "GaussiansComposite", FakeGaussian),
            patch.object(ray_module, "_prepare_camera_inputs", side_effect=prepare) as preparation,
            patch.object(module, "_attach_camera_batch_metadata", side_effect=attach),
            patch.object(ray_module, "_build_ray_bundles", side_effect=build),
        ):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "stop after rays"):
                    renderable.render_camera_frames(requests)
        self.assertEqual(preparation.call_count, 2)
        self.assertEqual(events, ["prepare", "metadata", "rays"] * 2)

    def test_batch_requires_gaussian_model_before_building_rays(self):
        """Verify batch requires gaussian model before building rays."""
        renderable = RenderableModel(cast(Any, object()))
        request = CameraFrameRequest(cast(Any, object()), cast(Any, object()), (16, 8))
        with self.assertRaisesRegex(ValueError, "Gaussian model"):
            renderable.render_camera_frames([request, request])


class _CameraBatchRayFixture:
    """Exercise public preparation/rendering, stopping only at the Gaussian rendering boundary."""

    class Model(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
            self.reference = torch.nn.Parameter(torch.empty(0, device=device))

    def __init__(self, conversion, device):
        self.renderable = RenderableModel(self.Model(device), _world_to_nurec=conversion)

    def render(self, requests):
        """Capture the real ray bundles after public validation, preparation and metadata assembly."""
        import nurec.render.render_batch as module

        def capture_ray_bundles(model, bundles, edits, options, *, actor_scope_track_ids):
            """Capture real rays while checking each unedited view retains an empty actor override."""
            assert actor_scope_track_ids == [None] * len(bundles)
            return bundles

        with (
            patch.object(module, "GaussiansComposite", self.Model),
            patch.object(module, "_render_camera_ray_bundles", side_effect=capture_ray_bundles),
        ):
            return cast(list[RayBundle], self.renderable.render_camera_frames(requests))


class TestStaticCameraCalibrationCache(unittest.TestCase):
    def test_calibration_values_and_resolution_invalidate_cache(self):
        """Verify calibration values and resolution invalidate cache."""
        import copy

        import numpy as np

        import nurec.render.render_camera_calibration as calibration_module

        cache = calibration_module._StaticCameraInputCache()
        calibration = SimpleNamespace(resolution=np.array([32, 20]), focal=np.array([18.0, 19.0]))
        with patch.object(
            calibration_module, "transform_intrinsics_to_resolution", side_effect=lambda p, r: copy.deepcopy(p)
        ) as convert:
            first = cache.normalize(calibration, (32, 20))
            self.assertIs(first, cache.normalize(copy.deepcopy(calibration), (32, 20)))
            self.assertIsNot(first, cache.normalize(calibration, (64, 40)))
            calibration.focal[0] += 1
            self.assertIsNot(first, cache.normalize(calibration, (32, 20)))
        self.assertEqual(convert.call_count, 3)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_prepared_camera_snapshot_skips_serialization_and_keeps_frame_data_fresh(self):
        """Prepared handles freeze calibration while every call regenerates current poses, times and rays."""
        import copy

        import numpy as np

        import nurec.render.render_camera_calibration as calibration_module

        from nurec.utils.types import FrameConversion

        request = TestCameraBatchRayBundles().requests(sizes=((32, 20),))[0]
        conversion = FrameConversion.from_origin_scale_axis(np.zeros(3), 1.0, [0, 1, 2])
        fixture = _CameraBatchRayFixture(conversion, torch.device("cuda"))
        (prepared,) = fixture.renderable.prepare_camera_inputs([(request.camera_intrinsics, request.resolution)])
        request.prepared_camera = prepared
        # The prepared handle owns a snapshot, so source edits cannot silently alter its GPU camera table.
        original = copy.deepcopy(prepared.intrinsics)
        request.camera_intrinsics.resolution[0] += 2
        with patch.object(calibration_module, "_calibration_key", side_effect=AssertionError("Repeated serialization")):
            for step in range(2):
                request.camera_to_world.start_timestamp_us += 100
                request.camera_to_world.end_timestamp_us += 100
                request.camera_to_world.start_pose_tquat_sensor_world[0] += 0.1
                actual = fixture.render([request])[0]
                reference = RayBundle.build(original, request.camera_to_world, conversion)
                torch.testing.assert_close(actual.rendering_data.rays, reference.rendering_data.rays, rtol=0, atol=0)
                assert torch.equal(
                    actual.rendering_data.rays_timestamps_us, reference.rendering_data.rays_timestamps_us
                )
        request.resolution = (64, 40)
        with pytest.raises(ValueError, match="resolution changed"):
            fixture.render([request])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_static_cache_reuses_calibration_but_refreshes_frame_poses_and_timestamps(self):
        """Retain fixed camera tables while every build packs the current frame poses and times."""
        import copy

        import numpy as np

        import nurec.render.render_camera_calibration as calibration_module

        from nurec.utils.types import FrameConversion

        requests = TestCameraBatchRayBundles().requests(sizes=((32, 20),) * 6)
        for r in requests:
            r.camera_intrinsics = requests[0].camera_intrinsics
        conversion = FrameConversion.from_origin_scale_axis(np.array([0.2, 0.3, -0.1]), 0.7, [1, 2, 0])
        fixture = _CameraBatchRayFixture(conversion, torch.device("cuda"))
        cache = fixture.renderable._static_camera_inputs
        calibration = requests[0].camera_intrinsics
        with patch.object(
            calibration_module, "prepare_camera_models", wraps=calibration_module.prepare_camera_models
        ) as pack:
            normalized = cache.normalize(calibration, (32, 20))
            single_pool, _ = cache.models([normalized], torch.device("cuda"))
            repeated_pool, _ = cache.models([normalized] * 6, torch.device("cuda"))
            self.assertIs(single_pool, repeated_pool)
            for step in range(2):
                current = copy.deepcopy(requests)
                for r in current:
                    r.camera_to_world.start_timestamp_us += step * 100_000
                    r.camera_to_world.end_timestamp_us += step * 100_000
                    r.camera_to_world.start_pose_tquat_sensor_world[0] += step * 2
                    r.camera_to_world.end_pose_tquat_sensor_world[0] += step * 2
                actual = fixture.render(current)
                for r, bundle in zip(current, actual, strict=True):
                    reference = RayBundle.build(r.camera_intrinsics, r.camera_to_world, conversion)
                    for field in ("rays", "rays_timestamps_us", "poses_tquat_startend", "timestamps_startend_us"):
                        torch.testing.assert_close(
                            getattr(bundle.rendering_data, field), getattr(reference.rendering_data, field)
                        )
        self.assertEqual(pack.call_count, 1, "Repeated batch renders must reuse the same fixed camera object")


class TestCameraBatchInputPreparation(unittest.TestCase):
    def test_frame_metadata_preserves_source_identity_without_allocating_tensors(self):
        """Known and novel views match scalar metadata while reusing this call's packed frame IDs."""
        import nurec.render.render_batch_rays as module

        identities = ((7, 29, 19), (0, 0, 0), (7, 29, -1), (7, -1, -1), (None, 29, None), (None, None, None))
        requests = [
            CameraFrameRequest(
                camera_intrinsics=cast(Any, object()),
                camera_to_world=cast(Any, object()),
                resolution=(16, 8),
                unique_sensor_idx=sensor_idx,
                unique_frame_idx=frame_idx,
                training_frame_idx=training_idx,
            )
            for sensor_idx, frame_idx, training_idx in identities
        ]
        frame_ids = module._pack_camera_frame_ids(requests, torch.device("cpu"))
        prepared = SimpleNamespace(requests=requests, frame_ids=frame_ids)
        for index, request in enumerate(requests):
            with self.subTest(identity=identities[index]):
                reference = FrameMeta(
                    unique_sensor_idx=request.unique_sensor_idx if request.unique_sensor_idx is not None else -1,
                    unique_frame_idx=request.unique_frame_idx if request.unique_frame_idx is not None else -1,
                    training_frame_idx=request.training_frame_idx if request.training_frame_idx is not None else -1,
                )
                with patch.object(torch, "tensor", side_effect=AssertionError("Metadata must reuse packed IDs")):
                    actual = module._camera_frame_meta(prepared, index)
                for field in ("unique_sensor_idx", "unique_frame_idx", "training_frame_idx", "unique_sensor_idx_str"):
                    self.assertEqual(getattr(actual, field), getattr(reference, field))
                if reference.unique_frame_idx_tensor is None:
                    self.assertIsNone(actual.unique_frame_idx_tensor)
                else:
                    torch.testing.assert_close(actual.unique_frame_idx_tensor, reference.unique_frame_idx_tensor)
                    self.assertEqual(
                        actual.unique_frame_idx_tensor.untyped_storage().data_ptr(),
                        frame_ids.untyped_storage().data_ptr(),
                    )

    def test_each_build_packs_current_frame_inputs_and_generates_fresh_rays(self):
        """One public call packs once, then the next call uses its updated poses, times and IDs."""
        import nurec.render.render_batch_rays as module

        requests = TestCameraBatchRayBundles().requests()
        conversion = cast(Any, object())
        fixture = _CameraBatchRayFixture(conversion, torch.device("cpu"))
        all_bundles = []

        def generate(intrinsics, poses, timestamps):
            """Make CPU ray buffers whose values identify their current view pose."""
            width, height = intrinsics[0].resolution
            rays = poses[:, :1, :1].expand(len(intrinsics), int(width * height), 6).clone()
            times = timestamps[:, :1].expand(len(intrinsics), int(width * height)).clone()
            return rays, times

        with (
            patch.object(
                module, "frame_transform_poses", side_effect=lambda conversion, poses, **kwargs: poses + 1
            ) as transform,
            patch(
                "nurec.render.render_camera_calibration.transform_intrinsics_to_resolution",
                side_effect=lambda parameters, resolution: parameters,
            ) as resize,
            patch.object(module, "generate_world_rays_shutter_pose_batch", side_effect=generate) as rays,
        ):
            for step in range(2):
                for request in requests:
                    request.camera_to_world.start_pose_tquat_sensor_world[0] += step
                    request.camera_to_world.start_timestamp_us += step * 20_000
                    request.camera_to_world.end_timestamp_us += step * 20_000
                    request.unique_frame_idx += step
                bundles = fixture.render(requests)
                all_bundles.append(bundles)
                self.assertEqual(tuple(transform.call_args.args[1].shape), (6, 7))
                for request, bundle in zip(requests, bundles, strict=True):
                    self.assertEqual(bundle.frame_meta.unique_frame_idx, request.unique_frame_idx)
                    self.assertEqual(bundle.frame_meta.unique_sensor_idx, request.unique_sensor_idx)
                    self.assertEqual(bundle.frame_meta.training_frame_idx, request.training_frame_idx)
                    self.assertEqual(
                        bundle.rendering_data.rays[0, 0, 0, 0],
                        request.camera_to_world.start_pose_tquat_sensor_world[0] + 1,
                    )
                    self.assertEqual(
                        bundle.rendering_data.timestamps_startend_us_cpu.tolist(),
                        [[request.camera_to_world.start_timestamp_us, request.camera_to_world.end_timestamp_us]],
                    )
                    self.assertEqual(
                        bundle.rendering_data.rays_timestamps_us[0, 0, 0, 0], request.camera_to_world.start_timestamp_us
                    )
        self.assertEqual(transform.call_count, 2)
        self.assertEqual(resize.call_count, 3)
        self.assertEqual(rays.call_count, 2)
        self.assertNotEqual(
            all_bundles[0][0].rendering_data.rays.data_ptr(), all_bundles[1][0].rendering_data.rays.data_ptr()
        )

    def test_empty_batch_does_not_prepare_inputs(self):
        """An empty request list returns immediately, without allocating or transforming frame data."""
        import nurec.render.render_batch_rays as module

        with patch.object(module, "_prepare_camera_inputs", side_effect=AssertionError("No preparation")):
            self.assertEqual(_CameraBatchRayFixture(cast(Any, object()), torch.device("cpu")).render([]), [])

    def test_prepared_camera_from_another_renderable_is_rejected(self):
        """Public preparation handles cannot be consumed by a different model's ray cache."""
        conversion = FrameConversion.from_origin_scale_axis(np.zeros(3), 1.0, [0, 1, 2])
        owner = _CameraBatchRayFixture(conversion, torch.device("cpu"))
        other = _CameraBatchRayFixture(conversion, torch.device("cpu"))
        request = TestCameraBatchRayBundles().requests(sizes=((32, 20),))[0]
        (request.prepared_camera,) = owner.renderable.prepare_camera_inputs(
            [(request.camera_intrinsics, request.resolution)]
        )
        with self.assertRaisesRegex(ValueError, "different renderable"):
            other.render([request])

    def test_mixed_pose_devices_are_rejected(self):
        """Avoid silently mixing pose endpoints from different source devices."""
        requests = TestCameraBatchRayBundles().requests()
        requests[0].camera_to_world.end_pose_tquat_sensor_world = torch.empty(7, device="meta")
        with self.assertRaisesRegex(ValueError, "same device"):
            _CameraBatchRayFixture(cast(Any, object()), torch.device("cpu")).render(requests)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestCameraBatchRayBundles(unittest.TestCase):
    def requests(self, sizes=((32, 20), (32, 20), (32, 20))):
        """Create ordered camera-frame requests for scalar/batched ray comparisons."""
        import numpy as np

        from ncore.data import OpenCVPinholeCameraModelParameters, ShutterType
        from nurec.render.render import PoseRange

        requests = []
        for index, (width, height) in enumerate(sizes):
            parameters = OpenCVPinholeCameraModelParameters(
                resolution=np.array([width, height], dtype=np.uint64),
                principal_point=np.array([width / 2 + index * 0.1, height / 2], dtype=np.float32),
                focal_length=np.array([width * 0.9, width * 0.95], dtype=np.float32),
                radial_coeffs=np.zeros(6, dtype=np.float32),
                tangential_coeffs=np.zeros(2, dtype=np.float32),
                thin_prism_coeffs=np.zeros(4, dtype=np.float32),
                shutter_type=(ShutterType.ROLLING_TOP_TO_BOTTOM if index % 2 else ShutterType.ROLLING_LEFT_TO_RIGHT),
            )
            start = torch.tensor([index * 0.1, 0.02, 0.03, 0, 0, 0, 1], dtype=torch.float32)
            end = start.clone()
            end[0] += 0.2
            pose = PoseRange(start, end, 1_000_000 + index * 111, 1_010_000 + index * 87)
            requests.append(
                CameraFrameRequest(
                    parameters,
                    pose,
                    (width, height),
                    unique_sensor_idx=index + 10,
                    unique_frame_idx=index + 30,
                    training_frame_idx=index + 50,
                )
            )
        return requests

    def test_singleton_group_matches_scalar_rolling_shutter_rays(self):
        """Verify singleton group matches scalar rolling shutter rays."""
        self.compare_bundles(self.requests(sizes=((32, 20),)))

    def test_consecutive_frames_of_one_camera_match_scalar_rolling_shutter_rays(self):
        """Verify consecutive frames of one camera match scalar rolling shutter rays."""
        requests = self.requests(sizes=((32, 20),) * 6)
        for request in requests:
            request.camera_intrinsics = requests[0].camera_intrinsics
            request.unique_sensor_idx = requests[0].unique_sensor_idx
        self.compare_bundles(requests)

    def compare_bundles(self, requests):
        """Assert matching rays, timestamps and metadata for batched and individual views."""
        import numpy as np

        import nurec.render.render_batch_rays as module

        from nurec.render.render import RayBundle
        from nurec.utils.types import FrameConversion

        conversion = FrameConversion.from_origin_scale_axis(np.array([0.2, 0.3, -0.1]), 0.7, [1, 2, 0])
        references = [
            RayBundle.build(
                request.camera_intrinsics,
                request.camera_to_world,
                conversion,
                request.unique_sensor_idx,
                request.unique_frame_idx,
                request.training_frame_idx,
            )
            for request in requests
        ]
        with (
            patch.object(RayBundle, "build", side_effect=AssertionError("No per-camera ray builder")),
            patch.object(module, "frame_transform_poses", wraps=module.frame_transform_poses) as transform,
            patch.object(
                module, "generate_world_rays_from_camera_models", wraps=module.generate_world_rays_from_camera_models
            ) as generate,
        ):
            bundles = _CameraBatchRayFixture(conversion, torch.device("cuda")).render(requests)
        transform.assert_called_once()
        self.assertEqual(tuple(transform.call_args.args[1].shape), (2 * len(requests), 7))
        for bundle, reference in zip(bundles, references, strict=True):
            for field in ("unique_sensor_idx", "unique_frame_idx", "training_frame_idx"):
                self.assertEqual(getattr(bundle.frame_meta, field), getattr(reference.frame_meta, field))
            self.assertEqual(bundle.frame_meta.unique_frame_idx_tensor.device.type, "cuda")
            torch.testing.assert_close(
                bundle.frame_meta.unique_frame_idx_tensor.cpu(),
                reference.frame_meta.unique_frame_idx_tensor,
                atol=0,
                rtol=0,
            )
            for field in ("rays", "rays_timestamps_us", "poses_tquat_startend", "timestamps_startend_us"):
                torch.testing.assert_close(
                    getattr(bundle.rendering_data, field),
                    getattr(reference.rendering_data, field),
                    atol=0,
                    rtol=0,
                )
            self.assertEqual(bundle.rendering_data.timestamps_startend_us_cpu.device.type, "cpu")
            torch.testing.assert_close(
                bundle.rendering_data.timestamps_startend_us_cpu,
                reference.rendering_data.timestamps_startend_us_cpu,
                atol=0,
                rtol=0,
            )
        return bundles, generate

    def test_camera_axis_rays_and_pose_transform_match_individual_calls(self):
        """Verify camera axis rays and pose transform match individual calls."""
        bundles, generate = self.compare_bundles(self.requests())
        generate.assert_called_once()
        self.assertEqual(len({bundle.rendering_data.rays.untyped_storage().data_ptr() for bundle in bundles}), 1)

    def test_render_camera_frames_uses_the_callers_current_stream(self):
        """Preparation and cached ray generation complete together on each selected stream."""
        import numpy as np

        from nurec.utils.types import FrameConversion

        requests = self.requests()
        conversion = FrameConversion.from_origin_scale_axis(np.zeros(3), 1.0, [0, 1, 2])
        expected = _CameraBatchRayFixture(conversion, torch.device("cuda")).render(requests)
        fixture = _CameraBatchRayFixture(conversion, torch.device("cuda"))
        for _ in range(2):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                actual = fixture.render(requests)
            stream.synchronize()
            for bundle, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(bundle.rendering_data.rays, reference.rendering_data.rays, rtol=0, atol=0)
                torch.testing.assert_close(
                    bundle.rendering_data.rays_timestamps_us,
                    reference.rendering_data.rays_timestamps_us,
                    rtol=0,
                    atol=0,
                )

    def test_cached_camera_models_handle_later_frames_and_reordered_groups(self):
        """Fixed camera tables are reused for repeated view orders, while frame rays remain correct."""
        import dataclasses

        import numpy as np

        import nurec.render.render_camera_calibration as calibration_module

        from nurec.utils.types import FrameConversion

        first = self.requests()
        # Preserve calibration objects while changing exposure times and camera order in a later frame.
        later = [
            dataclasses.replace(
                request,
                camera_to_world=dataclasses.replace(
                    request.camera_to_world,
                    start_timestamp_us=request.camera_to_world.start_timestamp_us + 20_000,
                    end_timestamp_us=request.camera_to_world.end_timestamp_us + 20_000,
                ),
            )
            for request in reversed(first)
        ]
        groups = [first, later, [first[0], first[2]], first]
        conversion = FrameConversion.from_origin_scale_axis(np.array([0.2, 0.3, -0.1]), 0.7, [1, 2, 0])
        expected = [_CameraBatchRayFixture(conversion, torch.device("cuda")).render(group) for group in groups]
        fixture = _CameraBatchRayFixture(conversion, torch.device("cuda"))
        with patch.object(
            calibration_module, "prepare_camera_models", wraps=calibration_module.prepare_camera_models
        ) as pack:
            for requests, references in zip(groups, expected, strict=True):
                actual = fixture.render(requests)
                for bundle, reference in zip(actual, references, strict=True):
                    torch.testing.assert_close(
                        bundle.rendering_data.rays, reference.rendering_data.rays, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        bundle.rendering_data.rays_timestamps_us,
                        reference.rendering_data.rays_timestamps_us,
                        rtol=0,
                        atol=0,
                    )
        self.assertEqual(pack.call_count, 3, "Repeated ordered calibration groups must reuse their GPU table")

    def test_mixed_resolution_groups_preserve_request_order(self):
        """Verify mixed resolution groups preserve request order."""
        bundles, generate = self.compare_bundles(self.requests(((32, 20), (16, 10), (32, 20))))
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(
            [tuple(bundle.rendering_data.rays.shape) for bundle in bundles],
            [(1, 20, 32, 6), (1, 10, 16, 6), (1, 20, 32, 6)],
        )


class TestSensorRenderExecutionMode(unittest.TestCase):
    def test_camera_and_lidar_use_the_same_execution_mode(self):
        observed_modes = {}

        class ObservingGaussian:
            def parameters(self):
                yield torch.empty(0)

            def __call__(self, *, batch, **_kwargs):
                sensor = "camera" if batch.data.camera is not None else "lidar"
                observed_modes[sensor] = (torch.is_grad_enabled(), torch.is_inference_mode_enabled())
                rendered_cam = GaussiansRenderReturn(opacity=torch.empty(0)) if sensor == "camera" else None
                return GaussiansCompositeReturn(rendered_cam=rendered_cam)

        renderable = RenderableModel(cast(Any, ObservingGaussian()))
        timestamps = torch.tensor([[10, 20]], dtype=torch.int64)
        ray_bundle = RayBundle(
            rendering_data=RenderingData(
                rays=torch.zeros(1, 1, 1, 6),
                sensor_model_parameters=[None],
                poses_tquat_startend=torch.zeros(1, 2, 7),
                timestamps_startend_us=timestamps,
                timestamps_startend_us_cpu=timestamps,
            ),
            frame_meta=FrameMeta(unique_sensor_idx=0, unique_frame_idx=-1, training_frame_idx=-1),
        )

        with mock.patch("nurec.render.render.GaussiansComposite", ObservingGaussian):
            renderable._render_volume_from_ray_bundle(cast(Any, ray_bundle))
            renderable._lidar_rays_inference(cast(Any, ray_bundle))

        self.assertEqual(observed_modes["camera"], observed_modes["lidar"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_camera_render_keeps_cpu_timestamps_and_tensor_dtypes() -> None:
    timestamps = torch.tensor([[10, 20]], dtype=torch.int64)
    rendering = RenderingData(
        rays=torch.zeros(1, 1, 1, 6, dtype=torch.float64),
        sensor_model_parameters=[None],
        poses_tquat_startend=torch.zeros(1, 2, 7, dtype=torch.float64),
        timestamps_startend_us=timestamps,
        timestamps_startend_us_cpu=timestamps,
    )

    class ObservingGaussian:
        def parameters(self):
            yield torch.empty(0, device="cuda")

        def __call__(self, *, batch, **_kwargs):
            camera = batch.rendering.camera
            assert camera.timestamps_startend_us_cpu is timestamps
            assert camera.timestamps_startend_us_cpu.device.type == "cpu"
            assert camera.timestamps_startend_us.device.type == "cuda"
            assert camera.timestamps_startend_us.dtype == torch.int64
            assert camera.rays.device.type == camera.poses_tquat_startend.device.type == "cuda"
            assert camera.rays.dtype == camera.poses_tquat_startend.dtype == torch.float32
            torch.testing.assert_close(camera.timestamps_startend_us.cpu(), timestamps)
            return GaussiansCompositeReturn(
                rendered_cam=GaussiansRenderReturn(
                    rgb=torch.zeros(1, 3, device="cuda"), opacity=torch.ones(1, 1, device="cuda")
                )
            )

    renderable = RenderableModel(cast(Any, ObservingGaussian()))
    bundle = RayBundle(rendering, FrameMeta(unique_sensor_idx=0, unique_frame_idx=-1, training_frame_idx=-1))
    with mock.patch("nurec.render.render.GaussiansComposite", ObservingGaussian):
        frame = renderable.render_camera_frame_from_ray_bundle(bundle, CameraRenderOptions(color_image=True))
    assert frame.color_image is not None and frame.color_image.shape == (1, 1, 3)
    assert rendering.timestamps_startend_us is timestamps


class TestCompactLidarRendering(unittest.TestCase):
    def test_rejects_compact_lidar_extra_signal_outputs(self):
        renderable = RenderableModel(
            cast(Any, object()),
            _compact_lidar_extra_signal_tensors_missing=("lidar_extra_signal",),
        )

        with self.assertRaisesRegex(ValueError, "omit requested LiDAR extra-signal tensors: lidar_extra_signal"):
            renderable.render_lidar_frame_from_ray_bundle(cast(LidarRayBundle, object()))

    def test_rejects_compact_semantic_outputs_without_camera_signals(self):
        renderable = RenderableModel(
            cast(Any, object()),
            _compact_camera_extra_signals_missing=True,
        )

        with self.assertRaisesRegex(ValueError, "--preserve-extra-signal-tensor camera_extra_signal"):
            renderable.render_camera_frame_from_ray_bundle(
                cast(Any, object()),
                CameraRenderOptions(semantic_image=True),
            )

    def test_lidar_output_signal_tensors_enabled_by_default(self):
        config = OmegaConf.create({})

        self.assertEqual(
            RenderableModel._requested_lidar_output_signal_tensors(config),
            ("extra_signal", "lidar_extra_signal"),
        )

    def test_lidar_output_signal_tensors_can_be_disabled(self):
        config = OmegaConf.create(
            {
                "model": {
                    "renderer": {
                        "outputs": {
                            "lidar": {
                                "enable_extended_features": False,
                                "enable_sensor_features": False,
                            },
                        },
                    },
                },
            }
        )

        self.assertEqual(RenderableModel._requested_lidar_output_signal_tensors(config), ())

    def test_lidar_output_signal_tensors_follow_common_gate(self):
        config = OmegaConf.create(
            {
                "model": {
                    "renderer": {
                        "outputs": {
                            "lidar": {
                                "enable_extended_features": True,
                                "enable_sensor_features": False,
                            },
                        },
                    },
                },
            }
        )

        self.assertEqual(RenderableModel._requested_lidar_output_signal_tensors(config), ("extra_signal",))

    def test_compact_lidar_output_signals_missing_without_preserved_tensor(self):
        artifact = cast(Any, SimpleNamespace(is_compact=True, source="scene.compact.usdz"))

        self.assertEqual(
            RenderableModel._compact_lidar_output_signal_tensors_missing(artifact, OmegaConf.create({}), frozenset()),
            ("extra_signal", "lidar_extra_signal"),
        )

    def test_compact_lidar_output_signals_not_missing_with_preserved_tensor(self):
        artifact = cast(Any, SimpleNamespace(is_compact=True, source="scene.compact.usdz"))

        self.assertEqual(
            RenderableModel._compact_lidar_output_signal_tensors_missing(
                artifact, OmegaConf.create({}), frozenset(("extra_signal", "lidar_extra_signal"))
            ),
            (),
        )

    def test_compact_lidar_output_signals_missing_when_common_signal_omitted(self):
        artifact = cast(Any, SimpleNamespace(is_compact=True, source="scene.compact.usdz"))

        self.assertEqual(
            RenderableModel._compact_lidar_output_signal_tensors_missing(
                artifact, OmegaConf.create({}), frozenset(("lidar_extra_signal",))
            ),
            ("extra_signal",),
        )


def test_actor_edit_capability_supports_composite_models() -> None:
    tracks = CuboidTracks.Factory.empty(device=torch.device("cpu"))
    model = mock.MagicMock(spec=render_module.CompositeModel)
    model.cuboid_tracks = tracks
    renderable = RenderableModel(cast(Any, model))
    assert not renderable.supports_edit_actors()
    renderable._world_to_nurec = mock.MagicMock()
    assert renderable.supports_edit_actors()
    model.cuboid_tracks = None
    assert not renderable.supports_edit_actors()


def test_edit_actors_keeps_empty_snapshot_and_empty_split_resolution() -> None:
    tracks = CuboidTracks.Factory.empty(device=torch.device("cpu"))
    model = mock.MagicMock(spec=render_module.CompositeModel)
    model.cuboid_tracks = tracks
    renderable = RenderableModel(cast(Any, model))
    with mock.patch.object(renderable, "supports_edit_actors", return_value=True):
        assert renderable._edit_actors(ActorsSnapshot.empty(), 10, 20) is None
        result = renderable._edit_actors(ActorsSnapshot.empty(scope_actor_ids=[]), 10, 20)
    assert result is not None
    assert result.n_tracks == 0
    assert result.device == tracks.device
    assert result.tracks_id == []

    resolver = mock.MagicMock()
    resolver.has_splits = True
    resolver.child_ids_overlapping_interval.return_value = []
    resolver.child_ids_for_parent.return_value = ["child0", "child1"]
    renderable._track_split_resolver = resolver
    snapshot = ActorsSnapshot(actor_ids=["parent"], actor_poses=torch.zeros(1, 2, 7), scope_actor_ids=["parent"])
    resolved = renderable._resolve_actors_snapshot_to_internal_tracks(snapshot, 10, 20)
    assert resolved.num_actors() == 0
    assert resolved.scope_actor_ids == ["child0", "child1"]
    with mock.patch.object(renderable, "supports_edit_actors", return_value=True):
        result = renderable._edit_actors(resolved, 10, 20)
        assert result is not None and result.n_tracks == 0


def test_split_scope_includes_all_children_but_only_active_child_is_visible() -> None:
    renderable = RenderableModel(
        cast(Any, object()),
        _track_split_resolver=TrackSplitResolver(
            TrackSplitMetadata(
                children=[TrackSplitChild("parent", "a", 0, 10, 0), TrackSplitChild("parent", "b", 10, 20, 1)]
            )
        ),
    )
    snapshot = ActorsSnapshot(actor_ids=["parent"], actor_poses=torch.zeros(1, 2, 7), scope_actor_ids=["parent"])
    resolved = renderable._resolve_actors_snapshot_to_internal_tracks(snapshot, 11, 12)
    assert resolved.actor_ids == ["b"]
    assert resolved.scope_actor_ids == ["a", "b"]


def test_owner_ids_are_parent_facing_for_candidate_resolution() -> None:
    class Model:
        def actor_track_ids(self):
            return {"child-a", "child-b", "static"}

    resolver = TrackSplitResolver(
        TrackSplitMetadata(
            children=[TrackSplitChild("parent", "child-a", 0, 10, 0), TrackSplitChild("parent", "child-b", 10, 20, 1)]
        )
    )
    model = Model()
    renderable = RenderableModel(cast(Any, model), _track_split_resolver=resolver)
    with mock.patch.object(render_module, "GaussiansComposite", Model):
        assert renderable.actor_track_ids() == {"parent", "static"}


def test_camera_batch_and_lidar_forward_explicit_empty_tracks() -> None:
    class ObservingGaussian:
        def __init__(self) -> None:
            self.cuboid_tracks = CuboidTracks.Factory.empty(device=torch.device("cpu"))
            self.edits: list[CuboidTracks | None] = []
            self.scopes: list[list[str] | None] = []

        def parameters(self):
            yield torch.empty(0)

        def __call__(self, *, batch, edited_cuboid_tracks=None, actor_scope_track_ids=None, **_kwargs):
            self.edits.append(edited_cuboid_tracks)
            self.scopes.append(actor_scope_track_ids)
            rendered = GaussiansRenderReturn(rgb=torch.zeros(1, 3), opacity=torch.ones(1), distance=torch.ones(1))
            return GaussiansCompositeReturn(
                rendered_cam=rendered if batch.rendering.camera is not None else None,
                rendered_lidar=rendered if batch.rendering.lidar is not None else None,
            )

    model = ObservingGaussian()
    timestamps = torch.tensor([[10, 20]], dtype=torch.int64)
    rendering = RenderingData(
        rays=torch.zeros(1, 1, 1, 6),
        sensor_model_parameters=[None],
        poses_tquat_startend=torch.zeros(1, 2, 7),
        timestamps_startend_us=timestamps,
        timestamps_startend_us_cpu=timestamps,
    )
    meta = FrameMeta(unique_sensor_idx=0, unique_frame_idx=-1, training_frame_idx=-1)
    camera = RayBundle(rendering, meta)
    lidar = LidarRayBundle(rendering, meta, torch.eye(4), torch.empty(0))
    renderable = RenderableModel(cast(Any, model))
    with (
        mock.patch.object(render_module, "CompositeModel", ObservingGaussian),
        mock.patch.object(render_module, "GaussiansComposite", ObservingGaussian),
        mock.patch.object(renderable, "supports_edit_actors", return_value=True),
        mock.patch.object(renderable, "supports_shared_camera_batch", return_value=True),
    ):
        renderable._render_volume_from_ray_bundle(camera, actors_snapshot=ActorsSnapshot.empty())
        renderable._render_volume_from_ray_bundle(camera, actors_snapshot=None)
        renderable.render_camera_color_batch(rendering, [meta], ActorsSnapshot.empty())
        renderable._render_lidar_rays(lidar, actors_snapshot=ActorsSnapshot.empty(), enable_distance_filter=False)
        scoped = ActorsSnapshot.empty(scope_actor_ids=["managed"])
        renderable._render_volume_from_ray_bundle(camera, actors_snapshot=scoped)
        renderable.render_camera_color_batch(rendering, [meta], scoped)
        renderable._render_lidar_rays(lidar, actors_snapshot=scoped, enable_distance_filter=False)
        renderable._render_lidar_rays(lidar, actors_snapshot=None, enable_distance_filter=False)
    assert [None if edit is None else edit.n_tracks for edit in model.edits] == [None, None, None, None, 0, 0, 0, None]
    assert model.scopes == [None, None, None, None, ["managed"], ["managed"], ["managed"], None]


def test_camera_batch_uses_rendering_interval_for_actor_edits() -> None:
    timestamps = torch.tensor([[10, 20], [10, 20]], dtype=torch.int64)
    rendering = RenderingData(
        rays=torch.zeros(2, 2, 3, 6),
        sensor_model_parameters=[None, None],
        poses_tquat_startend=torch.zeros(2, 2, 7),
        timestamps_startend_us=timestamps.clone(),
        timestamps_startend_us_cpu=timestamps,
    )
    frame_meta = [FrameMeta(unique_sensor_idx=index, unique_frame_idx=-1, training_frame_idx=-1) for index in range(2)]
    rendered = GaussiansRenderReturn(rgb=torch.zeros(12, 3), opacity=torch.zeros(12, 1))
    model = mock.MagicMock(return_value=GaussiansCompositeReturn(rendered_cam=rendered))
    renderable = RenderableModel(cast(Any, model))
    actors = ActorsSnapshot.empty()

    with (
        mock.patch.object(renderable, "supports_shared_camera_batch", return_value=True),
        mock.patch.object(renderable, "_edit_actors", return_value=None) as edit_actors,
    ):
        frames = renderable.render_camera_color_batch(rendering, frame_meta, actors)
        edit_actors.assert_called_once_with(actors, 10, 20)
        assert len(frames) == 2
        # A colour batch reads no other gated output.
        assert model.call_args.kwargs["requested_camera_outputs"] == RequestedOutputs(
            distance=False, extra_signals=False
        )

        rendering.timestamps_startend_us_cpu[1, 1] = 21
        with pytest.raises(ValueError, match="same frame interval"):
            renderable.render_camera_color_batch(rendering, frame_meta, actors)
        edit_actors.assert_called_once()


@pytest.mark.parametrize(
    ("options", "requested"),
    [
        (CameraRenderOptions(), RequestedOutputs(distance=False, extra_signals=False)),
        (CameraRenderOptions(distance_image=True), RequestedOutputs(distance=True, extra_signals=False)),
        (
            CameraRenderOptions(color_image=False, semantic_image=True),
            RequestedOutputs(distance=False, extra_signals=True),
        ),
    ],
)
def test_camera_frame_asks_the_model_only_for_the_outputs_its_options_select(
    options: CameraRenderOptions, requested: RequestedOutputs
) -> None:
    renderable = RenderableModel(cast(Any, mock.MagicMock()))
    rendered = GaussiansRenderReturn(
        rgb=torch.zeros(6, 3),
        distance=torch.zeros(6),
        opacity=torch.zeros(6),
        extra_ray_signals=ExtraSignal(semantic_logits=torch.zeros(6, 4)),
    )
    ray_bundle = cast(Any, SimpleNamespace(rendering_data=SimpleNamespace(w=3, h=2)))
    with mock.patch.object(renderable, "_render_volume_from_ray_bundle", return_value=rendered) as render_volume:
        renderable.render_camera_frame_from_ray_bundle(ray_bundle, options)
    assert render_volume.call_args.kwargs["requested_camera_outputs"] == requested


def test_checkpoint_loaders_honor_cpu_device() -> None:
    checkpoint: dict[str, Any] = {"state_dict": {}}
    normal = cast(Any, SimpleNamespace(is_compact=False, open_checkpoint=io.BytesIO))
    with mock.patch("nurec.render.render.torch.load", return_value=checkpoint) as load:
        RenderableModel._load_gaussian_checkpoint(normal, torch.device("cpu"))
    assert load.call_args.kwargs["map_location"] == "cpu"

    compact = cast(Any, SimpleNamespace(is_compact=True, source="scene.usdz"))
    with mock.patch("nurec.render.render.compact_usdz.load_compact_checkpoint", return_value=checkpoint) as load:
        RenderableModel._load_gaussian_checkpoint(compact, torch.device("cpu"))
    assert load.call_args.kwargs["device"] == torch.device("cpu")


def test_instant_nurec_rejects_cpu_preparation() -> None:
    config = OmegaConf.create({"model": {"name": "celsius"}})
    with pytest.raises(CpuPreparationUnsupportedError, match="Instant NuRec artifacts"):
        RenderableModel._load_model_and_upgrade(config, cast(Any, object()), config, torch.device("cpu"))


@pytest.mark.parametrize(
    ("parameter_devices", "track_devices"),
    [(["cuda"], []), (["cpu"], ["cuda"])],
)
def test_cpu_preparation_rejects_non_cpu_model_state(parameter_devices: list[str], track_devices: list[str]) -> None:
    config = OmegaConf.create({"model": {}, "trainer": {}})
    artifact = mock.MagicMock(datasource_summary={})
    model = mock.MagicMock()
    model.parameters.return_value = [mock.MagicMock(device=torch.device(device)) for device in parameter_devices]
    model.buffers.return_value = []
    model.cuboid_track_devices.return_value = {torch.device(device) for device in track_devices}

    with (
        mock.patch("nurec.render.render.ModelConfig.model_validate") as model_config,
        mock.patch("nurec.render.render.TrainerConfig.model_validate"),
        mock.patch("nurec.render.render.DataSourceSummary.from_dict"),
        mock.patch("nurec.render.render.GaussiansComposite", return_value=model),
        mock.patch.object(RenderableModel, "_load_gaussian_checkpoint", return_value={"state_dict": {}}),
        mock.patch("nurec.render.render.upgrade_model", return_value={}),
        pytest.raises(CpuPreparationUnsupportedError, match="retained non-CPU model tensors"),
    ):
        model_config.return_value.renderer.name = "gsplat"
        RenderableModel._load_model_gaussians_composite_and_upgrade(config, artifact, config, torch.device("cpu"))


# --- Inference-time per-track timestamp-estimation ray-stride knob ---
# Covers the guarantees the feature must keep:
#   1. it is a no-op unless explicitly opted in (default behavior unchanged),
#   2. when enabled it produces the intended downsampling effect (every Nth ray,
#      fanned out to the dynamic track layers), and
#   3. it only targets track layers actually present in the artifact, so a static or
#      single-dynamic-layer config never gets a phantom partial layer injected.

BOTH_LAYERS = ["background", "road", "dynamic_rigids", "dynamic_deformables"]


def test_stride_one_is_a_noop():
    # Default stride must add no config overrides, so existing callers are unaffected.
    assert RenderableModel.tracks_timestamp_ray_stride_overrides(1, BOTH_LAYERS) == ()


@pytest.mark.parametrize("stride", [2, 4, 16, 64, 256])
def test_stride_overrides_fan_out_to_present_track_layers(stride):
    # Enabling the knob sets the stride on both dynamic track layers, nothing else.
    assert RenderableModel.tracks_timestamp_ray_stride_overrides(stride, BOTH_LAYERS) == (
        f"model.layers.dynamic_rigids.tracks_timestamp_estimation_ray_stride={stride}",
        f"model.layers.dynamic_deformables.tracks_timestamp_estimation_ray_stride={stride}",
    )


def test_stride_skips_absent_track_layers():
    # Single-dynamic-layer config: only the present layer gets an override (no phantom
    # dynamic_deformables entry that would fail typed-layer validation).
    assert RenderableModel.tracks_timestamp_ray_stride_overrides(64, ["background", "dynamic_rigids"]) == (
        "model.layers.dynamic_rigids.tracks_timestamp_estimation_ray_stride=64",
    )


def test_stride_on_static_config_emits_nothing():
    # Static-only artifact (no track layers): the knob is a no-op, not a phantom layer.
    assert RenderableModel.tracks_timestamp_ray_stride_overrides(64, ["background", "road"]) == ()


@pytest.mark.parametrize("bad_stride", [0, -1, -64])
def test_stride_below_one_is_rejected(bad_stride):
    with pytest.raises(ValueError):
        RenderableModel.tracks_timestamp_ray_stride_overrides(bad_stride, BOTH_LAYERS)


STRIDE_KEY = "model.layers.dynamic_rigids.tracks_timestamp_estimation_ray_stride"


def _merged_stride(stride: int, caller_overrides: tuple[str, ...]) -> int:
    """Resolve the stride the model would actually see, through the real dotlist merge."""
    stride_overrides = RenderableModel.tracks_timestamp_ray_stride_overrides(stride, BOTH_LAYERS)
    ordered = RenderableModel._ordered_config_overrides(stride_overrides, caller_overrides)
    return OmegaConf.from_dotlist(list(ordered)).model.layers.dynamic_rigids.tracks_timestamp_estimation_ray_stride


def test_cli_stride_reaches_the_track_layers():
    assert _merged_stride(16, ()) == 16


def test_explicit_hydra_override_outranks_the_cli_stride():
    """An explicit override is a deliberate request and must survive the CLI-level default.

    Regression: the stride used to be appended after the caller's overrides, so a caller asking
    for full estimation via Hydra was silently upgraded to the default stride.
    """
    assert _merged_stride(16, (f"{STRIDE_KEY}=1",)) == 1
    assert _merged_stride(16, (f"{STRIDE_KEY}=64",)) == 64


INFERENCE_DEFAULT_KEYS = tuple(entry.split("=", 1)[0] for entry in RenderableModel._INFERENCE_DEFAULT_OVERRIDES)


@pytest.mark.parametrize("key", INFERENCE_DEFAULT_KEYS)
def test_inference_defaults_stay_overridable_by_the_caller(key):
    """An explicit caller override outranks every inference default (the stride must not displace that)."""
    ordered = RenderableModel._ordered_config_overrides((), (f"{key}=True",))
    assert OmegaConf.select(OmegaConf.from_dotlist(list(ordered)), key) is True


def _grid_stride_factors(stride: int) -> tuple[int, int]:
    # Mirror of the RigidGaussianModel estimation dispatch: symmetric 2D-grid decimation
    # (~sqrt(N) per axis). Symmetric minimizes the worst-case per-axis stride, which measured
    # best for keeping small tracks (small in both axes); it beat an aspect-weighted split.
    import math

    row_stride = math.isqrt(stride)
    return row_stride, -(-stride // row_stride)  # ceil: row_stride * col_stride >= stride


@pytest.mark.parametrize("stride", [4, 16, 64])
def test_grid_subsample_keeps_about_one_over_stride(stride):
    # The 2D grid decimation keeps ~1/stride of a (B, H, W, 6) sensor grid.
    b, h, w = 1, 2160, 3840
    rays = torch.zeros(b, h, w, 6)
    sr, sc = _grid_stride_factors(stride)
    frac = rays[:, ::sr, ::sc, :].reshape(-1, 6).shape[0] / (b * h * w)
    assert 1.0 / (stride * 1.6) <= frac <= 1.0 / (stride / 1.6)


def test_grid_subsample_hits_narrow_tall_track_that_1d_stride_would_miss():
    # A thin, tall object spanning columns [70, 120) at 4K width (3840). A flat rays[::64]
    # only ever samples columns 0,64,128,... (3840 % 64 == 0) -> none inside [70,120) ->
    # the whole object gets zero samples. The 2D grid strides columns by ~8, so several
    # sampled columns land inside the band. Guards the aliasing fix.
    w, stride = 3840, 64
    col_lo, col_hi = 70, 120
    flat_cols = {(k * stride) % w for k in range((2160 * w) // stride)}
    assert not any(col_lo <= c < col_hi for c in flat_cols), "1D stride should miss the band (aliasing)"
    _, sc = _grid_stride_factors(stride)
    grid_cols = set(range(0, w, sc))
    assert any(col_lo <= c < col_hi for c in grid_cols), "2D grid stride must sample inside the band"


def _nrend_artifact_config(renderer_name: str):
    # Minimal shape of an old artifact config: only the version stamp and the trained
    # renderer name matter to the NRend migration upgrader.
    return OmegaConf.create(
        {
            "version": {"version_major": 26, "version_minor": 7, "version_patch": 9},
            "model": {"renderer": {"name": renderer_name}},
        }
    )


def test_renderer_override_rewrites_only_an_existing_renderer_name():
    config = _nrend_artifact_config("3dgrt-optix-nrend")

    overridden = RenderableModel._with_renderer_override(config, ("model.renderer.name=3dgut-gsplat",))

    assert overridden.model.renderer.name == "3dgut-gsplat"
    # The caller's config is the record of what the artifact was trained with.
    assert config.model.renderer.name == "3dgrt-optix-nrend"

    no_renderer = OmegaConf.create({"model": {}})
    assert RenderableModel._with_renderer_override(no_renderer, ("model.renderer.name=3dgut-gsplat",)) is no_renderer
    assert RenderableModel._with_renderer_override(config, ()) is config


def test_ray_traced_nrend_artifact_needs_an_explicit_gsplat_renderer():
    from nurec.config.version import Version
    from nurec.utils.upgrade import upgrade_config

    config = _nrend_artifact_config("3dgrt-optix-nrend")
    target = Version(version_major=26, version_minor=7, version_patch=10)

    # Default load: no automatic migration exists for the ray-traced NRend renderers.
    with pytest.raises(ValueError, match="3dgrt-optix-nrend"):
        upgrade_config(config, target)

    # Both the `--renderer gsplat` CLI flag and the gRPC GSplat backend funnel their choice
    # through `config_overrides`, and it must reach the upgraders for recovery to work.
    upgraded = upgrade_config(
        RenderableModel._with_renderer_override(config, ("model.renderer.name=3dgut-gsplat",)), target
    )
    assert upgraded.model.renderer.name == "3dgut-gsplat"


@pytest.mark.parametrize(
    ("is_compact", "preserved", "camera_features"),
    [(False, frozenset(), True), (True, frozenset(), False), (True, frozenset({"camera_extra_signal"}), True)],
)
def test_camera_outputs_follow_compact_signal_availability(
    monkeypatch: pytest.MonkeyPatch, is_compact: bool, preserved: frozenset[str], camera_features: bool
) -> None:
    outputs = {
        "enable_extended_features": True,
        "enable_sensor_features": True,
        "enable_distance": True,
        "enable_normals": True,
    }
    artifact = cast(
        Any,
        SimpleNamespace(
            parsed_config={
                "model": {
                    "renderer": {
                        "name": "3dgut-gsplat",
                        "outputs": {"camera": outputs, "lidar": outputs.copy()},
                    }
                }
            },
            is_compact=is_compact,
            source="scene.usdz",
        ),
    )

    def load_model(config, loaded_artifact, original_config, device):
        assert loaded_artifact is artifact
        assert device == torch.device("cpu")
        assert config.model.renderer.name == original_config.model.renderer.name == "3dgut-gsplat"
        assert OmegaConf.to_container(config.model.renderer.outputs.camera) == {
            **outputs,
            "enable_sensor_features": camera_features,
        }
        assert OmegaConf.to_container(config.model.renderer.outputs.lidar) == outputs
        assert OmegaConf.to_container(original_config.model.renderer.outputs.camera) == outputs
        raise RuntimeError("Reached model loading")

    monkeypatch.setattr(render_module.compact_usdz, "compact_preserved_extra_signal_tensors", lambda _: preserved)
    monkeypatch.setattr(RenderableModel, "_load_model_and_upgrade", staticmethod(load_model))
    overrides = (
        "model.renderer.name=3dgrt-optix-nrend",
        "model.renderer.name=3dgut-gsplat",
        "model.renderer.outputs.camera.enable_extended_features=True",
        "model.renderer.outputs.camera.enable_sensor_features=True",
        "model.renderer.outputs.camera.enable_distance=True",
        "model.renderer.outputs.camera.enable_normals=True",
        "model.renderer.outputs.lidar.enable_normals=True",
    )
    with pytest.raises(RuntimeError, match="Reached model loading"):
        RenderableModel.load_from_artifact(artifact, config_overrides=overrides, device="cpu")
    assert artifact.parsed_config["model"]["renderer"]["outputs"]["camera"] == outputs


def test_renderer_override_pins_matching_interpolation_before_upgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = cast(
        Any,
        SimpleNamespace(
            parsed_config={
                "chosen_renderer": "3dgut-gsplat",
                "model": {"renderer": {"name": "${chosen_renderer}"}},
            },
            is_compact=False,
        ),
    )

    def upgrade(config):
        config = config.copy()
        config.chosen_renderer = "3dgrt-optix-nrend"
        assert config.model.renderer.name == "3dgut-gsplat"
        return config

    def load_model(config, loaded_artifact, original_config, device):
        assert config.model.renderer.name == original_config.model.renderer.name == "3dgut-gsplat"
        assert original_config.chosen_renderer == "3dgut-gsplat"
        raise RuntimeError("Reached model loading")

    monkeypatch.setattr(render_module, "upgrade_config", upgrade)
    monkeypatch.setattr(RenderableModel, "_load_model_and_upgrade", staticmethod(load_model))
    with pytest.raises(RuntimeError, match="Reached model loading"):
        RenderableModel.load_from_artifact(
            artifact, config_overrides=("model.renderer.name=3dgut-gsplat",), device="cpu"
        )
    assert artifact.parsed_config["model"]["renderer"]["name"] == "${chosen_renderer}"


@pytest.mark.parametrize("with_callback", [False, True])
@pytest.mark.parametrize("override_split_size", [None, 512])
def test_model_load_callback_runs_after_effective_cuda_configuration(
    monkeypatch: pytest.MonkeyPatch, with_callback: bool, override_split_size: int | None
) -> None:
    """The default loader and capture hook share upgraded, caller-overridden CUDA settings."""
    calls: list[str] = []
    artifact = cast(
        Any,
        SimpleNamespace(
            parsed_config={"model": {}, "system": {"max_split_size_mb": 128}},
            is_compact=False,
        ),
    )
    expected_split_size = override_split_size or 256
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    def upgrade(config):
        return OmegaConf.merge(config, {"system": {"max_split_size_mb": 256}})

    def check_environment() -> None:
        assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == (
            f"expandable_segments:True,max_split_size_mb:{expected_split_size}"
        )

    def before_model_load() -> None:
        check_environment()
        calls.append("callback")

    def load_model(config, loaded_artifact, original_config, device):
        check_environment()
        assert device == torch.device("cuda")
        assert config.system.max_split_size_mb == expected_split_size
        assert original_config.system.max_split_size_mb == 128
        assert loaded_artifact is artifact
        calls.append("load")
        raise RuntimeError("Reached model loading")

    monkeypatch.setattr(render_module, "upgrade_config", upgrade)
    monkeypatch.setattr(RenderableModel, "_load_model_and_upgrade", staticmethod(load_model))
    options: dict[str, Any] = {}
    if with_callback:
        options["before_model_load"] = before_model_load
    if override_split_size is not None:
        options["config_overrides"] = (f"system.max_split_size_mb={override_split_size}",)

    # Stop at the loader boundary; this regression needs no checkpoint or CUDA device.
    with pytest.raises(RuntimeError, match="Reached model loading"):
        RenderableModel.load_from_artifact(artifact, **options)

    assert calls == (["callback", "load"] if with_callback else ["load"])
    assert artifact.parsed_config["system"]["max_split_size_mb"] == 128


@pytest.mark.parametrize("neighbor_source", ["rangeview", "angle"])
@pytest.mark.parametrize("point_cloud", [False, True])
def test_template_filter_uses_sensor_angles_during_platform_rotation(neighbor_source, point_cloud):
    # The middle ray is a flying return. Platform rotation spreads the world rays
    # beyond the maximum neighbour gap, so using end-pose-compensated angles would
    # incorrectly keep it. Filtering must follow the original firing geometry.
    sensor_angles = torch.tensor([-0.2, 0.0, 0.2])
    firing_yaws = torch.tensor([0.0, 0.5, 1.0])

    def directions(angles):
        return torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), dim=1)

    end_yaw = firing_yaws[-1]
    end_inverse = torch.eye(4)
    end_inverse[:2, :2] = torch.stack(
        (torch.stack((end_yaw.cos(), end_yaw.sin())), torch.stack((-end_yaw.sin(), end_yaw.cos())))
    )
    bundle = SimpleNamespace(
        rendering_data=SimpleNamespace(
            rays=torch.cat((torch.zeros(3, 3), directions(sensor_angles + firing_yaws)), dim=1).reshape(1, 3, 1, 6),
            sensor_model_parameters=[None],
            unstructured_lidar_tiling=SimpleNamespace(directions=directions(sensor_angles)),
        ),
        T_nurec_sensor_end=end_inverse,
        model_elements=torch.zeros(3, 2),
    )
    model = RenderableModel(cast(Any, torch.nn.Linear(1, 1)))
    model._lidar_rendering_settings.enable_lidar_post_filter = True
    predicted = GaussiansCompositeReturn(
        rendered_lidar=GaussiansRenderReturn(distance=torch.tensor([10.0, 1.0, 10.0]), opacity=torch.ones(3))
    )
    method = model.render_lidar_frame_from_ray_bundle if point_cloud else model.render_lidar_ray_frame_from_ray_bundle
    with patch.object(model, "_lidar_rays_inference", return_value=predicted):
        frame = method(
            cast(LidarRayBundle, bundle),
            neighbor_source=neighbor_source,
            distance_filter_threshold=0.5,
            elevation_resolution_deg=1.0,
            azimuth_max_gap_deg=20.0,
        )

    if point_cloud:
        assert frame.point_positions.shape == (2, 3)
    else:
        torch.testing.assert_close(frame.ray_valid, torch.tensor([True, False, True]))
        torch.testing.assert_close(frame.ray_distances, predicted.rendered_lidar.distance)


def test_structured_bundle_keeps_rangeview_filter():
    bundle = SimpleNamespace(
        rendering_data=SimpleNamespace(
            rays=torch.zeros(1, 1, 3, 6),
            sensor_model_parameters=[object()],
            unstructured_lidar_tiling=None,
        ),
        T_nurec_sensor_end=torch.eye(4),
        model_elements=torch.zeros(3, 2),
    )
    model = RenderableModel(cast(Any, torch.nn.Linear(1, 1)))
    predicted = GaussiansCompositeReturn(
        rendered_lidar=GaussiansRenderReturn(distance=torch.ones(3), opacity=torch.ones(3))
    )
    with (
        patch.object(model, "_lidar_rays_inference", return_value=predicted),
        patch("nurec.render.render.angle_gradient_filter") as angle_filter,
        patch(
            "nurec.render.render.distance_based_filter", return_value=torch.tensor([False, True, False])
        ) as grid_filter,
    ):
        frame = model.render_lidar_ray_frame_from_ray_bundle(cast(LidarRayBundle, bundle), enable_distance_filter=True)

    grid_filter.assert_called_once()
    angle_filter.assert_not_called()
    torch.testing.assert_close(frame.ray_valid, torch.tensor([True, False, True]))


def test_camera_frames_preserve_resolved_actor_scope_per_view() -> None:
    """Resolve split IDs per exposure and retain explicit empty scopes in batch order."""
    import nurec.render.render_batch as module

    renderable = RenderableModel(cast(Any, object()))
    snapshots = [ActorsSnapshot.empty(scope_actor_ids=["parent"]), ActorsSnapshot.empty(scope_actor_ids=[])]
    resolved = [ActorsSnapshot.empty(scope_actor_ids=["child-a", "child-b"]), ActorsSnapshot.empty(scope_actor_ids=[])]
    requests = [
        CameraFrameRequest(
            camera_intrinsics=cast(Any, object()),
            camera_to_world=cast(Any, object()),
            resolution=(16, 8),
            actors_snapshot=snapshot,
            frame_start_us=10 + index * 20,
            frame_end_us=20 + index * 20,
        )
        for index, snapshot in enumerate(snapshots)
    ]
    options = CameraRenderOptions()
    with (
        mock.patch.object(module, "_require_camera_batch_model"),
        mock.patch.object(module, "_prepare_camera_ray_bundles", return_value=["view0", "view1"]),
        mock.patch.object(renderable, "_resolve_actors_snapshot_to_internal_tracks", side_effect=resolved) as resolve,
        mock.patch.object(renderable, "_edit_actors", side_effect=["edit0", "edit1"]) as edit,
        mock.patch.object(module, "_render_camera_ray_bundles", return_value=["frame0", "frame1"]) as render,
    ):
        assert renderable.render_camera_frames(requests, options) == ["frame0", "frame1"]
    assert resolve.call_args_list == [mock.call(snapshots[0], 10, 20), mock.call(snapshots[1], 30, 40)]
    assert edit.call_args_list == [mock.call(resolved[0], 10, 20), mock.call(resolved[1], 30, 40)]
    render.assert_called_once_with(
        renderable,
        ["view0", "view1"],
        ["edit0", "edit1"],
        options,
        actor_scope_track_ids=[["child-a", "child-b"], []],
    )


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (CameraRenderOptions(), RequestedOutputs(distance=False, extra_signals=False)),
        (CameraRenderOptions(distance_image=True), RequestedOutputs(distance=True, extra_signals=False)),
        (CameraRenderOptions(semantic_image=True), RequestedOutputs(distance=False, extra_signals=True)),
    ],
)
def test_camera_frames_forward_requested_outputs(options, expected) -> None:
    """Use the same output narrowing for the public scalar and batch camera APIs."""
    import nurec.render.render_batch as module

    model = mock.MagicMock()
    model.forward_camera_batch.return_value = [
        GaussiansCompositeReturn(rendered_cam=GaussiansRenderReturn(rgb=torch.zeros(1, 3), opacity=torch.ones(1)))
    ]
    model._camera_renderer.last_camera_batch_sizes = [1]
    renderable = SimpleNamespace(
        _model=model, autocast=nullcontext(), _camera_frame_from_rendered=mock.Mock(return_value="frame")
    )
    bundle = SimpleNamespace(
        frame_meta=FrameMeta(unique_sensor_idx=0, unique_frame_idx=-1, training_frame_idx=-1),
        rendering_data=object(),
    )
    with mock.patch.object(module, "ScopedTimer", return_value=nullcontext()):
        assert module._render_camera_ray_bundles(renderable, [bundle], [None], options, actor_scope_track_ids=[[]]) == [
            "frame"
        ]
    assert model.forward_camera_batch.call_args.kwargs["requested_camera_outputs"] == expected
    assert model.forward_camera_batch.call_args.kwargs["actor_scope_track_ids"] == [[]]
