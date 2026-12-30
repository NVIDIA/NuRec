# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import json
import tempfile
import unittest

from collections import OrderedDict
from dataclasses import replace
from typing import Optional, get_args

import hydra
import lietorch as lt
import numpy as np
import parameterized
import torch

from python.runfiles import runfiles
from scipy.spatial.transform import Rotation

import ncore.data

from ncore.data import ConcreteCameraModelParametersUnion
from nurec.config.nurec import NuRecConfig
from nurec.datasets import make as make_dataset
from nurec.datasets.ncore import NCOREDataSource
from nurec.utils.batch import RenderingData
from nurec.utils.tests import CommonTestCase
from nurec.utils.types import (
    AABB3D,
    CameraFrustum,
    FrameConversion,
    HalfClosedInterval,
    RigTrajectories,
    SceneContractor,
    TracksData,
)


RUNFILES = runfiles.Create()


class TestSerialization(unittest.TestCase):
    """Test to re-serialization of different datatypes"""

    def setUp(self):
        # load ncore dataset from dedicated config

        # initialize config to load dataset from test-data
        with hydra.initialize(version_base=None, config_path="testdata"):
            dataset_path = RUNFILES.Rlocation(
                "test_data_ncore_v4/cf5ff7f6-5c82-11ed-806f-00044bf655de_1667597307250262_1667597318349978_1667597307250262_1667597308250262.json"
            )

            # Ensure the path is a *quoted* string for Hydra compatibility with bazel's `~`-separated paths
            dataset_path_str = '"{0}"'.format(str(dataset_path))

            cfg = hydra.compose(
                config_name="ncore_ds",
                overrides=[
                    f"dataset.path={dataset_path_str}",
                    # faster initialization
                    "dataset.valid_measurements_method=EGO",
                ],
            )
            self.cfg = NuRecConfig.model_validate(cfg)

        # load the ncore data source
        self.datasource = make_dataset(self.cfg.dataset.name, self.cfg, split="train").get_datasource()

    @parameterized.parameterized.expand(itertools.product((False, True)))
    def test_rigtrajectories(self, add_rig_bbox: bool):
        """Test re-serialization of FrameConversion / RigTrajectories"""

        assert isinstance(self.datasource, NCOREDataSource)

        rig_trajectories_ref = self.datasource.get_rig_trajectories()

        if add_rig_bbox:
            # add a bbox to test (re-)serialization as the original data doesn't provide one
            rig_trajectories_ref.rig_trajectories[0].rig_bbox = ncore.data.BBox3.from_array(np.random.rand(9))

        # verify that sensor frame end timestamps are covered by T_rig_world_timestamps_us
        for rig_trajectory in rig_trajectories_ref.rig_trajectories:
            T_rig_world_time_range = HalfClosedInterval.from_series(rig_trajectory.T_rig_world_timestamps_us)

            for sensor_name, sensor_timestamps in {
                **rig_trajectory.cameras_frame_timestamps_us,
                **rig_trajectory.lidars_frame_timestamps_us,
            }.items():
                sensor_frame_ends = sensor_timestamps[:, 1]
                sensor_frame_end_time_range = HalfClosedInterval.from_series(sensor_frame_ends)

                self.assertTrue(
                    sensor_frame_end_time_range in T_rig_world_time_range,
                    msg=(
                        f"Rig-world calibration time range ({T_rig_world_time_range}) does not cover the sensor frame end "
                        f"timestamp range ({sensor_frame_end_time_range}) for sensor {sensor_name}."
                    ),
                )

        # check we actually loaded some non-trivial trajectory
        self.assertGreater(len(rig_trajectories_ref.rig_trajectories), 0)
        self.assertGreater(len(rig_trajectories_ref.camera_calibrations), 0)
        self.assertGreater(len(rig_trajectories_ref.lidar_calibrations), 0)

        # serialize to file
        with tempfile.NamedTemporaryFile(suffix=".json") as tmp_file:
            with open(tmp_file.name, "w") as outfile:
                json.dump(rig_trajectories_ref.to_dict(), outfile, indent=4, sort_keys=True)

            with open(tmp_file.name, "r") as infile:
                rig_trajectories_reload_dict = json.load(infile)

        # test de-serialization
        rig_trajectories_reload = RigTrajectories.from_dict(rig_trajectories_reload_dict)

        # make sure original / de-serialized data is the same
        self.assertDictEqual(rig_trajectories_ref.to_dict(), rig_trajectories_reload.to_dict())

        # make sure types are correctly deserialized
        self.assertTrue(
            type(next(iter(rig_trajectories_reload.camera_calibrations.values())).camera_model_parameters)
            in get_args(ConcreteCameraModelParametersUnion),
        )


class TestSeekOffset(TestSerialization):
    """Same as TestSerialization but with seek_offset_sec settings"""

    def setUp(self):
        # load ncore dataset from dedicated config

        # initialize config to load dataset from test-data
        with hydra.initialize(version_base=None, config_path="testdata"):
            dataset_path = RUNFILES.Rlocation(
                "test_data_ncore_v4/cf5ff7f6-5c82-11ed-806f-00044bf655de_1667597307250262_1667597318349978_1667597307250262_1667597308250262.json"
            )

            # Ensure the path is a *quoted* string for Hydra compatibility with bazel's `~`-separated paths
            dataset_path_str = '"{0}"'.format(str(dataset_path))

            cfg = hydra.compose(
                config_name="ncore_ds",
                overrides=[
                    f"dataset.path={dataset_path_str}",
                    "dataset.seek_offset_sec=0.15",
                    # faster initialization
                    "dataset.valid_measurements_method=EGO",
                ],
            )
            self.cfg = NuRecConfig.model_validate(cfg)

        # load the ncore data source
        self.datasource = make_dataset(self.cfg.dataset.name, self.cfg, split="train").get_datasource()


class TestFrameConversion(unittest.TestCase):
    def setUp(self):
        rotation_vector = np.array([0.1, 0.2, 0.3])
        self.R = Rotation.from_rotvec(rotation_vector).as_matrix()
        self.o = np.array([1.0, 2.0, 4.0])
        self.s = 0.02

    def _make_fc(self, dtype):
        """Build a FrameConversion at self.R / self.o / self.s with the given matrix dtype."""
        matrix = np.eye(4, dtype=dtype)
        matrix[:3, :3] = self.R
        matrix[:3, 3] = -self.o
        matrix[3, 3] = 1 / self.s
        return FrameConversion(matrix=matrix)

    @parameterized.parameterized.expand([(np.float32,), (np.float64,)])
    def test_transform_points(self, dtype):
        fc = self._make_fc(dtype)
        # Test forward transform
        src_points = np.array([[1.3, 3.2, 1.2], [-0.0, 1.0, -3.0]], dtype=dtype)
        tgt_points = fc.transform_points(src_points)
        exp_tgt_points = (src_points @ self.R.T - self.o.T) * self.s
        np.testing.assert_array_almost_equal(tgt_points, exp_tgt_points, decimal=6)

        # Test inverse transform
        exp_src_points = fc.inverse().transform_points(tgt_points)
        np.testing.assert_array_almost_equal(src_points, exp_src_points, decimal=5)

    @parameterized.parameterized.expand([(np.float32,), (np.float64,)])
    def test_transform_poses(self, dtype):
        fc = self._make_fc(dtype)
        R = Rotation.from_rotvec(np.array([0.2, -0.2, 0.5])).as_matrix()
        src_pose = np.eye(4, dtype=dtype)
        src_pose[:3, :3] = R
        src_pose[:3, 3] = np.array([2.0, -10, 3])
        exp_src_pose = fc.inverse().transform_poses(fc.transform_poses(src_pose))
        np.testing.assert_array_almost_equal(src_pose, exp_src_pose, decimal=5)

    @parameterized.parameterized.expand([(np.float32,), (np.float64,)])
    def test_dtype_property(self, dtype):
        """FrameConversion.dtype mirrors FrameConversion.matrix.dtype."""
        fc = self._make_fc(dtype)
        self.assertEqual(fc.dtype, np.dtype(dtype))
        self.assertEqual(fc.matrix.dtype, fc.dtype)

    def test_rejects_non_floating_dtype(self):
        """__post_init__ rejects non-floating matrix dtypes with a TypeError."""
        with self.assertRaises(TypeError):
            FrameConversion(matrix=np.eye(4, dtype=np.int32))

    @parameterized.parameterized.expand([(np.float32,), (np.float64,)])
    def test_get_transformation_matrices_dtype(self, dtype):
        """T and S returned by get_transformation_matrices match fc.dtype for both configured dtypes."""
        fc = self._make_fc(dtype)
        T, S = fc.get_transformation_matrices()
        self.assertEqual(T.dtype, fc.dtype)
        self.assertEqual(S.dtype, fc.dtype)

    @parameterized.parameterized.expand([(np.float32,), (np.float64,)])
    def test_inverse_preserves_dtype(self, dtype):
        """inverse() returns a FrameConversion with the same dtype as self."""
        fc = self._make_fc(dtype)
        inv = fc.inverse()
        self.assertEqual(inv.dtype, fc.dtype)
        self.assertEqual(inv.matrix.dtype, fc.dtype)

    @parameterized.parameterized.expand(list(itertools.product([np.float32, np.float64], [np.float32, np.float64])))
    def test_transform_poses_dtype_roundtrip(self, fc_dtype, input_dtype):
        """transform_poses must always return fc.dtype regardless of input dtype.

        This is the class's declared output-dtype contract (see FrameConversion.matrix docstring).

        Regression test for a latent dtype bug: when a downstream NCore dataset stores poses as
        float64 (allowed by the NCore v4 writer), PoseGraphInterpolator.evaluate_poses returns
        float64 poses that flow into FrameConversion.transform_poses. Previously numpy silently
        promoted the result to float64, which crashed downstream torch matmuls against float32
        LiDAR tensors with 'expected mat1 and mat2 to have the same dtype, but got: double != float'.
        """
        fc = self._make_fc(fc_dtype)

        # Single pose.
        src_pose = np.eye(4, dtype=input_dtype)
        src_pose[:3, 3] = np.array([2.0, -10.0, 3.0])
        out = fc.transform_poses(src_pose)
        self.assertEqual(out.dtype, fc.dtype)
        self.assertEqual(out.shape, (4, 4))

        # Batched input.
        src_poses = np.stack([src_pose, src_pose @ src_pose], axis=0)
        out_batched = fc.transform_poses(src_poses)
        self.assertEqual(out_batched.dtype, fc.dtype)
        self.assertEqual(out_batched.shape, (2, 4, 4))

    @parameterized.parameterized.expand(list(itertools.product([np.float32, np.float64], [np.float32, np.float64])))
    def test_transform_points_dtype_roundtrip(self, fc_dtype, input_dtype):
        """transform_points must always return fc.dtype regardless of input dtype."""
        fc = self._make_fc(fc_dtype)
        src_points = np.array([[1.3, 3.2, 1.2], [-0.0, 1.0, -3.0]], dtype=input_dtype)

        out = fc.transform_points(src_points)
        self.assertEqual(out.dtype, fc.dtype)
        self.assertEqual(out.shape, (2, 3))

        # Singular (3,) input.
        out_single = fc.transform_points(src_points[0])
        self.assertEqual(out_single.dtype, fc.dtype)
        self.assertEqual(out_single.shape, (3,))

    def test_float64_preserves_ecef_scale_precision(self):
        """Constructing an f64 FrameConversion preserves sub-micrometer round-trip precision at ECEF scale.

        Justifies the dtype knob: an ECEF-like source point (~earth radius, 6.378e6 m) held as f64
        and round-tripped through transform_points -> inverse().transform_points loses decimeters
        under an f32 FrameConversion (because the input is silently truncated to f32 at the ULP of
        2^-1 = 0.5 m at this magnitude) but stays sub-micrometer under an f64 FrameConversion. The
        NCore v4 writer accepts f64 poses, so future converters may emit them and this knob lets
        NuRec consume them end-to-end without losing precision.
        """
        ecef_origin = np.array([6.378e6, 1.2e5, 0.0])
        # True source point in f64, offset by a sub-metre amount that is below the f32 ULP at this magnitude.
        src_point_f64 = np.array([[ecef_origin[0] + 1.234, ecef_origin[1] + 5.678, 9.012]])

        def build(dtype):
            matrix = np.eye(4, dtype=dtype)
            matrix[:3, 3] = -ecef_origin
            return FrameConversion(matrix=matrix)

        fc32 = build(np.float32)
        fc64 = build(np.float64)

        # Feed the same f64 source into both pipelines. f32 fc truncates the input to f32 on entry.
        roundtrip32 = fc32.inverse().transform_points(fc32.transform_points(src_point_f64))
        roundtrip64 = fc64.inverse().transform_points(fc64.transform_points(src_point_f64))

        # Dtype contract: output dtype always matches fc.dtype.
        self.assertEqual(roundtrip32.dtype, np.dtype(np.float32))
        self.assertEqual(roundtrip64.dtype, np.dtype(np.float64))

        # Compare against the f64 ground truth (promote f32 result to f64 for the comparison).
        err32 = float(np.abs(roundtrip32.astype(np.float64) - src_point_f64).max())
        err64 = float(np.abs(roundtrip64 - src_point_f64).max())

        # Guard the test's own validity: f32 must actually lose precision here (~0.25 m is the expected
        # ULP at 6.378e6), otherwise the test would be vacuously true.
        self.assertGreater(err32, 1e-2, "float32 round-trip at ECEF scale should lose decimetres")
        self.assertLess(err64, 1e-6, "float64 round-trip at ECEF scale should stay sub-micrometer")


def _translation(x: float, y: float, z: float) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, 3] = (x, y, z)
    return matrix


class RigTrajectoriesLegacyKeyTest(unittest.TestCase):
    """`rig_trajectories.json` written before the rename spells the frame conversion `world_to_nre`."""

    @staticmethod
    def _minimal() -> dict:
        rt = RigTrajectories(
            T_world_base=torch.eye(4, dtype=torch.float64),
            world_to_nurec=FrameConversion(matrix=_translation(1.0, 2.0, 3.0)),
            rig_trajectories=[],
            camera_calibrations=OrderedDict(),
            lidar_calibrations=OrderedDict(),
        )
        return rt.to_dict()

    def test_writer_emits_new_key_only(self) -> None:
        d = self._minimal()
        self.assertIn("world_to_nurec", d)
        self.assertNotIn("world_to_nre", d)

    def test_reader_accepts_old_new_and_equal_duplicates(self) -> None:
        new = self._minimal()
        old = dict(new)
        old["world_to_nre"] = old.pop("world_to_nurec")
        both = dict(new)
        both["world_to_nre"] = new["world_to_nurec"]
        for name, d in {"old": old, "new": new, "both_equal": both}.items():
            with self.subTest(name):
                rt = RigTrajectories.from_dict(d)
                self.assertEqual(rt.to_dict(), new)
                self.assertEqual(rt.world_to_nurec.matrix[0, 3], 1.0)

    def test_reader_rejects_conflicting_duplicates(self) -> None:
        d = self._minimal()
        d["world_to_nre"] = FrameConversion(matrix=np.eye(4, dtype=np.float32)).to_dict()
        with self.assertRaisesRegex(ValueError, "world_to_nurec"):
            RigTrajectories.from_dict(d)


class TestSceneContractor(CommonTestCase):
    def setUp(self):
        self.aabb = AABB3D(torch.FloatTensor([2, 4, 3]), torch.FloatTensor([6, 5, 8]))

    @parameterized.parameterized.expand(
        [
            (None, False),
            (2.0, False),
            (float("inf"), False),
            (float("inf"), True),
        ]
    )
    def test_round_trip(self, degree: Optional[float], is_merf: bool):
        scene_contractor = SceneContractor(degree, self.aabb, is_merf=is_merf)
        points = 20 * torch.rand(100, 3) - 10  # points in [-10, 10]
        contracted_points = scene_contractor.to_contracted_space(points)
        if degree is not None:
            self.assertLessEqual(contracted_points.abs().max().item(), 1)

        points_round_trip = scene_contractor.from_contracted_space(contracted_points)
        self._compareTensor(points, points_round_trip, decimal=4)
        self._compareTensor(contracted_points, scene_contractor.to_contracted_space(points_round_trip), decimal=4)


class TestTracksData(CommonTestCase):
    @staticmethod
    def _make_tracks_data(
        *,
        tracks_packinfo: torch.Tensor | None = None,
        tracks_timestamps_us: torch.Tensor | None = None,
        max_positive_timestamp_gap_us: torch.Tensor | None = None,
        device: torch.device = torch.device("cuda"),
    ) -> TracksData:
        return TracksData(
            tracks_id=["track1", "track2"],
            tracks_label_class=["car", "car"],
            max_track_n_poses=1,
            tracks_packinfo=(
                torch.tensor([[0, 1], [1, 1]], dtype=torch.int32, device=device)
                if tracks_packinfo is None
                else tracks_packinfo
            ),
            tracks_poses=lt.SE3.Identity(2, device=device),
            tracks_timestamps_us=(
                torch.tensor([1, 2], dtype=torch.int64, device=device)
                if tracks_timestamps_us is None
                else tracks_timestamps_us
            ),
            tracks_flags=torch.tensor([1, 2], dtype=torch.int32, device=device),
            max_positive_timestamp_gap_us=(
                torch.zeros(2, dtype=torch.int64, device=device)
                if max_positive_timestamp_gap_us is None
                else max_positive_timestamp_gap_us
            ),
        )

    def test_empty_tracks_data(self):
        """Check if TracksData.empty() creates a valid object (i.e. __post_init__ does not raise an error)"""
        tracks_data = TracksData.empty(device=torch.device("cuda"))
        self.assertEqual(tracks_data.max_positive_timestamp_gap_us.shape, (0,))
        self.assertEqual(tracks_data.max_positive_timestamp_gap_us.dtype, torch.int64)

    def test_tracks_data_post_init(self):
        """Check if TracksData.__post_init__ validates data"""
        tracks_data = self._make_tracks_data()
        torch.testing.assert_close(
            tracks_data.max_positive_timestamp_gap_us,
            torch.tensor([0, 0], dtype=torch.int64, device=torch.device("cuda")),
        )

        # invalid tracks_packinfo
        with self.assertRaises(ValueError):
            self._make_tracks_data(
                tracks_packinfo=torch.tensor([[0, 1]], dtype=torch.int32, device=torch.device("cuda")),
            )

    def test_max_positive_timestamp_gap_validation(self):
        with self.assertRaisesRegex(ValueError, "must have shape"):
            self._make_tracks_data(
                max_positive_timestamp_gap_us=torch.zeros(1, dtype=torch.int64, device=torch.device("cuda")),
            )

        with self.assertRaisesRegex(ValueError, "must be of type torch.int64"):
            self._make_tracks_data(
                max_positive_timestamp_gap_us=torch.zeros(2, dtype=torch.int32, device=torch.device("cuda")),
            )

        with self.assertRaisesRegex(ValueError, "must be on the same device"):
            self._make_tracks_data(
                max_positive_timestamp_gap_us=torch.zeros(2, dtype=torch.int64, device=torch.device("cpu")),
            )

    def test_to_device_carries_max_positive_timestamp_gap(self):
        tracks_data = self._make_tracks_data(
            device=torch.device("cpu"),
            max_positive_timestamp_gap_us=torch.tensor([10, 20], dtype=torch.int64),
        )

        transferred = tracks_data.to_device(torch.device("cuda"))

        self.assertEqual(transferred.tracks_packinfo.dtype, torch.int32)
        self.assertEqual(transferred.tracks_timestamps_us.dtype, torch.int64)
        self.assertEqual(transferred.tracks_flags.dtype, torch.int32)
        self.assertEqual(transferred.max_positive_timestamp_gap_us.dtype, torch.int64)
        self.assertEqual(transferred.tracks_poses.dtype, torch.float32)
        self.assertEqual(transferred.tracks_packinfo.device.type, "cuda")
        torch.testing.assert_close(
            transferred.max_positive_timestamp_gap_us,
            torch.tensor([10, 20], dtype=torch.int64, device=torch.device("cuda")),
            rtol=0,
            atol=0,
        )


class TestTimestampLayout(unittest.TestCase):
    def test_batch_operations_preserve_only_compatible_layouts(self):
        """Batching and device transfers retain trusted image timestamp grouping."""
        frame = RenderingData(
            rays=torch.zeros(1, 3, 11, 6),
            sensor_model_parameters=[None],
            poses_tquat_startend=torch.zeros(1, 2, 7),
            timestamps_startend_us=torch.zeros(1, 2, dtype=torch.int64),
            timestamps_startend_us_cpu=torch.zeros(1, 2, dtype=torch.int64),
            rays_timestamps_us=torch.zeros(1, 3, 11, 1, dtype=torch.int64),
            rays_timestamp_layout="rows",
        )
        for layout in ("rows", "columns", "global", None):
            item = replace(frame, rays_timestamp_layout=layout)
            batch = RenderingData.collate_fn([item, item])
            self.assertEqual(batch.rays_timestamp_layout, layout)
            self.assertEqual(batch.to("cpu").rays_timestamp_layout, layout)
            self.assertEqual(batch[0].rays_timestamp_layout, layout)
        for layout in ("columns", "global", None):
            batch = RenderingData.collate_fn([frame, replace(frame, rays_timestamp_layout=layout)])
            self.assertIsNone(batch.rays_timestamp_layout)

        world_frame = replace(frame, rays_timestamp_layout="global")
        camera_frame = replace(world_frame, rays_in_camera_space=True)
        for item in (world_frame, camera_frame):
            batch = RenderingData.collate_fn([item, item])
            self.assertEqual(batch.rays_in_camera_space, item.rays_in_camera_space)
            self.assertEqual(batch.to("cpu").rays_in_camera_space, item.rays_in_camera_space)
            self.assertEqual(batch[0].rays_in_camera_space, item.rays_in_camera_space)
        for items in ((world_frame, camera_frame), (camera_frame, world_frame)):
            with self.assertRaisesRegex(ValueError, "Cannot collate camera-space and world-space rays"):
                RenderingData.collate_fn(list(items))


class TestCameraFrustum(unittest.TestCase):
    # Corner rays in the order the frustum expects: [0, h], [0, 0], [w, 0], [w, h].
    directions = torch.tensor([[-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0]])

    def test_accepts_parallel_near_and_far_planes(self):
        CameraFrustum(torch.cat([self.directions * 0.5, self.directions * 5.0]))

    def test_rejects_tilted_far_plane(self):
        # Far corners stay coplanar on the plane z = 5 + 0.5 x, which is not parallel to the near plane.
        far = self.directions * (5.0 / (1.0 - 0.5 * self.directions[:, :1]))
        with self.assertRaisesRegex(AssertionError, "not parallel"):
            CameraFrustum(torch.cat([self.directions * 0.5, far]))

    def test_batched_rejects_tilted_far_plane(self):
        far = self.directions * (5.0 / (1.0 - 0.5 * self.directions[:, :1]))
        corners = torch.stack(
            [torch.cat([self.directions * 0.5, self.directions * 5.0]), torch.cat([self.directions * 0.5, far])]
        )
        with self.assertRaisesRegex(AssertionError, "not parallel"):
            CameraFrustum.from_batched_corners(corners, torch.device("cpu"))
        (frustum,) = CameraFrustum.from_batched_corners(corners[:1], torch.device("cpu"))
        torch.testing.assert_close(frustum.normals, CameraFrustum(corners[0]).normals)

    def test_batched_faces_match_from_batched_corners(self):
        near, far = self.directions * 0.5, self.directions * 5.0
        corners = torch.stack([torch.cat([near, far]), torch.cat([near, far]) * 2.0 + torch.tensor([1.0, -3.0, 2.0])])
        face_points, normals = CameraFrustum.batched_faces(corners, torch.device("cpu"))
        # The single-frustum constructor computes its normals on its own, so it is an independent reference.
        frusta = [CameraFrustum(frustum_corners) for frustum_corners in corners]
        self.assertEqual(face_points.shape, (2, 6, 3))
        self.assertTrue(
            torch.equal(face_points, torch.stack([frustum.corners[frustum.planes[:, 0]] for frustum in frusta]))
        )
        self.assertTrue(torch.equal(normals, torch.stack([frustum.normals for frustum in frusta])))
        tilted = self.directions * (5.0 / (1.0 - 0.5 * self.directions[:, :1]))
        with self.assertRaisesRegex(AssertionError, "not parallel"):
            CameraFrustum.batched_faces(torch.stack([torch.cat([near, tilted])]), torch.device("cpu"))
        face_points, normals = CameraFrustum.batched_faces(torch.empty((0, 8, 3)), torch.device("cpu"))
        self.assertEqual((face_points.shape, normals.shape), ((0, 6, 3), (0, 6, 3)))

    def test_points_inside_blocks_covers_every_pair_once(self):
        corners = torch.cat([self.directions * 0.5, self.directions * 5.0]) + torch.tensor(
            [[[float(x), 0.0, 0.0]] for x in range(5)]
        )
        face_points, normals = CameraFrustum.batched_faces(corners, torch.device("cpu"))
        generator = torch.Generator().manual_seed(11)
        # The corners lie exactly on faces, the rest is scatter in and around the frusta.
        small = torch.cat([corners.reshape(-1, 3), torch.randn(60, 3, generator=generator) * 3])
        large = torch.cat([small, torch.randn(20000, 3, generator=generator) * 3])
        # One pair per block, point slices against one frustum, all points against two frusta, and the default.
        for points, max_pairs in [(small, 1), (small, 7), (large, 2 * len(large)), (large, 1 << 19)]:
            expected = torch.stack([CameraFrustum(c).points_in_frustum(points) for c in corners])
            hits = torch.zeros(expected.shape, dtype=torch.int64)
            inside_all = torch.zeros_like(expected)
            for frustum_slice, point_slice, inside in CameraFrustum.points_inside_blocks(
                points, face_points, normals, max_pairs=max_pairs
            ):
                self.assertLessEqual(inside.numel(), max_pairs)
                hits[frustum_slice, point_slice] += 1
                inside_all[frustum_slice, point_slice] = inside
            self.assertTrue((hits == 1).all())
            self.assertTrue(torch.equal(inside_all, expected))
            self.assertTrue(expected[:, : len(corners) * 8].any() and not expected.all())
        self.assertEqual(list(CameraFrustum.points_inside_blocks(small[:0], face_points, normals)), [])
        self.assertEqual(list(CameraFrustum.points_inside_blocks(small, face_points[:0], normals[:0])), [])

    def test_count_points_inside_matches_points_in_frustum(self):
        near, far = self.directions * torch.tensor([1.0, 1.0, 0.1]), self.directions * torch.tensor([3.0, 3.0, 5.0])
        # 150 frusta, so the frustum chunks of the default block size loop more than once.
        shifts = torch.tensor([[0.5 * x, float(y), 0.0] for x in range(-12, 13) for y in range(-3, 3)])
        corners = torch.cat([near, far]) + shifts[:, None, :]
        # Each near-face center lies exactly on a face and inside the others.
        face_centers = torch.tensor([0.0, 0.0, 0.1]) + shifts
        generator = torch.Generator().manual_seed(5)
        points = torch.cat([near, far, face_centers, torch.randn(20000, 3, generator=generator) * 4])
        # Just past the default 2^19 pairs per block, so a frustum's count adds up over two point blocks.
        many = torch.randn((1 << 19) + 1000, 3, generator=generator) * 4
        devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                frusta = [CameraFrustum(frustum_corners).to(device) for frustum_corners in corners]
                face_points, normals = CameraFrustum.batched_faces(corners, device)
                expected = torch.stack([frustum.points_in_frustum(points.to(device)).sum() for frustum in frusta])
                # Every frustum holds its own face center plus some scatter, so the boundary case and the bulk are both covered.
                self.assertTrue((expected > 1).all())
                counts = CameraFrustum.count_points_inside(points.to(device), face_points, normals)
                self.assertEqual(counts.dtype, torch.int64)
                self.assertTrue(torch.equal(counts, expected))
                expected_many = torch.stack(
                    [frustum.points_in_frustum(many.to(device)).sum() for frustum in frusta[:3]]
                )
                self.assertTrue((expected_many > 0).all())
                counts_many = CameraFrustum.count_points_inside(many.to(device), face_points[:3], normals[:3])
                self.assertTrue(torch.equal(counts_many, expected_many))
                no_points = CameraFrustum.count_points_inside(points[:0].to(device), face_points, normals)
                self.assertTrue(torch.equal(no_points, torch.zeros_like(expected)))
                no_frusta = CameraFrustum.count_points_inside(points.to(device), face_points[:0], normals[:0])
                self.assertEqual(no_frusta.shape, (0,))


class TestAABB3DContainedPointPairs(unittest.TestCase):
    """AABB3D.contained_point_pairs against the closed-box comparison of every (box, point) pair."""

    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])

    @staticmethod
    def expected(aabbs: AABB3D, points: torch.Tensor) -> set[tuple[int, int]]:
        finite = torch.isfinite(points).all(-1)
        inside = ((points[None] >= aabbs.blb[:, None]) & (points[None] <= aabbs.trf[:, None])).all(-1) & finite[None]
        return set(map(tuple, inside.nonzero().tolist()))

    def pairs(
        self, aabbs: AABB3D, points: torch.Tensor, cell_size_m: float, max_pairs: int, max_rows: int = 1 << 22
    ) -> set[tuple[int, int]]:
        blocks = list(aabbs.contained_point_pairs(points, cell_size_m, max_pairs=max_pairs, max_rows=max_rows))
        rows = torch.cat([torch.stack(block, -1) for block in blocks]).tolist() if blocks else []
        for box_idxs, point_idxs in blocks:
            self.assertEqual(box_idxs.device, points.device)
            self.assertEqual(point_idxs.device, points.device)
        self.assertEqual(len(rows), len(set(map(tuple, rows))), "a pair came out twice")
        return set(map(tuple, rows))

    def test_random_boxes_any_cell_size_block_size_and_row_count(self):
        generator = torch.Generator().manual_seed(0)
        centers = torch.rand(300, 3, generator=generator) * 40 - 20
        half_sizes = torch.rand(300, 3, generator=generator) * 3
        # Boxes with integer bounds, which sit on cell edges below.
        centers[:30], half_sizes[:30] = centers[:30].round(), half_sizes[:30].ceil()
        points = torch.rand(6000, 3, generator=generator) * 50 - 25
        # Points on box corners, where the closed comparison decides.
        # With the lowest point at -26, integer points and bounds also sit on cell edges for 1 m cells.
        corners = [centers[:100] - half_sizes[:100], centers[100:200] + half_sizes[100:200]]
        points = torch.cat([points, *corners, points[:200].round(), torch.full((1, 3), -26.0)])
        # Far but finite points, in no box, whose cell indices would overflow int64 without the clamp.
        # They sit past either end of the grid on x, and past the top on every axis, where the key holds three capped indices.
        far = [[1e15, 0.0, 0.0], [1e19, 0.0, 0.0], [-1e19, 0.0, 0.0], [1e15, 1e15, 1e15]]
        far_points = [torch.empty(0, 3)] + [torch.tensor([point]) for point in far]
        for device in self.devices:
            aabbs = AABB3D(blb=(centers - half_sizes).to(device), trf=(centers + half_sizes).to(device))
            expected = self.expected(aabbs, points.to(device))
            self.assertGreater(len(expected), 500)
            # Cells smaller than, about as large as and larger than the boxes, and a grid of one cell.
            # Blocks of 7 and 97 pairs (primes, so they don't line up with runs) split runs, 2^20 holds every pair at once.
            # Lookups of 1, 3 and 13 rows split a box's rows between lookups, 2^22 looks up every row at once.
            sweep = itertools.product(
                far_points,
                ((0.1, 97, 1 << 22), (1.0, 7, 13), (1.0, 1 << 20, 1 << 22), (3.0, 97, 3), (100.0, 1 << 20, 1)),
            )
            # Every lookup synchronizes the GPU, so CUDA runs one unsplit case with clamped far points.
            cases = sweep if device.type == "cpu" else [(far_points[-1], (1.0, 1 << 20, 1 << 22))]
            for far_point, (cell_size_m, max_pairs, max_rows) in cases:
                with self.subTest(
                    device=device,
                    far_point=far_point.tolist(),
                    cell_size_m=cell_size_m,
                    max_pairs=max_pairs,
                    max_rows=max_rows,
                ):
                    with_far = torch.cat([points, far_point]).to(device)
                    self.assertEqual(self.pairs(aabbs, with_far, cell_size_m, max_pairs, max_rows), expected)

    def test_box_covering_more_rows_than_one_lookup(self):
        generator = torch.Generator().manual_seed(1)
        points = torch.rand(3000, 3, generator=generator) * 10
        # One box around every point and a few small ones, with 0.05 m cells the big box alone covers about 200 x 200 rows.
        lo = torch.cat([torch.full((1, 3), -0.5), torch.rand(20, 3, generator=generator) * 9])
        hi = torch.cat([torch.full((1, 3), 10.5), lo[1:] + 1])
        for device in self.devices:
            aabbs = AABB3D(blb=lo.to(device), trf=hi.to(device))
            expected = self.expected(aabbs, points.to(device))
            self.assertGreater(len(expected), 3000)
            for max_rows in (997, 1 << 22):
                with self.subTest(device=device, max_rows=max_rows):
                    self.assertEqual(self.pairs(aabbs, points.to(device), 0.05, 1 << 20, max_rows), expected)

    def test_bounds_are_closed(self):
        lo, hi = torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[2.0, 4.0, 3.5]])
        just_out = torch.nextafter(lo, torch.full_like(lo, -torch.inf))
        points = torch.cat([lo, hi, just_out, torch.nextafter(hi, torch.full_like(hi, torch.inf)), (lo + hi) / 2])
        for device in self.devices:
            aabbs = AABB3D(blb=lo.to(device), trf=hi.to(device))
            self.assertEqual(self.pairs(aabbs, points.to(device), 0.5, 4), {(0, 0), (0, 1), (0, 4)})

    def test_degenerate_boxes_and_points(self):
        inf, nan = float("inf"), float("nan")
        points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [nan, 0.0, 0.0], [inf, 0.0, 0.0], [5.0, 5.0, 5.0]])
        lo = torch.tensor(
            [
                [1.0, 1.0, 1.0],  # zero-size box on a point
                [1.0, 1.0, 1.0],  # inverted box
                [nan, -1.0, -1.0],  # NaN bound
                [-inf, -inf, -inf],  # unbounded box, holds every finite point
                [10.0, 10.0, 10.0],  # past every point
                [-1.0, -1.0, -inf],  # unbounded on one axis only
                [-1.0, 3.0, -1.0],  # inverted on one axis only, within the points' bounds
                [-1.0, nan, -1.0],  # NaN bound on another axis
            ]
        )
        hi = torch.tensor(
            [
                [1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [inf, inf, inf],
                [11.0, 11.0, 11.0],
                [0.5, 0.5, inf],
                [2.0, 1.0, 2.0],
                [2.0, 2.0, 2.0],
            ]
        )
        for device in self.devices:
            aabbs = AABB3D(blb=lo.to(device), trf=hi.to(device))
            expected = {(0, 1), (3, 0), (3, 1), (3, 4), (5, 0)}
            self.assertEqual(self.expected(aabbs, points.to(device)), expected)
            self.assertEqual(self.pairs(aabbs, points.to(device), 0.5, 3), expected)

    def test_empty_inputs(self):
        box = AABB3D(blb=torch.zeros(1, 3), trf=torch.ones(1, 3))
        no_boxes = AABB3D(blb=torch.zeros(0, 3), trf=torch.zeros(0, 3))
        self.assertEqual(list(box.contained_point_pairs(torch.zeros(0, 3), 1.0, max_pairs=8, max_rows=8)), [])
        nan_points = torch.full((2, 3), float("nan"))
        self.assertEqual(list(box.contained_point_pairs(nan_points, 1.0, max_pairs=8, max_rows=8)), [])
        self.assertEqual(list(no_boxes.contained_point_pairs(torch.zeros(4, 3), 1.0, max_pairs=8, max_rows=8)), [])

    def test_rejects_bad_cell_size_block_size_and_row_count(self):
        box = AABB3D(blb=torch.zeros(1, 3), trf=torch.ones(1, 3))
        for cell_size_m in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "cell_size_m must be positive and finite"):
                list(box.contained_point_pairs(torch.zeros(1, 3), cell_size_m, max_pairs=8, max_rows=8))
        for max_pairs in (0, -1):
            with self.assertRaisesRegex(ValueError, "max_pairs must be positive"):
                list(box.contained_point_pairs(torch.zeros(1, 3), 1.0, max_pairs=max_pairs, max_rows=8))
        for max_rows in (0, -1):
            with self.assertRaisesRegex(ValueError, "max_rows must be positive"):
                list(box.contained_point_pairs(torch.zeros(1, 3), 1.0, max_pairs=8, max_rows=max_rows))
