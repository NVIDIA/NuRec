# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import random
import types
import unittest

from collections import defaultdict
from fractions import Fraction
from typing import Any, cast
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation

import nurec.datasets.utils as utils_module

from ncore.data import BBox3, FrameTimepoint, OpenCVPinholeCameraModelParameters, ShutterType
from ncore.impl.common import transformations as ncore_transformations
from ncore.sensors import camera_model_from_parameters
from nurec.config import ValidPixelsFrameMaskConfig, ValidPixelsSceneFlowConfig, ValidPixelsTrafficLightConfig
from nurec.config.dataset import CuboidTracksConfig
from nurec.datasets.tracks import CuboidTracks, TrackFlags
from nurec.datasets.utils import (
    _INSIDE_TRACKS_CELL_M,
    _INSIDE_TRACKS_MAX_PAIRS,
    _INSIDE_TRACKS_MAX_ROWS,
    BBox3Provider,
    PackedMask,
    _bbox_frames,
    _fma_float32,
    _points_inside_any_bbox,
    _points_to_box_frame,
    _transform_cuboid_observations_native,
    compute_camera_frustum_corners,
    compute_camera_visible_intervals_cuboid_tracks,
    compute_cameras_valid_pixels_frame_mask,
    compute_cuboid_tracks,
    compute_point_cloud_inside_tracks_mask,
    compute_points_outside_tracks,
    compute_valid_lidarpoints_trafficlight_cameravisible,
    compute_valid_pixels_ego,
    compute_valid_pixels_sceneflow,
    compute_valid_pixels_trafficlight,
    compute_visible_time_range_us,
    consolidate_cuboid_tracks,
    get_sampled_pixels,
)
from nurec.utils.batch import RectSubsampled, generate_grid_2d_indices
from nurec.utils.geometry import quat_to_so3_matrix, se3_matrix_to_se3
from nurec.utils.tests import float32_matmul_precision
from nurec.utils.types import AABB3D, CameraFrustum, FrameConversion, HalfClosedInterval, PointCloud


def _pixel_grid(width: int, height: int) -> np.ndarray:
    yy, xx = np.indices((height, width))
    return np.stack((xx, yy), axis=-1).reshape(-1, 2)


def test_get_sampled_pixels_returns_unstructured_pixels_unchanged() -> None:
    sampled = np.array([[1, 2], [3, 4]])

    pixels, half_pixel_offset = get_sampled_pixels(sampled, (6, 4), _pixel_grid(6, 4))

    assert pixels is sampled
    assert half_pixel_offset is False


@pytest.mark.parametrize(
    ("subsample_factor", "resolution", "crop_offset", "expected_pixels", "expected_half_pixel_offset"),
    [
        (
            2.0,
            (6, 4),
            (1, 0),
            [[2, 0], [4, 0], [2, 2], [4, 2]],
            True,
        ),
        (
            3.0,
            (6, 6),
            (0, 0),
            [[1, 1], [4, 1], [1, 4], [4, 4]],
            False,
        ),
    ],
)
def test_get_sampled_pixels_characterizes_structured_subsampling(
    subsample_factor: float,
    resolution: tuple[int, int],
    crop_offset: tuple[int, int],
    expected_pixels: list[list[int]],
    expected_half_pixel_offset: bool,
) -> None:
    width, height = resolution
    i, j = crop_offset
    sampled = RectSubsampled.from_subsample(
        original_width=width,
        original_height=height,
        width=2,
        height=2,
        i=i,
        j=j,
        subsample_factor=subsample_factor,
    )

    pixels, half_pixel_offset = get_sampled_pixels(sampled, resolution, _pixel_grid(width, height))

    np.testing.assert_array_equal(pixels, expected_pixels)
    assert half_pixel_offset is expected_half_pixel_offset


def test_get_sampled_pixels_rejects_non_integer_subsample_factor() -> None:
    sampled = RectSubsampled.from_subsample(
        original_width=6,
        original_height=3,
        width=2,
        height=2,
        subsample_factor=1.5,
    )

    with pytest.raises(AssertionError, match="must be an integer"):
        get_sampled_pixels(sampled, (6, 3), _pixel_grid(6, 3))


def test_get_sampled_pixels_rejects_mismatched_camera_resolution() -> None:
    sampled = RectSubsampled.from_subsample(
        original_width=6,
        original_height=4,
        width=3,
        height=2,
        subsample_factor=2.0,
    )

    with pytest.raises(AssertionError, match="does not match the camera resolution"):
        get_sampled_pixels(sampled, (8, 4), _pixel_grid(8, 4))


def test_get_sampled_pixels_rejects_unknown_sample_type() -> None:
    with pytest.raises(ValueError, match="Unexpected sampled pixels type"):
        get_sampled_pixels([], (6, 4), _pixel_grid(6, 4))  # type: ignore[arg-type]


@pytest.mark.parametrize("factor", [49, 93])
def test_get_sampled_pixels_preserves_integer_stride(factor: int) -> None:
    sampled = RectSubsampled.from_subsample(
        original_width=factor * 2, original_height=factor, width=2, height=1, subsample_factor=float(factor)
    )
    pixels, half_offset = get_sampled_pixels(sampled, (factor * 2, factor), _pixel_grid(factor * 2, factor))
    offset = (factor - 1) // 2
    np.testing.assert_array_equal(pixels, [[offset, offset], [factor + offset, offset]])
    assert not half_offset


class TestPackedMask(unittest.TestCase):
    def test_random(self):
        # make sure that random masks are packed / unpacked correctly
        NUM_RUNS = 20
        MAX_DIMS = 4
        MAX_SIZE = 5
        for n in range(NUM_RUNS):
            for d in range(MAX_DIMS):  # number of dimensions
                dims = [random.randrange(MAX_SIZE) for _ in range(d)]

                mask_ref = np.random.choice([True, False], size=dims)

                packed_mask = PackedMask(mask_ref)

                np.testing.assert_array_equal(mask_ref, packed_mask.unpacked())


class TestNativeCuboidAssociation(unittest.TestCase):
    def test_bbox_transforms_match_ncore_reference(self):
        rng = np.random.default_rng(7)
        bboxes = rng.normal(size=(16, 9)).astype(np.float32)
        bboxes[:, 3:6] = np.abs(bboxes[:, 3:6]) + 0.1
        bboxes[:4, 6:9] = np.array(
            [
                [0.3, np.pi / 2 - 1e-6, -0.7],
                [-1.2, -np.pi / 2 + 1e-6, 2.4],
                [np.pi - 1e-5, np.pi / 2, -np.pi + 1e-5],
                [-2.8, -np.pi / 2, 2.9],
            ],
            dtype=np.float32,
        )
        transforms = np.repeat(np.eye(4, dtype=np.float32)[None], len(bboxes), axis=0)
        transforms[:, :3, :3] = (
            Rotation.from_euler("xyz", rng.normal(size=(len(bboxes), 3))).as_matrix().astype(np.float32)
        )
        transforms[:, :3, 3] = rng.normal(size=(len(bboxes), 3))
        rig_valid = np.ones(len(bboxes), dtype=bool)

        expected = np.stack(
            [
                ncore_transformations.bbox_pose(ncore_transformations.transform_bbox(bbox, transform))
                for bbox, transform in zip(bboxes, transforms)
            ]
        )

        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            with self.subTest(device=device):
                keep, poses = _transform_cuboid_observations_native(
                    bboxes,
                    transforms,
                    transforms,
                    rig_valid,
                    track_min_centroid_rig_dist_m=0.0,
                    device=device,
                )
                np.testing.assert_array_equal(keep, np.ones(len(bboxes), dtype=bool))
                np.testing.assert_allclose(poses, expected, rtol=2e-6, atol=2e-6)

    def test_compute_cuboid_tracks_preserves_serialized_default_and_native_opt_out(self):
        """Filtering retains the caller's serialized/native observation representation."""
        cuboids_df = pd.DataFrame()
        tracks = object()
        params = CuboidTracksConfig(track_label_sources=None, track_min_centroid_rig_dist_m=0.0)

        with (
            patch("nurec.datasets.utils.compute_cuboid_df", return_value=cuboids_df) as compute_df,
            patch("nurec.datasets.utils.consolidate_cuboid_tracks", return_value={}),
            patch("nurec.datasets.utils.CuboidTracks.Factory.from_numpy", return_value=tracks),
        ):
            default_result = compute_cuboid_tracks(
                sequence_loader=Mock(),
                time_range_us=HalfClosedInterval(0, 1),
                cuboid_tracks_params=params,
                tqdm_disabled=True,
            )
            native_result = compute_cuboid_tracks(
                sequence_loader=Mock(),
                time_range_us=HalfClosedInterval(0, 1),
                cuboid_tracks_params=params,
                tqdm_disabled=True,
                serialize_observation=False,
            )

        assert default_result[0] is tracks
        assert default_result[1] is cuboids_df
        assert native_result[0] is tracks
        assert native_result[1] is cuboids_df
        assert compute_df.call_args_list[0].kwargs["serialize_observation"] is True
        assert compute_df.call_args_list[1].kwargs["serialize_observation"] is False

    def test_rig_distance_filter_preserves_nan_reference_behavior(self):
        bboxes = np.zeros((1, 9), dtype=np.float64)
        bboxes[0, 0] = np.nan
        transforms = np.eye(4, dtype=np.float64)[None]

        keep, _ = _transform_cuboid_observations_native(
            bboxes,
            transforms,
            transforms,
            np.ones(1, dtype=bool),
            track_min_centroid_rig_dist_m=1.0,
            device=torch.device("cpu"),
        )

        np.testing.assert_array_equal(keep, np.ones(1, dtype=bool))

    def test_consolidation_uses_bounded_cpu_batches_after_source_filtering(self):
        bbox = BBox3((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
        rows = [
            {
                "track_id": f"keep-{idx}",
                "timestamp_us": idx,
                "reference_frame_id": "sensor",
                "reference_frame_timestamp_us": idx,
                "bbox3": bbox,
                "class_id": "car",
                "source": types.SimpleNamespace(name="keep"),
                "source_version": None,
            }
            for idx in range(5)
        ]
        rows.extend(
            {
                "track_id": f"drop-{idx}",
                "timestamp_us": 100 + idx,
                "reference_frame_id": "sensor",
                "reference_frame_timestamp_us": 100 + idx,
                "bbox3": bbox,
                "class_id": "car",
                "source": types.SimpleNamespace(name="drop"),
                "source_version": None,
            }
            for idx in range(2)
        )
        sequence_loader = Mock()
        sequence_loader.pose_graph.evaluate_poses.side_effect = lambda _source, target, _timestamp: (
            np.eye(4, dtype=np.float64) if target == "world" else (_ for _ in ()).throw(KeyError(target))
        )
        batch_calls = []

        def transform_spy(*args, **kwargs):
            batch_calls.append((len(args[0]), kwargs["device"]))
            return _transform_cuboid_observations_native(*args, **kwargs)

        with (
            patch(
                "nurec.datasets.utils.ncore.data.CuboidTrackObservation",
                side_effect=lambda **kwargs: types.SimpleNamespace(**kwargs),
            ),
            patch("nurec.datasets.utils._transform_cuboid_observations_native", side_effect=transform_spy),
        ):
            tracks = consolidate_cuboid_tracks(
                cuboids_df=pd.DataFrame.from_records(rows),
                sequence_loader=sequence_loader,
                track_label_sources=["keep"],
                track_min_centroid_rig_dist_m=0.0,
                T_world_world_base=None,
                tqdm_disabled=True,
                association_batch_size=2,
            )

        assert [batch_size for batch_size, _ in batch_calls] == [2, 2, 1]
        assert all(device == torch.device("cpu") for _, device in batch_calls)
        assert set(tracks) == {f"keep-{idx}" for idx in range(5)}


class TestComputeFunctions(unittest.TestCase):
    def generate_mask(self):
        self.camera_name = "dummy_camera_name"
        self.lidar_name = "dummy_lidar_name"
        self.dims = (16, 20)
        self.num_lidar_points = 200
        self.mask_ref = np.random.choice([True, False], size=self.dims)
        self.packed_mask = PackedMask(self.mask_ref)
        self.num_frames = 2

    def test_compute_valid_pixels_ego(self):
        self.generate_mask()

        masks = compute_valid_pixels_ego(
            camera_frame_ranges={self.camera_name: range(self.num_frames)},
            cameras_valid_pixels_ego_masks={self.camera_name: self.packed_mask},
        )

        assert len(masks[self.camera_name]) == self.num_frames

        for i in range(self.num_frames):
            np.testing.assert_array_equal(self.mask_ref, masks[self.camera_name][i].unpacked())

    def test_compute_cameras_valid_pixels_frame_mask(self):
        self.generate_mask()

        base_mask = np.random.choice([True, False], size=self.dims)
        tree_mask = np.random.choice([True, False], size=self.dims)
        n_dilation_iterations = 2
        config = ValidPixelsFrameMaskConfig(
            n_dilation_iterations=n_dilation_iterations,
            classes=["road", "trees"],
        )

        def get_frame_generic_data(continuous_frame_index: int, name: str) -> np.ndarray:
            if name == "trees":
                return tree_mask
            return base_mask

        camera_sensor = Mock()
        camera_sensor.get_frame_generic_data = get_frame_generic_data

        masks = compute_valid_pixels_ego(
            camera_frame_ranges={self.camera_name: range(self.num_frames)},
            cameras_valid_pixels_ego_masks={self.camera_name: self.packed_mask},
        )

        masks = compute_cameras_valid_pixels_frame_mask(
            camera_sensors={self.camera_name: camera_sensor},
            camera_frame_ranges={self.camera_name: range(self.num_frames)},
            valid_pixels_frame_mask_params=config,
            cameras_frame_valid_pixels_masks=masks,
            tqdm_disabled=False,
        )

        # combine & dilate masks
        include_mask = np.logical_or(base_mask, tree_mask)
        exclude_mask = ndimage.binary_dilation(
            np.logical_not(include_mask),
            iterations=n_dilation_iterations,
        )
        include_mask = np.logical_not(exclude_mask)

        for i in range(self.num_frames):
            np.testing.assert_array_equal(self.mask_ref & include_mask, masks[self.camera_name][i].unpacked())

    def test_compute_valid_pixels_sceneflow(self):
        self.generate_mask()

        masks = compute_valid_pixels_ego(
            camera_frame_ranges={self.camera_name: range(self.num_frames)},
            cameras_valid_pixels_ego_masks={self.camera_name: self.packed_mask},
        )

        flow = np.zeros(self.dims, np.float32)
        flow[1:3, 2:5] = 5.0
        # This area will be dilated and undilated
        # 0 0 0 0 0 0 0 ...
        # 0 0 1 1 1 0 0 ...
        # 0 0 1 1 1 0 0 ...
        # 0 0 0 0 0 0 0 ...
        # After that it changes to this:
        mask_copy = self.mask_ref.copy()
        mask_copy[2:4, 2:6] = False
        # 0 0 0 0 0 0 0 ...
        # 0 0 0 0 0 0 0 ...
        # 0 0 1 1 1 1 0 ...
        # 0 0 1 1 1 1 0 ...
        # 0 0 0 0 0 0 0 ...

        aux_loader = Mock()
        aux_loader.get_scene_flow_magnitude = lambda camera_id, timestamp: flow
        camera_sensor = Mock()
        camera_sensor.get_frame_timestamp_us = lambda x: x * 33333
        camera_model = Mock()
        camera_model.resolution = torch.tensor([self.dims[1], self.dims[0]], dtype=torch.int32)
        frame_range = range(self.num_frames)
        valid_pixels_scene_flow_config = ValidPixelsSceneFlowConfig(
            flow_min_speed_ms=0.1,
            flow_dilate_radius=1,
            flow_downsample_scale=2,
        )

        masks = compute_valid_pixels_sceneflow(
            aux_loader,
            camera_sensors={self.camera_name: camera_sensor},
            camera_models={self.camera_name: camera_model},
            camera_frame_ranges={self.camera_name: frame_range},
            valid_pixels_scene_flow_config=valid_pixels_scene_flow_config,
            cameras_frame_valid_pixels_masks=masks,
        )

        for i in range(self.num_frames):
            np.testing.assert_array_equal(mask_copy, masks[self.camera_name][i].unpacked())

    def test_compute_valid_pixels_trafficlight(self):
        self.generate_mask()

        masks = compute_valid_pixels_ego(
            camera_frame_ranges={self.camera_name: range(self.num_frames)},
            cameras_valid_pixels_ego_masks={self.camera_name: self.packed_mask},
        )

        class_ids = [0, 16, 20]
        trafficlight_class_id = 16
        semantic_segmentation = np.random.choice(class_ids, size=self.dims)

        aux_loader = Mock()
        # Semantic Segmentation is a PILImage.Image of class ids
        aux_loader.get_semantic_segmentation = lambda c, t: Image.fromarray(semantic_segmentation.astype(np.uint8))

        camera_sensor = Mock()
        camera_sensor.get_frame_timestamp_us = lambda frame_idx: 33333 * frame_idx
        camera_frame_range = range(self.num_frames)
        valid_pixels_traffic_light_params = ValidPixelsTrafficLightConfig(seg_dilate_radius=1)

        masks = compute_valid_pixels_trafficlight(
            aux_loader,
            camera_sensors={self.camera_name: camera_sensor},
            camera_frame_ranges={self.camera_name: camera_frame_range},
            valid_pixels_traffic_light_params=valid_pixels_traffic_light_params,
            sensor_trafficlight_class_ids={self.camera_name: trafficlight_class_id},
            cameras_frame_valid_pixels_masks=masks,
            tqdm_disabled=False,
        )

        for i in range(self.num_frames):
            light_mask = semantic_segmentation == trafficlight_class_id
            assert np.all(np.logical_not(masks[self.camera_name][i].unpacked()[light_mask]))

    def test_compute_valid_lidarpoints_trafficlight_cameravisible(self):
        self.generate_mask()

        class_ids = [0, 16, 20]
        trafficlight_class_id = 16
        semantic_segmentation = np.random.choice(class_ids, size=(self.num_lidar_points,))
        visibility_mask = np.random.choice([True, False], size=(self.num_lidar_points,))

        aux_loader = Mock()
        aux_loader.get_lidar_semantic_segmentation = lambda lidar_id, frame_timestamps_us: semantic_segmentation
        aux_loader.get_lidar_camera_visibility = lambda lidar_id, frame_timestamps_us, camera_ids: {
            self.camera_name: visibility_mask
        }

        all_camera_ids = [self.camera_name]

        lidar_sensor = Mock()
        lidar_sensor.get_frame_timestamp_us.side_effect = lambda frame_idx: 100000 * frame_idx
        out_of_range_sensor = Mock()

        masks: dict[str, dict[int, PackedMask]] = defaultdict(dict)

        masks = compute_valid_lidarpoints_trafficlight_cameravisible(
            aux_loader,
            lidar_sensors={self.lidar_name: lidar_sensor, "outside": out_of_range_sensor},
            all_camera_ids=all_camera_ids,
            lidar_frame_ranges={self.lidar_name: range(1, 2), "outside": range(0)},
            sensor_trafficlight_class_ids={self.lidar_name: trafficlight_class_id},
            lidars_frame_valid_points_masks=masks,
            tqdm_disabled=False,
        )

        assert set(masks[self.lidar_name]) == {1}
        assert not masks["outside"]
        out_of_range_sensor.get_frame_timestamp_us.assert_not_called()
        expected_result = np.logical_and(semantic_segmentation != trafficlight_class_id, visibility_mask)
        np.testing.assert_array_equal(expected_result, masks[self.lidar_name][1].unpacked())

    def test_compute_points_outside_tracks(self):
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

        # Case 1: all points outside (zero-sized box)
        tracks_all_outside = [BBox3((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))]
        with self.subTest("all_outside"):
            outside_mask, cuboid_T, track_dim = compute_points_outside_tracks(
                points,
                tracks_all_outside,
                [0.0, 0.0, 0.0],
            )
            np.testing.assert_array_equal(outside_mask.cpu().numpy(), np.array([True, True, True, True]))
            assert cuboid_T.shape == (1, 4, 4) or cuboid_T.shape == (4, 4)
            np.testing.assert_allclose(track_dim.cpu().numpy(), np.array([[0.0, 0.0, 0.0]], dtype=np.float32))

        # Case 2: all points inside (large box)
        tracks_all_inside = [BBox3((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), (0.0, 0.0, 0.0))]
        with self.subTest("all_inside"):
            outside_mask, cuboid_T, track_dim = compute_points_outside_tracks(
                points,
                tracks_all_inside,
                [0.0, 0.0, 0.0],
            )
            np.testing.assert_array_equal(outside_mask.cpu().numpy(), np.array([False, False, False, False]))
            assert cuboid_T.shape == (1, 4, 4) or cuboid_T.shape == (4, 4)
            np.testing.assert_allclose(track_dim.cpu().numpy(), np.array([[10.0, 10.0, 10.0]], dtype=np.float32))

        # Case 3: some points outside (box size 2, half-extent 1)
        tracks_some_outside = [BBox3((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), (0.0, 0.0, 0.0))]
        with self.subTest("some_outside"):
            outside_mask, cuboid_T, track_dim = compute_points_outside_tracks(
                points,
                tracks_some_outside,
                [0.0, 0.0, 0.0],
            )
            np.testing.assert_array_equal(outside_mask.cpu().numpy(), np.array([False, False, True, True]))
            assert cuboid_T.shape == (1, 4, 4) or cuboid_T.shape == (4, 4)
            np.testing.assert_allclose(track_dim.cpu().numpy(), np.array([[2.0, 2.0, 2.0]], dtype=np.float32))

        # Float64 points get the float32 test too, the first two reach it inside the box
        with self.subTest("float64_points"):
            outside_mask = compute_points_outside_tracks(
                points.astype(np.float64), tracks_some_outside, [0.0, 0.0, 0.0]
            )[0]
            np.testing.assert_array_equal(outside_mask.cpu().numpy(), np.array([False, False, True, True]))

        # Padding increases box; with extent 3 (half-extent 1.5), x=2 remains outside and x=3 remains outside
        with self.subTest("some_outside_with_padding"):
            outside_mask_padded, _, track_dim_padded = compute_points_outside_tracks(
                points,
                tracks_some_outside,
                [3.0, 3.0, 3.0],
            )
            np.testing.assert_array_equal(outside_mask_padded.cpu().numpy(), np.array([False, False, False, True]))
            np.testing.assert_allclose(track_dim_padded.cpu().numpy(), np.array([[5.0, 5.0, 5.0]], dtype=np.float32))

    def test_compute_points_outside_tracks_preserves_bbox_property_error(self):
        class MissingBBox:
            @property
            def bbox3(self) -> BBox3:
                raise AttributeError("bbox3 is unavailable")

        labels: list[BBox3Provider] = [MissingBBox()]
        with self.assertRaisesRegex(AttributeError, "bbox3 is unavailable"):
            compute_points_outside_tracks(
                np.zeros((1, 3), dtype=np.float32),
                labels,
                [0.0, 0.0, 0.0],
            )

    def test_compute_points_outside_tracks_rejects_unsupported_labels(self):
        with self.assertRaisesRegex(TypeError, "unsupported bbox_label type"):
            compute_points_outside_tracks(
                np.zeros((1, 3), dtype=np.float32),
                [object()],  # type: ignore[list-item]
                [0.0, 0.0, 0.0],
            )

    def test_compute_point_cloud_inside_tracks_mask(self):
        # Build a simple point cloud on CUDA to match implementation device
        points = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
            device="cuda",
        )
        pc = PointCloud(xyz_start=points.clone(), xyz_end=points.clone())

        time_range_us = HalfClosedInterval(0, 200000)

        def make_cuboid_tracks(
            center_xyz: tuple[float, float, float],
            dims_lwh: tuple[float, float, float],
            euler_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ) -> CuboidTracks:
            # Two identical poses to satisfy Tracks.Factory requirement (>=2 poses per track)
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = Rotation.from_euler("xyz", euler_xyz_deg, degrees=True).as_matrix()
            T[:3, 3] = np.array(center_xyz, dtype=np.float32)
            poses = np.stack([T, T], axis=0).astype(np.float32)
            timestamps = np.array([0, 100000], dtype=np.int64)
            return CuboidTracks.Factory.from_numpy(
                tracks_id=["track_0"],
                tracks_poses=[poses],
                tracks_timestamps_us=[timestamps],
                tracks_label_class=["car"],
                tracks_flags=[TrackFlags.DYNAMIC],
                cuboids_dims=[np.array(dims_lwh, dtype=np.float32)],
            )

        with self.subTest("no_dynamic_tracks"):
            mask = compute_point_cloud_inside_tracks_mask(
                pc,
                time_range_us=time_range_us,
                cuboidtracks_dynamic=CuboidTracks.Factory.empty(),
                track_padding_m=[0.0, 0.0, 0.0],
            )
            torch.testing.assert_close(
                mask, torch.tensor([False, False, False, False], dtype=torch.bool, device="cuda")
            )

        # Case 1: all points outside tracks => all False
        with self.subTest("all_outside"):
            cuboidtracks_dynamic = make_cuboid_tracks(center_xyz=(10.0, 0.0, 0.0), dims_lwh=(1.0, 1.0, 1.0))
            mask = compute_point_cloud_inside_tracks_mask(
                pc,
                time_range_us=time_range_us,
                cuboidtracks_dynamic=cuboidtracks_dynamic,
                track_padding_m=[0.0, 0.0, 0.0],
            )
            torch.testing.assert_close(
                mask, torch.tensor([False, False, False, False], dtype=torch.bool, device="cuda")
            )

        # Case 2: all points inside tracks => all True
        with self.subTest("all_inside"):
            cuboidtracks_dynamic = make_cuboid_tracks(center_xyz=(1.5, 0.0, 0.0), dims_lwh=(10.0, 10.0, 10.0))
            mask = compute_point_cloud_inside_tracks_mask(
                pc,
                time_range_us=time_range_us,
                cuboidtracks_dynamic=cuboidtracks_dynamic,
                track_padding_m=[0.0, 0.0, 0.0],
            )
            torch.testing.assert_close(mask, torch.tensor([True, True, True, True], dtype=torch.bool, device="cuda"))

        # Case 3: mixed outside/inside => some False, some True
        with self.subTest("some_inside"):
            # Box of length 2 centered at 0.5 covers x in [-0.5, 1.5] -> points 0 and 1 inside
            cuboidtracks_dynamic = make_cuboid_tracks(center_xyz=(0.5, 0.0, 0.0), dims_lwh=(2.0, 2.0, 2.0))
            mask = compute_point_cloud_inside_tracks_mask(
                pc,
                time_range_us=time_range_us,
                cuboidtracks_dynamic=cuboidtracks_dynamic,
                track_padding_m=[0.0, 0.0, 0.0],
            )
            torch.testing.assert_close(mask, torch.tensor([True, True, False, False], dtype=torch.bool, device="cuda"))

        # Case 4: the cuboid follows the track heading
        with self.subTest("rotated_track"):
            heading_points = torch.tensor(
                [
                    [0.0, 2.0, 0.0],
                    [0.0, -2.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [0.0, 0.0, 2.0],
                ],
                dtype=torch.float32,
                device="cuda",
            )
            pc_heading = PointCloud(xyz_start=heading_points.clone(), xyz_end=heading_points.clone())
            # A long, thin box turned 90 degrees about z lies along the y axis
            cuboidtracks_dynamic = make_cuboid_tracks(
                center_xyz=(0.0, 0.0, 0.0), dims_lwh=(6.0, 1.0, 1.0), euler_xyz_deg=(0.0, 0.0, 90.0)
            )
            mask = compute_point_cloud_inside_tracks_mask(
                pc_heading,
                time_range_us=time_range_us,
                cuboidtracks_dynamic=cuboidtracks_dynamic,
                track_padding_m=[0.0, 0.0, 0.0],
            )
            torch.testing.assert_close(mask, torch.tensor([True, True, False, False], dtype=torch.bool, device="cuda"))

        # Case 5: heading and tilt combine in ncore's "xyz" Euler order
        with self.subTest("tilted_rotated_track"):
            d = 2.0**0.5
            center = (5.0, -3.0, 1.0)
            tilted_points = torch.tensor(
                [
                    [0.0, d, -d],
                    [0.0, -d, d],
                    [0.0, d, d],
                    [0.0, 2.0, 0.0],
                    [2.0, 0.0, 0.0],
                ],
                dtype=torch.float32,
                device="cuda",
            ) + torch.tensor(center, device="cuda")
            pc_tilted = PointCloud(xyz_start=tilted_points.clone(), xyz_end=tilted_points.clone())
            # Turned 45 degrees about y, then 90 degrees about z, the long axis lies along (0, 1, -1)
            cuboidtracks_dynamic = make_cuboid_tracks(
                center_xyz=center, dims_lwh=(6.0, 1.0, 1.0), euler_xyz_deg=(0.0, 45.0, 90.0)
            )
            mask = compute_point_cloud_inside_tracks_mask(
                pc_tilted,
                time_range_us=time_range_us,
                cuboidtracks_dynamic=cuboidtracks_dynamic,
                track_padding_m=[0.0, 0.0, 0.0],
            )
            torch.testing.assert_close(
                mask, torch.tensor([True, True, False, False, False], dtype=torch.bool, device="cuda")
            )

        # Case 6: boxes away from the origin with three non-zero angles, the points placed through the track pose itself
        box_frame_points = np.array(
            [
                [2.5, 0.0, 0.0],
                [-2.5, 0.0, 0.0],
                [2.5, 0.4, -0.4],
                [3.2, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, -2.0, 0.0],
                [0.0, 0.0, 2.0],
                [0.0, 0.0, -2.0],
            ]
        )
        expected_inside = [True, True, True, False, False, False, False, False]
        for center, euler_xyz_deg in [
            ((5.0, -3.0, 1.0), (20.0, -35.0, 110.0)),
            ((-40.0, 25.0, -2.0), (-160.0, 50.0, -75.0)),
            ((12.0, 60.0, 3.0), (100.0, 15.0, 200.0)),
        ]:
            with self.subTest("general_pose", center=center, euler_xyz_deg=euler_xyz_deg):
                box_to_world = Rotation.from_euler("xyz", euler_xyz_deg, degrees=True).as_matrix()
                world_points = torch.tensor(
                    box_frame_points @ box_to_world.T + np.array(center), dtype=torch.float32, device="cuda"
                )
                mask = compute_point_cloud_inside_tracks_mask(
                    PointCloud(xyz_start=world_points.clone(), xyz_end=world_points.clone()),
                    time_range_us=time_range_us,
                    cuboidtracks_dynamic=make_cuboid_tracks(
                        center_xyz=center, dims_lwh=(6.0, 1.0, 1.0), euler_xyz_deg=euler_xyz_deg
                    ),
                    track_padding_m=[0.0, 0.0, 0.0],
                )
                torch.testing.assert_close(mask, torch.tensor(expected_inside, dtype=torch.bool, device="cuda"))

        # Case 7: semantic class restriction - only test specified classes
        with self.subTest("semantic_class_restriction"):
            # Create point cloud with semantic classes: [0=dynamic, 1=static, 0=dynamic, 1=static]
            semantic_class_id = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device="cuda")
            pc_semantic = PointCloud(
                xyz_start=points.clone(), xyz_end=points.clone(), semantic_class_id=semantic_class_id
            )
            # All points are geometrically inside the track
            cuboidtracks_dynamic = make_cuboid_tracks(center_xyz=(1.5, 0.0, 0.0), dims_lwh=(10.0, 10.0, 10.0))
            mask = compute_point_cloud_inside_tracks_mask(
                pc_semantic,
                time_range_us=time_range_us,
                cuboidtracks_dynamic=cuboidtracks_dynamic,
                track_padding_m=[0.0, 0.0, 0.0],
                restrict_to_class_ids=[0],  # Only test class 0 (dynamic)
            )
            # Only points with class 0 are tested and marked as inside; class 1 always False
            torch.testing.assert_close(mask, torch.tensor([True, False, True, False], dtype=torch.bool, device="cuda"))


def _cuboid_tracks(poses: list[np.ndarray], dims: list[np.ndarray], starts_us: list[int] | None = None) -> CuboidTracks:
    """One track per pose array, its poses 100 ms apart from its start time (t = 0 by default)."""
    starts_us = [0] * len(poses) if starts_us is None else starts_us
    return CuboidTracks.Factory.from_numpy(
        tracks_id=[f"track_{i}" for i in range(len(poses))],
        tracks_poses=[track_poses.astype(np.float32) for track_poses in poses],
        tracks_timestamps_us=[
            start_us + np.arange(len(track_poses), dtype=np.int64) * 100_000
            for start_us, track_poses in zip(starts_us, poses)
        ],
        tracks_label_class=["car"] * len(poses),
        tracks_flags=[TrackFlags.DYNAMIC] * len(poses),
        cuboids_dims=[np.asarray(track_dims, dtype=np.float32) for track_dims in dims],
    )


def _random_tracks(
    rng: np.random.Generator, n_tracks: int, n_poses: int, center_m: float, starts_us: list[int] | None = None
) -> CuboidTracks:
    """Car-like tracks around (center_m, center_m, 0) that turn, drift and tilt a little from pose to pose."""
    poses, dims = [], []
    for _ in range(n_tracks):
        track_poses = np.tile(np.eye(4), (n_poses, 1, 1))
        heading = rng.uniform(-np.pi, np.pi) + np.cumsum(rng.normal(0, 0.1, n_poses))
        tilt = rng.normal(0, 0.05, (n_poses, 2))
        track_poses[:, :3, :3] = Rotation.from_euler("ZYX", np.column_stack([heading, tilt])).as_matrix()
        start = np.array([center_m, center_m, 0.0]) + rng.uniform(-15, 15, 3) * [1, 1, 0.1]
        track_poses[:, :3, 3] = start + np.cumsum(rng.normal(0, 0.7, (n_poses, 3)) * [1, 1, 0.05], axis=0)
        poses.append(track_poses)
        dims.append(rng.uniform([1.0, 0.8, 1.2], [6.0, 2.5, 2.5]))
    return _cuboid_tracks(poses, dims, starts_us)


def _per_pose_labels(tracks: CuboidTracks, time_range_us: HalfClosedInterval) -> list[BBox3]:
    """One ncore BBox3 per track pose in the time range, its rotation the "xyz" Euler angles compute_point_cloud_inside_tracks_mask builds."""
    poses = tracks.tracks_poses.vec()
    centroids = poses[:, :3].cpu().numpy().astype(float)
    rotations = Rotation.from_quat(poses[:, 3:].cpu().numpy()).as_euler("xyz")
    dims = tracks.cuboids_dims.cpu().numpy().astype(float)
    timestamps_us = tracks.tracks_timestamps_us.cpu().numpy()
    labels = []
    for track_idx, (start, n_poses) in enumerate(tracks.tracks_packinfo.cpu().numpy()):
        for pose_idx in range(start, start + n_poses):
            if time_range_us.start <= timestamps_us[pose_idx] < time_range_us.end:
                labels.append(BBox3(tuple(centroids[pose_idx]), tuple(dims[track_idx]), tuple(rotations[pose_idx])))
    return labels


def _points_around_boxes(labels: list[BBox3], padding_m: list[float]) -> torch.Tensor:
    """World points on and within a few float32 roundings of every face, edge and corner of the padded boxes."""
    cuboid_to_world, _, track_dims = _bbox_frames(np.stack([label.to_array() for label in labels]), padding_m)
    transforms, half_dims = cuboid_to_world.double().cpu(), track_dims.double().cpu() / 2
    directions = torch.tensor(list(itertools.product([-1.0, 0.0, 1.0], repeat=3)), dtype=torch.float64)
    scales = 1 + torch.tensor([-1e-5, -1e-6, -1e-7, 0.0, 1e-7, 1e-6, 1e-5], dtype=torch.float64)
    local = directions[None, :, None, :] * scales[None, None, :, None] * half_dims[:, None, None, :]
    world = torch.einsum("bij,bpsj->bpsi", transforms[:, :3, :3], local) + transforms[:, None, None, :3, 3]
    return world.reshape(-1, 3).float()


def _outside_by_sgemm(points: torch.Tensor, labels: list[BBox3], padding_m: list[float]) -> torch.Tensor:
    """The per-label test as a matmul, ncore's transform_point_cloud as a plain float32 sgemm then the open-box test."""
    _, world_to_cuboid, track_dims = _bbox_frames(np.stack([label.to_array() for label in labels]), padding_m)
    with float32_matmul_precision("highest"):
        local = ncore_transformations.transform_point_cloud(points.unsqueeze(0), world_to_cuboid)
    boxes = AABB3D.from_center_extent(center=torch.zeros_like(track_dims), extent=track_dims)
    return ~boxes.points_within_aabbs(local, in_all=False)


# Compute capabilities where the float32 cuBLAS kernels of these tests were checked to accumulate as _points_to_box_frame does, Ada and H100.
_SGEMM_CHECKED_CAPABILITIES = [(8, 9), (9, 0)]


def _skip_unless_sgemm_checked() -> None:
    capability = torch.cuda.get_device_capability()
    if capability not in _SGEMM_CHECKED_CAPABILITIES:
        pytest.skip(
            f"The float32 sgemm was only checked against the FMA chain on compute capabilities {_SGEMM_CHECKED_CAPABILITIES}, this GPU is {capability}"
        )


def _skip_unless_medium_changes_the_sgemm(points: torch.Tensor, labels: list[BBox3], padding_m: list[float]) -> None:
    """Skips a "medium" case when cuBLAS runs its shape in float32 anyway, since a revert to the matmul would pass it."""
    _, world_to_cuboid, _ = _bbox_frames(np.stack([label.to_array() for label in labels]), padding_m)
    local = []
    for precision in ("highest", "medium"):
        with float32_matmul_precision(precision):
            local.append(ncore_transformations.transform_point_cloud(points.unsqueeze(0), world_to_cuboid))
    if torch.equal(*local):
        pytest.skip(
            f'cuBLAS runs {len(labels)} boxes x {len(points)} points in float32 under "medium" on this GPU, so the case pins nothing'
        )


def _per_label_case(center_m: float) -> tuple[CuboidTracks, HalfClosedInterval, list[BBox3], torch.Tensor, list[float]]:
    """Six random tracks, one ncore BBox3 per track pose in the time range, and points on CUDA around and between the boxes."""
    rng = np.random.default_rng(int(center_m))
    # Leaves out the poses before 200 ms and from 900 ms on.
    time_range_us = HalfClosedInterval(200_000, 900_000)
    # Every other track starts at 200 ms, so its first pose is in the range and needs its own track's dimensions.
    tracks = _random_tracks(rng, n_tracks=6, n_poses=12, center_m=center_m, starts_us=[0, time_range_us.start] * 3)
    padding_m = [0.5, 0.5, 0.25]
    labels = _per_pose_labels(tracks, time_range_us)
    random_points = torch.from_numpy(rng.uniform(-25, 25, (5000, 3)).astype(np.float32)) + torch.tensor(
        [center_m, center_m, 0.0]
    )
    points = torch.cat([random_points, _points_around_boxes(labels, padding_m)]).cuda()
    return tracks, time_range_us, labels, points, padding_m


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The mask runs on CUDA")
@pytest.mark.parametrize("precision", ["highest", "medium"])
# Near the origin, and far enough that float32 rounding reaches about a millimeter.
@pytest.mark.parametrize("center_m", [0.0, 5000.0])
def test_inside_tracks_mask_matches_per_label_test(precision, center_m):
    tracks, time_range_us, labels, points, padding_m = _per_label_case(center_m)
    with float32_matmul_precision(precision):
        mask = compute_point_cloud_inside_tracks_mask(
            PointCloud(xyz_start=points, xyz_end=points), time_range_us, tracks, padding_m
        )
        outside = compute_points_outside_tracks(points, labels, padding_m)[0]
    assert mask.any() and not mask.all()
    assert torch.equal(mask, ~outside)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Compares against cuBLAS")
@pytest.mark.parametrize("center_m", [0.0, 5000.0])
def test_points_outside_tracks_match_sgemm(center_m):
    _skip_unless_sgemm_checked()
    _, _, labels, points, padding_m = _per_label_case(center_m)
    expected = _outside_by_sgemm(points, labels, padding_m)
    outside = compute_points_outside_tracks(points, labels, padding_m)[0]
    assert torch.equal(outside, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Compares against cuBLAS")
@pytest.mark.parametrize("precision", ["highest", "medium"])
def test_points_outside_one_box_matches_sgemm(precision):
    _skip_unless_sgemm_checked()
    # A lidar spin with one dynamic box.
    # With one box, cuBLAS picks TF32 under "medium" from 8,320 to 232,992 points on Ada and from 2 points on H100.
    rng = np.random.default_rng(5)
    # 100 m out, TF32 rounding moves a point by centimeters.
    tracks = _random_tracks(rng, n_tracks=1, n_poses=2, center_m=100.0)
    # Tracks need two poses, the time range keeps the first.
    labels = _per_pose_labels(tracks, HalfClosedInterval(0, 100_000))
    assert len(labels) == 1
    padding_m = [0.5, 0.5, 0.25]
    # Inside that TF32 range on both GPUs, spread over a car length or so around the box.
    n_random, spread_m = 20_000, torch.tensor([6.0, 6.0, 3.0])
    centroid = torch.tensor(labels[0].centroid, dtype=torch.float32)
    random_points = centroid + torch.from_numpy(rng.uniform(-1, 1, (n_random, 3)).astype(np.float32)) * spread_m
    points = torch.cat([random_points, _points_around_boxes(labels, padding_m)]).cuda()
    if precision == "medium":
        _skip_unless_medium_changes_the_sgemm(points, labels, padding_m)
    expected = _outside_by_sgemm(points, labels, padding_m)
    assert expected.any() and not expected.all()

    with float32_matmul_precision(precision):
        outside = compute_points_outside_tracks(points, labels, padding_m)[0]
    assert torch.equal(outside, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The mask runs on CUDA")
def test_inside_tests_pass_the_grid_constants():
    pose = np.eye(4)
    tracks = _cuboid_tracks([np.stack([pose, pose])], [np.ones(3)])
    all_poses = HalfClosedInterval(0, 200_000)
    labels = _per_pose_labels(tracks, all_poses)
    padding_m = [0.0, 0.0, 0.0]
    _, world_to_cuboid, track_dims = _bbox_frames(np.stack([label.to_array() for label in labels]), padding_m)
    points = torch.zeros(1, 3, device="cuda")
    spy_kwargs = dict(autospec=True, side_effect=AABB3D.contained_point_pairs)
    with patch.object(AABB3D, "contained_point_pairs", **spy_kwargs) as spy:
        compute_point_cloud_inside_tracks_mask(
            PointCloud(xyz_start=points, xyz_end=points), all_poses, tracks, padding_m
        )
        compute_points_outside_tracks(points, labels, padding_m)
        # Other values go through as given.
        _points_inside_any_bbox(points, world_to_cuboid, track_dims, cell_size_m=2.0, max_pairs=7, max_rows=5)
    measured = (_INSIDE_TRACKS_CELL_M, _INSIDE_TRACKS_MAX_PAIRS, _INSIDE_TRACKS_MAX_ROWS)
    passed = [
        (call.kwargs["cell_size_m"], call.kwargs["max_pairs"], call.kwargs["max_rows"]) for call in spy.call_args_list
    ]
    assert passed == [measured, measured, (2.0, 7, 5)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The mask runs on CUDA")
def test_inside_tracks_mask_faces_and_corners_are_outside():
    # An unrotated box with exact float32 bounds: x in (0.5, 2.5), y in (-2.75, -1.75), z in (0.5, 1.0), open.
    pose = np.eye(4)
    pose[:3, 3] = [1.5, -2.25, 0.75]
    tracks = _cuboid_tracks([np.stack([pose, pose])], [np.array([2.0, 1.0, 0.5])])
    corner = torch.tensor([2.5, -1.75, 1.0])
    inward = torch.nextafter(corner, torch.tensor([1.5, -2.25, 0.75]))
    points = torch.stack(
        [
            torch.tensor([2.5, -2.25, 0.75]),  # on a face
            torch.tensor([2.5, -1.75, 0.75]),  # on an edge
            corner,
            torch.tensor([inward[0], -2.25, 0.75]),  # just inside the face
            inward,  # just inside the corner
            torch.tensor([1.5, -2.25, 0.75]),  # center
        ]
    ).cuda()
    mask = compute_point_cloud_inside_tracks_mask(
        PointCloud(xyz_start=points, xyz_end=points), HalfClosedInterval(0, 200_000), tracks, [0.0, 0.0, 0.0]
    )
    assert mask.tolist() == [False, False, False, True, True, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The mask runs on CUDA")
def test_inside_tracks_mask_overlapping_far_and_empty():
    def poses_at(*centers):
        poses = np.tile(np.eye(4), (len(centers), 1, 1))
        poses[:, :3, 3] = centers
        return poses

    # Two tracks whose boxes overlap, and one far from every point.
    tracks = _cuboid_tracks(
        [poses_at([0, 0, 0], [1, 0, 0]), poses_at([0, 1, 0], [0, 1, 0]), poses_at([500, 0, 0], [500, 0, 0])],
        [np.full(3, 2.0)] * 3,
    )
    # The first point is inside both boxes of the first track and the box of the second.
    points = torch.tensor([[0.5, 0.5, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [5.0, 5.0, 5.0]], device="cuda")
    cloud = PointCloud(xyz_start=points, xyz_end=points)
    padding_m = [0.0, 0.0, 0.0]
    all_poses = HalfClosedInterval(0, 200_000)
    assert compute_point_cloud_inside_tracks_mask(cloud, all_poses, tracks, padding_m).tolist() == [
        True,
        True,
        True,
        False,
    ]
    # No pose in the time range.
    assert not compute_point_cloud_inside_tracks_mask(
        cloud, HalfClosedInterval(200_000, 300_000), tracks, padding_m
    ).any()
    # No tracks at all.
    assert not compute_point_cloud_inside_tracks_mask(cloud, all_poses, CuboidTracks.Factory.empty(), padding_m).any()
    # No point of a checked class.
    classes = PointCloud(
        xyz_start=points, xyz_end=points, semantic_class_id=torch.ones(4, dtype=torch.int64, device="cuda")
    )
    assert not compute_point_cloud_inside_tracks_mask(
        classes, all_poses, tracks, padding_m, restrict_to_class_ids=[0]
    ).any()
    # No points.
    empty = torch.zeros(0, 3, device="cuda")
    assert compute_point_cloud_inside_tracks_mask(
        PointCloud(xyz_start=empty, xyz_end=empty), all_poses, tracks, padding_m
    ).shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The box frames are built on CUDA")
def test_bbox_frames_match_ncore_per_box():
    rng = np.random.default_rng(1)
    n_boxes = 200
    bboxes = np.concatenate(
        [
            rng.uniform(-300, 300, (n_boxes, 3)),
            rng.uniform(0.5, 6, (n_boxes, 3)),
            rng.uniform(-np.pi, np.pi, (n_boxes, 3)),
        ],
        axis=1,
        dtype=np.float32,
    )
    padding_m = [0.5, 0.5, 0.25]
    cuboid_to_world, world_to_cuboid, track_dims = _bbox_frames(bboxes, padding_m)
    for i, bbox in enumerate(bboxes):
        pose = torch.from_numpy(ncore_transformations.bbox_pose(bbox)).to(dtype=torch.float32, device="cuda")
        assert torch.equal(cuboid_to_world[i], pose)
        assert torch.equal(world_to_cuboid[i], se3_matrix_to_se3(pose[None], unbatch=False).inv().matrix()[0])
    assert torch.equal(track_dims.cpu(), torch.from_numpy(bboxes[:, 3:6]) + torch.tensor(padding_m))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The box frames are built on CUDA")
def test_points_inside_any_bbox_keeps_points_at_float32_rounding():
    """Points the exact test keeps a few float32 roundings past a box's exact world bounds are still found."""
    rng = np.random.default_rng(4)
    # Far from the origin, rounding moves points and box frames by up to a few millimeters.
    n_boxes, jitter_per_corner, jitter_ulps, far_m = 200, 2000, 4, 5000.0
    bboxes = np.concatenate(
        [
            rng.uniform(-far_m, far_m, (n_boxes, 3)),
            rng.uniform(0.5, 6, (n_boxes, 3)),
            rng.uniform(-np.pi, np.pi, (n_boxes, 3)),
        ],
        axis=1,
        dtype=np.float32,
    )
    cuboid_to_world, world_to_cuboid, track_dims = _bbox_frames(bboxes, [0.0, 0.0, 0.0])
    rotations, centers, half_dims = (
        cuboid_to_world[:, :3, :3].double(),
        cuboid_to_world[:, :3, 3].double(),
        track_dims / 2,
    )
    # The corners where each box reaches its lowest and highest world coordinate on each axis, jittered by up to jitter_ulps float32 ulps.
    signs = (
        torch.sign(rotations).repeat_interleave(2, dim=1)
        * torch.tensor([-1.0, 1.0], device="cuda").repeat(3)[None, :, None]
    )
    corners = centers[:, None] + torch.einsum("bij,bkj->bki", rotations, signs * half_dims.double()[:, None])
    ulp = far_m * torch.finfo(torch.float32).eps
    generator = torch.Generator(device="cuda").manual_seed(4)
    jitter = torch.rand(n_boxes, 6, jitter_per_corner, 3, device="cuda", dtype=torch.float64, generator=generator)
    points = (corners[:, :, None] + (jitter * 2 - 1) * jitter_ulps * ulp).float().reshape(-1, 3)
    # No two boxes come within reach of each other, so a point can only be inside the box it was drawn around.
    reach = half_dims.double().norm(dim=-1) + jitter_ulps * ulp * 3**0.5
    off_diagonal = ~torch.eye(n_boxes, dtype=torch.bool, device="cuda")
    assert (torch.cdist(centers, centers) > reach[:, None] + reach[None, :])[off_diagonal].all()
    own_box = torch.arange(n_boxes, device="cuda").repeat_interleave(6 * jitter_per_corner)
    expected = (_points_to_box_frame(world_to_cuboid[own_box], points).abs() < half_dims[own_box]).all(-1)
    assert expected.any() and not expected.all()
    assert torch.equal(_points_inside_any_bbox(points, world_to_cuboid, track_dims), expected)


def _fma_reference(a: float, b: float, c: float) -> float:
    """a * b + c in exact arithmetic, rounded once to the nearest float32, ties to even."""
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    nearest = np.float32(float(exact))
    candidates = [np.nextafter(nearest, np.float32(-np.inf)), nearest, np.nextafter(nearest, np.float32(np.inf))]
    return float(
        min(candidates, key=lambda f: (abs(Fraction(float(f)) - exact), int(np.float32(f).view(np.int32)) & 1))
    )


def test_fma_float32_rounds_once():
    # Sums the float64 sum lands exactly on a float32 midpoint, rounding twice would give the other neighbor.
    # a * b = 2^-24 - 2^-70, so 1 + 2^-23 plus it is just below the midpoint and rounds down.
    a, b, c = 2.0**-24 + 2.0**-47, 1 - 2.0**-23, 1 + 2.0**-23
    # 1 + 2^-22 minus it is just above a midpoint whose even neighbor is the upper one.
    # 1 + 2^-23 minus it is just above a midpoint whose even neighbor is the lower one.
    cases = [(a, b, c), (-a, b, -c), (-a, b, 1 + 2.0**-22), (a, b, -(1 + 2.0**-22)), (-a, b, c), (a, b, -c)]
    rng = np.random.default_rng(2)
    values = rng.standard_normal((3, 2000)) * np.exp2(rng.integers(-30, 30, (3, 2000)))
    cases += list(zip(*values.astype(np.float32).astype(float)))
    # Products that cancel c, and zeros.
    cases += [(x, y, -float(np.float32(x * y))) for x, y, _ in cases[6:500]] + [(0.0, 3.0, -0.0), (2.0, 0.5, -1.0)]
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        a_t, b_t, c_t = torch.tensor(cases, dtype=torch.float32, device=device).T
        expected = torch.tensor([_fma_reference(*row) for row in torch.stack([a_t, b_t, c_t], -1).tolist()])
        assert torch.equal(_fma_float32(a_t, b_t, c_t).cpu(), expected.float())
    assert _fma_float32(*torch.tensor([[a], [b], [c]], dtype=torch.float32)).item() == 1 + 2.0**-23


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Compares against cuBLAS")
def test_points_to_box_frame_matches_sgemm():
    _skip_unless_sgemm_checked()
    rng = np.random.default_rng(3)
    # Twenty boxes and enough points that cuBLAS runs a regular float32 sgemm, not a small-N kernel.
    n_boxes, n_points = 20, 4096
    bboxes = np.concatenate(
        [
            rng.uniform(-300, 300, (n_boxes, 3)),
            rng.uniform(0.5, 6, (n_boxes, 3)),
            rng.uniform(-np.pi, np.pi, (n_boxes, 3)),
        ],
        axis=1,
        dtype=np.float32,
    )
    _, world_to_cuboid, _ = _bbox_frames(bboxes, [0.0, 0.0, 0.0])
    points = torch.from_numpy(rng.uniform(-300, 300, (n_points, 3)).astype(np.float32)).cuda()
    with float32_matmul_precision("highest"):
        expected = ncore_transformations.transform_point_cloud(points.unsqueeze(0), world_to_cuboid)
    box_idxs = torch.arange(n_boxes, device="cuda").repeat_interleave(n_points)
    local = _points_to_box_frame(world_to_cuboid[box_idxs], points.repeat(n_boxes, 1))
    assert torch.equal(local.reshape(n_boxes, n_points, 3), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
# 15 x 11 does not divide by subsample 2 or 3.
@pytest.mark.parametrize("width,height", [(16, 12), (15, 11)])
@pytest.mark.parametrize("subsample", [1, 2, 3])
def test_batched_visible_intervals_match_per_frame_path(subsample, width, height):
    params = OpenCVPinholeCameraModelParameters(
        resolution=np.array([width, height], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        principal_point=np.array([width / 2, height / 2], dtype=np.float32),
        focal_length=np.array([12, 12], dtype=np.float32),
        radial_coeffs=np.zeros(6, dtype=np.float32),
        tangential_coeffs=np.zeros(2, dtype=np.float32),
        thin_prism_coeffs=np.zeros(4, dtype=np.float32),
    )
    model = camera_model_from_parameters(params)
    pixels = generate_grid_2d_indices((width, height)).numpy()
    rays = model.pixels_to_camera_rays(torch.from_numpy(pixels)).camera_rays.reshape(height, width, 3).cpu().numpy()

    # More than 16 frames, so the batched path launches several chunks.
    n_frames = 20

    def poses(target, index, timepoint):
        index = np.atleast_1d(index)
        transforms = np.repeat(np.eye(4)[None], len(index), 0)
        transforms[:, 0, 3] = index * 0.1 + (0.05 if timepoint == FrameTimepoint.END else 0.0)
        return transforms if len(index) > 1 else transforms[0]

    def frame_time(index, timepoint):
        return int(index) * 100_000 + (33_333 if timepoint == FrameTimepoint.END else 0)

    sensor = Mock(get_frames_T_sensor_target=poses, get_frame_timestamp_us=frame_time)

    def track(x, z, times):
        transforms = np.repeat(np.eye(4)[None], len(times), 0)
        transforms[:, 0, 3], transforms[:, 2, 3] = x, z
        transforms[-1, 1, 3] = 0.5
        return transforms.astype(np.float32)

    # The second track starts inside frame 10's exposure, so its intervals depend on lifetime clipping.
    track_times = [np.array([0, 2_000_000], dtype=np.int64), np.array([1_016_000, 1_900_000], dtype=np.int64)]
    tracks = CuboidTracks.Factory.from_numpy(
        tracks_id=["a", "b"],
        tracks_poses=[track(0.5, 6.0, track_times[0]), track(1.5, 8.0, track_times[1])],
        tracks_timestamps_us=track_times,
        tracks_label_class=["car", "car"],
        tracks_flags=[TrackFlags(0), TrackFlags(0)],
        cuboids_dims=[np.full(3, 3.0, dtype=np.float32), np.full(3, 2.0, dtype=np.float32)],
        device=torch.device("cuda"),
    )
    common = dict(
        cuboidtracks=tracks,
        camera_sensors={"camera": sensor},
        camera_models={"camera": model},
        camera_frame_ranges={"camera": range(n_frames)},
        cameras_all_pixels={"camera": pixels},
        cameras_all_rays={"camera": rays},
        subsample=subsample,
        tqdm_disabled=True,
    )
    with patch(
        "nurec.datasets.utils._camera_visible_intervals_batched",
        wraps=utils_module._camera_visible_intervals_batched,
    ) as batched_spy:
        batched = compute_camera_visible_intervals_cuboid_tracks(**common)
        # Requesting track labels forces the per-frame path.
        per_frame = compute_camera_visible_intervals_cuboid_tracks(**common, cameras_frame_track_idxs={"camera": {}})
    assert batched_spy.call_count == 1
    assert len(batched) == len(per_frame) == 2
    assert all(len(intervals) for intervals in batched)
    for got, want in zip(batched, per_frame, strict=True):
        np.testing.assert_array_equal(got, want)


# Corners in the order CameraFrustum expects, so every normal points into the frustum.
_FRUSTUM_CORNERS = torch.tensor(
    [
        [-1.0, 1.0, 0.1],
        [-1.0, -1.0, 0.1],
        [1.0, -1.0, 0.1],
        [1.0, 1.0, 0.1],
        [-3.0, 3.0, 5.0],
        [-3.0, -3.0, 5.0],
        [3.0, -3.0, 5.0],
        [3.0, 3.0, 5.0],
    ]
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compute_visible_time_range_us_needs_more_than_min_visible_fraction(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # Two small frusta side by side inside a large one.
    corners = torch.stack(
        [
            _FRUSTUM_CORNERS + torch.tensor([-8.0, 0.0, 10.0]),
            _FRUSTUM_CORNERS + torch.tensor([8.0, 0.0, 10.0]),
            _FRUSTUM_CORNERS * 10,
        ]
    )
    face_points, normals = CameraFrustum.batched_faces(corners, torch.device(device))
    # 2 of the 10 points are in the first frustum, 3 in the second and all of them in the large one.
    points = torch.tensor(
        [
            [-8.0, 0.0, 12.0],
            [-8.0, 0.5, 12.0],
            [8.0, 0.0, 12.0],
            [8.0, 0.5, 12.0],
            [8.0, -0.5, 12.0],
            [0.0, 0.0, 12.0],
            [0.0, 1.0, 20.0],
            [0.0, -1.0, 20.0],
            [2.0, 0.0, 30.0],
            [-2.0, 0.0, 30.0],
        ],
        device=device,
    )
    assert CameraFrustum.count_points_inside(points, face_points, normals).tolist() == [2, 3, 10]
    # Out of order, so a min/max swap or a misaligned timestamp changes the result.
    timestamps_us = np.array([900, 100, 500], dtype=np.int64)

    def visible(points: torch.Tensor, n_frusta: int, min_visible_fraction: float) -> tuple[int, int] | None:
        return compute_visible_time_range_us(
            points, face_points[:n_frusta], normals[:n_frusta], timestamps_us[:n_frusta], min_visible_fraction
        )

    # 2 of 10 is exactly 20%, which isn't more than 20%, so only the other two frusta see the points.
    assert visible(points, 3, 0.2) == (100, 500)
    assert visible(points, 3, 0.1) == (100, 900)
    assert visible(points, 3, 0.5) == (500, 500)
    assert visible(points + 1000, 3, 0.2) is None
    assert visible(points, 0, 0.2) is None


@pytest.mark.parametrize("precision", ["highest", "medium"])
@pytest.mark.parametrize("pose_dtype", [np.float32, np.float64])
def test_compute_camera_frustum_corners_match_ncore_mean_pose_rays(
    pose_dtype: type[np.floating], precision: str
) -> None:
    width, height = 1920, 1080
    params = OpenCVPinholeCameraModelParameters(
        resolution=np.array([width, height], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        principal_point=np.array([960.0, 540.0], dtype=np.float32),
        focal_length=np.array([1000.0, 1000.0], dtype=np.float32),
        radial_coeffs=np.zeros(6, dtype=np.float32),
        tangential_coeffs=np.zeros(2, dtype=np.float32),
        thin_prism_coeffs=np.zeros(4, dtype=np.float32),
    )
    # Start and end poses are unrelated random rotations and translations, so the mean pose and the shortest-arc flip matter.
    generator = torch.Generator().manual_seed(3)
    n_frames = 260
    transforms = np.repeat(np.eye(4)[None], 2 * n_frames, 0).astype(pose_dtype)
    transforms[:, :3, :3] = quat_to_so3_matrix(torch.randn(2 * n_frames, 4, generator=generator), unbatch=False).numpy()
    transforms[:, :3, 3] = (torch.rand(2 * n_frames, 3, generator=generator) * 400 - 200).numpy()
    transforms = transforms.reshape(n_frames, 2, 4, 4)
    # Every other frame ends 0.01 rad from its start rotation, as real frames do, so the slerp's near branch runs too.
    near = transforms[::2, 0, :3, :3] @ quat_to_so3_matrix(torch.tensor([0.0, 0.0, 0.005, 1.0]).double()).numpy()
    transforms[::2, 1, :3, :3] = near.astype(pose_dtype)
    timestamps = (np.arange(n_frames) * 33_000 + 17).astype(np.uint64)

    def poses(target_node: str, frame_indices: Any, frame_timepoint: Any) -> np.ndarray:
        assert target_node == "world" and frame_timepoint is None
        return transforms[frame_indices]

    camera_sensor = cast(
        Any, types.SimpleNamespace(get_frames_T_sensor_target=poses, get_frames_timestamps_us=lambda: timestamps)
    )
    camera_model = camera_model_from_parameters(params, device="cpu", dtype=torch.float32)
    world_to_nurec = FrameConversion.from_origin_scale_axis(
        target_origin=np.array([1.0, -2.0, 0.5]), target_scale=2.5, target_axis=[1, 2, 0], dtype=pose_dtype
    )
    # Every other frame from frame 4 on, so a frame index can't be confused with a position.
    # Under "medium", oneDNN runs a float32 CPU matmul in bfloat16 once batch x m x k x n > 4096.
    # Rotating 4 rays per frame in one batched matmul is 4 x 3 x 3 x 1 = 36 per frame, so these 128 frames cross it.
    frame_indices = np.arange(4, n_frames, 2)

    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        corners, timestamps_us = compute_camera_frustum_corners(
            camera_sensor, camera_model, frame_indices, world_to_nurec, far_plane_depth=100.0
        )
        corners64, _ = compute_camera_frustum_corners(
            camera_sensor, camera_model, frame_indices, world_to_nurec, far_plane_depth=100.0, dtype=torch.float64
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)

    # ncore's rays from each frame's mean pose, one frame at a time.
    corner_pixels = torch.tensor([[0, height], [0, 0], [width, 0], [width, height]], dtype=torch.int32)
    camera_rays = camera_model.pixels_to_camera_rays(corner_pixels)
    plane_dists = [depth / camera_rays.camera_rays[:, 2:3] for depth in (0.1, 100.0)]
    expected = []
    for index in frame_indices:
        T_sensor_nurec = world_to_nurec.transform_poses(transforms[index])
        rays = camera_model.pixels_to_world_rays_mean_pose(
            corner_pixels, T_sensor_nurec[0], T_sensor_nurec[1], camera_rays=camera_rays
        ).world_rays
        expected.append(
            torch.cat([rays[:, :3] + rays[:, 3:6] * dists * world_to_nurec.target_scale for dists in plane_dists])
        )

    # Corners sit up to ~450 m from the origin here, where a float32 ulp is 3e-5 m, so 1e-3 allows ~30 ulps.
    # ncore's per-frame CPU matmul rounds each multiply and add on x86 (MKL) but fuses them into FMAs on aarch64.
    # So the corners are bit-equal on x86 and differ in the last bits on aarch64, up to ~4e-5 m here.
    torch.testing.assert_close(corners, torch.stack(expected), rtol=0, atol=1e-3)
    assert timestamps_us.dtype == np.int64 and timestamps_us.tolist() == timestamps[frame_indices].tolist()
    # float64 runs the whole computation in float64, it doesn't just widen the float32 result.
    assert corners64.dtype == torch.float64 and not torch.equal(corners64, corners.double())
    torch.testing.assert_close(corners64.float(), corners, rtol=0, atol=1e-3)
    empty, empty_timestamps_us = compute_camera_frustum_corners(
        camera_sensor, camera_model, frame_indices[:0], world_to_nurec
    )
    assert empty.shape == (0, 8, 3) and empty_timestamps_us.shape == (0,)
