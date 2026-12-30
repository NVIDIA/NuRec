# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scipy.spatial.transform import Rotation

from nurec.models.gaussians.body_initialization import color_surface
from nurec.models.gaussians.body_motion_math import (
    decode_rotation6d,
    fit_motion,
    initial_radii,
    sample_surface,
)
from nurec.models.gaussians.motion_basis_gaussians import MotionBasisResidualField
from nurec.utils.geometry import rotation_6d_to_matrix


def test_rgb_projection_keeps_front_surface_and_imputes_occluded_surface():
    world_offset = 6_000_000.0
    # Two parallel sheets: the back sample must not take its own image color.
    vertices = np.array(
        [[-1.0, -1, 5], [1, -1, 5], [1, 1, 5], [-1, 1, 5], [-1.0, -1, 6], [1, -1, 6], [1, 1, 6], [-1, 1, 6]]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    surface = np.array([[0.2, 0.2, 5], [-0.2, -0.2, 5], [0.2, 0.2, 6]])
    vertices += world_offset
    surface += world_offset
    world_to_camera = np.eye(4)
    world_to_camera[:3, 3] = -world_offset
    image = np.array([[[210, 30, 20], [20, 60, 200], [0, 255, 0]]], dtype=np.uint8)
    sensor = SimpleNamespace(
        get_closest_frame_index=lambda timestamp: 0,
        frames_timestamps_us=np.array([[0, 0]]),
        get_frames_T_source_sensor=lambda *a, **k: np.stack([world_to_camera, world_to_camera]),
        get_frame_handle=lambda index: index,
    )
    model = SimpleNamespace(
        world_points_to_image_points_shutter_pose=lambda *a, **k: SimpleNamespace(
            valid_indices=torch.arange(3), image_points=torch.tensor([[0.0, 0], [1, 0], [2, 0]])
        )
    )
    source = SimpleNamespace(
        camera_sensors={"front": sensor},
        camera_frame_ranges={"front": range(1)},
        camera_models={"front": model},
        cameras_all_footprints={"front": np.ones((1, 3))},
        cameras_valid_pixels_ego_masks={"front": SimpleNamespace(unpacked=lambda: np.ones((1, 3), dtype=bool))},
        decode_image_cpu=lambda handle: image,
    )
    colors = color_surface(source, vertices, faces, surface, 0)
    np.testing.assert_array_equal(colors[:2], image[0, :2])
    np.testing.assert_array_equal(colors[2], image[0, 0])


def test_surface_area_distribution_and_shell_bound():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [7, 0, 0], [5, 2, 0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    points, surface = sample_surface(vertices, faces, 20000, np.random.default_rng(123), 0.01)
    assert 0.79 < np.mean(surface[:, 0] > 4) < 0.81
    assert np.max(np.abs(points[:, 2])) <= 0.02
    np.testing.assert_array_equal(points[:, :2], surface[:, :2])
    assert np.all(initial_radii(points[:100]) > 0)


@pytest.fixture
def fitted_segment_motion():
    epoch = 612079910325
    times = epoch + np.r_[np.arange(137, 435, 33), np.arange(634, 1031, 33), np.arange(1230, 1495, 33)] * 1000
    knots = np.linspace(epoch, epoch + 1_600_000, 17)
    angles = (times - times[0]) * 1e-6 * 0.6
    rotations = Rotation.from_rotvec(np.c_[angles * 0.2, angles * 0.1, angles]).as_matrix()
    orientations = np.repeat(rotations[:, None], 12, axis=1)
    anchors = np.arange(36).reshape(12, 3) * 0.02
    positions = np.einsum("tbij,bj->tbi", orientations, anchors)
    positions += ((times - times[0]) * 1e-6)[:, None, None] * np.array([0.2, 0.1, 0.0])
    holds = [
        (epoch, times[0], 0),
        (times[9], times[10], 9),
        (times[22], times[23], 22),
        (times[-1], knots[-1], len(times) - 1),
    ]
    r, t, anchors = fit_motion(times, positions, orientations, knots, holds)
    field = MotionBasisResidualField(
        track_start_timestamps_us=torch.tensor([epoch]),
        track_end_timestamps_us=torch.tensor([epoch + 1_600_000]),
        num_bases=12,
    )
    with torch.no_grad():
        field.rotation_6d.copy_(torch.from_numpy(r))
        field.translations.copy_(torch.from_numpy(t))
    return field, times, holds, anchors, positions, orientations, r


def test_segment_holds_preserve_first_pose_identity_and_native_motion(fitted_segment_motion):
    field, _, holds, anchors, positions, orientations, r = fitted_segment_motion
    # Query both ends and interiors of leading, internal and trailing holds.
    for start, end, row in holds:
        for query in np.linspace(start, end, 5).astype(np.int64):
            rotation, translation = field.interpolate(int(query))
            matrix = rotation_6d_to_matrix(rotation)[0].detach().numpy()
            np.testing.assert_allclose(matrix, orientations[row] @ orientations[0].swapaxes(-1, -2), atol=3e-6)
            np.testing.assert_allclose(
                np.einsum("bij,bj->bi", matrix, anchors) + translation[0].detach().numpy(), positions[row], atol=3e-6
            )
    np.testing.assert_allclose(decode_rotation6d(r), rotation_6d_to_matrix(torch.tensor(r)).numpy(), atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fitted_segment_motion_preserves_canonical_positions(fitted_segment_motion):
    field, times, *_ = fitted_segment_motion
    field.cuda()
    point = torch.tensor([[0.7, 0.1, 0.3]], device="cuda")
    canonical, _ = field.transform_positions(
        point, torch.tensor([0], dtype=torch.int32, device="cuda"), torch.zeros(1, 12, device="cuda"), int(times[0])
    )
    torch.testing.assert_close(canonical, point, atol=2e-6, rtol=0)


def test_first_frame_and_borrowed_pose_use_source_time_parent_coordinates():
    from nurec.models.gaussians.body_initialization import JOINT_NAMES, prepare_body_segment
    from nurec.utils.types import FrameConversion

    joints = np.repeat(np.array([[102.5, 2, 5], [103.75, 2, 3], [111.25, 2, 5]])[:, None], 12, axis=1)
    track = SimpleNamespace(
        track_id="parent",
        joint_names=JOINT_NAMES,
        timestamps_us=np.array([50000, 75000, 225000]),
        frame_indices=np.array([1, 2, 7]),
        segment_ids=np.array([0, 0, 1]),
        joints_world=joints,
        joints_camera=joints - [100.0, 0, 0],
        joint_rotations_world=np.broadcast_to(np.eye(3), (3, 12, 3, 3)).copy(),
        vertices_world=joints[:, :3].copy(),
        detector_scores=np.tile([0.1, 1.0, 1.0], (12, 1)).T,
        projection_valid=np.ones((3, 12), dtype=bool),
        crop_valid=np.ones((3, 12), dtype=bool),
    )
    track.crop_valid[0] = False
    matrices = torch.eye(4, dtype=torch.float64).repeat(6, 1, 1)
    matrices[:, 0, 3] = torch.tensor([0.0, 5.0, 5.0, 10.0, 10.0, 15.0])
    cuboids = SimpleNamespace(
        tracks_id=["parent_0", "parent_1", "parent_2"],
        tracks_packinfo=torch.tensor([[0, 2], [2, 2], [4, 2]]),
        tracks_timestamps_us=torch.tensor([0, 100000, 100000, 200000, 200000, 300000]),
        tracks_poses=SimpleNamespace(matrix=lambda: matrices),
    )
    conversion = FrameConversion.from_origin_scale_axis(np.array([100.0, 0, 0]), 1.0, [0, 1, 2])
    first = prepare_body_segment(track, cuboids, 0, [0, 1, 2], conversion, knot_period_us=100000)
    assert first.source_row == 0
    np.testing.assert_allclose(first.anchors, np.broadcast_to([0.0, 2.0, 5.0], (12, 3)))
    # The empty middle segment borrows the earlier of two equally close poses.
    seed = prepare_body_segment(track, cuboids, 1, [0, 1, 2], conversion, knot_period_us=100000)
    assert seed.source_row == 1
    np.testing.assert_allclose(seed.anchors, np.broadcast_to([0.0, 2.0, 3.0], (12, 3)))
    np.testing.assert_array_equal(seed.rotations, 0)
    np.testing.assert_array_equal(seed.translations, 0)


@pytest.mark.parametrize("sensor", ["lidar", "camera"])
def test_body_config_composes_with_current_production_defaults(tmp_path, sensor):
    from pathlib import Path

    import hydra

    configs = Path(__file__).resolve().parents[3] / "configs"
    preset = "car2sim_lidarfree" if sensor == "camera" else "car2sim_6cam"
    (tmp_path / "body.yaml").write_text(f"defaults:\n  - /apps/prod/Hyperion-8.1/{preset}\n")
    with hydra.initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        config = hydra.compose(config_name="body", overrides=[f"hydra.searchpath=[{configs}]"])
    layer = config.model.layers.dynamic_deformables
    assert layer.name == "motion-basis-deformable-gaussians"
    assert layer.initialization.name == "body-tracks"
    assert layer.initialization.body_fallback_initializer == f"{sensor}-dynamic-tracks"
    assert layer.initialization.body_fallback_point_limit == 300000
    if sensor == "camera":
        assert layer.initialization.camera_ids == config.dataset.camera_ids
        assert layer.initialization.step_frame == 5
        assert layer.initialization.fill_with_random_points
        assert layer.initialization.num_point_cloud_points_in_layer == 300000
    assert layer.motion_basis.num_bases == 12 and layer.motion_basis.start_iteration == 0
    assert config.model.layers.dynamic_rigids.name == "rigid-gaussians"


@pytest.fixture
def body_initialization_setup(monkeypatch, request):
    from omegaconf import OmegaConf

    import nurec.models.gaussians.body_initialization as body

    from nurec.datasets.summary import DataSourceSummary
    from nurec.datasets.track_split import TrackSplitChild, TrackSplitMetadata
    from nurec.utils.types import FrameConversion

    split, camera_fallback = getattr(request, "param", (False, False))
    config = OmegaConf.create(
        dict(
            name="body-tracks",
            local_debug_dir=None,
            scale_multiplier=0.2,
            default_scale=0.1,
            default_density=0.1,
            body_points_per_segment=20,
            body_fallback_point_limit=7,
            body_total_point_limit=21,
            body_shell_std_m=0.02,
        )
    )
    if camera_fallback:
        config.body_fallback_initializer = "camera-dynamic-tracks"
        config.camera_ids = ["front"]
        config.step_frame = 5
        config.fill_with_random_points = True
    gaussian_config = SimpleNamespace(
        name="motion-basis-deformable-gaussians",
        debug_viz=False,
        density_activation="sigmoid",
        scale_activation="exp",
        progressive_training=SimpleNamespace(max_n_features=0),
        motion_basis=SimpleNamespace(num_bases=12, start_iteration=0, knot_period_us=100000),
    )
    source_id = "139@scene:obstacles:autolabels:v2"
    native_id = "139_part0" if split else "139"
    metadata = TrackSplitMetadata(
        children=[TrackSplitChild(source_id, f"{native_id}@scene:obstacles:autolabels:v2", 0, 100000, 0)]
        if split
        else []
    )
    # Exercise the same metadata normalization as DataSourceSummary and the
    # cleaned ID namespace passed by GaussiansComposite to the initializer.
    metadata = DataSourceSummary._normalize_track_split_metadata(metadata)
    track = SimpleNamespace(
        track_id=source_id,
        vertices_world=np.array([[[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, 1.0, 5.0]]]),
        faces=np.array([[0, 1, 2]]),
        timestamps_us=np.array([0]),
    )
    translations = np.zeros((2, 12, 3))
    translations[:, 0, 0] = 3.0
    seed = body.BodySegmentSeed(track, 0, np.eye(4), np.zeros((2, 12, 6)), translations, np.zeros((12, 3)))
    monkeypatch.setattr(body, "prepare_body_segment", lambda *a, **k: seed)
    monkeypatch.setattr(
        body,
        "color_surface",
        lambda source, vertices, faces, points, timestamp: np.tile(
            np.array([120, 80, 40], dtype=np.uint8), (len(points), 1)
        ),
    )
    fallback_configs = []

    class NativeFallback:
        def __init__(self, fallback_config, *args):
            fallback_configs.append(fallback_config)
            for key, width in zip(body.FIELDS, [3, 4, 3, 1, 3, 0]):
                setattr(self, key, torch.zeros((1, width)))
            self.gaussian_cuboid_ids = [torch.zeros((1, 1), dtype=torch.int32)]

        def to(self, device):
            return self

        def initialize_from_datasource(self, datasource, cuboid_tracks):
            assert cuboid_tracks == ["missing"]

    monkeypatch.setattr(body, "DynamicTracksInitialization", NativeFallback)
    monkeypatch.setattr(
        body.CuboidTracks.Ops, "subset_from_indices", lambda tracks, indices: [tracks.tracks_id[i] for i in indices]
    )
    tracks = SimpleNamespace(tracks_id=[native_id, "missing"], n_tracks=2)
    source = SimpleNamespace(world_to_nurec=FrameConversion.from_origin_scale_axis(np.zeros(3), 1.0, [0, 1, 2]))
    summary = SimpleNamespace(
        datasource=source, get_body_tracks=lambda: {source_id: track}, get_track_split_metadata=lambda: metadata
    )
    initializer = body.BodyTracksInitialization(config, gaussian_config, SimpleNamespace(), [], [])
    return initializer, summary, tracks, track, source_id, fallback_configs


@pytest.mark.parametrize("body_initialization_setup", [(False, False), (True, False), (False, True)], indirect=True)
def test_body_and_fallback_rows_keep_ids_motion_and_independent_budgets(body_initialization_setup):
    initializer, summary, tracks, track, source_id, fallback_configs = body_initialization_setup
    config = initializer.config
    camera_fallback = config.get("body_fallback_initializer") == "camera-dynamic-tracks"
    initializer.initialize_from_datasource(summary, tracks)
    assert track.track_id == source_id
    assert initializer.positions.shape == (21, 3)
    assert initializer.features_albedo.shape == (21, 3)
    assert initializer.features_specular.shape == (21, 0)
    ids = torch.vstack(initializer.gaussian_cuboid_ids).squeeze(-1)
    torch.testing.assert_close(ids, torch.tensor([1, *([0] * 20)], dtype=torch.int32))
    assert fallback_configs[0].num_point_cloud_points_in_layer == 7
    assert config.name == "body-tracks"
    assert fallback_configs[0].name == ("camera-dynamic-tracks" if camera_fallback else "lidar-dynamic-tracks")
    if camera_fallback:
        assert fallback_configs[0].camera_ids == ["front"]
        assert fallback_configs[0].step_frame == 5
        assert fallback_configs[0].fill_with_random_points
    # Actual SH fields and isotropic spacing scales are populated for the new model name.
    torch.testing.assert_close(initializer.features_albedo[1:], initializer.features_albedo[1].expand(20, -1))
    torch.testing.assert_close(initializer.scales[1:, 0], initializer.scales[1:, 1])
    model = SimpleNamespace(
        motion_basis_field=MotionBasisResidualField(
            track_start_timestamps_us=torch.tensor([0, 0]),
            track_end_timestamps_us=torch.tensor([100000, 100000]),
            num_bases=12,
        ),
        gaussian_cuboid_ids=ids,
        positions=initializer.positions,
        motion_basis_coefficients=torch.zeros((21, 12)),
    )
    initializer.initialize_motion_bases(model)
    torch.testing.assert_close(model.motion_basis_field.translations[:2, 0, 0], torch.full((2,), 3.0))
    torch.testing.assert_close(
        model.motion_basis_field.translations[2:], torch.zeros_like(model.motion_basis_field.translations[2:])
    )
    torch.testing.assert_close(model.motion_basis_coefficients[0], torch.zeros(12))
    torch.testing.assert_close(
        model.motion_basis_coefficients[1:],
        10 * torch.exp(-torch.cdist(model.positions[1:], torch.zeros((12, 3)))),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(("limit", "expected"), [(13, [10, 2, 1]), (21, [16, 3, 2]), (26, [20, 4, 2])])
def test_proportional_body_budget(body_initialization_setup, monkeypatch, limit, expected):
    import nurec.models.gaussians.body_initialization as body

    initializer, summary, tracks, *_ = body_initialization_setup
    tracks.tracks_id.append("missing2")
    tracks.n_tracks += 1
    initializer.config.body_total_point_limit = limit
    native_ids = torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.int32)

    def seed_fallback(self, datasource, cuboid_tracks):
        assert cuboid_tracks == ["missing", "missing2"]
        self.gaussian_cuboid_ids = [native_ids[:, None]]
        for key in body.FIELDS:
            width = getattr(self, key).shape[1]
            setattr(self, key, torch.arange(6, dtype=torch.float32)[:, None].expand(6, width))

    monkeypatch.setattr(body.DynamicTracksInitialization, "initialize_from_datasource", seed_fallback)
    initializer.initialize_from_datasource(summary, tracks)
    ids = torch.vstack(initializer.gaussian_cuboid_ids).flatten()
    assert ids.bincount().tolist() == expected
    rows = initializer.positions[ids != 0, 0].long()
    torch.testing.assert_close(ids[ids != 0], native_ids[rows] + 1)
    for key in body.FIELDS:
        values = getattr(initializer, key)[ids != 0]
        torch.testing.assert_close(values, rows.float()[:, None].expand_as(values))


def test_body_initialization_with_one_sample(body_initialization_setup):
    initializer, summary, tracks, *_ = body_initialization_setup
    tracks = SimpleNamespace(tracks_id=tracks.tracks_id[:1], n_tracks=1)
    initializer.config.body_points_per_segment = 1
    initializer.initialize_from_datasource(summary, tracks)
    assert initializer.positions.shape == (1, 3)


def test_body_initialization_preserves_centimeter_offsets(body_initialization_setup):
    from nurec.utils.types import FrameConversion

    initializer, summary, tracks, track, _, _ = body_initialization_setup
    track.vertices_world[..., :2] *= 0.01
    initializer.initialize_from_datasource(summary, tracks)
    positions, scales = initializer.positions.detach().clone(), initializer.scales.detach().clone()
    origin = np.array([6_000_000.0, -4_000_000.0, 5_000_000.0], dtype=np.float64)
    track.vertices_world += origin
    conversion = FrameConversion.from_origin_scale_axis(origin, 1.0, [0, 1, 2])
    original_matrix = conversion.matrix.copy()
    summary.datasource.world_to_nurec = conversion
    initializer.initialize_from_datasource(summary, tracks)
    torch.testing.assert_close(initializer.positions, positions, atol=1e-6, rtol=0)
    torch.testing.assert_close(initializer.scales, scales, atol=1e-6, rtol=0)
    assert initializer.positions.dtype == initializer.scales.dtype == torch.float32
    assert conversion.dtype == np.float32
    np.testing.assert_array_equal(conversion.matrix, original_matrix)
