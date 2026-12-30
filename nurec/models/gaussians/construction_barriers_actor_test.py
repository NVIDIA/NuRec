# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Barrier actor metadata and non-mutating Gaussian edit contracts."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from nurec.datasets.tracks import CuboidTracks
from nurec.models.composite import LayerTrackIds
from nurec.models.gaussians import collect
from nurec.models.gaussians.construction_barriers_model import (
    ConstructionBarriersGaussianModel,
    _rotate_specular_sh,
    _specular_sh_basis,
)
from nurec.models.gaussians.gaussians_model import BaseGaussianModel, SHGaussianModel
from nurec.models.gaussians.utils import Asset, write_ply_3dgs
from nurec.models.utils import ExpActivation, NormalizeActivation, SigmoidActivation
from nurec.utils.geometry import quat_mult_xyzw, quat_to_so3_matrix, so3_matrix_to_quat
from nurec.utils.types import TrackFlags


def _model():
    model = ConstructionBarriersGaussianModel.__new__(ConstructionBarriersGaussianModel)
    torch.nn.Module.__init__(model)
    model.start_end_timestamp_us = (100, 1100)
    model.positions = torch.nn.Parameter(torch.tensor([[0.0, 0, 0]]))
    model._cuboid_records = [
        {
            "track_id": track_id,
            "class_id": class_id,
            "center_nurec": center,
            "dimensions_m": [0.5, 0.7, 1.2],
            "rotation_nurec": rotation,
        }
        for track_id, class_id, center, rotation in (
            (25, 16, [0, 0, 0], np.eye(3).tolist()),
            (7, 12, [1, 2, 3], np.eye(3).tolist()),
            (11, 13, [-1, 0, 0], [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        )
    ]
    model._cuboid_constraint_cache = None
    model.n_active_features = 3
    model.barrier_object_id = torch.nn.Buffer(torch.tensor([11, 7, 25, 7]))
    return model


def _parameters():
    generator = torch.Generator().manual_seed(712)
    return {
        "positions": torch.tensor([[-1.0, 1, 0], [2.0, 2, 3], [0.0, 1, 0], [11.0, 2, 3]]),
        "rotations": torch.tensor([[1.0, 0, 0, 0]]).repeat(4, 1),
        "scales": torch.tensor([[1.0, 2, 3]]).repeat(4, 1),
        "densities": torch.tensor([[0.1], [0.2], [0.3], [0.4]]),
        "features_albedo": torch.rand(4, 3, generator=generator),
        "features_specular": torch.rand(4, 45, generator=generator),
        "extra_signal": torch.empty(4, 0),
        "barrier_object_id": torch.tensor([11, 7, 25, 7]),
    }


def _poses(model):
    return model.get_actor_cuboid_tracks().tracks_poses.data[::2].clone()


def _asset_model():
    model = _model()
    for name, value in _parameters().items():
        if name != "barrier_object_id":
            setattr(model, name, torch.nn.Parameter(value.clone()))
    model.scale_activation = ExpActivation()
    model.density_activation = SigmoidActivation()
    model.rotation_activation = NormalizeActivation()
    return model


@pytest.mark.parametrize("track_id", ["7", "000007@source", "11", "25"])
def test_construction_asset_roundtrip_geometry_and_sh_preserves_source(track_id, tmp_path):
    model = _asset_model()
    before = {name: value.clone() for name, value in model.named_parameters()}
    source_ids = model.barrier_object_id.clone()
    asset, source = model.get_actor_asset(track_id)
    mask = model.barrier_object_id == int(source.tracks_id[0])
    path = tmp_path / "actor.ply"
    write_ply_3dgs(
        path,
        asset.positions,
        asset.rotations,
        asset.scales,
        asset.densities,
        asset.features_albedo,
        asset.features_specular,
    )
    loaded = Asset(path, device="cpu")
    for name in ("positions", "scales", "rotations", "densities", "features_albedo", "features_specular"):
        torch.testing.assert_close(getattr(loaded, name), getattr(asset, name), atol=0, rtol=0)
    # Apply exactly the fixed geometry transform and scaling used by rigid insertion.
    fixed = torch.tensor([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    loaded.transform(fixed)
    loaded.scale(source.cuboids_dims.max().item(), torch.exp, torch.log)
    pose = source.tracks_poses.matrix()[0]
    restored_positions = loaded.positions @ pose[:3, :3].T + pose[:3, 3]
    torch.testing.assert_close(restored_positions, model.positions[mask], atol=2e-6, rtol=1e-6)
    restored_rotations = pose[:3, :3] @ quat_to_so3_matrix(loaded.rotations[:, [1, 2, 3, 0]], unbatch=False)
    torch.testing.assert_close(
        restored_rotations, quat_to_so3_matrix(model.rotations[mask][:, [1, 2, 3, 0]], unbatch=False)
    )
    torch.testing.assert_close(loaded.scales, model.scales[mask])
    # The production rigid collector copies SH in scene coordinates; it does
    # not apply the track rotation to these coefficients (unlike geometry).
    torch.testing.assert_close(loaded.features_specular, model.features_specular[mask], atol=0, rtol=0)
    for name, value in model.named_parameters():
        assert torch.equal(value, before[name]), name
    assert torch.equal(model.barrier_object_id, source_ids)
    asset.positions.add_(100)
    assert torch.equal(model.positions, before["positions"])


def test_construction_asset_rejects_unknown_empty_or_misaligned_actor():
    model = _asset_model()
    with pytest.raises(ValueError, match="Unknown construction"):
        model.get_actor_asset("999")
    model.barrier_object_id = torch.nn.Buffer(torch.tensor([11, 25, 25, 25]))
    with pytest.raises(ValueError, match="no Gaussians"):
        model.get_actor_asset("7")
    model.barrier_object_id = torch.nn.Buffer(torch.tensor([7]))
    with pytest.raises(ValueError, match="row-aligned"):
        model.get_actor_asset("7")


def test_actor_tracks_preserve_source_ids_labels_geometry_and_full_clip_lifetime():
    model = _model()
    tracks = model.get_actor_cuboid_tracks()
    assert tracks.tracks_id == ["7", "11", "25"]
    assert tracks.tracks_label_class == ["cone", "barrier", "pole"]
    assert tracks.tracks_timestamps_us.tolist() == [100, 1100] * 3
    assert tracks.tracks_packinfo.tolist() == [[0, 2], [2, 2], [4, 2]]
    assert tracks.tracks_flags.tolist() == [TrackFlags.CONTROLLABLE.value] * 3
    assert not bool(tracks.get_mask_flags_all(TrackFlags.DYNAMIC).any())
    torch.testing.assert_close(tracks.tracks_poses.data[::2], tracks.tracks_poses.data[1::2])
    torch.testing.assert_close(tracks.cuboids_dims, torch.tensor([[0.5, 0.7, 1.2]]).repeat(3, 1))
    assert model.get_actor_cuboid_tracks((200, 500)).tracks_timestamps_us.tolist() == [200, 500] * 3


@pytest.mark.parametrize("time_range", [None, (10, 9)])
def test_actor_tracks_require_valid_scene_time_range(time_range):
    model = _model()
    model.start_end_timestamp_us = time_range
    with pytest.raises(ValueError, match="start/end"):
        model.get_actor_cuboid_tracks()


def test_actor_geometry_validation_is_reused_until_checkpoint_metadata_is_replaced():
    model = _model()
    with patch("nurec.models.gaussians.construction_barriers_model.np.linalg.det", wraps=np.linalg.det) as det:
        first = model.get_actor_cuboid_tracks()
        second = model.get_actor_cuboid_tracks()
        assert det.call_count == 1
        torch.testing.assert_close(first.tracks_poses.data, second.tracks_poses.data)
        # Returned tensors must not alias the caller's previous snapshot.
        first.cuboids_dims.mul_(2)
        torch.testing.assert_close(second.cuboids_dims, torch.tensor([[0.5, 0.7, 1.2]]).repeat(3, 1))
        state = deepcopy(model.get_extra_state())
        state["barrier_cuboid_records"][0]["dimensions_m"][0] = 0.8
        model.set_extra_state(state)
        model.get_actor_cuboid_tracks()
        assert det.call_count == 2


@pytest.mark.parametrize("invalid", ["center", "dimensions", "negative_size", "rotation", "reflection", "class"])
def test_batched_actor_geometry_validation_rejects_invalid_metadata(invalid):
    model = _model()
    record = model._cuboid_records[1]
    if invalid == "center":
        record["center_nurec"][0] = float("nan")
    elif invalid == "dimensions":
        record["dimensions_m"][1] = float("inf")
    elif invalid == "negative_size":
        record["dimensions_m"][0] = -0.5
    elif invalid == "rotation":
        record["rotation_nurec"][1][0] = 0.5
    elif invalid == "reflection":
        record["rotation_nurec"][0][0] = -1.0
    else:
        record["class_id"] = -1
    with pytest.raises(ValueError):
        model.get_actor_cuboid_tracks()


def test_legacy_checkpoint_metadata_is_normalized_without_mutating_input():
    model = _model()
    legacy = deepcopy(model.get_extra_state())
    for record in legacy["barrier_cuboid_records"]:
        record["center_nre"] = record.pop("center_nurec")
        record["rotation_nre"] = record.pop("rotation_nurec")
    snapshot = deepcopy(legacy)
    model.set_extra_state(legacy)
    assert legacy == snapshot
    assert model.get_actor_cuboid_tracks().tracks_id == ["7", "11", "25"]
    restored = _model()
    restored.set_extra_state(model.get_extra_state())
    torch.testing.assert_close(_poses(restored), _poses(model))


def test_noop_edit_preserves_all_parameters_and_checkpoint():
    model, parameters = _model(), _parameters()
    before = {name: value.clone() for name, value in parameters.items()}
    result, rows = model.apply_actor_transforms(
        parameters, torch.arange(3), _poses(model), torch.ones(3, dtype=torch.bool)
    )
    assert rows.tolist() == [0, 1, 2, 3]
    for name in parameters:
        assert torch.equal(result[name], before[name]), name
        assert torch.equal(parameters[name], before[name]), name


@pytest.mark.parametrize("quaternion_sign", [-1, 1])
def test_roundtrip_noise_is_a_bit_exact_noop_without_sh_work(quaternion_sign):
    model, parameters = _model(), _parameters()
    poses = _poses(model)
    poses[:, :3] += model.ACTOR_TRANSLATION_ATOL_M / 4
    angle = torch.tensor(model.ACTOR_ROTATION_ATOL_RAD / 4)
    delta = torch.stack((angle * 0, angle * 0, (angle / 2).sin(), (angle / 2).cos()))
    poses[:, 3:] = quaternion_sign * quat_mult_xyzw(delta.expand(3, 4), poses[:, 3:])
    with patch(
        "nurec.models.gaussians.construction_barriers_model._rotate_specular_sh",
        side_effect=AssertionError("An unchanged pose must not rotate SH"),
    ):
        result, _ = model.apply_actor_transforms(parameters, torch.arange(3), poses, torch.ones(3, dtype=torch.bool))
    for name in parameters:
        assert torch.equal(result[name], parameters[name]), name


@pytest.mark.parametrize("factor", [0.5, 2.0])
@pytest.mark.parametrize("kind", ["translation", "rotation"])
def test_pose_tolerance_keeps_real_small_edits(kind, factor):
    model, parameters = _model(), _parameters()
    poses = _poses(model)
    if kind == "translation":
        poses[0, 0] += model.ACTOR_TRANSLATION_ATOL_M * factor
    else:
        angle = torch.tensor(model.ACTOR_ROTATION_ATOL_RAD * factor)
        poses[0, 3:] = torch.stack((angle * 0, angle * 0, (angle / 2).sin(), (angle / 2).cos()))
    result, _ = model.apply_actor_transforms(parameters, torch.arange(3), poses, torch.ones(3, dtype=torch.bool))
    if factor < 1:
        for name in parameters:
            assert torch.equal(result[name], parameters[name]), name
    else:
        assert not torch.equal(result["positions"][[1, 3]], parameters["positions"][[1, 3]])
        rotation = quat_to_so3_matrix(poses[0, 3:])
        expected = (parameters["positions"][[1, 3]] - torch.tensor([1.0, 2, 3])) @ rotation.T + poses[0, :3]
        torch.testing.assert_close(result["positions"][[1, 3]], expected, atol=1e-6, rtol=1e-6)


def test_translation_tolerance_uses_distance_not_independent_coordinate_bounds():
    model, parameters = _model(), _parameters()
    poses = _poses(model)
    poses[0, :3] += model.ACTOR_TRANSLATION_ATOL_M * 0.8
    result, _ = model.apply_actor_transforms(parameters, torch.arange(3), poses, torch.ones(3, dtype=torch.bool))
    assert not torch.equal(result["positions"][[1, 3]], parameters["positions"][[1, 3]])


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_batched_sh_rotations_match_independent_directional_radiance(degree):
    generator = torch.Generator().manual_seed(418)
    q = torch.nn.functional.normalize(torch.randn(5, 4, generator=generator, dtype=torch.float64), dim=-1)
    rotations = quat_to_so3_matrix(q, unbatch=False)
    row_actors = torch.tensor([4, 1, 2, 4, 0, 3, 1])
    count = (degree + 1) ** 2 - 1
    coefficients = torch.randn(7, count * 3, generator=generator, dtype=torch.float64)
    directions = torch.nn.functional.normalize(torch.randn(91, 3, generator=generator, dtype=torch.float64), dim=-1)
    actual = _rotate_specular_sh(coefficients, rotations, row_actors).reshape(7, count, 3)
    for row, actor in enumerate(row_actors):
        expected = _specular_sh_basis(directions @ rotations[actor], degree) @ coefficients[row].reshape(count, 3)
        torch.testing.assert_close(
            _specular_sh_basis(directions, degree) @ actual[row], expected, atol=2e-12, rtol=2e-12
        )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"))],
)
def test_multiple_rotated_actors_are_batched_and_match_rigid_reference(device):
    model = _model().to(device)
    parameters = {name: value.to(device) for name, value in _parameters().items()}
    before = {name: value.clone() for name, value in parameters.items()}
    poses = _poses(model)
    poses[:2, :3] += poses.new_tensor([[2.0, -1.0, 0.5], [-3.0, 2.0, -0.4]])
    poses[:2, 3:] = torch.nn.functional.normalize(
        poses.new_tensor([[0.2, 0.5, -0.3, 0.7], [-0.4, 0.2, 0.1, 0.8]]), dim=-1
    )
    order = torch.tensor([2, 0, 1], device=device)
    with patch(
        "nurec.models.gaussians.construction_barriers_model._rotate_specular_sh", wraps=_rotate_specular_sh
    ) as sh:
        result, rows = model.apply_actor_transforms(
            parameters, order, poses[order], torch.ones(3, dtype=torch.bool, device=device)
        )
    assert rows.tolist() == [0, 1, 2, 3]
    sh.assert_called_once()
    assert sh.call_args.args[1].shape == (2, 3, 3)
    for actor_index, record in enumerate(model._actor_records()[:2]):
        mask = parameters["barrier_object_id"] == record["track_id"]
        rotation = quat_to_so3_matrix(poses[actor_index, 3:]) @ poses.new_tensor(record["rotation_nurec"]).T
        expected = (parameters["positions"][mask] - poses.new_tensor(record["center_nurec"])) @ rotation.T + poses[
            actor_index, :3
        ]
        torch.testing.assert_close(result["positions"][mask], expected)
        original_rotation = quat_to_so3_matrix(parameters["rotations"][mask][:, [1, 2, 3, 0]], unbatch=False)
        actual_rotation = quat_to_so3_matrix(result["rotations"][mask][:, [1, 2, 3, 0]], unbatch=False)
        torch.testing.assert_close(actual_rotation, rotation @ original_rotation)
        expected_sh = _rotate_specular_sh(parameters["features_specular"][mask], rotation)
        torch.testing.assert_close(result["features_specular"][mask], expected_sh, atol=1e-6, rtol=1e-5)
    for name in parameters:
        assert torch.equal(parameters[name], before[name]), name
        assert torch.equal(result[name][2], before[name][2]), name


def test_unchanged_poses_do_not_override_omission_or_inactive_actor_removal():
    model, parameters = _model(), _parameters()
    mapping = torch.tensor([2, 0])
    poses = _poses(model)[mapping]
    poses[:, 0] += model.ACTOR_TRANSLATION_ATOL_M / 4
    result, rows = model.apply_actor_transforms(parameters, mapping, poses, torch.tensor([False, True]))
    assert rows.tolist() == [1, 3]
    for name in parameters:
        assert torch.equal(result[name], parameters[name][rows]), name


def test_translation_uses_object_identity_including_gaussians_outside_cuboid():
    model, parameters = _model(), _parameters()
    poses = _poses(model)
    poses[0, :3] += torch.tensor([4.0, -1, 2])
    result, _ = model.apply_actor_transforms(parameters, torch.arange(3), poses, torch.ones(3, dtype=torch.bool))
    expected = parameters["positions"].clone()
    expected[[1, 3]] += torch.tensor([4.0, -1, 2])
    torch.testing.assert_close(result["positions"], expected)
    assert torch.equal(result["features_specular"], parameters["features_specular"])
    assert torch.equal(result["rotations"], parameters["rotations"])


def test_rotation_moves_covariance_and_sh_but_not_other_actors():
    model, parameters = _model(), _parameters()
    poses = _poses(model)
    rotation = torch.tensor([[0.0, -1, 0], [1.0, 0, 0], [0.0, 0, 1]])
    poses[0] = torch.cat((torch.tensor([4.0, 5, 6]), so3_matrix_to_quat(rotation)))
    result, _ = model.apply_actor_transforms(parameters, torch.arange(3), poses, torch.ones(3, dtype=torch.bool))
    torch.testing.assert_close(result["positions"][1], torch.tensor([4.0, 6, 6]))
    torch.testing.assert_close(result["positions"][3], torch.tensor([4.0, 15, 6]))
    result_rotation = quat_to_so3_matrix(result["rotations"][1, [1, 2, 3, 0]])
    covariance = result_rotation @ torch.diag(parameters["scales"][1].square()) @ result_rotation.T
    torch.testing.assert_close(covariance, torch.diag(torch.tensor([4.0, 1, 9])))
    for name in parameters:
        assert torch.equal(result[name][[0, 2]], parameters[name][[0, 2]]), name
    directions = torch.tensor([[1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1]])
    actual = _specular_sh_basis(directions, 3) @ result["features_specular"][1].reshape(15, 3)
    expected = _specular_sh_basis(directions @ rotation, 3) @ parameters["features_specular"][1].reshape(15, 3)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_actor_pose_is_relative_to_nonidentity_source_cuboid():
    model, parameters = _model(), _parameters()
    poses = _poses(model)
    # ID 11 originally has +90-degree yaw and center (-1, 0, 0). Request
    # identity yaw and a different center, hence its world-space delta is -90.
    poses[1] = torch.tensor([3.0, 4, 0, 0, 0, 0, 1])
    original_q = torch.nn.functional.normalize(torch.tensor([0.2, -0.3, 0.1, 0.9]), dim=-1)
    parameters["rotations"][0] = original_q[[3, 0, 1, 2]]
    result, _ = model.apply_actor_transforms(parameters, torch.arange(3), poses, torch.ones(3, dtype=torch.bool))
    torch.testing.assert_close(result["positions"][0], torch.tensor([4.0, 4, 0]))
    delta_rotation = torch.tensor([[0.0, 1, 0], [-1.0, 0, 0], [0.0, 0, 1]])
    original_rotation = quat_to_so3_matrix(original_q)
    edited_rotation = quat_to_so3_matrix(result["rotations"][0, [1, 2, 3, 0]])
    torch.testing.assert_close(edited_rotation, delta_rotation @ original_rotation)
    # Scales are stored as logits; covariance must rotate without resizing.
    variance = torch.diag(parameters["scales"][0].mul(2).exp())
    original_covariance = original_rotation @ variance @ original_rotation.T
    edited_covariance = edited_rotation @ variance @ edited_rotation.T
    torch.testing.assert_close(edited_covariance, delta_rotation @ original_covariance @ delta_rotation.T)
    assert torch.equal(result["scales"], parameters["scales"])
    assert torch.equal(result["positions"][[1, 2, 3]], parameters["positions"][[1, 2, 3]])


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_sh_rotation_matches_directional_radiance_for_arbitrary_rotation(degree):
    generator = torch.Generator().manual_seed(3981)
    directions = torch.nn.functional.normalize(torch.randn(91, 3, generator=generator, dtype=torch.float64), dim=-1)
    quaternion = torch.nn.functional.normalize(torch.randn(4, generator=generator, dtype=torch.float64), dim=-1)
    rotation = quat_to_so3_matrix(quaternion)
    count = (degree + 1) ** 2 - 1
    coefficients = torch.randn(7, count * 3, generator=generator, dtype=torch.float64)
    rotated = _rotate_specular_sh(coefficients, rotation).reshape(7, count, 3)
    actual = torch.einsum("di,nic->ndc", _specular_sh_basis(directions, degree), rotated)
    expected = torch.einsum(
        "di,nic->ndc", _specular_sh_basis(directions @ rotation, degree), coefficients.reshape(7, count, 3)
    )
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize(
    "mapping,active,expected_rows",
    [([0, 2], [True, True], [1, 2, 3]), ([0, 2], [False, True], [2]), ([], [], [])],
)
def test_omitted_and_inactive_actors_are_removed_including_empty_edit(mapping, active, expected_rows):
    model, parameters = _model(), _parameters()
    indices = torch.tensor(mapping, dtype=torch.long)
    result, rows = model.apply_actor_transforms(
        parameters, indices, _poses(model)[indices], torch.tensor(active, dtype=torch.bool)
    )
    assert rows.tolist() == expected_rows
    for name in parameters:
        assert torch.equal(result[name], parameters[name][expected_rows]), name


def test_reordered_gaussian_rows_and_requested_actors_preserve_identity():
    model, parameters = _model(), _parameters()
    reordered = {key: value[[3, 0, 1, 2]] for key, value in parameters.items()}
    poses = _poses(model)
    poses[0, :3] += torch.tensor([3.0, 0, 0])
    order = torch.tensor([2, 0, 1])
    result, _ = model.apply_actor_transforms(reordered, order, poses[order], torch.ones(3, dtype=torch.bool))
    expected = reordered["positions"].clone()
    expected[[0, 2], 0] += 3
    torch.testing.assert_close(result["positions"], expected)


def test_duplicate_metadata_and_unknown_gaussian_identity_fail_closed():
    model, parameters = _model(), _parameters()
    parameters["barrier_object_id"][0] = 999
    with pytest.raises(ValueError, match="no matching"):
        model.apply_actor_transforms(parameters, torch.arange(3), _poses(model), torch.ones(3, dtype=torch.bool))
    model._cuboid_records.append(deepcopy(model._cuboid_records[0]))
    with pytest.raises(ValueError, match="unique"):
        model.get_actor_cuboid_tracks()


@pytest.mark.parametrize("invalid", ["duplicate", "out_of_range", "nonfinite", "nonunit", "mask_type"])
def test_invalid_actor_edits_fail_closed(invalid):
    model, parameters = _model(), _parameters()
    mapping, poses, active = torch.arange(3), _poses(model), torch.ones(3, dtype=torch.bool)
    if invalid == "duplicate":
        mapping[1] = mapping[0]
    elif invalid == "out_of_range":
        mapping[2] = 3
    elif invalid == "nonfinite":
        poses[0, 0] = float("nan")
    elif invalid == "nonunit":
        poses[0, 3:] = 0
    else:
        active = active.long()
    before = {key: value.clone() for key, value in parameters.items()}
    with pytest.raises(ValueError):
        model.apply_actor_transforms(parameters, mapping, poses, active)
    assert all(torch.equal(value, before[key]) for key, value in parameters.items())


@pytest.mark.parametrize("alias", ["7@other_source", "0007@other_source"])
def test_duplicate_canonical_edit_ids_rejected_before_subset(alias):
    model = _model()
    tracks = model.get_actor_cuboid_tracks()
    tracks.tracks_data.tracks_id[:] = ["7", alias, "25"]
    with pytest.raises(ValueError, match="duplicate canonical"):
        model.create_tracks_edit_from_cuboid_tracks(tracks)


def test_normal_training_collection_is_exactly_the_original_sh_path():
    model, parameters = _model(), _parameters()
    context = SimpleNamespace(tracks_edit=None, is_training_batch=True)
    sentinel = object()
    with patch.object(SHGaussianModel, "get_layer_data", return_value=sentinel) as original:
        assert model.get_layer_data(context, parameters) is sentinel
    original.assert_called_once_with(context, parameters)


def test_normal_parameter_gather_preserves_the_original_sh_schema():
    model, parameters = _model(), _parameters()
    parameters.pop("barrier_object_id")
    with patch.object(SHGaussianModel, "get_parameters", return_value=parameters):
        assert model.get_parameters() is parameters
    assert "barrier_object_id" not in parameters


def test_collection_keeps_int64_source_ids_exact_outside_float_payload_range():
    model, parameters = _model(), _parameters()
    # These IDs are not exactly representable even in float64. They must never
    # travel through float32 fused training payloads or floating-point lookups.
    offset = 1 << 60
    for record in model._cuboid_records:
        record["track_id"] += offset
    model.barrier_object_id = torch.nn.Buffer(parameters.pop("barrier_object_id") + offset)
    tracks = model.get_actor_cuboid_tracks()
    assert tracks.tracks_id == [str(offset + value) for value in (7, 11, 25)]
    poses = _poses(model)
    poses[0, 0] += 5
    context = BaseGaussianModel.CollectionContext(
        rendering_data=SimpleNamespace(
            timestamps_startend_us_cpu=torch.tensor([[400, 600]]),
            rays_timestamps_us=None,
        ),
        is_training_batch=False,
        tracks_edit=LayerTrackIds.Edit(cuboid_tracks=tracks, mapping=torch.arange(3)),
    )
    model.collector = SimpleNamespace(
        interpolate_tracks_poses=Mock(return_value=(poses, torch.ones(3, dtype=torch.bool), torch.tensor([500] * 3)))
    )
    with patch.object(SHGaussianModel, "get_layer_data", side_effect=lambda _context, values: values):
        result = model.get_layer_data(context, parameters)
    expected_positions = parameters["positions"].clone()
    expected_positions[[1, 3], 0] += 5
    torch.testing.assert_close(result["positions"], expected_positions)
    assert result["barrier_object_id"].tolist() == [offset + value for value in (11, 7, 25, 7)]
    assert "barrier_object_id" not in parameters
    assert context.kept_rows.tolist() == [0, 1, 2, 3]


def test_explicit_actor_edit_cannot_modify_training():
    model = _model()
    context = SimpleNamespace(tracks_edit=object(), is_training_batch=True)
    with pytest.raises(ValueError, match="inference-only"):
        model.get_layer_data(context, _parameters())


def test_distributed_actor_edits_fail_instead_of_using_misaligned_local_ids():
    model = _model()
    context = SimpleNamespace(tracks_edit=object(), is_training_batch=False)
    with (
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(torch.distributed, "get_world_size", return_value=2),
        pytest.raises(ValueError, match="single-GPU"),
    ):
        model.get_layer_data(context, _parameters())


def test_empty_actor_collection_has_zero_rows_and_does_not_interpolate():
    model, parameters = _model(), _parameters()
    tracks = SimpleNamespace(n_tracks=0)
    context = SimpleNamespace(
        tracks_edit=LayerTrackIds.Edit(cuboid_tracks=tracks, mapping=torch.empty(0, dtype=torch.long)),
        is_training_batch=False,
        kept_rows=None,
    )
    model.collector = SimpleNamespace(interpolate_tracks_poses=Mock(side_effect=AssertionError("empty tracks")))
    with patch.object(SHGaussianModel, "get_layer_data", side_effect=lambda _context, values: values):
        result = model.get_layer_data(context, parameters)
    assert all(value.shape[0] == 0 for value in result.values())
    assert context.kept_rows.numel() == 0
    model.collector.interpolate_tracks_poses.assert_not_called()


def test_degree_zero_and_unsupported_sh_shapes():
    empty = torch.empty(3, 0)
    assert _rotate_specular_sh(empty, torch.eye(3)) is empty
    with pytest.raises(ValueError, match="coefficient shape"):
        _rotate_specular_sh(torch.empty(3, 7), torch.eye(3))


@pytest.mark.parametrize("ray_timestamps", [False, True])
def test_collection_passes_exposure_and_native_pose_interpolation(ray_timestamps):
    model, parameters = _model(), _parameters()
    tracks = model.get_actor_cuboid_tracks()
    data = SimpleNamespace(
        timestamps_startend_us_cpu=torch.tensor([[400, 600]]),
        rays=torch.tensor([[[[0.0, 0, 0, 1, 0, 0]]]]),
        rays_timestamps_us=torch.tensor([[[[450]]]]) if ray_timestamps else None,
    )
    context = BaseGaussianModel.CollectionContext(
        rendering_data=data,
        is_training_batch=False,
        tracks_edit=LayerTrackIds.Edit(cuboid_tracks=tracks, mapping=torch.arange(3)),
    )
    model.collector = SimpleNamespace(
        interpolate_tracks_poses=Mock(
            return_value=(_poses(model), torch.ones(3, dtype=torch.bool), torch.tensor([500] * 3))
        )
    )
    with patch.object(SHGaussianModel, "get_layer_data", side_effect=lambda _context, values: values):
        result = model.get_layer_data(context, parameters)
    requested = model.collector.interpolate_tracks_poses.call_args.args[0]
    assert requested.frame_exposure_us == 200
    assert requested.nearest_neighbor is False
    assert torch.equal(requested.tracks_poses, tracks.tracks_poses.data)
    if ray_timestamps:
        assert isinstance(requested.timestamps_data, collect.TracksTimestampsEstimationData)
        assert requested.timestamps_data.frame_start_timestamp == 400
        assert requested.timestamps_data.frame_end_timestamp == 600
    else:
        assert requested.timestamps_data.timestamp == 500
    assert context.kept_rows.tolist() == [0, 1, 2, 3]
    for name in parameters:
        assert torch.equal(result[name], parameters[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native packed track subset requires CUDA")
@pytest.mark.parametrize(
    "requested,expected_ids,expected_mapping",
    [
        (["00025@construction", "ordinary_vehicle", "7"], ["00025@construction", "7"], [2, 0]),
        (["46@camera", "46@lidar", "ordinary_vehicle"], [], []),
        (["46@camera", "46@lidar", "7"], ["7"], [0]),
    ],
)
def test_actor_edit_factory_filters_unrelated_ids_preserves_order_and_suffixes(
    requested, expected_ids, expected_mapping
):
    model = _model()
    model.positions = torch.nn.Parameter(model.positions.cuda())
    tracks = model.get_actor_cuboid_tracks()
    tracks.tracks_data.tracks_id[:] = requested
    edit = model.create_tracks_edit_from_cuboid_tracks(tracks)
    assert edit is not None
    assert edit.cuboid_tracks.tracks_id == expected_ids
    assert edit.mapping.tolist() == expected_mapping


def test_empty_scope_applies_listed_pose_and_keeps_unlisted_barriers():
    model, parameters = _model(), _parameters()
    source = model.get_actor_cuboid_tracks()
    requested = CuboidTracks.Ops.subset_from_indices(source, [0])
    requested.tracks_data.tracks_id[0] = "0007@construction"
    requested.tracks_poses.data[:, 0] += 4

    edit = model.create_tracks_edit_from_cuboid_tracks(requested, scope_track_ids=[])

    assert edit is not None
    assert edit.cuboid_tracks.tracks_id == ["0007@construction", "11", "25"]
    assert edit.mapping.tolist() == [0, 1, 2]
    assert torch.equal(edit.cuboid_tracks.tracks_poses.data[:2], requested.tracks_poses.data)
    assert torch.equal(edit.cuboid_tracks.tracks_poses.data[2:], source.tracks_poses.data[2:])
    poses = edit.cuboid_tracks.tracks_poses.data[::2]
    result, rows = model.apply_actor_transforms(parameters, edit.mapping, poses, torch.ones(3, dtype=torch.bool))
    assert rows.tolist() == [0, 1, 2, 3]
    expected = parameters["positions"].clone()
    expected[[1, 3], 0] += 4
    assert torch.equal(result["positions"], expected)
    for name in parameters.keys() - {"positions"}:
        assert torch.equal(result[name], parameters[name]), name


def test_partial_scope_hides_only_omitted_owned_barriers():
    model, parameters = _model(), _parameters()
    empty = CuboidTracks.Factory.empty(device=model.positions.device)

    edit = model.create_tracks_edit_from_cuboid_tracks(empty, scope_track_ids=["00011@source", "unrelated"])

    assert edit is not None
    assert edit.cuboid_tracks.tracks_id == ["7", "25"]
    assert edit.mapping.tolist() == [0, 2]
    poses = edit.cuboid_tracks.tracks_poses.data[::2]
    result, rows = model.apply_actor_transforms(parameters, edit.mapping, poses, torch.ones(2, dtype=torch.bool))
    assert rows.tolist() == [1, 2, 3]
    for name in parameters:
        assert torch.equal(result[name], parameters[name][rows]), name


def test_full_scope_hides_all_barriers_without_listed_poses():
    model, parameters = _model(), _parameters()
    empty = CuboidTracks.Factory.empty(device=model.positions.device)

    edit = model.create_tracks_edit_from_cuboid_tracks(empty, scope_track_ids=["0007@source", "11", "25"])

    assert edit is not None
    assert edit.cuboid_tracks.n_tracks == 0
    assert edit.mapping.dtype == torch.long
    assert edit.mapping.numel() == 0
    context = SimpleNamespace(tracks_edit=edit, is_training_batch=False, kept_rows=None)
    model.collector = SimpleNamespace(interpolate_tracks_poses=Mock(side_effect=AssertionError("empty tracks")))
    with patch.object(SHGaussianModel, "get_layer_data", side_effect=lambda _context, values: values):
        result = model.get_layer_data(context, parameters)
    assert all(value.shape[0] == 0 for value in result.values())
    assert context.kept_rows.numel() == 0
    model.collector.interpolate_tracks_poses.assert_not_called()


@pytest.mark.parametrize("scope", [[], ["unrelated@source", "00046@camera"]])
def test_unaffected_scope_leaves_barrier_collection_on_original_path(scope):
    model, parameters = _model(), _parameters()
    unrelated = CuboidTracks.Ops.subset_from_indices(model.get_actor_cuboid_tracks(), [0])
    unrelated.tracks_data.tracks_id[0] = "ordinary_vehicle"

    edit = model.create_tracks_edit_from_cuboid_tracks(unrelated, scope_track_ids=scope)

    assert edit is None
    context = SimpleNamespace(tracks_edit=edit, is_training_batch=False)
    with patch.object(SHGaussianModel, "get_layer_data", return_value=parameters) as original:
        assert model.get_layer_data(context, parameters) is parameters
    original.assert_called_once_with(context, parameters)


def test_scoped_listed_pose_outside_scope_is_applied():
    model, parameters = _model(), _parameters()
    requested = CuboidTracks.Ops.subset_from_indices(model.get_actor_cuboid_tracks(), [0])
    requested.tracks_data.tracks_id[0] = "0007@source"
    requested.tracks_poses.data[:, 0] += 4

    edit = model.create_tracks_edit_from_cuboid_tracks(requested, scope_track_ids=["011@source", "unrelated"])

    assert edit is not None
    assert edit.cuboid_tracks.tracks_id == ["0007@source", "25"]
    assert edit.mapping.tolist() == [0, 2]
    poses = edit.cuboid_tracks.tracks_poses.data[::2]
    result, rows = model.apply_actor_transforms(parameters, edit.mapping, poses, torch.ones(2, dtype=torch.bool))
    assert rows.tolist() == [1, 2, 3]
    expected = parameters["positions"][rows].clone()
    expected[[0, 2], 0] += 4
    assert torch.equal(result["positions"], expected)
    for name in parameters.keys() - {"positions"}:
        assert torch.equal(result[name], parameters[name][rows]), name


def test_scoped_listed_pose_takes_precedence_over_omission_and_duplicate_scope_aliases():
    model, parameters = _model(), _parameters()
    requested = CuboidTracks.Ops.subset_from_indices(model.get_actor_cuboid_tracks(), [0])
    requested.tracks_data.tracks_id[0] = "0007@source"
    requested.tracks_poses.data[:, 0] += 4

    edit = model.create_tracks_edit_from_cuboid_tracks(requested, scope_track_ids=["7", "0007@other", "11"])

    assert edit is not None
    assert edit.cuboid_tracks.tracks_id == ["0007@source", "25"]
    assert edit.mapping.tolist() == [0, 2]
    poses = edit.cuboid_tracks.tracks_poses.data[::2]
    result, rows = model.apply_actor_transforms(parameters, edit.mapping, poses, torch.ones(2, dtype=torch.bool))
    assert rows.tolist() == [1, 2, 3]
    expected = parameters["positions"][rows].clone()
    expected[[0, 2], 0] += 4
    assert torch.equal(result["positions"], expected)
    for name in parameters.keys() - {"positions"}:
        assert torch.equal(result[name], parameters[name][rows]), name


def test_scoped_unrelated_ids_do_not_change_reordered_matching_poses():
    model, parameters = _model(), _parameters()
    requested = CuboidTracks.Ops.subset_from_indices(model.get_actor_cuboid_tracks(), [2, 1, 0])
    requested.tracks_data.tracks_id[:] = ["00025@source", "ordinary_vehicle", "0007@source"]
    requested.tracks_poses.data[:2, 0] += 2
    requested.tracks_poses.data[4:, 0] += 4

    edit = model.create_tracks_edit_from_cuboid_tracks(requested, scope_track_ids=["unrelated"])

    assert edit is not None
    assert edit.cuboid_tracks.tracks_id == ["00025@source", "0007@source", "11"]
    assert edit.mapping.tolist() == [2, 0, 1]
    poses = edit.cuboid_tracks.tracks_poses.data[::2]
    result, rows = model.apply_actor_transforms(parameters, edit.mapping, poses, torch.ones(3, dtype=torch.bool))
    assert rows.tolist() == [0, 1, 2, 3]
    expected = parameters["positions"].clone()
    expected[[1, 3], 0] += 4
    expected[2, 0] += 2
    assert torch.equal(result["positions"], expected)
    for name in parameters.keys() - {"positions"}:
        assert torch.equal(result[name], parameters[name]), name


def test_legacy_barrier_selection_and_unmatched_empty_edit_are_unchanged():
    model, parameters = _model(), _parameters()
    requested = CuboidTracks.Ops.subset_from_indices(model.get_actor_cuboid_tracks(), [0])
    requested.tracks_data.tracks_id[0] = "0007@source"

    edit = model.create_tracks_edit_from_cuboid_tracks(requested)

    assert edit is not None
    assert edit.cuboid_tracks.tracks_id == ["0007@source"]
    assert edit.mapping.tolist() == [0]
    result, rows = model.apply_actor_transforms(
        parameters, edit.mapping, edit.cuboid_tracks.tracks_poses.data[::2], torch.ones(1, dtype=torch.bool)
    )
    assert rows.tolist() == [1, 3]
    for name in parameters:
        assert torch.equal(result[name], parameters[name][rows]), name

    requested.tracks_data.tracks_id[0] = "ordinary_vehicle"
    unmatched = model.create_tracks_edit_from_cuboid_tracks(requested)
    assert unmatched is not None
    assert unmatched.cuboid_tracks.n_tracks == 0
    assert unmatched.mapping.numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Validate against production gsplat SH kernel")
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_sh_rotation_matches_production_gsplat_evaluator(degree):
    import gsplat

    generator = torch.Generator().manual_seed(39)
    directions = torch.nn.functional.normalize(torch.randn(51, 3, generator=generator), dim=-1).cuda()
    q = torch.nn.functional.normalize(torch.tensor([0.2, 0.4, -0.3, 0.7]), dim=-1).cuda()
    rotation = quat_to_so3_matrix(q)
    count = (degree + 1) ** 2 - 1
    coefficients = torch.randn(51, count * 3, generator=generator).cuda()
    rotated = _rotate_specular_sh(coefficients, rotation)
    zero_dc = coefficients.new_zeros(51, 1, 3)
    # Production gsplat derives view directions from world-space means and
    # world-to-camera matrices. An origin camera makes means equal directions.
    viewmats = torch.eye(4, device=directions.device).unsqueeze(0)
    actual = gsplat.spherical_harmonics(
        degree, directions, viewmats, torch.cat((zero_dc, rotated.reshape(51, count, 3)), dim=1)
    )
    expected = gsplat.spherical_harmonics(
        degree, directions @ rotation, viewmats, torch.cat((zero_dc, coefficients.reshape(51, count, 3)), dim=1)
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Exercise the render CUDA-autocast context")
@pytest.mark.parametrize("edit_kind", ["noop", "translation", "rotation"])
def test_layer_collection_retains_float32_geometry_under_cuda_autocast(edit_kind):
    model = _model().cuda()
    model.config = SimpleNamespace(fourier_features_dim=1)
    parameters = {key: value.cuda() for key, value in _parameters().items() if key != "barrier_object_id"}
    parameters["camera_extra_signal"] = torch.empty(4, 0, device="cuda")
    parameters["lidar_extra_signal"] = torch.empty(4, 0, device="cuda")
    original = {key: value.clone() for key, value in parameters.items()}
    tracks = model.get_actor_cuboid_tracks()
    poses = _poses(model)
    if edit_kind != "noop":
        poses[0, :3] += torch.tensor([2.3, -0.7, 0.1], device="cuda")
    if edit_kind == "rotation":
        poses[0, 3:] = torch.nn.functional.normalize(torch.tensor([0.2, 0.4, -0.3, 0.7], device="cuda"), dim=-1)
    model.collector = SimpleNamespace(
        interpolate_tracks_poses=Mock(
            return_value=(poses, torch.ones(3, dtype=torch.bool, device="cuda"), torch.tensor([500] * 3, device="cuda"))
        )
    )

    def collect_layer():
        context = BaseGaussianModel.CollectionContext(
            rendering_data=SimpleNamespace(
                timestamps_startend_us_cpu=torch.tensor([[400, 600]]),
                rays_timestamps_us=None,
            ),
            is_training_batch=False,
            tracks_edit=LayerTrackIds.Edit(cuboid_tracks=tracks, mapping=torch.arange(3, device="cuda")),
        )
        return model.get_layer_data(context, parameters)

    # Use the real barrier -> SH -> base layer-data path; only the native
    # interpolation endpoint is stubbed to isolate mixed-precision transform math.
    reference = collect_layer()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        actual = collect_layer()
    for name, before in original.items():
        value = getattr(actual, name)
        assert value.dtype == torch.float32, name
        torch.testing.assert_close(value, getattr(reference, name), atol=0, rtol=0)
        assert torch.equal(parameters[name], before), name
        if edit_kind == "noop":
            assert torch.equal(value, before), name
