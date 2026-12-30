# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contracts for the opt-in Shape of Motion representation."""

import math

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

from torch import nn

import nurec.models.gaussians.collect as collect
import nurec.models.gaussians.motion_basis_gaussians as motion

from nurec.datasets.tracks import CuboidTracks, TrackFlags
from nurec.models.gaussians.gaussians_model import BaseGaussianModel, RigidGaussianModel
from nurec.models.gaussians.utils import Asset
from nurec.utils.batch import RenderingData
from nurec.utils.geometry import rotation_6d_to_matrix, so3_matrix_to_quat


def _field(
    starts: tuple[int, ...] = (0,),
    ends: tuple[int, ...] = (200_000,),
    *,
    period: int = 100_000,
    bases: int = 2,
) -> motion.MotionBasisResidualField:
    return motion.MotionBasisResidualField(
        track_start_timestamps_us=torch.tensor(starts, dtype=torch.int64),
        track_end_timestamps_us=torch.tensor(ends, dtype=torch.int64),
        knot_period_us=period,
        num_bases=bases,
    )


def _bare_model() -> motion.MotionBasisDeformableGaussianModel:
    model = object.__new__(motion.MotionBasisDeformableGaussianModel)
    nn.Module.__init__(model)
    return model


def test_export_uses_the_deformable_collector_contract() -> None:
    model = _bare_model()
    base = collect.LayerConfigRigid(
        rotation_activation=collect.RotationActivation.NORMALIZE,
        scale_activation=collect.ScaleActivation.EXP,
        density_activation=collect.DensityActivation.SIGMOID,
        fourier_features_dim=1,
        embed_config=None,
    )
    with patch.object(RigidGaussianModel, "get_layer_config", return_value=base):
        config = model.get_layer_config()
    assert isinstance(config, collect.LayerConfigDeformable)
    assert config.fourier_features_dim == base.fourier_features_dim


def test_startup_activation_and_checkpoint_flag_are_preserved() -> None:
    model = _bare_model()
    model.config = cast(
        Any, SimpleNamespace(representation_mode="shape-of-motion", motion_basis=SimpleNamespace(start_iteration=0))
    )
    model.n_active_features = 4
    model.cuboid_tracks = cast(Any, SimpleNamespace(n_tracks=2))
    with patch.object(RigidGaussianModel, "update_step_train_batch_start", return_value={}):
        model.update_step_train_batch_start(0, 0, None)
        assert model.use_motion_basis is True
    saved = model.get_extra_state()
    model.use_motion_basis = False
    model.set_extra_state(saved)
    assert model.use_motion_basis is True


def test_empty_tracks_and_gaussians_are_supported() -> None:
    field = _field((), ())
    rotations, translations = field.interpolate(123)
    assert rotations.shape == (0, 2, 6)
    assert translations.shape == (0, 2, 3)
    positions, offsets = field.transform_positions(
        torch.empty(0, 3), torch.empty(0, dtype=torch.int32), torch.empty(0, 2), 123
    )
    assert positions.shape == (0, 3)
    assert offsets.shape == (0, 4)


def test_epoch_timestamps_keep_sub_frame_precision_and_clamp_per_track() -> None:
    epoch = 1_700_000_000_000_000
    field = _field((epoch, epoch + 10), (epoch + 200, epoch + 310), period=100, bases=1)
    with torch.no_grad():
        field.translations[:, 0, 0] = torch.tensor([0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 13.0])

    _, middle = field.interpolate(torch.tensor([epoch + 50, epoch + 260], dtype=torch.int64))
    torch.testing.assert_close(middle[:, 0, 0], torch.tensor([0.5, 12.5]))
    _, endpoints = field.interpolate(torch.tensor([epoch - 1, epoch + 1000], dtype=torch.int64))
    torch.testing.assert_close(endpoints[:, 0, 0], torch.tensor([0.0, 13.0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_identity_initialization_has_finite_nonzero_motion_gradients() -> None:
    field = _field(bases=2).cuda()
    positions = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 1.0, 0.5]], device="cuda")
    logits = torch.tensor([[0.0, 1.0], [2.0, 0.0]], device="cuda", requires_grad=True)
    transformed, offsets = field.transform_positions(
        positions, torch.tensor([0, 0], dtype=torch.int32, device="cuda"), logits, 50_000
    )
    torch.testing.assert_close(transformed, positions)
    torch.testing.assert_close(offsets, torch.zeros_like(offsets))

    (transformed * positions.new_tensor([[1.0, 2.0, 4.0], [3.0, -2.0, 1.0]])).sum().backward()
    for parameter in (field.rotation_6d, field.translations):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_soft_blend_rotates_translates_and_learns_coefficients() -> None:
    field = _field().cuda()
    with torch.no_grad():
        field.rotation_6d[1] = torch.tensor([-1.0, -1.0, 0.0, 1.0, -1.0, 0.0])
        field.translations[1, 0] = torch.tensor([1.0, 0.0, 0.0])
        field.translations[1, 1] = torch.tensor([0.0, 3.0, 0.0])
    logits = torch.zeros(1, 2, device="cuda", requires_grad=True)
    transformed, offsets = field.transform_positions(
        torch.tensor([[2.0, 4.0, 6.0]], device="cuda"),
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        logits,
        100_000,
    )
    torch.testing.assert_close(transformed, transformed.new_tensor([[-3.5, 3.5, 6.0]]))
    sqrt_half = math.sqrt(0.5)
    torch.testing.assert_close(offsets, offsets.new_tensor([[0.0, 0.0, sqrt_half, sqrt_half - 1.0]]), atol=1e-6, rtol=0)
    transformed.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_checkpoint_round_trip_preserves_different_track_lengths_and_rendered_motion() -> None:
    field = _field((10, 20), (200_010, 350_020))
    generator = torch.Generator().manual_seed(123)
    with torch.no_grad():
        field.rotation_6d.copy_(torch.rand(field.rotation_6d.shape, generator=generator) * 0.2 - 0.1)
        field.translations.copy_(torch.rand(field.translations.shape, generator=generator))
    restored = _field((10, 20), (200_010, 350_020))
    restored.load_state_dict(field.state_dict(), strict=True)
    field.cuda()
    restored.cuda()
    positions = torch.tensor([[1.0, 2.0, 0.0], [-1.0, 0.0, 2.0]], device="cuda")
    args = (
        positions,
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        positions.new_tensor([[1.0, 0.0], [-1.0, 2.0]]),
        125_000,
    )
    for original, reloaded in zip(field.transform_positions(*args), restored.transform_positions(*args)):
        torch.testing.assert_close(original, reloaded, atol=0, rtol=0)
    for name, value in field.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_disabled_regularization_is_never_computed_while_motion_stays_active() -> None:
    model = _bare_model()
    model.config = cast(
        Any,
        SimpleNamespace(
            representation_mode="shape-of-motion", motion_basis=SimpleNamespace(regularization_enabled=False)
        ),
    )
    model.use_motion_basis = True
    model.motion_basis_field = _field((0, 0), (200_000, 200_000), bases=1).cuda()
    with torch.no_grad():
        model.motion_basis_field.translations[:3, 0, 0] = torch.tensor([0.0, 1.0, 2.0])
        model.motion_basis_field.translations[3:, 0, 1] = torch.tensor([0.0, 2.0, 4.0])
    base = collect.LayerDataRigid(
        positions=torch.zeros(3, 3, device="cuda"),
        rotations=torch.zeros(3, 4),
        scales=torch.zeros(3, 3),
        densities=torch.zeros(3, 1),
        extra_signal=torch.zeros(3, 0),
        camera_extra_signal=torch.zeros(3, 0),
        lidar_extra_signal=torch.zeros(3, 0),
        features_albedo=torch.zeros(3, 3),
        features_specular=torch.zeros(3, 0),
        embed_data=None,
        poses=torch.zeros(2, 7),
        keep_mask=torch.ones(2, dtype=torch.bool),
        tracks_ids=torch.tensor([1, 0, 1], dtype=torch.int32, device="cuda"),
    )
    context = BaseGaussianModel.CollectionContext(
        rendering_data=cast(RenderingData, SimpleNamespace()), is_training_batch=True, tracks_edit=None
    )
    context.additional_data["interpolated_track_timestamps"] = (
        torch.tensor([50_000, 150_000], dtype=torch.int64, device="cuda"),
        False,
    )
    with (
        patch.object(RigidGaussianModel, "get_layer_data", return_value=base),
        patch.object(model, "get_frame_timestamp", return_value=100_000),
        patch.object(model, "_motion_regularization", side_effect=AssertionError("regularization must be bypassed")),
        patch.object(model, "_sampled_rigidity_residuals", side_effect=AssertionError("rigidity must be bypassed")),
        patch.object(
            model.motion_basis_field,
            "temporal_acceleration",
            side_effect=AssertionError("acceleration must be bypassed"),
        ),
    ):
        result = model.get_layer_data(context, {"motion_basis_coefficients": torch.zeros(3, 1, device="cuda")})
    torch.testing.assert_close(
        result.deform_positions, base.positions.new_tensor([[0.0, 3.0, 0.0], [0.5, 0.0, 0.0], [0.0, 3.0, 0.0]])
    )
    assert "deform_smoothness" not in context.additional_data
    assert "deform_smoothness_mask" not in context.additional_data


def test_optimizer_wiring_exposes_coefficients_but_not_shared_bases_to_mcmc() -> None:
    model = _bare_model()
    model.config = cast(
        Any, SimpleNamespace(motion_basis=SimpleNamespace(coefficient_optimizer=object(), basis_optimizer=object()))
    )
    model.trainer_config = cast(Any, object())
    model.motion_basis_field = _field()
    model.positions = nn.Parameter(torch.zeros(3, 3))
    model.motion_basis_coefficients = nn.Parameter(torch.zeros(3, 2))
    track_positions = nn.Parameter(torch.zeros(1, 3))
    gaussian_optimizer = {"optimizer": torch.optim.Adam([model.positions])}
    track_optimizer = {"optimizer": torch.optim.Adam([track_positions])}
    coefficient_optimizer = {"optimizer": torch.optim.Adam([model.motion_basis_coefficients])}
    basis_optimizer = {"optimizer": torch.optim.Adam(model.motion_basis_field.parameters())}

    def configure_base(self, name_prefix=""):
        # Current RigidGaussianModel can alias its returned list and self.optimizers.
        self.optimizers = [gaussian_optimizer, track_optimizer]
        return self.optimizers

    with (
        patch.object(RigidGaussianModel, "configure_optimizers", configure_base),
        patch.object(
            model,
            "get_parameters",
            return_value={"positions": model.positions, "motion_basis_coefficients": model.motion_basis_coefficients},
        ),
        patch.object(motion, "configure_optimizers", side_effect=[[coefficient_optimizer], [basis_optimizer]]),
    ):
        configured = model.configure_optimizers("dynamic_deformables")
    assert configured == [gaussian_optimizer, track_optimizer, coefficient_optimizer, basis_optimizer]
    assert model.optimizers == [gaussian_optimizer, coefficient_optimizer]


def test_other_asset_edits_remain_unsupported() -> None:
    with pytest.raises(NotImplementedError, match="Shape-of-Motion"):
        _bare_model().validate_external_gaussian_topology_edit("baked asset editing")


def _editable_tracks(n_tracks: int) -> CuboidTracks:
    return CuboidTracks.Factory.from_numpy(
        tracks_id=[f"t{i}" for i in range(n_tracks)],
        tracks_poses=[np.stack([np.eye(4, dtype=np.float32)] * 2) for _ in range(n_tracks)],
        tracks_timestamps_us=[np.array([10 * i, 10 * i + 200_000], dtype=np.int64) for i in range(n_tracks)],
        tracks_label_class=["person"] * n_tracks,
        tracks_flags=[TrackFlags.DYNAMIC] * n_tracks,
        cuboids_dims=[np.ones(3, dtype=np.float32) for _ in range(n_tracks)],
        device=torch.device("cpu"),
    )


def _editable_model(n_tracks: int = 2) -> motion.MotionBasisDeformableGaussianModel:
    n_gaussians = 2 * n_tracks
    model = _bare_model()
    model._device_indicator = nn.Buffer(torch.tensor(0), persistent=False)
    model.cuboid_tracks = _editable_tracks(n_tracks)
    model.config = cast(Any, SimpleNamespace(tracks_calib={}, fourier_features_dim=1))
    model.trainer_config = cast(Any, object())
    model.tracks_calib = cast(Any, nn.Identity())
    model.time_embed = None
    model.track_albedos = model.track_scales = None
    model.fourier_features_dim = 1
    model.scale_activation, model.scale_activation_inv = cast(Any, torch.exp), cast(Any, torch.log)
    model.overriden_parameters, model.overriden_buffers, model.overriden_state = {}, {}, {}
    for name, width in (
        ("positions", 3),
        ("rotations", 4),
        ("scales", 3),
        ("densities", 1),
        ("features_albedo", 3),
        ("features_specular", 0),
        ("extra_signal", 0),
        ("camera_extra_signal", 0),
        ("lidar_extra_signal", 0),
    ):
        setattr(model, name, nn.Parameter(torch.zeros(n_gaussians, width)))
    model.gaussian_cuboid_ids = nn.Buffer(torch.arange(n_tracks, dtype=torch.int32).repeat(2))
    model.motion_basis_coefficients = nn.Parameter(torch.arange(n_gaussians * 2, dtype=torch.float32).reshape(-1, 2))
    starts, ends = model._track_timestamp_bounds(model.cuboid_tracks)
    model.motion_basis_field = motion.MotionBasisResidualField(
        track_start_timestamps_us=starts, track_end_timestamps_us=ends, num_bases=2
    )
    with torch.no_grad():
        model.positions[:, 0].copy_(torch.arange(n_gaussians))
        model.rotations[:, 3] = 1
        model.motion_basis_field.rotation_6d.fill_(0.1)
        model.motion_basis_field.translations.fill_(0.25)
    return model


def _editable_asset(n_gaussians: int) -> Asset:
    return Asset.from_tensors(
        positions=torch.ones(n_gaussians, 3),
        rotations=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n_gaussians, 1),
        densities=torch.zeros(n_gaussians, 1),
        scales=torch.zeros(n_gaussians, 3),
        features_albedo=torch.zeros(n_gaussians, 3),
        quaternion_format="xyzw",
    )


def test_staged_insertion_preserves_trained_motion_and_restores() -> None:
    asset = _editable_asset(2)
    for n_old in (0, 1):
        model = _editable_model(n_old)
        names = ("positions", "cuboid_tracks", "motion_basis_coefficients", "motion_basis_field")
        originals = {name: getattr(model, name) for name in names}
        coefficients = model.motion_basis_coefficients.detach().clone()
        field_state = {name: value.clone() for name, value in model.motion_basis_field.state_dict().items()}
        expected_ids = model.gaussian_cuboid_ids.tolist()

        for n in range(n_old + 1, n_old + 3):
            tracks = _editable_tracks(n)
            track_id = f"t{n - 1}"
            before = {name: getattr(model, name) for name in names}
            prepared = model.prepare_asset_insertion(
                track_id,
                asset,
                CuboidTracks.Ops.subset_from_tracks_id(tracks, [track_id]),
                torch.zeros(3),
                target_cuboid_tracks=tracks,
                inserted_track_ids={track_id},
            )
            for name, original in before.items():
                assert getattr(model, name) is original
            model.apply_prepared_asset_insertion(prepared)

            expected_ids.extend([n - 1, n - 1])
            assert model.motion_basis_coefficients.shape == (len(expected_ids), 2)
            assert model.gaussian_cuboid_ids.tolist() == expected_ids
            torch.testing.assert_close(model.motion_basis_coefficients[: 2 * n_old], coefficients, rtol=0, atol=0)
            field = model.motion_basis_field
            for name, value in field_state.items():
                torch.testing.assert_close(field.state_dict()[name][: len(value)], value, rtol=0, atol=0)
            # 200 ms tracks need three normal knots, all identity for new actors.
            assert field.track_num_knots.tolist() == [3] * n
            assert torch.count_nonzero(field.rotation_6d[n_old * 3 :]) == 0
            assert torch.count_nonzero(field.translations[n_old * 3 :]) == 0

        model.restore_training_parameters()
        for name, original in originals.items():
            assert getattr(model, name) is original
        assert not model.overriden_parameters
        assert not model.overriden_state


def test_track_replacement_preserves_other_motion_and_restores_training_state() -> None:
    model = _editable_model()
    originals = dict(model.named_parameters(recurse=False))
    ids, field, tracks = model.gaussian_cuboid_ids, model.motion_basis_field, model.cuboid_tracks
    field_state = {name: value.clone() for name, value in field.state_dict().items()}
    before, before_rotation = _reference_transform(
        field, model.positions, ids, model.motion_basis_coefficients, 100_000
    )
    asset = _editable_asset(3)

    assert model.track_ply_override("t1", asset, torch.eye(4), torch.zeros(3))
    assert model.cuboid_tracks is tracks
    torch.testing.assert_close(model.gaussian_cuboid_ids, ids.new_tensor([0, 0, 1, 1, 1]))
    torch.testing.assert_close(model.motion_basis_coefficients[:2], originals["motion_basis_coefficients"][[0, 2]])
    assert torch.count_nonzero(model.motion_basis_coefficients[2:]) == 0
    after, after_rotation = _reference_transform(
        model.motion_basis_field, model.positions, model.gaussian_cuboid_ids, model.motion_basis_coefficients, 100_000
    )
    torch.testing.assert_close(after[:2], before[[0, 2]])
    torch.testing.assert_close(after_rotation[:2], before_rotation[[0, 2]])
    torch.testing.assert_close(after[2:], asset.positions)
    assert torch.count_nonzero(after_rotation[2:]) == 0
    offset = int(field.track_knot_offsets[1])
    assert torch.count_nonzero(model.motion_basis_field.rotation_6d[offset:]) == 0
    assert torch.count_nonzero(model.motion_basis_field.translations[offset:]) == 0

    model.restore_training_parameters()
    for name, parameter in originals.items():
        assert getattr(model, name) is parameter
    assert model.gaussian_cuboid_ids is ids
    assert model.motion_basis_field is field
    for name, value in field.state_dict().items():
        torch.testing.assert_close(value, field_state[name], rtol=0, atol=0)


@pytest.mark.parametrize(("size", "expected"), [(2.0, [False, True, True, False]), (10.0, [False] * 4)])
def test_trajectory_removal_keeps_coefficients_aligned_and_restores_training_state(size, expected) -> None:
    model = _editable_model()
    with torch.no_grad():
        model.positions[:, 0].copy_(torch.tensor([0.0, 2.0, 3.0, 0.5]))
    originals = dict(model.named_parameters(recurse=False))
    ids, field, tracks = model.gaussian_cuboid_ids, model.motion_basis_field, model.cuboid_tracks
    keep_mask = model.remove_gaussians_in_trajectories([torch.eye(4)[None]], [torch.full((3,), size)])

    torch.testing.assert_close(keep_mask, torch.tensor(expected))
    torch.testing.assert_close(model.positions, originals["positions"][keep_mask])
    torch.testing.assert_close(model.gaussian_cuboid_ids, ids[keep_mask])
    torch.testing.assert_close(model.motion_basis_coefficients, originals["motion_basis_coefficients"][keep_mask])
    assert model.motion_basis_field is field
    assert model.cuboid_tracks is tracks
    assert tracks.tracks_id == ["t0", "t1"]
    assert tracks.n_tracks == 2

    model.restore_training_parameters()
    for name, parameter in originals.items():
        assert getattr(model, name) is parameter
    assert model.gaussian_cuboid_ids is ids
    assert model.motion_basis_field is field
    assert model.cuboid_tracks is tracks


def _reference_transform(field, positions, ids, logits, query):
    """PyTorch reference for the fused CUDA outputs and gradients."""
    rotations, translations = field.interpolate(query)
    weights = logits.softmax(-1)
    rotation = rotation_6d_to_matrix(torch.einsum("nb,nbd->nd", weights, rotations[ids]))
    moved = torch.einsum("nij,nj->ni", rotation, positions) + torch.einsum("nb,nbd->nd", weights, translations[ids])
    quaternion = so3_matrix_to_quat(rotation, unbatch=False)
    return moved, quaternion - quaternion.new_tensor([0, 0, 0, 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("configuration", "output"),
    [
        ("identity", "both"),
        ("random", "both"),
        ("half_turn", "both"),
        ("half_turn_ties", "both"),
        ("degenerate", "both"),
        ("tiny", "both"),
        ("random", "positions"),
        ("random", "quaternions"),
    ],
)
def test_fused_transform_outputs_and_gradients(configuration, output):
    torch.manual_seed(7)
    epoch = 1_700_000_000_000_000
    bases = 1 if configuration in ("half_turn_ties", "degenerate", "tiny") else 12
    field = _field((epoch, epoch + 31, epoch), (epoch + 500, epoch + 232, epoch), period=100, bases=bases).cuda()
    with torch.no_grad():
        field.translations.normal_(0, 0.3)
        if configuration == "random":
            field.rotation_6d.normal_(0, 0.8)
        elif configuration == "half_turn":
            # Exercise all three diagonal quaternion branches, in addition to trace.
            field.rotation_6d[:, :, 0] = -2
            field.rotation_6d[::3, :, 0] = 0
            field.rotation_6d[::2, :, 4] = -2
        elif configuration == "half_turn_ties":
            # Half turns about (1, -1, 0), (1, 0, -1), and (0, 1, -1).
            # Tied diagonals must select the first maximum: choosing the other
            # axis flips the quaternion sign. One basis keeps these ties exact.
            rotations = field.rotation_6d.new_tensor(
                [[-1, -1, 0, -1, -1, 0], [-1, 0, -1, 0, -2, 0], [-2, 0, 0, 0, -1, -1]]
            )
            field.rotation_6d[:, 0] = rotations.repeat_interleave(field.track_num_knots, dim=0)
        elif configuration in ("degenerate", "tiny"):
            field.rotation_6d[:, :, 0] = -1
            field.rotation_6d[:, :, 4] = -1
            if configuration == "tiny":
                field.rotation_6d[:, :, 1] = 1e-13
                field.rotation_6d[:, :, 5] = 1e-13
    n = 133
    positions = torch.randn(n, 6, device="cuda")[:, ::2].requires_grad_()
    logits = torch.randn(n, bases * 2, device="cuda")[:, ::2].requires_grad_()
    ids = torch.randint(0, 3, (n * 2,), dtype=torch.int32, device="cuda")[::2]
    inputs = positions, logits, field.rotation_6d, field.translations
    for query in (epoch - 1, epoch + 10_000, torch.tensor([epoch + 125, epoch + 232, epoch], device="cuda")):
        actual = field.transform_positions(positions, ids, logits, query)
        expected = _reference_transform(field, positions, ids, logits, query)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-6)
        selected = {"both": (0, 1), "positions": (0,), "quaternions": (1,)}[output]
        upstream = [torch.randn(n, (3, 4)[i] * 2, device="cuda")[:, ::2] for i in selected]
        gradients = torch.autograd.grad([actual[i] for i in selected], inputs, upstream, allow_unused=True)
        references = torch.autograd.grad([expected[i] for i in selected], inputs, upstream, allow_unused=True)
        for a, b in zip(gradients, references):
            if b is None:
                assert a is None
                continue
            assert a is not None
            # Relative tolerance covers large gradients without weakening checks near zero.
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_position_offsets_match_external_subtraction():
    torch.manual_seed(7)
    field = _field((0, 100), (1000, 500), period=100, bases=2).cuda()
    with torch.no_grad():
        field.rotation_6d.normal_(0, 0.2)
        field.translations.normal_(0, 0.2)
        first_track_knots = int(field.track_num_knots[0])
        field.rotation_6d[:first_track_knots].zero_()
        field.translations[:first_track_knots].fill_(1)
    positions = torch.randn(133, 6, device="cuda")[:, ::2]
    positions[0] = 2**24  # (x + 1) - x rounds to zero; (R - I)x + t would return one.
    positions.requires_grad_()
    logits = torch.randn(133, 4, device="cuda")[:, ::2]
    logits[0] = 0
    logits.requires_grad_()
    ids = torch.arange(133, dtype=torch.int32, device="cuda") % 2
    query = torch.tensor([450, 300], device="cuda")
    actual = field.transform_positions(positions, ids, logits, query, return_offsets=True)
    moved, quaternions = field.transform_positions(positions, ids, logits, query)
    expected = moved - positions, quaternions
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(actual[0][0], torch.zeros_like(actual[0][0]), atol=0, rtol=0)

    inputs = positions, logits, field.rotation_6d, field.translations
    upstream = [torch.randn_like(value) for value in actual]
    gradients = torch.autograd.grad(actual, inputs, upstream)
    references = torch.autograd.grad(expected, inputs, upstream)
    torch.testing.assert_close(gradients[0], references[0], atol=0, rtol=0)
    torch.testing.assert_close(gradients[0][::2], torch.zeros_like(gradients[0][::2]), atol=0, rtol=0)
    for a, b in zip(gradients[1:], references[1:]):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_transform_stream_and_compiled_backward():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        field = _field((0, 100), (1000, 500), period=100, bases=3).cuda()
        with torch.no_grad():
            field.rotation_6d.normal_(0, 0.2)
            field.translations.normal_(0, 0.2)
        positions = torch.randn(4097, 3, device="cuda", requires_grad=True)
        logits = torch.randn(4097, 3, device="cuda", requires_grad=True)
        ids = torch.arange(4097, dtype=torch.int32, device="cuda") % 2
        query = torch.tensor([450, 300], device="cuda")
        compiled = torch.compile(field.transform_positions, backend="aot_eager", fullgraph=True)
        actual = compiled(positions, ids, logits, query)
        expected = _reference_transform(field, positions, ids, logits, query)
        inputs = positions, logits, field.rotation_6d, field.translations
        grads = torch.autograd.grad(sum(x.square().sum() for x in actual), inputs)
        ref_grads = torch.autograd.grad(sum(x.square().sum() for x in expected), inputs)
    stream.synchronize()
    for a, b in zip((*actual, *grads), (*expected, *ref_grads)):
        torch.testing.assert_close(a, b, atol=1e-3, rtol=2e-4)
