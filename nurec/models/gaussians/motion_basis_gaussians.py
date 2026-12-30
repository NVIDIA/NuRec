# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tracked Shape-of-Motion bases with duration-based, packed control points."""

from __future__ import annotations

import copy
import math

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional, Tuple

import torch

from torch import nn

import nurec.models.gaussians.collect as collect

from nurec.config.model import MotionBasisDeformableGaussiansLayerConfig
from nurec.config.trainer import TrainerConfig
from nurec.datasets.summary import DataSourceSummary
from nurec.datasets.tracks import CuboidTracks
from nurec.libs.motion_basis import transform_motion_bases
from nurec.models.base import BaseModel
from nurec.models.gaussians.gaussians_model import BaseGaussianModel, PreparedRigidAssetInsertion, RigidGaussianModel
from nurec.models.gaussians.initializations import BaseInitialization
from nurec.models.gaussians.utils import Asset, RGBPostProcessing
from nurec.models.tracks_calib import make_row_grad_hook
from nurec.utils.cuda_rng import get_cuda_generator
from nurec.utils.optim import OptimizerLRSchedulerConfig, configure_optimizers
from nurec.utils.profiling import ScopedTimer
from nurec.utils.trainer import adjust_step_for_world_size


class MotionBasisResidualField(nn.Module):
    """Compact object-local SE(3) residual trajectories from Shape of Motion.

    Each track has max(2, ceil(duration / knot_period_us) + 1) uniformly
    spaced control points over its own timestamp bounds. Tracks are packed
    together without padding, so long tracks get more temporal capacity and
    short tracks do not reserve unused rows. Absolute timestamps stay int64
    until after subtraction. Queries outside a track clamp to its endpoints.
    Rotation parameters use NRE's identity-centered continuous 6D convention.
    """

    def __init__(
        self,
        *,
        track_start_timestamps_us: torch.Tensor,
        track_end_timestamps_us: torch.Tensor,
        knot_period_us: int = 100_000,
        num_bases: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if track_start_timestamps_us.shape != track_end_timestamps_us.shape:
            raise ValueError("Motion-basis track timestamp bounds must have identical shapes")
        if track_start_timestamps_us.ndim != 1:
            raise ValueError("Motion-basis track timestamp bounds must be one-dimensional")
        if knot_period_us <= 0:
            raise ValueError("Motion-basis knot_period_us must be positive")
        if num_bases < 1:
            raise ValueError("Motion-basis trajectories require at least one basis")

        starts = track_start_timestamps_us.to(dtype=torch.int64)
        ends = track_end_timestamps_us.to(dtype=torch.int64)
        if bool((ends < starts).any()):
            raise ValueError("Motion-basis track end timestamps must not precede their starts")

        self.track_start_timestamps_us = nn.Buffer(starts, persistent=True)
        self.track_end_timestamps_us = nn.Buffer(ends, persistent=True)
        self.knot_period_us = knot_period_us
        self.num_bases = num_bases
        durations = ends - starts
        knot_counts = (torch.div(durations + knot_period_us - 1, knot_period_us, rounding_mode="floor") + 1).clamp_min(
            2
        )
        self.track_num_knots = nn.Buffer(knot_counts, persistent=True)
        self.track_knot_offsets = nn.Buffer(knot_counts.cumsum(0) - knot_counts, persistent=True)
        shape = (int(knot_counts.sum().item()), num_bases)
        # Zero is exactly identity in rotation_6d_to_matrix's centered convention.
        self.rotation_6d = nn.Parameter(torch.zeros((*shape, 6), dtype=dtype, device=starts.device))
        self.translations = nn.Parameter(torch.zeros((*shape, 3), dtype=dtype, device=starts.device))

    def interpolate(self, timestamp_us: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Interpolate at a shared scalar or one timestamp per track."""
        starts = self.track_start_timestamps_us
        ends = self.track_end_timestamps_us
        if starts.numel() == 0:
            return self.rotation_6d, self.translations

        query = torch.as_tensor(timestamp_us, dtype=torch.int64, device=starts.device)
        if query.ndim > 1 or (query.ndim == 1 and query.shape != starts.shape):
            raise ValueError("Motion-basis timestamps must be scalar or one per track")
        durations = ends - starts
        elapsed = (query - starts).clamp_min(0)
        elapsed = torch.minimum(elapsed, durations)
        fractions = torch.where(
            durations > 0,
            elapsed.to(self.rotation_6d.dtype) / durations.clamp_min(1).to(self.rotation_6d.dtype),
            torch.zeros_like(elapsed, dtype=self.rotation_6d.dtype),
        )
        knot_positions = fractions * (self.track_num_knots - 1)
        lower = knot_positions.floor().to(torch.long)
        upper = torch.minimum(lower + 1, self.track_num_knots - 1)
        alpha = (knot_positions - lower).view(-1, 1, 1)
        lower = lower + self.track_knot_offsets
        upper = upper + self.track_knot_offsets

        rotations = torch.lerp(self.rotation_6d[lower], self.rotation_6d[upper], alpha)
        translations = torch.lerp(self.translations[lower], self.translations[upper], alpha)
        return rotations, translations

    def transform_positions(
        self,
        positions: torch.Tensor,
        track_ids: torch.Tensor,
        coefficient_logits: torch.Tensor,
        timestamp_us: int | torch.Tensor,
        *,
        return_offsets: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return transformed positions (or position offsets) and quaternion offsets."""
        if positions.shape[0] == 0:
            return positions - positions if return_offsets else positions, positions.new_empty((0, 4))
        if coefficient_logits.shape != (positions.shape[0], self.num_bases):
            raise ValueError(
                "Motion-basis coefficients must have shape "
                f"({positions.shape[0]}, {self.num_bases}), got {tuple(coefficient_logits.shape)}"
            )

        query = torch.as_tensor(timestamp_us, dtype=torch.int64, device=positions.device)
        return transform_motion_bases(
            positions,
            coefficient_logits,
            self.rotation_6d,
            self.translations,
            track_ids,
            self.track_start_timestamps_us,
            self.track_end_timestamps_us,
            self.track_num_knots,
            self.track_knot_offsets,
            query,
            return_offsets=return_offsets,
        )

    def temporal_acceleration(self, timestamp_us: int | torch.Tensor, delta_us: int) -> torch.Tensor:
        """Finite-difference basis acceleration for persistent-motion regularization."""
        rotations_before, translations_before = self.interpolate(timestamp_us - delta_us)
        rotations, translations = self.interpolate(timestamp_us)
        rotations_after, translations_after = self.interpolate(timestamp_us + delta_us)
        rotation_acceleration = rotations_before - 2.0 * rotations + rotations_after
        translation_acceleration = translations_before - 2.0 * translations + translations_after
        return torch.cat([rotation_acceleration, translation_acceleration], dim=-1)


@dataclass(frozen=True, slots=True)
class _PreparedMotionBasisInsertion:
    coefficients: nn.Parameter
    field: MotionBasisResidualField


def _validate_motion_basis_representation_config(config: Any) -> None:
    """Reject a mismatched representation when restoring or constructing this model."""

    representation_mode = getattr(config, "representation_mode", None)
    if representation_mode != "shape-of-motion":
        raise ValueError(
            "MotionBasisDeformableGaussianModel requires representation_mode='shape-of-motion'; "
            f"got {representation_mode!r}"
        )


class MotionBasisDeformableGaussianModel(RigidGaussianModel):
    """Tracked deformables with per-instance Shape-of-Motion residual bases.

    NRE's calibrated cuboid trajectory supplies coarse object motion. This model
    transforms each Gaussian in that cuboid's local frame with a soft blend of
    persistent SE(3) residual bases before the existing rigid collector applies
    the tracked pose. Per-Gaussian coefficient logits are explicit cached state,
    so rendering does not evaluate an MLP or hash grid.
    """

    config: MotionBasisDeformableGaussiansLayerConfig  # type: ignore[assignment]
    motion_basis_coefficients: nn.Parameter | nn.UninitializedParameter

    def __init__(
        self,
        config: MotionBasisDeformableGaussiansLayerConfig,
        trainer_config: TrainerConfig,
        datasource: DataSourceSummary,
        init_from_datasource: bool,
        initializer: Optional[BaseInitialization],
        precision: Optional[int] = None,
        cuboid_tracks: Optional[CuboidTracks] = None,
        start_end_timestamp_us: Optional[Tuple[int, int]] = None,
    ) -> None:
        _validate_motion_basis_representation_config(config)
        super().__init__(
            config,
            trainer_config,
            datasource,
            init_from_datasource,
            initializer,
            precision,
            cuboid_tracks,
            start_end_timestamp_us,
        )
        motion_config = self.config.motion_basis.model_copy(
            update={
                "start_iteration": adjust_step_for_world_size(trainer_config, self.config.motion_basis.start_iteration)
            },
            deep=True,
        )
        self.config = self.config.model_copy(update={"motion_basis": motion_config}, deep=True)

        packinfo = self.cuboid_tracks.tracks_packinfo.long()
        timestamps = self.cuboid_tracks.tracks_timestamps_us
        starts, ends = self._track_timestamp_bounds(self.cuboid_tracks)
        self.motion_basis_field = MotionBasisResidualField(
            track_start_timestamps_us=starts,
            track_end_timestamps_us=ends,
            knot_period_us=motion_config.knot_period_us,
            num_bases=motion_config.num_bases,
        )
        self.motion_basis_coefficients = nn.UninitializedParameter()

        gaps = timestamps[1:] - timestamps[:-1]
        # Packed tracks are adjacent in the flattened timestamp tensor. Exclude
        # every between-track boundary explicitly: a positive boundary jump is
        # not a frame interval and can otherwise inflate the rigidity horizon.
        internal_gap_mask = torch.ones_like(gaps, dtype=torch.bool)
        track_boundary_indices = packinfo[1:, 0] - 1
        internal_gap_mask[track_boundary_indices] = False
        gaps = gaps[internal_gap_mask & (gaps > 0)]
        self.motion_basis_frame_step_us = int(gaps.median().item()) if gaps.numel() else 1
        self.use_motion_basis = False

    @staticmethod
    def _track_timestamp_bounds(cuboid_tracks: CuboidTracks) -> tuple[torch.Tensor, torch.Tensor]:
        packinfo = cuboid_tracks.tracks_packinfo.long()
        if bool((packinfo[:, 1] <= 0).any()):
            raise ValueError("Motion-basis cuboid tracks must contain at least one pose per track")
        timestamps = cuboid_tracks.tracks_timestamps_us
        return timestamps[packinfo[:, 0]], timestamps[packinfo[:, 0] + packinfo[:, 1] - 1]

    @staticmethod
    def _basis_anchor_directions(num_bases: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Deterministic approximately uniform unit-sphere anchors."""
        index = torch.arange(num_bases, device=device, dtype=dtype)
        z = 1.0 - 2.0 * (index + 0.5) / num_bases
        radius = torch.sqrt((1.0 - z.square()).clamp_min(0.0))
        angle = index * (math.pi * (3.0 - math.sqrt(5.0)))
        return torch.stack([radius * torch.cos(angle), radius * torch.sin(angle), z], dim=-1)

    def _initialize_motion_basis_coefficients(self) -> None:
        positions = self.positions.detach()
        track_ids = self.gaussian_cuboid_ids.long()
        num_bases = self.config.motion_basis.num_bases
        anchors = self._basis_anchor_directions(num_bases, device=positions.device, dtype=positions.dtype)
        half_dims = 0.5 * self.cuboid_tracks.cuboids_dims.to(positions).clamp_min(1.0e-6)
        normalized_positions = positions / half_dims[track_ids]
        distances = torch.linalg.vector_norm(normalized_positions[:, None, :] - anchors[None, :, :], dim=-1)
        logits = -self.config.motion_basis.coefficient_temperature * distances
        self.motion_basis_coefficients = nn.Parameter(logits.contiguous())

    def initialize_gaussians_from_datasource(
        self,
        initializer: BaseInitialization,
        datasource: DataSourceSummary,
        cuboid_tracks: Optional[CuboidTracks] = None,
    ) -> None:
        super().initialize_gaussians_from_datasource(initializer, datasource, cuboid_tracks)
        self._initialize_motion_basis_coefficients()
        initialize_motion_bases = getattr(initializer, "initialize_motion_bases", None)
        if callable(initialize_motion_bases):
            initialize_motion_bases(self)

    def _validate_fields(self) -> None:
        super()._validate_fields()
        expected = (self.get_num_gaussians(), self.config.motion_basis.num_bases)
        assert self.motion_basis_coefficients.shape == expected, (
            f"motion_basis_coefficients has shape {tuple(self.motion_basis_coefficients.shape)}, expected {expected}"
        )

    def configure_sharded_params_and_buffers(self) -> list[str]:
        names = super().configure_sharded_params_and_buffers()
        BaseModel.mark_as_sharded(self.motion_basis_coefficients)
        return names + ["motion_basis_coefficients"]

    def get_parameters(self) -> dict[str, torch.Tensor]:
        return {**super().get_parameters(), "motion_basis_coefficients": self.motion_basis_coefficients}

    def get_layer_config(self) -> collect.LayerConfigDeformable:
        layer_config = super().get_layer_config()
        assert isinstance(layer_config, collect.LayerConfigRigid)
        return collect.LayerConfigDeformable(
            rotation_activation=layer_config.rotation_activation,
            scale_activation=layer_config.scale_activation,
            density_activation=layer_config.density_activation,
            fourier_features_dim=layer_config.fourier_features_dim,
            embed_config=layer_config.embed_config,
        )

    def _sampled_rigidity_residuals(
        self,
        positions: torch.Tensor,
        track_ids: torch.Tensor,
        coefficient_logits: torch.Tensor,
        timestamp_us: int | torch.Tensor,
        track_keep_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sample_count = min(self.config.motion_basis.rigidity_num_samples, positions.shape[0])
        neighbor_count = min(self.config.motion_basis.rigidity_num_neighbors, sample_count - 1)
        if neighbor_count <= 0:
            empty = positions.new_empty((0, 1))
            return empty, empty

        generator = get_cuda_generator(positions.device) if positions.is_cuda else None
        sample_indices = torch.randint(
            positions.shape[0],
            (sample_count,),
            device=positions.device,
            generator=generator,
        )
        sampled_positions = positions[sample_indices]
        sampled_track_ids = track_ids[sample_indices]
        sampled_coefficients = coefficient_logits[sample_indices]

        canonical_distances = torch.cdist(sampled_positions.float(), sampled_positions.float())
        same_track = sampled_track_ids[:, None] == sampled_track_ids[None, :]
        same_row = sample_indices[:, None] == sample_indices[None, :]
        candidate_distances = canonical_distances.masked_fill(~same_track | same_row, float("inf"))
        neighbor_distances, neighbor_indices = torch.topk(candidate_distances, k=neighbor_count, dim=-1, largest=False)
        valid_pairs = torch.isfinite(neighbor_distances)

        delta_us = self.config.motion_basis.rigidity_frame_steps * self.motion_basis_frame_step_us
        positions_at_t, _ = self.motion_basis_field.transform_positions(
            sampled_positions, sampled_track_ids, sampled_coefficients, timestamp_us
        )
        positions_at_future, _ = self.motion_basis_field.transform_positions(
            sampled_positions, sampled_track_ids, sampled_coefficients, timestamp_us + delta_us
        )
        positions_at_neighbor_t = positions_at_t[neighbor_indices]
        positions_at_neighbor_future = positions_at_future[neighbor_indices]
        distances_at_t = torch.linalg.vector_norm(positions_at_t[:, None] - positions_at_neighbor_t, dim=-1)
        distances_at_future = torch.linalg.vector_norm(
            positions_at_future[:, None] - positions_at_neighbor_future, dim=-1
        )
        distance_weights = torch.exp(-2.0 * neighbor_distances.nan_to_num(posinf=0.0)).sqrt()
        residuals = (distances_at_future - distances_at_t) * distance_weights
        pair_keep = track_keep_mask[sampled_track_ids.long()].unsqueeze(1) & valid_pairs
        return residuals.reshape(-1, 1), pair_keep.reshape(-1, 1).to(residuals.dtype)

    def _motion_regularization(
        self,
        positions: torch.Tensor,
        track_ids: torch.Tensor,
        coefficient_logits: torch.Tensor,
        timestamp_us: int | torch.Tensor,
        track_keep_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rigidity, rigidity_mask = self._sampled_rigidity_residuals(
            positions, track_ids, coefficient_logits, timestamp_us, track_keep_mask
        )
        delta_us = self.config.motion_basis.rigidity_frame_steps * self.motion_basis_frame_step_us
        acceleration = self.motion_basis_field.temporal_acceleration(timestamp_us, delta_us)
        acceleration_mask = track_keep_mask[:, None, None].expand_as(acceleration)
        return (
            torch.cat([rigidity, acceleration.reshape(-1, 1)], dim=0),
            torch.cat([rigidity_mask, acceleration_mask.reshape(-1, 1).to(acceleration.dtype)], dim=0),
        )

    def get_layer_data(
        self, context: BaseGaussianModel.CollectionContext, gathered_parameters: dict[str, torch.Tensor]
    ) -> collect.LayerDataDeformable:
        _validate_motion_basis_representation_config(self.config)
        base_layer_data = super().get_layer_data(context, gathered_parameters)
        deform_positions = None
        deform_rotations = None
        track_ids = base_layer_data.tracks_ids

        if self.use_motion_basis and track_ids.numel() > 0:
            with ScopedTimer("MotionBasisDeformableGaussianModel/motion_basis"):
                timestamp_us = context.additional_data["interpolated_track_timestamps"][0]
                positions = base_layer_data.positions
                coefficients = gathered_parameters["motion_basis_coefficients"]
                deform_positions, deform_rotations = self.motion_basis_field.transform_positions(
                    positions, track_ids, coefficients, timestamp_us, return_offsets=True
                )

                if context.is_training_batch and self.config.motion_basis.regularization_enabled:
                    regularization, regularization_mask = self._motion_regularization(
                        positions,
                        track_ids,
                        coefficients,
                        timestamp_us,
                        base_layer_data.keep_mask,
                    )
                    context.additional_data["deform_smoothness"] = (regularization, True)
                    context.additional_data["deform_smoothness_mask"] = (regularization_mask, True)

        return collect.LayerDataDeformable(
            positions=base_layer_data.positions,
            rotations=base_layer_data.rotations,
            scales=base_layer_data.scales,
            densities=base_layer_data.densities,
            extra_signal=base_layer_data.extra_signal,
            camera_extra_signal=base_layer_data.camera_extra_signal,
            lidar_extra_signal=base_layer_data.lidar_extra_signal,
            features_albedo=base_layer_data.features_albedo,
            features_specular=base_layer_data.features_specular,
            embed_data=base_layer_data.embed_data,
            poses=base_layer_data.poses,
            keep_mask=base_layer_data.keep_mask,
            tracks_ids=track_ids,
            deform_positions=deform_positions,
            deform_rotations=deform_rotations,
        )

    def configure_optimizers(self, name_prefix: str = "") -> list[OptimizerLRSchedulerConfig]:
        base_optimizers = super().configure_optimizers(name_prefix)
        # The parent may append track/calibration optimizers to the same list
        # referenced by self.optimizers. Only Gaussian-row optimizers belong
        # in the topology strategy: shared track parameters must not be resized.
        row_parameter_ids = {id(value) for value in self.get_parameters().values() if isinstance(value, nn.Parameter)}
        base_topology_optimizers = []
        for entry in base_optimizers:
            membership = [
                id(parameter) in row_parameter_ids
                for group in entry["optimizer"].param_groups
                for parameter in group["params"]
            ]
            if any(membership):
                if not all(membership):
                    raise ValueError("Motion-basis topology requires separate Gaussian-row and shared optimizers")
                base_topology_optimizers.append(entry)
        coefficient_optimizers = configure_optimizers(
            self.config.motion_basis.coefficient_optimizer,
            self.trainer_config,
            self,
            name_prefix,
        )
        # Coefficients are row-aligned Gaussian state, so topology strategies
        # must see and resize their optimizer state together with the base rows.
        topology_optimizers = [*base_topology_optimizers, *coefficient_optimizers]
        self.optimizers = topology_optimizers
        basis_optimizers = configure_optimizers(
            self.config.motion_basis.basis_optimizer,
            self.trainer_config,
            self.motion_basis_field,
            f"{name_prefix}.motion_basis_field" if name_prefix else "motion_basis_field",
        )
        return [*base_optimizers, *coefficient_optimizers, *basis_optimizers]

    def update_step_train_batch_start(self, epoch: int, global_step: int, system, **kwargs) -> dict[str, torch.Tensor]:
        _validate_motion_basis_representation_config(self.config)
        self.use_motion_basis = global_step >= self.config.motion_basis.start_iteration
        return super().update_step_train_batch_start(epoch, global_step, system, **kwargs)

    def freeze_tracks(self, frozen_track_indices: Sequence[int]) -> None:
        super().freeze_tracks(frozen_track_indices)
        frozen = [int(track) for track in frozen_track_indices]
        if not frozen:
            return
        trainable = torch.ones(self.cuboid_tracks.n_tracks, dtype=torch.bool)
        trainable[torch.tensor(frozen, dtype=torch.long)] = False
        # Basis parameters are packed by control point, rather than by track.
        knot_trainable = torch.repeat_interleave(trainable, self.motion_basis_field.track_num_knots.cpu())
        for parameter in self.motion_basis_field.parameters():
            parameter.register_hook(make_row_grad_hook(knot_trainable))

    def validate_external_gaussian_topology_edit(self, operation: str) -> None:
        """Allow the external edits that preserve SoM's row and track state."""
        if operation not in {"asset insertion", "track PLY replacement", "trajectory Gaussian removal"}:
            raise NotImplementedError(f"{operation} is not supported by Shape-of-Motion layers")

    def prepare_asset_insertion(
        self,
        track_id: str,
        asset: Asset,
        cuboid_tracks: CuboidTracks,
        dims_offset: torch.Tensor,
        rgb_post_processing: RGBPostProcessing | None = None,
        *,
        target_cuboid_tracks: CuboidTracks | None = None,
        inserted_track_ids: set[str] | None = None,
    ) -> PreparedRigidAssetInsertion:
        """Stage inference-only insertion with identity residual motion for new tracks.

        As with the grid/MLP layer, inserted assets follow their cuboid trajectory
        without articulation. Restore training parameters before resuming training.
        """
        prepared = super().prepare_asset_insertion(
            track_id,
            asset,
            cuboid_tracks,
            dims_offset,
            rgb_post_processing,
            target_cuboid_tracks=target_cuboid_tracks,
            inserted_track_ids=inserted_track_ids,
        )
        original = self.motion_basis_field
        starts, ends = self._track_timestamp_bounds(prepared.cuboid_tracks)
        starts = starts.to(original.track_start_timestamps_us.device)
        ends = ends.to(original.track_end_timestamps_us.device)
        n_tracks = original.track_start_timestamps_us.numel()
        if not torch.equal(starts[:n_tracks], original.track_start_timestamps_us) or not torch.equal(
            ends[:n_tracks], original.track_end_timestamps_us
        ):
            raise ValueError("Motion-basis insertion must preserve existing track timestamp bounds")
        field = MotionBasisResidualField(
            track_start_timestamps_us=starts,
            track_end_timestamps_us=ends,
            knot_period_us=original.knot_period_us,
            num_bases=original.num_bases,
            dtype=original.rotation_6d.dtype,
        )
        # Keep the normal duration-based layout for checkpoint compatibility.
        # New bases remain zero (identity); zero coefficient logits alone would
        # only produce uniform blending, not disable a nonidentity basis.
        with torch.no_grad():
            n_knots = original.rotation_6d.shape[0]
            field.rotation_6d[:n_knots].copy_(original.rotation_6d)
            field.translations[:n_knots].copy_(original.translations)
        field.rotation_6d.requires_grad_(original.rotation_6d.requires_grad)
        field.translations.requires_grad_(original.translations.requires_grad)
        field.train(original.training)
        coefficients = self.motion_basis_coefficients
        n_inserted = prepared.positions.shape[0] - coefficients.shape[0]
        coefficients = nn.Parameter(
            torch.cat([coefficients, coefficients.new_zeros(n_inserted, original.num_bases)]),
            requires_grad=coefficients.requires_grad,
        )
        return replace(prepared, model_specific_state=_PreparedMotionBasisInsertion(coefficients, field))

    def _apply_prepared_asset_insertion_model_state(self, prepared: object) -> None:
        if not isinstance(prepared, _PreparedMotionBasisInsertion):
            raise TypeError("Expected prepared motion-basis insertion state")
        self.motion_basis_coefficients = prepared.coefficients
        self.motion_basis_field = prepared.field

    def track_ply_override(
        self,
        track_id: str,
        asset: Asset,
        transform: torch.Tensor,
        dims_offset: torch.Tensor,
    ) -> bool:
        """Replace an actor with a rigid asset while preserving other actors' motion."""
        if track_id not in self.cuboid_tracks.tracks_id:
            return super().track_ply_override(track_id, asset, transform, dims_offset)
        self.validate_external_gaussian_topology_edit("track PLY replacement")
        track_index = self.cuboid_tracks.tracks_id.index(track_id)
        keep_mask = self.gaussian_cuboid_ids != track_index
        logits = self.motion_basis_coefficients
        coefficients = nn.Parameter(
            torch.cat([logits[keep_mask], logits.new_zeros(asset.positions.shape[0], logits.shape[1])]),
            requires_grad=logits.requires_grad,
        )

        # The rollback snapshot holds the original field by reference.
        field = copy.deepcopy(self.motion_basis_field)
        start = int(field.track_knot_offsets[track_index].item())
        end = start + int(field.track_num_knots[track_index].item())
        with torch.no_grad():
            field.rotation_6d[start:end].zero_()
            field.translations[start:end].zero_()

        if not super().track_ply_override(track_id, asset, transform, dims_offset):
            return False
        self.motion_basis_coefficients = coefficients
        self.motion_basis_field = field
        return True

    def save_training_parameters(self) -> None:
        first_save = len(self.overriden_parameters) == 0
        super().save_training_parameters()
        if first_save:
            assert isinstance(self.motion_basis_coefficients, nn.Parameter)
            self.overriden_parameters["motion_basis_coefficients"] = self.motion_basis_coefficients
            self.overriden_state["motion_basis_field"] = self.motion_basis_field

    def restore_training_parameters(self) -> None:
        if len(self.overriden_parameters) > 0:
            self.motion_basis_coefficients = self.overriden_parameters["motion_basis_coefficients"]
            self.motion_basis_field = self.overriden_state["motion_basis_field"]
        super().restore_training_parameters()

    def remove_gaussians_in_trajectories(
        self, trajectories: list[torch.Tensor], cuboid_dims: list[torch.Tensor]
    ) -> torch.Tensor:
        self.validate_external_gaussian_topology_edit("trajectory Gaussian removal")
        # Allocate the SoM rows before the parent starts changing Gaussian state.
        keep_mask = self.background_keep_mask(self.positions, trajectories, cuboid_dims)
        logits = self.motion_basis_coefficients
        coefficients = nn.Parameter(logits[keep_mask], requires_grad=logits.requires_grad)
        parent_keep_mask = super().remove_gaussians_in_trajectories(trajectories, cuboid_dims)
        assert torch.equal(parent_keep_mask, keep_mask), "Parent and SoM trajectory keep masks differ"
        self.motion_basis_coefficients = coefficients
        return parent_keep_mask

    def _permute_gaussian_rows(self, order: torch.Tensor) -> None:
        super()._permute_gaussian_rows(order)
        self.motion_basis_coefficients = self._reordered_rows(self.motion_basis_coefficients, order)

    def get_extra_state(self) -> dict[str, Any] | None:
        state = super().get_extra_state() or {}
        state["use_motion_basis"] = self.use_motion_basis
        return state

    def set_extra_state(self, state: dict[str, Any] | None) -> None:
        if state is not None and "use_motion_basis" in state:
            restored_use_motion_basis = bool(state["use_motion_basis"])
            if restored_use_motion_basis:
                _validate_motion_basis_representation_config(self.config)
            self.use_motion_basis = restored_use_motion_basis
        super().set_extra_state(state)


BaseGaussianModel.register_to_gaussians_factory("motion-basis-deformable-gaussians", MotionBasisDeformableGaussianModel)
