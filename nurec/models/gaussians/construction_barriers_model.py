# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static barrier Gaussians with persistent track identity and cuboid-local noise bounds."""

from functools import lru_cache
from typing import Any

import numpy as np
import torch

from torch import nn

from nurec.config.model import ConstructionBarriersGaussiansLayerConfig
from nurec.config.trainer import TrainerConfig
from nurec.datasets.summary import DataSourceSummary
from nurec.datasets.tracks import CuboidTracks
from nurec.models.base import BaseModel
from nurec.models.composite import LayerTrackIds
from nurec.models.gaussians import collect
from nurec.models.gaussians.construction_barriers import CONSTRUCTION_CLASSES
from nurec.models.gaussians.gaussians_model import BaseGaussianModel, SHGaussianModel
from nurec.models.gaussians.initializations import BaseInitialization, ConstructionBarriersInitialization
from nurec.models.gaussians.utils import Asset
from nurec.models.utils import ExpActivation, SigmoidActivation
from nurec.utils.geometry import quat_mult_xyzw, quat_to_so3_matrix, so3_matrix_to_quat
from nurec.utils.types import TrackFlags


def _specular_sh_basis(directions: torch.Tensor, degree: int) -> torch.Tensor:
    """Reuse the renderer's real SH convention, excluding rotation-invariant DC."""
    if degree not in (1, 2, 3):
        raise ValueError("Barrier actor SH rotation supports degrees 0 through 3")
    # Lazy import: ordinary training and unedited rendering do not need SH edits.
    from gsplat.cuda._torch_impl import _eval_sh_bases_fast

    return _eval_sh_bases_fast((degree + 1) ** 2, directions)[..., 1:]


@lru_cache(maxsize=3)
def _sh_rotation_basis(degree: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed overdetermined basis in float64; no RNG and no per-Gaussian solve.

    SH of a fixed degree is closed under rotations. Evaluating that finite
    basis on a full-rank set of directions recovers the exact linear transform
    up to floating-point precision; this does not fit or approximate an image.
    """
    index = torch.arange(64, dtype=torch.float64)
    z = 1 - 2 * (index + 0.5) / len(index)
    angle = index * (np.pi * (3 - np.sqrt(5)))
    radius = torch.sqrt(1 - z * z)
    directions = torch.stack((radius * angle.cos(), radius * angle.sin(), z), dim=-1)
    return directions, torch.linalg.pinv(_specular_sh_basis(directions, degree))


def _rotate_specular_sh(
    features: torch.Tensor, rotation: torch.Tensor, rotation_indices: torch.Tensor | None = None
) -> torch.Tensor:
    """Rotate radiance in actor batches: f_new(d) = f_old(R^-1 d).

    ``rotation_indices`` maps Gaussian rows to the supplied actor rotations.
    Without it, all rows use the same rotation (the single-actor helper API).
    """
    count = features.shape[-1] // 3
    degree = {0: 0, 3: 1, 8: 2, 15: 3}.get(count)
    if features.shape[-1] % 3 or degree is None:
        raise ValueError("Unsupported barrier specular SH coefficient shape")
    if degree == 0 or features.shape[0] == 0:
        return features
    directions, inverse_basis = _sh_rotation_basis(degree)
    # Row-vector directions multiply by R, equivalent to column-vector R^-1 d.
    rotations = rotation.detach().to(device="cpu", dtype=torch.float64).reshape(-1, 3, 3)
    rotated_basis = _specular_sh_basis(directions @ rotations, degree)
    calculation_dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
    transform = (inverse_basis @ rotated_basis).to(device=features.device, dtype=calculation_dtype)
    coefficients = features.to(calculation_dtype).reshape(-1, count, 3)
    if rotation_indices is None:
        rotated = torch.einsum("ij,njc->nic", transform[0], coefficients)
    else:
        # Rotations never mix SH degrees. Three small batched products avoid
        # materializing a full [n_gaussians, 15, 15] matrix for degree 3.
        bands = []
        for band in range(1, degree + 1):
            start, end = band * band - 1, (band + 1) ** 2 - 1
            bands.append(torch.bmm(transform[:, start:end, start:end][rotation_indices], coefficients[:, start:end]))
        rotated = torch.cat(bands, dim=1)
    return rotated.reshape_as(features).to(features.dtype)


class ConstructionBarriersGaussianModel(SHGaussianModel):
    """One full-clip static layer; track IDs group topology, not render lifetimes."""

    config: ConstructionBarriersGaussiansLayerConfig
    barrier_object_id: nn.Buffer | nn.UninitializedBuffer

    # Absolute tolerances in NuRec's metric coordinate frame. Suppress only
    # sub-millimetre / tiny-angle round-trip noise, not relative-to-scene error.
    ACTOR_TRANSLATION_ATOL_M = 1e-4
    ACTOR_ROTATION_ATOL_RAD = 1e-5

    def __init__(
        self,
        config: ConstructionBarriersGaussiansLayerConfig,
        trainer_config: TrainerConfig,
        datasource: DataSourceSummary,
        init_from_datasource: bool,
        initializer: BaseInitialization | None,
        precision: int | None = None,
        cuboid_tracks: CuboidTracks | None = None,
        start_end_timestamp_us: tuple[int, int] | None = None,
    ) -> None:
        """Create the SH layer with persistent row identities and source-cuboid metadata."""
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
        self.barrier_object_id = nn.UninitializedBuffer(dtype=torch.int64)  # type: ignore[call-arg]
        self._cuboid_records: list[dict[str, Any]] = []
        self._cuboid_constraint_cache: tuple[torch.Tensor, ...] | None = None

    def initialize_gaussians_from_datasource(
        self,
        initializer: BaseInitialization,
        datasource: DataSourceSummary,
        cuboid_tracks: CuboidTracks | None = None,
    ) -> None:
        """Initialize fixed-per-cuboid seeds and align their IDs with the selected point shard."""
        if not isinstance(initializer, ConstructionBarriersInitialization):
            raise TypeError("Construction barriers require ConstructionBarriersInitialization")
        super().initialize_gaussians_from_datasource(initializer, datasource, cuboid_tracks)
        boxes = initializer.cuboids
        if boxes is None:
            raise ValueError("Barrier initialization did not provide source cuboids")
        rank, world_size = self._get_slice_boundaries()
        ids = boxes.track_ids.repeat_interleave(initializer.config.points_per_cuboid)
        self.barrier_object_id = nn.Buffer(ids[rank::world_size].to(self.device).contiguous())
        self._cuboid_records = [
            {
                "track_id": int(track_id),
                "class_id": int(boxes.class_ids[index]),
                "center_nurec": boxes.centers[index].tolist(),
                "dimensions_m": boxes.dimensions[index].tolist(),
                "rotation_nurec": boxes.rotations[index].tolist(),
            }
            for index, track_id in enumerate(boxes.track_ids.tolist())
        ]

    def _validate_fields(self) -> None:
        """Require one integer track identity per Gaussian and restorable cuboid geometry."""
        super()._validate_fields()
        if self.barrier_object_id.dtype != torch.int64 or self.barrier_object_id.shape != (len(self.positions),):
            raise ValueError("Barrier track identity must be row-aligned int64")
        if not self._cuboid_records:
            raise ValueError("Barrier checkpoint is missing source cuboid metadata")

    def configure_sharded_params_and_buffers(self) -> list[str]:
        """Mark track identities for the same checkpoint sharding as Gaussian rows."""
        configured = super().configure_sharded_params_and_buffers()
        BaseModel.mark_as_sharded(self.barrier_object_id)
        return configured + ["barrier_object_id"]

    def get_additional_buffers(self) -> dict[str, torch.Tensor]:
        """Expose track IDs to native row reordering and donor-state propagation."""
        # Native reorder/topology publication propagates each donor's identity.
        return super().get_additional_buffers() | {"barrier_object_id": self.barrier_object_id}

    def _actor_records(self) -> list[dict[str, Any]]:
        # Metadata is replaced by initialization / set_extra_state, never by a
        # frame edit. Do not sort and validate the same checkpoint each frame.
        cached = getattr(self, "_actor_records_cache", None)
        if cached is not None and cached[0] is self._cuboid_records and cached[1] == len(self._cuboid_records):
            return cached[2]
        records = sorted(self._cuboid_records, key=lambda record: int(record["track_id"]))
        ids = [int(record["track_id"]) for record in records]
        if len(set(ids)) != len(ids):
            raise ValueError("Barrier actor IDs must be unique")
        self._actor_records_cache = (self._cuboid_records, len(self._cuboid_records), records)
        return records

    def get_actor_registry_key(self) -> tuple[int, int, tuple[int, int] | None, torch.device]:
        """Invalidate the derived actor registry on state reload, resize or device change."""
        return id(self._cuboid_records), len(self._cuboid_records), self.start_end_timestamp_us, self.positions.device

    def get_actor_cuboid_tracks(
        self, start_end_timestamp_us: tuple[int, int] | None = None, *, track_id: str | None = None
    ) -> CuboidTracks:
        """Expose full-clip constant tracks in NuRec coordinates, without changing training.

        IDs use the numeric source ID already stored by legacy checkpoints;
        neither row offsets nor spatial containment determine object identity.
        """
        time_range = self.start_end_timestamp_us if start_end_timestamp_us is None else start_end_timestamp_us
        if time_range is None or len(time_range) != 2 or time_range[1] < time_range[0]:
            raise ValueError("Barrier actors require the scene's start/end timestamps")
        records = self._actor_records()
        if track_id is not None:
            records = [record for record in records if str(int(record["track_id"])) == track_id]
        names = {value: name for name, value in CONSTRUCTION_CLASSES.items()}
        if not records:
            return CuboidTracks.Factory.empty(device=self.positions.device)
        # Validation belongs to the checkpoint metadata, not to a frame. Cache
        # only the validation result; returned track tensors remain caller-owned.
        all_records = self._actor_records()
        if getattr(self, "_validated_actor_records", None) is not all_records:
            rotations = np.asarray([record["rotation_nurec"] for record in all_records], dtype=np.float32)
            centers = np.asarray([record["center_nurec"] for record in all_records], dtype=np.float32)
            dimensions = np.asarray([record["dimensions_m"] for record in all_records], dtype=np.float32)
            if (
                not np.isfinite(rotations).all()
                or not np.isfinite(centers).all()
                or not np.isfinite(dimensions).all()
                or np.any(dimensions <= 0)
            ):
                raise ValueError("Invalid barrier actor geometry")
            if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-5) or not np.allclose(
                np.linalg.det(rotations), 1, atol=1e-5
            ):
                raise ValueError("Barrier actor rotation must be a proper rigid rotation")
            if any(record["class_id"] not in names for record in all_records):
                raise ValueError("Unknown barrier actor class")
            self._validated_actor_records = all_records
        rotations = np.asarray([record["rotation_nurec"] for record in records], dtype=np.float32)
        centers = np.asarray([record["center_nurec"] for record in records], dtype=np.float32)
        dimensions = np.asarray([record["dimensions_m"] for record in records], dtype=np.float32)
        poses = np.tile(np.eye(4, dtype=np.float32), (len(records), 2, 1, 1))
        poses[:, :, :3, :3] = rotations[:, None]
        poses[:, :, :3, 3] = centers[:, None]
        return CuboidTracks.Factory.from_numpy(
            tracks_id=[str(int(record["track_id"])) for record in records],
            tracks_poses=list(poses),
            tracks_timestamps_us=[np.asarray(time_range, dtype=np.int64) for _ in records],
            tracks_label_class=[names[record["class_id"]] for record in records],
            tracks_flags=[TrackFlags.CONTROLLABLE for _ in records],
            cuboids_dims=list(dimensions),
            device=self.positions.device,
        )

    @torch.no_grad()
    def get_actor_asset(self, track_id: str) -> tuple[Asset, CuboidTracks]:
        """Copy one recorded actor into the existing normalized insertion-asset contract.

        Geometry is Y-up and divided by the cuboid's longest dimension, as
        expected by RigidGaussianModel.prepare_asset_insertion. SH coefficients
        remain in the NuRec scene frame: the existing rigid collector transforms
        geometry with track poses, but copies SH coefficients without rotating
        them. Rotating SH into the actor frame would change its appearance even
        when the clone is inserted at the source pose.
        The source layer and checkpoint are never modified.
        """
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise ValueError("Construction asset extraction requires a single-GPU model")
        if not isinstance(self.scale_activation, ExpActivation) or not isinstance(
            self.density_activation, SigmoidActivation
        ):
            raise ValueError("Construction PLY assets require exp scales and sigmoid opacity")
        clean_id = DataSourceSummary._clean_track_id_str(track_id)
        canonical_id = str(int(clean_id)) if clean_id.isdecimal() else clean_id
        source = self.get_actor_cuboid_tracks(track_id=canonical_id)
        if source.n_tracks != 1:
            raise ValueError(f"Unknown construction actor {track_id!r}")
        if self.barrier_object_id.shape != (len(self.positions),) or self.barrier_object_id.dtype != torch.int64:
            raise ValueError("Barrier track identity must be row-aligned int64")
        mask = self.barrier_object_id == int(canonical_id)
        if not bool(mask.any()):
            raise ValueError(f"Construction actor {track_id!r} has no Gaussians to clone")

        pose = source.tracks_poses.matrix()[0].to(self.positions)
        world_to_actor = pose[:3, :3].T
        actor_to_asset = pose.new_tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        scale = source.cuboids_dims[0].max().to(self.positions)
        positions = (self.positions[mask] - pose[:3, 3]) @ world_to_actor.T @ actor_to_asset.T / scale
        delta_q = so3_matrix_to_quat(actor_to_asset @ world_to_actor)
        source_quaternions = self.get_rotations("xyzw")[mask]
        quaternions = quat_mult_xyzw(delta_q.expand_as(source_quaternions), source_quaternions)
        asset = Asset.from_tensors(
            positions=positions,
            rotations=quaternions[:, [3, 0, 1, 2]],
            scales=self.scales[mask] - scale.log(),
            densities=self.densities[mask],
            features_albedo=self.features_albedo[mask],
            features_specular=self.features_specular[mask],
            cuboids_dims=source.cuboids_dims[0],
        )
        return asset, source

    def create_tracks_edit_from_cuboid_tracks(
        self, edited_cuboid_tracks: CuboidTracks, scope_track_ids: list[str] | None = None
    ) -> LayerTrackIds.Edit | None:
        """Apply listed poses and hide omitted actors in the scope, or use legacy selection."""
        index_by_id = {str(int(record["track_id"])): index for index, record in enumerate(self._actor_records())}

        # Checkpoints store numeric identities; source annotations may retain
        # zero padding or an @source suffix. Match the exported actor registry.
        def canonical_id(track_id: str) -> str:
            cleaned = DataSourceSummary._clean_track_id_str(track_id)
            return str(int(cleaned)) if cleaned.isdecimal() else cleaned

        requested = [canonical_id(track_id) for track_id in edited_cuboid_tracks.tracks_id]
        indices = [index for index, track_id in enumerate(requested) if track_id in index_by_id]
        # Other owners may legitimately expose legacy @source variants. Only
        # duplicate identities selected from THIS construction layer are invalid.
        matched_ids = [requested[index] for index in indices]
        if len(set(matched_ids)) != len(matched_ids):
            raise ValueError("Actor edit contains duplicate canonical track IDs")
        if scope_track_ids is not None:
            scope = {canonical_id(track_id) for track_id in scope_track_ids}
            if not matched_ids and not scope.intersection(index_by_id):
                return None

        tracks = CuboidTracks.Ops.subset_from_indices(edited_cuboid_tracks, indices)
        mapping = [index_by_id[track_id] for track_id in matched_ids]
        if scope_track_ids is not None:
            selected_ids = set(matched_ids)
            default_indices = [
                index
                for track_id, index in index_by_id.items()
                if track_id not in selected_ids and track_id not in scope
            ]
            if default_indices:
                defaults = CuboidTracks.Ops.subset_from_indices(self.get_actor_cuboid_tracks(), default_indices)
                tracks = CuboidTracks.Ops.concatenate([tracks, defaults]) if matched_ids else defaults
                mapping.extend(default_indices)
        return LayerTrackIds.Edit(
            cuboid_tracks=tracks,
            mapping=torch.tensor(mapping, device=tracks.device, dtype=torch.long),
        )

    @torch.no_grad()
    @torch.autocast(device_type="cuda", enabled=False)
    def apply_actor_transforms(
        self,
        gathered_parameters: dict[str, torch.Tensor],
        edit_mapping: torch.Tensor,
        edited_poses: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Apply sampled actor poses to temporary tensors; never mutate checkpoint parameters.

        Returns filtered/edited parameters and their original gathered row indices.
        Rotates Gaussian covariance and world-frame SH together with the object.
        Rendering can run under CUDA autocast, but rigid geometry and SH rotation
        must retain at least float32 precision instead of half-precision matmuls.
        """
        records = self._actor_records()
        ids = gathered_parameters["barrier_object_id"]
        if ids.dtype != torch.int64 or ids.shape != gathered_parameters["positions"].shape[:1]:
            raise ValueError("Gathered barrier identities must be row-aligned int64")
        if (
            edit_mapping.ndim != 1
            or edit_mapping.dtype != torch.long
            or active_mask.dtype != torch.bool
            or edit_mapping.shape != active_mask.shape
            or edited_poses.shape != (len(edit_mapping), 7)
        ):
            raise ValueError("Invalid barrier actor edit tensor shapes")
        if not bool(torch.isfinite(edited_poses).all()):
            raise ValueError("Actor edit poses must be finite")
        if len(edit_mapping) and (int(edit_mapping.min()) < 0 or int(edit_mapping.max()) >= len(records)):
            raise ValueError("Barrier actor edit mapping is out of range")
        if edit_mapping.unique().numel() != edit_mapping.numel():
            raise ValueError("Barrier actor edit mapping contains duplicates")
        source_ids = ids.new_tensor([int(record["track_id"]) for record in records])
        if not records:
            if ids.numel():
                raise ValueError("Gaussian identity has no matching barrier actor metadata")
            return {key: value[:0] for key, value in gathered_parameters.items()}, ids.new_empty(0)
        # Metadata is sorted by exact int64 ID. Build one row-to-actor lookup,
        # not a full Gaussian mask and GPU synchronization for each actor.
        row_sources = torch.searchsorted(source_ids, ids).clamp_max(len(records) - 1)
        if not bool((source_ids[row_sources] == ids).all()):
            raise ValueError("Gaussian identity has no matching barrier actor metadata")
        active_mapping = edit_mapping[active_mask]
        source_to_edit = torch.full_like(source_ids, -1)
        source_to_edit[active_mapping] = torch.arange(len(active_mapping), device=ids.device)
        row_edits = source_to_edit[row_sources]
        kept_rows = torch.where(row_edits >= 0)[0]
        # Advanced indexing gives owned temporaries, including the all-kept case.
        result = {key: value[kept_rows] for key, value in gathered_parameters.items()}
        if kept_rows.numel() == 0:
            return result, kept_rows

        positions = result["positions"]
        calculation_dtype = torch.float64 if positions.dtype == torch.float64 else torch.float32
        poses = edited_poses[active_mask].to(device=positions.device, dtype=calculation_dtype)
        if not bool(torch.isclose(poses[:, 3:].norm(dim=-1), poses.new_tensor(1.0), atol=1e-4, rtol=1e-4).all()):
            raise ValueError("Actor edit rotation quaternion must have unit length")
        centers = poses.new_tensor([record["center_nurec"] for record in records])[active_mapping]
        source_rotations = poses.new_tensor([record["rotation_nurec"] for record in records])[active_mapping]
        rotations = quat_to_so3_matrix(poses[:, 3:], unbatch=False) @ source_rotations.transpose(-1, -2)
        translations = poses[:, :3] - centers
        # ||R - I||_F = sqrt(8) * sin(angle / 2), stable near zero in float32
        # unlike acos(trace). Matrix comparison also treats q and -q equally.
        rotation_delta = rotations - torch.eye(3, device=poses.device, dtype=poses.dtype)
        rotates = rotation_delta.square().sum(dim=(-1, -2)) > 8 * np.sin(self.ACTOR_ROTATION_ATOL_RAD / 2) ** 2
        translates = translations.norm(dim=-1) > self.ACTOR_TRANSLATION_ATOL_M
        kept_edits = row_edits[kept_rows]

        translated_rows = torch.where((translates & ~rotates)[kept_edits])[0]
        translated_edits = kept_edits[translated_rows]
        positions[translated_rows] = (positions[translated_rows] + translations[translated_edits]).to(positions.dtype)

        rotated_rows = torch.where(rotates[kept_edits])[0]
        if rotated_rows.numel():
            rotated_edits = kept_edits[rotated_rows]
            positions[rotated_rows] = (
                torch.bmm(
                    rotations[rotated_edits],
                    (positions[rotated_rows].to(calculation_dtype) - centers[rotated_edits]).unsqueeze(-1),
                ).squeeze(-1)
                + poses[rotated_edits, :3]
            ).to(positions.dtype)
            rotating_actors = torch.where(rotates)[0]
            rotation_lookup = torch.empty(len(poses), dtype=torch.long, device=poses.device)
            rotation_lookup[rotating_actors] = torch.arange(len(rotating_actors), device=poses.device)
            rotation_indices = rotation_lookup[rotated_edits]
            actor_rotations = rotations[rotating_actors]
            delta_q = so3_matrix_to_quat(actor_rotations, unbatch=False)
            q_xyzw = result["rotations"][rotated_rows][:, [1, 2, 3, 0]].to(calculation_dtype)
            rotated_q = quat_mult_xyzw(delta_q[rotation_indices], q_xyzw)
            result["rotations"][rotated_rows] = rotated_q[:, [3, 0, 1, 2]].to(result["rotations"].dtype)
            result["features_specular"][rotated_rows] = _rotate_specular_sh(
                result["features_specular"][rotated_rows], actor_rotations, rotation_indices
            )
        return result, kept_rows

    def get_layer_data(
        self, context: BaseGaussianModel.CollectionContext, gathered_parameters: dict[str, torch.Tensor]
    ) -> collect.LayerDataSH:
        """Keep the SH training path unchanged; apply explicit scene edits only at rendering."""
        if context.tracks_edit is None:
            return super().get_layer_data(context, gathered_parameters)
        if context.is_training_batch:
            raise ValueError("Barrier actor edits are inference-only")
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise ValueError("Barrier actor edits currently require single-GPU rendering")
        # RenderableModel is single-GPU: gathered rows retain their local order.
        # Keep exact source IDs out of ordinary training/fused-gather payloads,
        # which may promote integers to float32 and cannot represent all int64 IDs.
        gathered_parameters = gathered_parameters | {"barrier_object_id": self.barrier_object_id}
        tracks = context.tracks_edit.cuboid_tracks
        if tracks.n_tracks:
            start_us, end_us = self.get_frame_window(context.rendering_data)
            timestamp_data: collect.TracksTimestampsData = collect.TracksTimestampsGlobalData(
                timestamp=(start_us + end_us) // 2
            )
            rendering_data = context.rendering_data
            if rendering_data.rays_timestamps_us is not None:
                timestamp_data = collect.TracksTimestampsEstimationData(
                    rays=rendering_data.rays.reshape(-1, 6),
                    rays_timestamps=rendering_data.rays_timestamps_us.reshape(-1),
                    cuboids_dimensions=tracks.cuboids_dims,
                    default_timestamp=(start_us + end_us) // 2,
                    frame_start_timestamp=start_us,
                    frame_end_timestamp=end_us,
                    frustum_cull=context.frustum_cull,
                )
            poses, active, _ = self.collector.interpolate_tracks_poses(
                collect.TracksInterpolationData(
                    tracks_poses=tracks.tracks_poses.data,
                    tracks_timestamps=tracks.tracks_timestamps_us,
                    tracks_packinfo=tracks.tracks_packinfo,
                    timestamps_data=timestamp_data,
                    nearest_neighbor=False,
                    max_positive_timestamp_gap_us=tracks.max_positive_timestamp_gap_us,
                    frame_exposure_us=end_us - start_us,
                )
            )
        else:
            poses = gathered_parameters["positions"].new_empty((0, 7))
            active = torch.empty(0, dtype=torch.bool, device=poses.device)
        edited_parameters, kept_rows = self.apply_actor_transforms(
            gathered_parameters, context.tracks_edit.mapping, poses, active
        )
        context.kept_rows = kept_rows
        return super().get_layer_data(context, edited_parameters)

    def get_extra_state(self) -> dict[str, Any] | None:
        """Include source cuboids so a checkpoint can restore without rereading detections."""
        state = super().get_extra_state() or {}
        state["barrier_cuboid_records"] = self._cuboid_records
        return state

    def set_extra_state(self, state: dict[str, Any] | None) -> None:
        """Restore required cuboid metadata and invalidate the derived geometry cache."""
        super().set_extra_state(state)
        if state is None or "barrier_cuboid_records" not in state:
            raise ValueError("Barrier checkpoint must contain source cuboid metadata")
        # Legacy checkpoints use pre-package-rename coordinate-key names.
        self._cuboid_records = []
        for original in state["barrier_cuboid_records"]:
            record = dict(original)
            for old, new in (("center_nre", "center_nurec"), ("rotation_nre", "rotation_nurec")):
                if new not in record and old in record:
                    record[new] = record[old]
            self._cuboid_records.append(record)
        self._cuboid_constraint_cache = None

    @torch.no_grad()
    def accept_cuboid_perturbation(self, proposal: torch.Tensor) -> None:
        """Reject outward noise per local axis, following the native rigid rule.

        Adam steps are not clamped. An already-outside point may move inward,
        but its random perturbation may not take it farther outside. Rejected
        components are zeroed before publication, never snapped onto a face.
        """
        if proposal.shape != self.positions.shape:
            raise ValueError("Cuboid rejection requires a row-aligned position proposal")
        cached = self._cuboid_constraint_cache
        if cached is None or cached[1].device != proposal.device or cached[1].dtype != proposal.dtype:
            records = sorted(self._cuboid_records, key=lambda row: row["track_id"])
            track_ids = torch.tensor([row["track_id"] for row in records], device=proposal.device, dtype=torch.int64)
            centers = proposal.new_tensor([row["center_nurec"] for row in records])
            rotations = proposal.new_tensor([row["rotation_nurec"] for row in records])
            dimensions = proposal.new_tensor([row["dimensions_m"] for row in records])
            if (
                not records
                or len({row["track_id"] for row in records}) != len(records)
                or not bool(
                    torch.isfinite(centers).all()
                    & torch.isfinite(rotations).all()
                    & torch.isfinite(dimensions).all()
                    & (dimensions > 0).all()
                )
                or not bool(torch.isin(self.barrier_object_id, track_ids).all())
            ):
                raise ValueError("Invalid source cuboid geometry/identity for noise rejection")
            self._cuboid_constraint_cache = cached = (track_ids, centers, rotations, dimensions)
        track_ids, centers, rotations, dimensions = cached
        from gsplat.strategy.ops import constrain_cuboid_perturbation

        constrain_cuboid_perturbation(
            self.positions,
            proposal,
            self.barrier_object_id,
            track_ids,
            centers,
            rotations,
            dimensions,
            self.config.cuboid_perturbation_scale,
        )


BaseGaussianModel.register_to_gaussians_factory("construction-barriers-gaussians", ConstructionBarriersGaussianModel)
