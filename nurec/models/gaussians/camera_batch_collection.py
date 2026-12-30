# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference collection over camera-indexed Gaussian tensors.

The layer loop dispatches one collection/deformation per layer over B*N rows.
Camera-indexed motion kernels retain independent shutter timing, pose and
visibility tables. Actor edits retain the explicit compatibility path in the caller. Specialized
layers can use per-camera collection without disabling fused collection for the rest.
"""

from __future__ import annotations

import copy
import logging
import re

from collections import OrderedDict
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import torch

from nurec.libs.slang_gaussians.collector import CollectorConfiguration, get_slang_kernels
from nurec.models.gaussians import collect
from nurec.models.gaussians.camera_batch_motion import interpolate_camera_batch
from nurec.models.gaussians.collect.collector_slang import SlangGaussianParameterCollector
from nurec.models.gaussians.gaussians_model import (
    BaseGaussianModel,
    DeformableGaussianModel,
    RigidGaussianModel,
    SHGaussianModel,
)
from nurec.models.gaussians.vehicle_light import (
    VehicleLightRigidGaussianModel,
    _TrackFrameSlotCache,
    nearest_track_frame_slots,
)
from nurec.models.input_embedding import IndividualRemapTimeInputEmbedding, WeightedInstanceInputEmbedding
from nurec.utils.camera_batch_metadata import CameraBatchParameterCache, get_camera_batch_metadata


if TYPE_CHECKING:
    from nurec.models.gaussians.gaussians_composite import GaussiansComposite
    from nurec.utils.batch import RenderingData


def _repeat_rows(tensor: torch.Tensor, count: int) -> torch.Tensor:
    """Repeat axis-zero rows in view-major order while preserving all trailing dimensions."""
    return tensor.repeat((count,) + (1,) * (tensor.ndim - 1))


@dataclass
class _CameraBatchAssembly:
    """Model-owned scratch assembly; outputs borrow rows until the next collection."""

    # Inference mode plus ordered layer tensor shapes/dtypes/devices; identifies compatible storage.
    layout: tuple
    # Strong references identify immutable layer results; None marks rows refreshed every call.
    static_sources: tuple[collect.CollectorResult | None, ...]
    # Render-device [views,total_rows,channels] tensors, retaining each field's dtype.
    tensors: dict[str, torch.Tensor]
    # CUDA stream owning scratch reuse; None on CPU. Never reuse across streams.
    stream: torch.cuda.Stream | None
    # Single-view layer slices borrow the final scene buffers; empty for multi-view layouts.
    layer_results: tuple[collect.CollectorResult, ...] = ()


def _assemble_camera_batch(
    model: GaussiansComposite,
    outputs: list[dict[str, torch.Tensor]],
    static_sources: list[collect.CollectorResult | None],
) -> dict[str, torch.Tensor]:
    """Reuse static rows, refreshing only dynamic rows in camera-major storage.

    This is inference scratch storage: its views are consumed by the renderer
    before the next collect. Rendered images and visibility do not alias it.
    Keep two layouts for alternating full/tail batches. Never overwrite storage
    from a different stream or inference context.
    """
    first = next(iter(outputs[0].values()))
    stream = torch.cuda.current_stream(first.device) if first.is_cuda else None
    # Layer order and tensor layout determine whether cached static rows still align.
    layout = (
        torch.is_inference_mode_enabled(),
        tuple(
            tuple((name, tuple(tensor.shape), tensor.dtype, tensor.device) for name, tensor in layer.items())
            for layer in outputs
        ),
    )
    entries = getattr(model, "_camera_batch_assembly_cache", None)
    if entries is None:
        entries = OrderedDict()
    elif any(entry.stream != stream or entry.layout[0] != layout[0] for entry in entries.values()):
        entries.clear()
    cached = entries.get(layout)
    reusable = (
        model.config.renderer.cache_static_gaussians
        and any(source is not None for source in static_sources)
        and cached is not None
        and cached.layout == layout
        and cached.stream == stream
        and len(cached.static_sources) == len(static_sources)
        and all(left is right for left, right in zip(cached.static_sources, static_sources, strict=True))
    )
    if reusable and cached is not None:
        entries.move_to_end(layout)
        offset = 0
        for layer, source in zip(outputs, static_sources, strict=True):
            rows = next(iter(layer.values())).shape[1]
            if source is None:
                for name, tensor in layer.items():
                    destination = cached.tensors[name][:, offset : offset + rows]
                    # Singleton axes do not advance an address, so their strides need not match.
                    same_storage = destination.data_ptr() == tensor.data_ptr() and all(
                        size <= 1 or left == right
                        for size, left, right in zip(tensor.shape, destination.stride(), tensor.stride(), strict=True)
                    )
                    if not same_storage:
                        destination.copy_(tensor)
            offset += rows
        return cached.tensors

    # Bound full-scene scratch memory while retaining full and partial batch layouts.
    enabled = model.config.renderer.cache_static_gaussians and any(source is not None for source in static_sources)
    entries.pop(layout, None)
    cached = None
    if not enabled:
        entries.clear()
    elif len(entries) >= 2:
        entries.popitem(last=False)
    # Concatenate layers within each view, preserving the collector's Gaussian row order.
    tensors = {name: torch.cat([layer[name] for layer in outputs], dim=1) for name in outputs[0]}
    if enabled:
        layer_results = []
        if first.shape[0] == 1 and set(tensors) == {field.name for field in fields(collect.CollectorResult)}:
            offset = 0
            for layer in outputs:
                rows = next(iter(layer.values())).shape[1]
                layer_results.append(
                    collect.CollectorResult(
                        **{name: value[0, offset : offset + rows] for name, value in tensors.items()}
                    )
                )
                offset += rows
        entries[layout] = _CameraBatchAssembly(layout, tuple(static_sources), tensors, stream, tuple(layer_results))
    model._camera_batch_assembly_cache = entries if enabled else None
    return tensors


def _single_view_collection_assembly(model, node_ids, static_cache, collector):
    """Borrow final-scene layer slices for inference on the cache's owning stream.

    Only a single view has contiguous layer slices accepted by ``collect(out=)``.
    Node identity/order, row counts and immutable sources must match before any
    destination is overwritten. Multi-view and changed layouts use assembly.
    """
    entries = getattr(model, "_camera_batch_assembly_cache", None)
    if not entries or getattr(model, "_camera_batch_assembly_node_ids", None) != tuple(node_ids):
        return None
    for entry in reversed(entries.values()):
        if not entry.layer_results or entry.layout[0] != torch.is_inference_mode_enabled():
            continue
        if len(entry.layer_results) != len(node_ids):
            continue
        valid = True
        for node_id, result, source in zip(node_ids, entry.layer_results, entry.static_sources, strict=True):
            node = model.gaussians_nodes[node_id]
            if not _supports_camera_batch_node(node) or result.positions.shape[0] != node.get_num_gaussians():
                valid = False
                break
            if source is not None and static_cache.get(node_id) is not source:
                valid = False
                break
        expected_dtype = torch.float16 if collector.layers_config.sh_features_dtype == "fp16" else torch.float32
        if valid and entry.layer_results[0].features.dtype == expected_dtype:
            entries.move_to_end(entry.layout)
            return entry
    return None


def _supports_camera_batch_node(node: BaseGaussianModel) -> TypeGuard[SHGaussianModel]:
    """Keep specialized subclass behavior explicit instead of accepting all rigid subclasses."""
    return type(node) in (SHGaussianModel, RigidGaussianModel, DeformableGaussianModel, VehicleLightRigidGaussianModel)


def camera_gaussian_node_ids(model: Any) -> list[str]:
    """Select the same camera population as the single-view sensor split."""
    lidar_only = set(getattr(getattr(model, "config", None), "lidar_layers", None) or ())
    return [node_id for node_id in model.get_gaussians_node_ids() if node_id not in lidar_only]


def supports_camera_batch_collection(model: Any) -> TypeGuard[GaussiansComposite]:
    """Fuse active supported layers, allowing per-layer fallback for other layer types."""
    return (
        isinstance(getattr(model, "collector", None), SlangGaussianParameterCollector)
        and model._edit_overrides is None
        and bool(camera_gaussian_node_ids(model))
        and any(
            _supports_camera_batch_node(model.gaussians_nodes[node_id]) for node_id in camera_gaussian_node_ids(model)
        )
    )


def camera_batch_metadata_config(model: Any) -> dict:
    """Return artifact-constant metadata schemas for selected-frame preparation."""
    if not supports_camera_batch_collection(model):
        return {"motion_ray_strides": (), "fourier_time_configs": ()}
    strides = set()
    configs = set()
    for node_id in camera_gaussian_node_ids(model):
        node = model.gaussians_nodes[node_id]
        if not _supports_camera_batch_node(node):
            continue
        if isinstance(node, RigidGaussianModel):
            owner = node.get_motion_source()
            strides.add(owner.tracks_timestamp_estimation_ray_stride if not owner.training else 1)
    all_node_ids = list(model.gaussians_nodes)
    for node_id in camera_gaussian_node_ids(model):
        if not _supports_camera_batch_node(model.gaussians_nodes[node_id]):
            continue
        config = cast(
            collect.LayerConfigSH, model.collector.layer_handlers[all_node_ids.index(node_id)].layer_config
        ).embed_config
        if isinstance(config, collect.HolisticRemapTimeInputEmbeddingConfig):
            configs.add(
                (
                    int(config.timestamps_us_min),
                    int(config.timestamps_us_max),
                    float(config.remap_min),
                    float(config.remap_max),
                )
            )
    return {"motion_ray_strides": tuple(sorted(strides)), "fourier_time_configs": tuple(sorted(configs))}


def _vehicle_light_batch_albedo(
    node: VehicleLightRigidGaussianModel, rendering_data: list[RenderingData], albedo: torch.Tensor
) -> torch.Tensor:
    """Gather source-frame colors for each camera without repeating the entire temporal table."""
    if albedo.ndim != 3 or albedo.shape[-1] != 3:
        raise ValueError(f"Expected vehicle-light albedo [G,N,3], got {tuple(albedo.shape)}")
    if node._frame_slot_cache is None:
        node._frame_slot_cache = _TrackFrameSlotCache()
    slots = torch.stack(
        [
            nearest_track_frame_slots(
                BaseGaussianModel.get_frame_timestamp(rd),
                node.gaussian_cuboid_ids,
                node.cuboid_tracks.tracks_timestamps_us,
                node.cuboid_tracks.tracks_packinfo,
                cache=node._frame_slot_cache,
            )
            for rd in rendering_data
        ]
    )
    rows = torch.arange(albedo.shape[0], device=albedo.device)
    return albedo[rows[None], slots].reshape(-1, 3)


def _collect_camera_batch_fallback(
    model: GaussiansComposite, node_id: str, rendering_data: list[RenderingData], requested_outputs=None
) -> dict[str, torch.Tensor]:
    """Snapshot only an unsupported layer before the next camera overwrites collector buffers."""
    snapshots = []
    for rd in rendering_data:
        parameters, segment_plan = model._collect_sensor(
            rd,
            False,
            [node_id],
            None,
            None,
            None,
            "cam",
            combined_sensor_forward=False,
            frustum_cull=model._build_frustum_cull(rd),
            **({"requested_outputs": requested_outputs} if requested_outputs is not None else {}),
        )
        if segment_plan is not None:
            raise ValueError("Camera batch layer fallback requires dense collection.")
        snapshots.append({field.name: parameters[field.name].clone() for field in fields(collect.CollectorResult)})
    # Stack corresponding fields in camera order; each snapshot owns its source rows.
    return {name: torch.stack([entry[name] for entry in snapshots]) for name in snapshots[0]}


def _collector_for_camera_batch(model: GaussiansComposite) -> SlangGaussianParameterCollector:
    """Share immutable configurations and use opt-in Fourier task specializations."""
    cached = getattr(model, "_camera_batch_collector", None)
    if cached is not None:
        return cached
    # Fusion eligibility guarantees a Slang collector; copy only its mutable handler dispatch state.
    collector = copy.copy(cast(SlangGaussianParameterCollector, model.collector))
    collector.layer_handlers = [copy.copy(handler) for handler in model.collector.layer_handlers]
    for handler in collector.layer_handlers:
        configs = handler.get_collector_configurations()
        # Specialize Fourier task names while preserving each configuration's other task parameters.
        batched_configs = [
            CollectorConfiguration(
                parameters=tuple(
                    re.sub(r"(SphericalFeaturesCollector_Fourier_\w+)(<)", r"\1_CameraBatch\2", name)
                    for name in config.parameters
                )
            )
            for config in configs
        ]
        handler.kernels = tuple(get_slang_kernels(batched_configs))
    model._camera_batch_collector = collector
    return collector


def _deform_batch(
    node: DeformableGaussianModel,
    layer: collect.LayerDataRigid,
    timestamps: torch.Tensor,
    batch_size: int,
    track_count: int,
    parameter_cache: CameraBatchParameterCache | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Evaluate one deformable network over all view/track states, respecting per-view timestamps."""
    if not node.use_deform_network or layer.tracks_ids.numel() == 0:
        return None, None
    instance = node.deform_network.feature_volume.instance_input_embedding
    time = node.deform_network.feature_volume.time_input_embedding
    if not isinstance(instance, WeightedInstanceInputEmbedding) or type(time) is not IndividualRemapTimeInputEmbedding:
        raise ValueError("Camera-batched deformation requires weighted-instance and individual-remap embeddings.")
    if instance.embedding.weight.shape[0] != track_count or time.timestamps_us_ranges.shape[0] != track_count:
        raise ValueError("Camera-batched deformation requires owner-indexed embedding tables.")

    def repeat(name, tensor, *, dtype=None):
        """Reuse fixed parameter repetitions when enabled; otherwise create invocation-owned copies."""
        if parameter_cache is not None:
            return parameter_cache.repeat_rows(name, tensor, batch_size, dtype=dtype)
        return _repeat_rows(tensor.to(dtype=dtype) if dtype is not None else tensor, batch_size)

    sc = node.get_scene_contractor()
    embeddings = node.collector.prepare_input_embeddings(
        collect.InputEmbeddingData(
            xyzs=layer.positions,
            instance_idx=(
                parameter_cache.repeat_rows("deform_ids", layer.tracks_ids, 1, dtype=torch.int32)
                if parameter_cache is not None
                else layer.tracks_ids.to(torch.int32)
            ),
            timestamps_us=timestamps,
            scene_contractor=collect.SceneContractorData(
                aabb_blb=repeat("deform_aabb_blb", sc.aabb.blb),
                aabb_trf=repeat("deform_aabb_trf", sc.aabb.trf),
                degree=sc.degree,
                is_merf=sc.is_merf,
            ),
            instance_embedding_weights=collect.WeightedInstanceInputEmbeddingData(
                instance_embedding_weights=repeat("deform_instance_weights", instance.embedding.weight)
            ),
            time_embedding_config=collect.IndividualRemapTimeInputEmbeddingConfig(
                timestamps_us_ranges=repeat("deform_time_ranges", time.timestamps_us_ranges),
                remap_min=time.remap_min,
                remap_max=time.remap_max,
            ),
        )
    )
    parameters = node.deform_network(embeddings)
    rigid_ids = node._replaced_track_indices | node._inserted_track_indices
    if rigid_ids:
        indices = torch.tensor(list(rigid_ids), device=layer.tracks_ids.device, dtype=layer.tracks_ids.dtype)
        mask = torch.isin(layer.tracks_ids.remainder(track_count), indices)
        parameters["positions"][mask] = 0
        parameters["rotations"][mask] = 0
    assert node.config.deform_network.deform_rotations
    assert node.config.deform_network.rotations_from_identity
    assert not node.config.deform_network.deform_scales
    return parameters["positions"].to(layer.positions), parameters["rotations"].to(layer.rotations)


def _prepare_layer_for_views(model, node, parameters, raw, rendering_data, motion_by_owner, parameter_cache):
    """Pack one layer in view-major order and attach each view's motion/deformation.

    Fixed parameter repetitions may reuse the model cache. Track interpolation,
    vehicle-light selection and deformation use this call's own frames and rays.
    motion_by_owner shares resolved track states only within this invocation.
    """
    batch_size = len(rendering_data)
    rows = raw.positions.shape[0]

    def repeat(name, tensor):
        """Repeat fixed layer rows through the owning parameter cache when available."""
        return (
            parameter_cache.repeat_rows(name, tensor, batch_size)
            if parameter_cache is not None
            else _repeat_rows(tensor, batch_size)
        )

    values = {
        field.name: repeat("raw_" + field.name, getattr(raw, field.name))
        for field in fields(raw)
        if isinstance(getattr(raw, field.name), torch.Tensor)
        and not (type(node) is VehicleLightRigidGaussianModel and field.name == "features_albedo")
    }
    embed = raw.embed_data
    if type(node) is VehicleLightRigidGaussianModel:
        values["features_albedo"] = _vehicle_light_batch_albedo(node, rendering_data, raw.features_albedo)
        embed = None
    if isinstance(embed, collect.IndividualRemapTimeInputEmbeddingData):
        embed = replace(embed, instance_idx=repeat("embed_ids", embed.instance_idx))
    elif isinstance(embed, collect.IndividualStepTimeInputEmbeddingData):
        embed = replace(embed, instance_idx=repeat("embed_ids", embed.instance_idx))
    values["embed_data"] = embed
    layer = collect.LayerDataSH(**values)
    if isinstance(node, RigidGaussianModel):
        owner = node.get_motion_source()
        if owner not in motion_by_owner:
            motion_data = owner._get_calibrated_motion_data()
            motion_by_owner[owner] = interpolate_camera_batch(
                owner,
                rendering_data,
                motion_data,
                [model._build_frustum_cull(rd) for rd in rendering_data],
                parameter_cache=parameter_cache,
            )
        poses, keep, times = motion_by_owner[owner]
        track_count = poses.shape[1]
        base_ids = parameters["gaussian_cuboid_ids"]
        ids = (
            parameter_cache.track_ids("owner_ids", base_ids, batch_size, track_count)
            if parameter_cache is not None
            else (
                base_ids[None, :]
                + torch.arange(batch_size, dtype=base_ids.dtype, device=base_ids.device)[:, None] * track_count
            ).reshape(-1)
        )
        if node.track_scales is not None:
            scales = node.track_scales[base_ids]
            values["positions"] = (
                values["positions"].reshape(batch_size, rows, 3) * node.scale_activation(scales)[None]
            ).reshape(-1, 3)
            values["scales"] = (values["scales"].reshape(batch_size, rows, 3) + scales[None]).reshape(-1, 3)
        layer = collect.LayerDataRigid(**values, tracks_ids=ids, poses=poses.reshape(-1, 7), keep_mask=keep.reshape(-1))
        if isinstance(node, DeformableGaussianModel):
            deform_positions, deform_rotations = _deform_batch(
                node, layer, times.reshape(-1), batch_size, track_count, parameter_cache
            )
            layer = collect.LayerDataDeformable(
                **{field.name: getattr(layer, field.name) for field in fields(layer)},
                deform_positions=deform_positions,
                deform_rotations=deform_rotations,
            )
    return layer


def _collect_static_layer(model, node_id, raw, rendering_data, static_cache, layer_index):
    """Collect immutable geometry once and retain its tensors in the model cache.

    Returned tensors remain shared across views; Fourier band zero, when folded,
    is evaluated later using each view's own timestamp rather than cached here.
    """
    if node_id not in static_cache:
        static_cache[node_id] = model.collector.collect(
            collect.LayersData([raw], BaseGaussianModel.get_frame_timestamp(rendering_data[0])),
            layer_indices=[layer_index],
        )
    # Collection invalidates this cache on stream changes; readers share its allocating stream.
    return static_cache[node_id]


def _prepare_fourier_folds(raw, rendering_data, embed_config, prepared_metadata, output_offset):
    """Describe the one folded layer's row range and current per-view Fourier phase.

    Albedo references share fixed layer storage; optional phase slices retain
    this invocation's metadata packet. No per-frame phase is cached here.
    """
    rows = raw.positions.shape[0]
    time_config = (
        int(embed_config.timestamps_us_min),
        int(embed_config.timestamps_us_max),
        float(embed_config.remap_min),
        float(embed_config.remap_max),
    )
    phase_tensor = prepared_metadata.fourier_phases.get(time_config) if prepared_metadata is not None else None
    return [
        {
            "albedo": raw.features_albedo,
            "frame_timestamp_us": BaseGaussianModel.get_frame_timestamp(rd),
            "timestamps_us_min": int(embed_config.timestamps_us_min),
            "timestamps_us_max": int(embed_config.timestamps_us_max),
            "remap_min": float(embed_config.remap_min),
            "remap_max": float(embed_config.remap_max),
            "start": output_offset,
            "size": rows,
            "theta_tensor": phase_tensor[index : index + 1] if phase_tensor is not None else None,
        }
        for index, rd in enumerate(rendering_data)
    ]


def _apply_track_albedos(node, result, track_ids, batch_size, rows):
    """Apply per-track affine RGB edits to collected band zero, preserving higher SH bands."""
    if rows == 0:
        return
    if isinstance(node, RigidGaussianModel) and node.track_albedos is not None:
        features = result.features.reshape(batch_size, rows, -1)
        matrices = node.track_albedos[track_ids]
        albedo = features[..., :3].to(matrices.dtype)
        transformed = (
            (matrices[None] @ torch.cat([albedo, torch.ones_like(albedo[..., :1])], -1).unsqueeze(-1))
            .squeeze(-1)
            .to(features.dtype)
        )
        # The inference collector owns these writable rows; higher SH bands retain their storage.
        features[..., :3].copy_(transformed)


def _collection_caches(model, device):
    """Return model-owned fixed-parameter/static caches, invalidating scratch on stream changes."""
    cache_enabled = model.config.renderer.cache_static_gaussians
    parameter_caches = getattr(model, "_camera_batch_parameter_cache", None)
    if parameter_caches is None:
        parameter_caches = {}
        model._camera_batch_parameter_cache = parameter_caches
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    static_cache = getattr(model, "_camera_batch_static_cache", None)
    if static_cache is None or getattr(model, "_camera_batch_collect_stream", None) != stream:
        # Recollect on a stream change instead of reusing storage whose producer
        # or previous render may still be running. Existing outputs retain their
        # own tensors; the allocator protects released storage on its source stream.
        static_cache = {}
        model._camera_batch_static_cache = static_cache
        model._camera_batch_assembly_cache = None
    model._camera_batch_collect_stream = stream
    return cache_enabled, parameter_caches, static_cache


def collect_camera_batch(
    model: GaussiansComposite, rendering_data: list[RenderingData], *, requested_outputs=None
) -> tuple[list[dict[str, torch.Tensor]], list[dict | None]]:
    """Collect all cameras together, with at most one collector dispatch per supported layer.

    - Unsupported layer types are collected view by view.
    - With cache_static_gaussians, an SH layer without time-dependent albedo, or
      with its Fourier evaluation folded into the render, is collected once for
      all views and reused from the static cache on subsequent calls.
    - Other supported layers are packed as view-major B*N rows: parameter
      activation, transforms, Fourier evaluation and, for deformable layers, the
      deformation network run once for all views.
    - Motion interpolation and ray-based timestamps use independent camera/track
      entries in shared kernels.
    """
    batch_size = len(rendering_data)
    collector = _collector_for_camera_batch(model)
    node_ids = camera_gaussian_node_ids(model)
    all_node_ids = list(model.gaussians_nodes)
    device = rendering_data[0].rays.device
    prepared_metadata = get_camera_batch_metadata(rendering_data)
    frame_times = (
        prepared_metadata.frame_timestamps_us
        if prepared_metadata is not None
        else torch.tensor(
            [BaseGaussianModel.get_frame_timestamp(rd) for rd in rendering_data],
            dtype=torch.int64,
            pin_memory=device.type == "cuda",
        ).to(device=device, non_blocking=True)
    )
    motion_by_owner: dict[RigidGaussianModel, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    outputs = []
    static_sources: list[collect.CollectorResult | None] = []
    folds: list[dict | None] = [None] * batch_size
    cache_enabled, parameter_caches, static_cache = _collection_caches(model, device)
    assembly = (
        _single_view_collection_assembly(model, node_ids, static_cache, collector)
        if batch_size == 1 and cache_enabled
        else None
    )
    fold_ids = [
        node_id
        for node_id in node_ids
        if type(model.gaussians_nodes[node_id]) is SHGaussianModel
        and isinstance(
            cast(
                collect.LayerConfigSH, collector.layer_handlers[all_node_ids.index(node_id)].layer_config
            ).embed_config,
            collect.HolisticRemapTimeInputEmbeddingConfig,
        )
    ]
    can_fold = len(fold_ids) == 1 and model._sensor_render_honors_fold(
        True, **({"requested_outputs": requested_outputs} if requested_outputs is not None else {})
    )
    output_offset = 0
    # Layers have different networks/parameter schemas; batching is across
    # cameras within each layer, with one dispatch per layer.
    for layer_index, node_id in enumerate(node_ids):
        node = model.gaussians_nodes[node_id]
        if not _supports_camera_batch_node(node):
            with torch.cuda.nvtx.range(f"nurec.render.camera_batch.collect_fallback(layer={node_id})"):
                fallback = _collect_camera_batch_fallback(model, node_id, rendering_data, requested_outputs)
            outputs.append(fallback)
            static_sources.append(None)
            output_offset += fallback["positions"].shape[1]
            reported: set[str] = getattr(model, "_camera_batch_fallback_layers", set())
            if node_id not in reported:
                logging.getLogger(__name__).info(
                    "Camera batch collects only specialized layer %s per view; other layers stay fused.", node_id
                )
                model._camera_batch_fallback_layers = reported | {node_id}
            continue
        parameters = node.get_parameters()
        context = BaseGaussianModel.CollectionContext(
            rendering_data=rendering_data[0],
            is_training_batch=False,
            tracks_edit=None,
            frustum_cull=None,
            build_segment_plan=False,
        )
        # SHGaussianModel's method only assembles references/CPU metadata.
        raw = SHGaussianModel.get_layer_data(node, context, parameters)
        rows = raw.positions.shape[0]
        fold = node_id in fold_ids and can_fold
        if cache_enabled and type(node) is SHGaussianModel and (raw.features_albedo.ndim == 2 or fold):
            result = _collect_static_layer(
                model, node_id, raw, rendering_data, static_cache, all_node_ids.index(node_id)
            )
            # Each view aliases the immutable collected layer; assembly copies only when required.
            if assembly is None:
                outputs.append(
                    {
                        field.name: getattr(result, field.name)[None].expand(batch_size, -1, -1)
                        for field in fields(result)
                    }
                )
                static_sources.append(result)
            if fold:
                folds = _prepare_fourier_folds(
                    raw,
                    rendering_data,
                    cast(
                        collect.LayerConfigSH, collector.layer_handlers[all_node_ids.index(node_id)].layer_config
                    ).embed_config,
                    prepared_metadata,
                    output_offset,
                )
            output_offset += rows
            continue
        parameter_cache = parameter_caches.get(node_id) if cache_enabled else None
        if cache_enabled and parameter_cache is None:
            parameter_cache = CameraBatchParameterCache()
            parameter_caches[node_id] = parameter_cache

        layer = _prepare_layer_for_views(model, node, parameters, raw, rendering_data, motion_by_owner, parameter_cache)
        result = collector.collect(
            collect.LayersData(layers=[layer], frame_timestamp_us=frame_times),
            layer_indices=[all_node_ids.index(node_id)],
            out=assembly.layer_results[layer_index] if assembly is not None else None,
        )
        _apply_track_albedos(node, result, parameters.get("gaussian_cuboid_ids"), batch_size, rows)
        output_offset += rows
        if assembly is None:
            static_sources.append(None)
            outputs.append(
                {
                    field.name: getattr(result, field.name).reshape(
                        batch_size, rows, getattr(result, field.name).shape[-1]
                    )
                    for field in fields(result)
                }
            )
    tensors = assembly.tensors if assembly is not None else _assemble_camera_batch(model, outputs, static_sources)
    # Ordered identities keep borrowed layer destinations aligned with the active scene.
    model._camera_batch_assembly_node_ids = tuple(node_ids)
    model._camera_renderer._fourier_fold_ref = None
    return [{name: tensor[index] for name, tensor in tensors.items()} for index in range(batch_size)], folds
