# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera batch rendering orchestration and per-view scene/output handling.

Ray construction belongs to render_batch_rays; shared request/input records live
in render_batch_types. Model-specific metadata is attached between the internal
preparation and ray-generation stages, inside the measured render call."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Optional, Sequence

import torch

from ncore.data import ShutterType
from nurec.models.gaussians.gaussians_composite import GaussiansComposite
from nurec.render import render_batch_rays
from nurec.render.render_batch_types import CameraFrameRequest, _CameraBatchInputs
from nurec.utils.batch import CameraFrameLabels, DataAndRenderingBatch, DataBatch, RenderingBatch
from nurec.utils.camera_batch_metadata import CameraBatchFrameSpec, prepare_cached_camera_batch_metadata
from nurec.utils.misc import unpack_optional
from nurec.utils.profiling import ScopedTimer


if TYPE_CHECKING:
    from nurec.render.render import CameraFrame, CameraRenderOptions


def _camera_batch_frame_specs(batch):
    """Describe each current view for collection/post-processing metadata in the original request order."""
    return [
        CameraBatchFrameSpec(
            width=int(intrinsics.resolution[0]),
            height=int(intrinsics.resolution[1]),
            start_us=request.camera_to_world.start_timestamp_us,
            end_us=request.camera_to_world.end_timestamp_us,
            unique_sensor_idx=request.unique_sensor_idx if request.unique_sensor_idx is not None else -1,
            training_frame_idx=request.training_frame_idx if request.training_frame_idx is not None else -1,
            global_shutter=getattr(intrinsics, "shutter_type", None) == ShutterType.GLOBAL,
        )
        for request, intrinsics in zip(batch.requests, batch.intrinsics, strict=True)
    ]


def _attach_camera_batch_metadata(renderable, inputs: _CameraBatchInputs) -> _CameraBatchInputs:
    """Attach this call's collection/post-processing metadata before generating rays."""
    from nurec.models.gaussians.camera_batch_collection import camera_batch_metadata_config

    cache = renderable._static_camera_inputs
    if cache.metadata_config is None:
        cache.metadata_config = camera_batch_metadata_config(renderable._model)
    metadata = prepare_cached_camera_batch_metadata(
        _camera_batch_frame_specs(inputs),
        cache.metadata_layouts,
        device=renderable.device,
        **cache.metadata_config,
    )
    # The immutable wrapper shares the existing pose/timestamp/ID storage; no tensor data is copied.
    return replace(inputs, metadata=metadata)


def render_camera_frames(
    renderable,
    requests: Sequence[CameraFrameRequest],
    render_options: Optional[CameraRenderOptions] = None,
) -> list[CameraFrame]:
    """Implement RenderableModel.render_camera_frames.

    See that method's docstring for supported configurations, fallbacks and errors.
    """
    renderable._last_camera_batch_sizes = ()
    if not requests:
        return []
    _require_camera_batch_model(renderable)
    render_options = _camera_batch_render_options(renderable, render_options)
    ray_bundles = _prepare_camera_ray_bundles(renderable, requests)
    # Actor transforms run before autocast, preserving the scalar path's pose precision.
    requests = [
        replace(
            request,
            actors_snapshot=renderable._resolve_actors_snapshot_to_internal_tracks(
                request.actors_snapshot, request.frame_start_us, request.frame_end_us
            ),
        )
        if request.actors_snapshot is not None
        else request
        for request in requests
    ]
    edited_tracks = _camera_batch_actor_edits(renderable, requests)
    actor_scopes = [
        request.actors_snapshot.scope_actor_ids if request.actors_snapshot is not None else None for request in requests
    ]
    return _render_camera_ray_bundles(
        renderable, ray_bundles, edited_tracks, render_options, actor_scope_track_ids=actor_scopes
    )


def _require_camera_batch_model(renderable):
    """Require the Gaussian model and world-coordinate conversion used by batch preparation/rendering."""
    if not isinstance(renderable._model, GaussiansComposite):
        raise ValueError("Camera batching requires a Gaussian model.")
    if renderable._world_to_nurec is None:
        raise ValueError("World-to-NuRec transformation is required but not initialized")


def _camera_batch_render_options(renderable, render_options):
    """Resolve default output channels and reject semantic output absent from compact artifacts."""

    from nurec.render.render import CameraRenderOptions

    if render_options is None:
        render_options = CameraRenderOptions()
    if render_options.semantic_image and renderable._compact_camera_extra_signals_missing:
        raise ValueError(
            "compact USDZ artifacts omit camera_extra_signal; "
            "semantic renders require recompressing with "
            "--preserve-extra-signal-tensor camera_extra_signal"
        )
    return render_options


def _prepare_camera_ray_bundles(renderable, requests):
    """Prepare frame data and generate rays within the measured preparation and ray-generation stages."""
    from nurec.render.render import RayBundle

    with torch.no_grad():
        with (
            torch.cuda.nvtx.range(f"nurec.render.camera_batch.prepare(cameras={len(requests)})")
            if renderable.device.type == "cuda"
            else nullcontext()
        ):
            inputs = render_batch_rays._prepare_camera_inputs(
                requests, renderable._world_to_nurec, renderable.device, renderable._static_camera_inputs
            )
            inputs = _attach_camera_batch_metadata(renderable, inputs)

    # Keep the ray stage visible to Nsight independently of detailed ScopedTimer profiling.
    with (
        torch.cuda.nvtx.range(f"nurec.render.camera_batch.rays(cameras={len(requests)})")
        if renderable.device.type == "cuda"
        else nullcontext()
    ):
        return render_batch_rays._build_ray_bundles(RayBundle, inputs)


def _camera_batch_actor_edits(renderable, requests):
    """Retain an independent optional actor-track override for each view's exposure interval."""
    edited_tracks = []
    for request in requests:
        # Actor pose edits must precede autocast, as in the single-camera path.
        edited_tracks.append(
            renderable._edit_actors(
                request.actors_snapshot,
                request.frame_start_us,
                request.frame_end_us,
            )
            if request.actors_snapshot is not None
            else None
        )
    return edited_tracks


def _render_camera_ray_bundles(renderable, ray_bundles, edited_tracks, render_options, *, actor_scope_track_ids=None):
    """Run the batched Gaussian model and apply the shared per-view output conversion."""
    from nurec.models.gaussians.renderers import RequestedOutputs

    with renderable.autocast, torch.no_grad(), ScopedTimer("RenderableModel.render_camera_frames"):
        # Wrap each view in the model's existing data/rendering interface without merging its frame identity.
        batches = [
            DataAndRenderingBatch(
                data=DataBatch(camera=DataBatch.Camera(meta=[bundle.frame_meta], labels=CameraFrameLabels())),
                rendering=RenderingBatch(camera=bundle.rendering_data),
            )
            for bundle in ray_bundles
        ]
        outputs = renderable._model.forward_camera_batch(
            batches,
            edited_cuboid_tracks=edited_tracks,
            actor_scope_track_ids=actor_scope_track_ids,
            requested_camera_outputs=RequestedOutputs(
                distance=render_options.distance_image, extra_signals=render_options.semantic_image
            ),
        )
        # Capture actual raster groups after compatibility splitting, which may differ from the input view count.
        renderable._last_camera_batch_sizes = tuple(
            getattr(renderable._model._camera_renderer, "last_camera_batch_sizes", ())
        )
        return [
            renderable._camera_frame_from_rendered(unpack_optional(output.rendered_cam), bundle, render_options)
            for output, bundle in zip(outputs, ray_bundles, strict=True)
        ]
