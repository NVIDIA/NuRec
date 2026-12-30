# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI coordination for camera batches and consecutive-frame batches."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from nurec.render import RenderableModel
from nurec.utils.cudaeventtimer import CudaEventTimer
from nurec.utils.io.export.render_batch_output import ImageExporter, build_batch_export_names
from nurec.utils.io.export.render_batch_output import _ColorBatchDownloader as _ColorBatchDownloader
from nurec.utils.io.export.render_batch_plan import (
    build_camera_requests,
    plan_camera_batches,
    plan_frame_batches,
    prepare_camera_batch_states,
    prepare_static_groups,
)
from nurec.utils.io.export.render_batch_runner import BatchMetricsRecorder, BatchRunner
from nurec.utils.io.export.render_batch_types import (
    BatchAxis,
    BatchMeasurement,
    BatchRunOptions,
    BatchSelection,
    FrameRequestOptions,
    ImageExportOptions,
)
from nurec.utils.io.export.render_frame_pipeline import FramePipelineRecorder
from nurec.utils.metrics import MetricsCollector


if TYPE_CHECKING:
    from nurec.utils.io.export.render import SensorCalibProvider


def render_camera_batch_frames(
    renderable: RenderableModel,
    calib_provider: SensorCalibProvider,
    *,
    selection: BatchSelection,
    request_options: FrameRequestOptions,
    execution: BatchRunOptions,
    output: ImageExportOptions,
    metrics_collector: MetricsCollector | None,
    metrics_sequence_id: str,
) -> None:
    """Plan the selected camera/frame batches, execute them and finish their optional outputs.

    Planning and static camera preparation run once. The runner owns render-call
    timing and validation; the exporter owns image conversion and asynchronous saves.
    Each repetition has a pipeline wall sample including request preparation and
    consumption. Warm-ups and metric reporting are excluded; whole-batch durations are not normalized.
    """
    # render.py imports this coordinator, so defer this import to avoid a module initialization cycle.
    from nurec.utils.io.export.render import validate_camera_output

    # Load calibration, resolve output dimensions and select the frame range for each requested camera.
    camera_batch_states = prepare_camera_batch_states(renderable, calib_provider, selection)
    # Frame batches vary source frames of one camera; camera batches vary cameras at one source-frame index.
    render_batches = (
        plan_frame_batches(camera_batch_states, selection.batch_size)
        if selection.axis is BatchAxis.FRAME
        else plan_camera_batches(camera_batch_states, selection.batch_size)
    )
    # Reuse calibration/resolution preparation across calls with the same ordered camera membership.
    prepare_static_groups(renderable, render_batches)
    # Generate each group's export label once; metrics, captures and images share this numeric-index lookup.
    batch_names = build_batch_export_names(render_batches)
    metrics = BatchMetricsRecorder(
        metrics_collector,
        metrics_sequence_id,
        selection,
        camera_batch_states,
        render_batches,
        output.output_dir,
        batch_names,
    )
    runner = BatchRunner(
        renderable, execution, CudaEventTimer("nurec.render.camera_batch.forward"), validate_camera_output, batch_names
    )
    # --save none skips the exporter and its worker pool. nullcontext keeps the execution loop identical.
    exporter = (
        ImageExporter(camera_batch_states, output, execution.iterations, batch_names)
        if execution.save_outputs
        else None
    )
    pipeline = FramePipelineRecorder(
        enabled=execution.report,
        range_factory=torch.cuda.nvtx.range,
        collector=metrics_collector,
        sequence_id=metrics_sequence_id,
    )
    # The exporter context drains queued saves and closes its worker pool when the loop finishes.
    with exporter if exporter is not None else nullcontext():
        for batch in render_batches:
            # Keep one capture per logical batch while measuring each repetition independently.
            with runner.capture(batch):
                for iteration in range(1, execution.iterations + 1):
                    with pipeline.measure(
                        batch.camera_ids,
                        batch.frame_indices,
                        iteration=iteration,
                        group_id=batch_names[batch.batch_idx],
                    ) as pipeline_timing:
                        requests = build_camera_requests(batch, calib_provider, request_options)
                        measurement = _run_batch_repetition(
                            batch, requests, iteration, runner, exporter, pipeline_timing
                        )
                    # Match scalar timing: stop the pipeline clock before metric insertion and reporting.
                    metrics.record(batch, measurement)
    # Final report serialization and asynchronous image completion are outside each sample.
    metrics.finish()


def _run_batch_repetition(batch, requests, iteration, runner, exporter, pipeline_timing) -> BatchMeasurement | None:
    """Consume a repetition and release outputs/actor overrides before returning its small timing record."""
    try:
        first_selected = all(batch.frame_index == camera.frame_indices.start for camera in batch.cameras)
        if iteration == 1 and runner.options.warmup_frames > 0 and first_selected:
            with pipeline_timing.warmup():
                runner.warmup(batch, requests)
        with torch.cuda.nvtx.range(
            f"nurec.render.camera_batch(batch={runner.batch_names[batch.batch_idx]}, frame={batch.frame_index})"
        ):
            result = runner.render(batch, requests, iteration)
            if exporter is not None:
                exporter.export(batch, requests, result)
            measurement = result.measurement
            # Release this repetition's GPU outputs before its wall timer stops.
            del result
            return measurement
    finally:
        for request in requests:
            request.actors_snapshot = None
