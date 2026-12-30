# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured rendering and report recording, independent of image export."""

from __future__ import annotations

import json
import logging
import time

from contextlib import ExitStack
from typing import Any

import torch

from nurec.utils.io.export.render_batch_types import (
    BatchAxis,
    BatchMeasurement,
    BatchRenderResult,
    BatchRunOptions,
    RenderBatch,
)


log = logging.getLogger(__name__)
PREPARATION = {"scope": "render_call", "included_in_render_timing": True, "static_camera_calibration": "precomputed"}


class BatchRunner:
    def __init__(
        self, renderable, options: BatchRunOptions, timer, validate_output, batch_names: dict[int, str]
    ) -> None:
        """Retain the model and execution policy; preparation and image export are owned by callers."""
        self.renderable = renderable
        self.batch_names = batch_names
        self.options = options
        self.timer = timer
        self.validate_output = validate_output

    def capture(self, batch: RenderBatch) -> ExitStack:
        """Enter inference/device and optional capture scopes; unwind every entered scope on failure."""
        contexts = ExitStack()
        try:
            contexts.enter_context(torch.cuda.device(self.renderable.device))
            contexts.enter_context(torch.inference_mode())
            if self.options.nsight_capture is not None:
                frames = {"frame_indices": list(batch.frame_indices)} if batch.axis is BatchAxis.FRAME else {}
                contexts.enter_context(
                    self.options.nsight_capture.batch_frame(
                        self.batch_names[batch.batch_idx], list(batch.camera_ids), batch.frame_index, **frames
                    )
                )
        except BaseException:
            contexts.close()
            raise
        return contexts

    def warmup(self, batch: RenderBatch, requests) -> None:
        """Run unreported warmup calls; the coordinator selects when to warm up."""
        for iteration in range(1, self.options.warmup_frames + 1):
            with self.timer(self.renderable.device, label=self._label("warmup", batch, iteration), record_sample=False):
                outputs = self._render(requests)
            self._validate(batch, outputs)
            del outputs

    def render(self, batch: RenderBatch, requests, iteration: int) -> BatchRenderResult:
        """Time one complete batch call, then validate outputs outside the measured interval.

        CUDA duration includes current-frame preparation and rendering; fixed calibration
        was prepared earlier. CPU wall time covers the rendering API call.
        """
        with self.timer(
            self.renderable.device,
            label=self._label("forward", batch, iteration),
            record_sample=self.options.report or self.options.save_outputs,
        ):
            started = time.perf_counter() if self.options.report else 0.0
            outputs = self._render(requests)
            elapsed = (time.perf_counter() - started) * 1000 if self.options.report else 0.0
        self._validate(batch, outputs)
        if not self.options.report and not self.options.save_outputs:
            return BatchRenderResult([], None)
        measurement = BatchMeasurement(
            iteration,
            list(self.renderable.last_camera_batch_sizes),
            elapsed,
            self.timer.milliseconds[-1],
            self.timer.valid[-1],
        )
        return BatchRenderResult(outputs, measurement)

    def _render(self, requests):
        """Dispatch already planned requests through the batched rendering API, including batch size one."""
        return self.renderable.render_camera_frames(requests, render_options=self.options.render_options)

    def _validate(self, batch: RenderBatch, outputs) -> None:
        """Check output cardinality and per-view dimensions without changing measurement samples."""
        if len(outputs) != len(batch.cameras):
            raise ValueError(f"Batch returned {len(outputs)} frames for {len(batch.cameras)} cameras")
        for camera, output in zip(batch.cameras, outputs, strict=True):
            self.validate_output(output, camera.output_resolution, self.options.render_options)

    def _label(self, phase: str, batch: RenderBatch, iteration: int) -> str:
        """Identify a render call by phase, logical camera group, source frame and repetition."""
        return f"nurec.render.camera_batch.{phase}(batch={self.batch_names[batch.batch_idx]}, frame={batch.frame_index}, iteration={iteration})"


class BatchMetricsRecorder:
    def __init__(
        self, collector, sequence_id, selection, states, batches, output_dir, batch_names: dict[int, str]
    ) -> None:
        """Bind report provenance and retain measured call records for final export."""
        self.collector = collector
        self.batch_names = batch_names
        self.sequence_id = sequence_id
        self.selection = selection
        self.output_dir = output_dir
        # JSON report rows in measured-call order, retaining logical batch membership and timing.
        self.measurements: list[dict[str, Any]] = []
        if collector is not None:
            metadata = self._metadata(states, batches)
            for metric in ("render_time_ms", "cuda_ms", "frame_wall_ms"):
                collector.set_metric_metadata(metric, **metadata)

    def _batch_sizes(self) -> dict[str, int]:
        """Report the requested active-axis size and one for the inactive axis."""
        return dict(
            frame_batch_size=(self.selection.batch_size if self.selection.axis is BatchAxis.FRAME else 1),
            camera_batch_size=(self.selection.batch_size if self.selection.axis is BatchAxis.CAMERA else 1),
        )

    def _metadata(self, states, batches) -> dict:
        """Describe timing boundaries and ordered group membership for downstream comparisons."""
        return dict(
            timing_scope=self.selection.timing_scope,
            input_preparation="static_camera_cache_per_call_frame_data",
            batch_axis=self.selection.axis.name.lower(),
            **self._batch_sizes(),
            resolutions={state.camera_id: list(state.output_resolution) for state in states},
            batch_members={self.batch_names[batch.batch_idx]: list(batch.camera_ids) for batch in batches},
            preparation=PREPARATION,
        )

    def record(self, batch: RenderBatch, measurement: BatchMeasurement | None) -> None:
        """Append one whole-call CUDA sample and its exact view/frame membership; omit disabled reports."""
        if self.collector is None or measurement is None:
            return
        self.collector.record_frame(
            sequence_id=self.sequence_id,
            sensor_id=self.batch_names[batch.batch_idx],
            frame=batch.frame_index,
            iteration=measurement.iteration,
            render_time_ms=measurement.render_time_ms,
            cuda_ms=measurement.cuda_ms,
            metric_validity={"cuda_ms": measurement.valid},
        )
        self.measurements.append(
            dict(
                batch_id=self.batch_names[batch.batch_idx],
                camera_ids=list(batch.camera_ids),
                frame=batch.frame_index,
                frame_indices=list(batch.frame_indices),
                batch_axis=batch.axis.name.lower(),
                iteration=measurement.iteration,
                raster_batch_sizes=measurement.raster_batch_sizes,
                render_time_ms=measurement.render_time_ms,
                cuda_ms=measurement.cuda_ms,
                valid=measurement.valid,
            )
        )
        log.info(
            "Batch %s frame %d iteration %d: %d views, raster batches %s, wall %.3f ms, CUDA %.3f ms",
            self.batch_names[batch.batch_idx],
            batch.frame_index,
            measurement.iteration,
            len(batch.cameras),
            measurement.raster_batch_sizes,
            measurement.render_time_ms,
            measurement.cuda_ms,
        )

    def finish(self) -> None:
        """Write call-level JSON and aggregate totals without dividing by batch size."""
        if self.collector is None:
            return
        path = self.output_dir / f"{self.selection.axis.name.lower()}_batch_metrics.json"
        path.write_text(
            json.dumps(
                dict(
                    timing_scope=self.selection.timing_scope,
                    input_preparation="static_camera_cache_per_call_frame_data",
                    batch_axis=self.selection.axis.name.lower(),
                    **self._batch_sizes(),
                    preparation=PREPARATION,
                    batches=self.measurements,
                    totals=dict(render_cuda_ms=sum(row["cuda_ms"] for row in self.measurements)),
                ),
                indent=2,
            )
        )
