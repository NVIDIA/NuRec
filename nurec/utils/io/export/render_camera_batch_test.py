# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the camera batch CLI schedule, metadata and output lifetime."""

import importlib
import json
import tempfile
import unittest
import weakref

from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from click.testing import CliRunner
from PIL import Image
from torch.utils._python_dispatch import TorchDispatchMode

from nurec.render import CameraFrame, CameraRenderOptions, PoseRange
from nurec.utils.io.export.render_batch_types import (
    BatchAxis,
    BatchRunOptions,
    BatchSelection,
    CameraBatchState,
    FrameRequestOptions,
    ImageExportOptions,
)
from nurec.utils.io.export.render_camera_batch import _ColorBatchDownloader, render_camera_batch_frames


def _render_metric_calls(collector):
    """Select per-render CUDA/API samples separately from per-repetition pipeline wall samples."""
    return [call for call in collector.record_frame.call_args_list if "cuda_ms" in call.kwargs]


class TestColorBatchDownloader(unittest.TestCase):
    def test_one_packed_conversion_and_copy_preserve_values_order_and_lifetime(self):
        """Verify one packed conversion and copy preserve values order and lifetime."""
        colors = [
            torch.tensor([-0.1, 0.0, 0.001, 0.5, 0.999, 1.1]).repeat(6).reshape(3, 4, 3),
            torch.linspace(-0.2, 1.2, 18).reshape(2, 3, 3),
        ]
        # Include a depth-only camera between differently sized RGB images.
        frames = [
            CameraFrame(color_image=colors[0]),
            CameraFrame(distance_image=torch.ones(2, 2)),
            CameraFrame(color_image=colors[1]),
        ]
        expected = [(color * 255).clamp(0, 255).to(torch.uint8).numpy().copy() for color in colors]
        operations = []

        class RecordOperations(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                """Observe tensor operations so the test can detect unexpected allocation or copying."""
                if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.clamp.default, torch.ops.aten.copy_.default):
                    operations.append((func, tuple(args[0].shape)))
                return func(*args, **(kwargs or {}))

        downloader = _ColorBatchDownloader()
        with RecordOperations():
            actual = downloader.download(frames)
        self.assertEqual(
            operations,
            [
                (torch.ops.aten.mul.Tensor, (18, 3)),
                (torch.ops.aten.clamp.default, (18, 3)),
                (torch.ops.aten.copy_.default, (18, 3)),
            ],
        )
        self.assertIsNone(actual[1])
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[2], expected[1])
        # Reusing the scratch buffer and mutating the source must not change
        # images already queued for saving or retained as min/max samples.
        colors[0].zero_()
        colors[1].fill_(1)
        reordered = downloader.download([frames[2], frames[0]])
        np.testing.assert_array_equal(reordered[0], np.full((2, 3, 3), 255, dtype=np.uint8))
        np.testing.assert_array_equal(reordered[1], np.zeros((3, 4, 3), dtype=np.uint8))
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[2], expected[1])

    def test_adjacent_rendered_images_skip_packing_copy(self):
        """Verify adjacent rendered images skip packing copy."""
        colors = torch.linspace(-0.2, 1.2, 72).reshape(2, 3, 4, 3)
        frames = [CameraFrame(color_image=colors[index]) for index in range(2)]
        expected = (colors * 255).clamp(0, 255).to(torch.uint8).numpy().copy()
        operations = []

        class RecordOperations(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                """Observe tensor operations so the test can detect unexpected allocation or copying."""
                self_outer.assertNotIn(func, (torch.ops.aten.cat.default, torch.ops.aten.stack.default))
                if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.clamp.default, torch.ops.aten.copy_.default):
                    operations.append((func, tuple(args[0].shape)))
                return func(*args, **(kwargs or {}))

        self_outer = self
        downloader = _ColorBatchDownloader()
        with RecordOperations():
            actual = downloader.download(frames)
        self.assertEqual(
            operations,
            [
                (torch.ops.aten.mul.Tensor, (24, 3)),
                (torch.ops.aten.clamp.default, (24, 3)),
                (torch.ops.aten.copy_.default, (24, 3)),
            ],
        )
        colors.zero_()
        downloader.download(frames)
        for index, image in enumerate(actual):
            np.testing.assert_array_equal(image, expected[index])

    def test_no_color_outputs_perform_no_tensor_operations(self):
        """Verify no color outputs perform no tensor operations."""

        class NoTensorOperations(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                """Observe tensor operations so the test can detect unexpected allocation or copying."""
                raise AssertionError(f"Unexpected transfer or tensor operation: {func}")

        frame = CameraFrame(distance_image=torch.ones(2, 2))
        with NoTensorOperations():
            self.assertEqual(_ColorBatchDownloader().download([frame]), [None])
            self.assertEqual(_ColorBatchDownloader().download([]), [])


class _FakeNsightCapture:
    """Record context boundaries without starting a profiler or touching CUDA."""

    def __init__(self):
        """Initialize the test double and retain its configured inputs and recorded calls."""
        self.active = None
        self.records = []

    @contextmanager
    def batch_frame(self, batch_id, camera_ids, frame, *, frame_indices=None):
        """Record the requested capture group and source frames without starting Nsight."""
        assert self.active is None, "Camera batch captures must not overlap"
        record = {
            "batch_id": batch_id,
            "camera_ids": list(camera_ids),
            "frame": frame,
            "renders": [],
            "complete": False,
        }
        if frame_indices is not None:
            record["frame_indices"] = list(frame_indices)
        self.records.append(record)
        self.active = record
        try:
            yield
            record["complete"] = True
        finally:
            self.active = None


class TestCameraBatchCli(unittest.TestCase):
    def test_save_none_does_not_create_a_thread_pool(self):
        """Verify save none does not create a thread pool."""
        output = importlib.import_module("nurec.utils.io.export.render_batch_output")
        with patch.object(output, "ThreadPoolExecutor", side_effect=AssertionError("No exporter threads")):
            self.run_batches(save_modes={"none"}, report=True)

    def run_batches(
        self,
        *,
        camera_ids=("cam2", "cam0", "cam1"),
        camera_batch_size=2,
        frame_batch_size=1,
        frame_index="1-3",
        frame_step=2,
        frame_counts=None,
        iterations=1,
        warmup_frames=0,
        report=True,
        save_modes=(),
        durations=None,
        short_output=False,
        nsight_capture=None,
        fail_call=None,
    ):
        """Execute the batch CLI with controlled renderer, timer, calibration and export fixtures."""
        module = importlib.import_module("nurec.utils.io.export.render_camera_batch")
        cli_module = importlib.import_module("nurec.utils.io.export.render")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        output = Path(tmp.name)
        options = CameraRenderOptions(color_image=True)
        timing = SimpleNamespace(active=False, record_sample=False)
        calls = []
        preparation_calls = []
        prepared_per_render = []
        buffers = {camera: torch.empty((2, 4, 3)) for camera in camera_ids}
        metrics = MagicMock() if report else None
        values = iter(durations or range(1, 100))
        original_empty_like = torch.empty_like

        class Timer:
            def __init__(self, *args):
                """Initialize the test double and retain its configured inputs and recorded calls."""
                self.label = args[0] if args else ""
                self.milliseconds = []
                self.valid = []

            @contextmanager
            def __call__(self, device, *, label=None, record_sample=True):
                """Apply the fixture behavior and record its inputs for later assertions."""
                timing.active = True
                timing.record_sample = record_sample
                try:
                    yield
                finally:
                    timing.active = False
                    timing.record_sample = False
                if record_sample:
                    self.milliseconds.append(0.5 if self.label.endswith(".prepare") else float(next(values)))
                    self.valid.append(True)

        def camera_number(camera):
            """Resolve the deterministic camera identifier used by the CLI fixture."""
            return int(camera[-1])

        def get_pose(camera, frame):
            """Return the fixture pose for the requested camera and source frame."""
            timestamp = frame * 100 + camera_number(camera) * 10
            tquat = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            return PoseRange(
                start_pose_tquat_sensor_world=tquat,
                end_pose_tquat_sensor_world=tquat,
                start_timestamp_us=timestamp,
                end_timestamp_us=timestamp + 5,
            )

        provider = SimpleNamespace(
            get_camera_calibration=lambda camera: SimpleNamespace(
                camera_model_parameters=SimpleNamespace(resolution=(4, 2)),
                unique_sensor_idx=camera_number(camera),
            ),
            get_num_camera_frames=lambda camera: (frame_counts or {}).get(camera, 4),
            get_camera_view_pose=get_pose,
            get_unique_frame_index=lambda camera, frame: camera_number(camera) * 100 + frame,
        )
        mapping = np.arange(1000, dtype=np.int32) + 500
        mapping[103] = -1

        def prepare(groups):
            """Prepare the configured fake render inputs while recording state for later assertions."""
            self.assertTrue(timing.active, "Input preparation must occur inside the render timer")
            prepared = [SimpleNamespace(requests=tuple(group)) for group in groups]
            preparation_calls.append((groups, prepared))
            return prepared

        def render(requests, *, render_options):
            """Simulate current-frame preparation inside the public render call's timer."""
            inputs = prepare([requests])[0]
            prepared_per_render.append(inputs)
            self.assertTrue(timing.active)
            self.assertIs(render_options, options)
            calls.append((list(requests), timing.record_sample))
            if nsight_capture is not None:
                self.assertIsNotNone(nsight_capture.active, "Capture must cover warmups and measured renders")
                self.assertEqual(
                    nsight_capture.active["camera_ids"],
                    [f"cam{request.unique_sensor_idx}" for request in requests],
                )
                self.assertEqual(nsight_capture.active["frame"], requests[0].frame_start_us // 100)
                nsight_capture.active["renders"].append(timing.record_sample)
            if fail_call == len(calls):
                raise RuntimeError("injected render failure")
            outputs = []
            for request in requests:
                camera = f"cam{request.unique_sensor_idx}"
                buffers[camera].fill_(len(calls) / 16)
                outputs.append(CameraFrame(color_image=buffers[camera]))
            renderable.last_camera_batch_sizes = [len(requests)]
            return outputs[:-1] if short_output else outputs

        def prepare_static(calibrations):
            """Record fixed-calibration preparation separately from measured render calls."""
            self.assertFalse(timing.active, "Fixed calibration must be prepared outside the render timer")
            return [p for p, _ in calibrations]

        renderable = SimpleNamespace(
            device=torch.device("cpu"),
            render_camera_frames=render,
            prepare_camera_inputs=lambda calibrations: [
                SimpleNamespace(intrinsics=p) for p in prepare_static(calibrations)
            ],
            last_camera_batch_sizes=[],
        )

        def validate(frame, resolution, render_options):
            """Record output validation for assertions that it occurs outside render timing."""
            self.assertFalse(timing.active, "Validation must be outside rendering timing")
            self.assertEqual(tuple(frame.color_image.shape), (resolution[1], resolution[0], 3))

        def empty_like(tensor, *args, **kwargs):
            """Record allocation requests while preserving the mocked tensor behavior."""
            kwargs.pop("pin_memory", None)
            return original_empty_like(tensor, *args, **kwargs)

        with ExitStack() as stack:
            downloads = stack.enter_context(
                patch.object(
                    module._ColorBatchDownloader,
                    "download",
                    autospec=True,
                    side_effect=module._ColorBatchDownloader.download,
                )
            )
            stack.enter_context(patch.object(module, "CudaEventTimer", Timer))
            stack.enter_context(patch.object(module.torch.cuda, "device", lambda device: nullcontext()))
            stack.enter_context(patch.object(module.torch.cuda.nvtx, "range", lambda name: nullcontext()))
            stack.enter_context(patch.object(module.torch, "empty_like", empty_like))
            stack.enter_context(patch.object(cli_module, "validate_camera_output", validate))
            if "none" in save_modes:
                stack.enter_context(
                    patch.object(
                        importlib.import_module("nurec.utils.io.export.render_batch_output"),
                        "_prepare_images",
                        side_effect=AssertionError("No transfers"),
                    )
                )
            render_camera_batch_frames(
                renderable,
                provider,
                selection=BatchSelection(
                    camera_ids=list(camera_ids),
                    axis=BatchAxis.FRAME if frame_batch_size > 1 else BatchAxis.CAMERA,
                    batch_size=frame_batch_size if frame_batch_size > 1 else camera_batch_size,
                    frame_index=frame_index,
                    frame_step=frame_step,
                    height=None,
                    image_scale=None,
                ),
                request_options=FrameRequestOptions(
                    replicate_training_views=True,
                    training_frame_mapping=mapping,
                    rendering_clip_start_us=0,
                    rendering_clip_end_us=10_000,
                    actor_tracks=None,
                    demo_actor_transform=False,
                ),
                execution=BatchRunOptions(
                    warmup_frames=warmup_frames,
                    iterations=iterations,
                    render_options=options,
                    report=metrics is not None,
                    save_outputs="none" not in set(save_modes),
                    nsight_capture=nsight_capture,
                ),
                output=ImageExportOptions(
                    output_dir=output,
                    save_modes=set(save_modes),
                    frame_naming="contiguous-output-index",
                    image_format="png",
                    max_pending_save_tasks=2,
                    save_workers=1,
                    render_options=options,
                    actor_tracks_to_overlay=None,
                    render_bboxes="none",
                    bbox_color=(0, 255, 0),
                    label_labeler=None,
                    class_color_lut=None,
                    colorization_max_distance=80.0,
                ),
                metrics_collector=metrics,
                metrics_sequence_id="sequence",
            )
        return SimpleNamespace(
            output=output,
            calls=calls,
            metrics=metrics,
            downloads=downloads,
            preparation_calls=preparation_calls,
            prepared_per_render=prepared_per_render,
        )

    def test_size_one_plans_measures_and_reports_every_selected_view(self):
        """Render single-view batches camera by camera while preserving warmups, timing and reporting."""
        result = self.run_batches(camera_batch_size=1, save_modes=("none",), warmup_frames=2)
        measured = [requests for requests, recorded in result.calls if recorded]
        self.assertEqual(len(measured), 6)
        self.assertTrue(all(len(requests) == 1 for requests in measured))
        self.assertEqual(
            [(requests[0].unique_sensor_idx, requests[0].frame_start_us // 100) for requests in measured],
            [(2, 1), (2, 3), (0, 1), (0, 3), (1, 1), (1, 3)],
        )
        self.assertEqual(sum(not recorded for _, recorded in result.calls), 6)
        report = json.loads((result.output / "camera_batch_metrics.json").read_text())
        self.assertEqual(len(report["batches"]), 6)
        self.assertTrue(all(row["raster_batch_sizes"] == [1] for row in report["batches"]))
        self.assertEqual(result.downloads.call_count, 0)

    def test_frame_batches_keep_independent_timestamps_and_each_camera_tail(self):
        """Verify frame batches keep independent timestamps and each camera tail."""
        result = self.run_batches(
            camera_ids=("cam0", "cam1"),
            camera_batch_size=1,
            frame_batch_size=6,
            frame_index="all",
            frame_step=1,
            frame_counts={"cam0": 13, "cam1": 8},
            save_modes=("none",),
            warmup_frames=2,
        )
        measured = [requests for requests, recorded in result.calls if recorded]
        self.assertEqual(len(measured), 5)
        self.assertEqual(
            [[r.frame_start_us for r in requests] for requests in measured],
            [
                list(range(0, 600, 100)),
                list(range(600, 1200, 100)),
                [1200],
                list(range(10, 610, 100)),
                [610, 710],
            ],
        )
        self.assertEqual(
            [[r.unique_sensor_idx for r in requests] for requests in measured],
            [[0] * 6, [0] * 6, [0], [1] * 6, [1] * 2],
        )
        for requests in measured:
            for request in requests:
                self.assertEqual(request.frame_end_us - request.frame_start_us, 5)
                self.assertEqual(
                    request.training_frame_idx,
                    None if request.unique_frame_idx == 103 else request.unique_frame_idx + 500,
                )
        self.assertEqual(sum(not recorded for _, recorded in result.calls), 4)
        self.assertEqual(len(result.preparation_calls), len(result.calls))
        self.assertEqual(result.downloads.call_count, 0)
        report = json.loads((result.output / "frame_batch_metrics.json").read_text())
        self.assertEqual(
            [row["frame_indices"] for row in report["batches"]],
            [list(range(6)), list(range(6, 12)), [12], list(range(6)), [6, 7]],
        )
        self.assertTrue(report["preparation"]["included_in_render_timing"])

    def test_frame_batch_saves_source_frames_and_keeps_partial_batch(self):
        """Verify frame batch saves source frames and keeps partial batch."""
        result = self.run_batches(
            camera_ids=("cam0",),
            camera_batch_size=1,
            frame_batch_size=6,
            frame_index="all",
            frame_step=1,
            frame_counts={"cam0": 7},
        )
        self.assertEqual([len(requests) for requests, _ in result.calls], [6, 1])
        timestamps = json.loads((result.output / "color" / "cam0" / "timestamps.json").read_text())
        self.assertEqual([row["source_frame_idx"] for row in timestamps], list(range(7)))
        self.assertEqual([row["frame_start_timestamp_us"] for row in timestamps], list(range(0, 700, 100)))
        self.assertEqual([row["frame_batch_size"] for row in timestamps], [6] * 6 + [1])

    def test_frame_batch_nsight_indexes_all_source_frames(self):
        """Verify frame batch nsight indexes all source frames."""
        capture = _FakeNsightCapture()
        self.run_batches(
            camera_ids=("cam0",),
            camera_batch_size=1,
            frame_batch_size=6,
            frame_index="all",
            frame_step=1,
            frame_counts={"cam0": 6},
            nsight_capture=capture,
            report=False,
            save_modes=("none",),
        )
        self.assertEqual(capture.records[0]["frame_indices"], list(range(6)))
        self.assertTrue(capture.records[0]["complete"])

    def test_every_warmup_and_iteration_prepares_current_batch_inside_render_timing(self):
        """Verify every warmup and iteration prepares current batch inside render timing."""
        result = self.run_batches(
            camera_ids=("cam2", "cam0"),
            frame_index="1-3",
            frame_step=2,
            warmup_frames=2,
            iterations=3,
        )
        self.assertEqual(len(result.calls), 8)
        self.assertEqual(len(result.preparation_calls), 8)
        self.assertEqual(len({id(inputs) for inputs in result.prepared_per_render}), 8)
        for (groups, prepared), (requests, _) in zip(result.preparation_calls, result.calls, strict=True):
            self.assertEqual(len(groups), 1)
            self.assertEqual([request.unique_sensor_idx for request in groups[0]], [2, 0])
            self.assertEqual(groups[0], requests)
            self.assertEqual(prepared[0].requests, tuple(requests))
        report = json.loads((result.output / "camera_batch_metrics.json").read_text())
        self.assertEqual(
            report["preparation"],
            {"scope": "render_call", "included_in_render_timing": True, "static_camera_calibration": "precomputed"},
        )
        self.assertEqual(report["input_preparation"], "static_camera_cache_per_call_frame_data")
        self.assertEqual(len(report["batches"]), 6, "Warmups must not enter the metrics")
        self.assertEqual(report["totals"], {"render_cuda_ms": sum(row["cuda_ms"] for row in report["batches"])})
        self.assertNotIn("prepare_plus_render_cuda_ms", report["totals"], "Do not double-count preparation")

    def test_single_camera_groups_prepare_inside_batch_calls(self):
        """Verify one-view batches prepare current-frame inputs inside each measured call."""
        result = self.run_batches(camera_ids=("cam0",), warmup_frames=1, iterations=2)
        self.assertEqual(len(result.preparation_calls), len(result.calls))
        self.assertTrue(all(len(value.requests) == 1 for value in result.prepared_per_render))
        report = json.loads((result.output / "camera_batch_metrics.json").read_text())
        self.assertTrue(report["preparation"]["included_in_render_timing"])

    def test_selected_cameras_batch_per_frame_and_keep_training_ids(self):
        """Verify selected cameras batch per frame and keep training ids."""
        result = self.run_batches()
        self.assertEqual(
            [[request.unique_sensor_idx for request in requests] for requests, _ in result.calls],
            [[2, 0], [1], [2, 0], [1]],
        )
        for requests, _ in result.calls:
            for request in requests:
                frame = request.frame_start_us // 100
                self.assertEqual(request.unique_frame_idx, request.unique_sensor_idx * 100 + frame)
                expected = None if request.unique_frame_idx == 103 else request.unique_frame_idx + 500
                self.assertEqual(request.training_frame_idx, expected)
                self.assertEqual(request.frame_start_us, frame * 100 + request.unique_sensor_idx * 10)
                self.assertEqual(request.frame_end_us, request.frame_start_us + 5)
        for camera in ("cam2", "cam0", "cam1"):
            directory = result.output / "color" / camera
            self.assertEqual(sorted(path.name for path in directory.glob("*.png")), ["000000.png", "000001.png"])
            timestamps = json.loads((directory / "timestamps.json").read_text())
            self.assertEqual([item["source_frame_idx"] for item in timestamps], [1, 3])
            self.assertTrue(all(item["timing_scope"] == "camera_batch_call" for item in timestamps))
        self.assertEqual(len(_render_metric_calls(result.metrics)), 4)
        self.assertEqual(result.downloads.call_count, 4)
        self.assertEqual([len(call.args[1]) for call in result.downloads.call_args_list], [2, 1, 2, 1])
        report = json.loads((result.output / "camera_batch_metrics.json").read_text())
        self.assertEqual([item["raster_batch_sizes"] for item in report["batches"]], [[2], [1], [2], [1]])

    def test_warmup_and_iterations_count_batches_once(self):
        """Verify warmup and iterations count batches once."""
        result = self.run_batches(warmup_frames=2, iterations=2)
        self.assertEqual(len(result.calls), 12)
        self.assertEqual(sum(not measured for _, measured in result.calls), 4)
        self.assertEqual(len(_render_metric_calls(result.metrics)), 8)
        invocation_calls = [
            call.kwargs for call in result.metrics.record_frame.call_args_list if "frame_wall_ms" in call.kwargs
        ]
        self.assertEqual(len(invocation_calls), 8)
        self.assertEqual([call["iteration"] for call in invocation_calls], [1, 2] * 4)
        self.assertTrue(all(call["frame_wall_ms"] > 0 for call in invocation_calls))
        render_calls = [call.kwargs for call in _render_metric_calls(result.metrics)]
        self.assertEqual(
            [(call["sensor_id"], call["frame"], call["iteration"]) for call in invocation_calls],
            [(call["sensor_id"], call["frame"], call["iteration"]) for call in render_calls],
        )
        self.assertEqual(
            [call.kwargs["sensor_id"] for call in _render_metric_calls(result.metrics)],
            ["camera-batch-000"] * 2 + ["camera-batch-001"] * 2 + ["camera-batch-000"] * 2 + ["camera-batch-001"] * 2,
        )

    def test_batch_report_sizes_match_metric_metadata(self):
        """Report both requested axis sizes consistently, including single-view calls and incomplete groups."""
        for camera_size, frame_size, axis in ((4, 1, "camera"), (1, 6, "frame"), (1, 1, "camera")):
            with self.subTest(camera_size=camera_size, frame_size=frame_size):
                result = self.run_batches(
                    camera_batch_size=camera_size,
                    frame_batch_size=frame_size,
                    frame_index="0-2",
                    frame_step=1,
                    save_modes=("none",),
                )
                report = json.loads((result.output / f"{axis}_batch_metrics.json").read_text())
                expected = dict(batch_axis=axis, camera_batch_size=camera_size, frame_batch_size=frame_size)
                metadata = result.metrics.set_metric_metadata.call_args_list
                self.assertEqual({call.args[0] for call in metadata}, {"render_time_ms", "cuda_ms", "frame_wall_ms"})
                for key, value in expected.items():
                    self.assertIn(key, report)
                    self.assertEqual(report[key], value)
                    for call in metadata:
                        self.assertEqual(call.kwargs[key], report[key])

    def test_frame_batch_metrics_match_repetitions_and_partial_batch_identity(self):
        """Keep all three metrics aligned for full and partial frame batches without per-view duplication."""
        result = self.run_batches(
            camera_ids=("cam0",),
            camera_batch_size=1,
            frame_batch_size=2,
            frame_index="all",
            frame_step=1,
            frame_counts={"cam0": 3},
            iterations=3,
            warmup_frames=2,
            save_modes=("none",),
        )
        render_calls = [call.kwargs for call in _render_metric_calls(result.metrics)]
        pipeline_calls = [
            call.kwargs for call in result.metrics.record_frame.call_args_list if "frame_wall_ms" in call.kwargs
        ]
        expected = [("frame-batch-000", 0, iteration) for iteration in (1, 2, 3)] + [
            ("frame-batch-001", 2, iteration) for iteration in (1, 2, 3)
        ]
        for samples in (render_calls, pipeline_calls):
            self.assertEqual(
                [(sample["sensor_id"], sample["frame"], sample["iteration"]) for sample in samples], expected
            )
        self.assertTrue(all(sample["frame_wall_ms"] > 0 for sample in pipeline_calls))
        self.assertFalse((result.output / "frame_pipeline_metrics.json").exists())
        report = json.loads((result.output / "frame_batch_metrics.json").read_text())
        self.assertEqual([row["frame_indices"] for row in report["batches"]], [[0, 1]] * 3 + [[2]] * 3)

    def test_batch_pipeline_excludes_reporting_but_keeps_output_consumption(self):
        """Exclude collector/reporting costs while measuring image handling and result release for every repetition."""
        module = importlib.import_module("nurec.utils.io.export.render_camera_batch")
        recorder = module.FramePipelineRecorder
        render = module.BatchRunner.render
        export = module.ImageExporter.export
        record = module.BatchMetricsRecorder.record
        for camera_size, frame_size in ((1, 1), (2, 1), (1, 2)):
            for save_outputs in (False, True):
                with self.subTest(camera_size=camera_size, frame_size=frame_size, save_outputs=save_outputs):
                    clock = SimpleNamespace(now=0, measuring=False)
                    events = []

                    @contextmanager
                    def ranges(name):
                        """Track the real recorder's measured NVTX segments without involving CUDA."""
                        measured = "frame_pipeline_measured(" in name
                        if measured:
                            clock.measuring = True
                        try:
                            yield
                        finally:
                            if measured:
                                clock.measuring = False

                    def collect(**sample):
                        """Charge metric insertion separately from the workload, for both metric families."""
                        events.append(("collect", clock.measuring))
                        clock.now += 300_000_000

                    def make_recorder(**kwargs):
                        """Use the production recorder with a deterministic nanosecond clock."""
                        kwargs["collector"].record_frame.side_effect = collect
                        return recorder(**{**kwargs, "clock": lambda: clock.now, "range_factory": ranges})

                    def release():
                        """Charge output cleanup when the actual render result loses its last reference."""
                        events.append(("release", clock.measuring))
                        clock.now += 7_000_000

                    def timed_render(runner, *args, **kwargs):
                        """Retain real coordinator rendering and charge only three simulated milliseconds."""
                        events.append(("render", clock.measuring))
                        clock.now += 3_000_000
                        result = render(runner, *args, **kwargs)
                        weakref.finalize(result, release)
                        return result

                    def timed_export(exporter, *args):
                        """Keep real image handling in the pipeline and charge its five milliseconds."""
                        events.append(("export", clock.measuring))
                        clock.now += 5_000_000
                        return export(exporter, *args)

                    def timed_record(metrics, *args):
                        """Charge report-row construction/logging in addition to the collector's own cost."""
                        events.append(("report", clock.measuring))
                        clock.now += 200_000_000
                        return record(metrics, *args)

                    with (
                        patch.object(module, "FramePipelineRecorder", side_effect=make_recorder),
                        patch.object(module.BatchRunner, "render", timed_render),
                        patch.object(module.ImageExporter, "export", timed_export),
                        patch.object(module.BatchMetricsRecorder, "record", timed_record),
                    ):
                        result = self.run_batches(
                            camera_ids=("cam0", "cam1", "cam2") if camera_size > 1 else ("cam0",),
                            camera_batch_size=camera_size,
                            frame_batch_size=frame_size,
                            frame_index="0-2",
                            frame_step=1,
                            iterations=2,
                            save_modes=() if save_outputs else ("none",),
                        )
                    samples = [
                        call.kwargs
                        for call in result.metrics.record_frame.call_args_list
                        if "frame_wall_ms" in call.kwargs
                    ]
                    expected_ms = 15 if save_outputs else 10
                    self.assertEqual([sample["frame_wall_ms"] for sample in samples], [expected_ms] * len(result.calls))
                    self.assertEqual(sum(name == "release" for name, _ in events), len(result.calls))
                    self.assertEqual(
                        sum(name == "export" for name, _ in events), len(result.calls) if save_outputs else 0
                    )
                    for name, measured in events:
                        self.assertEqual(measured, name in ("render", "export", "release"), name)
                    self.assertEqual([sample["iteration"] for sample in samples], [1, 2] * (len(result.calls) // 2))

    def test_no_report_no_save_performs_no_transfers_or_output_writes(self):
        """Verify no report no save performs no transfers or output writes."""
        result = self.run_batches(report=False, save_modes=("none",), warmup_frames=1)
        self.assertEqual(len(result.calls), 6)
        self.assertTrue(all(not measured for _, measured in result.calls))
        self.assertEqual(list(result.output.iterdir()), [])

    def test_retained_extrema_own_pixels_after_next_batch(self):
        """Verify retained extrema own pixels after next batch."""
        result = self.run_batches(
            camera_ids=("cam0", "cam1"),
            frame_index="0-1",
            frame_step=1,
            iterations=2,
            save_modes=("min", "max"),
            durations=(4, 1, 3, 2),
        )
        for camera in ("cam0", "cam1"):
            extra = result.output / "color-extra" / camera
            timestamps = json.loads((extra / "timestamps.json").read_text())
            self.assertEqual([item["iteration"] for item in timestamps], [2, 1])
            self.assertEqual([item["cuda_ms"] for item in timestamps], [1, 4])
            for item, expected in zip(timestamps, (31, 15), strict=True):
                with Image.open(extra / item["file_name"]) as image:
                    np.testing.assert_array_equal(np.asarray(image), np.full((2, 4, 3), expected, dtype=np.uint8))
            primary = json.loads((result.output / "color" / camera / "timestamps.json").read_text())
            self.assertEqual([item["source_frame_idx"] for item in primary], [0, 1])

    def test_unequal_camera_lengths_keep_available_frames(self):
        """Verify unequal camera lengths keep available frames."""
        result = self.run_batches(frame_index="all", frame_step=1, frame_counts={"cam0": 2})
        self.assertEqual(
            [[request.unique_sensor_idx for request in requests] for requests, _ in result.calls],
            [[2, 0], [1], [2, 0], [1], [2, 1], [2, 1]],
        )
        timestamps = json.loads((result.output / "color" / "cam0" / "timestamps.json").read_text())
        self.assertEqual([item["source_frame_idx"] for item in timestamps], [0, 1])

    def test_invalid_batch_output_count_fails_before_saving(self):
        """Verify invalid batch output count fails before saving."""
        with self.assertRaisesRegex(ValueError, "Batch returned 1 frames for 2 cameras"):
            self.run_batches(short_output=True)

    def test_nsight_batch_frames_cover_warmups_iterations_and_singleton_tails(self):
        """Verify nsight batch frames cover warmups iterations and singleton tails."""
        capture = _FakeNsightCapture()
        result = self.run_batches(nsight_capture=capture, warmup_frames=2, iterations=3)
        self.assertEqual(
            [(record["batch_id"], record["camera_ids"], record["frame"]) for record in capture.records],
            [
                ("camera-batch-000", ["cam2", "cam0"], 1),
                ("camera-batch-001", ["cam1"], 1),
                ("camera-batch-000", ["cam2", "cam0"], 3),
                ("camera-batch-001", ["cam1"], 3),
            ],
        )
        self.assertEqual(
            [record["renders"] for record in capture.records],
            [[False, False, True, True, True]] * 2 + [[True, True, True]] * 2,
        )
        self.assertTrue(all(record["complete"] for record in capture.records))
        self.assertIsNone(capture.active)
        self.assertEqual(len(result.calls), 16)

    def test_nsight_records_without_report_or_saved_outputs(self):
        """Verify nsight records without report or saved outputs."""
        capture = _FakeNsightCapture()
        result = self.run_batches(
            nsight_capture=capture,
            warmup_frames=1,
            iterations=2,
            report=False,
            save_modes=("none",),
        )
        self.assertEqual(len(capture.records), 4)
        self.assertEqual([len(record["renders"]) for record in capture.records], [3, 3, 2, 2])
        self.assertTrue(all(record["complete"] for record in capture.records))
        self.assertTrue(all(not measured for _, measured in result.calls))
        self.assertEqual(list(result.output.iterdir()), [])
        result.downloads.assert_not_called()

    def test_nsight_failed_warmup_or_measured_batch_is_incomplete(self):
        """Verify nsight failed warmup or measured batch is incomplete."""
        for fail_call, warmup in ((1, 1), (2, 1), (1, 0)):
            with self.subTest(fail_call=fail_call, warmup=warmup):
                capture = _FakeNsightCapture()
                with self.assertRaisesRegex(RuntimeError, "injected render failure"):
                    self.run_batches(nsight_capture=capture, warmup_frames=warmup, iterations=2, fail_call=fail_call)
                self.assertEqual(len(capture.records), 1)
                self.assertFalse(capture.records[0]["complete"])
                self.assertEqual(len(capture.records[0]["renders"]), fail_call)
                self.assertIsNone(capture.active)

    def test_nsight_validation_failure_is_incomplete(self):
        """Verify nsight validation failure is incomplete."""
        capture = _FakeNsightCapture()
        with self.assertRaisesRegex(ValueError, "Batch returned 1 frames for 2 cameras"):
            self.run_batches(nsight_capture=capture, short_output=True)
        self.assertEqual(len(capture.records), 1)
        self.assertFalse(capture.records[0]["complete"])
        self.assertIsNone(capture.active)

    def test_cli_nsight_child_dispatches_batch_inside_shared_capture(self):
        """Verify cli nsight child dispatches batch inside shared capture."""
        from nurec.utils.io.export.render_test import TestRenderBenchmarkCli

        fixture = TestRenderBenchmarkCli()
        self.addCleanup(fixture.doCleanups)
        module = importlib.import_module("nurec.utils.io.export.render")

        def run_batch(*args, **kwargs):
            """Capture the CLI batch dispatch inside its Nsight context."""
            capture = kwargs["execution"].nsight_capture
            capture.camera_batches.return_value.__enter__.assert_called_once()
            capture.camera_batches.return_value.__exit__.assert_not_called()

        with patch.object(module, "render_camera_batch_frames", side_effect=run_batch) as batch:
            run, capture_dir = fixture.run_nsight_child(
                ["--camera-batch-size", "2", "--frame-index", "1", "--iterations", "3"],
                cameras=("cam0", "cam1"),
                use_default_training_views=True,
            )
        self.assertEqual(run.result.exit_code, 0, f"{run.result.output} {run.result.exception!r}")
        batch.assert_called_once()
        self.assertIs(batch.call_args.args[0], run.renderable)
        self.assertIs(batch.call_args.kwargs["execution"].nsight_capture, run.nsight_capture)
        self.assertEqual(batch.call_args.kwargs["selection"].camera_ids, ["cam0", "cam1"])
        self.assertIs(batch.call_args.kwargs["selection"].axis, BatchAxis.CAMERA)
        self.assertEqual(batch.call_args.kwargs["selection"].batch_size, 2)
        self.assertEqual(batch.call_args.kwargs["selection"].frame_index, "1")
        self.assertEqual(batch.call_args.kwargs["execution"].iterations, 3)
        run.nsight_capture.camera_batches.assert_called_once_with(capture_dir=capture_dir / "nsight" / "camera-batches")
        run.nsight_capture.camera_batches.return_value.__exit__.assert_called_once()
        run.nsight_helper.assert_not_called()
        self.assertEqual(run.calls, [])

    def test_cli_dispatches_batch_with_existing_calibration_and_training_mapping(self):
        """Verify cli dispatches batch with existing calibration and training mapping."""
        from nurec.utils.io.export.render_test import TestRenderBenchmarkCli

        fixture = TestRenderBenchmarkCli()
        self.addCleanup(fixture.doCleanups)
        module = importlib.import_module("nurec.utils.io.export.render")
        with patch.object(module, "render_camera_batch_frames") as batch:
            run = fixture.run_render(
                options=("--camera-batch-size", "2", "--frame-index", "1", "--iterations", "3"),
                cameras=("cam0", "cam1"),
                use_default_training_views=True,
            )
        self.assertEqual(run.result.exit_code, 0, str(run.result.exception))
        self.assertEqual(run.calls, [])
        batch.assert_called_once()
        self.assertIs(batch.call_args.args[0], run.renderable)
        kwargs = batch.call_args.kwargs
        self.assertEqual(kwargs["selection"].camera_ids, ["cam0", "cam1"])
        self.assertIs(kwargs["selection"].axis, BatchAxis.CAMERA)
        self.assertEqual(kwargs["selection"].batch_size, 2)
        self.assertEqual(kwargs["selection"].frame_index, "1")
        self.assertEqual(kwargs["execution"].iterations, 3)
        self.assertTrue(kwargs["request_options"].replicate_training_views)
        np.testing.assert_array_equal(kwargs["request_options"].training_frame_mapping, np.arange(4))
        run.sensor_provider_factory.assert_called_once()
        run.camera_provider_factory.assert_not_called()
        run.metrics.write_metrics_to_yaml.assert_called_once()

    def test_cli_dispatches_frame_batch_and_retains_metrics(self):
        """Verify cli dispatches frame batch and retains metrics."""
        from nurec.utils.io.export.render_test import TestRenderBenchmarkCli

        fixture = TestRenderBenchmarkCli()
        self.addCleanup(fixture.doCleanups)
        module = importlib.import_module("nurec.utils.io.export.render")
        with patch.object(module, "render_camera_batch_frames") as batch:
            run = fixture.run_render(
                options=("--frame-batch-size", "6"),
                cameras=("cam0", "cam1"),
                use_default_training_views=True,
            )
        self.assertEqual(run.result.exit_code, 0, str(run.result.exception))
        self.assertEqual(run.calls, [])
        self.assertIs(batch.call_args.kwargs["selection"].axis, BatchAxis.FRAME)
        self.assertEqual(batch.call_args.kwargs["selection"].batch_size, 6)
        run.metrics.write_metrics_to_yaml.assert_called_once()

    def test_explicit_batch_size_one_uses_batch_path_and_omitted_options_use_scalar(self):
        """Select the real batch API explicitly, including size one; preserve the default scalar route."""
        from nurec.utils.io.export.render_test import TestRenderBenchmarkCli

        fixture = TestRenderBenchmarkCli()
        self.addCleanup(fixture.doCleanups)
        module = importlib.import_module("nurec.utils.io.export.render")
        for option, axis in (("--camera-batch-size", BatchAxis.CAMERA), ("--frame-batch-size", BatchAxis.FRAME)):
            with self.subTest(option=option), patch.object(module, "render_camera_batch_frames") as batch:
                run = fixture.run_render(options=(option, "1"), cameras=("cam0", "cam1"))
                self.assertEqual(run.result.exit_code, 0, str(run.result.exception))
                self.assertEqual(run.calls, [])
                batch.assert_called_once()
                self.assertIs(batch.call_args.kwargs["selection"].axis, axis)
                self.assertEqual(batch.call_args.kwargs["selection"].batch_size, 1)
        with patch.object(module, "render_camera_batch_frames") as batch:
            run = fixture.run_render(cameras=("cam0", "cam1"))
            self.assertEqual(run.result.exit_code, 0, str(run.result.exception))
            self.assertEqual(len(run.calls), 4)
            batch.assert_not_called()

    def test_cli_rejects_incompatible_options_before_loading(self):
        """Verify cli rejects incompatible options before loading."""
        command = importlib.import_module("nurec.utils.io.export.render").render
        for options, message in (
            (["--frame-batch-size", "0"], "not in the range"),
            (["--frame-batch-size", "6", "--camera-batch-size", "2"], "cannot both"),
            (["--frame-batch-size", "6", "--lidar"], "invalid with --lidar"),
            (["--frame-batch-size", "6", "--list-tracks", "all"], "not applicable"),
            (["--camera-batch-size", "0"], "not in the range"),
            (["--camera-batch-size", "2", "--lidar"], "invalid with --lidar"),
        ):
            with self.subTest(options=options):
                result = CliRunner().invoke(
                    command, ["--artifact-path", "unused.usdz", "--output-dir", "unused-output", *options]
                )
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn(message, result.output)


class TestBatchIndices(unittest.TestCase):
    def test_single_view_batches_preserve_camera_order_and_independent_frame_ranges(self):
        """Preserve requested camera order and each camera's selected frames, strides and group identity."""
        from nurec.utils.io.export.render_batch_plan import plan_camera_batches

        states = [
            CameraBatchState("cam2", MagicMock(), (4, 4), (4, 4), range(1, 7, 2)),
            CameraBatchState("cam0", MagicMock(), (4, 4), (4, 4), range(0, 4, 2)),
            CameraBatchState("cam1", MagicMock(), (4, 4), (4, 4), range(0)),
        ]
        batches = plan_camera_batches(states, 1)

        self.assertEqual(
            [(batch.camera_ids, batch.frame_indices) for batch in batches],
            [(("cam2",), (1,)), (("cam2",), (3,)), (("cam2",), (5,)), (("cam0",), (0,)), (("cam0",), (2,))],
        )
        self.assertEqual([batch.batch_idx for batch in batches], [0, 0, 0, 1, 1])
        self.assertTrue(all(batch.axis is BatchAxis.CAMERA for batch in batches))

    def test_member_group_indices_repeat_across_frames_and_distinguish_tails(self):
        """Verify member group indices repeat across frames and distinguish tails."""
        from nurec.utils.io.export.render_batch_output import build_batch_export_names
        from nurec.utils.io.export.render_batch_plan import plan_camera_batches, plan_frame_batches

        states = [CameraBatchState(f"cam{idx}", MagicMock(), (4, 4), (4, 4), range(5)) for idx in range(3)]
        cases = (
            (plan_camera_batches, BatchAxis.CAMERA, [0, 1] * 5),
            (plan_frame_batches, BatchAxis.FRAME, [0, 0, 1, 2, 2, 3, 4, 4, 5]),
        )
        for planner, axis, expected in cases:
            with self.subTest(axis=axis):
                batches = planner(states, 2)
                self.assertEqual([batch.batch_idx for batch in batches], expected)
                self.assertTrue(all(batch.axis is axis for batch in batches))
                names = build_batch_export_names(batches)
                self.assertEqual(len(names), len(set(expected)))
                self.assertEqual(names[0], f"{axis.name.lower()}-batch-000")
                self.assertFalse(hasattr(batches[0], "batch_id"))


if __name__ == "__main__":
    unittest.main()
