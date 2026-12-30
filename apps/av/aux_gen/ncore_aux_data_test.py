# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ncore_aux_data module."""

import itertools
import multiprocessing
import pickle
import platform
import queue
import signal
import subprocess
import sys
import threading

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO
from unittest.mock import MagicMock, call, patch

import mmseg.apis  # type: ignore[import-not-found]
import numpy as np
import pytest
import torch

from click.testing import CliRunner
from mmseg.trt.mask2former_inferencer import Mask2formerInferencer  # type: ignore[import-not-found]
from PIL import Image as PILImage
from python.runfiles import runfiles
from scipy.ndimage import binary_dilation, median_filter

from apps.av.aux_gen.device_frame import (
    CameraImageConditionRequests,
    DeviceFrameContext,
    DeviceFrameOutputSpec,
    DeviceFramePipeline,
    DeviceFrameProcessor,
    DeviceFrameProcessorMetadata,
    SharedImageConditions,
    process_device_frame_from_host,
    processor_directory,
)
from apps.av.aux_gen.device_frame_service import (
    DeviceFrameResult,
    DeviceFrameServiceReady,
    DeviceFrameSharedArray,
    DeviceFrameSharedBuffers,
    DeviceFrameStopSignal,
    SharedDeviceFrameClient,
)
from apps.av.aux_gen.estimators import (
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    Mask2FormerSegmentationEstimator,
    PromptlessSAM2EgoMaskEstimator,
    find_network_file_path,
    get_physical_compute_capability,
    temporary_torch_load_override,
)
from apps.av.aux_gen.mask2former.entropy import _native, mask2former_postprocess
from apps.av.aux_gen.ncore_aux_data import (
    _HOST_WORKER_CANCEL_POLL_SECONDS,
    _HOST_WORKER_UNRELEASED_STOP_WAIT_SECONDS,
    _PROCESS_CLEANUP_GRACE_SECONDS,
    AsyncShardWriter,
    AuxDataWriter,
    DepthGenerationRequest,
    LoaderWorkerPayload,
    OpenedSequence,
    SensorRanges,
    _merge_mask2former_outputs,
    _run_ego_mask_for_camera,
    _run_segmentation_camera_frames,
    _run_serial_mask2former_segmentation,
    _run_shared_segmentation,
    _segmentation_host_worker,
    _segmentation_host_worker_when_ready,
    _SegmentationHostWorkerConfig,
    _SegmentationHostWorkerReady,
    _select_ego_mask_sample_indices,
    _stop_processes_if_alive,
    _wait_for_segmentation_services,
    build_ncore_aux_data_cli,
    cli,
    run_egomask_estimation,
)
from apps.av.aux_gen.segmentation_device_pipeline import (
    CAMERA_MASK_INPUT,
    MASK2FORMER_PROCESSOR,
    SAM2_MASK_OUTPUT,
    SAM2_PROCESSOR,
    SEMANTIC_LABELS_OUTPUT,
    SEMANTIC_LOGITS_OUTPUT,
    SEMANTIC_UNCERTAINTY_OUTPUT,
    SegmentationDeviceFramePipelineFactory,
    _initialize_mask2former,
    _mask2former_output_specs,
    _publish_semantic_classes,
    _sam2_output_specs,
)
from apps.av.aux_gen.segmentation_presentation import (
    is_dark_image,
    labels_to_paletted_image,
    save_mask2former_visualization,
)
from apps.av.aux_gen.segmentation_test_support import assert_segmentation_archives_match
from apps.av.aux_gen.shared_segmentation import (
    AuxiliaryFrameSelection,
    AuxiliaryOutputIdentity,
    AuxiliarySegmentationOutputs,
    SegmentationFrameOutput,
    SharedSegmentationFrameProcessor,
    save_auxiliary_mask,
)
from apps.av.aux_gen.trt_engine_selection import TRT_PACKS, select_trt_pack
from nurec.libs.trt_engine_pack import PackedEngine
from nurec.utils.ncore_utils import AuxShardDataLoader
from nurec.utils.pixel_mask_rle import PixelMaskFormat, read_pixel_mask_rle, rle_to_mask_image


RUNFILES = runfiles.Create()
SEQUENCE = "clipgt-9048443e-c482-4228-8326-5b3dff3be711"
_CAPACITY_WAIT_TIMEOUT_SECONDS = 10.0


def _processor_metadata(
    storage: dict[str, Any],
    backend: dict[str, Any] | None = None,
) -> DeviceFrameProcessorMetadata:
    return DeviceFrameProcessorMetadata(storage=storage, backend={} if backend is None else backend)


def test_imports():
    """Verify ncore_aux_data module and its external dependencies can be imported."""
    import apps.av.aux_gen.ncore_aux_data  # noqa: F401

    assert apps.av.aux_gen.ncore_aux_data.cli is not None


@pytest.mark.parametrize(
    "checkpoint",
    [
        "mask2former_dinov2_nv_private12k_backboneTTA_76000.pth",
        "sam2_hiera_l_avfinetuned_v1.pt",
        TRT_PACKS[platform.machine()],
    ],
)
def test_pretrained_checkpoint_resolves_from_http_file_runfiles(checkpoint: str) -> None:
    path = find_network_file_path(checkpoint)
    assert path.is_file()
    if checkpoint.endswith(".pth"):
        metadata = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["meta"]["dataset_meta"]
        assert len(metadata["classes"]) == 20
        assert np.asarray(metadata["palette"]).shape == (20, 3)


@pytest.mark.parametrize("backend", [None, "native", "fa3", "invalid"])
def test_built_cli_forwards_configured_depth_generation(backend) -> None:
    depth_generation = DepthGenerationRequest(
        create_estimator=MagicMock(),
        store_as_png=False,
        description="test depth estimation",
    )
    configure_depth_generation = MagicMock(return_value=depth_generation)
    command = build_ncore_aux_data_cli(configure_depth_generation)

    with patch("apps.av.aux_gen.ncore_aux_data.ncore_aux_data") as run_aux_data:
        result = CliRunner().invoke(
            command,
            [
                "--output-dir=/tmp/ncore_aux_data_test",
                "--segmentation-backend=none",
                "--no-ego-mask",
                "--no-lidar-seg-camvis",
                *(["--trt-attention-backend", backend] if backend else []),
            ],
        )

    if backend == "invalid":
        assert result.exit_code == 2 and "Invalid value for '--trt-attention-backend'" in result.output
        configure_depth_generation.assert_not_called()
        run_aux_data.assert_not_called()
        return
    assert result.exit_code == 0, result.output
    assert run_aux_data.call_args.args[0].trt_attention_backend == (backend or "auto")
    configure_depth_generation.assert_called_once()
    assert run_aux_data.call_args.args[2] is depth_generation
    assert run_aux_data.call_args.args[3] == {}


@pytest.mark.parametrize(
    "shared_backend, store, parallel",
    [
        (None, "itar", False),
        (None, "directory", False),
        ("none", "itar", False),
        ("mask2former", "itar", False),
        ("none", "itar", True),
        (None, "itar", True),
    ],
)
@patch("apps.av.aux_gen.ncore_aux_data._run_shared_segmentation", return_value=None)
@patch("apps.av.aux_gen.ncore_aux_data.AuxDataWriter", wraps=AuxDataWriter)
def test_cli_runs_body_once_over_whole_v4_sequence(
    writer_factory: MagicMock,
    shared_runner: MagicMock,
    tmp_path: Path,
    shared_backend: str | None,
    store: str,
    parallel: bool,
) -> None:
    calls = MagicMock()
    body = calls.body
    body.prepare_input.return_value.run.side_effect = lambda writer: writer.store_body_meta("gemx", "motion.ckpt")
    conditions = None if shared_backend is None else MagicMock()
    body.prepare_input.return_value.shared_image_conditions.return_value = conditions
    calls.attach_mock(writer_factory, "writer")
    command = build_ncore_aux_data_cli(configure_body_generation=lambda options: body)
    manifest_path = Path(RUNFILES.Rlocation(f"test_data_ncore_v4/{SEQUENCE}.json"))
    result = CliRunner().invoke(
        command,
        [
            f"--dataset-path={manifest_path}",
            "--camera-id=camera_front_wide_120fov",
            f"--output-dir={tmp_path}",
            f"--zarr-store-type={store}",
            f"--segmentation-backend={shared_backend or 'none'}",
            "--no-lidar-seg-camvis",
            "--no-ego-mask",
            *(["--parallel-mode"] if parallel else []),
        ],
    )
    assert result.exit_code == 0, result.output
    assert shared_runner.call_count == (shared_backend is not None)
    if shared_backend is not None:
        assert shared_runner.call_args.kwargs["image_conditions"] is conditions
    body.preflight.assert_called_once_with()
    body.prepare_input.assert_called_once()
    assert body.prepare_input.call_args.kwargs["shared_device_frames"] == (store == "itar")
    loader, ranges = body.prepare_input.call_args.args
    body.prepare_input.return_value.run.assert_called_once()
    (writer,) = body.prepare_input.return_value.run.call_args.args
    assert [c[0] for c in calls.mock_calls[:4]] == [
        "body.preflight",
        "body.prepare_input",
        "body.prepare_input().shared_image_conditions",
        "writer",
    ]
    assert loader.sequence_id == SEQUENCE
    assert list(ranges.camera_frame_ranges) == ["camera_front_wide_120fov"]
    assert len(ranges.camera_frame_ranges["camera_front_wide_120fov"]) > 1
    assert isinstance(writer, AuxDataWriter)
    aux = AuxShardDataLoader(SEQUENCE, list(tmp_path.glob("*.aux.body.zarr*")))
    assert aux.has_body() and aux.get_body_tracks() == {}


def test_cli_processes_v4_manifest(tmp_path: Path) -> None:
    manifest_path = Path(RUNFILES.Rlocation(f"test_data_ncore_v4/{SEQUENCE}.json"))
    result = CliRunner().invoke(
        cli,
        [
            f"--dataset-path={manifest_path}",
            "--camera-id=camera_front_wide_120fov",
            f"--output-dir={tmp_path}",
            "--segmentation-backend=none",
            "--no-lidar-seg-camvis",
            "--no-ego-mask",
            "--store-meta",
            "offset",
            "--sequence-duration-sec=0.4",
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert any(tmp_path.iterdir())


def test_cli_requires_exactly_one_sequence_input(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        [
            f"--output-dir={tmp_path}",
            "--segmentation-backend=none",
            "offset",
        ],
    )

    assert result.exit_code == 2
    assert "Exactly one sequence input must be provided" in result.output


def test_ncore_aux_data_import_does_not_load_estimators() -> None:
    """Keep spawned host workers independent of GPU estimator imports."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import apps.av.aux_gen.ncore_aux_data; assert 'apps.av.aux_gen.estimators' not in sys.modules"
            ),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("mode_args", "expected"),
    [
        ([], "serial"),
        (["--serial-mode"], "serial"),
        (["--no-parallel-mode"], "serial"),
        (["--parallel-mode"], "parallel"),
    ],
)
def test_execution_mode_cli(mode_args: list[str], expected: str) -> None:
    with patch("apps.av.aux_gen.ncore_aux_data.ncore_aux_data") as run_aux_data:
        result = CliRunner().invoke(
            cli,
            ["--output-dir=/tmp/ncore_aux_data_test", *mode_args, "offset"],
        )

    assert result.exit_code == 0, result.output
    assert run_aux_data.call_args.args[0].execution_mode == expected


def test_execution_modes_are_mutually_exclusive() -> None:
    result = CliRunner().invoke(
        cli,
        ["--output-dir=/tmp/ncore_aux_data_test", "--serial-mode", "--parallel-mode", "offset"],
    )

    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_workers_per_gpu_cli() -> None:
    with patch("apps.av.aux_gen.ncore_aux_data.ncore_aux_data") as run_aux_data:
        result = CliRunner().invoke(
            cli,
            [
                "--output-dir=/tmp/ncore_aux_data_test",
                "--parallel-mode",
                "--workers-per-gpu=3",
                "offset",
            ],
        )

    assert result.exit_code == 0, result.output
    assert run_aux_data.call_args.args[0].workers_per_gpu == 3


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            ["--parallel-mode", "--segmentation-backend=none"],
            "--parallel-mode requires --segmentation-backend=mask2former",
        ),
        (
            ["--serial-mode", "--workers-per-gpu=2"],
            "--workers-per-gpu requires --parallel-mode",
        ),
        (
            ["--parallel-mode", "--zarr-store-type=directory"],
            "--parallel-mode requires --zarr-store-type=itar",
        ),
    ],
)
def test_execution_mode_rejects_options_that_would_be_ignored(options: list[str], message: str) -> None:
    result = CliRunner().invoke(
        cli,
        ["--output-dir=/tmp/ncore_aux_data_test", *options, "offset"],
    )

    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize(
    "bounds,expected",
    [
        ((20, 40), ((2, 3), (1, 2), (1, 2))),
        ((30, 30), ((2,), (), ())),
        ((99, 100), ((), (), ())),
        ((-10, -1), ((), (), ())),
        (None, ((2, 3), (0, 1, 2, 3), (0, 1, 2))),
    ],
)
def test_timestamp_range_intersects_sensor_ranges(bounds, expected):
    loader = MagicMock()
    loader.get_camera_sensor.side_effect = lambda camera: SimpleNamespace(
        get_frames_timestamps_us=lambda: [10, 20, 30, 40] if camera == "front" else [11, 21, 31, 41]
    )
    loader.get_lidar_sensor.return_value.get_frames_timestamps_us.return_value = [0, 20, 40]
    ranges = SensorRanges(
        camera_frame_ranges={"front": range(2, 4), "rear": range(4)}, lidar_frame_ranges={"lidar": range(3)}
    )
    selected = ranges.restrict_to_timestamps(loader, bounds)
    assert (
        tuple(
            tuple(frames) for frames in (*selected.camera_frame_ranges.values(), *selected.lidar_frame_ranges.values())
        )
        == expected
    )
    assert ranges.camera_frame_ranges == {"front": range(2, 4), "rear": range(4)}


def test_timestamp_range_cli():
    with patch("apps.av.aux_gen.ncore_aux_data.ncore_aux_data") as run:
        result = CliRunner().invoke(
            cli, ["--output-dir=/tmp/ncore_aux_data_test", "--timestamp-range-us", "20", "40", "offset"]
        )
    assert result.exit_code == 0, result.output
    assert run.call_args.args[0].timestamp_range_us == (20, 40)
    result = CliRunner().invoke(
        cli, ["--output-dir=/tmp/ncore_aux_data_test", "--timestamp-range-us", "40", "20", "offset"]
    )
    assert result.exit_code == 2 and "START must not exceed END" in result.output


def test_visualize_accepts_parallel_mode() -> None:
    with patch("apps.av.aux_gen.ncore_aux_data.ncore_aux_data") as run_aux_data:
        result = CliRunner().invoke(
            cli,
            ["--output-dir=/tmp/ncore_aux_data_test", "--parallel-mode", "--visualize", "offset"],
        )

    assert result.exit_code == 0, result.output
    params = run_aux_data.call_args.args[0]
    assert params.parallel_mode
    assert params.visualize


def test_run_ego_mask_for_camera():
    """Test per-camera ego mask logic: default all, or only listed cameras."""
    # --no-ego-mask: never run
    assert _run_ego_mask_for_camera(False, None, "cam1") is False
    assert _run_ego_mask_for_camera(False, ["cam1"], "cam1") is False

    # --ego-mask, no --ego-mask-camera-id: run for every camera
    assert _run_ego_mask_for_camera(True, None, "cam1") is True
    assert _run_ego_mask_for_camera(True, [], "cam1") is True
    assert _run_ego_mask_for_camera(True, (), "cam2") is True  # tuple from Click multiple=True

    # --ego-mask --ego-mask-camera-id cam1: run only for cam1
    assert _run_ego_mask_for_camera(True, ["cam1"], "cam1") is True
    assert _run_ego_mask_for_camera(True, ["cam1"], "cam2") is False
    assert _run_ego_mask_for_camera(True, ["cam1", "cam2"], "cam1") is True
    assert _run_ego_mask_for_camera(True, ["cam1", "cam2"], "cam3") is False


def test_select_ego_mask_sample_indices_preserves_buffered_sampling() -> None:
    timestamps = [index * 1_000_000 for index in range(10)]

    assert _select_ego_mask_sample_indices(timestamps, samples_per_second=0.25, camera_id="camera") == (2, 5)
    assert _select_ego_mask_sample_indices(timestamps[:2], samples_per_second=10.0, camera_id="camera") == (0, 1)
    with pytest.raises(ValueError, match="No frames available"):
        _select_ego_mask_sample_indices([], samples_per_second=1.0, camera_id="camera")


def test_is_dark_image_uses_stride_sample_mean() -> None:
    dark = np.full((32, 32, 3), 7, dtype=np.uint8)
    bright = dark.copy()
    bright[::16, ::16] = 8

    assert is_dark_image(dark)
    assert not is_dark_image(bright)


@pytest.mark.parametrize("include_auxiliary", [False, True])
def test_segmentation_pipeline_factory_is_picklable_and_reuses_processors(include_auxiliary: bool) -> None:
    mask2former_processors = []
    sam2_processor = MagicMock()
    sam2_processor.name = SAM2_PROCESSOR

    class FakeMask2Former:
        name = MASK2FORMER_PROCESSOR
        stuff_classes = ("road", "car")

        def __init__(
            self,
            resolution,
            *,
            estimate_logits,
            enable_trt,
            output_uncertainty_mask,
            trt_pack_manifests,
            trt_attention_backend,
        ) -> None:
            assert trt_pack_manifests == ("internal.jsonc",)
            assert trt_attention_backend == "native"
            self.resolution = resolution
            self.estimate_logits = estimate_logits
            self.enable_trt = enable_trt
            self.output_uncertainty_mask = output_uncertainty_mask
            mask2former_processors.append(self)

        def get_device_input_spec(self):
            width, height = self.resolution
            return (1, 3, height, width), torch.uint8

    factory = SegmentationDeviceFramePipelineFactory(
        estimate_logits=True,
        enable_trt=False,
        include_sam2=True,
        trt_pack_manifests=("internal.jsonc",),
        trt_attention_backend="native",
    )
    factory = pickle.loads(pickle.dumps(factory))
    auxiliary_factory = MagicMock()
    auxiliary_factory.return_value.name = "extension"
    auxiliary_spec = DeviceFrameOutputSpec("extension_mask", (3, 4), torch.uint8)
    auxiliary_factory.output_specs.return_value = (auxiliary_spec,)
    if include_auxiliary:
        factory.auxiliary_processor = auxiliary_factory
    condition_factory = MagicMock(requires_semantic_class_names=False)
    condition_factory.return_value.name = "conditions"
    condition_factory.output_specs.return_value = ()
    factory.condition_processors = (condition_factory,)
    with (
        patch("apps.av.aux_gen.estimators.Mask2FormerSegmentationEstimator", FakeMask2Former),
        patch(
            "apps.av.aux_gen.estimators.PromptlessSAM2EgoMaskEstimator",
            return_value=sam2_processor,
        ) as create_sam2,
    ):
        first_pipeline = factory((4, 3))
        second_pipeline = factory((8, 6))
        reused_pipeline = factory((4, 3))

    assert [processor.resolution for processor in mask2former_processors] == [[4, 3], [8, 6]]
    assert all(not processor.output_uncertainty_mask for processor in mask2former_processors)
    for pipeline, index in zip((first_pipeline, second_pipeline, reused_pipeline), (0, 1, 0), strict=True):
        mask2former = mask2former_processors[index]
        assert pipeline.processors == {
            mask2former.name: mask2former,
            sam2_processor.name: sam2_processor,
            "conditions": condition_factory.return_value,
            **({"extension": auxiliary_factory.return_value} if include_auxiliary else {}),
        }
    output_specs = factory.output_specs((4, 3), num_classes=2)
    assert [spec.name for spec in output_specs] == [
        SEMANTIC_LABELS_OUTPUT,
        SEMANTIC_LOGITS_OUTPUT,
        SAM2_MASK_OUTPUT,
        *(["extension_mask"] if include_auxiliary else []),
    ]
    if include_auxiliary:
        auxiliary_factory.assert_called_once_with(semantic_class_names=("road", "car"))
        auxiliary_factory.output_specs.assert_called_once_with((4, 3))
        assert output_specs[-1] == auxiliary_spec
    else:
        auxiliary_factory.assert_not_called()
    sam2_processor.metadata.assert_called_once_with()
    if include_auxiliary:
        auxiliary_factory.return_value.metadata.assert_called_once_with()
    create_sam2.assert_called_once_with()
    condition_factory.assert_called_once_with(semantic_class_names=())
    condition_factory.return_value.metadata.assert_called_once_with()


def test_wait_for_segmentation_services_accepts_consistent_metadata() -> None:
    semantic_metadata = {"stuff_classes": ["road"]}
    sam2_metadata = {"method": "sam2"}
    ready_queue: queue.Queue = queue.Queue()
    ready_queue.put(
        DeviceFrameServiceReady(
            service_id=1,
            device_id=0,
            processor_metadata={
                MASK2FORMER_PROCESSOR: _processor_metadata(semantic_metadata),
                SAM2_PROCESSOR: _processor_metadata(sam2_metadata),
            },
            error=None,
        )
    )
    ready_queue.put(
        DeviceFrameServiceReady(
            service_id=0,
            device_id=0,
            processor_metadata={
                MASK2FORMER_PROCESSOR: _processor_metadata(semantic_metadata),
                SAM2_PROCESSOR: _processor_metadata(sam2_metadata),
            },
            error=None,
        )
    )

    ready = _wait_for_segmentation_services(
        {0: MagicMock(), 1: MagicMock()},
        ready_queue,
        sam2_enabled=True,
    )

    assert ready.device_id == 0
    assert ready.processor_metadata == {
        MASK2FORMER_PROCESSOR: _processor_metadata(semantic_metadata),
        SAM2_PROCESSOR: _processor_metadata(sam2_metadata),
    }


@pytest.mark.parametrize(
    ("second_metadata", "second_sam2_metadata", "expected_error"),
    [
        ({"stuff_classes": ["vehicle"]}, {"method": "sam2"}, "inconsistent processor metadata"),
        ({"stuff_classes": ["road"]}, {"method": "other"}, "inconsistent processor metadata"),
    ],
)
def test_wait_for_segmentation_services_rejects_inconsistent_metadata(
    second_metadata: dict,
    second_sam2_metadata: dict,
    expected_error: str,
) -> None:
    ready_queue: queue.Queue = queue.Queue()
    ready_queue.put(
        DeviceFrameServiceReady(
            service_id=0,
            device_id=0,
            processor_metadata={
                MASK2FORMER_PROCESSOR: _processor_metadata({"stuff_classes": ["road"]}),
                SAM2_PROCESSOR: _processor_metadata({"method": "sam2"}),
            },
            error=None,
        )
    )
    ready_queue.put(
        DeviceFrameServiceReady(
            service_id=1,
            device_id=1,
            processor_metadata={
                MASK2FORMER_PROCESSOR: _processor_metadata(second_metadata),
                SAM2_PROCESSOR: _processor_metadata(second_sam2_metadata),
            },
            error=None,
        )
    )

    with pytest.raises(RuntimeError, match=expected_error):
        _wait_for_segmentation_services(
            {0: MagicMock(), 1: MagicMock()},
            ready_queue,
            sam2_enabled=True,
        )


def test_wait_for_segmentation_services_rejects_mixed_inference_backends() -> None:
    ready_queue: queue.Queue = queue.Queue()
    metadata_cases: tuple[dict[str, Any], ...] = (
        {
            "stuff_classes": ["road"],
            "inference_backend": "tensorrt",
            "inference_engine": "mask2former-a40.engine",
            "device_input_dtype": "torch.float16",
        },
        {
            "stuff_classes": ["road"],
            "inference_backend": "pytorch",
            "inference_engine": None,
            "device_input_dtype": "torch.uint8",
        },
    )
    for service_id, metadata in enumerate(metadata_cases):
        ready_queue.put(
            DeviceFrameServiceReady(
                service_id=service_id,
                device_id=service_id,
                processor_metadata={
                    MASK2FORMER_PROCESSOR: _processor_metadata(
                        {"stuff_classes": metadata["stuff_classes"]},
                        {
                            "inference_backend": metadata["inference_backend"],
                            "inference_engine": metadata["inference_engine"],
                            "device_input_dtype": metadata["device_input_dtype"],
                        },
                    )
                },
                error=None,
            )
        )

    with pytest.raises(RuntimeError, match="mixed inference backends are not supported"):
        _wait_for_segmentation_services(
            {0: MagicMock(), 1: MagicMock()},
            ready_queue,
            sam2_enabled=False,
        )


def test_wait_for_segmentation_services_reports_startup_failures() -> None:
    ready_queue: queue.Queue = queue.Queue()
    ready_queue.put(
        DeviceFrameServiceReady(
            service_id=0,
            device_id=0,
            processor_metadata=None,
            error="model load failed",
        )
    )

    with pytest.raises(RuntimeError, match="model load failed"):
        _wait_for_segmentation_services(
            {0: MagicMock()},
            ready_queue,
            sam2_enabled=False,
        )


def test_wait_for_segmentation_services_reports_unready_process_exit() -> None:
    process = MagicMock(exitcode=7)
    process.is_alive.return_value = False

    with pytest.raises(RuntimeError, match=r"service 0 \(exit code 7\)"):
        _wait_for_segmentation_services(
            {0: process},
            queue.Queue(),
            sam2_enabled=False,
        )


def test_wait_for_segmentation_services_reports_startup_timeout() -> None:
    process = MagicMock()
    process.is_alive.return_value = True

    with pytest.raises(RuntimeError, match=r"within 0s: \[0\]"):
        _wait_for_segmentation_services(
            {0: process},
            queue.Queue(),
            sam2_enabled=False,
            timeout_s=0,
        )


def _thread_ipc_queue(maxsize=0):
    """Use a thread queue with observable no-op multiprocessing cleanup."""
    return MagicMock(wraps=queue.Queue(maxsize=maxsize), cancel_join_thread=MagicMock(), close=MagicMock())


def test_segmentation_service_start_failure_cleans_up_started_services() -> None:
    processes = []

    class FakeProcess:
        def __init__(self, *, name, target, kwargs) -> None:
            self.name = name
            self.target = target
            self.kwargs = kwargs
            self.exitcode: int | None = None
            self.started = False
            self.joined = False

        def start(self) -> None:
            if self.name.startswith("segmentation-service-1"):
                raise OSError("process start failed")
            self.started = True

        def is_alive(self) -> bool:
            return self.started and not self.joined

        def join(self, timeout=None) -> None:
            del timeout
            self.joined = True
            self.exitcode = 0

    class FakeContext:
        Pipe = staticmethod(multiprocessing.Pipe)
        Lock = staticmethod(threading.Lock)

        def __init__(self) -> None:
            self.stop_event = threading.Event()

        Queue = staticmethod(_thread_ipc_queue)

        def Event(self):
            return self.stop_event

        def Process(self, *, name, target, kwargs):
            process = FakeProcess(name=name, target=target, kwargs=kwargs)
            processes.append(process)
            return process

    context = FakeContext()
    camera_sensor = MagicMock()
    camera_sensor.get_frames_timestamps_us.return_value = np.array([100, 200])
    camera_sensor.model_parameters.resolution = np.array([4, 3])
    sequence_loader = MagicMock()
    sequence_loader.get_camera_sensor.return_value = camera_sensor
    opened_sequence = OpenedSequence(
        backend=MagicMock(),
        loader=sequence_loader,
        worker_payload=MagicMock(spec=LoaderWorkerPayload),
    )
    sensor_ranges = MagicMock(camera_frame_ranges={"camera": range(2)})
    params = MagicMock(
        workers_per_gpu=2,
        ego_mask=False,
        ego_mask_camera_ids=None,
        ego_mask_samples_per_second=0.2,
        seg_logits=False,
        enable_trt=True,
        poses_component_group="poses",
        intrinsics_component_group="intrinsics",
        masks_component_group="masks",
        cuboids_component_group="cuboids",
        zarr_store_type="itar",
        open_consolidated=True,
        ego_mask_aggregation_method="majority",
        parallel_mode=True,
    )

    with (
        patch("apps.av.aux_gen.ncore_aux_data.torch.cuda.device_count", return_value=1),
        patch("apps.av.aux_gen.ncore_aux_data.multiprocessing.get_context", return_value=context),
        patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None),
        pytest.raises(OSError, match="process start failed"),
    ):
        _run_shared_segmentation(sensor_ranges, opened_sequence, params, Path("/output"))

    assert processes[0].started
    assert processes[0].joined
    assert not processes[1].started
    processes[0].kwargs["request_queue"].close.assert_called_once_with()
    assert context.stop_event.is_set()


@pytest.mark.parametrize(
    ("startup_fails", "mask2former_enabled"),
    list(itertools.product((None, "service", "host", "manager", "ready", "send"), (False, True)))
    + [("shutdown", True)],
)
def test_shared_segmentation_extension_lifecycle_with_empty_camera(
    startup_fails: str | None, mask2former_enabled: bool
) -> None:
    """Forward extension state and snapshot statistics before shutting down their owner."""
    context = MagicMock()
    context.Process.return_value.start.side_effect = (
        OSError("stop after sampling") if startup_fails == "service" else None
    )
    if startup_fails == "host":
        context.Process.return_value.start.side_effect = [None, OSError("stop after sampling")]
        context.Process.return_value.is_alive.side_effect = [True, False, False, False]
    context.Manager.side_effect = OSError("stop after sampling") if startup_fails == "manager" else None
    if startup_fails in ("manager", "ready"):
        context.Process.return_value.is_alive.side_effect = [True, False, False, False] * 3
    context.Process.return_value.exitcode = 0
    context.Event.return_value.is_set.return_value = False
    context.Process.return_value.is_alive.return_value = False
    statistics = [{"camera_id": "active", "pixels": 3}]
    expected_statistics = tuple(statistics)
    context.Manager.return_value.list.return_value = statistics
    lifecycle = MagicMock()
    lifecycle.attach_mock(context.Process.return_value.start, "start")
    lifecycle.attach_mock(context.Manager, "manager")
    lifecycle.attach_mock(context.Process.return_value.join, "join")
    lifecycle.attach_mock(context.Manager.return_value.shutdown, "shutdown")
    context.Manager.return_value.shutdown.side_effect = statistics.clear
    context.Queue.side_effect = lambda **_: MagicMock(get_nowait=MagicMock(side_effect=queue.Empty))
    ready_pipes: list[tuple[MagicMock, MagicMock]] = []

    def make_pipe(*, duplex: bool) -> tuple[MagicMock, MagicMock]:
        assert not duplex
        if context.Pipe.call_count == 1:  # Shutdown pipe, separate from worker-ready accounting.
            return MagicMock(), MagicMock()
        receiver, sender = MagicMock(), MagicMock()
        ready_pipes.append((receiver, sender))
        if startup_fails == "send" and len(ready_pipes) == 2:
            sender.send.side_effect = OSError("stop after sampling")
        lifecycle.attach_mock(sender.send, "release")
        return receiver, sender

    context.Pipe.side_effect = make_pipe

    if startup_fails == "shutdown":
        # Workers finish, but the CUDA service remains alive until terminated.
        process = context.Process.return_value

        def join(timeout=None):
            if timeout is None:
                assert process.join.call_count <= len(ready_pipes), "Unbounded service join"
                if process.join.call_count == len(ready_pipes):
                    context.Event.return_value.is_set.return_value = True
                    process.is_alive.return_value = True
                    process.exitcode = None

        def terminate():
            process.is_alive.return_value = False
            process.exitcode = -signal.SIGTERM

        process.join.side_effect = join
        process.terminate.side_effect = terminate

    camera_sensors = {}
    for camera_id, timestamps in {"empty": [], "active": [100, 200]}.items():
        camera_sensor = MagicMock()
        camera_sensor.get_frames_timestamps_us.return_value = np.asarray(timestamps)
        camera_sensor.model_parameters.resolution = np.array([4, 3])
        camera_sensors[camera_id] = camera_sensor
    sequence_loader = MagicMock()
    sequence_loader.get_camera_sensor.side_effect = camera_sensors.__getitem__
    opened_sequence = OpenedSequence(
        backend=MagicMock(),
        loader=sequence_loader,
        worker_payload=MagicMock(spec=LoaderWorkerPayload),
    )
    sensor_ranges = MagicMock(camera_frame_ranges={"empty": range(0), "active": range(2)})
    params = MagicMock(
        workers_per_gpu=1,
        ego_mask=True,
        ego_mask_camera_ids=None,
        ego_mask_samples_per_second=1.0,
        seg_logits=False,
        enable_trt=True,
        dataset_path="dataset.json",
        segmentation_backend="mask2former" if mask2former_enabled else "none",
        trt_pack_manifests=("internal.jsonc",),
    )
    auxiliary_segmentation = MagicMock()
    output_handler = auxiliary_segmentation.prepare_output.return_value
    output_handler.frame_outputs = AuxiliarySegmentationOutputs(
        processor_name="extension",
        mask_output="extension_mask",
        mask_root=Path("/output/extension"),
    )
    selection = AuxiliaryFrameSelection({1: (0,)})
    auxiliary_segmentation.select_camera_frames.return_value = selection
    lifecycle.attach_mock(output_handler.finalize, "finalize")
    extension_metadata = {"model": "extension-v1"}
    ready = DeviceFrameServiceReady(
        service_id=0,
        device_id=0,
        processor_metadata={
            **(
                {MASK2FORMER_PROCESSOR: _processor_metadata({"stuff_classes": ["road"]})} if mask2former_enabled else {}
            ),
            SAM2_PROCESSOR: _processor_metadata({"model": "sam2"}),
            "extension": _processor_metadata(extension_metadata),
        },
        error=None,
    )

    expected_error: type[Exception] = RuntimeError if startup_fails == "shutdown" else OSError
    with (
        patch("apps.av.aux_gen.ncore_aux_data.torch.cuda.device_count", return_value=1),
        patch("apps.av.aux_gen.ncore_aux_data.multiprocessing.get_context", return_value=context),
        patch("apps.av.aux_gen.ncore_aux_data.SegmentationDeviceFramePipelineFactory") as create_pipeline,
        patch(
            "apps.av.aux_gen.ncore_aux_data._wait_for_segmentation_services",
            return_value=ready,
            side_effect=OSError("stop after sampling") if startup_fails == "ready" else None,
        ) as wait_for_services,
        patch("apps.av.aux_gen.ncore_aux_data.DeviceFrameSharedBuffers.create") as create_slot,
        patch(
            "apps.av.aux_gen.ncore_aux_data._stop_processes_if_alive", wraps=_stop_processes_if_alive
        ) as stop_processes,
        patch("apps.av.aux_gen.ncore_aux_data.sequence_loader_shard_info", return_value=("clip", 0, 1)),
        patch("apps.av.aux_gen.ncore_aux_data._merge_mask2former_outputs"),
        patch("apps.av.aux_gen.ncore_aux_data.time.perf_counter", side_effect=[10.0, 12.0]),
        patch(
            "apps.av.aux_gen.ncore_aux_data._select_ego_mask_sample_indices",
            wraps=_select_ego_mask_sample_indices,
        ) as select_ego_mask_sample_indices,
        (
            pytest.raises(
                expected_error, match="exited with code" if startup_fails == "shutdown" else "stop after sampling"
            )
            if startup_fails
            else nullcontext()
        ),
    ):
        lifecycle.attach_mock(wait_for_services, "ready")
        lifecycle.attach_mock(create_slot, "allocate")
        _run_shared_segmentation(
            sensor_ranges,
            opened_sequence,
            params,
            Path("/output"),
            auxiliary_segmentation,
        )

    auxiliary_segmentation.select_camera_frames.assert_called_once_with(
        sequence_loader,
        [("empty", range(0)), ("active", range(2))],
    )
    auxiliary_segmentation.prepare_output.assert_called_once_with(
        AuxiliaryOutputIdentity(sequence_loader.sequence_id, "clip", 0, 1, params.zarr_store_type), selection
    )
    auxiliary_segmentation.processor_factory.assert_called_once_with()
    select_ego_mask_sample_indices.assert_called_once_with(
        [100, 200],
        samples_per_second=1.0,
        camera_id="active",
    )
    assert context.Manager.call_count == int(startup_fails not in ("service", "host"))
    assert context.Manager.return_value.shutdown.call_count == int(startup_fails in (None, "ready", "send", "shutdown"))
    worker_args = [entry.kwargs["args"] for entry in context.Process.call_args_list if "args" in entry.kwargs]
    worker_configs = [config for config, _ in worker_args]
    for owned_queue in {config.slot_queue for config in worker_configs}:
        owned_queue.cancel_join_thread.assert_called_once_with()
        owned_queue.close.assert_called_once_with()
    for receiver, sender in ready_pipes:
        receiver.close.assert_called_once_with()
        sender.close.assert_called_once_with()
    assert create_slot.call_count == (2 if startup_fails in (None, "send", "shutdown") else 0)
    assert stop_processes.call_args_list[-2].kwargs["timeout_s"] == (
        _HOST_WORKER_UNRELEASED_STOP_WAIT_SECONDS
        if startup_fails not in (None, "send", "shutdown")
        else _PROCESS_CLEANUP_GRACE_SECONDS
    )
    create_pipeline.assert_called_once_with(
        estimate_logits=False,
        enable_trt=True,
        trt_pack_manifests=params.trt_pack_manifests,
        trt_attention_backend=params.trt_attention_backend,
        include_sam2=True,
        include_mask2former=mask2former_enabled,
        output_uncertainty_mask=params.visualize,
        auxiliary_processor=auxiliary_segmentation.processor_factory.return_value,
        condition_processors=(),
    )
    if startup_fails:
        output_handler.finalize.assert_not_called()
        if startup_fails == "shutdown":
            process.terminate.assert_called_once_with()
            assert process.join.call_args.kwargs == {"timeout": _PROCESS_CLEANUP_GRACE_SECONDS}
        if startup_fails == "send":
            assert [sender.send.call_count for _, sender in ready_pipes] == [1, 1]
        if startup_fails in ("host", "manager", "ready"):
            assert context.Process.return_value.join.call_count == (1 if startup_fails == "host" else 3)
    else:
        assert [(config.camera_id, config.auxiliary_sample_indices) for config in worker_configs] == [
            ("empty", ()),
            ("active", (0,)),
        ]
        assert all(config.auxiliary_outputs is output_handler.frame_outputs for config in worker_configs)
        for _, sender in ready_pipes:
            sender.send.assert_called_once_with(
                _SegmentationHostWorkerReady(
                    semantic_metadata={"stuff_classes": ["road"]} if mask2former_enabled else None,
                    sam2_metadata={"model": "sam2"},
                    auxiliary_camera_stats=statistics,
                )
            )
            assert sender.send.call_args.args[0].auxiliary_camera_stats is statistics
        output_handler.finalize.assert_called_once_with(
            camera_ids=("empty", "active"),
            camera_statistics=expected_statistics,
            processor_metadata=extension_metadata,
            wall_time_seconds=2.0,
        )
        expected = (
            ["start"] * 3
            + ["manager", "manager().list", "ready"]
            + ["allocate"] * 2
            + ["release"] * 2
            + ["join"] * 2
            + ["allocate().close"] * 2
            + ["shutdown", "finalize"]
        )
        assert [entry[0] for entry in lifecycle.mock_calls] == expected


def test_stop_processes_if_alive_escalates_unresponsive_process(caplog: pytest.LogCaptureFixture) -> None:
    class FakeProcess:
        name = "stuck-service"

        def __init__(self) -> None:
            self.alive = True
            self.join_timeouts: list[float] = []
            self.terminated = False
            self.killed = False

        def is_alive(self) -> bool:
            return self.alive

        def join(self, timeout: float) -> None:
            self.join_timeouts.append(timeout)

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True
            self.alive = False

    process = FakeProcess()
    timeout_s = 0.25

    _stop_processes_if_alive([process], timeout_s=timeout_s)

    assert process.join_timeouts == [timeout_s, timeout_s, timeout_s]
    assert process.terminated
    assert process.killed
    assert f"Terminating process stuck-service after {timeout_s:g}s cleanup wait" in caplog.text


def test_sam2_device_post_processing_matches_scipy() -> None:
    mask = np.random.default_rng(0).integers(0, 2, size=(32, 40), dtype=np.uint8)
    expected = binary_dilation(
        median_filter(mask, size=15),
        structure=np.ones((11, 11)),
    ).astype(np.uint8)

    actual = PromptlessSAM2EgoMaskEstimator._post_process_device_mask(torch.from_numpy(mask))

    np.testing.assert_array_equal(actual.numpy(), expected)


def test_process_device_frame_from_host_uses_generic_processor_contract() -> None:
    class FakeProcessor(DeviceFrameProcessor):
        name = "fake"

        def metadata(self) -> DeviceFrameProcessorMetadata:
            return DeviceFrameProcessorMetadata(storage={}, backend={})

        def output_specs(self, resolution: tuple[int, int]) -> tuple[DeviceFrameOutputSpec, ...]:
            width, height = resolution
            return (DeviceFrameOutputSpec("blue", (height, width), torch.uint8),)

        def process_device(
            self,
            image_bgr_nchw: torch.Tensor,
            *,
            outputs,
            processor_inputs,
            stream,
            frame,
        ) -> None:
            assert frame == DeviceFrameContext(2, 3, camera_id="", timestamp_us=0, active_label_ids=())
            assert stream is fake_stream
            torch.testing.assert_close(processor_inputs["mask"], torch.ones((2, 3), dtype=torch.bool))
            outputs["blue"].copy_(image_bgr_nchw[0, 0])

    image_rgb = np.empty((2, 3, 3), dtype=np.uint8)
    image_rgb[..., 0] = 30
    image_rgb[..., 1] = 20
    image_rgb[..., 2] = 10
    fake_stream = MagicMock()

    outputs = process_device_frame_from_host(
        FakeProcessor(),
        image_rgb,
        input_spec=((1, 3, 2, 3), torch.uint8),
        device=torch.device("cpu"),
        processor_inputs={"mask": np.ones((2, 3), dtype=np.bool_)},
        stream=fake_stream,
        frame=DeviceFrameContext(2, 3, camera_id="", timestamp_us=0, active_label_ids=()),
    )

    fake_stream.synchronize.assert_called_once_with()
    np.testing.assert_array_equal(outputs["blue"], np.full((2, 3), 10, dtype=np.uint8))


def test_sam2_estimator_rejects_cpu_device() -> None:
    with pytest.raises(ValueError, match="requires CUDA"):
        PromptlessSAM2EgoMaskEstimator(device="cpu")


@pytest.mark.parametrize(
    ("physical", "failure"),
    [
        (None, None),
        ((8, 9), None),
        ((10, 3), None),
        ((12, 1), None),
        ((10, 3), "device"),
        ((10, 3), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        ((10, 3), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
    ],
)
def test_get_physical_compute_capability_uses_physical_current_device(
    physical: tuple[int, int] | None, failure: str | int | None
) -> None:
    driver = MagicMock()

    def get_device(output: Any, ordinal: int) -> int:
        assert ordinal == 3
        output._obj.value = 11  # Driver handles need not equal runtime ordinals.
        return int(failure == "device")

    def get_attribute(output: Any, attribute: int, device: int) -> int:
        assert device == 11 and physical is not None
        output._obj.value = {
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: physical[0],
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: physical[1],
        }[attribute]
        return int(failure == attribute)

    driver.cuDeviceGet.side_effect = get_device
    driver.cuDeviceGetAttribute.side_effect = get_attribute
    with (
        patch("apps.av.aux_gen.estimators.torch.cuda.is_available", return_value=physical is not None),
        patch("apps.av.aux_gen.estimators.torch.cuda.current_device", return_value=3) as current,
        patch("apps.av.aux_gen.estimators.torch.cuda.get_device_capability", return_value=(10, 0)) as capped,
        patch("apps.av.aux_gen.estimators.ctypes.CDLL", return_value=driver) as library,
    ):
        if failure is not None:
            with pytest.raises(RuntimeError, match="CUDA"):
                get_physical_compute_capability()
        else:
            capability = get_physical_compute_capability()
            assert capability == (None if physical is None else f"{physical[0]}.{physical[1]}")
        if physical == (10, 3) and failure is None:
            selected = select_trt_pack(capability, "aarch64", "NVIDIA GB300")
            assert selected and ".sm10.3.samecc.aarch64." in selected[0]
        capped.assert_not_called()
        if physical is None:
            current.assert_not_called()
            library.assert_not_called()
        else:
            current.assert_called_once_with()


def test_sam2_device_inference_rejects_stream_on_another_device() -> None:
    estimator = PromptlessSAM2EgoMaskEstimator.__new__(PromptlessSAM2EgoMaskEstimator)
    image = MagicMock(
        ndim=4,
        shape=(1, 3, 16, 16),
        device=torch.device("cuda:1"),
        dtype=torch.uint8,
    )
    output = MagicMock(
        shape=(16, 16),
        device=torch.device("cuda:1"),
        dtype=torch.uint8,
    )
    stream = MagicMock(device=torch.device("cuda:0"))

    with pytest.raises(ValueError, match="SAM2 stream is on cuda:0"):
        estimator.process_device(
            image,
            outputs={SAM2_MASK_OUTPUT: output},
            processor_inputs={},
            stream=stream,
            frame=DeviceFrameContext(0, 0, "", 0, ()),
        )


def test_mask2former_visualization_preserves_uncertainty_mask(tmp_path: Path) -> None:
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    labels = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    palette = np.array([[0, 0, 0], [255, 0, 0]], dtype=np.uint8)
    uncertainty = np.array([[False, True, False], [False, False, True]])
    vis_path = tmp_path / "frame"

    save_mask2former_visualization(image, labels, palette, vis_path, uncertainty)

    assert vis_path.with_suffix(".png").is_file()
    uncertainty_path = tmp_path / "frame_uncertainty_mask.png"
    np.testing.assert_array_equal(
        np.asarray(PILImage.open(uncertainty_path)),
        uncertainty.astype(np.uint8) * 255,
    )


def test_mask2former_infer_device_delegates_to_mmseg() -> None:
    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    predictor = MagicMock()
    device_prediction = MagicMock(backbone_feats=None)
    logits = torch.zeros((2, 2, 3))
    labels = torch.zeros((1, 2, 3), dtype=torch.uint8)
    device_prediction.seg_logits.data = logits
    device_prediction.pred_sem_seg.data = labels
    estimator.predictor = predictor
    estimator.resolution = [3, 2]
    estimator.stuff_classes = ["building", "road"]
    estimator.estimate_logits = False
    image = torch.zeros((1, 3, 2, 3), dtype=torch.uint8)
    stream = MagicMock()
    uncertainty = MagicMock()

    with (
        patch(
            "apps.av.aux_gen.estimators.mmseg.apis.inference_model_device",
            return_value=device_prediction,
        ) as inference_model_device,
        patch.object(estimator, "_post_process_device_tensors", return_value=(labels[0], logits, uncertainty)),
        patch("apps.av.aux_gen.estimators.torch.cuda.stream"),
    ):
        actual_labels, actual_logits, actual_backbone, actual_uncertainty = estimator.infer_device(image, None, stream)

    inference_model_device.assert_called_once_with(predictor, image, stream)
    assert actual_logits is logits
    torch.testing.assert_close(actual_labels, labels[0])
    assert actual_backbone is None
    assert actual_uncertainty is uncertainty


def test_mask2former_post_processing_preserves_device_and_handles_softmax_underflow() -> None:
    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    estimator.stuff_classes = ["building", "road"]
    estimator.estimate_logits = False
    logits = torch.tensor(
        [
            [[1000.0, 0.0]],
            [[-1000.0, 0.0]],
        ]
    )
    labels = torch.ones((1, 1, 2), dtype=torch.int64)

    actual_labels, actual_logits, uncertainty = estimator._post_process_device_tensors(logits, labels)

    assert actual_labels.device == logits.device
    assert actual_logits.device == logits.device
    torch.testing.assert_close(uncertainty, torch.tensor([[False, True]]))
    torch.testing.assert_close(actual_labels, torch.tensor([[1, 0]], dtype=torch.uint8))


def test_mask2former_processor_returns_uncertainty_when_requested() -> None:
    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    estimator.estimate_logits = False
    estimator.output_uncertainty_mask = True
    labels = torch.zeros((2, 3), dtype=torch.uint8)
    logits = torch.zeros((2, 2, 3))
    uncertainty = torch.tensor(
        [[False, True, False], [True, False, True]],
        dtype=torch.bool,
    )
    outputs = {
        SEMANTIC_LABELS_OUTPUT: torch.empty((2, 3), dtype=torch.uint8),
        SEMANTIC_UNCERTAINTY_OUTPUT: torch.empty((2, 3), dtype=torch.uint8),
    }

    with (
        patch.object(estimator, "infer_device", return_value=(labels, logits, None, uncertainty)),
        patch("apps.av.aux_gen.estimators.torch.cuda.stream"),
    ):
        estimator.process_device(
            torch.empty((1, 3, 2, 3)),
            outputs=outputs,
            processor_inputs={},
            stream=MagicMock(),
            frame=DeviceFrameContext(0, 0, "", 0, ()),
        )

    torch.testing.assert_close(outputs[SEMANTIC_LABELS_OUTPUT], labels)
    torch.testing.assert_close(outputs[SEMANTIC_UNCERTAINTY_OUTPUT], uncertainty.to(dtype=torch.uint8))


def test_host_inference_uses_common_device_path() -> None:
    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    image = PILImage.fromarray(np.zeros((2, 3, 3), dtype=np.uint8), mode="RGB")
    estimator.predictor = MagicMock()
    estimator.resolution = [3, 2]
    estimator.estimate_logits = False
    estimator.estimate_dinov2_feats = False
    estimator.output_uncertainty_mask = False
    estimator.stuff_classes = ["building", "road"]
    labels = torch.zeros((2, 3), dtype=torch.uint8)
    logits = torch.zeros((2, 2, 3))
    uncertainty = torch.zeros((2, 3), dtype=torch.bool)

    with (
        patch(
            "apps.av.aux_gen.estimators.mmseg.apis.get_model_device_input_spec",
            return_value=((1, 3, 2, 3), torch.uint8, torch.device("cpu")),
        ),
        patch.object(estimator, "infer_device", return_value=(labels, logits, None, uncertainty)) as device_inference,
        patch("apps.av.aux_gen.estimators.torch.cuda.current_stream"),
        patch("apps.av.aux_gen.estimators.torch.cuda.stream"),
        patch("apps.av.aux_gen.estimators.mmseg.apis.inference_model") as legacy_inference,
    ):
        result = estimator.predict(image)

    device_inference.assert_called_once()
    legacy_inference.assert_not_called()
    np.testing.assert_array_equal(np.asarray(result.semantic_seg), np.zeros((2, 3), dtype=np.uint8))


def test_host_inference_visualization_uses_borrowed_numpy_frame(tmp_path: Path) -> None:
    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    image_rgb = np.empty((2, 3, 3), dtype=np.uint8)
    image_rgb[..., 0] = 30
    image_rgb[..., 1] = 20
    image_rgb[..., 2] = 10
    image = PILImage.fromarray(image_rgb, mode="RGB")
    estimator.predictor = MagicMock()
    estimator.resolution = [3, 2]
    estimator.estimate_logits = False
    estimator.estimate_dinov2_feats = False
    estimator.output_uncertainty_mask = True
    estimator.stuff_classes = ["building", "road"]
    estimator.stuff_colors = [[0, 0, 0], [255, 0, 0]]
    labels = np.ones((2, 3), dtype=np.uint8)
    uncertainty = np.zeros((2, 3), dtype=np.uint8)

    with (
        patch(
            "apps.av.aux_gen.estimators.mmseg.apis.get_model_device_input_spec",
            return_value=((1, 3, 2, 3), torch.uint8, torch.device("cpu")),
        ),
        patch(
            "apps.av.aux_gen.estimators.process_device_frame_from_host",
            return_value={
                SEMANTIC_LABELS_OUTPUT: labels,
                SEMANTIC_UNCERTAINTY_OUTPUT: uncertainty,
            },
        ) as process_frame,
        patch("apps.av.aux_gen.estimators._save_mask2former_visualization") as save_visualization,
    ):
        result = estimator.predict(image, vis_path=tmp_path / "frame")

    process_frame.assert_called_once()
    saved_image = save_visualization.call_args.args[0]
    assert isinstance(saved_image, np.ndarray)
    np.testing.assert_array_equal(saved_image, image_rgb)
    assert save_visualization.call_args.args[4] is uncertainty
    np.testing.assert_array_equal(np.asarray(result.semantic_seg), labels)


def test_host_inference_feature_path_converts_numpy_frame_to_tensor() -> None:
    height, width, num_classes = 2, 3, 3
    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    estimator.predictor = MagicMock()
    estimator.resolution = [width, height]
    estimator.stuff_classes = ["building", "egocar", "road"]
    estimator.estimate_logits = False
    estimator.estimate_dinov2_feats = True
    estimator.output_uncertainty_mask = False
    image_rgb = np.empty((height, width, 3), dtype=np.uint8)
    image_rgb[..., 0] = 30
    image_rgb[..., 1] = 20
    image_rgb[..., 2] = 10
    fake_stream = MagicMock()
    captured_inputs = []
    labels = torch.full((height, width), 2, dtype=torch.uint8)
    logits = torch.zeros((num_classes, height, width), dtype=torch.float32)
    backbone_feats = torch.arange(8, dtype=torch.float32).reshape(4, 1, 2)
    uncertainty = torch.zeros((height, width), dtype=torch.bool)

    def infer_device(image_bgr_nchw, ego_mask, stream):
        captured_inputs.append(image_bgr_nchw.clone())
        assert ego_mask is None
        assert stream is fake_stream
        return labels, logits, backbone_feats, uncertainty

    with (
        patch(
            "apps.av.aux_gen.estimators.mmseg.apis.get_model_device_input_spec",
            return_value=((1, 3, height, width), torch.float32, torch.device("cpu")),
        ),
        patch("apps.av.aux_gen.estimators.torch.cuda.current_stream", return_value=fake_stream),
        patch.object(estimator, "infer_device", side_effect=infer_device) as device_predict,
    ):
        result = estimator.predict(PILImage.fromarray(image_rgb, mode="RGB"))

    device_predict.assert_called_once()
    assert captured_inputs[0].shape == (1, 3, height, width)
    assert captured_inputs[0].dtype == torch.float32
    torch.testing.assert_close(captured_inputs[0][0, 0], torch.full((height, width), 10, dtype=torch.float32))
    torch.testing.assert_close(captured_inputs[0][0, 2], torch.full((height, width), 30, dtype=torch.float32))
    np.testing.assert_array_equal(np.asarray(result.semantic_seg), np.full((height, width), 2, dtype=np.uint8))
    assert result.semantic_dinov2_feats is not None
    np.testing.assert_array_equal(result.semantic_dinov2_feats, backbone_feats.permute(1, 2, 0).numpy())
    assert result.semantic_seg_logits is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-resident SAM2 path requires a GPU")
def test_sam2_device_inference_reuses_bgr_cuda_image() -> None:
    captured_inputs = []

    class FakeTransforms:
        def transforms(self, image):
            return image

    class FakePredictor:
        _bb_feat_sizes = [(1, 1), (1, 1), (1, 1)]

        def __init__(self):
            self._transforms = FakeTransforms()

        def reset_predictor(self):
            self._is_image_set = False

        def _predict(self, point_coords, point_labels, *, multimask_output, return_logits):
            assert point_coords.device.type == "cuda"
            assert point_labels.device.type == "cuda"
            masks = torch.ones((1, 3, 16, 16), dtype=torch.bool, device="cuda")
            scores = torch.tensor([[0.1, 0.9, 0.2]], device="cuda")
            return masks, scores, torch.empty(0, device="cuda")

    class FakeSam2Model:
        directly_add_no_mem_embed = False

        def forward_image(self, image):
            captured_inputs.append(image.clone())
            return image

        def _prepare_backbone_features(self, backbone_out):
            features = [torch.zeros((1, 1, 1), device="cuda") for _ in range(3)]
            return None, features, None, None

    estimator = object.__new__(PromptlessSAM2EgoMaskEstimator)
    estimator.predictor = FakePredictor()
    estimator.sam2_model = FakeSam2Model()

    image_bgr = torch.empty((1, 3, 16, 16), dtype=torch.float32, device="cuda")
    image_bgr[:, 0].fill_(10)
    image_bgr[:, 1].fill_(20)
    image_bgr[:, 2].fill_(30)
    ego_mask_out = torch.empty((16, 16), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()

    estimator.process_device(
        image_bgr,
        outputs={SAM2_MASK_OUTPUT: ego_mask_out},
        processor_inputs={},
        stream=stream,
        frame=DeviceFrameContext(0, 0, "", 0, ()),
    )
    stream.synchronize()

    assert captured_inputs[0].device.type == "cuda"
    assert torch.allclose(captured_inputs[0][0, 0], torch.full((16, 16), 30 / 255, device="cuda"))
    assert torch.allclose(captured_inputs[0][0, 2], torch.full((16, 16), 10 / 255, device="cuda"))
    torch.testing.assert_close(ego_mask_out, torch.ones_like(ego_mask_out))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-resident SAM2 path requires a GPU")
def test_sam2_host_inference_delegates_to_device_path() -> None:
    class FakePredictor:
        device = torch.device("cuda")

    estimator = object.__new__(PromptlessSAM2EgoMaskEstimator)
    estimator.predictor = FakePredictor()
    captured_inputs = []

    def process_device(image_bgr_nchw, *, outputs, processor_inputs, stream, frame) -> None:
        assert not processor_inputs
        captured_inputs.append(image_bgr_nchw.clone())
        assert isinstance(stream, torch.cuda.Stream)
        outputs[SAM2_MASK_OUTPUT].fill_(7)

    image_rgb = np.empty((16, 20, 3), dtype=np.uint8)
    image_rgb[..., 0] = 30
    image_rgb[..., 1] = 20
    image_rgb[..., 2] = 10
    with patch.object(estimator, "process_device", side_effect=process_device) as device_process:
        actual = estimator.predict(PILImage.fromarray(image_rgb))

    device_process.assert_called_once()
    assert captured_inputs[0].shape == (1, 3, 16, 20)
    assert captured_inputs[0].device.type == "cuda"
    torch.testing.assert_close(captured_inputs[0][0, 0], torch.full((16, 20), 10, dtype=torch.uint8, device="cuda"))
    torch.testing.assert_close(captured_inputs[0][0, 2], torch.full((16, 20), 30, dtype=torch.uint8, device="cuda"))
    np.testing.assert_array_equal(actual, np.full((16, 20), 7, dtype=np.uint8))


def test_trt_device_inference_uses_binding_tensor_device() -> None:
    """The TensorRT binding stores a tensor whose device identifies the engine."""
    input_tensor = torch.empty(1)
    predictor = MagicMock(inputs=[MagicMock(device=input_tensor)], max_batch_size=1, _input_shape=(3, 1, 1))

    with patch("mmseg.apis.inference.Mask2formerInferencer", type(predictor)):
        _, _, device = mmseg.apis.get_model_device_input_spec(predictor, (1, 1))

    assert device == input_tensor.device


def test_merge_mask2former_outputs_includes_optional_logits():
    output_path = Path("/output")
    camera_ids = ("front", "rear")
    semantic_output_path = output_path / "sequence.aux.sseg.zarr.itar"
    logits_output_path = output_path / "sequence.aux.sseg-logits.zarr.itar"
    ego_mask_output_path = output_path / "sequence.aux.egomask.zarr.itar"
    with patch(
        "apps.av.aux_gen.ncore_aux_data._merge_zarr_itar_files",
        side_effect=[semantic_output_path, logits_output_path, ego_mask_output_path],
    ) as merge:
        assert (
            _merge_mask2former_outputs(
                output_path,
                camera_ids,
                "sequence",
                seg_logits=True,
                ego_mask_camera_ids=("front",),
            )
            == semantic_output_path
        )

    assert merge.call_args_list[0].args == (
        [
            output_path / "cam" / "front" / semantic_output_path.name,
            output_path / "cam" / "rear" / semantic_output_path.name,
        ],
        semantic_output_path,
    )
    assert merge.call_args_list[1].args == (
        [
            output_path / "cam" / "front" / logits_output_path.name,
            output_path / "cam" / "rear" / logits_output_path.name,
        ],
        logits_output_path,
    )
    assert merge.call_args_list[2].args == (
        [output_path / "cam" / "front" / ego_mask_output_path.name],
        ego_mask_output_path,
    )


def test_run_mask2former_segmentation_does_not_call_get_egomask_when_has_ego_mask_false():
    """When has_ego_mask is False, writer.get_egomask must not be called (avoids creating empty egomask store)."""
    estimator = MagicMock()
    estimator.metadata.return_value = _processor_metadata({"stuff_classes": [], "stuff_colors": []})
    writer = MagicMock()
    camera_model_parameters = MagicMock()
    camera_model_parameters.resolution = np.array([64, 64])  # .tolist() is called on it
    camera_sensor = MagicMock()

    with (
        patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None),
        patch(
            "apps.av.aux_gen.ncore_aux_data._run_segmentation_camera_frames",
            wraps=_run_segmentation_camera_frames,
        ) as run_camera_frames,
    ):
        _run_serial_mask2former_segmentation(
            estimator,
            writer,
            camera_id="cam1",
            camera_model_parameters=camera_model_parameters,
            camera_sensor=camera_sensor,
            timestamped_image_frame_handles=[],  # no frames so no predict loop
            backend=MagicMock(),
            visualize=False,
            has_ego_mask=False,
        )
    run_camera_frames.assert_called_once()
    writer.get_egomask.assert_not_called()


def test_run_mask2former_segmentation_calls_get_egomask_when_has_ego_mask_true_and_no_sensor_mask():
    """When has_ego_mask is True and get_camera_sensor_mask returns None, writer.get_egomask is used."""
    estimator = MagicMock()
    estimator.metadata.return_value = _processor_metadata({"stuff_classes": [], "stuff_colors": []})
    writer = MagicMock()
    writer.get_egomask.return_value = None
    camera_model_parameters = MagicMock()
    camera_model_parameters.resolution = np.array([64, 64])
    camera_sensor = MagicMock()

    with patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None):
        _run_serial_mask2former_segmentation(
            estimator,
            writer,
            camera_id="cam1",
            camera_model_parameters=camera_model_parameters,
            camera_sensor=camera_sensor,
            timestamped_image_frame_handles=[],
            backend=MagicMock(),
            visualize=False,
            has_ego_mask=True,
        )
    writer.get_egomask.assert_called_once_with("cam1", 0)


def _segmentation_mocks(labels: np.ndarray, logits: np.ndarray | None = None):
    """Mocks for one Mask2Former frame: (estimator, writer, camera params, sensor, handles)."""
    estimator = MagicMock()
    estimator.metadata.return_value = _processor_metadata({"stuff_classes": [], "stuff_colors": []})
    estimator.predict.return_value = MagicMock(
        semantic_seg=PILImage.fromarray(labels, mode="P"), semantic_seg_logits=logits
    )
    writer = MagicMock()
    camera_model_parameters = MagicMock()
    camera_model_parameters.resolution = np.array([labels.shape[1], labels.shape[0]])
    return estimator, writer, camera_model_parameters, MagicMock(), [(1000, MagicMock())]


def test_async_shard_writer_preserves_submission_order():
    """One consumer thread must keep tar entries in submission order."""
    written: list[int] = []
    with AsyncShardWriter(max_pending_bytes=64) as shard_writer:
        for i in range(50):
            shard_writer.submit(written.append, i, nbytes=32)
    assert written == list(range(50))


def test_async_shard_writer_enforces_byte_budget():
    """Queued payloads must not exceed the configured byte budget."""
    first_write_started = threading.Event()
    release_first_write = threading.Event()
    two_items_submitted = threading.Event()

    def write(index: int) -> None:
        if index == 0:
            first_write_started.set()
            release_first_write.wait()

    def submit_items(shard_writer: AsyncShardWriter) -> None:
        for i in range(50):
            shard_writer.submit(write, i, nbytes=32)
            if i == 1:
                two_items_submitted.set()

    with AsyncShardWriter(max_pending_bytes=64) as shard_writer:
        producer = threading.Thread(target=submit_items, args=(shard_writer,))
        producer.start()
        try:
            assert first_write_started.wait(timeout=30)
            assert two_items_submitted.wait(timeout=30)
            with shard_writer._space:
                assert shard_writer._pending_bytes == 64
        finally:
            release_first_write.set()
            producer.join(timeout=30)
        assert not producer.is_alive()


def test_async_shard_writer_close_reports_writer_error():
    """A failed write must surface on the producer instead of exiting cleanly."""
    shard_writer = AsyncShardWriter()
    cause = OSError("disk full")

    def boom(_):
        raise cause

    shard_writer.submit(boom, "frame", nbytes=8)
    with pytest.raises(RuntimeError) as excinfo:
        shard_writer.close()
    assert excinfo.value.__cause__ is cause


def test_async_shard_writer_rejects_submit_after_close():
    """Submitting after close() must fail loudly rather than drop the write."""
    shard_writer = AsyncShardWriter()
    shard_writer.close()
    with pytest.raises(RuntimeError, match="closed"):
        shard_writer.submit(print, nbytes=8)


def test_async_shard_writer_accepts_payload_larger_than_budget():
    """An oversized payload must still be written, not deadlock on backpressure."""
    written: list[str] = []
    with AsyncShardWriter(max_pending_bytes=16) as shard_writer:
        shard_writer.submit(written.append, "logits", nbytes=1 << 30)
        shard_writer.submit(written.append, "labels", nbytes=8)
    assert written == ["logits", "labels"]


def test_async_shard_writer_body_error_is_not_replaced_by_write_error():
    """When the loop itself fails, its exception must survive the drain."""
    with pytest.raises(ValueError, match="frame decode"):
        with AsyncShardWriter() as shard_writer:
            shard_writer.submit(MagicMock(side_effect=OSError("disk full")), nbytes=8)
            raise ValueError("frame decode")


def test_run_mask2former_segmentation_flushes_writes_before_returning():
    """Writes must reach the store before the function returns, i.e. before finalize()."""
    estimator, writer, camera_model_parameters, camera_sensor, handles = _segmentation_mocks(
        np.zeros((4, 4), dtype=np.uint8)
    )
    with patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None):
        _run_serial_mask2former_segmentation(
            estimator,
            writer,
            camera_id="cam1",
            camera_model_parameters=camera_model_parameters,
            camera_sensor=camera_sensor,
            timestamped_image_frame_handles=handles,
            backend=MagicMock(),
            visualize=False,
            has_ego_mask=False,
        )
    writer.store_semantic_segmentation.assert_called_once()


def test_run_mask2former_segmentation_accounts_for_all_image_bands():
    """The pending-byte budget must include every band in the queued image."""
    estimator, writer, camera_model_parameters, camera_sensor, handles = _segmentation_mocks(
        np.zeros((4, 4), dtype=np.uint8)
    )
    image = PILImage.fromarray(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB")
    estimator.predict.return_value.semantic_seg = image

    with (
        patch.object(AsyncShardWriter, "submit") as submit,
        patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None),
    ):
        _run_serial_mask2former_segmentation(
            estimator,
            writer,
            camera_id="cam1",
            camera_model_parameters=camera_model_parameters,
            camera_sensor=camera_sensor,
            timestamped_image_frame_handles=handles,
            backend=MagicMock(),
            visualize=False,
            has_ego_mask=False,
        )

    assert submit.call_args.kwargs["nbytes"] == image.width * image.height * 3


def test_run_segmentation_camera_frames_queues_owned_auxiliary_mask(tmp_path: Path) -> None:
    """Auxiliary PNG encoding must use the bounded writer with an owned buffer."""
    writer = MagicMock()
    writer.output_dir_path = tmp_path
    mask = np.full((4, 5), 255, dtype=np.uint8)
    mask_path = tmp_path / "extension" / "masks" / "cam1" / "000000.png"
    output = SegmentationFrameOutput(
        semantic_seg=PILImage.fromarray(np.zeros((4, 5), dtype=np.uint8), mode="P"),
        auxiliary_mask=mask,
        auxiliary_mask_path=mask_path,
    )
    handle = MagicMock()

    with patch.object(AsyncShardWriter, "submit") as submit:
        _run_segmentation_camera_frames(
            writer=writer,
            camera_id="cam1",
            timestamped_image_frame_handles=[(1000, handle)],
            semantic_metadata={},
            visualize=False,
            process_frame=lambda *_args: output,
        )

    mask_call = next(call for call in submit.call_args_list if call.args[0] is save_auxiliary_mask)
    assert mask_call.args[1] == mask_path
    np.testing.assert_array_equal(mask_call.args[2], mask)
    assert mask_call.args[2] is not mask
    assert mask_call.kwargs["nbytes"] == mask.nbytes


def test_save_auxiliary_mask_does_not_publish_partial_png(tmp_path: Path) -> None:
    """A failed PNG encode should never expose a partial final mask or leave its temporary file."""
    mask_path = tmp_path / "masks" / "000000.png"
    image = MagicMock()

    def fail_after_partial_write(stream: BinaryIO, *, format: str) -> None:
        assert format == "PNG"
        stream.write(b"partial")
        raise OSError("disk full")

    image.save.side_effect = fail_after_partial_write
    with (
        patch("apps.av.aux_gen.shared_segmentation.PILImage.fromarray", return_value=image),
        pytest.raises(RuntimeError, match="Could not write auxiliary mask"),
    ):
        save_auxiliary_mask(mask_path, np.zeros((2, 3), dtype=np.uint8))

    assert not mask_path.exists()
    assert list(mask_path.parent.iterdir()) == []


@pytest.mark.parametrize("name", ["000000.png", "000000.rle.npz"])
def test_save_auxiliary_mask_refuses_to_clobber_either_format(tmp_path: Path, name: str) -> None:
    """An existing mask raises FileExistsError, not the RuntimeError used for write failures."""
    mask_path = tmp_path / "masks" / name
    mask = np.array([[0, 255, 255], [7, 0, 255]], dtype=np.uint8)
    save_auxiliary_mask(mask_path, mask)
    before = mask_path.read_bytes()

    with pytest.raises(FileExistsError, match=name):
        save_auxiliary_mask(mask_path, np.zeros_like(mask))

    assert mask_path.read_bytes() == before
    assert [path.name for path in mask_path.parent.iterdir()] == [name]


def test_save_auxiliary_mask_writes_rle_for_rle_paths(tmp_path: Path) -> None:
    """An .rle.npz destination gets run-length encoded runs instead of a PNG."""
    mask_path = tmp_path / "masks" / "000000.rle.npz"
    mask = np.array([[0, 255, 255], [7, 0, 255]], dtype=np.uint8)

    save_auxiliary_mask(mask_path, mask)

    np.testing.assert_array_equal(rle_to_mask_image(read_pixel_mask_rle(mask_path)), mask)
    assert [path.name for path in mask_path.parent.iterdir()] == ["000000.rle.npz"]
    with pytest.raises(FileExistsError):
        save_auxiliary_mask(mask_path, mask)


@pytest.mark.parametrize(("mask_format", "suffix"), [("png", ".png"), ("rle", ".rle.npz")])
def test_shared_segmentation_names_auxiliary_masks_by_format(mask_format: PixelMaskFormat, suffix: str) -> None:
    mask = np.ones((1, 1), dtype=np.uint8)
    client = MagicMock(worker_id=2)
    client.resolve.return_value.outputs = {"extension_mask": mask}
    pending = MagicMock()
    pending.device_frame.request.request_id = 0
    pending.vis_path = None
    processor = SharedSegmentationFrameProcessor(
        stuff_colors=np.zeros((1, 3), dtype=np.uint8),
        processor_inputs=(),
        client=client,
        include_mask2former=False,
        auxiliary_outputs=AuxiliarySegmentationOutputs(
            processor_name="extension",
            mask_output="extension_mask",
            mask_root=Path("/output/extension"),
            mask_format=mask_format,
        ),
        auxiliary_sample_indices=frozenset({0}),
        camera_id="camera_front",
        camera_frame_range_start=10,
    )

    result = processor.resolve(pending)

    assert result.auxiliary_mask_path == Path(f"/output/extension/camera_front/000010{suffix}")


def test_auxiliary_outputs_reject_unknown_mask_formats() -> None:
    with pytest.raises(ValueError, match="mask_format must be one of"):
        AuxiliarySegmentationOutputs(
            processor_name="extension",
            mask_output="extension_mask",
            mask_root=Path("/output/extension"),
            mask_format="jpeg",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "sampled,has_mask,save_frame",
    [
        (False, False, None),
        (False, True, None),
        (True, False, None),
        (True, True, None),
        (True, True, False),
        (True, True, True),
    ],
)
def test_shared_segmentation_requires_mask_for_sampled_frames(
    sampled: bool, has_mask: bool, save_frame: bool | None
) -> None:
    """Sampled frames require a mask; existing mask handling stays unchanged."""
    mask = np.ones((1, 1), dtype=np.uint8)
    client = MagicMock(worker_id=2)
    client.resolve.return_value.outputs = {SEMANTIC_LABELS_OUTPUT: np.zeros_like(mask)}
    if has_mask:
        client.resolve.return_value.outputs["extension_mask"] = mask
    pending = MagicMock()
    pending.device_frame.request.request_id = 0
    pending.vis_path = None
    processor = SharedSegmentationFrameProcessor(
        stuff_colors=np.zeros((1, 3), dtype=np.uint8),
        processor_inputs=(),
        client=client,
        include_mask2former=save_frame is None,
        auxiliary_outputs=AuxiliarySegmentationOutputs(
            processor_name="extension",
            mask_output="extension_mask",
            mask_root=Path("/output/extension"),
            active_label_ids={"camera_front": {10: (7,)}},
            mask_frames=None if save_frame is None else ({"camera_front": frozenset({10})} if save_frame else {}),
        ),
        auxiliary_sample_indices=frozenset({0}) if sampled else frozenset(),
        camera_id="camera_front",
        camera_frame_range_start=10,
    )
    processor(0, 42, mask[..., None], None)
    assert client.submit.call_args.kwargs["frame"] == DeviceFrameContext(2, 0, "camera_front", 42, (7,))
    assert ("extension" in client.submit.call_args.kwargs["enabled_processors"]) is sampled
    if sampled and not has_mask:
        with pytest.raises(RuntimeError, match="Sampled frame omitted auxiliary mask output: extension_mask"):
            processor.resolve(pending)
    else:
        result = processor.resolve(pending)
        keep = has_mask and save_frame is not False
        assert result.auxiliary_mask is (mask if keep else None)
        assert result.auxiliary_mask_path == (Path("/output/extension/camera_front/000010.png") if keep else None)


def test_shared_segmentation_delegates_statistics_to_the_extension() -> None:
    """Per-frame counters collapse into one extension-owned camera record."""

    class FakeStatistics:
        def __init__(self) -> None:
            self.totals = 0

        def accumulate(self, statistics: np.ndarray) -> None:
            self.totals += int(statistics.sum())

        def camera_record(self, camera_id: str) -> dict[str, object]:
            return {"camera_id": camera_id, "totals": self.totals}

    processor = SharedSegmentationFrameProcessor(
        stuff_colors=np.zeros((1, 3), dtype=np.uint8),
        processor_inputs=(),
        client=MagicMock(),
        auxiliary_outputs=AuxiliarySegmentationOutputs(
            processor_name="extension",
            mask_output="extension_mask",
            mask_root=Path("/output/extension"),
            statistics_output="extension_stats",
            create_statistics=FakeStatistics,
        ),
        auxiliary_sample_indices=frozenset({0, 1}),
        camera_id="camera_front",
    )

    processor._accumulate_auxiliary_statistics({"extension_stats": np.asarray([10, 2, 30], dtype=np.int32)})
    processor._accumulate_auxiliary_statistics({"extension_stats": np.asarray([0, 1, 5], dtype=np.int32)})

    assert processor.auxiliary_camera_statistics() == {"camera_id": "camera_front", "totals": 48}


def test_auxiliary_only_factory_never_initializes_mask2former_or_sam2() -> None:
    auxiliary = MagicMock()
    auxiliary.return_value.name = "extension"
    auxiliary.output_specs.return_value = (DeviceFrameOutputSpec("extension_mask", (3, 4), torch.uint8),)
    factory = SegmentationDeviceFramePipelineFactory(
        estimate_logits=False,
        enable_trt=True,
        include_sam2=False,
        include_mask2former=False,
        auxiliary_processor=auxiliary,
    )
    with (
        patch("apps.av.aux_gen.estimators.Mask2FormerSegmentationEstimator") as mask2former,
        patch("apps.av.aux_gen.estimators.PromptlessSAM2EgoMaskEstimator") as sam2,
    ):
        pipeline = factory((4, 3))
        factory((8, 6))
    mask2former.assert_not_called()
    sam2.assert_not_called()
    auxiliary.assert_called_once_with(semantic_class_names=())
    assert list(pipeline.processors) == ["extension"]
    assert [spec.name for spec in factory.output_specs((4, 3), num_classes=0)] == ["extension_mask"]


def test_auxiliary_only_skips_unselected_decode_and_semantic_storage(tmp_path: Path) -> None:
    writer = MagicMock()
    writer.output_dir_path = tmp_path
    handles = [MagicMock() for _ in range(4)]
    labels = np.asarray([[0, 7], [255, 7]], dtype=np.uint8)
    process = MagicMock(
        return_value=SegmentationFrameOutput(
            auxiliary_mask=labels,
            auxiliary_mask_path=tmp_path / "labels" / "000002.png",
        )
    )
    with patch.object(AsyncShardWriter, "submit") as submit:
        _run_segmentation_camera_frames(
            writer=writer,
            camera_id="camera",
            semantic_metadata=None,
            visualize=False,
            timestamped_image_frame_handles=[(100 + i, handle) for i, handle in enumerate(handles)],
            process_frame=process,
            selected_frame_indices=frozenset({2}),
        )
    assert [handle.get_data.call_count for handle in handles] == [0, 0, 1, 0]
    assert process.call_args.args[:2] == (2, 102)
    writer.store_semantic_meta.assert_not_called()
    writer.store_semantic_segmentation.assert_not_called()
    submit.assert_called_once()
    assert submit.call_args.args[0] is save_auxiliary_mask
    np.testing.assert_array_equal(submit.call_args.args[2], labels)
    assert submit.call_args.args[2] is not labels


def test_auxiliary_only_does_not_merge_semantic_archives(tmp_path: Path) -> None:
    with patch("apps.av.aux_gen.ncore_aux_data._merge_zarr_itar_files") as merge:
        assert _merge_mask2former_outputs(tmp_path, ["camera"], "clip", False, include_mask2former=False) is None
    merge.assert_not_called()


def test_shared_segmentation_requires_statistics_alongside_an_auxiliary_mask() -> None:
    """A missing counters buffer must fail loudly instead of writing zeros."""
    processor = SharedSegmentationFrameProcessor(
        stuff_colors=np.zeros((1, 3), dtype=np.uint8),
        processor_inputs=(),
        client=MagicMock(),
        auxiliary_outputs=AuxiliarySegmentationOutputs(
            processor_name="extension",
            mask_output="extension_mask",
            mask_root=Path("/output/extension"),
            statistics_output="extension_stats",
            create_statistics=MagicMock(),
        ),
        auxiliary_sample_indices=frozenset({0}),
        camera_id="camera_front",
    )

    with pytest.raises(RuntimeError, match="without its statistics output"):
        processor._accumulate_auxiliary_statistics({})


def test_run_mask2former_segmentation_propagates_store_failure():
    """A store failure must escape, so parallel workers exit non-zero."""
    estimator, writer, camera_model_parameters, camera_sensor, handles = _segmentation_mocks(
        np.zeros((4, 4), dtype=np.uint8)
    )
    writer.store_semantic_segmentation.side_effect = OSError("disk full")
    with patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None):
        with pytest.raises(RuntimeError, match="async shard write failed"):
            _run_serial_mask2former_segmentation(
                estimator,
                writer,
                camera_id="cam1",
                camera_model_parameters=camera_model_parameters,
                camera_sensor=camera_sensor,
                timestamped_image_frame_handles=handles,
                backend=MagicMock(),
                visualize=False,
                has_ego_mask=False,
            )


def test_run_mask2former_segmentation_copies_labels_before_submit():
    """PILImage.fromarray aliases the estimator's label buffer, so the submitted image must be a copy.

    Two frames, with the writer thread held until the second frame has overwritten
    the shared buffer: without the copy, frame one's queued image would be encoded
    after the overwrite and the wrong labels would be stored.
    """
    labels = np.zeros((4, 4), dtype=np.uint8)
    estimator, writer, camera_model_parameters, camera_sensor, _ = _segmentation_mocks(labels)
    buffer_overwritten = threading.Event()
    frames = itertools.count()
    stored_maxima: list[int] = []

    def predict(*_args, **_kwargs):
        if next(frames):  # the second frame reuses the same buffer
            labels[:] = 7
            buffer_overwritten.set()
        return MagicMock(semantic_seg=PILImage.fromarray(labels, mode="P"), semantic_seg_logits=None)

    def store(_camera_id, _timestamp, image, _fmt):
        assert buffer_overwritten.wait(timeout=30)
        stored_maxima.append(int(np.asarray(image).max()))

    estimator.predict.side_effect = predict
    writer.store_semantic_segmentation.side_effect = store
    with patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None):
        _run_serial_mask2former_segmentation(
            estimator,
            writer,
            camera_id="cam1",
            camera_model_parameters=camera_model_parameters,
            camera_sensor=camera_sensor,
            timestamped_image_frame_handles=[(1000, MagicMock()), (2000, MagicMock())],
            backend=MagicMock(),
            visualize=False,
            has_ego_mask=False,
        )
    assert stored_maxima == [0, 7]


def test_run_mask2former_segmentation_copies_reused_float16_logits_before_submit():
    """A contiguous float16 producer buffer must not alias queued logits."""
    labels = np.zeros((4, 4), dtype=np.uint8)
    logits = np.zeros((4, 4, 3), dtype=np.float16)
    estimator, writer, camera_model_parameters, camera_sensor, _ = _segmentation_mocks(labels, logits=logits)
    buffer_overwritten = threading.Event()
    frames = itertools.count()
    stored_maxima: list[int] = []

    def predict(*_args, **_kwargs):
        if next(frames):  # the second frame reuses the same buffer
            logits[:] = 7
            buffer_overwritten.set()
        return MagicMock(semantic_seg=PILImage.fromarray(labels, mode="P"), semantic_seg_logits=logits)

    def store(_camera_id, _timestamp, queued_logits):
        assert buffer_overwritten.wait(timeout=30)
        stored_maxima.append(int(queued_logits.max()))

    estimator.predict.side_effect = predict
    writer.store_semantic_logits.side_effect = store
    with patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None):
        _run_serial_mask2former_segmentation(
            estimator,
            writer,
            camera_id="cam1",
            camera_model_parameters=camera_model_parameters,
            camera_sensor=camera_sensor,
            timestamped_image_frame_handles=[(1000, MagicMock()), (2000, MagicMock())],
            backend=MagicMock(),
            visualize=False,
            has_ego_mask=False,
        )
    assert stored_maxima == [0, 7]


def test_store_semantic_logits_reuses_float16_input():
    """The real store method must not duplicate producer-owned float16 logits."""
    writer = AuxDataWriter.__new__(AuxDataWriter)
    base_group = MagicMock()
    logits = np.zeros((4, 4, 3), dtype=np.float16)

    with (
        patch.object(AuxDataWriter, "get_base_group", return_value=base_group),
        patch("nurec.utils.ncore_utils.nodes.Group", MagicMock),
        patch.object(AuxDataWriter, "_create_array") as create_array,
    ):
        writer.store_semantic_logits("cam1", 1000, logits)

    stored = create_array.call_args.args[2]
    assert stored is logits


def test_run_mask2former_segmentation_casts_logits_to_float16():
    """Logits are queued as float16: same stored values as the store's own cast, half the bytes."""
    logits = np.full((4, 4, 3), 0.5, dtype=np.float32)
    estimator, writer, camera_model_parameters, camera_sensor, handles = _segmentation_mocks(
        np.zeros((4, 4), dtype=np.uint8), logits=logits
    )
    with patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None):
        _run_serial_mask2former_segmentation(
            estimator,
            writer,
            camera_id="cam1",
            camera_model_parameters=camera_model_parameters,
            camera_sensor=camera_sensor,
            timestamped_image_frame_handles=handles,
            backend=MagicMock(),
            visualize=False,
            has_ego_mask=False,
        )
    stored = writer.store_semantic_logits.call_args.args[2]
    assert stored.dtype == np.float16
    np.testing.assert_array_equal(stored, logits.astype(np.float16))


@pytest.mark.parametrize("instances", [False, True])
def test_shared_host_worker_preserves_frame_order_and_writes_complete_outputs(tmp_path: Path, instances):
    resolution = (4, 3)
    output_specs = (
        DeviceFrameOutputSpec(SEMANTIC_LABELS_OUTPUT, (3, 4), torch.uint8),
        DeviceFrameOutputSpec(SEMANTIC_UNCERTAINTY_OUTPUT, (3, 4), torch.uint8),
        DeviceFrameOutputSpec(SAM2_MASK_OUTPUT, (3, 4), torch.uint8),
        DeviceFrameOutputSpec("extension_mask", (3, 4), torch.uint8),
    )
    shared_buffers = [
        DeviceFrameSharedBuffers.create(resolution, output_specs),
        DeviceFrameSharedBuffers.create(resolution, output_specs),
    ]
    ctx = multiprocessing.get_context("spawn")
    slot_queue = ctx.Queue(maxsize=2)
    request_queue: queue.Queue = queue.Queue(maxsize=2)
    result_queue = ctx.Queue(maxsize=2)
    error_queue: queue.Queue = queue.Queue()
    stop_event = DeviceFrameStopSignal.create(ctx)
    waiting = threading.Event()

    def wait(readers):
        waiting.set()
        return multiprocessing.connection.wait(readers)

    sequence_loader = MagicMock()
    sequence_loader.sequence_id = "sequence"
    camera_sensor = sequence_loader.get_camera_sensor.return_value
    camera_sensor.frames_count = 2
    camera_sensor.get_frames_timestamps_us.return_value = [100, 200]
    frame_handles = []
    for value in (1, 2):
        frame_handle = MagicMock()
        frame_handle.get_data.return_value.get_decoded_image.return_value = PILImage.fromarray(
            np.full((3, 4, 3), value, dtype=np.uint8)
        )
        frame_handles.append(frame_handle)
    camera_sensor.get_frame_handle.side_effect = frame_handles

    writer = MagicMock()
    writer.output_dir_path = tmp_path
    writer.store_base_name = "base"

    outputs = AuxiliarySegmentationOutputs(
        processor_name="extension",
        mask_output="extension_mask",
        mask_root=tmp_path / "masks",
        instance_output_root=tmp_path / "instances",
        instance_classes={"camera": ((7, "first"), (9, "second"))},
        instance_dataset_name="custom-dataset",
        instance_method="custom-method",
        instance_checkpoint="custom.pt",
        instance_colors={7: (1, 2, 3), 9: (4, 5, 6)},
        instance_camera_mask_input="extension_camera_mask",
    )
    original_submit = SharedDeviceFrameClient.submit
    original_resolve = SharedDeviceFrameClient.resolve

    def submit(client, **kwargs):
        # This fake service needs both semantic requests before completing either.
        # A recycled Queue slot can still be in its feeder after put() returns.
        if MASK2FORMER_PROCESSOR in kwargs["enabled_processors"]:
            assert slot_queue._reader.poll(_CAPACITY_WAIT_TIMEOUT_SECONDS), "Recycled slot was not delivered"
        return original_submit(client, **kwargs)

    def resolve(client, pending, **kwargs):
        result = original_resolve(client, pending, **kwargs)
        if instances and "extension" in pending.request.enabled_processors:
            result.outputs.update(
                instance_masks_packed=np.packbits(np.ones((1, 3, 4), dtype=bool)),
                instance_scores=np.ones(1),
                instance_classes=np.array([9]),
            )
        return result

    def respond() -> None:
        assert waiting.wait(_CAPACITY_WAIT_TIMEOUT_SECONDS), "Worker did not wait for capacity"
        for buffers in shared_buffers:
            slot_queue.put(buffers.slot)
        buffers_by_input_name = {buffers.slot.input_name: buffers for buffers in shared_buffers}
        for sample_request_id in range(2):
            request = request_queue.get(timeout=_CAPACITY_WAIT_TIMEOUT_SECONDS)
            assert request.request_id == sample_request_id
            assert request.enabled_processors == frozenset({SAM2_PROCESSOR})
            assert request.processor_inputs == ()
            buffers = buffers_by_input_name[request.slot.input_name]
            buffers.output_buffers[SAM2_MASK_OUTPUT].fill(request.request_id)
            result_queue.put(
                DeviceFrameResult(
                    request_id=request.request_id,
                    error=None,
                    output_names=(SAM2_MASK_OUTPUT,),
                )
            )

        requests = [request_queue.get(timeout=_CAPACITY_WAIT_TIMEOUT_SECONDS) for _ in range(2)]
        assert [request.request_id for request in requests] == [0, 1]
        for request in requests:
            assert request.enabled_processors == frozenset(
                {MASK2FORMER_PROCESSOR, "extension"} if instances else {MASK2FORMER_PROCESSOR}
            )
            assert len(request.processor_inputs) == (2 if instances else 1)
            assert [descriptor.name for descriptor in request.processor_inputs] == (
                [CAMERA_MASK_INPUT, "extension_camera_mask"] if instances else [CAMERA_MASK_INPUT]
            )
            for descriptor in request.processor_inputs:
                generated_mask = DeviceFrameSharedArray.attach(descriptor)
                try:
                    assert generated_mask.array.dtype == np.bool_
                    np.testing.assert_array_equal(
                        generated_mask.array,
                        np.ones((3, 4), dtype=np.bool_),
                    )
                finally:
                    generated_mask.close()
            buffers = buffers_by_input_name[request.slot.input_name]
            buffers.output_buffers[SEMANTIC_LABELS_OUTPUT].fill(request.request_id)
            buffers.output_buffers[SEMANTIC_UNCERTAINTY_OUTPUT].fill(request.request_id)
            buffers.output_buffers["extension_mask"].fill(0)
        for request in reversed(requests):
            result_queue.put(
                DeviceFrameResult(
                    request_id=request.request_id,
                    error=None,
                    output_names=(SEMANTIC_LABELS_OUTPUT, SEMANTIC_UNCERTAINTY_OUTPUT, "extension_mask")
                    if instances
                    else (SEMANTIC_LABELS_OUTPUT, SEMANTIC_UNCERTAINTY_OUTPUT),
                )
            )

    responder_errors: list[BaseException] = []

    def checked_respond():
        try:
            respond()
        except BaseException as error:
            responder_errors.append(error)
            stop_event.set()  # Wake the host if the fake service fails.

    responder = threading.Thread(target=checked_respond)
    responder.start()
    try:
        with (
            patch.object(SharedDeviceFrameClient, "submit", submit),
            patch.object(SharedDeviceFrameClient, "resolve", resolve),
            patch("apps.av.aux_gen.device_frame_service.wait_for_connections", side_effect=wait),
            patch("apps.av.aux_gen.ncore_aux_data.time.sleep", side_effect=AssertionError("Unexpected sleep")),
            patch(
                "apps.av.aux_gen.ncore_aux_data._open_worker_sequence",
                return_value=(MagicMock(), sequence_loader),
            ),
            patch("apps.av.aux_gen.ncore_aux_data.sequence_loader_shard_info", return_value=("base", 0, 1)),
            patch("apps.av.aux_gen.ncore_aux_data.AuxDataWriter", return_value=writer),
            patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None),
            patch("apps.av.aux_gen.ncore_aux_data.is_dark_image", return_value=False),
            patch(
                "apps.av.aux_gen.ncore_aux_data._run_segmentation_camera_frames",
                wraps=_run_segmentation_camera_frames,
            ) as run_camera_frames,
        ):
            _segmentation_host_worker(
                _SegmentationHostWorkerConfig(
                    worker_id=0,
                    loader_payload=MagicMock(spec=LoaderWorkerPayload),
                    zarr_store_type="itar",
                    output_path=MagicMock(),
                    camera_id="camera",
                    camera_frame_range=range(2),
                    resolution=resolution,
                    visualize=True,
                    slot_queue=slot_queue,
                    sam2_sample_indices=(0, 1),
                    auxiliary_outputs=outputs if instances else None,
                    auxiliary_sample_indices=(0, 1) if instances else (),
                    ego_mask_aggregation_method="majority",
                    request_queue=request_queue,
                    result_queue=result_queue,
                    error_queue=error_queue,
                    stop_event=stop_event,
                ),
                _SegmentationHostWorkerReady(
                    semantic_metadata={
                        "resolution": list(resolution),
                        "dataset_name": "test",
                        "method": "mask2former",
                        "pretrained_checkpoint": "test.pth",
                        "stuff_classes": ["background", "foreground"],
                        "stuff_colors": [[0, 0, 0], [255, 255, 255]],
                    },
                    sam2_metadata={
                        "dataset_name": "test",
                        "method": "sam2",
                        "pretrained_checkpoint": "sam2.pt",
                    },
                    auxiliary_camera_stats=None,
                ),
            )
        run_camera_frames.assert_called_once()
        responder.join(timeout=_CAPACITY_WAIT_TIMEOUT_SECONDS)

        assert not stop_event.is_set()
        assert error_queue.empty()
        assert slot_queue.qsize() == 2

        assert [call.args[1] for call in writer.store_semantic_segmentation.call_args_list] == [100, 200]
        stored_labels = [np.asarray(call.args[2]) for call in writer.store_semantic_segmentation.call_args_list]
        np.testing.assert_array_equal(stored_labels[0], np.zeros((3, 4), dtype=np.uint8))
        np.testing.assert_array_equal(stored_labels[1], np.ones((3, 4), dtype=np.uint8))
        first_visualization = np.asarray(PILImage.open(tmp_path / "seg_logits/camera/base/100.png"))
        second_visualization = np.asarray(PILImage.open(tmp_path / "seg_logits/camera/base/200.png"))
        np.testing.assert_array_equal(first_visualization, np.zeros((3, 4, 3), dtype=np.uint8))
        np.testing.assert_array_equal(second_visualization, np.full((3, 4, 3), 128, dtype=np.uint8))
        first_uncertainty = np.asarray(PILImage.open(tmp_path / "seg_logits/camera/base/100_uncertainty_mask.png"))
        second_uncertainty = np.asarray(PILImage.open(tmp_path / "seg_logits/camera/base/200_uncertainty_mask.png"))
        np.testing.assert_array_equal(first_uncertainty, np.zeros((3, 4), dtype=np.uint8))
        np.testing.assert_array_equal(second_uncertainty, np.full((3, 4), 255, dtype=np.uint8))
        assert [call.args[1] for call in writer.store_egomask.call_args_list] == [100, 200, 0]
        stored_ego_masks = [np.asarray(call.args[2]) for call in writer.store_egomask.call_args_list]
        np.testing.assert_array_equal(stored_ego_masks[0], np.zeros((3, 4), dtype=np.uint8))
        np.testing.assert_array_equal(stored_ego_masks[1], np.ones((3, 4), dtype=np.uint8))
        np.testing.assert_array_equal(stored_ego_masks[2], np.ones((3, 4), dtype=np.uint8))
        writer.store_egomask_meta.assert_called_once()
        assert writer.finalize.call_args_list == [call()] * (2 if instances else 1)
        if instances:
            writer.store_object_instance_meta.assert_called_once_with(
                "camera",
                [4, 3],
                "custom-dataset",
                "custom-method",
                "custom.pt",
                ["first", "second"],
                [[1, 2, 3], [4, 5, 6]],
            )
            assert writer.store_object_instance_segmentation.call_count == 2
            for stored in writer.store_object_instance_segmentation.call_args_list:
                np.testing.assert_array_equal(stored.args[2], np.array([255, 240], dtype=np.uint8))
                np.testing.assert_array_equal(stored.args[-1], [1])
        else:
            writer.store_object_instance_meta.assert_not_called()
    finally:
        stop_event.set()
        responder.join(timeout=_CAPACITY_WAIT_TIMEOUT_SECONDS)
        for buffers in shared_buffers:
            buffers.close()
        stop_event.close()
        for channel in (slot_queue, result_queue):
            channel.close()
            channel.join_thread()
        if responder_errors:
            raise responder_errors[0]


def test_shared_host_worker_finalizes_partial_writer_after_failure() -> None:
    sequence_loader = MagicMock(sequence_id="sequence")
    camera_sensor = sequence_loader.get_camera_sensor.return_value
    camera_sensor.frames_count = 0
    camera_sensor.get_frames_timestamps_us.return_value = []
    writer = MagicMock()
    error_queue: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    with (
        patch(
            "apps.av.aux_gen.ncore_aux_data._open_worker_sequence",
            return_value=(MagicMock(), sequence_loader),
        ),
        patch("apps.av.aux_gen.ncore_aux_data.sequence_loader_shard_info", return_value=("base", 0, 1)),
        patch("apps.av.aux_gen.ncore_aux_data.AuxDataWriter", return_value=writer),
        patch("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", return_value=None),
        patch(
            "apps.av.aux_gen.ncore_aux_data._run_segmentation_camera_frames",
            side_effect=RuntimeError("inference failed"),
        ),
        pytest.raises(RuntimeError, match="inference failed"),
    ):
        _segmentation_host_worker(
            _SegmentationHostWorkerConfig(
                worker_id=0,
                loader_payload=MagicMock(spec=LoaderWorkerPayload),
                zarr_store_type="itar",
                output_path=Path("."),
                camera_id="camera",
                camera_frame_range=range(0),
                resolution=(4, 3),
                visualize=False,
                slot_queue=queue.Queue(),
                sam2_sample_indices=(),
                ego_mask_aggregation_method="majority",
                request_queue=queue.Queue(),
                result_queue=queue.Queue(),
                error_queue=error_queue,
                stop_event=stop_event,
            ),
            _SegmentationHostWorkerReady(
                semantic_metadata={
                    "resolution": [4, 3],
                    "dataset_name": "test",
                    "method": "mask2former",
                    "pretrained_checkpoint": "test.pth",
                    "stuff_classes": ["background"],
                    "stuff_colors": [[0, 0, 0]],
                },
                sam2_metadata=None,
                auxiliary_camera_stats=None,
            ),
        )

    assert stop_event.is_set()
    assert error_queue.get_nowait()[0] == "camera"
    writer.finalize.assert_called_once_with()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-resident estimator path requires a GPU")
@pytest.mark.parametrize(
    "backend,estimate_logits",
    [
        ("tensorrt", True),
        ("tensorrt_without_labels", True),
        ("pytorch", True),
        ("tensorrt_lowres", True),
        ("tensorrt_lowres", False),
    ],
)
def test_mask2former_device_inference_keeps_outputs_on_cuda(backend: str, estimate_logits: bool) -> None:
    height, width, num_classes = 8, 16, 20
    classes = ["building", "egocar", *(f"class{i}" for i in range(2, num_classes))]
    captured_inputs = []
    engine_labels = backend == "tensorrt"
    lowres = backend == "tensorrt_lowres"
    winners = (torch.arange(height * width, device="cuda") % num_classes).reshape(height, width)
    class_logits = torch.zeros((num_classes, height, width), device="cuda").scatter_(0, winners[None], 1000.0)
    lowres_logits = class_logits[:, ::2, ::2].contiguous()
    expected_labels = winners.to(torch.uint8)
    if lowres:
        upsampled = torch.empty_like(class_logits)
        _native.upsample_logits_out(lowres_logits, upsampled)
        expected_labels, _, _ = mask2former_postprocess(upsampled, None, 0, False)
    lowres_output = SimpleNamespace(name="seg_logits_lowres", numpy_shape=(1, *lowres_logits.shape))

    class FakeDevicePredictor:
        inputs = [MagicMock(device=torch.empty(18, dtype=torch.uint8, device="cuda"))]
        outputs = (
            [lowres_output, SimpleNamespace(name="backbone_feats")]
            if lowres
            else [
                SimpleNamespace(name=name)
                for name in ("seg_logits", "pred_sem_seg", "backbone_feats")
                if engine_labels or name != "pred_sem_seg"
            ]
        )
        max_batch_size = 1
        _input_shape = [3, height, width]
        dataset_meta = {"classes": classes}
        cfg = MagicMock(trt_settings=MagicMock(backbone_feats_shape=(0,)))

        def infer_device(self, image, stream):
            assert image.device.type == "cuda"
            logits = class_logits.clone()
            labels = winners.to(torch.int8)[None]
            backbone = torch.empty(0, device="cuda")
            if lowres:
                return [lowres_logits.clone().reshape(-1), backbone]
            if not engine_labels:
                return [logits.reshape(-1), backbone]
            return [logits.reshape(-1), labels.reshape(-1), backbone]

    class FakePyTorchPredictor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros((), device="cuda"))
            self.cfg = MagicMock(
                test_pipeline=[
                    {
                        "type": "Resize",
                        "scale": (width * 2, height * 2),
                        "keep_ratio": False,
                    }
                ]
            )

        def data_preprocessor(self, data, *, training):
            assert not training
            captured_inputs.append(data["inputs"][0].clone())
            return {
                "inputs": torch.stack(data["inputs"]),
                "data_samples": data["data_samples"],
            }

        def predict(self, inputs, data_samples):
            assert inputs.device.type == "cuda"
            assert data_samples[0].metainfo["ori_shape"] == (height, width)
            prediction = MagicMock()
            prediction.seg_logits.data = class_logits.clone()
            prediction.pred_sem_seg.data = winners.to(torch.uint8)[None]
            prediction.backbone_feats = None
            return [prediction]

        def test_step(self, data):
            preprocessed = self.data_preprocessor(data, training=False)
            return self.predict(preprocessed["inputs"], preprocessed["data_samples"])

    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    estimator.predictor = FakeDevicePredictor() if backend != "pytorch" else FakePyTorchPredictor()
    estimator.resolution = [width, height]
    estimator.stuff_classes = classes
    estimator.estimate_logits = estimate_logits
    estimator.output_uncertainty_mask = False
    estimator.name = MASK2FORMER_PROCESSOR

    stream = torch.cuda.Stream()
    image = torch.zeros((1, 3, height, width), dtype=torch.uint8, device="cuda")
    labels_out = torch.empty((height, width), dtype=torch.uint8, device="cuda")
    logits_out = torch.empty((height, width, num_classes), dtype=torch.float16, device="cuda")
    ego_mask = torch.zeros((height, width), dtype=torch.bool, device="cuda")
    ego_mask[0, 0] = True
    backend_type_patch: Any = (
        patch("mmseg.models.BaseSegmentor", FakePyTorchPredictor)
        if backend == "pytorch"
        else patch("mmseg.apis.inference.Mask2formerInferencer", FakeDevicePredictor)
    )
    with (
        backend_type_patch,
        patch.object(_native, "mask2former_postprocess_out", wraps=_native.mask2former_postprocess_out) as native,
    ):
        estimator.process_device(
            image,
            outputs={
                SEMANTIC_LABELS_OUTPUT: labels_out,
                **({SEMANTIC_LOGITS_OUTPUT: logits_out} if estimate_logits else {}),
            },
            processor_inputs={CAMERA_MASK_INPUT: ego_mask},
            stream=stream,
            frame=DeviceFrameContext(0, 0, "", 0, ()),
        )
    stream.synchronize()

    expected_labels[0, 0] = 1
    torch.testing.assert_close(labels_out, expected_labels)
    if estimate_logits:
        torch.testing.assert_close(logits_out[0, 0], torch.eye(num_classes, dtype=torch.float16, device="cuda")[1])
    assert native.call_count == int(estimate_logits)
    if estimate_logits:
        assert (native.call_args.args[1] is None) == (backend in ("tensorrt_without_labels", "tensorrt_lowres"))
    if backend == "pytorch":
        assert captured_inputs[0].shape == (3, height * 2, width * 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-resident estimator path requires a GPU")
def test_mask2former_host_inference_delegates_to_device_path() -> None:
    height, width, num_classes = 2, 3, 3
    predictor = MagicMock()
    predictor.inputs = [MagicMock(device=torch.empty(18, dtype=torch.uint8, device="cuda"))]
    predictor.max_batch_size = 1
    predictor._input_shape = [3, height, width]

    estimator = Mask2FormerSegmentationEstimator.__new__(Mask2FormerSegmentationEstimator)
    estimator.predictor = predictor
    estimator.resolution = [width, height]
    estimator.stuff_classes = ["building", "egocar", "road"]
    estimator.estimate_logits = True
    estimator.estimate_dinov2_feats = False
    estimator.output_uncertainty_mask = False
    captured_inputs = []

    def infer_device(image_bgr_nchw, ego_mask, stream):
        captured_inputs.append(image_bgr_nchw.clone())
        assert ego_mask is not None
        assert isinstance(stream, torch.cuda.Stream)
        labels = torch.full((height, width), 2, dtype=torch.uint8, device="cuda")
        labels[ego_mask] = 1
        logits = torch.full((num_classes, height, width), 3, dtype=torch.float32, device="cuda")
        return labels, logits, None, torch.zeros((height, width), dtype=torch.bool, device="cuda")

    image_rgb = np.empty((height, width, 3), dtype=np.uint8)
    image_rgb[..., 0] = 30
    image_rgb[..., 1] = 20
    image_rgb[..., 2] = 10
    ego_mask = np.zeros((height, width), dtype=bool)
    ego_mask[0, 0] = True
    with (
        patch(
            "apps.av.aux_gen.estimators.mmseg.apis.get_model_device_input_spec",
            return_value=((1, 3, height, width), torch.uint8, torch.device("cuda")),
        ),
        patch.object(estimator, "infer_device", side_effect=infer_device) as device_predict,
    ):
        result = estimator.predict(PILImage.fromarray(image_rgb), ego_mask=ego_mask)

    device_predict.assert_called_once()
    assert captured_inputs[0].shape == (1, 3, height, width)
    assert captured_inputs[0].device.type == "cuda"
    torch.testing.assert_close(
        captured_inputs[0][0, 0],
        torch.full((height, width), 10, dtype=torch.uint8, device="cuda"),
    )
    torch.testing.assert_close(
        captured_inputs[0][0, 2],
        torch.full((height, width), 30, dtype=torch.uint8, device="cuda"),
    )
    expected_labels = np.full((height, width), 2, dtype=np.uint8)
    expected_labels[0, 0] = 1
    np.testing.assert_array_equal(np.asarray(result.semantic_seg), expected_labels)
    assert result.semantic_seg_logits is not None
    np.testing.assert_array_equal(
        result.semantic_seg_logits,
        np.full((height, width, num_classes), 3, dtype=np.float16),
    )
    assert result.semantic_dinov2_feats is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TensorRT device binding test requires CUDA")
@pytest.mark.parametrize("execute_v3", [False, True])
@pytest.mark.parametrize("enqueue_succeeds", [False, True])
def test_mask2former_device_inference_binds_request_tensor_directly(
    execute_v3: bool,
    enqueue_succeeds: bool,
) -> None:
    engine_input_device = torch.zeros(18, dtype=torch.float32, device="cuda")
    engine_input = MagicMock()
    engine_input.device = engine_input_device
    engine_input.device_ptr = engine_input_device.data_ptr()
    engine_input.name = "images"
    output_device = torch.empty(1, dtype=torch.float32, device="cuda")
    inferencer = object.__new__(Mask2formerInferencer)
    inferencer.max_batch_size = 1
    inferencer._input_shape = [3, 2, 3]
    inferencer.inputs = [engine_input]
    inferencer.outputs = [MagicMock(device=output_device)]
    inferencer.bindings = [engine_input.device_ptr, output_device.data_ptr()]
    inferencer.execute_v3 = execute_v3
    inferencer.context = MagicMock()
    inferencer.context.set_tensor_address.return_value = True
    inferencer.context.execute_async.return_value = enqueue_succeeds
    inferencer.context.execute_async_v3.return_value = enqueue_succeeds
    inferencer.trt_runtime = None
    inferencer.engine = None
    inferencer.stream = torch.cuda.Stream()

    image = torch.ones((1, 3, 2, 3), dtype=torch.float32, device="cuda")
    if enqueue_succeeds:
        outputs = inferencer.infer_device(image, torch.cuda.Stream())
        assert outputs[0] is output_device
    else:
        with pytest.raises(RuntimeError, match="failed to enqueue"):
            inferencer.infer_device(image, torch.cuda.Stream())
    assert torch.count_nonzero(engine_input_device).item() == 0
    if execute_v3:
        assert inferencer.context.set_tensor_address.call_args_list == [
            call("images", image.data_ptr()),
            call("images", engine_input.device_ptr),
        ]
        inferencer.context.execute_async_v3.assert_called_once()
        inferencer.context.execute_async.assert_not_called()
    else:
        inferencer.context.set_tensor_address.assert_not_called()
        inferencer.context.execute_async_v3.assert_not_called()
        inferencer.context.execute_async.assert_called_once()
        assert inferencer.context.execute_async.call_args.kwargs["bindings"] == [
            image.data_ptr(),
            output_device.data_ptr(),
        ]
        assert inferencer.bindings == [engine_input.device_ptr, output_device.data_ptr()]


@pytest.mark.parametrize(
    "range_args", [[], ["offset", "--sequence-duration-sec=0.4"], ["sensor-frames", "--main-sensor-id=cam"]]
)
def test_cli_forwards_auxiliary_segmentation(range_args) -> None:
    request = MagicMock()
    configure = MagicMock(return_value=request)
    command = build_ncore_aux_data_cli(configure_auxiliary_segmentation=configure)
    with patch("apps.av.aux_gen.ncore_aux_data.ncore_aux_data") as run:
        result = CliRunner().invoke(command, ["--output-dir=/tmp/unused", "--segmentation-backend=none", *range_args])
    assert result.exit_code == 0, result.output
    configure.assert_called_once()
    assert run.call_args.args[4] is request


class _PixelPredictor:
    """Encode frame pixels in outputs, including channel order and the supplied ego mask."""

    def __init__(self, name: str, logits: bool = False):
        self.name = name
        self.logits = logits
        self.resolution = [4, 3]

    def metadata(self) -> DeviceFrameProcessorMetadata:
        storage: dict[str, Any] = dict(dataset_name="test", method="pixels", pretrained_checkpoint="none")
        if self.name == MASK2FORMER_PROCESSOR:
            storage.update(
                resolution=self.resolution,
                stuff_classes=["background", "ego", "road"],
                stuff_colors=[[0, 0, 0], [255, 0, 0], [0, 255, 0]],
            )
        return _processor_metadata(storage)

    def output_specs(self, resolution):
        if self.name == "conditions":
            return ()
        if self.name == SAM2_PROCESSOR:
            return _sam2_output_specs(resolution)
        return _mask2former_output_specs(resolution, estimate_logits=self.logits, num_classes=3)

    def process_device(self, image_bgr_nchw, *, outputs, processor_inputs, stream, frame):
        with torch.cuda.stream(stream):
            blue, green, red = image_bgr_nchw[0].unbind()
            if self.name == SAM2_PROCESSOR:
                outputs[SAM2_MASK_OUTPUT].copy_(red > green)
            elif self.name == "conditions":
                return {"features": image_bgr_nchw[0, :, 0, 0].float()[None] + processor_inputs["prompt"]}
            else:
                labels = (blue + 2 * green + red) % 3
                mask = processor_inputs[CAMERA_MASK_INPUT]
                outputs[SEMANTIC_LABELS_OUTPUT].copy_(labels.masked_fill(mask, 1))
                if self.logits:
                    outputs[SEMANTIC_LOGITS_OUTPUT].copy_(
                        image_bgr_nchw[0].permute(1, 2, 0).masked_fill(mask[..., None], 0)
                    )

    def set_resolution(self, resolution):
        self.resolution = resolution

    def predict(self, image, *, vis_path=None, ego_mask=None):
        outputs = process_device_frame_from_host(
            self,
            np.asarray(image),
            input_spec=((1, 3, 3, 4), torch.uint8),
            device=torch.device("cuda"),
            frame=DeviceFrameContext(0, 0, "", 0, ()),
            processor_inputs={} if ego_mask is None else {CAMERA_MASK_INPUT: np.asarray(ego_mask, dtype=np.bool_)},
        )
        if self.name == SAM2_PROCESSOR:
            return outputs[SAM2_MASK_OUTPUT]
        return SegmentationFrameOutput(
            semantic_seg=labels_to_paletted_image(outputs[SEMANTIC_LABELS_OUTPUT]),
            semantic_seg_logits=outputs.get(SEMANTIC_LOGITS_OUTPUT),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Archive parity exercises CUDA transport")
@pytest.mark.parametrize("seg_logits", [False, True])
def test_segmentation_archives_match_with_pixel_predictors(
    tmp_path: Path, seg_logits: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three different samples exercise majority aggregation; unequal RGB channels and
    # spatial/frame variation expose channel swaps, reordered frames and stale slots.
    monkeypatch.setattr("apps.av.aux_gen.ncore_aux_data.get_camera_sensor_mask", lambda *_, **__: None)
    pixels = np.arange(12).reshape(3, 4)
    images = [
        np.stack((20 + 20 * ((pixels + frame) % 3), 30 + 2 * pixels, 80 - 3 * pixels + frame), axis=-1).astype(np.uint8)
        for frame in range(3)
    ]
    timestamps = [100, 200, 300]
    handles = []
    for image in images:
        handle = MagicMock()
        handle.get_data.return_value.get_decoded_image.return_value = PILImage.fromarray(image)
        handles.append(handle)
    frames: list[tuple[int, Any]] = list(zip(timestamps, handles))
    camera = "camera"
    sequence = MagicMock(sequence_id="sequence")
    sensor = sequence.get_camera_sensor.return_value
    sensor.frames_count = len(frames)
    sensor.get_frames_timestamps_us.return_value = timestamps
    sensor.get_frame_handle.side_effect = handles
    sensor.model_parameters.resolution = np.array([4, 3])
    semantic: Any = _PixelPredictor(MASK2FORMER_PROCESSOR, seg_logits)
    sam2: Any = _PixelPredictor(SAM2_PROCESSOR)
    conditions: Any = _PixelPredictor("conditions")
    condition_work = SharedImageConditions(
        factory=MagicMock(),
        cameras={
            camera: CameraImageConditionRequests(
                processor_name="conditions",
                output_names=("features",),
                inputs={0: {"prompt": np.array([[1], [2]], np.float32)}, 2: {"prompt": np.array([[3]], np.float32)}},
            )
        },
    )
    serial, shared = tmp_path / "serial", tmp_path / "shared"
    writer = AuxDataWriter(serial, "sequence", "sequence", 0, 1)
    try:
        run_egomask_estimation(sam2, writer, camera, sensor.model_parameters, frames)
        _run_serial_mask2former_segmentation(
            semantic,
            writer,
            camera,
            sensor.model_parameters,
            sensor,
            frames,
            backend=MagicMock(),
            has_ego_mask=True,
        )
    finally:
        writer.finalize()

    class ThreadProcess(threading.Thread):
        """Use the production coordinator in-process, including its exit-code checks."""

        exitcode: int | None = None

        def run(self):
            try:
                super().run()
            finally:
                self.exitcode = int(sys.exc_info()[0] is not None)

    def thread_pipe(*, duplex: bool) -> tuple[MagicMock, MagicMock]:
        assert not duplex
        pending: queue.Queue[Any] = queue.Queue(maxsize=1)
        received: list[Any] = []

        def poll(timeout: float) -> bool:
            try:
                received.append(pending.get(timeout=timeout))
                return True
            except queue.Empty:
                return False

        receiver = MagicMock()
        receiver.poll.side_effect = poll
        receiver.recv.side_effect = received.pop
        sender = MagicMock()
        sender.send.side_effect = pending.put
        return receiver, sender

    ctx = multiprocessing.get_context("spawn")
    stop = DeviceFrameStopSignal.create(ctx)
    monkeypatch.setattr("apps.av.aux_gen.ncore_aux_data.DeviceFrameStopSignal.create", lambda _: stop)
    condition_results: list[tuple[str, int, dict[str, np.ndarray]]] = []
    manager = SimpleNamespace(list=lambda: condition_results, shutdown=condition_results.clear)
    context = MagicMock(
        Queue=ctx.Queue,
        Pipe=thread_pipe,
        Event=threading.Event,
        Process=MagicMock(side_effect=ThreadProcess),
        Manager=lambda: manager,
    )
    pipeline = DeviceFramePipeline(
        input_spec=((1, 3, 3, 4), torch.uint8), processors=processor_directory(semantic, sam2, conditions)
    )
    factory = MagicMock(return_value=pipeline)
    factory.output_specs.return_value = semantic.output_specs((4, 3)) + sam2.output_specs((4, 3))
    monkeypatch.setattr("apps.av.aux_gen.ncore_aux_data.multiprocessing.get_context", lambda _: context)
    monkeypatch.setattr("apps.av.aux_gen.ncore_aux_data.SegmentationDeviceFramePipelineFactory", lambda **_: factory)
    monkeypatch.setattr("apps.av.aux_gen.ncore_aux_data._open_worker_sequence", lambda *_: (MagicMock(), sequence))
    monkeypatch.setattr("apps.av.aux_gen.ncore_aux_data.sequence_loader_shard_info", lambda *_: ("sequence", 0, 1))
    monkeypatch.setattr(
        "apps.av.aux_gen.ncore_aux_data._wait_for_segmentation_services",
        lambda *args, **kwargs: _wait_for_segmentation_services(*args, timeout_s=30, **kwargs),
    )
    # Even with two visible GPUs, consecutive conditions stay on one service.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    params = MagicMock(
        workers_per_gpu=1,
        ego_mask=True,
        ego_mask_camera_ids=None,
        ego_mask_samples_per_second=20_000,  # Sample all three microsecond-spaced frames.
        ego_mask_aggregation_method="majority",
        segmentation_backend="mask2former",
        seg_logits=seg_logits,
        enable_trt=False,
        visualize=False,
        zarr_store_type="itar",
    )
    _run_shared_segmentation(
        MagicMock(camera_frame_ranges={camera: range(3)}),
        OpenedSequence(backend=MagicMock(), loader=sequence, worker_payload=MagicMock()),
        params,
        shared,
        image_conditions=condition_work,
    )
    services = [call.kwargs["kwargs"] for call in context.Process.call_args_list if "kwargs" in call.kwargs]
    assert [service["device_id"] for service in services] == [0]
    labels_loader, loader = assert_segmentation_archives_match(serial, shared, camera, seg_logits)
    assert condition_results == []  # The manager has shut down; results must remain owned.
    assert set(condition_work.results[camera]) == {0, 2}
    for index, request in condition_work.cameras[camera].inputs.items():
        np.testing.assert_array_equal(
            condition_work.results[camera][index]["features"],
            images[index][0, 0, ::-1].astype(np.float32)[None] + request["prompt"],
        )

    # Independent CPU oracle prevents two identically broken paths from passing parity.
    masks = [image[..., 0] > image[..., 1] for image in images]
    aggregate = np.sum(masks, axis=0) >= 1.5
    np.testing.assert_array_equal(loader.get_egomask(camera, 0), aggregate)
    assert set(labels_loader._camera_group(camera).keys()) == {str(t) for t in timestamps}
    for timestamp, image, mask in zip(timestamps, images, masks):
        np.testing.assert_array_equal(loader.get_egomask(camera, timestamp), mask)
        expected = (image[..., 2] + 2 * image[..., 1] + image[..., 0]) % 3
        expected[aggregate] = 1
        np.testing.assert_array_equal(np.asarray(labels_loader.get_semantic_segmentation(camera, timestamp)), expected)
        if seg_logits:
            expected_logits = image[..., ::-1].astype(np.float16)
            expected_logits[aggregate] = 0
            np.testing.assert_array_equal(loader.get_semantic_logits(camera, timestamp), expected_logits)


@pytest.mark.parametrize("cancelled", [None, "before", "waiting"])
def test_host_worker_waits_for_metadata_or_cancellation(cancelled: str | None) -> None:
    config = _SegmentationHostWorkerConfig(
        worker_id=0,
        loader_payload=MagicMock(spec=LoaderWorkerPayload),
        zarr_store_type="itar",
        output_path=Path("/output"),
        camera_id="camera",
        camera_frame_range=range(1),
        resolution=(1, 1),
        visualize=False,
        slot_queue=MagicMock(),
        sam2_sample_indices=(0,),
        ego_mask_aggregation_method="majority",
        request_queue=MagicMock(),
        result_queue=MagicMock(),
        error_queue=MagicMock(),
        stop_event=threading.Event(),
    )
    ready = _SegmentationHostWorkerReady(
        semantic_metadata={"stuff_classes": ["road"]},
        sam2_metadata={"method": "sam2"},
        auxiliary_camera_stats=[],
    )
    updates = MagicMock()

    def poll_ready(timeout: float) -> bool:
        assert timeout == _HOST_WORKER_CANCEL_POLL_SECONDS
        if updates.poll.call_count == 1:
            if cancelled == "waiting":
                config.stop_event.set()
            return False
        return True

    updates.poll.side_effect = poll_ready
    updates.recv.return_value = ready
    if cancelled == "before":
        config.stop_event.set()
    with patch("apps.av.aux_gen.ncore_aux_data._segmentation_host_worker") as run:
        _segmentation_host_worker_when_ready(config, updates)
    assert run.call_count == int(not cancelled)
    assert updates.poll.call_count == {None: 2, "before": 0, "waiting": 1}[cancelled]
    assert updates.recv.call_count == int(not cancelled)
    updates.close.assert_called_once_with()
    if not cancelled:
        run.assert_called_once_with(config, ready)


@pytest.mark.parametrize("state", ["absent", "corrupt", "directory"])
def test_optional_trt_pack_only_ignores_absent_files(tmp_path, monkeypatch, state):
    from apps.av.aux_gen import estimators

    path = tmp_path / "extra.trtpack"
    monkeypatch.setattr(estimators, "RUNFILES", SimpleNamespace(Rlocation=lambda _: str(path)))
    if state == "directory":
        path.mkdir()
        with pytest.raises(ValueError, match="not a file"):
            estimators.trt_pack_file_available("extra.trtpack")
    elif state == "absent":
        assert not estimators.trt_pack_file_available("extra.trtpack")
        with pytest.raises(FileNotFoundError):
            estimators.resolve_trt_pack_file("extra.trtpack")
    else:
        path.write_bytes(b"corrupt archive")
        assert estimators.trt_pack_file_available("extra.trtpack")
        with pytest.raises(RuntimeError, match="archive"):
            PackedEngine(path, "sample.engine").open_reader()


@pytest.mark.parametrize(
    "enable_trt,trt_settings,engine",
    [(True, True, "engine.plan"), (True, False, "engine.plan"), (False, True, "engine.plan"), (True, True, None)],
)
def test_mask2former_load_override_preserves_pytorch_fallback(tmp_path, monkeypatch, enable_trt, trt_settings, engine):
    config_path = tmp_path / "model.py"
    config_path.write_text("model = {}\n" + ("trt_settings = {}\n" if trt_settings else ""))
    prefix = "apps.av.aux_gen.estimators."
    monkeypatch.setattr(prefix + "find_network_file_path", lambda _: config_path)
    monkeypatch.setattr(prefix + "get_physical_compute_capability", lambda: "8.6")
    select_pack = MagicMock(return_value=(engine, "archive", ("base",)) if engine else None)
    monkeypatch.setattr(prefix + "select_trt_pack", select_pack)
    monkeypatch.setattr(prefix + "resolve_trt_pack_file", lambda name: tmp_path / name)
    registered = []
    monkeypatch.setattr(prefix + "register_mask2former_plugins", lambda: registered.append(1))
    original_load = torch.load
    reader = object()
    open_reader = MagicMock(return_value=reader)
    monkeypatch.setattr(PackedEngine, "open_reader", open_reader)

    def initialize(config, checkpoint, **kwargs):
        assert config == str(config_path)
        assert (torch.load is original_load) == bool(enable_trt and trt_settings and engine)
        assert kwargs["trt_checkpoint"] is (reader if enable_trt and trt_settings and engine else None)
        assert kwargs["resolution"] == ([4, 3] if enable_trt and engine else None)
        return MagicMock(dataset_meta={"classes": ("road",), "palette": [[0, 0, 0]]})

    monkeypatch.setattr(prefix + "mmseg.apis.init_model", initialize)
    monkeypatch.setenv("NUREC_ATTENTION_BACKEND", "fa3")  # Legacy process state must not override explicit config.
    model = Mask2FormerSegmentationEstimator([4, 3], enable_trt=enable_trt, trt_attention_backend="native")
    if enable_trt:
        assert select_pack.call_args.kwargs["attention_backend"] == "native"
    else:
        select_pack.assert_not_called()
    assert model.stuff_classes == ("road",)
    assert torch.load is original_load
    assert len(registered) == open_reader.call_count == int(bool(enable_trt and trt_settings and engine))
    assert (model.trt_engine is not None) == bool(enable_trt and trt_settings and engine)


@pytest.mark.parametrize("fail", [False, True])
def test_torch_load_override_is_thread_local_and_restored(tmp_path, fail):
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(SimpleNamespace(classes=("road",)), checkpoint)
    original_load = torch.load
    with pytest.raises(ValueError, match="initialization failed") if fail else nullcontext():
        with temporary_torch_load_override(), ThreadPoolExecutor(max_workers=1) as pool:
            assert torch.load(checkpoint).classes == ("road",)
            with pytest.raises(pickle.UnpicklingError):
                torch.load(checkpoint, weights_only=True)
            with pytest.raises(pickle.UnpicklingError):
                pool.submit(torch.load, checkpoint).result(timeout=_CAPACITY_WAIT_TIMEOUT_SECONDS)
            if fail:
                raise ValueError("initialization failed")
    assert torch.load is original_load


@pytest.mark.parametrize("needs_classes,enable_trt", [(False, True), (True, True), (False, False)])
def test_auxiliary_waits_only_for_required_mask2former_metadata(needs_classes: bool, enable_trt: bool) -> None:
    metadata_read, release_metadata = threading.Event(), threading.Event()
    release_model, auxiliary_started = threading.Event(), threading.Event()
    processor = MagicMock(**{"get_device_input_spec.return_value": ((1, 3, 3, 4), torch.uint8)})
    processor.name = MASK2FORMER_PROCESSOR

    def initialize(_resolution, *, on_dataset_meta=None, **_kwargs):
        metadata_read.set()
        assert release_metadata.wait(10)
        if on_dataset_meta is not None:
            on_dataset_meta({"classes": ("road", "car")})
        assert release_model.wait(10)
        return processor

    auxiliary_factory = MagicMock(requires_semantic_class_names=needs_classes)
    auxiliary_factory.return_value.name = "extension"
    auxiliary_factory.return_value.metadata.side_effect = auxiliary_started.set
    auxiliary_factory.__bool__.return_value = False
    condition_started = threading.Event()
    condition_factory = MagicMock(requires_semantic_class_names=False)
    condition_factory.return_value.name = "conditions"
    condition_factory.return_value.metadata.side_effect = condition_started.set
    factory = SegmentationDeviceFramePipelineFactory(
        estimate_logits=False,
        enable_trt=enable_trt,
        include_sam2=False,
        auxiliary_processor=auxiliary_factory,
        condition_processors=(condition_factory,),
    )
    with (
        patch("apps.av.aux_gen.estimators.Mask2FormerSegmentationEstimator", side_effect=initialize),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        try:
            result = pool.submit(factory, (4, 3))
            assert metadata_read.wait(10)
            assert condition_started.wait(10)
            if not needs_classes:
                assert auxiliary_started.wait(10)
            release_metadata.set()
            assert auxiliary_started.wait(10)
            assert not result.done()
            release_model.set()
            result.result(timeout=10)
        finally:
            release_metadata.set()
            release_model.set()
    auxiliary_factory.assert_called_once_with(semantic_class_names=("road", "car") if needs_classes else ())
    condition_factory.assert_called_once_with(semantic_class_names=())


@pytest.mark.parametrize("failure", [ValueError, ImportError])
def test_mask2former_failure_reaches_metadata_waiter(monkeypatch, failure) -> None:
    from apps.av.aux_gen import estimators

    classes_ready: Future[tuple[str, ...]] = Future()
    if failure is ImportError:
        monkeypatch.delattr(estimators, "Mask2FormerSegmentationEstimator")
    else:
        monkeypatch.setattr(estimators, "Mask2FormerSegmentationEstimator", MagicMock(side_effect=failure("bad model")))
    match = "Mask2FormerSegmentationEstimator" if failure is ImportError else "bad model"
    with pytest.raises(failure, match=match) as caught:
        _initialize_mask2former([4, 3], classes_ready=classes_ready)
    assert classes_ready.exception(timeout=0) is caught.value


@pytest.mark.parametrize("state", ["failed", "cancelled", "cached"])
def test_mask2former_completion_releases_metadata_waiter(state: str) -> None:
    initialization: Future[Any] = Future()
    classes_ready: Future[tuple[str, ...]] = Future()
    error = RuntimeError("pool initializer failed")
    if state == "cancelled":
        initialization.cancel()
    elif state == "failed":
        initialization.set_exception(error)
    else:
        initialization.set_result(SimpleNamespace(stuff_classes=["road", "car"]))
    _publish_semantic_classes(initialization, classes_ready)
    if state == "cached":
        assert classes_ready.result(timeout=0) == ("road", "car")
    else:
        with pytest.raises(CancelledError if state == "cancelled" else RuntimeError) as caught:
            classes_ready.result(timeout=0)
        assert classes_ready.cancelled() if state == "cancelled" else caught.value is error


@pytest.mark.parametrize(
    "fail,device,sync_fail",
    [(False, 2, False), (True, 2, False), (False, None, False), (False, 2, True), (True, 2, True)],
)
def test_initialization_overlaps_and_waits_with_thread_local_cuda_device(monkeypatch, fail, device, sync_fail):
    from apps.av.aux_gen import segmentation_device_pipeline as service

    barrier = threading.Barrier(2, timeout=5)
    loader_error, sync_error = ValueError("loader failed"), RuntimeError("CUDA cleanup failed")
    select_device, synchronize = MagicMock(), MagicMock(side_effect=sync_error if sync_fail else None)
    monkeypatch.setattr(service.torch.cuda, "is_available", lambda: device is not None)
    monkeypatch.setattr(service.torch.cuda, "current_device", lambda: device)
    monkeypatch.setattr(service.torch.cuda, "set_device", select_device)
    monkeypatch.setattr(service.torch.cuda, "synchronize", synchronize)

    def initialize(index):
        barrier.wait()
        if fail and index == 0:
            raise loader_error
        return index

    error = loader_error if fail else sync_error if sync_fail else None
    with pytest.raises(type(error)) if error is not None else nullcontext() as caught:
        with service._initialization_service(max_workers=2) as pool:
            futures = [pool.submit(initialize, index) for index in range(2)]
            assert [future.result() for future in futures] == [0, 1]
    if caught is not None:
        assert caught.value is error
        if fail and sync_fail:
            assert repr(sync_error) in " ".join(caught.value.__notes__)
    assert all(future.done() for future in futures)
    assert select_device.call_args_list == ([call(device)] * 2 if device is not None else [])
    assert synchronize.call_args_list == ([] if device is None else [call(device)])


@pytest.mark.parametrize("device_id, workers, error", [(None, 2, "one GPU service"), (2, 1, "visible CUDA")])
def test_image_condition_service_rejects_split_batches_and_invalid_devices(device_id, workers, error):
    work = SharedImageConditions(MagicMock(), {}, device_id=device_id)
    with patch.object(torch.cuda, "device_count", return_value=2), pytest.raises(ValueError, match=error):
        _run_shared_segmentation(
            MagicMock(), MagicMock(), MagicMock(workers_per_gpu=workers), Path("output"), image_conditions=work
        )


@pytest.mark.parametrize(
    "rows,valid",
    [
        ([("front", 7, True)], True),
        ([], False),
        ([("front", 7, True)] * 2, False),
        ([("other", 7, True)], False),
        ([("front", 8, True)], False),
        ([("front", 7, False)], False),
    ],
)
def test_image_conditions_publish_only_complete_owned_results(rows, valid):
    values = {"features": np.ones((1, 3), np.float32)}
    work = SharedImageConditions(
        MagicMock(), {"front": CameraImageConditionRequests("conditions", {7: {}}, ("features",))}
    )
    records = [(camera, index, values if output else {}) for camera, index, output in rows]
    if not valid:
        with pytest.raises(RuntimeError):
            work.collect(records)
        assert work.results == {}
    else:
        work.collect(records)
        assert work.results["front"][7]["features"] is values["features"]
        with pytest.raises(ValueError, match="already"):
            work.collect(records)


@pytest.mark.parametrize(
    "gpus, body_device, segment", [(1, None, True), (2, None, True), (3, 1, True), (2, None, False)]
)
def test_shared_condition_camera_routes_to_its_own_service(gpus, body_device, segment, monkeypatch, tmp_path):
    from apps.av.aux_gen import ncore_aux_data as aux

    context = MagicMock()
    context.Pipe.side_effect = lambda **_: (MagicMock(), MagicMock())
    context.Process.return_value.exitcode = 0
    context.Process.return_value.is_alive.return_value = False
    context.Event.return_value.is_set.return_value = False

    context.Queue.side_effect = _thread_ipc_queue
    context.Manager.return_value.list.return_value = []
    camera_device = body_device or 0
    metadata = {MASK2FORMER_PROCESSOR: _processor_metadata({"stuff_classes": ["road"]})} if segment else {}
    pinned = _processor_metadata({"model": "conditions"})

    def ready(processes, ready_queue, **kwargs):
        for service_id in reversed(processes):
            # Real readiness validation accepts the condition processor only on service zero.
            ready_queue.put(
                DeviceFrameServiceReady(
                    service_id=service_id,
                    device_id=camera_device if service_id == 0 else 0,
                    processor_metadata=metadata | ({"conditions": pinned} if service_id == 0 else {}),
                    error=None,
                )
            )
        return _wait_for_segmentation_services(processes, ready_queue, **kwargs)

    monkeypatch.setattr(aux.torch.cuda, "device_count", lambda: gpus)
    monkeypatch.setattr(aux.multiprocessing, "get_context", lambda _: context)
    monkeypatch.setattr(aux, "_wait_for_segmentation_services", ready)
    monkeypatch.setattr(aux.DeviceFrameSharedBuffers, "create", MagicMock())
    monkeypatch.setattr(aux, "sequence_loader_shard_info", lambda *_: ("clip", 0, 1))
    monkeypatch.setattr(aux, "_merge_mask2former_outputs", MagicMock())
    sequence = MagicMock()
    sequence.get_camera_sensor.return_value.model_parameters.resolution = (4, 3)
    work = SharedImageConditions(
        MagicMock(output_specs=lambda _: ()),
        {"front": CameraImageConditionRequests("conditions", {}, ("features",))},
        device_id=body_device,
    )
    params = MagicMock(
        workers_per_gpu=1, ego_mask=False, segmentation_backend="mask2former" if segment else "none", seg_logits=False
    )
    _run_shared_segmentation(
        MagicMock(camera_frame_ranges={"front": range(2), "side": range(2), "rear": range(2)}),
        OpenedSequence(backend=MagicMock(), loader=sequence, worker_payload=MagicMock()),
        params,
        tmp_path,
        image_conditions=work,
    )
    services = [c.kwargs["kwargs"] for c in context.Process.call_args_list if "kwargs" in c.kwargs]
    workers = [c.kwargs["args"][0] for c in context.Process.call_args_list if "args" in c.kwargs]
    assert [s["device_id"] for s in services] == [camera_device] + (
        [i for i in range(gpus) if i != camera_device] if segment else []
    )
    assert work.storage_metadata == {"conditions": pinned.storage}
    assert services[0]["pipeline_factory"].condition_processors == (work.factory,)
    assert all(not s["pipeline_factory"].condition_processors for s in services[1:])
    assert workers[0].request_queue is services[0]["request_queue"]
    for worker in workers[1:]:
        assert worker.request_queue is services[-1]["request_queue"]
        assert (worker.request_queue is workers[0].request_queue) == (len(services) == 1)
    assert all(s["request_queue"].get_nowait() is None for s in services)
    for owned_queue in {s["request_queue"] for s in services}:
        owned_queue.cancel_join_thread.assert_called_once_with()
        owned_queue.close.assert_called_once_with()


@pytest.mark.parametrize("pinned_on_owner, pinned_on_other", [(False, False), (True, True)])
def test_service_readiness_rejects_misplaced_condition_processor(pinned_on_owner, pinned_on_other):
    reports: queue.Queue = queue.Queue()
    for service_id, has_conditions in enumerate((pinned_on_owner, pinned_on_other)):
        reports.put(
            DeviceFrameServiceReady(
                service_id=service_id,
                device_id=service_id,
                processor_metadata={"conditions": _processor_metadata({})} if has_conditions else {},
                error=None,
            )
        )
    with pytest.raises(RuntimeError, match="omitted|inconsistent"):
        _wait_for_segmentation_services(
            {0: MagicMock(), 1: MagicMock()},
            reports,
            sam2_enabled=False,
            mask2former_enabled=False,
            pinned_processor_names=frozenset({"conditions"}),
        )
