# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch an external Nsight performance capture of the render command."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


NSIGHT_OUTPUT_DIR_ENV = "_NUREC_RENDER_NSYS_OUTPUT_DIR"
NSIGHT_STAGING_DIR_ENV = "_NUREC_RENDER_NSYS_STAGING_DIR"
NSIGHT_CAPTURE_MANIFEST = "nsight_captures.json"
NSIGHT_REPORT = "performance.nsys-rep"


def _validate_camera_batch(batch_id: Any, camera_ids: Any, *, repeated_cameras: bool = False) -> tuple[str, ...]:
    """Validate ordered capture members, permitting repeated cameras only for temporal batches."""
    if not isinstance(batch_id, str) or not batch_id:
        raise ValueError("capture batch identifiers must be nonempty strings")
    if not isinstance(camera_ids, list) or not camera_ids:
        raise ValueError("camera batches must identify a nonempty list of cameras")
    if any(not isinstance(camera_id, str) or not camera_id for camera_id in camera_ids):
        raise ValueError("capture camera identifiers must be nonempty strings")
    if not repeated_cameras and len(set(camera_ids)) != len(camera_ids):
        raise ValueError("camera batch identifiers must be unique")
    return tuple(camera_ids)


def _validate_frame_batch(members: tuple[str, ...], frame: int, frame_indices: Any) -> None:
    """Require distinct source frames from one camera with a matching first-frame anchor."""
    if (
        not isinstance(frame_indices, list)
        or len(frame_indices) != len(members)
        or any(type(index) is not int or index < 0 for index in frame_indices)
        or len(set(members)) != 1
        or len(set(frame_indices)) != len(frame_indices)
        or frame_indices[0] != frame
    ):
        raise ValueError("Frame batches require distinct frame indices from one camera")


class NsightCapture:
    """Keep continuous captures across sensor frames or an entire camera-batch run."""

    def __init__(self, output_dir: Path | None) -> None:
        """Initialize capture ownership and constrain staging to the output's private .nsight directory."""
        self.output_dir = output_dir
        staging_dir = os.environ.get(NSIGHT_STAGING_DIR_ENV)
        # staging_dir is None exactly when output_dir is; deriving it here keeps that true by
        # construction, and lets the containment check below see a Path rather than Path | None.
        self.staging_dir: Path | None = None
        if output_dir is not None:
            self.staging_dir = Path(staging_dir) if staging_dir else output_dir / ".nsight"
            self.staging_dir.resolve().relative_to((output_dir / ".nsight").resolve())
        self.records: list[dict[str, Any]] = []
        self.capture_index = 0
        self.active = False
        self._sensor: tuple[str, str] | None = None
        self._sensor_traces: dict[tuple[str, str], str] = {}
        self._batch_trace: str | None = None
        self._camera_batches_active = False
        self._batch_members: dict[str, tuple[str, ...]] = {}

    def start(self) -> None:
        """Start before initialization, or resume before the next sensor's warm-up."""
        if self.staging_dir is None or self.active:
            return
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        self.active = True
        self.capture_index += 1

    def stop(self) -> None:
        """Finish an active capture, including when initialization or rendering fails."""
        if self.active:
            try:
                torch.cuda.profiler.stop()
            finally:
                self.active = False

    @contextmanager
    def sensor(self, sensor_id: str, *, sensor_dir: Path, lidar: bool = False) -> Iterator[None]:
        """Export once after a sensor's warm-up and every selected frame/iteration."""
        output_dir = self.output_dir
        staging_dir = self.staging_dir
        if output_dir is None or staging_dir is None:
            yield
            return
        if self._sensor is not None or self._camera_batches_active:
            raise RuntimeError("Nsight sensor captures cannot be nested")
        sensor = ("lidar" if lidar else "camera", sensor_id)
        relative_dir = sensor_dir.resolve().relative_to(output_dir.resolve())
        if relative_dir == Path("."):
            raise ValueError("Nsight sensor reports require a sensor subdirectory")
        trace = (relative_dir / NSIGHT_REPORT).as_posix()
        if sensor in self._sensor_traces:
            raise RuntimeError(f"Nsight sensor {sensor_id!r} was already captured")
        if trace in self._sensor_traces.values() or trace == self._batch_trace:
            raise RuntimeError("Nsight sensors must have distinct report directories")
        # The first sensor reuses the capture already active during initialization.
        self.start()
        self._sensor = sensor
        self._sensor_traces[sensor] = trace
        complete = False
        try:
            yield
            complete = True
        finally:
            try:
                self.stop()
            except BaseException:
                # Export may have completed before Ctrl+C or a profiler error arrived.
                complete = False
                raise
            finally:
                self._sensor = None
                path = staging_dir / f"performance-{self.capture_index}.nsys-rep"
                if path.is_file() and path.stat().st_size:
                    destination = output_dir / trace
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(destination)
                    # Keep %n from reusing this index until all sensors have finished.
                    path.touch()
                    self.write_manifest(final=False)
                elif complete:
                    raise RuntimeError(f"Nsight did not produce the capture: {path}")

    @contextmanager
    def camera_batches(self, *, capture_dir: Path) -> Iterator[None]:
        """Export one capture after initialization, warm-up and all camera batches."""
        output_dir = self.output_dir
        staging_dir = self.staging_dir
        if output_dir is None or staging_dir is None:
            yield
            return
        if self._sensor is not None or self._camera_batches_active:
            raise RuntimeError("Nsight camera batch captures cannot be nested")
        if self._batch_trace is not None:
            raise RuntimeError("Nsight camera batches were already captured")
        relative_dir = capture_dir.resolve().relative_to(output_dir.resolve())
        if relative_dir == Path("."):
            raise ValueError("Nsight camera batch reports require a capture subdirectory")
        trace = (relative_dir / NSIGHT_REPORT).as_posix()
        if trace in self._sensor_traces.values():
            raise RuntimeError("Nsight sensors and camera batches must have distinct report directories")
        self.start()
        self._batch_trace = trace
        self._camera_batches_active = True
        complete = False
        try:
            yield
            complete = True
        finally:
            try:
                self.stop()
            except BaseException:
                complete = False
                raise
            finally:
                self._camera_batches_active = False
                path = staging_dir / f"performance-{self.capture_index}.nsys-rep"
                if path.is_file() and path.stat().st_size:
                    destination = output_dir / trace
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(destination)
                    path.touch()
                    self.write_manifest(final=False)
                elif complete:
                    raise RuntimeError(f"Nsight did not produce the capture: {path}")

    @contextmanager
    def batch_frame(
        self, batch_id: str, camera_ids: list[str], frame: int, *, frame_indices: list[int] | None = None
    ) -> Iterator[None]:
        """Index one camera group/frame across all iterations of the shared capture."""
        if self.output_dir is None:
            yield
            return
        trace = self._batch_trace
        if not self.active or not self._camera_batches_active or trace is None:
            raise RuntimeError("Nsight batch frames require an active camera batch capture")
        members = _validate_camera_batch(batch_id, camera_ids, repeated_cameras=frame_indices is not None)
        if frame_indices is not None:
            _validate_frame_batch(members, frame, frame_indices)
        if type(frame) is not int or frame < 0:
            raise ValueError("capture frame indices must be nonnegative integers")
        if batch_id in self._batch_members and self._batch_members[batch_id] != members:
            raise ValueError("all frames of a camera batch must identify the same ordered cameras")
        self._batch_members[batch_id] = members
        complete = False
        try:
            yield
            complete = True
        finally:
            record: dict[str, Any] = {
                "batch_id": batch_id,
                "camera_ids": list(members),
                "frame": frame,
                "trace": trace,
            }
            if frame_indices is not None:
                record["frame_indices"] = list(frame_indices)
                record["batch_axis"] = "frame"
            if not complete:
                record["complete"] = False
            self.records.append(record)

    @contextmanager
    def frame(self, sensor_id: str, frame: int, *, lidar: bool = False) -> Iterator[None]:
        """Index one frame without interrupting the sensor's continuous capture."""
        if self.output_dir is None:
            yield
            return
        sensor = ("lidar" if lidar else "camera", sensor_id)
        trace = self._sensor_traces.get(sensor)
        if not self.active or self._sensor != sensor or trace is None:
            raise RuntimeError("Nsight frames require an active matching sensor capture")
        complete = False
        try:
            yield
            complete = True
        finally:
            record = {sensor[0]: sensor_id, "frame": frame, "trace": trace}
            if not complete:
                record["complete"] = False
            self.records.append(record)

    def write_manifest(self, *, final: bool = True) -> None:
        """Persist frame locations; at shutdown remove only empty export reservations."""
        if self.output_dir is None:
            return
        manifest = self.output_dir / NSIGHT_CAPTURE_MANIFEST
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.records, indent=2) + "\n")
        temporary.replace(manifest)
        staging = self.staging_dir
        if final and staging is not None and staging.is_dir():
            for path in staging.glob("performance-*.nsys-rep"):
                if path.stat().st_size == 0:
                    path.unlink()
            # Preserve unassigned reports, including initialization-only failures.
            if not any(staging.iterdir()):
                staging.rmdir()
                staging_root = self.output_dir / ".nsight"
                if staging != staging_root and staging_root.is_dir() and not any(staging_root.iterdir()):
                    staging_root.rmdir()


def run_nsight_profile(command: list[str], output_dir: Path, *, expect_metrics: bool = True) -> None:
    """Capture continuous sensor or batch ranges, then validate reports and expected metrics."""
    nsys = shutil.which("nsys")
    if nsys is None:
        raise RuntimeError("--nsight requires NVIDIA Nsight Systems (nsys) on PATH.")
    output_dir = output_dir.resolve()
    staging_root = output_dir / ".nsight"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix="capture-", dir=staging_root))
    environment = dict(os.environ)
    environment[NSIGHT_OUTPUT_DIR_ENV] = str(output_dir)
    environment[NSIGHT_STAGING_DIR_ENV] = str(staging_dir)
    # Bazel configures imports through sys.path; carry them into the child.
    environment["PYTHONPATH"] = os.pathsep.join(sys.path)
    arguments = [
        nsys,
        "profile",
        "--trace=cuda,nvtx",
        "--cuda-event-trace=true",
        "--sample=none",
        "--cpuctxsw=none",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=repeat:sync",
        "--force-overwrite=true",
        f"--output={staging_dir / 'performance-%n'}",
        *command,
    ]
    log_path = output_dir / "performance-capture.log"
    with log_path.open("w") as log:
        completed = subprocess.run(arguments, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        message = f"Nsight performance profiling failed; see {log_path}."
        # Surface the last Click validation error without requiring a log search.
        error = next(
            (
                line
                for line in reversed(log_path.read_text(errors="replace").splitlines())
                if line.startswith("Error: ")
            ),
            None,
        )
        if error is not None:
            message += f"\n{error}"
        raise RuntimeError(message)
    manifest_path = output_dir / NSIGHT_CAPTURE_MANIFEST
    if not manifest_path.is_file() or not manifest_path.stat().st_size:
        raise RuntimeError(f"Nsight performance profiling did not produce {manifest_path}; see {log_path}.")
    try:
        captures = json.loads(manifest_path.read_text())
        if not isinstance(captures, list) or not captures:
            raise ValueError("expected at least one capture")
        sensor_traces: dict[tuple[str, str], Path] = {}
        trace_sensors: dict[Path, tuple[str, str]] = {}
        batch_members: dict[str, tuple[str, ...]] = {}
        for capture in captures:
            if type(capture["frame"]) is not int or capture["frame"] < 0:
                raise ValueError("capture frame indices must be nonnegative integers")
            sensor_types = [kind for kind in ("camera", "lidar", "batch_id") if kind in capture]
            if len(sensor_types) != 1:
                raise ValueError("each frame must identify exactly one camera, lidar or camera batch")
            kind = sensor_types[0]
            sensor_id = capture[kind]
            if kind == "batch_id":
                temporal = "frame_indices" in capture
                members = _validate_camera_batch(sensor_id, capture["camera_ids"], repeated_cameras=temporal)
                if temporal:
                    _validate_frame_batch(members, capture["frame"], capture["frame_indices"])
                    if capture.get("batch_axis") != "frame":
                        raise ValueError("temporal captures require the frame batch axis")
                if sensor_id in batch_members and batch_members[sensor_id] != members:
                    raise ValueError("all frames of a camera batch must identify the same ordered cameras")
                batch_members[sensor_id] = members
            else:
                if "camera_ids" in capture:
                    raise ValueError("only camera batches may identify multiple cameras")
                if not isinstance(sensor_id, str) or not sensor_id:
                    raise ValueError("capture sensor identifiers must be nonempty strings")
            sensor = (kind, sensor_id)
            trace = Path(capture["trace"])
            if trace.is_absolute() or ".." in trace.parts or trace.name != NSIGHT_REPORT or trace.parent == Path("."):
                raise ValueError("capture report paths must be relative performance.nsys-rep paths in a subdirectory")
            resolved_trace = (output_dir / trace).resolve()
            resolved_trace.relative_to(output_dir)
            if sensor in sensor_traces and sensor_traces[sensor] != resolved_trace:
                raise ValueError("all frames of a sensor must reference the same report")
            owner = trace_sensors.get(resolved_trace)
            if owner is not None and owner != sensor and not (owner[0] == kind == "batch_id"):
                raise ValueError("different sensors or sensor/batch captures must not share a capture report")
            sensor_traces[sensor] = resolved_trace
            trace_sensors[resolved_trace] = sensor
    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"Invalid Nsight capture manifest {manifest_path}: {error}; see {log_path}.") from error
    required_outputs = list(trace_sensors)
    if expect_metrics:
        required_outputs.append(output_dir / "metrics.yaml")
    for path in required_outputs:
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Nsight performance profiling did not produce {path}; see {log_path}.")
