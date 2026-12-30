# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Invocation-owned GPU metadata for immutable selected camera frames."""

from __future__ import annotations

import math

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Sequence

import torch


FourierTimeConfig = tuple[int, int, float, float]


class PreparedCameraBatchLayout:
    """Keep immutable CPU layout rows tied to their uploaded tensor.

    ``_rows`` contains ordered (offset, count, crop width/x/y, sensor width/height,
    sensor index, training-frame index) tuples; frame -1 selects a novel view.
    ``_tensor`` owns or retains contiguous int64 ``[views, 9]`` storage on the
    requested device. Callers must keep it read-only and order cross-stream use.
    ``_version`` detects in-place mutation, including through shared packet views.
    Prepared layouts never read GPU data or allocate storage during validation.
    """

    def __init__(self, rows: Sequence[Sequence[int]], *, device: torch.device | str):
        """Copy CPU rows and upload them once on the current stream."""
        # Freeze host rows so changing a caller's list cannot retarget the upload.
        self._rows = tuple(tuple(row) for row in rows)
        if any(len(row) != 9 for row in self._rows):
            raise ValueError("Prepared PPISP metadata must contain nine columns per row.")
        device = torch.device(device)
        # Version tracking remains available when preparation runs in inference mode.
        with torch.inference_mode(False):
            host = torch.tensor(self._rows, dtype=torch.int64, pin_memory=device.type == "cuda").reshape(-1, 9)
            if tuple(map(tuple, host.tolist())) != self._rows:
                raise ValueError("Prepared PPISP metadata must contain integer layout values.")
            self._tensor = host.to(device=device, non_blocking=True)
        self._version = self._tensor._version

    @classmethod
    def _from_uploaded_rows(cls, rows: tuple[tuple[int, ...], ...], tensor: torch.Tensor) -> PreparedCameraBatchLayout:
        """Retain a packet view uploaded from these exact rows by this module.

        The packet builders supply immutable CPU rows and version-tracked storage
        from the same preparation step; arbitrary caller tensors use validation
        at the consuming API instead.
        """
        result = cls.__new__(cls)
        result._rows = rows
        result._tensor = tensor
        result._version = tensor._version
        return result

    def tensor_for(self, rows: Sequence[Sequence[int]], device: torch.device | str) -> torch.Tensor:
        """Borrow unchanged storage for matching rows/device, or reject it before launch."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if (
            tuple(map(tuple, rows)) != self._rows
            or self._tensor.device != device
            or self._tensor.dtype != torch.int64
            or self._tensor.shape != (len(self._rows), 9)
            or not self._tensor.is_contiguous()
            or self._tensor._version != self._version
        ):
            raise ValueError("Prepared PPISP metadata must match the current rows and retain unchanged storage.")
        return self._tensor


@dataclass(frozen=True)
class CameraBatchFrameSpec:
    """One selected view's CPU geometry and frame identity, in request order."""

    # Output width in pixels; strictly positive.
    width: int
    # Output height in pixels; strictly positive.
    height: int
    # Exposure start timestamp in microseconds.
    start_us: int
    # Exposure end timestamp in microseconds, at least start_us.
    end_us: int
    # Training sensor index; -1 means no matching training sensor.
    unique_sensor_idx: int
    # Training frame slot; -1 means no matching training frame.
    training_frame_idx: int
    # Global-shutter inference queries motion at exposure start without ray-based estimation.
    global_shutter: bool = False


@dataclass(frozen=True)
class CameraBatchMetadata:
    """Ordered per-call metadata whose tensor views retain their shared device packet."""

    # Int64 [views] exposure midpoints on the render device, recomputed for each call.
    frame_timestamps_us: torch.Tensor
    # CPU exposure (start, end) pairs in microseconds, matching request order.
    frame_windows_cpu: tuple[tuple[int, int], ...]
    # CPU (width, height) pixel sizes in request order.
    resolutions: tuple[tuple[int, int], ...]
    # Sampling-stride -> int64 [views,11] device rows: pixel offset, width, height,
    # row/column strides, start/end/default-query/duration us, frustum/ray-time flags.
    motion_tables: dict[int, torch.Tensor]
    # Float32 [views] frustum margins in radians; may share a fixed cached allocation.
    motion_margins: torch.Tensor
    # Fixed time-remapping configuration -> float64 [views] current phases in radians.
    fourier_phases: dict[FourierTimeConfig, torch.Tensor]
    # Int64 [views,9] device rows: pixel offset/count, crop width/i/j, full width/height,
    # sensor ID and training-frame ID. Offsets restart at zero for each logical group.
    postprocessing_layout: torch.Tensor
    # CPU copy of layout values used to check compatibility without reading the GPU.
    postprocessing_layout_rows: tuple[tuple[int, ...], ...]
    # Upload stream retained for readiness checks; None for CPU metadata.
    _producer_stream: torch.cuda.Stream | None = None
    # Event recorded after upload; another stream waits before consuming packet views.
    _ready: torch.cuda.Event | None = None
    # Read-only layout tied to the exact uploaded rows; None for manually built metadata.
    prepared_postprocessing_layout: PreparedCameraBatchLayout | None = None
    # CPU shutter policy of each motion row, checked against current camera inputs before reuse.
    motion_global_shutters: tuple[bool, ...] = ()

    def _tensors(self):
        """Enumerate all retained device tensors for allocator lifetime tracking."""
        return (
            self.frame_timestamps_us,
            self.motion_margins,
            self.postprocessing_layout,
            *self.motion_tables.values(),
            *self.fourier_phases.values(),
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Register a consuming CUDA stream so shared storage cannot be recycled before its reads finish."""
        for tensor in self._tensors():
            if tensor.is_cuda:
                tensor.record_stream(stream)

    def wait_for_current_stream(self) -> None:
        """Make another consumer stream wait for upload readiness and retain its read lifetime."""
        if not self.frame_timestamps_us.is_cuda:
            return
        stream = torch.cuda.current_stream(self.frame_timestamps_us.device)
        if stream != self._producer_stream:
            assert self._ready is not None
            stream.wait_event(self._ready)
            self.record_stream(stream)


def get_camera_batch_metadata(rendering_data: Sequence[Any]) -> CameraBatchMetadata | None:
    """Return metadata only for its complete, unchanged, ordered camera group."""
    if not rendering_data:
        return None
    metadata = getattr(rendering_data[0], "camera_batch_metadata", None)
    if metadata is None or len(rendering_data) != len(metadata.frame_windows_cpu):
        return None
    for index, rd in enumerate(rendering_data):
        if (
            getattr(rd, "camera_batch_metadata", None) is not metadata
            or getattr(rd, "camera_batch_index", None) != index
            or tuple(map(int, rd.rays.shape[1:3][::-1])) != metadata.resolutions[index]
            or rd.rays.device != metadata.frame_timestamps_us.device
            or rd.timestamps_startend_us_cpu.device.type != "cpu"
            or tuple(rd.timestamps_startend_us_cpu.reshape(-1).tolist()) != metadata.frame_windows_cpu[index]
        ):
            return None
    metadata.wait_for_current_stream()
    return metadata


def _metadata_layout_rows(frame_groups, strides):
    """Build CPU motion and pixel-layout rows with offsets local to each selected group.

    Columns preserve native kernel ordering; temporal fields are current-call
    values, while resolution and sampling geometry can seed reusable templates.
    """
    motion_rows = {stride: [] for stride in strides}
    pp_rows = []
    for group in frame_groups:
        pixel_offset = 0
        for frame in group:
            count = frame.width * frame.height
            midpoint = (frame.start_us + frame.end_us) // 2
            pp_rows.append(
                (
                    pixel_offset,
                    count,
                    frame.width,
                    0,
                    0,
                    frame.width,
                    frame.height,
                    frame.unique_sensor_idx,
                    frame.training_frame_idx,
                )
            )
            for stride in strides:
                row_stride = math.isqrt(stride)
                col_stride = -(-stride // row_stride)
                motion_rows[stride].append(
                    (
                        pixel_offset,
                        frame.width,
                        frame.height,
                        row_stride,
                        col_stride,
                        frame.start_us,
                        frame.end_us,
                        frame.start_us if frame.global_shutter else midpoint,
                        frame.end_us - frame.start_us,
                        1,
                        int(not frame.global_shutter),
                    )
                )
            pixel_offset += count
    return motion_rows, pp_rows


def prepare_camera_batch_metadata(
    frame_groups: Sequence[Sequence[CameraBatchFrameSpec]],
    *,
    device: torch.device,
    motion_ray_strides: Sequence[int] = (),
    fourier_time_configs: Sequence[FourierTimeConfig] = (),
) -> list[CameraBatchMetadata]:
    """Upload exact metadata for the groups in this invocation, inside render timing.

    Each result holds views of shared invocation storage. Timestamps and Fourier
    phases use Python integer/fp64 arithmetic before the one-time
    upload; rendering never converts them back to the host.
    """
    device = torch.device(device)
    if not frame_groups:
        return []
    if any(not group for group in frame_groups):
        raise ValueError("Camera metadata groups must be nonempty.")
    # Flatten groups in caller order; the returned slices restore their original boundaries.
    specs = [frame for group in frame_groups for frame in group]
    if any(min(frame.width, frame.height) <= 0 or frame.start_us > frame.end_us for frame in specs):
        raise ValueError("Camera metadata requires positive resolutions and ordered shutter timestamps.")
    strides = tuple(dict.fromkeys(motion_ray_strides))
    if any(stride < 1 for stride in strides):
        raise ValueError("Camera motion ray strides must be positive.")
    configs = tuple(dict.fromkeys(fourier_time_configs))

    def upload(values, dtype):
        """Upload an owned CPU packet asynchronously when CUDA is used; return device storage."""
        # Packet views keep version counters so prepared layouts detect any alias mutation.
        with torch.inference_mode(False):
            return torch.tensor(values, dtype=dtype, pin_memory=device.type == "cuda").to(device, non_blocking=True)

    frame_times = [(frame.start_us + frame.end_us) // 2 for frame in specs]
    frame_timestamps = upload(frame_times, torch.int64)
    margins = upload([math.radians(5.0)] * len(specs), torch.float32)
    motion_rows, pp_rows = _metadata_layout_rows(frame_groups, strides)
    motion_tables = {stride: upload(rows, torch.int64) for stride, rows in motion_rows.items()}
    # Preserve scalar float64 remapping before upload so Fourier phases match independent renders.
    phases = {
        config: upload(
            [
                2.0
                * math.pi
                * (((timestamp - config[0]) / (config[1] - config[0])) * (config[3] - config[2]) + config[2])
                for timestamp in frame_times
            ],
            torch.float64,
        )
        for config in configs
    }
    postprocessing = upload(pp_rows, torch.int64)
    stream = ready = None
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        ready = torch.cuda.Event()
        ready.record(stream)
    result = []
    offset = 0
    for group in frame_groups:
        end = offset + len(group)
        layout = postprocessing[offset:end]
        layout_rows = tuple(pp_rows[offset:end])
        result.append(
            CameraBatchMetadata(
                frame_timestamps[offset:end],
                tuple((frame.start_us, frame.end_us) for frame in group),
                tuple((frame.width, frame.height) for frame in group),
                {stride: tensor[offset:end] for stride, tensor in motion_tables.items()},
                margins[offset:end],
                {config: tensor[offset:end] for config, tensor in phases.items()},
                layout,
                layout_rows,
                stream,
                ready,
                PreparedCameraBatchLayout._from_uploaded_rows(layout_rows, layout),
                motion_global_shutters=tuple(frame.global_shutter for frame in group),
            )
        )
        offset = end
    return result


class _CameraBatchMetadataLayout:
    """Fixed camera layout plus invocation-owned packets for changing frame data.

    _template is a flat CPU int64 packet containing fixed integer columns and
    float64 bit patterns. _buffers describes its disjoint (slice, shape, dtype)
    views. _margins is a shared float32 device tensor prepared once. Every call
    copies the small template, fills current frame values, and uploads one
    packet; metadata views retain that call's independent GPU allocation.
    _device is the target torch device; _resolutions holds ordered pixel sizes.
    _prefixes holds the eight fixed post-processing columns per camera.
    _strides and _configs identify fixed motion sampling and Fourier schemas.
    """

    def __init__(self, specs, device, motion_ray_strides, fourier_time_configs):
        """Prepare camera-dependent columns without retaining any source-frame values."""
        self._device = torch.device(device)
        fixed = [replace(s, start_us=0, end_us=0, training_frame_idx=-1) for s in specs]
        reference = prepare_camera_batch_metadata(
            [fixed], device="cpu", motion_ray_strides=motion_ray_strides, fourier_time_configs=fourier_time_configs
        )[0]
        self._resolutions = reference.resolutions
        self._global_shutters = reference.motion_global_shutters
        self._prefixes = tuple(row[:-1] for row in reference.postprocessing_layout_rows)
        self._buffers = {}
        parts = []
        offset = 0

        def reserve(name, tensor):
            """Keep contiguous typed views in one aligned int64 upload packet."""
            nonlocal offset
            bits = tensor.reshape(-1).view(torch.int64)
            self._buffers[name] = (slice(offset, offset + bits.numel()), tensor.shape, tensor.dtype)
            parts.append(bits)
            offset += bits.numel()

        reserve("timestamps", reference.frame_timestamps_us)
        for stride, tensor in reference.motion_tables.items():
            reserve(("motion", stride), tensor)
        for config, tensor in reference.fourier_phases.items():
            reserve(("phase", config), tensor)
        reserve("postprocessing", reference.postprocessing_layout)
        self._template = torch.cat(parts)
        self._strides = tuple(reference.motion_tables)
        self._configs = tuple(reference.fourier_phases)
        self._margins = reference.motion_margins.to(self._device)

    def _frame_packet(self, specs):
        """Fill timestamps, frame indices and Fourier phases inside the current render call."""
        host = torch.empty(
            self._template.shape, dtype=torch.int64, device="cpu", pin_memory=self._device.type == "cuda"
        )
        host.copy_(self._template)
        array = host.numpy()

        def rows(name):
            """Expose a writable CPU view without allocating or dispatching GPU operations."""
            section, shape, dtype = self._buffers[name]
            values = array[section]
            if dtype == torch.float64:
                values = values.view("float64")
            return values.reshape(shape)

        midpoints = [(s.start_us + s.end_us) // 2 for s in specs]
        rows("timestamps")[:] = midpoints
        windows = [
            (s.start_us, s.end_us, s.start_us if s.global_shutter else midpoint, s.end_us - s.start_us)
            for s, midpoint in zip(specs, midpoints, strict=True)
        ]
        for stride in self._strides:
            rows(("motion", stride))[:, 5:9] = windows
        for config in self._configs:
            rows(("phase", config))[:] = [
                2.0 * math.pi * (((t - config[0]) / (config[1] - config[0])) * (config[3] - config[2]) + config[2])
                for t in midpoints
            ]
        rows("postprocessing")[:, 8] = [s.training_frame_idx for s in specs]
        return host

    def prepare(self, specs):
        """Upload one current-frame packet; return independent views with cross-stream readiness."""
        if any(s.start_us > s.end_us for s in specs):
            raise ValueError("Camera metadata requires ordered shutter timestamps")
        # Track packet mutations even when its owner renders under inference mode.
        with torch.inference_mode(False):
            storage = self._frame_packet(specs).to(self._device, non_blocking=True)

        def view(name):
            """Retain the packet allocation through a correctly typed contiguous metadata view."""
            section, shape, dtype = self._buffers[name]
            # Dtype views must also retain version tracking under inference mode.
            with torch.inference_mode(False):
                return storage[section].view(dtype).reshape(shape)

        stream = ready = None
        if self._device.type == "cuda":
            stream = torch.cuda.current_stream(self._device)
            ready = torch.cuda.Event()
            ready.record(stream)
        layout = view("postprocessing")
        # Pair fixed columns with the frame IDs written into this invocation's packet.
        layout_rows = tuple(prefix + (s.training_frame_idx,) for prefix, s in zip(self._prefixes, specs))
        return CameraBatchMetadata(
            view("timestamps"),
            tuple((s.start_us, s.end_us) for s in specs),
            self._resolutions,
            {stride: view(("motion", stride)) for stride in self._strides},
            self._margins,
            {config: view(("phase", config)) for config in self._configs},
            layout,
            layout_rows,
            stream,
            ready,
            PreparedCameraBatchLayout._from_uploaded_rows(layout_rows, layout),
            motion_global_shutters=self._global_shutters,
        )


def prepare_cached_camera_batch_metadata(
    specs, layouts, *, device, motion_ray_strides=(), fourier_time_configs=()
) -> CameraBatchMetadata:
    """Reuse fixed camera layouts while preparing all frame-dependent data on every call.

    layouts is the model-owned bounded cache. Templates contain no real frame
    timestamps, indices or poses. Mixed native tables still carry their fixed
    columns in the small current-call upload packet; camera-model GPU tables
    and constant motion margins remain resident and are never re-uploaded here.
    """
    device = torch.device(device)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    strides, configs = tuple(dict.fromkeys(motion_ray_strides)), tuple(dict.fromkeys(fourier_time_configs))
    # Camera order, size, sensor identity and metadata schema determine fixed layout identity.
    key = (
        device,
        stream,
        tuple((s.width, s.height, s.unique_sensor_idx, s.global_shutter) for s in specs),
        strides,
        configs,
    )
    if key not in layouts:
        layouts[key] = _CameraBatchMetadataLayout(specs, device, strides, configs)
        if len(layouts) > 64:
            layouts.popitem(last=False)
    layouts.move_to_end(key)
    return layouts[key].prepare(specs)


class CameraBatchParameterCache:
    """Two inference layouts per immutable parameter for full/tail batches."""

    def __init__(self):
        """Own bounded per-parameter repetitions, invalidated when the CUDA/inference context changes."""
        self._context = None
        self._entries = {}

    def _key(self, tensor: torch.Tensor, count: int, extra):
        """Identify source storage, layout, version and repetition policy; invalidate cross-context entries."""
        if torch.is_grad_enabled():
            raise RuntimeError("Camera parameter caching is inference-only.")
        stream = torch.cuda.current_stream(tensor.device) if tensor.is_cuda else None
        context = (stream, torch.is_inference_mode_enabled())
        if self._context != context:
            self._entries.clear()
            self._context = context
        # Inference tensors have no version counter; scene/model mutation must
        # clear the owning model's collection caches, as for its static geometry.
        version = None if tensor.is_inference() else tensor._version
        return (
            tensor.untyped_storage()._cdata,
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
            version,
            count,
            extra,
        )

    def repeat_rows(self, name: str, tensor: torch.Tensor, count: int, *, dtype=None) -> torch.Tensor:
        """Reuse at most two repeated layouts, retaining source storage to prevent identity recycling."""
        key = self._key(tensor, count, dtype)
        entries = self._entries.setdefault(name, OrderedDict())
        cached = entries.get(key)
        if cached is None:
            value = tensor.to(dtype=dtype) if dtype is not None else tensor
            if count != 1:
                value = value.repeat((count,) + (1,) * (value.ndim - 1))
            # Retain the source so its storage identity cannot be recycled.
            cached = (key, tensor, value)
            if len(entries) >= 2:
                entries.popitem(last=False)
            entries[key] = cached
        entries.move_to_end(key)
        return cached[2]

    def track_ids(self, name: str, tensor: torch.Tensor, count: int, tracks_per_camera: int) -> torch.Tensor:
        """Offset each view's track IDs into flattened view-major tracks and cache the fixed mapping."""
        key = self._key(tensor, count, tracks_per_camera)
        entries = self._entries.setdefault(name, OrderedDict())
        cached = entries.get(key)
        if cached is None:
            # Each view owns a separate track block; offset scene-local IDs into that block.
            value = (
                tensor[None]
                + torch.arange(count, device=tensor.device, dtype=tensor.dtype)[:, None] * tracks_per_camera
            ).reshape(-1)
            cached = (key, tensor, value)
            if len(entries) >= 2:
                entries.popitem(last=False)
            entries[key] = cached
        entries.move_to_end(key)
        return cached[2]
