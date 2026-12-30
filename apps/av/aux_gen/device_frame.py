# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic contracts for processing shared image frames on a device."""

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np
import torch

from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class DeviceFrameContext:
    """Frame identity, labels and read-only host metadata for one processing call.

    request_inputs contains the same owned snapshots as DeviceFrameRequest,
    allowing small control decisions without reading their CUDA copies back.
    Processors must not mutate or retain them after this request completes.
    """

    worker_id: int
    request_id: int
    camera_id: str
    timestamp_us: int
    active_label_ids: tuple[int, ...]
    request_inputs: tuple[tuple[str, NDArray[Any]], ...] = ()


@dataclass(frozen=True, slots=True)
class DeviceFrameOutputSpec:
    """Describe one output produced by a device-frame processor.

    Attributes:
        name: Stable semantic name used to route the output.
        shape: Unbatched output tensor shape.
        dtype: Torch dtype used for device and shared-memory staging.
    """

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class DeviceFrameProcessorMetadata:
    """One processor's metadata, split by who consumes it.

    A live processor owns CUDA state and cannot cross a process boundary, so
    the service sends these dictionaries in its readiness message instead.
    Consumers read the subset they need by name; no consumer merges them.

    Attributes:
        storage: Writer-facing metadata persisted with the auxiliary data.
        backend: Inference metadata used only to validate service readiness.
    """

    storage: dict[str, Any]
    backend: dict[str, Any]

    @classmethod
    def directory(cls, processors: Mapping[str, "DeviceFrameProcessor"]) -> dict[str, "DeviceFrameProcessorMetadata"]:
        """Collect metadata from every processor in a pipeline directory.

        Args:
            processors: Live processors keyed by ``processor.name``.

        Returns:
            The same keys, each mapped to that processor's metadata.
        """
        return {name: processor.metadata() for name, processor in processors.items()}


def processor_directory(*processors: "DeviceFrameProcessor") -> dict[str, "DeviceFrameProcessor"]:
    """Build an insertion-ordered processor directory keyed by name.

    Args:
        processors: Processors in execution order.

    Returns:
        Mapping from ``processor.name`` to the processor.

    Raises:
        ValueError: If two processors share a name.
    """
    directory: dict[str, DeviceFrameProcessor] = {}
    for processor in processors:
        if processor.name in directory:
            raise ValueError(f"Duplicate device-frame processor name {processor.name}")
        directory[processor.name] = processor
    return directory


class DeviceFrameProcessor(Protocol):
    """Process a frame already staged on a device."""

    name: str

    def metadata(self) -> DeviceFrameProcessorMetadata:
        """Return serializable metadata describing this processor.

        Returns:
            Storage and backend metadata suitable for transport to the parent
            process.
        """
        ...

    def output_specs(self, resolution: tuple[int, int]) -> tuple[DeviceFrameOutputSpec, ...]:
        """Describe every output the processor may produce.

        Args:
            resolution: Frame resolution as ``(width, height)``.

        Returns:
            Ordered output specifications for this processor.
        """
        ...

    def process_device(
        self,
        image_bgr_nchw: torch.Tensor,
        *,
        outputs: Mapping[str, torch.Tensor],
        processor_inputs: Mapping[str, torch.Tensor],
        stream: torch.cuda.Stream,
        frame: DeviceFrameContext,
    ) -> Mapping[str, torch.Tensor] | None:
        """Enqueue device processing into caller-owned outputs.

        Args:
            image_bgr_nchw: Contiguous BGR device frame with shape
                ``[1, 3, H, W]`` and the pipeline-declared dtype.
            outputs: Caller-owned CUDA tensors keyed by declared output name.
                Each tensor matches the processor's declared shape and dtype
                and remains valid for the pipeline-slot lifetime.
            processor_inputs: Read-only CUDA tensors keyed by semantic name.
                Static inputs remain valid for the service lifetime; per-request
                inputs retain their declared shape and dtype only for this
                pipeline slot's lifetime. Do not retain views after completion.
            stream: CUDA stream owning processing and output writes.
            frame: Frame identity for processors with scheduling or per-frame exports.

        Returns:
            Optional variable-size device outputs. Work is enqueued into ``stream``.

        Raises:
            ValueError: If an input or output violates the processor contract.
            RuntimeError: If device processing cannot produce a required
                output.
        """
        ...


class AuxiliaryProcessorFactory(Protocol):
    """Create one extension-owned processor for the shared device pipeline.

    An extending entrypoint supplies an implementation so this module stays
    independent of any particular auxiliary model. Instances travel to GPU
    service processes inside the pipeline factory, so they must be picklable
    and must not import model code before they are called.
    """

    @property
    def requires_semantic_class_names(self) -> bool:
        """Whether initialization needs ordered class names; defaults to True."""
        return True

    def output_specs(self, resolution: tuple[int, int]) -> tuple[DeviceFrameOutputSpec, ...]:
        """Describe the outputs the created processor produces.

        Args:
            resolution: Raw image resolution as ``(width, height)`` pixels.

        Returns:
            Ordered output specifications for parent allocation.
        """
        ...

    def __call__(self, *, semantic_class_names: Sequence[str]) -> DeviceFrameProcessor:
        """Create the processor on the current CUDA device.

        Args:
            semantic_class_names: Ordered Mask2Former semantic class names,
                or an empty sequence when classes are not required or Mask2Former is disabled.

        Returns:
            A processor implementing the shared device-frame protocol.
        """
        ...


@dataclass(frozen=True, slots=True)
class CameraImageConditionRequests:
    """Per-camera inputs keyed by absolute source frame index, in result row order.

    Inputs contain numeric crop metadata, never image pixels or CUDA objects.
    output_names identifies compact variable outputs that must be copied into
    parent-owned results before the worker's service/manager lifetime ends.
    """

    processor_name: str
    inputs: Mapping[int, Mapping[str, NDArray[Any]]]
    output_names: tuple[str, ...]


@dataclass(slots=True)
class SharedImageConditions:
    """Single-input work plan and its sequence-level, host-owned condition results.

    The parent retains this instance. Workers receive only their camera's
    request plan; the GPU service receives only factory configuration. The
    runner fills results once after successful completion and before shutting
    down its result manager. An unsuccessful run must not publish partial data.
    """

    factory: AuxiliaryProcessorFactory
    cameras: Mapping[str, CameraImageConditionRequests]
    device_id: int | None = None
    results: dict[str, dict[int, dict[str, NDArray[Any]]]] = field(default_factory=dict, init=False)
    # Writer-facing metadata from the service that produced the collected conditions, keyed by processor.
    storage_metadata: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)

    def collect(self, records: Iterable[tuple[str, int, dict[str, NDArray[Any]]]]) -> None:
        """Publish a complete, owned result snapshot after the workers finish.

        Args:
            records: Host arrays materialized before the result manager closes.

        Raises:
            RuntimeError: For missing, duplicate or unexpected frames/outputs.
            ValueError: If results have already been published for this plan.
        """
        if self.results:
            raise ValueError("Image-condition results have already been collected")
        results: dict[str, dict[int, dict[str, NDArray[Any]]]] = {}
        for camera_id, frame_index, values in records:
            requests = self.cameras.get(camera_id)
            if requests is None or frame_index not in requests.inputs or set(values) != set(requests.output_names):
                raise RuntimeError(f"Unexpected image-condition result for {camera_id}/{frame_index}")
            camera_results = results.setdefault(camera_id, {})
            if frame_index in camera_results:
                raise RuntimeError(f"Duplicate image-condition result for {camera_id}/{frame_index}")
            camera_results[frame_index] = values
        for camera_id, requests in self.cameras.items():
            if set(results.get(camera_id, {})) != set(requests.inputs):
                raise RuntimeError(f"Incomplete image conditions for {camera_id}")
        self.results.update(results)


def process_device_frame_from_host(
    processor: DeviceFrameProcessor,
    image_rgb_hwc: NDArray[np.uint8],
    *,
    input_spec: tuple[tuple[int, ...], torch.dtype],
    device: torch.device,
    processor_inputs: Mapping[str, NDArray[Any] | torch.Tensor] | None = None,
    stream: torch.cuda.Stream | None = None,
    frame: DeviceFrameContext,
) -> dict[str, NDArray[Any]]:
    """Run one device-frame processor from host RGB input.

    Args:
        processor: Generic processor implementing the device-frame contract.
        image_rgb_hwc: Host ``uint8[H, W, 3]`` image in RGB channel order.
        input_spec: Processor input shape and dtype as ``([1, 3, H, W],
            dtype)``.
        device: Device receiving the staged input, outputs, and processor
            inputs.
        processor_inputs: Optional host arrays or tensors keyed by semantic
            processor-input name.
        stream: Optional CUDA stream. The current stream on ``device`` is used
            by default.
        frame: Explicit identity and active label IDs forwarded to the processor.

    Returns:
        Host-owned NumPy outputs keyed by the processor's semantic output
        names.

    Raises:
        ValueError: If the image, input shape, or output names violate the
            processor contract.
    """
    image_rgb = np.asarray(image_rgb_hwc)
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(f"Host frame must be RGB uint8[H, W, 3], got {image_rgb.dtype} {image_rgb.shape}")

    input_shape, input_dtype = input_spec
    height, width = image_rgb.shape[:2]
    if input_shape != (1, 3, height, width):
        raise ValueError(f"Processor input shape {input_shape} does not match host frame {image_rgb.shape}")

    resolution = (width, height)
    output_specs = processor.output_specs(resolution)
    output_names = [spec.name for spec in output_specs]
    if len(output_names) != len(set(output_names)):
        raise ValueError(f"Host processor output names must be unique, got {output_names}")

    image_rgb_tensor = torch.from_numpy(np.array(image_rgb, copy=True))
    image_bgr_nchw = (
        image_rgb_tensor.to(device=device, dtype=input_dtype).permute(2, 0, 1).flip(0).unsqueeze(0).contiguous()
    )
    outputs = {spec.name: torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in output_specs}
    inputs_device = {
        name: value.to(device=device) if isinstance(value, torch.Tensor) else torch.as_tensor(value, device=device)
        for name, value in (processor_inputs or {}).items()
    }
    processing_stream = stream or torch.cuda.current_stream(device=device)
    variable_outputs = processor.process_device(
        image_bgr_nchw,
        outputs=outputs,
        processor_inputs=inputs_device,
        stream=processing_stream,
        frame=frame,
    )
    if variable_outputs:
        outputs.update(variable_outputs)
    processing_stream.synchronize()
    return {name: output.cpu().numpy().copy() for name, output in outputs.items()}


@dataclass(frozen=True, slots=True)
class DeviceFramePipeline:
    """Bind a frame input contract to an ordered processor composition.

    Attributes:
        input_spec: Device input shape and dtype as ``(shape, dtype)``.
        processors: Named processors in registration order, keyed by
            ``processor.name``.
    """

    input_spec: tuple[tuple[int, ...], torch.dtype]
    processors: dict[str, DeviceFrameProcessor]

    def __post_init__(self) -> None:
        """Reject directory keys that do not match ``processor.name``."""
        mismatched = [name for name, processor in self.processors.items() if processor.name != name]
        if mismatched:
            raise ValueError(f"Processor directory keys must match processor names, got {mismatched}")
