# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Segmentation adapter for the shared device-frame service."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from numpy.typing import NDArray
from PIL import Image as PILImage

from apps.av.aux_gen.device_frame import CameraImageConditionRequests, DeviceFrameContext
from apps.av.aux_gen.device_frame_service import (
    DeviceFrameSharedArrayDescriptor,
    PendingDeviceFrame,
    ResolvedDeviceFrame,
    SharedDeviceFrameClient,
)
from apps.av.aux_gen.profiling import profile_scope
from apps.av.aux_gen.segmentation_device_pipeline import (
    MASK2FORMER_PROCESSOR,
    SEMANTIC_LABELS_OUTPUT,
    SEMANTIC_LOGITS_OUTPUT,
    SEMANTIC_UNCERTAINTY_OUTPUT,
)
from apps.av.aux_gen.segmentation_presentation import (
    labels_to_paletted_image,
    save_mask2former_visualization,
)
from nurec.utils.pixel_mask_rle import (
    PIXEL_MASK_SUFFIXES,
    RLE_MASK_SUFFIX,
    PixelMaskFormat,
    save_pixel_mask_rle,
    write_mask_file_atomically,
)


class AuxiliaryFrameStatistics(Protocol):
    """Fold an extension processor's per-frame counters into camera totals.

    One instance is created per camera worker, so implementations own mutable
    totals and never coordinate across processes.
    """

    def accumulate(self, statistics: NDArray[Any]) -> None:
        """Add one frame's counter vector to this camera's running totals.

        Args:
            statistics: The frame's raw counter output, as declared by the
                extension processor's statistics output spec.
        """
        ...

    def camera_record(self, camera_id: str) -> Mapping[str, Any]:
        """Return this camera's accumulated counters.

        Args:
            camera_id: Camera identifier to record with the counters.

        Returns:
            A picklable record published to the parent process.
        """
        ...


@dataclass(frozen=True, slots=True)
class AuxiliaryOutputIdentity:
    """Native output identity for one source sequence part.

    Attributes:
        sequence_id: Source sequence identifier.
        store_base_name: Native output store filename prefix.
        shard_id: Source part index.
        shard_count: Number of source parts.
        store_type: Native storage format, directory or itar.
    """

    sequence_id: str
    store_base_name: str
    shard_id: int
    shard_count: int
    store_type: str


@dataclass(frozen=True, slots=True)
class AuxiliaryFrameSelection:
    """Explicit sampling result passed to output setup and finalization."""

    sample_indices: Mapping[int, tuple[int, ...]]
    sampled_frames: tuple[dict[str, Any], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(kw_only=True, slots=True, frozen=True)
class AuxiliarySegmentationOutputs:
    """Describe how one extension processor's frame outputs are consumed.

    Attributes:
        processor_name: Device-pipeline processor key enabled for sampled
            frames.
        mask_output: Output-buffer key holding the ``uint8[H, W]`` mask stored
            in ``mask_format``.
        mask_root: Root directory receiving ``<camera_id>/<frame>.png`` or
            ``<camera_id>/<frame>.rle.npz`` masks.
        mask_format: ``png`` stores grayscale PNGs, ``rle`` stores run-length
            encoded ``.rle.npz`` files.
        statistics_output: Optional output-buffer key holding per-frame
            counters.
        create_statistics: Optional per-camera counter accumulator factory.
            Required when ``statistics_output`` is set.
        mask_frames: Optional absolute indices selecting semantic output.
        active_label_ids: Resolved labels per camera and absolute frame index; kept on the host.
        instance_output_root: Optional root for native per-camera instance stores.
        instance_classes: Ordered ``(label_id, name)`` pairs per camera; native
            stored class indices refer to this order.
        instance_checkpoint: Checkpoint path recorded in native instance metadata.
        instance_dataset_name: Extension dataset name recorded in instance metadata.
        instance_method: Extension method identifier recorded in instance metadata.
        instance_colors: RGB colors keyed by label ID; serialized in instance_classes order.
        instance_camera_mask_input: Optional device-input key for a separate
            nearest-resized camera mask used by instance filtering.
    """

    processor_name: str
    mask_output: str
    mask_root: Path
    mask_format: PixelMaskFormat = "png"
    statistics_output: str | None = None
    create_statistics: Callable[[], AuxiliaryFrameStatistics] | None = None
    mask_frames: Mapping[str, frozenset[int]] | None = None
    active_label_ids: Mapping[str, Mapping[int, tuple[int, ...]]] = field(default_factory=dict)
    instance_output_root: Path | None = None
    instance_classes: Mapping[str, tuple[tuple[int, str], ...]] = field(default_factory=dict)
    instance_camera_mask_input: str | None = None
    instance_checkpoint: str = ""
    instance_dataset_name: str = ""
    instance_method: str = ""
    instance_colors: Mapping[int, tuple[int, int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject an unknown mask format before any frame is processed."""
        if self.mask_format not in PIXEL_MASK_SUFFIXES:
            raise ValueError(f"mask_format must be one of {tuple(PIXEL_MASK_SUFFIXES)}, got {self.mask_format!r}")


class AuxiliarySegmentationOutputHandler(Protocol):
    """Own one run's output configuration and parent-side finalization."""

    @property
    def frame_outputs(self) -> AuxiliarySegmentationOutputs:
        """Return this run's immutable worker output configuration.

        Returns:
            Picklable output configuration forwarded to camera workers.
        """
        ...

    def finalize(
        self,
        *,
        camera_ids: tuple[str, ...],
        camera_statistics: tuple[Mapping[str, Any], ...],
        processor_metadata: Mapping[str, Any],
        wall_time_seconds: float,
    ) -> None:
        """Publish results after every camera worker exits.

        Args:
            camera_ids: Cameras processed in worker order.
            camera_statistics: Accumulated per-camera extension counters.
            processor_metadata: Model metadata reported at device readiness.
            wall_time_seconds: Total shared-segmentation wall time.
        """
        ...


@dataclass(kw_only=True, slots=True, frozen=True)
class SegmentationFrameOutput:
    """Expose host outputs for one completed segmentation frame.

    Fields may alias storage owned or reused by a producer. Consumers handing
    them to asynchronous work must take an ownership copy first.
    """

    semantic_seg: PILImage.Image | None = None
    semantic_seg_logits: NDArray[Any] | None = None
    auxiliary_mask: NDArray[np.uint8] | None = None
    auxiliary_mask_path: Path | None = None


@profile_scope("aux_gen/shared_segmentation:save_auxiliary_mask")
def save_auxiliary_mask(mask_path: Path, mask: NDArray[np.uint8]) -> None:
    """Atomically encode and write one auxiliary mask in the format its suffix names.

    Args:
        mask_path: Final ``.png`` or ``.rle.npz`` destination, which must not
            already exist.
        mask: Single-channel uint8 mask to encode.

    Raises:
        FileExistsError: If ``mask_path`` already exists.
        RuntimeError: If the mask cannot be encoded or stored.
        ValueError: If an RLE mask is not a nonempty 2D uint8 image.
    """
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if mask_path.name.endswith(RLE_MASK_SUFFIX):
            save_pixel_mask_rle(mask_path, mask)
        else:
            write_mask_file_atomically(mask_path, lambda stream: PILImage.fromarray(mask).save(stream, format="PNG"))
    # Existing masks imply stale or mixed output; never silently clobber them.
    except FileExistsError:
        raise
    except OSError as error:
        raise RuntimeError(f"Could not write auxiliary mask: {mask_path}") from error


@dataclass(frozen=True, slots=True)
class PendingSharedSegmentationFrame:
    """Add segmentation presentation state to a pending device frame."""

    device_frame: PendingDeviceFrame
    vis_path: Path | None


@dataclass(kw_only=True, slots=True)
class SharedSegmentationFrameProcessor:
    """Submit segmentation frames and resolve their outputs in order."""

    stuff_colors: NDArray[np.uint8]
    processor_inputs: tuple[DeviceFrameSharedArrayDescriptor, ...]
    client: SharedDeviceFrameClient
    include_mask2former: bool = True
    auxiliary_outputs: AuxiliarySegmentationOutputs | None = None
    auxiliary_sample_indices: frozenset[int] = frozenset()
    camera_id: str | None = None
    camera_frame_range_start: int = 0
    image_conditions: CameraImageConditionRequests | None = None
    _auxiliary_statistics: AuxiliaryFrameStatistics | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Create this camera's counter accumulator when one is configured."""
        if self.auxiliary_outputs is not None and self.auxiliary_outputs.create_statistics is not None:
            self._auxiliary_statistics = self.auxiliary_outputs.create_statistics()

    def __call__(
        self,
        request_id: int,
        frame_timestamp_us: int,
        decoded_image: Any,
        vis_path: Path | None,
    ) -> PendingSharedSegmentationFrame | None:
        """Submit one decoded frame without waiting for its device result."""
        enabled_processors = {MASK2FORMER_PROCESSOR} if self.include_mask2former else set()
        if self.auxiliary_outputs is not None and request_id in self.auxiliary_sample_indices:
            enabled_processors.add(self.auxiliary_outputs.processor_name)
        condition_inputs = (
            self.image_conditions.inputs.get(self.camera_frame_range_start + request_id)
            if self.image_conditions is not None
            else None
        )
        if condition_inputs is not None:
            assert self.image_conditions is not None
            enabled_processors.add(self.image_conditions.processor_name)
        pending_frame = self.client.submit(
            request_id=request_id,
            enabled_processors=frozenset(enabled_processors),
            image=decoded_image,
            processor_inputs=self.processor_inputs,
            request_inputs=condition_inputs,
            frame=DeviceFrameContext(
                self.client.worker_id,
                request_id,
                self.camera_id or "",
                frame_timestamp_us,
                (
                    self.auxiliary_outputs.active_label_ids.get(self.camera_id or "", {}).get(
                        self.camera_frame_range_start + request_id, ()
                    )
                    if self.auxiliary_outputs is not None
                    else ()
                ),
            ),
        )
        if pending_frame is None:
            return None
        return PendingSharedSegmentationFrame(
            device_frame=pending_frame,
            vis_path=vis_path,
        )

    def resolve(
        self, pending_frame: PendingSharedSegmentationFrame, *, resolved: ResolvedDeviceFrame | None = None
    ) -> SegmentationFrameOutput:
        """Resolve one submitted frame into host-owned segmentation outputs.

        Args:
            pending_frame: Request and optional visualization destination.
            resolved: Optional already-consumed transport result, avoiding a
                second resolve when the host also writes native instances.

        Returns:
            Host-owned segmentation arrays, optional visualization and counters.

        Raises:
            RuntimeError: If an enabled processor omits required outputs or the
                service reports a failure.
        """
        resolved = resolved or self.client.resolve(
            pending_frame.device_frame,
            include_input=pending_frame.vis_path is not None,
        )
        labels = resolved.outputs.get(SEMANTIC_LABELS_OUTPUT)
        if self.include_mask2former and labels is None:
            raise RuntimeError("Enabled Mask2Former processor did not return semantic labels")
        semantic_seg_logits = resolved.outputs.get(SEMANTIC_LOGITS_OUTPUT)
        if pending_frame.vis_path is not None and labels is not None:
            if resolved.input_image is None:
                raise RuntimeError("Shared device-frame client omitted the requested input image")
            save_mask2former_visualization(
                resolved.input_image,
                labels,
                self.stuff_colors,
                pending_frame.vis_path,
                resolved.outputs.get(SEMANTIC_UNCERTAINTY_OUTPUT),
            )
        auxiliary_mask = None
        auxiliary_mask_path = None
        if self.auxiliary_outputs is not None:
            if pending_frame.device_frame.request.request_id in self.auxiliary_sample_indices:
                if self.auxiliary_outputs.mask_output not in resolved.outputs:
                    raise RuntimeError(
                        f"Sampled frame omitted auxiliary mask output: {self.auxiliary_outputs.mask_output}"
                    )
            auxiliary_mask = resolved.outputs.get(self.auxiliary_outputs.mask_output)
        if auxiliary_mask is not None:
            assert self.auxiliary_outputs is not None
            if self.camera_id is None:
                raise RuntimeError("Auxiliary mask output received without a camera ID")
            source_frame_index = self.camera_frame_range_start + pending_frame.device_frame.request.request_id
            mask_name = f"{source_frame_index:06d}{PIXEL_MASK_SUFFIXES[self.auxiliary_outputs.mask_format]}"
            auxiliary_mask_path = self.auxiliary_outputs.mask_root / self.camera_id / mask_name
            self._accumulate_auxiliary_statistics(resolved.outputs)
            if (
                self.auxiliary_outputs.mask_frames is not None
                and source_frame_index not in self.auxiliary_outputs.mask_frames.get(self.camera_id, ())
            ):
                auxiliary_mask = None
                auxiliary_mask_path = None
        return SegmentationFrameOutput(
            semantic_seg=labels_to_paletted_image(labels) if labels is not None else None,
            semantic_seg_logits=semantic_seg_logits,
            auxiliary_mask=auxiliary_mask,
            auxiliary_mask_path=auxiliary_mask_path,
        )

    def _accumulate_auxiliary_statistics(self, outputs: Mapping[str, NDArray[Any]]) -> None:
        """Fold one frame's extension counters into this camera's totals.

        Each camera is resolved by one worker, so it can accumulate locally and
        publish a single camera record when processing finishes.
        """
        assert self.auxiliary_outputs is not None
        statistics_output = self.auxiliary_outputs.statistics_output
        if statistics_output is None:
            return
        if self._auxiliary_statistics is None:
            raise RuntimeError("Auxiliary statistics output requires a statistics accumulator")
        statistics = outputs.get(statistics_output)
        if statistics is None:
            raise RuntimeError("Auxiliary mask output arrived without its statistics output")
        self._auxiliary_statistics.accumulate(statistics)

    def auxiliary_camera_statistics(self) -> Mapping[str, Any] | None:
        """Return one aggregate record for this camera's sampled frames.

        Returns:
            The extension's accumulated counters for this camera, or ``None``
            when no auxiliary frames were sampled or no counters are collected.

        Raises:
            RuntimeError: If samples were configured without a camera ID.
        """
        if not self.auxiliary_sample_indices or self._auxiliary_statistics is None:
            return None
        if self.camera_id is None:
            raise RuntimeError("Auxiliary statistics require a camera ID")
        return self._auxiliary_statistics.camera_record(self.camera_id)

    def close(self) -> None:
        """Close every shared-memory attachment borrowed by this processor."""
        self.client.close()
