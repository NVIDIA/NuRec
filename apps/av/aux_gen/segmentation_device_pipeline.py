# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight configuration for shared segmentation device pipelines."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Iterator

import torch

from apps.av.aux_gen.device_frame import (
    AuxiliaryProcessorFactory,
    DeviceFrameOutputSpec,
    DeviceFramePipeline,
    DeviceFrameProcessor,
    processor_directory,
)
from apps.av.aux_gen.profiling import profile_scope
from nurec.utils.cleanup import run_cleanup


MASK2FORMER_PROCESSOR = "mask2former"
SAM2_PROCESSOR = "sam2"
CAMERA_MASK_INPUT = "camera_mask"
SEMANTIC_LABELS_OUTPUT = "semantic_labels"
SEMANTIC_LOGITS_OUTPUT = "semantic_logits"
SEMANTIC_UNCERTAINTY_OUTPUT = "semantic_uncertainty"
SAM2_MASK_OUTPUT = "sam2_mask"


def _mask2former_output_specs(
    resolution: tuple[int, int],
    *,
    estimate_logits: bool,
    include_uncertainty: bool = False,
    num_classes: int,
) -> tuple[DeviceFrameOutputSpec, ...]:
    """Build the Mask2Former output contract for one frame resolution.

    Args:
        resolution: Raw image resolution as ``(width, height)`` pixels.
        estimate_logits: Whether to include per-class semantic logits.
        include_uncertainty: Whether to include the semantic uncertainty mask.
        num_classes: Number of Mask2Former semantic classes. Required to be
            positive when ``estimate_logits`` is enabled.

    Returns:
        Ordered output specs for Mask2Former. The required labels output is
        ``semantic_labels`` with dtype ``torch.uint8`` and shape ``[H, W]``.
        When requested, logits are ``semantic_logits`` with dtype
        ``torch.float16`` and shape ``[H, W, C]`` where ``C == num_classes``.
        When requested, uncertainty is ``semantic_uncertainty`` with dtype
        ``torch.uint8`` and shape ``[H, W]``.

    Raises:
        ValueError: If logits are requested with ``num_classes <= 0``.
    """
    width, height = resolution
    specs = [DeviceFrameOutputSpec(SEMANTIC_LABELS_OUTPUT, (height, width), torch.uint8)]
    if estimate_logits:
        if num_classes <= 0:
            raise ValueError(f"Mask2Former logits require a positive class count, got {num_classes}")
        specs.append(
            DeviceFrameOutputSpec(
                SEMANTIC_LOGITS_OUTPUT,
                (height, width, num_classes),
                torch.float16,
            )
        )
    if include_uncertainty:
        specs.append(DeviceFrameOutputSpec(SEMANTIC_UNCERTAINTY_OUTPUT, (height, width), torch.uint8))
    return tuple(specs)


def _sam2_output_specs(resolution: tuple[int, int]) -> tuple[DeviceFrameOutputSpec, ...]:
    """Build the promptless SAM2 output contract for one frame resolution.

    Args:
        resolution: Raw image resolution as ``(width, height)`` pixels.

    Returns:
        A single ``sam2_mask`` output spec with dtype ``torch.uint8`` and
        shape ``[H, W]``.
    """
    width, height = resolution
    return (DeviceFrameOutputSpec(SAM2_MASK_OUTPUT, (height, width), torch.uint8),)


def segmentation_output_specs(
    resolution: tuple[int, int],
    *,
    estimate_logits: bool,
    include_uncertainty: bool = False,
    num_classes: int,
    include_sam2: bool,
    auxiliary_specs: tuple[DeviceFrameOutputSpec, ...] = (),
    include_mask2former: bool = True,
) -> tuple[DeviceFrameOutputSpec, ...]:
    """Compose output specs for the shared segmentation service contract.

    Args:
        resolution: Raw image resolution as ``(width, height)`` pixels. Each
            returned output shape uses ``height`` before ``width``.
        estimate_logits: Whether Mask2Former should produce
            ``semantic_logits``.
        include_uncertainty: Whether Mask2Former should produce
            ``semantic_uncertainty``.
        num_classes: Number of Mask2Former semantic classes. Required to be
            positive when ``estimate_logits`` is enabled.
        include_sam2: Whether to append the promptless SAM2 ``sam2_mask``
            output.
        auxiliary_specs: Outputs declared by an extension-owned processor.
        include_mask2former: Whether to allocate semantic-label outputs.

    Returns:
        Ordered output specs for parent allocation and service validation:
        Mask2Former labels first, optional Mask2Former logits and uncertainty
        next, followed by optional SAM2 and extension outputs. Shapes are
        unbatched per-frame tensors and dtypes match the CUDA/shared-memory
        staging buffers.

    Raises:
        ValueError: If logits are requested with ``num_classes <= 0``.
    """
    return (
        *(
            _mask2former_output_specs(
                resolution,
                estimate_logits=estimate_logits,
                include_uncertainty=include_uncertainty,
                num_classes=num_classes,
            )
            if include_mask2former
            else ()
        ),
        *(_sam2_output_specs(resolution) if include_sam2 else ()),
        *auxiliary_specs,
    )


@dataclass(frozen=True, slots=True)
class _ProcessorInitialization:
    """One loader and its cache scope; a None resolution shares across sizes."""

    key: tuple[str, tuple[int, int] | None]
    load: Callable[[], Any]
    publishes_classes: bool = False


@dataclass(slots=True)
class SegmentationDeviceFramePipelineFactory:
    """Initialize independent processors concurrently inside the GPU service.

    An extending entrypoint may supply one additional processor through
    ``auxiliary_processor`` and additional image-condition processors through
    ``condition_processors``. These and SAM2 are cached across resolutions;
    Mask2Former is cached per resolution. All use the same initialization path,
    and this module never names or imports extension models. Supplemental
    TensorRT manifest paths travel in ``trt_pack_manifests`` into spawned workers.

    The estimator import intentionally occurs only when a GPU service invokes
    the factory. Parent and CPU camera-worker processes can import and pickle
    this configuration without importing MMSeg, SAM2, or other model stacks.
    """

    estimate_logits: bool
    enable_trt: bool
    include_sam2: bool
    include_mask2former: bool = True
    output_uncertainty_mask: bool = False
    auxiliary_processor: AuxiliaryProcessorFactory | None = None
    condition_processors: tuple[AuxiliaryProcessorFactory, ...] = ()
    trt_pack_manifests: tuple[str, ...] = ()
    trt_attention_backend: str = "auto"
    _processors: dict[tuple[str, tuple[int, int] | None], Any] = field(default_factory=dict, init=False, repr=False)

    def output_specs(
        self,
        resolution: tuple[int, int],
        *,
        num_classes: int,
    ) -> tuple[DeviceFrameOutputSpec, ...]:
        """Return the transport contract produced by this factory.

        Args:
            resolution: Raw image resolution as ``(width, height)``.
            num_classes: Number of Mask2Former semantic classes.

        Returns:
            Ordered output specifications for all configured processors.
        """
        return segmentation_output_specs(
            resolution,
            estimate_logits=self.estimate_logits,
            include_uncertainty=self.output_uncertainty_mask,
            num_classes=num_classes,
            include_sam2=self.include_sam2,
            include_mask2former=self.include_mask2former,
            auxiliary_specs=(
                () if self.auxiliary_processor is None else self.auxiliary_processor.output_specs(resolution)
            )
            + tuple(spec for factory in self.condition_processors for spec in factory.output_specs(resolution)),
        )

    @profile_scope("aux_gen/segmentation_device_pipeline:SegmentationDeviceFramePipelineFactory.__call__")
    def __call__(self, resolution: tuple[int, int]) -> DeviceFramePipeline:
        """Create a device pipeline for one image resolution.

        Args:
            resolution: Raw image resolution as ``(width, height)``.

        Returns:
            A pipeline containing optional Mask2Former, shared SAM2, and an
            optional extension-owned processor initialized on the current CUDA
            device.
        """
        factories = {
            **({"auxiliary": self.auxiliary_processor} if self.auxiliary_processor is not None else {}),
            **{f"condition_{index}": factory for index, factory in enumerate(self.condition_processors)},
        }
        needs_classes = any(
            (name, None) not in self._processors and getattr(factory, "requires_semantic_class_names", True)
            for name, factory in factories.items()
        )
        classes_ready: Future[tuple[str, ...]] | None = Future() if self.include_mask2former and needs_classes else None
        initializers = []
        if self.include_mask2former:
            initializers.append(
                _ProcessorInitialization(
                    (MASK2FORMER_PROCESSOR, resolution),
                    partial(
                        _initialize_mask2former,
                        list(resolution),
                        estimate_logits=self.estimate_logits,
                        enable_trt=self.enable_trt,
                        trt_pack_manifests=self.trt_pack_manifests,
                        trt_attention_backend=self.trt_attention_backend,
                        output_uncertainty_mask=self.output_uncertainty_mask,
                        classes_ready=classes_ready,
                    ),
                    publishes_classes=True,
                )
            )
        if self.include_sam2:
            from apps.av.aux_gen.estimators import PromptlessSAM2EgoMaskEstimator

            initializers.append(
                _ProcessorInitialization(
                    (SAM2_PROCESSOR, None), partial(_initialize_processor, PromptlessSAM2EgoMaskEstimator)
                )
            )
        initializers.extend(
            _ProcessorInitialization((name, None), partial(_initialize_extension_processor, factory, classes_ready))
            for name, factory in factories.items()
        )
        with _initialization_service(max_workers=max(1, len(initializers))) as pool:
            futures: list[Future[Any]] = []
            for initialization in initializers:
                if initialization.key in self._processors:
                    future: Future[Any] = Future()
                    future.set_result(self._processors[initialization.key])
                else:
                    future = pool.submit(initialization.load)
                if initialization.publishes_classes and classes_ready is not None:
                    # Covers cached metadata and failures before the loader runs.
                    future.add_done_callback(partial(_publish_semantic_classes, classes_ready=classes_ready))
                futures.append(future)
            initialized = {job.key: future.result() for job, future in zip(initializers, futures, strict=True)}
        self._processors.update(initialized)
        processors = processor_directory(*initialized.values())
        mask2former = initialized.get((MASK2FORMER_PROCESSOR, resolution))
        return DeviceFramePipeline(
            input_spec=(
                mask2former.get_device_input_spec()
                if mask2former is not None
                else ((1, 3, resolution[1], resolution[0]), torch.uint8)
            ),
            processors=processors,
        )


def _initialize_extension_processor(
    factory: AuxiliaryProcessorFactory, classes_ready: Future[tuple[str, ...]] | None
) -> DeviceFrameProcessor:
    """Initialize one independent image processor after any required vocabulary.

    Args:
        factory: Picklable configuration for the concrete processor.
        classes_ready: Optional semantic vocabulary promise from Mask2Former.

    Returns:
        Ready processor on this initialization thread's selected CUDA device.
    """
    classes = (
        classes_ready.result()
        if classes_ready is not None and getattr(factory, "requires_semantic_class_names", True)
        else ()
    )
    return _initialize_processor(partial(factory, semantic_class_names=classes))


def _publish_semantic_classes(initialization: Future[Any], classes_ready: Future[tuple[str, ...]]) -> None:
    """Publish cached class names or release waiters when initialization fails."""
    if classes_ready.done():
        return
    if initialization.cancelled():
        classes_ready.cancel()
    elif (error := initialization.exception()) is not None:
        classes_ready.set_exception(error)
    else:
        classes_ready.set_result(tuple(initialization.result().stuff_classes))


def _initialize_processor(factory: Callable[[], Any]) -> Any:
    """Construct a processor and finish lazy model loading through metadata()."""
    processor = factory()
    _ = processor.metadata()
    return processor


def _initialize_mask2former(
    resolution: list[int], *, classes_ready: Future[tuple[str, ...]] | None = None, **kwargs: Any
) -> Any:
    """Build the estimator for resolution with kwargs; return it when ready.

    Publish class names or import/construction failure through classes_ready.
    Initialization failures also propagate to the caller.
    """
    try:
        from apps.av.aux_gen.estimators import Mask2FormerSegmentationEstimator

        if classes_ready is not None and kwargs.get("enable_trt", True):
            kwargs["on_dataset_meta"] = lambda meta: classes_ready.set_result(tuple(meta["classes"]))
        processor = Mask2FormerSegmentationEstimator(resolution, **kwargs)
        if classes_ready is not None and not classes_ready.done():
            classes_ready.set_result(tuple(processor.stuff_classes))
        return processor
    except Exception as error:
        if classes_ready is not None and not classes_ready.done():
            classes_ready.set_exception(error)
        raise


@contextmanager
def _initialization_service(max_workers: int = 3) -> Iterator[ThreadPoolExecutor]:
    """Initialize independent models concurrently and wait before publishing them.

    Each worker selects the caller's CUDA device. Model construction uses the
    default CUDA stream; CPU construction and checkpoint reads can overlap.
    Exiting joins every worker and synchronizes CUDA, including on failure.
    Callers obtain results through futures so loader exceptions propagate.

    Args:
        max_workers: Maximum number of concurrent initialization threads.

    Yields:
        A thread pool accepting model initialization callables.

    Raises:
        ValueError: If max_workers is not positive.
        RuntimeError: If CUDA initialization or synchronization fails.
    """
    device_id = torch.cuda.current_device() if torch.cuda.is_available() else None
    error: BaseException | None = None
    try:
        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="model-init",
            initializer=partial(torch.cuda.set_device, device_id) if device_id is not None else None,
        ) as pool:
            yield pool
    except BaseException as initialization_error:
        error = initialization_error
        raise
    finally:
        if device_id is not None:
            run_cleanup(partial(torch.cuda.synchronize, device_id), error)
