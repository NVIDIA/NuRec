# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import TypeVar, cast

import torch


_STAGING_BYTES = 32 * 1024 * 1024
_MIN_STAGED_BYTES = 1024 * 1024
# CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES in cuda.h.
_USES_HOST_PAGE_TABLES = 100
# cudaErrorMemoryAllocation in the CUDA runtime.
_CUDA_MEMORY_ALLOCATION = 2
_Module = TypeVar("_Module", bound=torch.nn.Module)
_Loaded = TypeVar("_Loaded")


def use_pinned_checkpoint_staging(device: str | torch.device) -> bool:
    """Check whether the CUDA device uses host page tables for pageable memory."""
    # Direct uploads from lazily mapped checkpoints can incur GPU page faults,
    # with the largest overhead observed on 4 KiB host pages.
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    driver.cuInit.argtypes = (ctypes.c_uint,)
    driver.cuDeviceGet.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int)
    driver.cuDeviceGetAttribute.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int)
    ordinal = target.index if target.index is not None else torch.cuda.current_device()
    cuda_device = ctypes.c_int()
    uses_host_page_tables = ctypes.c_int()
    return (
        driver.cuInit(0) == 0
        and driver.cuDeviceGet(ctypes.byref(cuda_device), ordinal) == 0
        and driver.cuDeviceGetAttribute(ctypes.byref(uses_host_page_tables), _USES_HOST_PAGE_TABLES, cuda_device) == 0
        and uses_host_page_tables.value != 0
    )


def load_checkpoint_module(
    load: Callable[..., _Loaded],
    *args: object,
    device: str | torch.device,
    allow_staging: bool = True,
    module_attr: str | None = None,
    state_dict_path: str | None = None,
    load_context: AbstractContextManager[object] | None = None,
    **kwargs: object,
) -> _Loaded:
    """Load an inference module, staging its upload where supported.

    Args:
        load: Module loader that accepts a `device` keyword, returning a module or its owner.
        *args: Positional arguments to the loader.
        device: Final inference device. Direct loads receive this value unchanged.
        allow_staging: Whether this loader can load to CPU for staged upload.
        module_attr: Attribute containing the module when the loader returns its owner.
        state_dict_path: Optional raw state dictionary for a loader that builds an empty module.
            Direct loads preserve the devices stored in the state dictionary.
        load_context: Optional context limited to the loader call.
        **kwargs: Additional keyword arguments to the loader.

    Returns:
        The loader's result with its module on the requested device.
    """
    staging = allow_staging and use_pinned_checkpoint_staging(device)
    with load_context if load_context is not None else nullcontext():
        loaded = load(*args, device="cpu" if staging else device, **kwargs)
    if staging or state_dict_path is not None:
        module = getattr(loaded, module_attr) if module_attr is not None else cast(torch.nn.Module, loaded)
        if state_dict_path is not None:
            module.load_state_dict(
                torch.load(state_dict_path, weights_only=True, map_location="cpu" if staging else None)
            )
        if staging:
            _apply_pinned_upload(module, torch.device(device))
    return loaded


class _PinnedUpload:
    """One bounded pinned buffer shared by a model's large checkpoint tensors."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.buffer: torch.Tensor | None = None

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.is_quantized
            or tensor.is_conj()
            or tensor.is_neg()
            or not tensor.is_contiguous()
            or tensor.numel() * tensor.element_size() < _MIN_STAGED_BYTES
            or tensor.is_pinned()
        ):
            return tensor.to(self.device)

        if self.buffer is None:
            try:
                self.buffer = torch.empty(_STAGING_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
            except torch.OutOfMemoryError:
                return tensor.to(self.device)
            except torch.AcceleratorError as error:
                if getattr(error, "error_code", None) != _CUDA_MEMORY_ALLOCATION:
                    raise
                return tensor.to(self.device)
        size = tensor.numel() * tensor.element_size()
        result = torch.empty_like(tensor, device=self.device)
        source = tensor.reshape(-1).view(torch.uint8)
        destination = result.reshape(-1).view(torch.uint8)
        for offset in range(0, size, _STAGING_BYTES):
            end = min(offset + _STAGING_BYTES, size)
            staging = self.buffer[: end - offset]
            staging.copy_(source[offset:end])
            # A blocking copy finishes reading the reusable buffer on this stream.
            destination[offset:end].copy_(staging)
        return result


def _apply_pinned_upload(module: torch.nn.Module, device: torch.device) -> None:
    with torch.no_grad():
        module._apply(_PinnedUpload(device))
    if getattr(type(module), "to", torch.nn.Module.to) is not torch.nn.Module.to:
        # Framework overrides can also update device state outside the registered tensors.
        module.to(device)


def stage_checkpoint_module(module: _Module, device: str | torch.device, *, allow_staging: bool = True) -> _Module:
    """Move a loaded inference module, preserving its parameter dtypes and layout.

    CUDA devices that use host page tables reuse one 32 MiB pinned buffer
    for large contiguous CPU tensors. Module conversion retains the parameter
    and buffer handling of torch.nn.Module.to. Set `allow_staging=False` for
    ordinary device moves outside checkpoint initialization.
    """
    target = torch.device(device)
    if not allow_staging or not use_pinned_checkpoint_staging(target):
        return module.to(target)
    _apply_pinned_upload(module, target)
    return module


def checkpoint_tensor_transfer(device: str | torch.device) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a transfer that reuses one bounded staging buffer across checkpoint tensors."""
    target = torch.device(device)
    if use_pinned_checkpoint_staging(target):
        return _PinnedUpload(target)
    return lambda tensor: tensor.to(target)


def checkpoint_restore_location(
    device: str | torch.device,
) -> str | Callable[[torch.UntypedStorage, str], torch.UntypedStorage | None] | None:
    """Choose a torch.load map_location for an inference checkpoint.

    CPU preparation maps every storage to CPU. Other loads preserve the saved
    device tags, staging CUDA storages where supported. Each whole storage is
    transferred once so PyTorch can rebuild shared and strided tensor views.
    """
    target = torch.device(device)
    if target.type == "cpu":
        return "cpu"
    if not use_pinned_checkpoint_staging(target):
        return None
    transfers: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}

    def restore(storage: torch.UntypedStorage, location: str) -> torch.UntypedStorage | None:
        if not location.startswith("cuda:"):
            return None
        if location not in transfers:
            transfers[location] = checkpoint_tensor_transfer(location)
        data = torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, 0, (storage.nbytes(),), (1,))
        return transfers[location](data).untyped_storage()

    return restore
