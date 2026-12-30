# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reassemble inference tensor slices without copying already packed storage."""

from collections.abc import Sequence

import torch


def shares_tensor_view(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two tensors describe exactly the same logical storage view."""
    return (
        left.layout == right.layout == torch.strided
        and left.device == right.device
        and left.device.type != "meta"
        and left.dtype == right.dtype
        and not left.is_quantized
        and not right.is_quantized
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.storage_offset() == right.storage_offset()
        and left.is_conj() == right.is_conj()
        and left.is_neg() == right.is_neg()
        and left.untyped_storage()._cdata == right.untyped_storage()._cdata
    )


def _adjacent_rows(tensors: Sequence[torch.Tensor]) -> bool:
    """Recognize ordered, nonoverlapping slices that can safely share one concatenated inference view."""
    if not tensors:
        return False
    first = tensors[0]
    if (
        first.layout != torch.strided
        or first.device.type == "meta"
        or first.is_quantized
        or first.ndim == 0
        or any(size == 0 for size in first.shape)
        or any(stride <= 0 for stride in first.stride())
        or (torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors))
    ):
        return False
    # Reject overlapping rows. Padding within a row is safe (e.g. ray directions
    # are the final three columns of a six-column origin/direction tensor).
    row_span = 1 + sum((size - 1) * stride for size, stride in zip(first.shape[1:], first.stride()[1:]))
    if first.stride(0) < row_span:
        return False
    offset = first.storage_offset()
    storage = first.untyped_storage()._cdata
    for tensor in tensors:
        if (
            tensor.layout != torch.strided
            or tensor.device != first.device
            or tensor.dtype != first.dtype
            or tensor.is_quantized
            or tensor.ndim != first.ndim
            or tensor.shape[1:] != first.shape[1:]
            or tensor.shape[0] == 0
            or tensor.stride() != first.stride()
            or tensor.storage_offset() != offset
            or tensor.is_conj() != first.is_conj()
            or tensor.is_neg() != first.is_neg()
            or tensor.untyped_storage()._cdata != storage
        ):
            return False
        offset += tensor.shape[0] * first.stride(0)
    return True


def cat_views_or_copy(tensors: Sequence[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """Concatenate adjacent inference rows as a view, otherwise use torch.cat.

    The returned tensor may alias its inputs. Only dimension zero is optimized;
    other dimensions, differentiable operations, reordered slices, overlapping
    rows and independent allocations retain PyTorch's concatenation behavior.
    Strided rows are supported, so callers requiring dense storage must request
    .contiguous() explicitly.
    """
    if dim == 0 and _adjacent_rows(tensors):
        first = tensors[0]
        return first.as_strided(
            (sum(tensor.shape[0] for tensor in tensors), *first.shape[1:]),
            first.stride(),
            first.storage_offset(),
        )
    return torch.cat(tuple(tensors), dim=dim)


def stack_views_or_copy(tensors: Sequence[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """Stack adjacent equal-shaped inference views without repacking their data.

    As with cat_views_or_copy, the fast path aliases its inputs and all other
    layouts preserve the ordinary PyTorch fallback.
    """
    if dim == 0 and _adjacent_rows(tensors) and all(tensor.shape == tensors[0].shape for tensor in tensors):
        first = tensors[0]
        return first.as_strided(
            (len(tensors), *first.shape),
            (first.shape[0] * first.stride(0), *first.stride()),
            first.storage_offset(),
        )
    return torch.stack(tuple(tensors), dim=dim)
