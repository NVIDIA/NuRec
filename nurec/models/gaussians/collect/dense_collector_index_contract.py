# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collector index ABI checks; no data inspection or population truncation.

Collector kernels, dense and segmented, index rows in uint32 and leave the byte
offset to TensorView, which computes it in 64 bits: a tensor may exceed 4 GiB, a
collect may not address rows beyond the uint32 range. Allocated tensor extents use
the nonnegative signed64 domain exposed by PyTorch. Grid dimensions remain the
original direct 1-D CUDA launch. Device-specific launch limits are not widened by
this contract; existing native launch errors propagate unchanged.
"""

_SIGNED64_MAX = (1 << 63) - 1
_UINT32_MAX = (1 << 32) - 1


def _checked_extent(name, value):
    if type(value) is not int or value < 0 or value > _SIGNED64_MAX:
        raise ValueError(f"{name} is outside the nonnegative signed64 tensor domain")


def checked_total_rows(total_rows):
    """Rows of one collect. Every launch writes row + offset below it, so check it before allocating outputs."""
    _checked_extent("total_rows", total_rows)
    if total_rows > _UINT32_MAX:
        raise ValueError("collector rows are outside the uint32 row index of the kernels")
    return total_rows


def checked_launch(offset, count, total_rows, component_width, threads):
    for name, value in (
        ("offset", offset),
        ("count", count),
        ("total_rows", total_rows),
        ("component_width", component_width),
        ("threads", threads),
    ):
        _checked_extent(name, value)
    if threads == 0 or component_width == 0:
        raise ValueError("launch threads and component width must be positive")
    if offset + count > total_rows or total_rows * component_width > _SIGNED64_MAX:
        raise ValueError("collector span is outside the tensor/index domain")
    checked_total_rows(total_rows)
    # Unbounded host arithmetic precedes every narrowing. Same launch geometry.
    blocks = (count + threads - 1) // threads
    # A thread derives its slot from blockIdx * blockDim + threadIdx, so the last launched
    # thread must fit in uint32 as well.
    if blocks * threads - 1 > _UINT32_MAX:
        raise ValueError("collector rows are outside the uint32 row index of the kernels")
    return blocks
