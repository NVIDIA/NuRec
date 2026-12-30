# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check host index domains without allocating large tensors or launching CUDA."""

import pytest

from nurec.models.gaussians.collect.dense_collector_index_contract import checked_launch, checked_total_rows


@pytest.mark.parametrize(
    "args, blocks",
    [
        ((0, 0, 0, 48, 256), 0),
        ((0, 1, 1, 48, 256), 1),
        ((13, 257, 270, 48, 256), 2),
        ((0, (2**32) - 256, (2**32) - 256, 48, 256), (2**24) - 1),
        (((2**32) - 2, 1, (2**32) - 1, 48, 128), 1),
        ((0, (2**32) - 1, (2**32) - 1, 1, 256), 2**24),
    ],
)
def test_exact_grid_count_retains_tail_up_to_uint32_rows(args, blocks):
    assert checked_launch(*args) == blocks


@pytest.mark.parametrize(
    "args, message",
    [
        ((-1, 1, 1, 48, 256), "offset"),
        ((0, True, 1, 48, 256), "count"),
        ((0, 1.0, 1, 48, 256), "count"),
        ((1, 2, 2, 48, 256), "span"),
        ((0, 1, (2**63) - 1, 2, 256), "span"),
        ((0, 2**32, 2**32, 48, 256), "uint32"),
        (((2**32) + 7, 1, (2**32) + 8, 48, 128), "uint32"),
        ((0, 2**40, 2**40, 1, 256), "uint32"),
        # The rows fit, the thread ids of the last block of 7 do not.
        ((0, (2**32) - 1, (2**32) - 1, 1, 7), "uint32"),
        ((0, 1, 1, 0, 256), "positive"),
        ((0, 1, 1, 48, 0), "positive"),
        ((0, 2**63, 2**63, 1, 256), "signed64"),
    ],
)
def test_invalid_span_or_narrowing_is_rejected(args, message):
    with pytest.raises(ValueError, match=message):
        checked_launch(*args)


@pytest.mark.parametrize("total_rows", [0, 1, (2**32) - 1])
def test_total_rows_within_uint32_are_accepted(total_rows):
    assert checked_total_rows(total_rows) == total_rows


@pytest.mark.parametrize(
    "total_rows, message",
    [
        (2**32, "uint32"),
        (2**40, "uint32"),
        (-1, "signed64"),
        (True, "signed64"),
        (1.0, "signed64"),
        (2**63, "signed64"),
    ],
)
def test_total_rows_beyond_uint32_are_rejected(total_rows, message):
    with pytest.raises(ValueError, match=message):
        checked_total_rows(total_rows)
