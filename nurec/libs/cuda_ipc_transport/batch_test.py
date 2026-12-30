# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""IpcBatch against a stand-in manager: what it reserves, gives back and packs."""

from types import SimpleNamespace
from unittest import mock

import pytest

from nurec.libs.cuda_ipc_transport import IpcBatch, IpcSlot


def _frame(height: int, width: int, pointer: int) -> SimpleNamespace:
    """What stage() needs of an (H, W, 3) float32 tensor."""
    return SimpleNamespace(shape=(height, width, 3), stride=lambda axis: width * 3, data_ptr=lambda: pointer)


def test_reserves_one_buffer_per_slot_in_a_single_call():
    manager = mock.MagicMock()
    manager.reserve_batch.return_value = [9, 4, 5]

    batch = IpcBatch(manager, {0: IpcSlot("b", 2), 2: IpcSlot("a"), 3: IpcSlot("a", 1)})  # item 1 is not IPC

    manager.reserve_batch.assert_called_once_with([("b", 2), ("a", None), ("a", 1)])
    assert batch.buffer_ids == {0: 9, 2: 4, 3: 5}


def test_without_ipc_items_the_manager_is_not_used():
    assert IpcBatch(None, {}).buffer_ids == {}


def test_gives_each_buffer_back_once():
    manager = mock.MagicMock()
    manager.reserve_batch.return_value = [3, 5]
    manager.release_buffer.side_effect = RuntimeError("release failed")

    with IpcBatch(manager, {0: IpcSlot("a"), 1: IpcSlot("b")}) as batch:
        batch.release(0)  # a failed item; the cleanup failure is logged, not raised
    assert batch.buffer_ids == {1: 5}  # a normal exit keeps the delivered buffer
    manager.release_buffer.assert_called_once_with("a", 3)

    with pytest.raises(ValueError, match="batch failed"):
        with batch:
            raise ValueError("batch failed")
    assert manager.release_buffer.call_args_list == [mock.call("a", 3), mock.call("b", 5)]
    assert batch.buffer_ids == {}


def test_cleanup_error_can_be_escalated():
    manager = mock.MagicMock()
    manager.reserve_batch.return_value = [3]
    manager.release_buffer.side_effect = RuntimeError("fatal")

    def raise_if_fatal(error):
        raise error

    batch = IpcBatch(manager, {0: IpcSlot("a")}, raise_if_fatal=raise_if_fatal)
    with pytest.raises(RuntimeError, match="fatal"):
        batch.release(0)


def test_packs_staged_frames_per_session_with_their_own_sizes():
    manager = mock.MagicMock()
    manager.reserve_batch.return_value = [0, 7, 1]
    batch = IpcBatch(manager, {0: IpcSlot("small"), 1: IpcSlot("large"), 2: IpcSlot("small")})

    batch.stage(0, _frame(2, 3, pointer=100))
    batch.stage(1, _frame(4, 5, pointer=200))
    batch.stage(2, _frame(2, 3, pointer=300))
    batch.flush(stream_ptr=42)

    assert manager.require_fit.call_args_list == [
        mock.call("small", 2, 3),
        mock.call("large", 4, 5),
        mock.call("small", 2, 3),
    ]
    assert manager.write_reserved_buffers.call_args_list == [
        mock.call("small", [(0, 100, 9, 2, 3), (1, 300, 9, 2, 3)], 42),
        mock.call("large", [(7, 200, 15, 4, 5)], 42),
    ]


def test_a_frame_that_does_not_fit_is_not_staged():
    manager = mock.MagicMock()
    manager.reserve_batch.return_value = [0]
    manager.require_fit.side_effect = ValueError("frame dimensions 3x6 do not fit")
    batch = IpcBatch(manager, {0: IpcSlot("a")})

    with pytest.raises(ValueError, match="do not fit"):
        batch.stage(0, _frame(6, 3, pointer=100))
    batch.flush(stream_ptr=42)

    manager.write_reserved_buffers.assert_not_called()
