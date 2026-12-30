# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUDA IPC buffers of one batch, across the sessions its items name."""

import logging

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IpcSlot:
    """Where one batch item is delivered: its session, and a buffer the client hands back."""

    session_id: str
    released_buffer_id: Optional[int] = None


class IpcBatch:
    """One buffer per slot, reserved up front from the session each slot names.

    Either every slot gets a buffer or the batch is rejected. A batch rejected only for lack
    of free buffers still applies every released_buffer_id it carries; an invalid batch
    changes nothing.

    stage() queues a frame for its buffer and flush() packs the queued frames. An item that
    fails gives its buffer back with release(). As a context manager, leaving the block on an
    exception gives back every buffer, since none reached the client.
    """

    def __init__(
        self,
        manager: Any,
        slots: Mapping[int, IpcSlot],
        raise_if_fatal: Callable[[Exception], None] = lambda error: None,
    ) -> None:
        """
        Args:
            manager: The native IpcManager; unused when there are no slots.
            slots: The batch items delivered over CUDA IPC, by item index.
            raise_if_fatal: Called with an error raised while giving a buffer back. It may
                re-raise; otherwise the error is logged and cleanup continues.
        """
        self._manager = manager
        self._slots = slots
        self._raise_if_fatal = raise_if_fatal
        self._staged: dict[str, list[tuple[int, Any]]] = {}  # session id -> (buffer id, frame)
        reserved = (
            manager.reserve_batch([(slot.session_id, slot.released_buffer_id) for slot in slots.values()])
            if slots
            else []
        )
        self.buffer_ids: dict[int, int] = dict(zip(slots, reserved))  # item index -> buffer id

    def __enter__(self) -> "IpcBatch":
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        if exc_type is not None:
            self.release_all()

    def stage(self, index: int, frame: Any) -> None:
        """Queue a frame for the item's buffer, and hold it until flush() has packed it.

        The frame is an (H, W, 3) float32 CUDA tensor, or anything with its shape, stride()
        and data_ptr(). Raises if it does not fit the item's session.
        """
        session_id = self._slots[index].session_id
        self._manager.require_fit(session_id, frame.shape[0], frame.shape[1])
        self._staged.setdefault(session_id, []).append((self.buffer_ids[index], frame))

    def flush(self, stream_ptr: int) -> None:
        """Pack the queued frames on the CUDA stream, one native call per session."""
        for session_id, frames in self._staged.items():
            self._manager.write_reserved_buffers(
                session_id,
                [
                    (buffer_id, frame.data_ptr(), frame.stride(0), frame.shape[0], frame.shape[1])
                    for buffer_id, frame in frames
                ],
                stream_ptr,
            )

    def release(self, index: int) -> None:
        """Give back the buffer of an item that is not delivered; a no-op for other items."""
        buffer_id = self.buffer_ids.pop(index, None)
        if buffer_id is None:
            return
        try:
            self._manager.release_buffer(self._slots[index].session_id, buffer_id)
        except Exception as error:
            self._raise_if_fatal(error)
            log.exception("CUDA IPC buffer cleanup failed")

    def release_all(self) -> None:
        for index in list(self.buffer_ids):
            self.release(index)
