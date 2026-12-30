# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable shared-memory slots that carry tensors from forked worker processes to their parent.

- The parent creates a ``SharedTensorPool`` before forking.
- A worker calls ``pack`` on an object: its tensors are copied into a borrowed slot and the object is
  replaced by a small message.
- Unpickling that message in the parent rebuilds the object and, by default, returns the slot: the tensors are
  private copies.
- With ``pin_slots`` the slots are registered with CUDA as pinned memory and the large tensors of an object view
  their slot instead of being copied. Such an object arrives as a lent buffer, and ``lend_in_turn`` hands the
  objects out and takes each buffer back once the uploads made from it have run. Small tensors are private
  copies in either case.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import io
import itertools
import logging
import os
import pickle
import select
import struct
import tempfile
import termios
import threading
import weakref

from dataclasses import dataclass
from multiprocessing import get_context, resource_sharer
from multiprocessing.reduction import ForkingPickler
from typing import Any, Iterator, TypeVar

import numpy as np
import numpy.typing as npt
import torch

from torch._utils import ExceptionWrapper


logger = logging.getLogger(__name__)

_T = TypeVar("_T")

_SHM_DIR = "/dev/shm"  # NOSONAR - only mkstemp's private files, unlinked at once
_ALIGNMENT = 64
_MIN_SLOT_BYTES = 1 << 20
MAX_SLOTS = 255
_RELEASES_PER_CHECK = 64
_FALLOC_FL_KEEP_SIZE = 0x01
_FALLOC_FL_PUNCH_HOLE = 0x02
# Tensors of a pinned slot at least this large view the slot; smaller ones are copied out of it.
_MIN_VIEW_BYTES = 1 << 16
# How often a writer waiting for a pinned slot checks whether to stop waiting.
_RECHECK_SECONDS = 0.1

_PACKED, _NO_SLOT, _OVERSIZE, _MAX_ITEM_BYTES, _ERRORS = range(5)
_WAIT_FOR_SLOTS, _CLOSED, _SHUTTING_DOWN = range(3)

_pool_ids = itertools.count()
_pools: weakref.WeakValueDictionary[int, SharedTensorPool] = weakref.WeakValueDictionary()


class SharedTensorPoolUnavailable(RuntimeError):
    """Raised when the pool cannot be backed by sparse shared memory on this host."""


class SharedTensorPoolExhausted(RuntimeError):
    """Raised when an active pool runs out of shared memory."""

    def __init__(
        self,
        message: str = "The training loader ran out of /dev/shm. Increase its size or reduce loader prefetch.",
    ) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class SharedTensorPoolStats:
    """Counters summed over all writers.

    Attributes:
        packed: Objects that travelled through a slot.
        no_slot: Objects left unpacked because no slot was free.
        oversize_tensors: Tensors left out of a slot because they did not fit.
        max_item_bytes: Largest number of slot bytes used by one object.
        pack_errors: Objects left unpacked because pickling them raised.
        free_slots: Slots currently available to borrow.
        disabled: Why packing stopped, or ``None`` while it is active.
        viewed: Objects unpacked with tensors that view their pinned slot.
        copied: Objects unpacked with private copies of all their slot tensors.
    """

    packed: int
    no_slot: int
    oversize_tensors: int
    max_item_bytes: int
    pack_errors: int
    free_slots: int
    disabled: str | None
    viewed: int
    copied: int


def _cuda_runtime() -> ctypes.CDLL | None:
    """Return a handle to the CUDA runtime that torch uses, or ``None`` when torch has none."""
    try:
        # Symbols looked up through torch's CUDA library resolve to the runtime it is linked against,
        # whatever other copies of the runtime the process has loaded.
        runtime = ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cuda.so"))
        runtime.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        runtime.cudaHostRegister.restype = ctypes.c_int
        runtime.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        runtime.cudaHostUnregister.restype = ctypes.c_int
        runtime.cudaGetLastError.argtypes = []
        runtime.cudaGetLastError.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return runtime


def _succeeded(runtime: ctypes.CDLL, status: int) -> bool:
    """Return whether a CUDA runtime call that returned ``status`` succeeded, clearing its error when not."""
    if status == 0:
        return True
    # The error stays this thread's last CUDA error otherwise: the next kernel launch here would report it.
    runtime.cudaGetLastError()
    return False


def lend_in_turn(items: Iterator[Any], pool: SharedTensorPool) -> Iterator[Any]:
    """Yield the objects of ``items`` and take the pinned slots of ``pool`` back as the consumer moves on.

    The large tensors of a yielded object view its slot. They hold the object's values until the consumer
    asks for the next object here or calls ``pool.retire_loans()``; before that it must have enqueued its
    uploads of them, to the CUDA device and on the stream that are current in the fetching thread, at this
    fetch and at the next. Dropping or closing this iterator takes nothing back.

    Args:
        items: Objects as they are unpickled in the pool's owner process.
        pool: Pool the objects were packed in.
    """
    while True:
        pool._advance_loans()
        try:
            item = next(items)
        except StopIteration:
            # The consumer asked for more, so it is done with what it has.
            pool.retire_loans()
            return
        yield pool._hand_out(item) if isinstance(item, _Lent) else item


def _stored_elements(size: tuple[int, ...], stride: tuple[int, ...]) -> int:
    """Return how many storage elements a non-empty strided tensor spans."""
    return 1 + sum((length - 1) * step for length, step in zip(size, stride))


def _contiguous_stride(size: tuple[int, ...]) -> tuple[int, ...]:
    stride = []
    step = 1
    for length in reversed(size):
        stride.append(step)
        step *= length
    return tuple(reversed(stride))


def _close_descriptors(descriptors: list[int]) -> None:
    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _free_memory(descriptor: int, size: int) -> None:
    """Give the memory of a file's first ``size`` bytes back to its mount. The file keeps its size."""
    libc = ctypes.CDLL(None, use_errno=True)
    mode = _FALLOC_FL_PUNCH_HOLE | _FALLOC_FL_KEEP_SIZE
    if libc.fallocate(descriptor, mode, ctypes.c_int64(0), ctypes.c_int64(size)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"cannot free the memory of descriptor {descriptor}: {os.strerror(error)}")


class _Resources:
    """What giving up a pool takes, kept apart from the pool so that it outlives it.

    Attributes:
        owner_pid: Process that created the pool.
        runtime: CUDA runtime the slots are registered with, or ``None``.
        slot_bytes: Capacity of one slot in bytes.
        free_memory: Whether giving up the pool also gives the slots' memory back to their mount.
        descriptors: Open files of the pool.
        arenas: Mapped memory of each slot.
        registered: Bytes of each slot registered with CUDA, from the slot's start.
        devices: CUDA devices that were current when objects were handed out or their uploads marked.
        writer_state: State shared with the writers, once it exists.
        views: Bytes of each slot, which unpacked tensors view when slots are pinned.
        lent: Slots whose buffers are lent; those still lent when the pool goes stay registered until
            their tensors are gone.
    """

    def __init__(self, runtime: ctypes.CDLL | None, num_slots: int, slot_bytes: int) -> None:
        self.owner_pid = os.getpid()
        self.runtime = runtime
        self.slot_bytes = slot_bytes
        self.free_memory = False
        self.descriptors: list[int] = []
        self.arenas: list[torch.Tensor] = []
        self.registered = [0] * num_slots
        self.devices: set[int] = set()
        self.writer_state: torch.Tensor | None = None
        self.views: list[npt.NDArray[np.uint8]] = []
        self.lent: set[int] = set()


# Slot mappings that CUDA has registered, or may have, by address: they stay mapped and keep their memory.
# An entry is made before the registration is asked for and goes only once CUDA confirmed it is gone,
# so no interrupted registration or cleanup unmaps registered memory.
_unreleased_arenas: dict[int, torch.Tensor] = {}


def _unregister(runtime: ctypes.CDLL, arenas: list[torch.Tensor], devices: set[int], owner_pid: int) -> None:
    """Unregister slot mappings that no tensor views any more and let go of those CUDA released."""
    if os.getpid() != owner_pid:
        # The registrations are the owner's.
        return
    if not arenas:
        return
    try:
        # Uploads still reading a slot finish before it stops being pinned.
        for index in sorted(devices):
            torch.cuda.synchronize(index)
        for arena in arenas:
            if _succeeded(runtime, runtime.cudaHostUnregister(arena.data_ptr())):
                _unreleased_arenas.pop(arena.data_ptr(), None)
    except Exception:
        pass
    if any(arena.data_ptr() in _unreleased_arenas for arena in arenas):
        logger.warning("Shared tensor pool: a slot stays registered with CUDA; its memory stays mapped")


def _release_lent_slot(
    runtime: ctypes.CDLL, arena: torch.Tensor, devices: set[int], owner_pid: int, descriptor: int | None, size: int
) -> None:
    """Unregister a slot that was lent when its pool went and, given a descriptor of it, free its memory."""
    try:
        _unregister(runtime, [arena], devices, owner_pid)
        # A slot CUDA may still have registered keeps its memory along with its mapping.
        if descriptor is not None and os.getpid() == owner_pid and arena.data_ptr() not in _unreleased_arenas:
            _free_memory(descriptor, size)
    except OSError:
        logger.warning("Shared tensor pool: cannot free the memory of a slot that was lent", exc_info=True)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _release_resources(resources: _Resources) -> None:
    """Give up a pool's slots: unregister them from CUDA, keep those mapped that stay registered, close files.

    With ``free_memory`` the slots' memory goes back to their mount too, that of a lent slot once its tensors
    are gone.
    """
    if os.getpid() != resources.owner_pid:
        # A forked copy gives up its descriptors only. The slots' registration and the state the writers
        # share are the owner's.
        _close_descriptors(resources.descriptors)
        return
    if resources.writer_state is not None:
        # Writers still waiting for a slot stop waiting.
        resources.writer_state[_CLOSED] = 1
        # The shared state holds a descriptor.
        resources.writer_state = None
    runtime, arenas, registered, views = resources.runtime, resources.arenas, resources.registered, resources.views
    try:
        held = {slot: arenas[slot] for slot, size in enumerate(registered) if size}
        registered[:] = [0] * len(registered)
        lent: dict[int, torch.Tensor] = {}
        if runtime is not None:
            lent = {slot: held.pop(slot) for slot in sorted(resources.lent & held.keys())}
            _unregister(runtime, list(held.values()), resources.devices, resources.owner_pid)
        for slot, descriptor in enumerate(resources.descriptors[: len(registered)]):
            if runtime is not None and slot in lent:
                # Its tensors may still be read and uploaded: the slot goes when the last of them does.
                kept = os.dup(descriptor) if resources.free_memory else None
                unused = weakref.finalize(
                    views[slot],
                    _release_lent_slot,
                    runtime,
                    lent[slot],
                    resources.devices,
                    resources.owner_pid,
                    kept,
                    resources.slot_bytes,
                )
                unused.atexit = False
            elif resources.free_memory:
                if arenas[slot].data_ptr() in _unreleased_arenas:
                    # CUDA may still have the slot registered: it keeps its memory along with its mapping.
                    continue
                # Every process forked since the pool was created holds the slots open:
                # - freeing the memory here returns it while those processes live;
                # - a slot keeps its size, so a writer still copying into it stays valid.
                _free_memory(descriptor, resources.slot_bytes)
    finally:
        views.clear()
        arenas.clear()
        _close_descriptors(resources.descriptors)


class _Lent:
    """An unpacked object whose large tensors view a pinned slot, and that slot.

    A lent buffer that is dropped before its object is taken out gives its slot back by itself: nobody
    uploaded from it. Afterwards the slot comes back through ``take_back`` only.
    """

    __slots__ = ("pool", "_value", "_slot", "_handed_out")

    def __init__(self, pool: SharedTensorPool, value: Any) -> None:
        # Set by the unpacking function once the slot is this buffer's to give back.
        self._slot: int | None = None
        self._handed_out = False
        self.pool = pool
        self._value = value

    def hand_out(self) -> Any:
        """Return the object; from now on its slot comes back only through ``take_back``."""
        # Its uploads go to the device that is current here; giving the slot up waits for that device.
        self.pool._resources.devices.add(torch.cuda.current_device())
        self._handed_out = True
        value, self._value = self._value, None
        return value

    def take_back(self, uploads: torch.cuda.Event | bool) -> None:
        """Give the slot back to the writers once the uploads from it have run.

        A slot whose uploads cannot be waited for is not given back, and the writers stop waiting for slots.
        After an interrupted wait the slot can still be taken back by calling again.

        Args:
            uploads: Event recorded after the uploads; ``True`` when they were already waited for;
                ``False`` when nothing tells whether they have run.
        """
        slot = self._slot
        if slot is None:
            return
        returned = False
        try:
            if uploads is False:
                raise RuntimeError("the uploads could neither be marked nor waited for")
            if uploads is not True:
                uploads.synchronize()
            self._slot = None
            self.pool._release(slot)
            returned = True
        except Exception:
            logger.warning("Shared tensor pool: cannot wait for the uploads from a slot; it stays lent", exc_info=True)
        finally:
            if not returned:
                # With a slot gone for good, a writer could wait for one that never comes.
                self.pool.stop_waiting()

    def __del__(self) -> None:
        if not self._handed_out and self._slot is not None:
            self.pool._release(self._slot)


class _SlotFull(Exception):
    """Shared memory ran out while growing a slot."""


class _SlotPickler(ForkingPickler):
    """Pickle an object while copying its tensors into one slot."""

    def __init__(self, file: io.BytesIO, pool: SharedTensorPool, slot: int) -> None:
        super().__init__(file)
        self._pool = pool
        self._slot = slot
        self._descriptors: dict[int, tuple[torch.Tensor, tuple[Any, ...]]] = {}
        # File descriptors that the stock reducers hand over in this dump:
        # - each is a duplicate registered in this process until the receiver fetches it;
        # - the record lets a dump that is not sent close them.
        handoffs: list[resource_sharer.DupFd] = []
        self._handoffs = handoffs

        # A bound method here would keep the pickler and its entire batch alive until cyclic GC.
        def record_handoff(handoff: resource_sharer.DupFd) -> str | tuple[Any, ...]:
            handoffs.append(handoff)
            return handoff.__reduce_ex__(pickle.DEFAULT_PROTOCOL)

        self.dispatch_table[resource_sharer.DupFd] = record_handoff
        self.used_bytes = 0
        self.oversize_tensors = 0

    def release_batch(self) -> None:
        """Drop source objects even when a failed dump leaves the pickler in a traceback."""
        self._descriptors.clear()
        self.clear_memo()

    def cancel_handoffs(self) -> None:
        """Close the file descriptors this dump registered for a receiver."""
        for handoff in self._handoffs:
            os.close(handoff.detach())
        self._handoffs.clear()

    def persistent_id(self, obj: Any) -> tuple[Any, ...] | None:
        """Return a slot descriptor for an eligible tensor, or ``None`` to pickle ``obj`` normally."""
        if type(obj) is not torch.Tensor:
            return None
        if (
            obj.layout != torch.strided
            or obj.device.type != "cpu"
            or obj.requires_grad
            or obj.is_quantized
            or obj.is_conj()
            or obj.is_neg()
            or obj.numel() == 0
            or obj.nbytes < self._pool._min_tensor_bytes
        ):
            return None

        # One descriptor per tensor object keeps a tensor referenced twice a single tensor on arrival.
        known = self._descriptors.get(id(obj))
        if known is not None:
            return known[1]

        size, stride = tuple(obj.size()), tuple(obj.stride())
        elements = _stored_elements(size, stride)
        # Copying the stored span keeps the strides of expanded tensors.
        keep_layout = elements <= obj.numel()
        if not keep_layout:
            elements, stride = obj.numel(), _contiguous_stride(size)

        offset = -(-self.used_bytes // _ALIGNMENT) * _ALIGNMENT
        end = offset + elements * obj.element_size()
        if end > self._pool._slot_bytes:
            self.oversize_tensors += 1
            return None

        self._pool._commit(self._slot, end)
        target = self._pool._arenas[self._slot][offset:end].view(obj.dtype)
        if keep_layout:
            target.copy_(obj.as_strided((elements,), (1,)))
        else:
            target.view(size).copy_(obj)
        self.used_bytes = end

        descriptor = (offset, obj.dtype, elements, size, stride)
        # Holding the tensor keeps its id from being reused by a tensor created later in this dump.
        self._descriptors[id(obj)] = (obj, descriptor)
        return descriptor


class _SlotUnpickler(pickle.Unpickler):
    """Rebuild an object, replacing slot descriptors by tensors.

    Args:
        file: Pickled object.
        pool: Pool the slot belongs to.
        slot: Slot holding the object's tensors.
        memory: Pinned bytes of the slot for the large tensors to view, or ``None`` to copy every tensor.

    Attributes:
        views: Tensors rebuilt as views of the slot.
    """

    def __init__(
        self, file: io.BytesIO, pool: SharedTensorPool, slot: int, memory: npt.NDArray[np.uint8] | None = None
    ) -> None:
        super().__init__(file)
        self._pool = pool
        self._slot = slot
        self._memory = memory
        self._tensors: dict[int, torch.Tensor] = {}
        self.views = 0

    def persistent_load(self, pid: tuple[Any, ...]) -> torch.Tensor:
        offset, dtype, elements, size, stride = pid
        tensor = self._tensors.get(offset)
        if tensor is None:
            end = offset + elements * dtype.itemsize
            if self._memory is not None and end - offset >= _MIN_VIEW_BYTES:
                stored = torch.frombuffer(self._memory, dtype=dtype, count=elements, offset=offset)
                self.views += 1
            else:
                view = self._pool._arenas[self._slot][offset:end].view(dtype)
                # Pinning a tensor of a slot that is registered with CUDA would hand back the slot itself.
                stored = torch.empty(elements, dtype=dtype, pin_memory=self._pool._pin_memory).copy_(view)
            tensor = self._tensors[offset] = stored.as_strided(size, stride)
        return tensor


class _Packed:
    """Message a worker sends in place of an object whose tensors sit in a slot."""

    __slots__ = ("pool_id", "slot", "payload")

    def __init__(self, pool_id: int, slot: int, payload: bytes) -> None:
        self.pool_id = pool_id
        self.slot = slot
        self.payload = payload

    def __reduce__(self) -> tuple[Any, ...]:
        return _unpack, (self.pool_id, self.slot, self.payload)


def _unpack(pool_id: int, slot: int, payload: bytes) -> Any:
    """Rebuild a packed object in the pool's owner process and return its slot."""
    pool = _pools.get(pool_id)
    if pool is not None and os.getpid() != pool._owner_pid:
        # A forked copy of the owner's pool lends and returns nothing.
        pool = None
    lent = None
    try:
        if pool is None:
            raise RuntimeError(f"Shared tensor pool {pool_id} is not open in this process")
        unpickler = _SlotUnpickler(io.BytesIO(payload), pool, slot, pool._pinned_bytes(slot))
        value = unpickler.load()
        if unpickler.views:
            pool._unpacked_views += 1
            lent = _Lent(pool, value)
            # One statement hands the slot over: until it this function gives the slot back, after it the buffer.
            lent._slot = slot
            return lent
        if unpickler._tensors:
            pool._unpacked_copies += 1
        return value
    except Exception:
        # A wrapper travels to the consumer like a worker error instead of ending the receiving thread.
        return ExceptionWrapper(where="while unpacking a shared tensor slot")
    finally:
        # A lent slot comes back when its buffer is taken back.
        if pool is not None and (lent is None or lent._slot is None):
            pool._release(slot)


class SharedTensorPool:
    """Fixed set of shared-memory slots borrowed by forked writers and returned by their parent.

    Create the pool before forking the writers. It lives in ``/dev/shm`` as sparse files: a slot
    takes memory only for the bytes written to it, and keeps it until ``close``. When shared memory
    runs out, packing stops and the slots give their memory back: the idle ones at once, the others
    as they return.

    With ``pin_slots``:

    - A writer that finds no free slot waits for one. It stops waiting, and leaves its object unpacked,
      when the pool is closed, when its loader shuts down, when taking a buffer back failed or was
      interrupted, or when the owner process is gone. A slot lost any other way (a writer or an unpacking
      interrupted while it holds the slot) is not noticed: close the pool.
    - A waiting writer raises ``SharedTensorPoolExhausted`` once shared memory runs out.
    - A slot registered with CUDA gives its memory back only once it is unregistered: when the pool is
      closed, or for a slot still lent then, once its tensors are gone.
    - Rebuilding an object in the owner process (its reducers, ``__setstate__``) must neither keep nor
      upload its tensors: a large tensor is the consumer's only from the moment the object is handed out.
    - Tensors that do not travel through a slot (none free, tensor too large) arrive unpinned.

    Args:
        num_slots: Number of slots, at most ``MAX_SLOTS``.
        num_writers: Number of writer processes; sizes the per-writer counters.
        pin_memory: Whether unpacked tensors are copied to pinned memory instead of pageable memory.
        max_slot_bytes: Upper bound of one slot's capacity.
        min_tensor_bytes: Tensors smaller than this keep the stock pickling path.
        pin_slots: Whether the slots are registered with CUDA as pinned memory and large unpacked tensors
            view them. Needs ``pin_memory``. Every tensor is copied when a slot cannot be registered.

    Raises:
        ValueError: If ``num_slots`` or ``num_writers`` is out of range, or ``pin_slots`` is set without
            ``pin_memory``.
        SharedTensorPoolUnavailable: If sparse shared storage cannot be set up.
    """

    def __init__(
        self,
        num_slots: int,
        *,
        num_writers: int,
        pin_memory: bool,
        max_slot_bytes: int = 256 << 20,
        min_tensor_bytes: int = 0,
        pin_slots: bool = False,
    ) -> None:
        if not 1 <= num_slots <= MAX_SLOTS:
            raise ValueError(f"num_slots must be within 1..{MAX_SLOTS}, got {num_slots}")
        if num_writers < 1:
            raise ValueError(f"num_writers must be positive, got {num_writers}")
        if pin_slots and not pin_memory:
            raise ValueError("pin_slots needs pin_memory")
        if torch.multiprocessing.get_sharing_strategy() != "file_descriptor":
            raise SharedTensorPoolUnavailable("torch sharing strategy is not file_descriptor")

        try:
            shm = os.statvfs(_SHM_DIR)
        except OSError as error:
            raise SharedTensorPoolUnavailable(f"cannot inspect {_SHM_DIR}: {error}") from error
        page = os.sysconf("SC_PAGE_SIZE")
        # The pool may grow to half of the shared memory that is free now.
        slot_bytes = min(max_slot_bytes, shm.f_bavail * shm.f_frsize // 2 // num_slots) // page * page
        if slot_bytes < _MIN_SLOT_BYTES:
            raise SharedTensorPoolUnavailable(
                f"{_SHM_DIR} has room for {slot_bytes} bytes per slot, fewer than {_MIN_SLOT_BYTES}"
            )

        self._owner_pid = os.getpid()
        self._slot_bytes = slot_bytes
        self._pin_memory = pin_memory
        self._min_tensor_bytes = min_tensor_bytes
        self._runtime = _cuda_runtime() if pin_slots else None
        self._resources = _Resources(self._runtime, num_slots, slot_bytes)
        self._descriptors = self._resources.descriptors
        self._arenas = self._resources.arenas
        self._registered = self._resources.registered
        self._closing = False
        self._finalizer = weakref.finalize(self, _release_resources, self._resources)
        try:
            for _ in range(num_slots):
                descriptor, path = tempfile.mkstemp(prefix="nurec-shared-tensors-", dir=_SHM_DIR)
                self._descriptors.append(descriptor)
                os.unlink(path)
                os.ftruncate(descriptor, slot_bytes)
                storage = torch.UntypedStorage._new_shared_fd_cpu(descriptor, slot_bytes)  # type: ignore[attr-defined]
                if os.fstat(descriptor).st_blocks * 512 > page:
                    raise SharedTensorPoolUnavailable("shared storage is committed at creation")
                self._arenas.append(torch.empty(0, dtype=torch.uint8).set_(storage))
            self._free_read, self._free_write = os.pipe()
            self._descriptors += [self._free_read, self._free_write]
            os.set_blocking(self._free_read, False)
            os.set_blocking(self._free_write, False)
            os.write(self._free_write, bytes(range(num_slots)))

            # Plain shared tensors suffice:
            # - a slot has one writer at a time;
            # - a counter row has one writer;
            # - every writer of the out-of-memory flag stores the same value.
            self._committed = torch.zeros(num_slots, dtype=torch.int64).share_memory_()
            self._counters = torch.zeros((num_writers, 5), dtype=torch.int64).share_memory_()
            self._out_of_memory = torch.zeros(1, dtype=torch.uint8).share_memory_()
            # Written by the owner only, read by the writers: whether they wait for a slot, whether the pool
            # is closed, whether its loader is shutting down.
            self._writer_state = torch.zeros(3, dtype=torch.uint8).share_memory_()
            self._resources.writer_state = self._writer_state
            # Written by the owner only, read by the writers: per slot, whether CUDA has registered it or may
            # have. Set before a slot is registered and cleared once a registration failed.
            self._may_be_registered = torch.zeros(num_slots, dtype=torch.uint8).share_memory_()
            self._reclaim_lock = get_context("fork").Lock()
        except SharedTensorPoolUnavailable:
            self._finalizer()
            raise
        # The errors a host limit raises: too little shared memory, too many open descriptors.
        except (OSError, RuntimeError) as error:
            self._finalizer()
            raise SharedTensorPoolUnavailable(f"cannot create shared storage: {error}") from error

        self._page = page
        self._pins_slots = self._runtime is not None
        self._writer_state[_WAIT_FOR_SLOTS] = int(self._pins_slots)
        self._bytes = self._resources.views
        if self._pins_slots:
            self._bytes.extend(arena.numpy() for arena in self._arenas)
        # Guards the registrations, the lent slots and the returns against ``close`` in another thread.
        # Reentrant: a lent buffer nobody took out can be dropped, and return its slot, anywhere.
        self._lock = threading.RLock()
        self._lent = self._resources.lent
        # The buffer handed out last, and the one handed out before it with the mark made after its uploads.
        self._in_use: _Lent | None = None
        self._uploaded: tuple[_Lent, torch.cuda.Event | bool] | None = None
        self._unpacked_views = 0
        self._unpacked_copies = 0

        self._num_slots = num_slots
        self._releases = 0
        self._reported: set[str] = set()
        self._id = next(_pool_ids)
        _pools[self._id] = self

    @property
    def num_slots(self) -> int:
        """Number of slots."""
        return self._num_slots

    @property
    def slot_bytes(self) -> int:
        """Capacity of one slot in bytes."""
        return self._slot_bytes

    @property
    def pins_slots(self) -> bool:
        """Whether large unpacked tensors view pinned slots instead of being copied."""
        return self._pins_slots

    def shut_down(self) -> None:
        """Tell the writers that their loader is shutting down: those waiting for a slot give up."""
        if os.getpid() != self._owner_pid:
            return
        self._writer_state[_SHUTTING_DOWN] = 1
        self._writer_state[_WAIT_FOR_SLOTS] = 0

    def stop_waiting(self) -> None:
        """Make the writers take the stock path when they find no free slot, from now on."""
        if os.getpid() == self._owner_pid:
            self._writer_state[_WAIT_FOR_SLOTS] = 0

    def retire_loans(self) -> None:
        """Take back the buffers of the objects handed out, once the CUDA work enqueued up to now has run.

        Call it when the consumer is done with the objects it holds, in the thread that uploaded them.
        """
        self._advance_loans()
        if self._uploaded is not None:
            self._uploaded[0].take_back(self._uploaded[1])
            self._uploaded = None

    def pack(self, obj: _T, *, writer: int = 0) -> _T | _Packed:
        """Move ``obj``'s tensors into a free slot and return the message to send in its place.

        Args:
            obj: Picklable object to send to the pool's owner process. With pinned slots, unpickling it
                must not keep or upload its tensors.
            writer: Index of the calling writer process, below ``num_writers``.

        Returns:
            A message that unpickles to a copy of ``obj`` in the owner process, or ``obj`` itself when
            called in the owner process, when no slot is free, or when packing is not possible.

        Raises:
            SharedTensorPoolExhausted: If the active pool has run out of shared memory.
        """
        if os.getpid() == self._owner_pid or self._closing:
            return obj
        if self._out_of_memory[0]:
            raise SharedTensorPoolExhausted
        slot = self._borrow_slot()
        if slot is None:
            if self._out_of_memory[0]:
                raise SharedTensorPoolExhausted
            # A writer sent away by a closed or shutting-down pool is no fallback of a pool in use.
            if not (self._writer_state[_CLOSED] or self._writer_state[_SHUTTING_DOWN]):
                self._counters[writer, _NO_SLOT] += 1
            return obj
        # Another worker may disable packing while this worker borrows a slot.
        if self._out_of_memory[0]:
            self._reclaim_idle_slots(held_slot=slot)
            raise SharedTensorPoolExhausted

        counters = self._counters[writer]
        payload = io.BytesIO()
        pickler = _SlotPickler(payload, self, slot)
        try:
            pickler.dump(obj)
        except _SlotFull as error:
            try:
                pickler.cancel_handoffs()
            finally:
                self._reclaim_idle_slots(held_slot=slot)
            raise SharedTensorPoolExhausted from error
        except Exception:
            # The first failure of each writer is logged with its traceback; the counter covers the rest.
            if not counters[_ERRORS]:
                logger.warning(
                    "Shared tensor pool: writer %d could not pack an object, which travels without a slot",
                    writer,
                    exc_info=True,
                )
            counters[_ERRORS] += 1
            pickler.cancel_handoffs()
            self._return_slot(slot)
            if self._out_of_memory[0]:
                raise SharedTensorPoolExhausted from None
            return obj
        finally:
            pickler.release_batch()
        counters[_OVERSIZE] += pickler.oversize_tensors
        counters[_PACKED] += 1
        counters[_MAX_ITEM_BYTES] = max(int(counters[_MAX_ITEM_BYTES]), pickler.used_bytes)
        return _Packed(self._id, slot, payload.getvalue())

    def _borrow_slot(self) -> int | None:
        """Take a free slot, waiting for one when slots are pinned, or return ``None`` when none will come."""
        free_slots: select.poll | None = None
        state = self._writer_state
        while True:
            # A closed pool lends nothing, although slots may still sit in the pipe.
            if state[_CLOSED]:
                return None
            # Out of shared memory, the pool lends no slot again.
            if self._out_of_memory[0]:
                return None
            try:
                taken = os.read(self._free_read, 1)
            except BlockingIOError:
                pass
            else:
                return taken[0] if taken else None
            # A pinned slot comes back when its reader fetches again, so a writer ahead of the reader waits.
            if not state[_WAIT_FOR_SLOTS] or os.getppid() != self._owner_pid:
                return None
            if free_slots is None:
                free_slots = select.poll()
                free_slots.register(self._free_read, select.POLLIN)
            free_slots.poll(_RECHECK_SECONDS * 1000)

    def stats(self) -> SharedTensorPoolStats:
        """Return the counters summed over all writers."""
        counters = self._counters
        waiting = 0
        if not self.closed:
            waiting = struct.unpack("i", fcntl.ioctl(self._free_read, termios.FIONREAD, struct.pack("i", 0)))[0]
        return SharedTensorPoolStats(
            packed=int(counters[:, _PACKED].sum()),
            no_slot=int(counters[:, _NO_SLOT].sum()),
            oversize_tensors=int(counters[:, _OVERSIZE].sum()),
            max_item_bytes=int(counters[:, _MAX_ITEM_BYTES].max()),
            pack_errors=int(counters[:, _ERRORS].sum()),
            free_slots=waiting,
            disabled=f"{_SHM_DIR} is full" if self._out_of_memory[0] else None,
            viewed=self._unpacked_views,
            copied=self._unpacked_copies,
        )

    @property
    def closed(self) -> bool:
        """Whether ``close`` was called."""
        return self._closing

    def close(self) -> None:
        """Release the slots and their memory. Messages packed earlier can no longer be unpacked.

        Tensors that view a slot still lent stay valid: that slot stays pinned and mapped, and keeps its
        memory, until they are gone. Writers waiting for a slot stop waiting.

        In a forked copy of the owner's pool this only closes the copy's files and makes the copy pack
        nothing more.
        """
        if os.getpid() != self._owner_pid:
            # Without the lock: the thread that held it when the process forked does not exist here.
            self._closing = True
            self._finalizer()
            return
        with self._lock:
            if self._closing:
                return
            # From here on nothing is lent or returned and writers borrow nothing.
            self._closing = True
            self._writer_state[_CLOSED] = 1
        _pools.pop(self._id, None)
        self._pins_slots = False
        # Private copies keep ``stats`` readable while the shared ones give up their descriptors.
        self._committed, self._counters = self._committed.clone(), self._counters.clone()
        self._out_of_memory, self._writer_state = self._out_of_memory.clone(), self._writer_state.clone()
        self._may_be_registered = self._may_be_registered.clone()
        self._resources.free_memory = True
        self._finalizer()

    def report(self) -> None:
        """Log a warning the first time each fallback condition shows in the counters."""
        stats = self.stats()
        conditions = {
            "no free slot": stats.no_slot > 0,
            f"a tensor did not fit in a {self._slot_bytes} byte slot": stats.oversize_tensors > 0,
            "pickling an object raised": stats.pack_errors > 0,
            f"packing stopped: {stats.disabled}": stats.disabled is not None,
        }
        for message, active in conditions.items():
            if active and message not in self._reported:
                self._reported.add(message)
                logger.warning("Shared tensor pool: %s", message)

    def _commit(self, slot: int, end: int) -> None:
        """Reserve shared memory for the first ``end`` bytes of a slot."""
        committed = int(self._committed[slot])
        if end <= committed:
            return
        try:
            # Reserving here turns a full shared-memory mount into an error instead of a bus error on write.
            os.posix_fallocate(self._descriptors[slot], committed, end - committed)
        except OSError as error:
            if error.errno == errno.ENOSPC:
                raise _SlotFull from error
            raise
        self._committed[slot] = end

    def _pinned_bytes(self, slot: int) -> npt.NDArray[np.uint8] | None:
        """Return a slot's bytes once its written part is registered with CUDA, or ``None`` to copy from it.

        The slot counts as lent from here until it is released.
        """
        if not self._pins_slots:
            return None
        # One step for a concurrent ``close``: it sees the slot either untouched or registered and lent.
        with self._lock:
            if self._closing or not self._pins_slots:
                return None
            try:
                registered = self._register(slot)
            except Exception:
                logger.warning("Shared tensor pool: registering a slot with CUDA raised", exc_info=True)
                registered = False
            if not registered:
                logger.warning("Shared tensor pool: CUDA cannot pin a slot; tensors are copied")
                # Slots registered so far stay registered until the pool is closed.
                self._pins_slots = False
                self._writer_state[_WAIT_FOR_SLOTS] = 0
                return None
            self._lent.add(slot)
            return self._bytes[slot]

    def _register(self, slot: int) -> bool:
        """Register the written part of a slot with CUDA as one range and return whether that worked."""
        runtime = self._runtime
        assert runtime is not None
        committed = -(-int(self._committed[slot]) // self._page) * self._page
        if committed <= self._registered[slot]:
            return True
        torch.cuda.init()
        arena = self._arenas[slot]
        if not self._registered[slot] and arena.data_ptr() in _unreleased_arenas:
            # A registration that was interrupted before its outcome was recorded: CUDA may have it.
            return False
        _unreleased_arenas[arena.data_ptr()] = arena
        self._may_be_registered[slot] = 1
        # One registration has to cover every tensor: an upload across two registrations fails.
        if self._registered[slot]:
            if not _succeeded(runtime, runtime.cudaHostUnregister(arena.data_ptr())):
                return False
            self._registered[slot] = 0
        if not _succeeded(runtime, runtime.cudaHostRegister(arena.data_ptr(), committed, 0)):
            del _unreleased_arenas[arena.data_ptr()]
            self._may_be_registered[slot] = 0
            return False
        self._registered[slot] = committed
        return True

    def _advance_loans(self) -> None:
        """Note that the consumer asks for its next object: take back one buffer and mark the uploads of the next."""
        if self._uploaded is not None:
            # Kept until it is taken back: an interrupted wait is made again by the next call.
            self._uploaded[0].take_back(self._uploaded[1])
            self._uploaded = None
        if self._in_use is not None:
            self._uploaded, self._in_use = (self._in_use, self._mark_uploads()), None

    def _hand_out(self, lent: _Lent) -> Any:
        """Return the object of a lent buffer and note the buffer as the one in use."""
        self._in_use = lent
        return lent.hand_out()

    def _mark_uploads(self) -> torch.cuda.Event | bool:
        """Mark the CUDA work enqueued so far.

        Returns:
            An event to wait for; ``True`` when the work was waited for here because no event could be
            recorded; ``False`` when that failed too.
        """
        try:
            self._resources.devices.add(torch.cuda.current_device())
            event = torch.cuda.Event()
            event.record()
            return event
        except Exception:
            logger.warning("Shared tensor pool: cannot record a CUDA event", exc_info=True)
        try:
            # Now, while the device the uploads went to is still the current one.
            torch.cuda.synchronize()
            return True
        except Exception:
            return False

    def _reclaim_idle_slots(self, *, held_slot: int | None = None) -> None:
        """Reclaim idle slots and any slot the caller still holds."""
        # Serialize drains so concurrent workers see all returned slots.
        with self._reclaim_lock:
            if held_slot is not None:
                self._out_of_memory[0] = 1
            try:
                idle = os.read(self._free_read, self._num_slots)
            except BlockingIOError:
                idle = b""
            if held_slot is not None:
                idle = bytes((held_slot,)) + idle
            # Holding the pipe tokens grants exclusive access to these slots.
            try:
                for slot in idle:
                    if self._may_be_registered[slot]:
                        # CUDA may read the slot's pages: the owner frees them once CUDA lets go of the slot.
                        continue
                    _free_memory(self._descriptors[slot], self._slot_bytes)
                    self._committed[slot] = 0
            finally:
                os.write(self._free_write, idle)

    def _return_slot(self, slot: int) -> None:
        # Publish the slot before checking the flag so a concurrent drain cannot miss it.
        os.write(self._free_write, bytes((slot,)))
        if self._out_of_memory[0]:
            self._reclaim_idle_slots()

    def _release(self, slot: int) -> None:
        # A forked copy returns nothing, and must not wait for a lock held by a thread it does not have.
        if os.getpid() != self._owner_pid:
            return
        with self._lock:
            # A closed pool has no pipe to return the slot through.
            if self._closing:
                return
            self._lent.discard(slot)
            self._return_slot(slot)
            self._releases += 1
            # Writers stop packing once memory is out, so few releases follow.
            if self._out_of_memory[0] or self._releases % _RELEASES_PER_CHECK == 0:
                self.report()
