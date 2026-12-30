# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
import gc
import logging
import multiprocessing
import os
import pickle
import threading
import time
import weakref

from dataclasses import dataclass
from multiprocessing import resource_sharer
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from typing import Any, Callable

import pytest
import torch

from torch._utils import ExceptionWrapper

from nurec.utils import shared_tensor_pool
from nurec.utils.shared_tensor_pool import SharedTensorPool, SharedTensorPoolExhausted, SharedTensorPoolUnavailable


_TIMEOUT_SECONDS = 30


def _open_descriptors() -> int:
    return len(os.listdir("/proc/self/fd"))


class _Writer:
    """Forked process that packs one of ``objects`` per request and stays alive until closed."""

    def __init__(
        self, pool: SharedTensorPool, objects: list[Any], setup: Callable[[], None] | None = None, *, writer_id: int = 0
    ) -> None:
        context = multiprocessing.get_context("fork")
        self._connection, child_connection = context.Pipe()

        def serve() -> None:
            # A forked process cannot use the parent's torch thread pool.
            torch.set_num_threads(1)
            if setup is not None:
                setup()
            while (index := child_connection.recv()) is not None:
                if index == "descriptors":
                    child_connection.send(_open_descriptors())
                    continue
                if index == "slot memory":
                    slots = pool._descriptors[: pool.num_slots]
                    child_connection.send(sum(os.fstat(descriptor).st_blocks * 512 for descriptor in slots))
                    continue
                if index == "handoffs":
                    child_connection.send(len(resource_sharer._resource_sharer._cache))  # type: ignore[attr-defined]
                    continue
                try:
                    packed = pool.pack(objects[index], writer=writer_id)
                except SharedTensorPoolExhausted as error:
                    child_connection.send(error)
                    continue
                try:
                    message = bytes(ForkingPickler.dumps(packed))
                except Exception:
                    message = None
                child_connection.send((packed is not objects[index], message))

        self._process = context.Process(target=serve)
        self._process.start()
        child_connection.close()

    def pack(self, index: int) -> tuple[bool, bytes | None]:
        """Return whether the writer packed ``objects[index]`` and the message it would send."""
        self.request_pack(index)
        return self.receive_pack()

    def request_pack(self, index: int) -> None:
        """Ask the writer to pack an object without waiting for its reply."""
        self._connection.send(index)

    def receive_pack(self) -> tuple[bool, bytes | None]:
        """Receive the result of an outstanding pack request."""
        assert self._connection.poll(_TIMEOUT_SECONDS)
        result = self._connection.recv()
        if isinstance(result, SharedTensorPoolExhausted):
            raise result
        return result

    def open_descriptors(self) -> int:
        """Return the number of file descriptors open in the writer."""
        self._connection.send("descriptors")
        assert self._connection.poll(_TIMEOUT_SECONDS)
        return self._connection.recv()

    def assert_descriptors_settle_at(self, expected: int) -> None:
        """Check that the writer returns to its idle descriptor count."""
        deadline = time.monotonic() + 5
        actual = self.open_descriptors()
        while actual != expected and time.monotonic() < deadline:
            time.sleep(0.01)
            actual = self.open_descriptors()
        assert actual == expected

    def slot_memory(self) -> int:
        """Return the bytes of memory the pool's slots take, read through the writer's descriptors."""
        self._connection.send("slot memory")
        assert self._connection.poll(_TIMEOUT_SECONDS)
        return self._connection.recv()

    def unclaimed_handoffs(self) -> int:
        """Return the number of file descriptors the writer holds for a receiver that has not fetched them."""
        self._connection.send("handoffs")
        assert self._connection.poll(_TIMEOUT_SECONDS)
        return self._connection.recv()

    def close(self) -> None:
        self._connection.send(None)
        self._process.join(_TIMEOUT_SECONDS)
        assert self._process.exitcode == 0


def _send(pool: SharedTensorPool, obj: Any) -> Any:
    """Pack ``obj`` in a forked writer and unpack it here."""
    writer = _Writer(pool, [obj])
    try:
        packed, message = writer.pack(0)
        assert packed and message is not None
        return pickle.loads(message)
    finally:
        writer.close()


def _reported(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the messages the pool module logged."""
    return [record.getMessage() for record in caplog.records if record.name == shared_tensor_pool.__name__]


def _reserved_bytes(pool: SharedTensorPool) -> int:
    """Return the bytes of memory the pool's slots take."""
    return sum(os.fstat(descriptor).st_blocks * 512 for descriptor in pool._descriptors[: pool.num_slots])


def _fill_shared_memory_after(reservations: int) -> Callable[[], None]:
    """Return a writer setup: shared memory is full once the writer has reserved ``reservations`` times."""

    def setup() -> None:
        reserve = os.posix_fallocate
        reserved: list[tuple[Any, ...]] = []

        def reserve_while_room(*args: Any) -> None:
            if len(reserved) == reservations:
                raise OSError(errno.ENOSPC, "No space left on device")
            reserved.append(args)
            reserve(*args)

        shared_tensor_pool.os.posix_fallocate = reserve_while_room  # type: ignore[assignment]

    return setup


@pytest.fixture
def pool():
    pool = SharedTensorPool(2, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)
    yield pool
    pool.close()


@pytest.mark.parametrize(
    ("build", "stride"),
    [
        (lambda: torch.arange(12, dtype=torch.float32).reshape(3, 4), (4, 1)),
        (lambda: torch.arange(10, dtype=torch.int32)[::2], (1,)),
        (lambda: torch.arange(20, dtype=torch.uint8)[5:], (1,)),
        (lambda: torch.tensor([True, False, True]), (1,)),
        (lambda: torch.arange(6, dtype=torch.float16), (1,)),
        (lambda: torch.tensor(7, dtype=torch.int64), ()),
        (lambda: torch.arange(6, dtype=torch.float32).reshape(2, 3).t(), (1, 3)),
        (lambda: torch.arange(3, dtype=torch.float32).expand(4, 3), (0, 1)),
    ],
    ids=["contiguous", "strided-slice", "storage-offset", "bool", "half", "scalar", "transposed", "expanded"],
)
def test_tensor_arrives_with_same_values_dtype_and_size(pool, build, stride):
    sent = build()

    received = _send(pool, sent)

    assert received.dtype == sent.dtype
    assert received.size() == sent.size()
    assert tuple(received.stride()) == stride
    assert torch.equal(received, sent)


@dataclass(slots=True, weakref_slot=True)
class _Sample:
    image: torch.Tensor
    frames: list[torch.Tensor]
    extras: dict[str, tuple[torch.Tensor, int]]
    again: torch.Tensor


def test_pack_releases_source_batch_without_cyclic_gc(pool, monkeypatch):
    """A queued message must not keep the worker's original batch alive."""
    monkeypatch.setattr(pool, "_owner_pid", -1)
    image = torch.arange(16)
    batch = _Sample(image, [], {}, image)
    source_batch = weakref.ref(batch)
    source_image = weakref.ref(image)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        packed = pool.pack(batch, writer=0)
        assert isinstance(packed, shared_tensor_pool._Packed)
        del batch, image
        assert source_image() is None
        assert source_batch() is None
    finally:
        if was_enabled:
            gc.enable()


def test_tensors_inside_containers_arrive_and_keep_identity(pool):
    image = torch.arange(6, dtype=torch.float32)
    odd_bytes, doubles = torch.tensor([1, 2, 3], dtype=torch.uint8), torch.arange(5, dtype=torch.float64)
    sent = _Sample(image=image, frames=[odd_bytes, doubles], extras={"k": (torch.tensor([3.5]), 4)}, again=image)

    received = _send(pool, sent)

    assert torch.equal(received.image, image)
    assert torch.equal(received.frames[0], odd_bytes) and torch.equal(received.frames[1], doubles)
    assert not received.frames[1].is_shared()
    assert torch.equal(received.extras["k"][0], torch.tensor([3.5])) and received.extras["k"][1] == 4
    assert received.again is received.image


class _FreshTensors:
    """Pickles as a list of tensors, each existing only while it is written."""

    def __reduce__(self):
        return list, (), None, (torch.full((1,), float(value)) for value in (1, 2, 3))


def test_tensors_created_while_pickling_keep_their_own_values(pool):
    received = _send(pool, _FreshTensors())

    assert [tensor.item() for tensor in received] == [1.0, 2.0, 3.0]


def test_object_without_poolable_tensor_leaves_no_descriptor_in_the_writer(pool):
    sent = torch.nn.Parameter(torch.arange(3, dtype=torch.float32))
    writer = _Writer(pool, [sent])
    try:
        _, message = writer.pack(0)
        # Packing starts the resource sharer and registers one temporary descriptor for this tensor.
        expected = writer.open_descriptors() - 1
        assert torch.equal(pickle.loads(message), sent)
        # The receiver can finish before the resource sharer closes its descriptors.
        writer.assert_descriptors_settle_at(expected)

        for _ in range(9):
            _, message = writer.pack(0)
            assert torch.equal(pickle.loads(message), sent)
        writer.assert_descriptors_settle_at(expected)
    finally:
        writer.close()

    assert pool.stats().free_slots == pool.num_slots


def test_received_tensors_do_not_share_memory_with_the_slot(pool):
    sent = torch.arange(1000, dtype=torch.float32)

    received = _send(pool, sent)
    for arena in pool._arenas:
        arena[: 1 << 16].zero_()

    assert torch.equal(received, sent)
    assert not received.is_shared()


def test_one_slot_carries_many_objects_without_new_descriptors():
    pool = SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)
    objects = [torch.full((2000,), float(index)) for index in range(20)]
    writer = _Writer(pool, objects)
    try:
        open_descriptors = []
        for index, sent in enumerate(objects):
            packed, message = writer.pack(index)
            assert packed
            assert torch.equal(pickle.loads(message), sent)
            open_descriptors.append(_open_descriptors())
    finally:
        writer.close()

    assert len(set(open_descriptors)) == 1
    assert pool.stats().packed == 20 and pool.stats().no_slot == 0
    assert pool.stats().max_item_bytes == 8000
    pool.close()


def test_object_stays_unpacked_when_every_slot_is_borrowed(pool, caplog):
    objects = [torch.full((100,), float(index)) for index in range(3)]
    writer = _Writer(pool, objects)
    try:
        results = [writer.pack(index) for index in range(3)]
        assert [packed for packed, _ in results] == [True, True, False]
        assert pool.stats().no_slot == 1 and pool.stats().free_slots == 0

        for (_, message), sent in zip(results, objects):
            assert torch.equal(pickle.loads(message), sent)
    finally:
        writer.close()

    assert pool.stats().free_slots == pool.num_slots
    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        pool.report()
        pool.report()
    assert _reported(caplog) == ["Shared tensor pool: no free slot"]


def test_tensor_larger_than_a_slot_takes_the_stock_path(caplog):
    pool = SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=1 << 20)
    small, large = torch.arange(100), torch.ones(2 << 20, dtype=torch.uint8)
    writer = _Writer(pool, [(small, large)])
    try:
        packed, message = writer.pack(0)
        received_small, received_large = pickle.loads(message)
    finally:
        writer.close()

    assert packed
    assert torch.equal(received_small, small) and not received_small.is_shared()
    assert torch.equal(received_large, large) and received_large.is_shared()
    assert pool.stats().oversize_tensors == 1
    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        pool.report()
    assert _reported(caplog) == ["Shared tensor pool: a tensor did not fit in a 1048576 byte slot"]
    pool.close()


def test_tensors_the_pool_cannot_hold_arrive_intact(pool):
    with_grad = torch.ones(3, requires_grad=True)
    parameter = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    empty = torch.empty(0, 4)
    writer = _Writer(pool, [(with_grad, parameter, empty, torch.arange(3))])
    try:
        _, message = writer.pack(0)
        received_grad, received_parameter, received_empty, received_plain = pickle.loads(message)
    finally:
        writer.close()

    assert received_grad.requires_grad and torch.equal(received_grad, with_grad)
    assert isinstance(received_parameter, torch.nn.Parameter) and torch.equal(received_parameter, parameter)
    assert received_empty.shape == (0, 4)
    assert torch.equal(received_plain, torch.arange(3))


def _raise_on_load() -> None:
    raise ValueError("cannot rebuild")


class _FailsToLoad:
    def __reduce__(self):
        return _raise_on_load, ()


def test_slot_returns_when_unpacking_fails(pool):
    writer = _Writer(pool, [(torch.arange(3), _FailsToLoad())])
    try:
        packed, message = writer.pack(0)
        received = pickle.loads(message)
    finally:
        writer.close()

    assert packed
    assert isinstance(received, ExceptionWrapper) and received.exc_type is ValueError
    assert pool.stats().free_slots == pool.num_slots


def test_slot_returns_when_packing_fails(pool, caplog):
    writer = _Writer(pool, [(torch.arange(3), lambda: None)])
    try:
        packed, _ = writer.pack(0)
    finally:
        writer.close()

    assert not packed
    assert pool.stats().free_slots == pool.num_slots
    assert pool.stats().pack_errors == 1
    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        pool.report()
    assert _reported(caplog) == ["Shared tensor pool: pickling an object raised"]


def test_first_failed_pack_of_a_writer_logs_its_error(pool, monkeypatch, caplog):
    # Packing in this process lets the test capture what a writer logs.
    monkeypatch.setattr(pool, "_owner_pid", -1)
    unpicklable = (torch.arange(3), lambda: None)

    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        assert pool.pack(unpicklable) is unpicklable
        assert pool.pack(unpicklable) is unpicklable

    (record,) = [record for record in caplog.records if record.name == shared_tensor_pool.__name__]
    assert record.getMessage() == "Shared tensor pool: writer 0 could not pack an object, which travels without a slot"
    assert record.exc_info is not None and "<lambda>" in str(record.exc_info[1])
    assert pool.stats().pack_errors == 2 and pool.stats().free_slots == pool.num_slots


def test_packing_stops_when_shared_memory_is_full(pool, caplog):
    reservations = multiprocessing.get_context("fork").Value("i", 0)

    def fill_shared_memory() -> None:
        def no_space(*_args: Any) -> None:
            reservations.value += 1
            raise OSError(errno.ENOSPC, "No space left on device")

        shared_tensor_pool.os.posix_fallocate = no_space  # type: ignore[assignment]

    writer = _Writer(pool, [torch.arange(3), torch.arange(4)], setup=fill_shared_memory)
    try:
        for index in range(2):
            with pytest.raises(SharedTensorPoolExhausted, match=r"/dev/shm.*reduce loader prefetch"):
                writer.pack(index)
    finally:
        writer.close()

    stats = pool.stats()
    assert stats.disabled is not None
    assert stats.free_slots == pool.num_slots and stats.no_slot == 0
    assert reservations.value == 1
    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        pool.report()
    assert _reported(caplog) == ["Shared tensor pool: packing stopped: /dev/shm is full"]


def test_pack_stopped_by_full_shared_memory_leaves_no_descriptor_for_a_receiver():
    def fill_shared_memory() -> None:
        def no_space(*_args: Any) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        shared_tensor_pool.os.posix_fallocate = no_space  # type: ignore[assignment]

    pool = SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=1 << 20)
    large, small = torch.ones(2 << 20, dtype=torch.uint8), torch.arange(100)
    writer = _Writer(pool, [(large, small)], setup=fill_shared_memory)
    try:
        with pytest.raises(SharedTensorPoolExhausted):
            writer.pack(0)
        unclaimed = writer.unclaimed_handoffs()
    finally:
        writer.close()

    assert pool.stats().disabled is not None
    assert unclaimed == 0
    pool.close()


class _FailsToPickleOnce:
    failed = False

    def __reduce__(self):
        if not _FailsToPickleOnce.failed:
            _FailsToPickleOnce.failed = True
            raise ValueError("cannot pickle yet")
        return _FailsToPickleOnce, ()


def test_pack_stopped_by_an_error_leaves_no_descriptor_for_a_receiver(pool):
    with_grad = torch.ones(3, requires_grad=True)
    writer = _Writer(pool, [(with_grad, _FailsToPickleOnce())])
    try:
        packed, message = writer.pack(0)
        received_grad, _ = pickle.loads(message)
        unclaimed = writer.unclaimed_handoffs()
    finally:
        writer.close()

    assert not packed and pool.stats().pack_errors == 1
    assert torch.equal(received_grad, with_grad)
    assert unclaimed == 0


def test_idle_slots_give_their_memory_back_when_packing_stops():
    pool = SharedTensorPool(3, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)
    megabyte = torch.ones(1 << 20, dtype=torch.uint8)
    # The third reservation is the first tensor of the pair, so the writer's own slot holds memory as well.
    batch = (megabyte, megabyte.clone())
    writer = _Writer(pool, [megabyte, batch], setup=_fill_shared_memory_after(3))
    try:
        for _ in range(2):
            packed, message = writer.pack(0)
            assert packed and message is not None
            pickle.loads(message)
        assert pool.stats().free_slots == pool.num_slots and _reserved_bytes(pool) >= 2 << 20
        with pytest.raises(SharedTensorPoolExhausted):
            writer.pack(1)
        assert _reserved_bytes(pool) == 0
    finally:
        writer.close()

    assert pool.stats().disabled is not None
    assert _reserved_bytes(pool) == 0
    assert all(os.fstat(descriptor).st_size == pool.slot_bytes for descriptor in pool._descriptors[: pool.num_slots])
    assert pool.stats().free_slots == pool.num_slots
    pool.close()


def test_worker_returns_slot_borrowed_as_packing_stops():
    context = multiprocessing.get_context("fork")
    pause = context.Event()
    borrowed = context.Event()
    resume = context.Event()
    pool = SharedTensorPool(2, num_writers=2, pin_memory=False, max_slot_bytes=4 << 20)

    def pause_after_borrow() -> None:
        read = os.read

        def read_with_pause(descriptor: int, size: int) -> bytes:
            data = read(descriptor, size)
            if descriptor == pool._free_read and size == 1 and pause.is_set():
                borrowed.set()
                assert resume.wait(_TIMEOUT_SECONDS)
            return data

        shared_tensor_pool.os.read = read_with_pause  # type: ignore[assignment]

    small = torch.ones(1 << 20, dtype=torch.uint8)
    large = torch.full((2 << 20,), 2, dtype=torch.uint8)
    waiting = _Writer(pool, [small], setup=pause_after_borrow)
    failing = _Writer(pool, [large], setup=_fill_shared_memory_after(0), writer_id=1)
    try:
        for _ in range(pool.num_slots):
            packed, message = waiting.pack(0)
            assert packed and message is not None
            pickle.loads(message)
        assert _reserved_bytes(pool) == 2 << 20

        pause.set()
        waiting.request_pack(0)
        assert borrowed.wait(_TIMEOUT_SECONDS)
        with pytest.raises(SharedTensorPoolExhausted):
            failing.pack(0)
        assert _reserved_bytes(pool) == 1 << 20

        resume.set()
        with pytest.raises(SharedTensorPoolExhausted):
            waiting.receive_pack()
        assert _reserved_bytes(pool) == 0
        assert pool.stats().free_slots == pool.num_slots
    finally:
        resume.set()
        waiting.close()
        failing.close()
        pool.close()


def test_returned_slot_gives_its_memory_back_after_packing_stopped(pool, caplog):
    megabyte = torch.ones(1 << 20, dtype=torch.uint8)
    writer = _Writer(pool, [megabyte, torch.arange(3)], setup=_fill_shared_memory_after(1))
    try:
        packed, message = writer.pack(0)
        assert packed and message is not None
        with pytest.raises(SharedTensorPoolExhausted):
            writer.pack(1)
    finally:
        writer.close()
    assert pool.stats().disabled is not None
    assert _reserved_bytes(pool) >= 1 << 20

    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        received = pickle.loads(message)

    assert torch.equal(received, megabyte)
    assert _reported(caplog) == ["Shared tensor pool: packing stopped: /dev/shm is full"]
    assert _reserved_bytes(pool) == 0
    assert all(os.fstat(descriptor).st_size == pool.slot_bytes for descriptor in pool._descriptors[: pool.num_slots])
    assert pool.stats().free_slots == pool.num_slots


def test_message_of_a_closed_pool_unpacks_to_an_error():
    pool = SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)
    writer = _Writer(pool, [torch.arange(3)])
    try:
        _, message = writer.pack(0)
    finally:
        writer.close()
    pool.close()

    received = pickle.loads(message)

    assert isinstance(received, ExceptionWrapper) and received.exc_type is RuntimeError


def test_closed_pool_holds_no_descriptor():
    before = _open_descriptors()
    pool = SharedTensorPool(3, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)
    assert _open_descriptors() > before

    pool.close()

    assert pool.closed and _open_descriptors() == before


def test_closed_pool_takes_no_memory_while_another_forked_process_lives():
    pool = SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)
    bystander = _Writer(pool, [])
    try:
        _send(pool, torch.ones(1 << 20, dtype=torch.uint8))
        assert bystander.slot_memory() >= 1 << 20

        pool.close()

        assert bystander.slot_memory() == 0
    finally:
        bystander.close()


def test_owner_process_keeps_the_object(pool):
    obj = torch.arange(3)

    assert pool.pack(obj) is obj


def test_pool_is_unavailable_when_a_slot_would_be_too_small():
    with pytest.raises(SharedTensorPoolUnavailable):
        SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=4096)


def _set_free_shared_memory(monkeypatch: pytest.MonkeyPatch, free_bytes: int) -> None:
    """Make the pool module see ``free_bytes`` of free shared memory, a multiple of 4096."""
    free = SimpleNamespace(f_bavail=free_bytes // 4096, f_frsize=4096)
    monkeypatch.setattr(shared_tensor_pool.os, "statvfs", lambda _path: free)


@pytest.mark.parametrize(
    ("free_bytes", "num_slots", "max_slot_bytes", "slot_bytes"),
    [
        pytest.param(6 << 20, 3, 256 << 20, 1048576, id="half-of-free-memory-split-by-slots"),
        pytest.param((6 << 20) + 12288, 3, 256 << 20, 1048576, id="rounded-down-to-a-page"),
        pytest.param(1 << 30, 2, 4 << 20, 4194304, id="capped-by-the-slot-limit"),
    ],
)
def test_slot_capacity_follows_free_shared_memory(monkeypatch, free_bytes, num_slots, max_slot_bytes, slot_bytes):
    _set_free_shared_memory(monkeypatch, free_bytes)

    pool = SharedTensorPool(num_slots, num_writers=1, pin_memory=False, max_slot_bytes=max_slot_bytes)

    assert pool.slot_bytes == slot_bytes
    pool.close()


def test_pool_is_unavailable_when_free_shared_memory_is_too_small(monkeypatch):
    _set_free_shared_memory(monkeypatch, 6 << 20)

    with pytest.raises(SharedTensorPoolUnavailable, match="room for 786432 bytes per slot"):
        SharedTensorPool(4, num_writers=1, pin_memory=False)


@pytest.mark.parametrize(
    ("num_slots", "num_writers", "message"),
    [(0, 1, "num_slots must be within 1..255, got 0"), (256, 1, "got 256"), (1, 0, "num_writers must be positive")],
)
def test_pool_rejects_counts_out_of_range(num_slots, num_writers, message):
    with pytest.raises(ValueError, match=message):
        SharedTensorPool(num_slots, num_writers=num_writers, pin_memory=False)


def test_pool_is_unavailable_without_descriptor_sharing(monkeypatch):
    monkeypatch.setattr(torch.multiprocessing, "get_sharing_strategy", lambda: "file_system")

    with pytest.raises(SharedTensorPoolUnavailable, match="sharing strategy is not file_descriptor"):
        SharedTensorPool(1, num_writers=1, pin_memory=False)


@pytest.mark.parametrize("failing_allocation", [1, 2, 3, 4, 5])
def test_pool_is_unavailable_when_its_shared_counters_cannot_be_allocated(monkeypatch, failing_allocation):
    share_memory = torch.Tensor.share_memory_
    allocations = 0

    def share_memory_until_descriptors_run_out(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal allocations
        allocations += 1
        if allocations == failing_allocation:
            raise RuntimeError("unable to open shared memory object: Too many open files")
        return share_memory(tensor)

    monkeypatch.setattr(torch.Tensor, "share_memory_", share_memory_until_descriptors_run_out)
    before = _open_descriptors()

    with pytest.raises(SharedTensorPoolUnavailable):
        SharedTensorPool(2, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)

    assert allocations == failing_allocation and _open_descriptors() == before


def test_error_that_is_not_a_host_limit_is_not_reported_as_unavailable(monkeypatch):
    def reject_arguments(descriptor: int, size: int) -> None:
        raise TypeError("_new_shared_fd_cpu() takes 1 positional argument but 2 were given")

    monkeypatch.setattr(torch.UntypedStorage, "_new_shared_fd_cpu", reject_arguments, raising=True)

    with pytest.raises(TypeError):
        SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=4 << 20)


def test_slot_takes_memory_only_for_what_was_written():
    pool = SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=64 << 20)
    descriptor = pool._descriptors[0]
    assert os.fstat(descriptor).st_blocks == 0

    _send(pool, torch.zeros(1 << 20, dtype=torch.uint8))

    assert 1 << 20 <= os.fstat(descriptor).st_blocks * 512 < 2 << 20
    pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory needs CUDA")
def test_received_tensors_are_pinned():
    pool = SharedTensorPool(1, num_writers=1, pin_memory=True, max_slot_bytes=4 << 20)
    sent = {"image": torch.arange(8, dtype=torch.float32), "frames": [torch.tensor([3])]}

    received = _send(pool, sent)

    assert received["image"].is_pinned() and received["frames"][0].is_pinned()
    assert received["image"].pin_memory().data_ptr() == received["image"].data_ptr()
    assert torch.equal(received["image"], sent["image"])
    pool.close()


class _Runtime:
    """Stand-in for the CUDA runtime that records its calls and answers them with the given statuses."""

    def __init__(self) -> None:
        self.status = 0
        self.unregister_status = 0
        self.calls: list[tuple[Any, ...]] = []
        self.cleared = 0

    def cudaHostRegister(self, address: int, size: int, flags: int) -> int:
        self.calls.append(("register", address, size))
        return self.status

    def cudaHostUnregister(self, address: int) -> int:
        self.calls.append(("unregister", address))
        return self.unregister_status

    def cudaGetLastError(self) -> int:
        self.cleared += 1
        return 0


class _Event:
    """CUDA event that notes, in ``log``, when it is recorded and when it is waited for."""

    log: list[tuple[str, int]] = []
    recorded = 0

    def record(self) -> None:
        type(self).recorded += 1
        self.number = type(self).recorded
        type(self).log.append(("record", self.number))

    def synchronize(self) -> None:
        type(self).log.append(("wait", self.number))


@pytest.fixture
def events(monkeypatch):
    monkeypatch.setattr(_Event, "log", [])
    monkeypatch.setattr(_Event, "recorded", 0)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    return _Event


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned slots need CUDA")

_LARGE = shared_tensor_pool._MIN_VIEW_BYTES // 4


def _large(value: float) -> torch.Tensor:
    """Return a tensor large enough to view its slot, filled with ``value``."""
    return torch.full((_LARGE,), value)


def _pinned_pool(num_slots: int = 2) -> SharedTensorPool:
    return SharedTensorPool(num_slots, num_writers=1, pin_memory=True, pin_slots=True, max_slot_bytes=4 << 20)


def _receive(writer: _Writer, index: int) -> Any:
    packed, message = writer.pack(index)
    assert packed and message is not None
    return pickle.loads(message)


def _messages(pool: SharedTensorPool, objects: list[Any]) -> list[bytes]:
    """Pack every object in one writer and return the messages, each holding a slot."""
    writer = _Writer(pool, objects)
    try:
        messages = []
        for index in range(len(objects)):
            packed, message = writer.pack(index)
            assert packed and message is not None
            messages.append(message)
        return messages
    finally:
        writer.close()


def _free_slot_ids(pool: SharedTensorPool) -> list[int]:
    """Take every free slot out of the pool and return their numbers."""
    return sorted(os.read(pool._free_read, 2 * pool.num_slots))


def _in_a_slot(pool: SharedTensorPool, tensor: torch.Tensor) -> bool:
    return any(0 <= tensor.data_ptr() - arena.data_ptr() < pool.slot_bytes for arena in pool._arenas)


def _slot_backing(descriptor: int, arena: torch.Tensor) -> tuple[int, float]:
    """Return the bytes of memory a slot's file takes and the first float32 its mapping holds."""
    return os.fstat(descriptor).st_blocks * 512, float(arena[:4].view(torch.float32))


def test_pinned_slots_need_pin_memory():
    with pytest.raises(ValueError, match="pin_slots needs pin_memory"):
        SharedTensorPool(1, num_writers=1, pin_memory=False, pin_slots=True)


@needs_cuda
def test_large_tensors_view_the_pinned_slot_and_small_ones_are_private_pinned_copies():
    pool = _pinned_pool()
    sent = {"image": torch.arange(_LARGE, dtype=torch.float32), "index": torch.tensor([3, 4])}

    lent = _send(pool, sent)
    received = lent.hand_out()
    on_device = received["image"].to("cuda", non_blocking=True)

    assert pool.pins_slots and (pool.stats().viewed, pool.stats().copied) == (1, 0)
    assert received["image"].is_pinned() and _in_a_slot(pool, received["image"])
    assert received["index"].is_pinned() and not _in_a_slot(pool, received["index"])
    assert torch.equal(received["image"], sent["image"]) and torch.equal(received["index"], sent["index"])
    assert torch.equal(on_device.cpu(), sent["image"])
    assert pool.stats().free_slots == pool.num_slots - 1
    lent.take_back(True)
    assert pool.stats().free_slots == pool.num_slots
    pool.close()


@needs_cuda
def test_object_with_only_small_tensors_arrives_as_itself_and_frees_its_slot():
    pool = _pinned_pool()
    sent = {"index": torch.tensor([3, 4]), "name": "frame"}

    received = _send(pool, sent)
    for arena in pool._arenas:
        arena[: 1 << 16].zero_()

    assert received["name"] == "frame" and torch.equal(received["index"], sent["index"])
    assert (pool.stats().viewed, pool.stats().copied) == (0, 1)
    assert pool.stats().free_slots == pool.num_slots
    pool.close()


@needs_cuda
def test_objects_without_slot_tensors_or_that_fail_to_load_are_not_counted():
    pool = _pinned_pool()

    text = _send(pool, "no tensor")
    failed = _send(pool, (_large(1.0), _FailsToLoad()))
    stats = pool.stats()

    assert text == "no tensor" and isinstance(failed, ExceptionWrapper)
    assert (stats.viewed, stats.copied) == (0, 0)
    assert stats.free_slots == pool.num_slots
    pool.close()


@needs_cuda
def test_buffers_come_back_two_fetches_after_they_are_handed_out(events):
    pool = _pinned_pool(num_slots=4)
    objects = [_large(float(index)) for index in range(4)]
    messages = _messages(pool, objects)
    lending = shared_tensor_pool.lend_in_turn((pickle.loads(message) for message in messages), pool)

    free, values = [], []
    for value in lending:
        free.append(pool.stats().free_slots)
        values.append(float(value[0]))
    free.append(pool.stats().free_slots)

    assert values == [0.0, 1.0, 2.0, 3.0]
    assert free == [0, 0, 1, 2, 4]
    assert events.log == [
        ("record", 1),
        ("wait", 1),
        ("record", 2),
        ("wait", 2),
        ("record", 3),
        ("wait", 3),
        ("record", 4),
        ("wait", 4),
    ]
    assert _free_slot_ids(pool) == [0, 1, 2, 3]
    pool.close()


@needs_cuda
def test_buffer_is_not_free_while_its_uploads_are_waited_for(monkeypatch):
    lent_from = _pinned_pool(num_slots=1)

    class _LooksAtThePool:
        free_during_the_waits: list[int] = []

        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            self.free_during_the_waits.append(lent_from.stats().free_slots)

    monkeypatch.setattr(torch.cuda, "Event", _LooksAtThePool)
    pool = lent_from
    lending = shared_tensor_pool.lend_in_turn(iter([_send(pool, _large(1.0))]), pool)

    values = [float(value[0]) for value in lending]

    assert values == [1.0]
    assert _LooksAtThePool.free_during_the_waits == [0] and pool.stats().free_slots == 1
    pool.close()


@needs_cuda
def test_buffers_stay_lent_when_the_iteration_is_dropped_and_come_back_when_the_loans_are_retired(events):
    pool = _pinned_pool(num_slots=2)
    messages = _messages(pool, [_large(0.0), _large(1.0)])
    lending = shared_tensor_pool.lend_in_turn((pickle.loads(message) for message in messages), pool)
    first, second = next(lending), next(lending)

    lending.close()
    del lending
    gc.collect()
    after_the_drop = pool.stats().free_slots
    values = float(first[0]), float(second[0])
    pool.retire_loans()

    assert after_the_drop == 0 and values == (0.0, 1.0)
    assert events.log == [("record", 1), ("wait", 1), ("record", 2), ("wait", 2)]
    assert _free_slot_ids(pool) == [0, 1]
    pool.close()


@needs_cuda
def test_object_of_a_temporary_iteration_keeps_its_values_until_the_loans_are_retired(events):
    pool = _pinned_pool(num_slots=1)
    objects = [_large(0.0), _large(1.0)]
    writer = _Writer(pool, objects)
    try:
        # The iteration is gone as soon as ``next`` returns; the writer already wants the slot back.
        value = next(shared_tensor_pool.lend_in_turn((_receive(writer, index) for index in range(2)), pool))
        gc.collect()
        writer._connection.send(1)
        waited = not writer._connection.poll(3 * shared_tensor_pool._RECHECK_SECONDS)
        kept = float(value.min()), float(value.max())
        pool.retire_loans()
        assert writer._connection.poll(_TIMEOUT_SECONDS)
        packed, _ = writer._connection.recv()
    finally:
        writer.close()

    assert waited and kept == (0.0, 0.0) and packed
    assert events.log == [("record", 1), ("wait", 1)]
    pool.close()


@needs_cuda
def test_buffers_stay_with_the_pool_when_the_consumer_raises_and_come_back_when_the_loans_are_retired(events):
    pool = _pinned_pool(num_slots=2)
    messages = _messages(pool, [_large(0.0), _large(1.0)])
    lending = shared_tensor_pool.lend_in_turn((pickle.loads(message) for message in messages), pool)

    with pytest.raises(RuntimeError, match="step failed"):
        for value in lending:
            if float(value[0]) == 1.0:
                raise RuntimeError("step failed")
    after_the_error = pool.stats().free_slots
    kept = float(value[0])
    pool.retire_loans()

    assert after_the_error == 0 and kept == 1.0
    assert events.log == [("record", 1), ("wait", 1), ("record", 2), ("wait", 2)]
    assert _free_slot_ids(pool) == [0, 1]
    pool.close()


@needs_cuda
def test_interrupted_wait_leaves_both_buffers_with_the_pool_and_writers_stop_waiting(monkeypatch):
    class _InterruptedOnce:
        recorded = 0
        waits: list[int] = []

        def record(self) -> None:
            type(self).recorded += 1
            self.number = type(self).recorded

        def synchronize(self) -> None:
            self.waits.append(self.number)
            if len(self.waits) == 1:
                raise KeyboardInterrupt

    monkeypatch.setattr(torch.cuda, "Event", _InterruptedOnce)
    pool = _pinned_pool(num_slots=2)
    writer = _Writer(pool, [_large(0.0), _large(1.0), _large(2.0)])
    try:
        lending = shared_tensor_pool.lend_in_turn((_receive(writer, index) for index in range(2)), pool)
        next(lending), next(lending)

        with pytest.raises(KeyboardInterrupt):
            pool.retire_loans()
        after_the_interrupt = pool.stats().free_slots
        # Nobody may make that wait again; a writer must not wait for the buffer.
        packed, _ = writer.pack(2)
        pool.retire_loans()
    finally:
        writer.close()

    assert after_the_interrupt == 0 and not packed
    # The interrupted wait is made again before its buffer comes back.
    assert _InterruptedOnce.waits == [1, 1, 2]
    assert _free_slot_ids(pool) == [0, 1]
    pool.close()


@needs_cuda
def test_buffers_come_back_through_the_pool_when_fetching_the_next_object_raises(events):
    def items(messages: list[bytes]):
        yield pickle.loads(messages[0])
        raise RuntimeError("worker died")

    pool = _pinned_pool(num_slots=2)
    lending = shared_tensor_pool.lend_in_turn(items(_messages(pool, [_large(0.0)])), pool)
    next(lending)

    with pytest.raises(RuntimeError, match="worker died"):
        next(lending)
    after_the_error = pool.stats().free_slots
    pool.retire_loans()

    assert after_the_error == 1
    assert events.log == [("record", 1), ("wait", 1)]
    assert _free_slot_ids(pool) == [0, 1]
    pool.close()


@needs_cuda
def test_buffer_dropped_before_it_is_handed_out_returns_its_slot():
    pool = _pinned_pool()

    lent = _send(pool, _large(1.0))
    borrowed = pool.stats().free_slots
    del lent

    assert borrowed == pool.num_slots - 1
    assert _free_slot_ids(pool) == [0, 1]
    pool.close()


@needs_cuda
def test_buffer_whose_uploads_cannot_be_waited_for_stays_lent_and_writers_stop_waiting(monkeypatch, caplog):
    class _CannotBeWaitedFor:
        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            raise RuntimeError("device lost")

    monkeypatch.setattr(torch.cuda, "Event", _CannotBeWaitedFor)
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(1.0), _large(2.0)])
    try:
        lending = shared_tensor_pool.lend_in_turn(iter([_receive(writer, 0)]), pool)
        with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
            values = [float(value[0]) for value in lending]
        packed, _ = writer.pack(1)
    finally:
        writer.close()

    assert values == [1.0] and not packed
    assert pool.stats().free_slots == 0 and pool.stats().no_slot == 1
    assert any("stays lent" in record.message for record in caplog.records)
    pool.close()


@needs_cuda
def test_uploads_are_waited_for_at_once_when_no_event_can_be_recorded(monkeypatch, caplog):
    class _CannotBeRecorded:
        def record(self) -> None:
            raise RuntimeError("no event")

    log: list[str] = []
    monkeypatch.setattr(torch.cuda, "Event", _CannotBeRecorded)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: log.append(f"waited for device {device}"))
    pool = _pinned_pool()
    messages = _messages(pool, [_large(0.0), _large(1.0)])

    def items():
        for message in messages:
            log.append("fetch")
            yield pickle.loads(message)

    lending = shared_tensor_pool.lend_in_turn(items(), pool)
    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        values = [float(value[0]) for value in lending]

    assert values == [0.0, 1.0]
    # Each wait comes right when the mark is due, before the fetch after it.
    assert log == ["fetch", "waited for device None", "fetch", "waited for device None"]
    assert pool.stats().free_slots == pool.num_slots
    assert any("cannot record a CUDA event" in record.message for record in caplog.records)
    pool.close()


@needs_cuda
def test_buffer_stays_lent_when_its_uploads_can_be_neither_marked_nor_waited_for(monkeypatch):
    def refuse(device: Any = None) -> None:
        raise RuntimeError("device lost")

    class _CannotBeRecorded:
        def record(self) -> None:
            raise RuntimeError("no event")

    monkeypatch.setattr(torch.cuda, "Event", _CannotBeRecorded)
    pool = _pinned_pool()
    lending = shared_tensor_pool.lend_in_turn(iter([_send(pool, _large(1.0))]), pool)
    monkeypatch.setattr(torch.cuda, "synchronize", refuse)

    values = [float(value[0]) for value in lending]

    assert values == [1.0]
    assert pool.stats().free_slots == pool.num_slots - 1
    monkeypatch.undo()
    pool.close()


@needs_cuda
def test_uploads_from_lent_buffers_carry_their_values_while_the_slots_are_used_again():
    pool = _pinned_pool(num_slots=2)
    objects = [torch.full((_LARGE,), float(index)) for index in range(8)]
    writer = _Writer(pool, objects)
    try:
        lending = shared_tensor_pool.lend_in_turn((_receive(writer, index) for index in range(len(objects))), pool)
        # Work queued ahead of each upload keeps it pending while the next objects are fetched.
        busy = torch.randn(2048, 2048, device="cuda")
        on_device = []
        for value in lending:
            for _ in range(8):
                busy @ busy
            on_device.append(value.to("cuda", non_blocking=True))
    finally:
        writer.close()

    assert [float(tensor.min()) for tensor in on_device] == [float(index) for index in range(8)]
    assert [float(tensor.max()) for tensor in on_device] == [float(index) for index in range(8)]
    assert pool.stats().no_slot == 0 and pool.stats().viewed == 8
    assert _free_slot_ids(pool) == [0, 1]
    pool.close()


@needs_cuda
def test_grown_pinned_slot_is_registered_again_as_one_range(monkeypatch):
    runtime = _Runtime()
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    pool = _pinned_pool(num_slots=1)
    objects = [torch.zeros(1000), torch.zeros(300_000), torch.zeros(2000)]
    writer = _Writer(pool, objects)
    try:
        for index in range(len(objects)):
            _receive(writer, index)
    finally:
        writer.close()
    address = pool._arenas[0].data_ptr()
    page = os.sysconf("SC_PAGE_SIZE")

    assert runtime.calls == [
        ("register", address, page),
        ("unregister", address),
        ("register", address, -(-1_200_000 // page) * page),
    ]
    pool.close()
    assert runtime.calls[-1] == ("unregister", address)


@needs_cuda
def test_grown_pinned_slot_uploads_tensors_past_its_first_registration():
    pool = _pinned_pool(num_slots=1)
    objects = [torch.arange(_LARGE, dtype=torch.float32), torch.arange(300_000, dtype=torch.float32)]
    writer = _Writer(pool, objects)
    try:
        for index, sent in enumerate(objects):
            lent = _receive(writer, index)
            received = lent.hand_out()
            assert received.is_pinned()
            on_device = received.to("cuda", non_blocking=True)
            assert torch.equal(on_device.cpu(), sent)
            lent.take_back(True)
    finally:
        writer.close()
    pool.close()


@needs_cuda
def test_every_tensor_is_copied_once_cuda_cannot_pin_a_slot(monkeypatch, caplog):
    runtime = _Runtime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=2)
    lent = _send(pool, _large(1.0))
    registered = runtime.calls[0][1]
    runtime.status = 2

    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        copied = _send(pool, _large(2.0))
        again = _send(pool, _large(3.0))
    for arena in pool._arenas:
        arena[: 1 << 16].zero_()
    before_the_close = [call[0] for call in runtime.calls]
    lent.take_back(True)
    pool.close()

    assert not pool.pins_slots
    assert float(copied[0]) == 2.0 and float(again[0]) == 3.0
    assert sum("cannot pin a slot" in record.message for record in caplog.records) == 1
    assert before_the_close == ["register", "register"]
    assert runtime.calls[2:] == [("unregister", registered)]
    assert unreleased == {} and runtime.cleared == 1


@needs_cuda
def test_every_tensor_is_copied_when_cuda_refuses_to_unregister_a_grown_slot(monkeypatch):
    runtime = _Runtime()
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    pool = _pinned_pool(num_slots=1)
    objects = [torch.zeros(1000), torch.arange(300_000, dtype=torch.float32)]
    writer = _Writer(pool, objects)
    try:
        _receive(writer, 0)
        runtime.unregister_status = 1
        grown = _receive(writer, 1)
    finally:
        writer.close()
    pool._arenas[0][: 1 << 16].zero_()

    assert not pool.pins_slots
    assert torch.equal(grown, objects[1])
    assert [call[0] for call in runtime.calls] == ["register", "unregister"] and runtime.cleared == 1
    pool.close()


@needs_cuda
@pytest.mark.parametrize("refused", ["the registration", "the unregistration that grows the slot"])
def test_cuda_kernels_run_after_cuda_refused_a_slot(monkeypatch, refused):
    runtime = shared_tensor_pool._cuda_runtime()
    assert runtime is not None
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", {})
    pool = _pinned_pool(num_slots=1)
    address = pool._arenas[0].data_ptr()
    objects = [torch.zeros(1000), torch.arange(300_000, dtype=torch.float32)]
    writer = _Writer(pool, objects)
    try:
        if refused == "the registration":
            # CUDA refuses to register a range that overlaps one it has registered.
            assert runtime.cudaHostRegister(address, os.sysconf("SC_PAGE_SIZE"), 0) == 0
            received = _receive(writer, 0)
            assert runtime.cudaHostUnregister(address) == 0
        else:
            _receive(writer, 0)
            # CUDA refuses to unregister a range it has not registered, here and again at the close.
            assert runtime.cudaHostUnregister(address) == 0
            received = _receive(writer, 1)
        after_the_refusal = (torch.arange(4, device="cuda") * 2).tolist()
        pool.close()
        after_the_close = (torch.arange(4, device="cuda") * 3).tolist()
    finally:
        writer.close()

    assert not pool.pins_slots
    assert torch.equal(received, objects[0] if refused == "the registration" else objects[1])
    assert after_the_refusal == [0, 2, 4, 6] and after_the_close == [0, 3, 6, 9]


@needs_cuda
def test_every_tensor_is_copied_when_registering_a_slot_raises(monkeypatch, caplog):
    def refuse() -> None:
        raise RuntimeError("no CUDA device")

    pool = _pinned_pool()
    monkeypatch.setattr(torch.cuda, "init", refuse)

    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        received = _send(pool, _large(1.0))

    assert not pool.pins_slots
    assert float(received[0]) == 1.0 and received.is_pinned() and not _in_a_slot(pool, received)
    assert pool.stats().free_slots == pool.num_slots
    assert any("raised" in record.message for record in caplog.records)
    pool.close()


@needs_cuda
def test_every_tensor_is_copied_without_a_cuda_runtime(monkeypatch):
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: None)
    pool = _pinned_pool(num_slots=1)

    received = _send(pool, _large(1.0))
    pool._arenas[0][: 1 << 16].zero_()

    assert not pool.pins_slots
    assert (pool.stats().viewed, pool.stats().copied) == (0, 1)
    assert float(received[0]) == 1.0 and received.is_pinned()
    assert pool.stats().free_slots == 1
    pool.close()


@needs_cuda
def test_tensors_copied_from_a_slot_that_stayed_registered_do_not_view_it():
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(1.0), _large(2.0)])
    try:
        _receive(writer, 0).take_back(True)
        # As after a registration CUDA refused: tensors are copied while the slot stays pinned.
        pool._pins_slots = False
        copied = _receive(writer, 1)
    finally:
        writer.close()
    registered = pool._arenas[0][: 4 * _LARGE].view(torch.float32)
    assert registered.is_pinned()
    registered.zero_()

    assert float(copied.min()) == 2.0 and copied.is_pinned()
    assert pool.stats().free_slots == 1
    pool.close()


@needs_cuda
def test_every_tensor_is_copied_once_another_thread_stopped_the_pinning(monkeypatch):
    pool = _pinned_pool()
    lock = pool._lock

    class _StopsThePinningFirst:
        """Stands for another thread whose registration was refused just before this one takes the lock."""

        def __enter__(self) -> None:
            pool._pins_slots = False
            lock.acquire()

        def __exit__(self, *_: Any) -> None:
            lock.release()

    monkeypatch.setattr(pool, "_lock", _StopsThePinningFirst())

    received = _send(pool, _large(1.0))

    assert (pool.stats().viewed, pool.stats().copied) == (0, 1)
    assert float(received[0]) == 1.0
    pool.close()


@needs_cuda
@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_closing_pool_keeps_lent_slots_pinned_until_their_tensors_are_gone(monkeypatch):
    runtime = _Runtime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=2)
    messages = _messages(pool, [_large(1.0), _large(2.0)])
    lent = pickle.loads(messages[0])
    kept = lent.hand_out()
    pickle.loads(messages[1]).take_back(True)
    lent_address, returned_address = runtime.calls[0][1], runtime.calls[1][1]
    free_read = os.dup(pool._free_read)

    pool.close()
    lent.take_back(True)

    try:
        assert runtime.calls[2:] == [("unregister", returned_address)]
        assert float(kept.min()) == 1.0
        assert list(os.read(free_read, 4)) == [1]
        assert list(unreleased) == [lent_address]
        del kept
        gc.collect()
        assert runtime.calls[3:] == [("unregister", lent_address)]
        assert unreleased == {}
    finally:
        os.close(free_read)


@needs_cuda
def test_tensor_of_a_lent_buffer_stays_readable_and_pinned_after_the_pool_closes():
    pool = _pinned_pool()
    sent = torch.arange(_LARGE, dtype=torch.float32)
    received = _send(pool, sent).hand_out()

    pool.close()
    on_device = received.to("cuda", non_blocking=True)

    assert received.is_pinned() and torch.equal(received, sent)
    assert torch.equal(on_device.cpu(), sent)


@needs_cuda
def test_closed_pinned_pool_takes_no_memory_while_another_forked_process_lives():
    pool = _pinned_pool(num_slots=1)
    bystander = _Writer(pool, [])
    try:
        _send(pool, _large(1.0)).take_back(True)
        assert pool.stats().viewed == 1
        assert bystander.slot_memory() >= shared_tensor_pool._MIN_VIEW_BYTES

        pool.close()

        assert bystander.slot_memory() == 0
    finally:
        bystander.close()


@needs_cuda
def test_slot_lent_as_the_pool_closes_keeps_its_memory_until_its_tensors_are_gone():
    pool = _pinned_pool(num_slots=1)
    bystander = _Writer(pool, [])
    try:
        kept = _send(pool, _large(1.0)).hand_out()

        pool.close()
        memory_while_in_use, value = bystander.slot_memory(), float(kept.min())
        del kept
        gc.collect()

        assert memory_while_in_use >= shared_tensor_pool._MIN_VIEW_BYTES and value == 1.0
        assert bystander.slot_memory() == 0
    finally:
        bystander.close()


@needs_cuda
@pytest.mark.parametrize("gone", ["closed", "collected"])
def test_slot_cuda_does_not_unregister_keeps_its_mapping_and_memory(monkeypatch, caplog, gone):
    runtime = _Runtime()
    runtime.unregister_status = 1
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=1)
    _send(pool, _large(1.0))
    address = pool._arenas[0].data_ptr()
    descriptor = os.dup(pool._descriptors[0])

    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        if gone == "closed":
            pool.close()
        del pool
        gc.collect()

    try:
        assert [call[0] for call in runtime.calls] == ["register", "unregister"]
        assert list(unreleased) == [address]
        memory, value = _slot_backing(descriptor, unreleased[address])
        assert memory >= shared_tensor_pool._MIN_VIEW_BYTES and value == 1.0
        assert any("stays mapped" in record.message for record in caplog.records)
    finally:
        os.close(descriptor)


@needs_cuda
def test_collected_pool_keeps_the_slot_of_a_tensor_pinned_until_the_tensor_is_gone(monkeypatch):
    runtime = _Runtime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=1)
    kept = _send(pool, _large(1.0)).hand_out()
    part = kept[:16]
    address = pool._arenas[0].data_ptr()

    del pool, kept
    gc.collect()
    calls_while_in_use, kept_while_in_use = [call[0] for call in runtime.calls], list(unreleased)
    value = float(part.min())
    del part
    gc.collect()

    assert calls_while_in_use == ["register"] and kept_while_in_use == [address] and value == 1.0
    assert runtime.calls[1:] == [("unregister", address)]
    assert unreleased == {}


def _refuse(device: Any = None) -> None:
    raise RuntimeError("device lost")


def _interrupt(device: Any = None) -> None:
    raise KeyboardInterrupt


@needs_cuda
@pytest.mark.parametrize(
    ("failure", "tried", "warned"),
    [
        pytest.param("CUDA does not unregister", ["register", "unregister"], True, id="unregister-fails"),
        pytest.param(_refuse, ["register"], True, id="wait-fails"),
        # The interruption leaves the finalizer that unregisters the slot before it can warn.
        pytest.param(
            _interrupt,
            ["register"],
            False,
            id="wait-interrupted",
            marks=pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning"),
        ),
    ],
)
def test_slot_of_a_gone_pool_keeps_its_mapping_and_memory_when_it_cannot_be_unregistered_safely(
    monkeypatch, caplog, failure, tried, warned
):
    runtime = _Runtime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=1)
    kept = next(shared_tensor_pool.lend_in_turn(iter([_send(pool, _large(1.0))]), pool))
    address = pool._arenas[0].data_ptr()
    descriptor = os.dup(pool._descriptors[0])
    pool.close()
    if failure == "CUDA does not unregister":
        runtime.unregister_status = 1
    else:
        monkeypatch.setattr(torch.cuda, "synchronize", failure)

    with caplog.at_level(logging.WARNING, logger=shared_tensor_pool.__name__):
        del kept
        gc.collect()

    try:
        assert [call[0] for call in runtime.calls] == tried
        assert list(unreleased) == [address]
        memory, value = _slot_backing(descriptor, unreleased[address])
        assert memory >= shared_tensor_pool._MIN_VIEW_BYTES and value == 1.0
        assert any("stays mapped" in record.message for record in caplog.records) == warned
    finally:
        os.close(descriptor)


@needs_cuda
def test_slot_of_the_only_object_handed_out_waits_for_its_upload_device_before_it_is_unregistered(monkeypatch):
    runtime = _Runtime()
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", {})
    pool = _pinned_pool(num_slots=1)
    kept = next(shared_tensor_pool.lend_in_turn(iter([_send(pool, _large(1.0))]), pool))
    address = pool._arenas[0].data_ptr()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: runtime.calls.append(("wait", device)))

    pool.close()
    calls_while_in_use = len(runtime.calls)
    del kept
    gc.collect()

    assert calls_while_in_use == 1
    assert runtime.calls[1:] == [("wait", torch.cuda.current_device()), ("unregister", address)]


@needs_cuda
@pytest.mark.parametrize("interrupted", ["while the buffer is made", "before the buffer has the slot", "once it has"])
def test_slot_comes_back_once_when_unpacking_is_interrupted_around_the_hand_over_to_its_buffer(
    monkeypatch, interrupted
):
    class _InterruptedLent(shared_tensor_pool._Lent):
        def __init__(self, pool: SharedTensorPool, value: Any) -> None:
            super().__init__(pool, value)
            if interrupted == "while the buffer is made":
                raise KeyboardInterrupt

        def __setattr__(self, name: str, value: Any) -> None:
            handed_over = name == "_slot" and value is not None
            if handed_over and interrupted == "before the buffer has the slot":
                raise KeyboardInterrupt
            super().__setattr__(name, value)
            if handed_over:
                raise KeyboardInterrupt

    pool = _pinned_pool(num_slots=1)
    (message,) = _messages(pool, [_large(1.0)])
    monkeypatch.setattr(shared_tensor_pool, "_Lent", _InterruptedLent)

    with pytest.raises(KeyboardInterrupt):
        pickle.loads(message)
    gc.collect()

    assert list(os.read(pool._free_read, 4)) == [0]
    pool.close()


@needs_cuda
def test_devices_current_at_the_hand_out_and_at_the_mark_are_both_waited_for_at_the_close(monkeypatch, events):
    current = iter([0, 1])
    runtime = _Runtime()
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", {})
    pool = _pinned_pool(num_slots=1)
    lending = shared_tensor_pool.lend_in_turn(iter([_send(pool, _large(1.0))]), pool)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: next(current))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: runtime.calls.append(("wait", device)))

    values = [float(value[0]) for value in lending]
    pool.close()

    assert values == [1.0]
    assert [call[:2] if call[0] == "wait" else call[0] for call in runtime.calls] == [
        "register",
        ("wait", 0),
        ("wait", 1),
        "unregister",
    ]


@needs_cuda
def test_mapping_stays_held_when_its_registration_is_interrupted_as_it_returns(monkeypatch):
    class _InterruptedRuntime(_Runtime):
        def cudaHostRegister(self, address: int, size: int, flags: int) -> int:
            status = super().cudaHostRegister(address, size, flags)
            if len(self.calls) == 1:
                raise KeyboardInterrupt
            return status

    runtime = _InterruptedRuntime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=1)
    (message,) = _messages(pool, [_large(1.0)])
    address = pool._arenas[0].data_ptr()

    with pytest.raises(KeyboardInterrupt):
        pickle.loads(message)
    # The slot went back to the writers, and CUDA would refuse to register it a second time.
    runtime.status = 712
    again = _send(pool, _large(2.0))
    pinning = pool.pins_slots
    descriptor = os.dup(pool._descriptors[0])
    pool.close()
    del pool
    gc.collect()

    try:
        assert float(again[0]) == 2.0 and not pinning
        assert [call[0] for call in runtime.calls] == ["register"]
        assert [arena.data_ptr() for arena in unreleased.values()] == [address] == list(unreleased)
        memory, value = _slot_backing(descriptor, unreleased[address])
        assert memory >= shared_tensor_pool._MIN_VIEW_BYTES and value == 2.0
    finally:
        os.close(descriptor)


@needs_cuda
def test_slot_cuda_may_have_registered_keeps_its_memory_when_packing_stops(monkeypatch):
    runtime = _Runtime()
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", {})
    pool = _pinned_pool(num_slots=2)
    # The second reservation is the second object's, made in the other slot.
    writer = _Writer(pool, [_large(1.0), _large(2.0)], setup=_fill_shared_memory_after(1))
    try:
        _receive(writer, 0).take_back(True)
        with pytest.raises(SharedTensorPoolExhausted):
            writer.pack(1)
    finally:
        writer.close()

    memory, value = _slot_backing(pool._descriptors[0], pool._arenas[0])
    assert pool.stats().disabled is not None and pool.stats().free_slots == 2
    assert memory >= shared_tensor_pool._MIN_VIEW_BYTES and value == 1.0
    assert int(pool._committed[0]) == 4 * _LARGE
    pool.close()


@needs_cuda
def test_close_interrupted_while_unregistering_keeps_every_registered_slot_mapped(monkeypatch):
    class _InterruptedRuntime(_Runtime):
        def cudaHostUnregister(self, address: int) -> int:
            super().cudaHostUnregister(address)
            raise KeyboardInterrupt

    runtime = _InterruptedRuntime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=2)
    for message in _messages(pool, [_large(1.0), _large(2.0)]):
        pickle.loads(message).take_back(True)
    addresses = sorted(arena.data_ptr() for arena in pool._arenas)

    with pytest.raises(KeyboardInterrupt):
        pool.close()
    del pool
    gc.collect()

    assert [call[0] for call in runtime.calls] == ["register", "register", "unregister"]
    assert sorted(unreleased) == addresses == sorted(arena.data_ptr() for arena in unreleased.values())


@needs_cuda
def test_interrupted_close_keeps_registered_slots_mapped_and_closes_the_files(monkeypatch):
    runtime = _Runtime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    before = _open_descriptors()
    pool = _pinned_pool(num_slots=1)
    lending = shared_tensor_pool.lend_in_turn(iter([_send(pool, _large(1.0))]), pool)
    assert [float(value[0]) for value in lending] == [1.0]
    address = pool._arenas[0].data_ptr()
    monkeypatch.setattr(torch.cuda, "synchronize", _interrupt)

    with pytest.raises(KeyboardInterrupt):
        pool.close()

    assert [call[0] for call in runtime.calls] == ["register"]
    assert list(unreleased) == [address]
    # The mapping that is kept holds its file.
    assert _open_descriptors() == before + 1


@needs_cuda
def test_forked_copy_dropping_a_tensor_of_a_closed_pool_unregisters_nothing(monkeypatch):
    unregistered = torch.zeros(1, dtype=torch.int64).share_memory_()

    class _CountingRuntime(_Runtime):
        def cudaHostUnregister(self, address: int) -> int:
            unregistered[0] += 1
            return super().cudaHostUnregister(address)

    def drop_the_tensor() -> None:
        holder.clear()
        gc.collect()

    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", _CountingRuntime)
    # CUDA refuses a forked copy's wait; the copy must hold back even when the wait succeeds.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    pool = _pinned_pool(num_slots=1)
    holder = [_send(pool, _large(1.0)).hand_out()]
    pool.close()

    child = _Writer(pool, [], setup=drop_the_tensor)
    try:
        child.open_descriptors()
    finally:
        child.close()
    in_the_child = int(unregistered[0])
    holder.clear()
    gc.collect()

    assert in_the_child == 0 and int(unregistered[0]) == 1


@needs_cuda
def test_slot_stays_mapped_and_registered_when_its_uploads_cannot_be_waited_for(monkeypatch):
    def refuse(device: Any = None) -> None:
        raise RuntimeError("device lost")

    runtime = _Runtime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=1)
    lending = shared_tensor_pool.lend_in_turn(iter([_send(pool, _large(1.0))]), pool)
    assert [float(value[0]) for value in lending] == [1.0]
    address = pool._arenas[0].data_ptr()
    monkeypatch.setattr(torch.cuda, "synchronize", refuse)

    pool.close()

    assert pool._resources.devices == {torch.cuda.current_device()}
    assert [call[0] for call in runtime.calls] == ["register"]
    assert list(unreleased) == [address]


@needs_cuda
def test_pool_closing_during_a_registration_waits_for_it(monkeypatch):
    registering, registered = threading.Event(), threading.Event()

    class _SlowRuntime(_Runtime):
        def cudaHostRegister(self, address: int, size: int, flags: int) -> int:
            registering.set()
            assert registered.wait(_TIMEOUT_SECONDS)
            return super().cudaHostRegister(address, size, flags)

    runtime = _SlowRuntime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    pool = _pinned_pool(num_slots=1)
    (message,) = _messages(pool, [_large(1.0)])
    address = pool._arenas[0].data_ptr()
    unpacked: list[Any] = []
    unpacking = threading.Thread(target=lambda: unpacked.append(pickle.loads(message)), daemon=True)
    closing = threading.Thread(target=pool.close, daemon=True)

    unpacking.start()
    assert registering.wait(_TIMEOUT_SECONDS)
    closing.start()
    closing.join(0.2)
    closed_during_the_registration = not closing.is_alive()
    registered.set()
    unpacking.join(_TIMEOUT_SECONDS)
    closing.join(_TIMEOUT_SECONDS)

    assert not closed_during_the_registration
    # The slot counts as lent at the close: it stays registered under the tensor that was being unpacked.
    assert [call[0] for call in runtime.calls] == ["register"]
    assert float(unpacked.pop().hand_out()[0]) == 1.0
    gc.collect()
    assert runtime.calls[1:] == [("unregister", address)]
    assert unreleased == {}


def _fill_the_slots(writer: _Writer, count: int) -> list[bytes]:
    messages = []
    for index in range(count):
        packed, message = writer.pack(index)
        assert packed and message is not None
        messages.append(message)
    return messages


@needs_cuda
def test_writer_waits_for_a_pinned_slot_until_one_comes_back():
    pool = _pinned_pool(num_slots=2)
    objects = [_large(float(index)) for index in range(3)]
    writer = _Writer(pool, objects)
    try:
        messages = _fill_the_slots(writer, 2)
        writer._connection.send(2)
        assert not writer._connection.poll(3 * shared_tensor_pool._RECHECK_SECONDS)
        lent = pickle.loads(messages[0])
        assert not writer._connection.poll(3 * shared_tensor_pool._RECHECK_SECONDS)
        lent.take_back(True)
        assert writer._connection.poll(_TIMEOUT_SECONDS)
        packed, message = writer._connection.recv()
        assert packed and float(pickle.loads(message).hand_out()[0]) == 2.0
    finally:
        writer.close()
    assert pool.stats().no_slot == 0
    pool.close()


@needs_cuda
def test_writer_of_a_pool_that_copies_does_not_wait_for_a_slot(monkeypatch):
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: None)
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(0.0), _large(1.0)])
    try:
        _fill_the_slots(writer, 1)
        packed, _ = writer.pack(1)
    finally:
        writer.close()

    assert not packed and pool.stats().no_slot == 1
    pool.close()


@needs_cuda
def test_writer_stops_waiting_for_a_pinned_slot_when_the_pool_closes():
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(0.0), _large(1.0)])
    try:
        _fill_the_slots(writer, 1)
        writer._connection.send(1)
        assert not writer._connection.poll(3 * shared_tensor_pool._RECHECK_SECONDS)
        pool.close()
        assert writer._connection.poll(_TIMEOUT_SECONDS)
        packed, _ = writer._connection.recv()
        assert not packed
    finally:
        writer.close()


@needs_cuda
def test_writer_stops_waiting_for_a_pinned_slot_when_the_pool_is_collected():
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(0.0), _large(1.0)])
    try:
        _fill_the_slots(writer, 1)
        writer._connection.send(1)
        assert not writer._connection.poll(3 * shared_tensor_pool._RECHECK_SECONDS)
        del pool
        gc.collect()
        assert writer._connection.poll(_TIMEOUT_SECONDS)
        packed, _ = writer._connection.recv()
        assert not packed
    finally:
        writer.close()


@needs_cuda
def test_writer_sent_away_by_a_loader_shutting_down_is_not_counted_as_a_fallback():
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(0.0), _large(1.0)])
    try:
        _fill_the_slots(writer, 1)
        writer._connection.send(1)
        assert not writer._connection.poll(3 * shared_tensor_pool._RECHECK_SECONDS)
        pool.shut_down()
        assert writer._connection.poll(_TIMEOUT_SECONDS)
        packed, _ = writer._connection.recv()
        assert not packed
    finally:
        writer.close()
    assert pool.stats().no_slot == 0
    pool.close()


def _lose_the_owner() -> None:
    os.getppid = lambda: 1  # type: ignore[assignment]


@needs_cuda
def test_writer_stops_waiting_for_a_pinned_slot_when_the_owner_process_is_gone():
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(0.0), _large(1.0)], setup=_lose_the_owner)
    try:
        _fill_the_slots(writer, 1)
        packed, _ = writer.pack(1)
        assert not packed
    finally:
        writer.close()
    pool.close()


@needs_cuda
def test_pinned_pool_packs_nothing_once_shared_memory_is_full():
    pool = _pinned_pool(num_slots=2)
    writer = _Writer(pool, [_large(0.0), _large(1.0)], setup=_fill_shared_memory_after(1))
    try:
        _fill_the_slots(writer, 1)
        for index in (1, 0):
            with pytest.raises(SharedTensorPoolExhausted):
                writer.pack(index)
    finally:
        writer.close()

    assert pool.stats().disabled is not None and pool.stats().packed == 1
    pool.close()


@needs_cuda
def test_writer_waiting_for_a_pinned_slot_raises_once_shared_memory_is_full():
    pool = _pinned_pool(num_slots=1)
    writer = _Writer(pool, [_large(0.0), _large(1.0)])
    try:
        _fill_the_slots(writer, 1)
        writer.request_pack(1)
        assert not writer._connection.poll(3 * shared_tensor_pool._RECHECK_SECONDS)
        # Another writer ran out of shared memory.
        pool._out_of_memory[0] = 1
        with pytest.raises(SharedTensorPoolExhausted):
            writer.receive_pack()
    finally:
        writer.close()
    pool.close()


@needs_cuda
def test_writer_borrows_nothing_from_a_closed_pool():
    pool = _pinned_pool()
    writer = _Writer(pool, [_large(0.0)])
    try:
        pool.close()
        packed, _ = writer.pack(0)
        assert not packed
    finally:
        writer.close()


@needs_cuda
def test_forked_copy_of_the_pool_being_collected_or_closed_leaves_the_pool_in_use():
    pool = _pinned_pool()

    def collect_then_close() -> None:
        pool._finalizer()
        pool.close()

    with pool._lock:
        child = _Writer(pool, [_large(0.0)], setup=collect_then_close)
    try:
        child.open_descriptors()
        packed, _ = child.pack(0)
        writer = _Writer(pool, [_large(1.0)])
        try:
            lent = _receive(writer, 0)
        finally:
            writer.close()
    finally:
        child.close()

    assert not packed and not pool.closed
    assert float(lent.hand_out()[0]) == 1.0
    lent.take_back(True)
    pool.close()


@needs_cuda
def test_forked_copy_of_a_lent_buffer_being_dropped_returns_no_slot_and_takes_no_lock():
    pool = _pinned_pool(num_slots=1)
    holder = [_send(pool, _large(1.0))]
    locked = threading.Event()
    forked = threading.Event()

    def hold_the_lock() -> None:
        with pool._lock:
            locked.set()
            assert forked.wait(_TIMEOUT_SECONDS)

    holding = threading.Thread(target=hold_the_lock, daemon=True)
    holding.start()
    assert locked.wait(_TIMEOUT_SECONDS)
    # Forked while another thread holds the pool's lock: that thread does not exist in the child.
    child = _Writer(pool, [], setup=holder.clear)
    forked.set()
    holding.join(_TIMEOUT_SECONDS)
    try:
        child.open_descriptors()
    finally:
        child.close()
    after_the_child = pool.stats().free_slots

    holder.clear()

    assert after_the_child == 0
    assert _free_slot_ids(pool) == [0]
    pool.close()


@needs_cuda
def test_closed_pinned_pool_holds_no_descriptor():
    before = _open_descriptors()
    pool = _pinned_pool()
    _send(pool, _large(1.0)).take_back(True)

    pool.close()

    assert _open_descriptors() == before
