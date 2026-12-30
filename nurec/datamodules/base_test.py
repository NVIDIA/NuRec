# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import errno
import functools
import gc
import logging
import os
import pickle
import threading
import time

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from torch.utils.data import Dataset, Subset

import nurec.datamodules.base as datamodule_base

from nurec.config.datamodule import SODatamoduleConfig
from nurec.datamodules.base import BaseDataModule, ForkSafeDataLoader, SODataModule, _SharedBufferCollate
from nurec.utils import shared_tensor_pool
from nurec.utils.batch import CameraFrameLabels, DataAndRenderingBatch, DataBatch, FrameMeta, RectSubsampled
from nurec.utils.shared_tensor_pool import SharedTensorPool, SharedTensorPoolExhausted, SharedTensorPoolUnavailable


@pytest.mark.parametrize(
    ("mode", "world_size", "expected"),
    [("trainval", 2, [("train", True), ("val", False)]), ("val", 2, [("val", True)]), ("train", 1, [("train", False)])],
)
def test_first_ddp_split_shares_cuboids(monkeypatch, mode, world_size, expected):
    make = Mock()
    monkeypatch.setattr("nurec.datamodules.base.make_dataset", make)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    SODataModule(
        SimpleNamespace(
            mode=mode,
            dataset=SimpleNamespace(name="ncore"),
            trainer=SimpleNamespace(relative_num_workers=False, world_size=world_size),
            datamodule=SODatamoduleConfig.model_construct(train_num_workers=0, val_num_workers=0, test_num_workers=0),
        )
    )
    assert [(call.kwargs["split"], call.kwargs["share_cuboid_tracks"]) for call in make.call_args_list] == expected


def _datamodule() -> SODataModule:
    datamodule = object.__new__(SODataModule)
    BaseDataModule.__init__(datamodule)
    object.__setattr__(datamodule, "trainer", SimpleNamespace(global_rank=0))
    object.__setattr__(
        datamodule, "nurec_config", SimpleNamespace(trainer=SimpleNamespace(gradient_accumulation_steps=1))
    )
    object.__setattr__(
        datamodule,
        "config",
        SimpleNamespace(
            prefetch=SimpleNamespace(enabled=False),
            mock_dataloader=False,
            train_num_workers=0,
            train_batch_size=1,
        ),
    )
    object.__setattr__(datamodule, "train_dataset", [object()])
    datamodule._train_loader_generator = None
    return datamodule


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA prefetch")
@pytest.mark.parametrize("accumulation_steps", [1, 2])
def test_prefetched_frames_share_full_image_crop_storage(accumulation_steps):
    datamodule = _datamodule()
    datamodule.config.prefetch = SimpleNamespace(enabled=True, queue_size=2)
    datamodule.nurec_config.trainer.gradient_accumulation_steps = accumulation_steps
    datamodule.train_dataset = Subset(_FrameDataset(), range(2))

    first, second = [sample.data.camera.meta[0] for sample in _samples(datamodule.train_dataloader())]
    assert [first.unique_frame_idx_tensor.item(), second.unique_frame_idx_tensor.item()] == [0, 1]
    assert first.subsample.rect_points_lb.is_cuda
    assert first.subsample.rect_points_lb.data_ptr() == second.subsample.rect_points_lb.data_ptr()
    assert first.subsample.resolution.data_ptr() == second.subsample.resolution.data_ptr()
    rect = _FrameDataset()[0].data.camera.meta[0].subsample
    from_training_stream = datamodule.crop_cache.transfer(rect, first.subsample.resolution.device)
    assert first.subsample.rect_points_lb.data_ptr() == from_training_stream.rect_points_lb.data_ptr()
    assert first.subsample.resolution.data_ptr() == from_training_stream.resolution.data_ptr()


def test_training_iterator_does_not_advance_default_cpu_rng():
    datamodule = _datamodule()

    initial_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(42)
        expected = torch.rand(4)

        # Rewind the global stream so any DataLoader consumption changes the comparison below.
        torch.manual_seed(42)
        # Each iterator consumes a worker seed from the DataLoader's private generator.
        iter(datamodule.train_dataloader())
        assert datamodule._train_loader_generator is not None
        generator_state_after_first_iterator = datamodule._train_loader_generator.get_state()
        iter(datamodule.train_dataloader())
        generator_state_after_second_iterator = datamodule._train_loader_generator.get_state()
        actual = torch.rand(4)
    finally:
        torch.random.set_rng_state(initial_state)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.equal(generator_state_after_first_iterator, generator_state_after_second_iterator)


def test_training_loader_generator_state_continues_after_checkpoint():
    source = _datamodule()
    iter(source.train_dataloader())
    state_dict = source.state_dict()
    assert state_dict["train_loader_generator_rank_count"] == len(state_dict["train_loader_generator_states"])

    resumed = _datamodule()
    resumed.load_state_dict(state_dict)
    assert source._train_loader_generator is not None
    assert resumed._train_loader_generator is not None
    torch.testing.assert_close(
        resumed._train_loader_generator.get_state(),
        source._train_loader_generator.get_state(),
        atol=0,
        rtol=0,
    )

    # Matching iterator creation must advance both restored streams identically.
    iter(source.train_dataloader())
    iter(resumed.train_dataloader())
    torch.testing.assert_close(
        resumed._train_loader_generator.get_state(),
        source._train_loader_generator.get_state(),
        atol=0,
        rtol=0,
    )


def test_training_loader_generator_state_selects_global_rank():
    states = [torch.Generator(device="cpu").manual_seed(seed).get_state() for seed in (42, 43)]
    datamodule = _datamodule()
    datamodule.trainer.global_rank = 1

    datamodule.load_state_dict({"train_loader_generator_states": states})

    assert datamodule._train_loader_generator is not None
    torch.testing.assert_close(datamodule._train_loader_generator.get_state(), states[1], atol=0, rtol=0)


def test_missing_training_loader_generator_state_keeps_lazy_initialization():
    datamodule = _datamodule()

    datamodule.load_state_dict({})

    assert datamodule._train_loader_generator is None


def test_new_rank_keeps_lazy_training_loader_generator_initialization(monkeypatch):
    saved_state = torch.Generator(device="cpu").manual_seed(42).get_state()
    initialized_state = torch.Generator(device="cpu").manual_seed(777).get_state()
    monkeypatch.setattr("nurec.datamodules.base.compute_process_local_rng_seed", lambda: 777)
    datamodule = _datamodule()
    datamodule.trainer.global_rank = 1

    datamodule.load_state_dict({"train_loader_generator_states": [saved_state], "train_loader_generator_rank_count": 1})

    assert datamodule._train_loader_generator is None
    datamodule.train_dataloader()
    assert datamodule._train_loader_generator is not None
    torch.testing.assert_close(datamodule._train_loader_generator.get_state(), initialized_state, atol=0, rtol=0)


def test_missing_saved_rank_training_loader_generator_state_raises():
    saved_state = torch.Generator(device="cpu").manual_seed(42).get_state()
    datamodule = _datamodule()
    datamodule.trainer.global_rank = 1

    with pytest.raises(ValueError, match="no training-loader generator state for rank 1"):
        datamodule.load_state_dict(
            {"train_loader_generator_states": [saved_state], "train_loader_generator_rank_count": 2}
        )


class _EinsumDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.einsum("ij,nj->ni", torch.eye(3), torch.randn(2048, 3))


def test_fork_safe_dataloader_workers_run_cpu_matmul_after_parent_used_openmp():
    # Regression test for past DGX Spark failure: a worker forked from a process whose OpenMP pool is warm used to
    # hang in its first einsum.
    a = torch.randn(512, 512)
    for _ in range(5):
        (a @ a).sum()

    loader = ForkSafeDataLoader(_EinsumDataset(), num_workers=2, timeout=60)

    assert [batch.shape for batch in loader] == [(1, 2048, 3)] * 4


class _CollectingDataset(Dataset):
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> torch.Tensor:
        gc.collect()
        return torch.zeros(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fork_safe_dataloader_workers_do_not_free_parent_cuda_garbage():
    gc.disable()  # keeps the garbage uncollected in this process until the workers fork
    try:
        cycle: list = [torch.ones(1024, device="cuda")]
        cycle.append(cycle)
        cycle[0].record_stream(torch.cuda.Stream())  # freeing it records a CUDA event
        del cycle

        loader = ForkSafeDataLoader(_CollectingDataset(), num_workers=2, timeout=60)

        assert len(list(loader)) == 2
    finally:
        gc.enable()


_FRAMES = 40


# Image size whose colour tensor is large enough to be read in place from a pinned pool buffer.
_LARGE_IMAGE = (96, 256)
assert _LARGE_IMAGE[0] * _LARGE_IMAGE[1] * 3 * 4 >= shared_tensor_pool._MIN_VIEW_BYTES


def _frame_semantic(frame: int, height: int = 3, width: int = 4) -> torch.Tensor:
    elements = torch.arange(height * 2 * width, dtype=torch.int64) % 200
    return (elements.to(torch.uint8).reshape(1, height, 2 * width, 1) + frame)[:, :, ::2]


class _FrameDataset(Dataset):
    """Samples whose tensors are all derived from the frame index."""

    def __init__(self, height: int = 3, width: int = 4) -> None:
        self.height, self.width = height, width

    def __len__(self) -> int:
        return _FRAMES

    def __getitem__(self, index: int) -> DataAndRenderingBatch:
        height, width = self.height, self.width
        rect = RectSubsampled.from_subsample(
            original_width=2 * width,
            original_height=2 * height,
            width=width,
            height=height,
            i=0,
            j=0,
            subsample_factor=2,
        )
        meta = FrameMeta(unique_sensor_idx=0, unique_frame_idx=index, training_frame_idx=index, subsample=rect)
        labels = CameraFrameLabels(
            rgb=torch.full((1, height, width, 3), float(index)), semantic=_frame_semantic(index, height, width)
        )
        return DataAndRenderingBatch(data=DataBatch(camera=DataBatch.Camera(meta=[meta], labels=labels)))


def _frame_of(sample: DataAndRenderingBatch) -> int:
    """Return the sample's frame after checking that every tensor belongs to it."""
    camera = sample.data.camera
    assert camera is not None
    frame, frame_tensor = camera.meta[0].unique_frame_idx, camera.meta[0].unique_frame_idx_tensor
    rgb, semantic = camera.labels.rgb, camera.labels.semantic
    assert frame_tensor is not None and rgb is not None and semantic is not None
    assert frame_tensor.item() == frame
    height, width = rgb.shape[1:3]
    assert torch.equal(rgb.cpu(), torch.full((1, height, width, 3), float(frame)))
    assert torch.equal(semantic.cpu(), _frame_semantic(frame, height, width))
    return frame


def _frame_loader(num_workers: int, accumulation_steps: int = 1, image: tuple[int, int] = (3, 4), **config):
    datamodule = _datamodule()
    datamodule.config.train_num_workers = num_workers
    for name, value in config.items():
        setattr(datamodule.config, name, value)
    datamodule.nurec_config.trainer.gradient_accumulation_steps = accumulation_steps
    object.__setattr__(datamodule, "train_dataset", _FrameDataset(*image))
    return datamodule.train_dataloader()


def _samples(loader) -> list[DataAndRenderingBatch]:
    return [sample for item in loader for sample in (item if isinstance(item, list) else [item])]


def _frames(loader) -> list[int]:
    """Return the frame of every sample, each checked before the next item is fetched."""
    return [_frame_of(sample) for item in loader for sample in (item if isinstance(item, list) else [item])]


def _plain_loader(image: tuple[int, int], **arguments) -> ForkSafeDataLoader:
    arguments.setdefault("persistent_workers", True)
    arguments.setdefault("collate_fn", _SharedBufferCollate(lambda items: items[0]))
    return ForkSafeDataLoader(_FrameDataset(*image), pin_memory=True, **arguments)


class _RecordingRuntime:
    """The CUDA runtime, noting which addresses are registered."""

    def __init__(self) -> None:
        runtime = shared_tensor_pool._cuda_runtime()
        assert runtime is not None
        self._runtime = runtime
        self.registered: set[int] = set()

    def cudaHostRegister(self, address: int, size: int, flags: int) -> int:
        status = self._runtime.cudaHostRegister(address, size, flags)
        if status == 0:
            self.registered.add(address)
        return status

    def cudaHostUnregister(self, address: int) -> int:
        status = self._runtime.cudaHostUnregister(address)
        if status == 0:
            self.registered.discard(address)
        return status

    def cudaGetLastError(self) -> int:
        return self._runtime.cudaGetLastError()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need the pin-memory thread")
@pytest.mark.parametrize("accumulation_steps", [1, 2])
def test_training_samples_arrive_intact_through_shared_buffers(accumulation_steps):
    loader = _frame_loader(num_workers=2, accumulation_steps=accumulation_steps)

    epochs = [_samples(loader), _samples(loader)]

    for samples in epochs:
        assert [_frame_of(sample) for sample in samples] == list(range(_FRAMES))
    last = epochs[-1][-1].data.camera
    assert last.labels.rgb.is_pinned() and last.meta[0].unique_frame_idx_tensor.is_pinned()
    pool = loader.collate_fn.pool
    stats = pool.stats()
    assert stats.packed == 2 * _FRAMES // accumulation_steps
    assert stats.no_slot == 0 and stats.oversize_tensors == 0
    assert stats.free_slots == pool.num_slots


def _tensors(value: object) -> list[torch.Tensor]:
    """Return every tensor reachable from ``value`` through containers and dataclasses."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in _tensors(item)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [tensor for field in dataclasses.fields(value) for tensor in _tensors(getattr(value, field.name, None))]
    return []


def _in_a_buffer(pool, tensor: torch.Tensor) -> bool:
    return tensor.device.type == "cpu" and any(
        0 <= tensor.data_ptr() - arena.data_ptr() < pool.slot_bytes for arena in pool._arenas
    )


def _pin_memory_threads() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if "_pin_memory_loop" in thread.name}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
@pytest.mark.parametrize("accumulation_steps", [1, 2])
def test_large_samples_are_read_from_pinned_buffers_that_all_come_back(accumulation_steps):
    loader = _frame_loader(num_workers=2, accumulation_steps=accumulation_steps, image=_LARGE_IMAGE)
    frames: list[int] = []
    in_a_buffer: list[bool] = []
    free_after_each_epoch = []

    on_device = []
    for _ in range(2):
        for item in loader:
            for sample in item if isinstance(item, list) else [item]:
                # Uploaded before the next item is requested, as the training step does, and not waited for.
                on_device.append(sample.data.camera.labels.rgb.to("cuda", non_blocking=True))
                frames.append(_frame_of(sample))
                in_a_buffer.append(_in_a_buffer(loader.collate_fn.pool, sample.data.camera.labels.rgb))
        free_after_each_epoch.append(loader.collate_fn.pool.stats().free_slots)

    pool = loader.collate_fn.pool
    stats = pool.stats()
    assert frames == 2 * list(range(_FRAMES))
    assert [(float(image.min()), float(image.max())) for image in on_device] == [(frame, frame) for frame in frames]
    assert pool.pins_slots and all(in_a_buffer)
    assert stats.packed == 2 * _FRAMES // accumulation_steps
    assert (stats.viewed, stats.copied) == (stats.packed, 0)
    assert stats.no_slot == 0 and stats.oversize_tensors == 0
    assert free_after_each_epoch == [pool.num_slots, pool.num_slots]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_transferred_sample_points_into_no_pool_buffer():
    loader = _frame_loader(num_workers=2, image=_LARGE_IMAGE)
    iterator = iter(loader)
    sample = next(iterator)
    pool = loader.collate_fn.pool
    before = [tensor for tensor in _tensors(sample) if _in_a_buffer(pool, tensor)]

    moved = sample.to(torch.device("cuda"), non_blocking=True)

    assert len(before) == 1
    assert _frame_of(moved) == 0
    assert [tensor for tensor in _tensors(moved) if _in_a_buffer(pool, tensor)] == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_sample_of_a_temporary_iteration_keeps_its_values_until_the_loader_is_iterated_again():
    loader = _frame_loader(num_workers=2, image=_LARGE_IMAGE)

    sample = next(iter(loader))
    gc.collect()
    pool = loader.collate_fn.pool
    deadline = time.monotonic() + 60
    # Every other buffer is taken, so a worker waits for this sample's.
    while pool.stats().packed < pool.num_slots and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(3 * shared_tensor_pool._RECHECK_SECONDS)
    lent = pool.num_slots - pool.stats().free_slots
    first = _frame_of(sample)
    frames = _frames(loader)

    assert lent == pool.num_slots and first == 0
    assert frames == list(range(_FRAMES))
    assert pool.stats().free_slots == pool.num_slots


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_loader_iterated_again_while_its_buffers_are_lent_does_not_wait_for_them():
    loader = _plain_loader(_LARGE_IMAGE, num_workers=1)
    first = iter(loader)
    frames = [_frame_of(next(first)), _frame_of(next(first))]
    pool = loader.collate_fn.pool
    assert pool.pins_slots and pool.stats().free_slots == 0
    restarted: list[list[int]] = []

    # Both buffers are lent and the worker waits for one; iterating again has to give them back first.
    again = threading.Thread(target=lambda: restarted.append(_frames(loader)), daemon=True)
    again.start()
    again.join(60)

    assert frames == [0, 1]
    assert restarted == [list(range(_FRAMES))]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_sample_keeps_its_values_while_a_loader_that_keeps_no_workers_is_iterated_again():
    loader = _plain_loader(_LARGE_IMAGE, num_workers=2, persistent_workers=False)
    first = iter(loader)
    sample = next(first)
    pool = loader.collate_fn.pool
    deadline = time.monotonic() + 60
    # Every other buffer of the first iteration is taken, so one of its workers waits for the sample's.
    while pool.stats().packed < pool.num_slots and time.monotonic() < deadline:
        time.sleep(0.01)

    second = iter(loader)
    frame = _frame_of(next(second))
    time.sleep(3 * shared_tensor_pool._RECHECK_SECONDS)

    assert loader.collate_fn.pool is not pool
    assert pool.stats().packed == pool.num_slots and pool.stats().free_slots == 0
    assert _frame_of(sample) == 0 and frame == 0
    assert _frame_of(next(first)) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_starting_a_loader_leaves_the_samples_of_another_loader_with_the_same_collate_alone():
    collate = _SharedBufferCollate(lambda items: items[0])
    one = _plain_loader(_LARGE_IMAGE, num_workers=1, collate_fn=collate)
    other = _plain_loader(_LARGE_IMAGE, num_workers=1, collate_fn=collate)
    sample = next(iter(one))
    pool = collate.pool
    deadline = time.monotonic() + 60
    # The other buffer is taken, so the worker waits for the sample's.
    while pool.stats().packed < pool.num_slots and time.monotonic() < deadline:
        time.sleep(0.01)

    others = iter(other)
    frame = _frame_of(next(others))
    time.sleep(3 * shared_tensor_pool._RECHECK_SECONDS)
    packed, kept = pool.stats().packed, _frame_of(sample)
    restarted: list[Any] = []

    def restart() -> None:
        again = iter(one)
        restarted.extend((again, next(again)))

    restarting = threading.Thread(target=restart, daemon=True)
    restarting.start()
    restarting.join(60)
    assert collate.pool is not pool and frame == 0
    assert packed == pool.num_slots and kept == 0
    assert len(restarted) == 2
    again, fresh = restarted
    # Fetching from the other loader takes back none of this loader's buffers.
    more = [_frame_of(next(others)), _frame_of(next(others))]
    time.sleep(3 * shared_tensor_pool._RECHECK_SECONDS)

    assert more == [1, 2] and _frame_of(fresh) == 0
    assert [_frame_of(sample) for sample in again] == list(range(1, _FRAMES))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
@pytest.mark.parametrize(
    "failing", [(torch.utils.data.DataLoader, "_get_iterator"), (ForkSafeDataLoader, "_release_openmp_pool")]
)
def test_loader_whose_workers_do_not_start_keeps_no_pool(monkeypatch, failing):
    def fail(*_: Any) -> None:
        raise RuntimeError("cannot start workers")

    def open_and_note(self: ForkSafeDataLoader) -> Any:
        opened.append(open_pool(self))
        return opened[-1]

    opened: list[Any] = []
    open_pool = ForkSafeDataLoader._open_shared_tensor_pool
    monkeypatch.setattr(ForkSafeDataLoader, "_open_shared_tensor_pool", open_and_note)
    loader = _plain_loader(_LARGE_IMAGE, num_workers=1)
    with monkeypatch.context() as patch:
        patch.setattr(*failing, fail)
        with pytest.raises(RuntimeError, match="cannot start workers"):
            iter(loader)
    after_the_failure = loader._shared_tensor_pool, loader.collate_fn.pool

    frames = _frames(loader)

    assert after_the_failure == (None, None) and opened[0].closed
    assert frames == list(range(_FRAMES)) and not opened[1].closed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_buffers_of_a_finished_loader_stay_pinned_only_while_their_samples_are_in_use(monkeypatch):
    runtime = _RecordingRuntime()
    unreleased: dict[int, torch.Tensor] = {}
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    monkeypatch.setattr(shared_tensor_pool, "_unreleased_arenas", unreleased)
    loader = _plain_loader(_LARGE_IMAGE, num_workers=2)
    iterator = iter(loader)
    # Every item is delivered and no further one is asked for, as by a trainer that knows the length.
    for _ in range(_FRAMES):
        sample = next(iterator)
    registered_while_iterating = len(runtime.registered)

    # What Lightning does to a loader it is done with.
    loader._iterator._shutdown_workers()
    loader._iterator = None
    del iterator
    gc.collect()
    registered_after_the_teardown = len(runtime.registered)
    last = _frame_of(sample)
    del sample
    gc.collect()

    assert registered_while_iterating == 4 and loader.collate_fn.pool is None
    assert registered_after_the_teardown == 1 and last == _FRAMES - 1
    assert runtime.registered == set() and unreleased == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_loader_with_more_outstanding_results_than_slots_gets_copies():
    loader = _plain_loader(_LARGE_IMAGE, num_workers=2, prefetch_factor=128)

    frames = _frames(loader)

    pool = loader.collate_fn.pool
    assert pool.num_slots < 2 * 128 and not pool.pins_slots
    assert frames == list(range(_FRAMES))
    assert pool.stats().viewed == 0 and pool.stats().copied == _FRAMES


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_loader_with_pinned_buffers_starts_no_pin_memory_thread():
    loader = _frame_loader(num_workers=2, image=_LARGE_IMAGE)
    before = _pin_memory_threads()

    sample = next(iter(loader))

    assert loader.collate_fn.pool.pins_slots and sample.data.camera.labels.rgb.is_pinned()
    assert _pin_memory_threads() == before
    assert loader.pin_memory


class _OversizeDataset(Dataset):
    """Items with a tensor that fits a 1 MiB buffer and one that does not."""

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"image": torch.full((128 << 10,), float(index)), "points": torch.full((512 << 10,), float(index))}


class _RefusingRuntime(_RecordingRuntime):
    """The CUDA runtime, refusing to register any buffer."""

    def cudaHostRegister(self, address: int, size: int, flags: int) -> int:
        # cudaErrorInvalidValue
        return 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
@pytest.mark.parametrize("cuda_refuses", [False, True], ids=["cuda-pins", "cuda-refuses"])
def test_tensors_that_miss_the_pinned_buffers_arrive_pinned(monkeypatch, cuda_refuses):
    monkeypatch.setattr(
        datamodule_base, "SharedTensorPool", functools.partial(SharedTensorPool, max_slot_bytes=1 << 20)
    )
    if cuda_refuses:
        runtime = _RefusingRuntime()
        monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: runtime)
    collate = _SharedBufferCollate(lambda items: items[0])
    loader = ForkSafeDataLoader(
        _OversizeDataset(), num_workers=2, pin_memory=True, persistent_workers=True, collate_fn=collate
    )

    arrived = []
    # The second epoch reuses the first epoch's iterator, made while the pool still meant to pin its buffers.
    for _ in range(2):
        for item in loader:
            image, points = item["image"], item["points"]
            in_a_buffer = _in_a_buffer(collate.pool, image)
            arrived.append((float(image[0]), image.is_pinned(), in_a_buffer, float(points[-1]), points.is_pinned()))

    assert collate.pool.pins_slots != cuda_refuses and collate.pool.stats().oversize_tensors == 8
    assert arrived == [
        (float(index), True, not cuda_refuses, float(index), True) for _ in range(2) for index in range(4)
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_loader_keeps_the_pin_memory_thread_when_buffers_cannot_be_pinned(monkeypatch):
    monkeypatch.setattr(shared_tensor_pool, "_cuda_runtime", lambda: None)
    loader = _frame_loader(num_workers=2, image=_LARGE_IMAGE)
    before = _pin_memory_threads()

    samples = _samples(loader)

    assert not loader.collate_fn.pool.pins_slots
    assert len(_pin_memory_threads() - before) == 1
    assert [_frame_of(sample) for sample in samples] == list(range(_FRAMES))
    assert all(sample.data.camera.labels.rgb.is_pinned() for sample in samples)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
@pytest.mark.parametrize(
    "config", [{"mock_dataloader": True}, {"prefetch": SimpleNamespace(enabled=True, queue_size=2)}]
)
def test_loaders_that_keep_or_upload_items_themselves_get_copies(config):
    loader = _frame_loader(num_workers=2, image=_LARGE_IMAGE, **config)
    iterator = iter(loader)

    first = next(iterator)

    assert not loader.collate_fn.pool.pins_slots
    assert _frame_of(first) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_loader_with_one_outstanding_result_per_worker_gets_copies():
    loader = ForkSafeDataLoader(
        _FrameDataset(*_LARGE_IMAGE),
        num_workers=2,
        prefetch_factor=1,
        persistent_workers=True,
        pin_memory=True,
        collate_fn=_SharedBufferCollate(lambda items: items[0]),
    )

    samples = _samples(loader)

    assert not loader.collate_fn.pool.pins_slots
    assert [_frame_of(sample) for sample in samples] == list(range(_FRAMES))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need pinned memory")
def test_abandoned_loader_shuts_down_without_waiting_out_a_worker_that_waits_for_a_buffer():
    loader = _frame_loader(num_workers=2, image=_LARGE_IMAGE)
    iterator = iter(loader)
    first = _frame_of(next(iterator))
    pool = loader.collate_fn.pool
    deadline = time.monotonic() + 60
    # One worker is left waiting: the lent sample and the three queued ones take every buffer.
    while pool.stats().packed < pool.num_slots and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pool.stats().packed == pool.num_slots and pool.stats().free_slots == 0
    time.sleep(3 * shared_tensor_pool._RECHECK_SECONDS)

    started = time.monotonic()
    del iterator, loader
    gc.collect()
    elapsed = time.monotonic() - started

    assert first == 0 and pool.closed
    # Well below the five seconds the iterator would wait for a worker that never answers.
    assert elapsed < 2.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need the pin-memory thread")
def test_abandoned_epoch_returns_every_shared_buffer():
    loader = _frame_loader(num_workers=2)
    iterator = iter(loader)
    next(iterator)

    assert [_frame_of(sample) for sample in _samples(loader)] == list(range(_FRAMES))
    assert loader.collate_fn.pool.stats().free_slots == loader.collate_fn.pool.num_slots


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need the pin-memory thread")
def test_mock_loader_sample_survives_later_batches():
    loader = _frame_loader(num_workers=2, mock_dataloader=True)
    iterator = iter(loader)
    first = next(iterator)
    pool = loader.collate_fn.pool
    deadline = time.monotonic() + 60
    # torch asks for four items up front and a fifth as the first arrives: only a returned slot can carry it.
    while (stats := pool.stats()).packed + stats.no_slot < 5 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert stats.packed == 5 and stats.no_slot == 0
    assert next(iterator) is first
    assert _frame_of(first) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA prefetch")
def test_prefetched_samples_arrive_intact_through_shared_buffers():
    loader = _frame_loader(num_workers=2, prefetch=SimpleNamespace(enabled=True, queue_size=2))

    samples = _samples(loader)

    assert [_frame_of(sample) for sample in samples] == list(range(_FRAMES))
    assert samples[0].data.camera.labels.rgb.is_cuda
    assert loader.collate_fn.pool.stats().packed == _FRAMES
    pool = loader.collate_fn.pool
    assert loader.prefetcher is None

    iterator = iter(loader)
    try:
        assert [_frame_of(next(iterator)) for _ in range(len(loader))] == list(range(_FRAMES))
    finally:
        iterator.close()
    assert loader.collate_fn.pool is pool
    assert pool.stats().packed == 2 * _FRAMES
    loader.shutdown()
    assert pool.closed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA prefetch")
def test_closing_prefetch_iterator_releases_workers_when_queue_is_full():
    loader = _frame_loader(num_workers=2, prefetch=SimpleNamespace(enabled=True, queue_size=1))
    iterator = iter(loader)
    try:
        assert _frame_of(next(iterator)) == 0
        pool = loader.collate_fn.pool
        prefetcher = loader.prefetcher
        deadline = time.monotonic() + 10
        while prefetcher.queue.qsize() < loader.queue_size and time.monotonic() < deadline:
            time.sleep(0.01)
        assert prefetcher.queue.qsize() == loader.queue_size
    finally:
        iterator.close()

    prefetcher.prefetch_thread.join(timeout=10)
    assert not prefetcher.prefetch_thread.is_alive()
    assert loader.prefetcher is None
    assert pool.closed
    assert [_frame_of(sample) for sample in _samples(loader)] == list(range(_FRAMES))
    assert loader.collate_fn.pool is not pool
    loader.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need the pin-memory thread")
@pytest.mark.parametrize("prefetch", [False, True])
def test_training_loader_propagates_shared_memory_exhaustion(monkeypatch, prefetch):
    def no_space(*_args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "posix_fallocate", no_space)
    loader = _frame_loader(num_workers=1, prefetch=SimpleNamespace(enabled=prefetch, queue_size=2))

    with pytest.raises(SharedTensorPoolExhausted, match=r"/dev/shm.*reduce loader prefetch"):
        next(iter(loader))

    pool = loader.collate_fn.pool
    if prefetch:
        assert pool is None
    else:
        assert pool.stats().free_slots == pool.num_slots
        assert pool.stats().packed == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared batch buffers need the pin-memory thread")
def test_shared_buffers_close_with_the_loader_workers():
    loader = _frame_loader(num_workers=2)
    assert len(_samples(loader)) == _FRAMES
    pool = loader.collate_fn.pool

    del loader
    gc.collect()

    assert pool.closed


def _make_the_pool_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*_args, **_kwargs):
        raise SharedTensorPoolUnavailable("no room")

    monkeypatch.setattr(datamodule_base, "SharedTensorPool", unavailable)


def _remove_the_pin_memory_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)


def _change_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    pass


@pytest.mark.parametrize(
    ("num_workers", "prepare"),
    [
        pytest.param(
            2,
            _make_the_pool_unavailable,
            id="pool-unavailable",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="pool setup needs the pin-memory thread"),
        ),
        pytest.param(0, _change_nothing, id="no-workers"),
        pytest.param(2, _remove_the_pin_memory_thread, id="no-pin-memory-thread"),
    ],
)
def test_training_samples_arrive_without_shared_buffers(monkeypatch, num_workers, prepare):
    prepare(monkeypatch)
    loader = _frame_loader(num_workers=num_workers)

    assert [_frame_of(sample) for sample in _samples(loader)] == list(range(_FRAMES))
    assert isinstance(loader.collate_fn, _SharedBufferCollate) and loader.collate_fn.pool is None


def test_shared_buffers_stay_off_when_workers_do_not_fork(monkeypatch, caplog):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    loader = ForkSafeDataLoader(
        _FrameDataset(),
        num_workers=2,
        pin_memory=True,
        collate_fn=_SharedBufferCollate(list),
        multiprocessing_context="spawn",
    )

    with caplog.at_level(logging.INFO, logger=datamodule_base.__name__):
        assert loader._open_shared_tensor_pool() is None

    assert loader.collate_fn.pool is None
    assert "Shared batch buffers off: workers start with spawn, not fork" in caplog.messages


def test_shared_buffer_collate_is_pickled_without_its_pool():
    collate = _SharedBufferCollate(list)
    pool = collate.pool = SharedTensorPool(1, num_writers=1, pin_memory=False, max_slot_bytes=1 << 20)
    try:
        restored = pickle.loads(pickle.dumps(collate))
    finally:
        pool.close()

    assert restored.collate_fn is list and restored.pool is None
