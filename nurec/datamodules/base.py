# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import gc
import logging
import queue
import threading
import weakref

from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, TypeVar

import torch

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler, get_worker_info
from torch.utils.data._utils.pin_memory import pin_memory as pin_tensors

from nurec.config.datamodule import SODatamoduleConfig
from nurec.config.nurec import NuRecConfig
from nurec.datamodules.registry import register as register_datamodule
from nurec.datasets import make as make_dataset
from nurec.datasets.base import BaseDataSource
from nurec.utils.batch import (
    DataAndRenderingBatch,
    DataBatch,
    FullImageCropCache,
    batch_collate_fn,
    move_batch_to_device,
)
from nurec.utils.misc import compute_process_local_rng_seed, distributed_all_gather_nested, unpack_optional
from nurec.utils.shared_tensor_pool import (
    MAX_SLOTS,
    SharedTensorPool,
    SharedTensorPoolExhausted,
    SharedTensorPoolUnavailable,
    lend_in_turn,
)
from nurec.utils.trainer import adjust_num_workers_for_world_size


if TYPE_CHECKING:
    from torch.utils.data.dataloader import _BaseDataLoaderIter


logger = logging.getLogger(__name__)

_T_co = TypeVar("_T_co", covariant=True)

# Gradient accumulation yields a list of independent samples per training step.
TrainBatch = DataAndRenderingBatch | list[DataAndRenderingBatch]


class _SharedBufferCollate:
    """Collate a loader item, then move its tensors into the shared tensor pool of the worker that built it."""

    def __init__(self, collate_fn: Callable[..., Any]) -> None:
        self.collate_fn = collate_fn
        self.pool: SharedTensorPool | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        item = self.collate_fn(*args, **kwargs)
        worker = get_worker_info()
        if self.pool is None or worker is None:
            return item
        return self.pool.pack(item, writer=worker.id)

    def __getstate__(self) -> dict[str, Any]:
        # The pool reaches workers by fork only.
        return {"collate_fn": self.collate_fn, "pool": None}


def _stop_writers_waiting_at_shutdown(iterator: _BaseDataLoaderIter, pool: SharedTensorPool) -> None:
    """Make the pool's writers stop waiting for a slot when the iterator shuts its workers down.

    A worker waiting for a slot does not see the shutdown request; the iterator would wait out its join
    timeout and terminate that worker.
    """
    base = type(iterator)
    if not hasattr(base, "_shutdown_workers"):
        return

    class _Iterator(base):  # type: ignore[misc, valid-type]
        def _shutdown_workers(self) -> None:
            pool.shut_down()
            super()._shutdown_workers()

    iterator.__class__ = _Iterator


def _close_shared_tensor_pool(collate: _SharedBufferCollate, pool: SharedTensorPool) -> None:
    pool.report()
    logger.info("Shared batch buffers closed: %s", pool.stats())
    pool.close()
    if collate.pool is pool:
        collate.pool = None


class ForkSafeDataLoader(DataLoader):
    """DataLoader that prepares its process before forking workers.

    - Releases the OpenMP thread pool.
    - Freezes tracked objects so workers cannot collect inherited CUDA tensors.
    - Opens a shared tensor pool for the workers when the collate asks for one.

    When the pool's buffers can be pinned, the large tensors of an item view its buffer. They hold the
    item's values until the next item is requested or the loader is iterated again; upload them before
    that, from the thread that iterates, to the CUDA device and on the stream that are current there.
    """

    _OMP_PAUSE_SOFT = 1
    # Whether items may view pinned pool buffers. Not for loaders that keep an item or upload it elsewhere.
    _lends_pinned_buffers = True
    # Pool of the iterator this loader made last.
    _shared_tensor_pool: SharedTensorPool | None = None
    # Whether the iterator this loader made last runs without torch's pin-memory thread.
    _pins_on_hand_out = False

    @staticmethod
    def _release_openmp_pool() -> None:
        """Tear down the calling thread's libgomp thread pool so that forked children do not inherit it.

        A forked worker that inherits a warm libgomp pool can wait forever for threads that do not exist in
        the child, which on DGX Spark happens in torch's BLAS (NVPL) even with a single torch thread.
        The pool is recreated on the next parallel region in this process.
        """
        try:
            ctypes.CDLL("libgomp.so.1").omp_pause_resource_all(ForkSafeDataLoader._OMP_PAUSE_SOFT)
        except (OSError, AttributeError):
            pass  # libgomp is not loaded in this process

    def _open_shared_tensor_pool(self) -> SharedTensorPool | None:
        """Attach a new shared tensor pool to the collate for the workers about to be forked.

        Returns:
            The pool, or ``None`` when the collate takes none or a precondition fails.
        """
        collate = self.collate_fn
        if not isinstance(collate, _SharedBufferCollate):
            return None
        collate.pool = None

        start_method = (self.multiprocessing_context or torch.multiprocessing).get_start_method()
        if not (self.pin_memory and torch.accelerator.is_available()):
            # Unpacking either reads from pinned slots or copies each tensor in the thread that otherwise pins it.
            reason = "no pinned memory"
        elif start_method != "fork":
            reason = f"workers start with {start_method}, not fork"
        else:
            try:
                # torch never has more results outstanding than this.
                prefetch_factor = unpack_optional(self.prefetch_factor)
                slots = min(self.num_workers * prefetch_factor, MAX_SLOTS)
                # With a slot per outstanding result and two results per worker, the result torch waits for
                # always finds a slot free while one buffer is lent: a later result of the same worker
                # cannot be ahead of it.
                pin_slots = (
                    self._lends_pinned_buffers and prefetch_factor >= 2 and slots == self.num_workers * prefetch_factor
                )
                collate.pool = SharedTensorPool(
                    slots, num_writers=self.num_workers, pin_memory=True, pin_slots=pin_slots
                )
            except SharedTensorPoolUnavailable as error:
                reason = str(error)
            else:
                logger.info(
                    "Shared batch buffers: %d slots of up to %d MiB each",
                    collate.pool.num_slots,
                    collate.pool.slot_bytes >> 20,
                )
                if collate.pool.pins_slots:
                    logger.info("Shared batch buffers: no pin-memory thread; slots are pinned as they are first read")
                return collate.pool
        logger.info("Shared batch buffers off: %s", reason)
        return None

    def _get_iterator(self) -> _BaseDataLoaderIter:
        if self.num_workers == 0:
            return super()._get_iterator()
        self._shared_tensor_pool = None
        self._pins_on_hand_out = False
        pool = self._open_shared_tensor_pool()
        collate = self.collate_fn
        pin_memory = self.pin_memory
        pins_on_hand_out = pool is not None and pool.pins_slots
        # A forked worker's GC must not free inherited CUDA tensors: freeing one used on another stream calls CUDA.
        gc.freeze()
        try:
            self._release_openmp_pool()
            if pins_on_hand_out:
                # Items are pinned as they are handed out, their large tensors in place in their slots: torch's
                # pin-memory thread has nothing left to do.
                self.pin_memory = False
            iterator = super()._get_iterator()
        except BaseException:
            if pool is not None:
                pool.close()
                if isinstance(collate, _SharedBufferCollate) and collate.pool is pool:
                    collate.pool = None
            raise
        finally:
            gc.unfreeze()
            self.pin_memory = pin_memory
        self._shared_tensor_pool = pool
        self._pins_on_hand_out = pins_on_hand_out
        if pool is not None and isinstance(collate, _SharedBufferCollate):
            if pool.pins_slots:
                _stop_writers_waiting_at_shutdown(iterator, pool)
            # Order of this callback against the iterator stopping its workers and pin-memory thread:
            # - last reference dropped: they stop first;
            # - freed by the cycle collector: this runs first.
            weakref.finalize(iterator, _close_shared_tensor_pool, collate, pool).atexit = False
        return iterator

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        if self.persistent_workers and self._shared_tensor_pool is not None:
            # torch restarts the workers it keeps and waits for them, and they may be waiting for these buffers.
            self._shared_tensor_pool.retire_loans()
        iterator = super().__iter__()
        pool = self._shared_tensor_pool
        # Kept after the pool stops pinning its slots: persistent workers reuse the iterator, still without
        # torch's pin-memory thread.
        if pool is not None and self._pins_on_hand_out:
            # Tensors that missed a slot arrive pageable; pinning leaves those already pinned as they are.
            return map(pin_tensors, lend_in_turn(iterator, pool))
        return iterator


class MockDataLoader(ForkSafeDataLoader):
    """
    MockDataLoader is a mock dataloader that runs data fetching and processing only ones.
    The fetched batch is then repeated in a loop.
    This allows to observe the performance of training without the impact of actual data loading.
    """

    # The one item is handed out again and again.
    _lends_pinned_buffers = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.data = None

    def __iter__(self):
        while True:
            if self.data is None:
                self.data = next(super().__iter__())
            yield self.data


class BaseDataModule(LightningDataModule):
    def __init__(self) -> None:
        super().__init__()
        self.crop_cache = FullImageCropCache()

    def update_epoch(self, epoch: int, system, **kwargs) -> None: ...


class PrefetchDataLoader(ForkSafeDataLoader):
    """DataLoader with GPU prefetching capabilities that runs in a separate thread.

    This prefetcher continuously loads batches in a background thread and transfers them to the GPU
    using a dedicated CUDA stream, allowing computation and data loading to overlap.
    """

    # The prefetch thread uploads on its own stream and keeps several items.
    _lends_pinned_buffers = False

    def __init__(
        self,
        dataset: Dataset[_T_co],
        device: str = "cuda",
        queue_size: int = 2,
        pin_memory: bool = True,
        crop_cache: FullImageCropCache | None = None,
        **kwargs,
    ) -> None:
        """Initialize the PrefetchDataLoader.

        Args:
            dataset: The dataset to load data from
            device: The device to prefetch data to (default: "cuda")
            queue_size: Size of the prefetch queue (default: 2)
            pin_memory: Whether to use pinned memory (default: True, required for prefetching)
            crop_cache: Full-image geometry shared with the training thread
            **kwargs: Additional arguments to pass to DataLoader
        """
        assert pin_memory, "PrefetchDataLoader requires pin_memory=True for optimal performance"

        # Initialize parent DataLoader class
        super().__init__(dataset, pin_memory=pin_memory, **kwargs)

        self.device = device
        self.queue_size = queue_size
        self.crop_cache = crop_cache
        self.prefetcher: Optional[ThreadedPrefetcher] = None

    def reset(self) -> None:
        """Reset the prefetcher to prepare for a new iteration."""
        self.shutdown()

    def __iter__(self) -> Iterator[TrainBatch]:  # type: ignore[override]
        """Create and start a prefetcher and yield batches from it."""
        if self.prefetcher is not None:
            raise RuntimeError("Close the active GPU prefetch iterator before starting another epoch.")

        num_batches = None
        if self.persistent_workers and not isinstance(self.dataset, IterableDataset):
            try:
                num_batches = len(self)
            except TypeError:
                pass  # A custom sampler can leave its length unspecified.
        prefetcher = ThreadedPrefetcher(super().__iter__(), self.device, self.queue_size, crop_cache=self.crop_cache)
        self.prefetcher = prefetcher
        completed = False
        yielded = 0
        try:
            prefetcher.start()
            while True:
                try:
                    batch = prefetcher.next()
                except StopIteration:
                    completed = True
                    break
                yielded += 1
                # Length-based consumers can stop after the last batch without reading the terminal signal.
                completed = yielded == num_batches
                yield batch
        finally:
            prefetcher.shutdown()
            if self.prefetcher is prefetcher:
                self.prefetcher = None
                if not completed or prefetcher.prefetch_thread.is_alive():
                    # An abandoned epoch cannot reuse an iterator the producer may still be reading.
                    self._iterator = None

    def shutdown(self) -> None:
        """Stop prefetch and release this loader's persistent workers."""
        if self.prefetcher is not None:
            self.prefetcher.shutdown()
            self.prefetcher = None
        self._iterator = None


class ThreadedPrefetcher:
    """Threaded data prefetcher for overlapping data loading and GPU computation.

    Architecture:
    This background thread runs in the main process to enable parallel operations:
    DataLoader workers → Prefetcher thread → Main training thread

    Workflow:
    1. DataLoader worker processes load and return data to main process (CPU)
    2. Prefetcher thread transfers CPU data to GPU using dedicated CUDA stream
    3. GPU data is queued with CUDA event marking transfer completion
    4. Main thread retrieves data and waits on CUDA event before use

    Benefits:
    Enables three concurrent operations for maximum throughput:
    • Data loading (worker processes)
    • CPU→GPU transfer (prefetcher thread)
    • Model computation (main thread)

    Note: CUDA events ensure proper synchronization between streams.
    """

    def __init__(
        self,
        data_iterator: Iterator,
        device: str = "cuda",
        queue_size: int = 2,
        crop_cache: FullImageCropCache | None = None,
    ) -> None:
        """Initialize the ThreadedPrefetcher.

        Args:
            data_iterator: The data iterator to prefetch from
            device: The device to prefetch data to (default: "cuda")
            queue_size: Size of the prefetch queue (default: 2)
            crop_cache: Full-image geometry shared with the training thread
        """
        self.crop_cache = crop_cache if crop_cache is not None else FullImageCropCache()
        self.stream = torch.cuda.Stream(device=device)
        self.queue_size = queue_size
        # Reserve one queue entry for the terminal signal even when all batch entries are occupied.
        self.queue: queue.Queue[tuple[TrainBatch | SharedTensorPoolExhausted | None, torch.cuda.Event | None]] = (
            queue.Queue(maxsize=queue_size + 1 if queue_size > 0 else 0)
        )
        self.stop_event = threading.Event()
        self.not_full_event = threading.Event()
        self.not_full_event.set()  # Initially not full
        self.prefetch_thread = threading.Thread(
            target=self._prefetch_loop, args=(data_iterator,), daemon=True, name="PrefetchThread"
        )

    def start(self) -> None:
        """Start the prefetcher thread."""
        self.prefetch_thread.start()

    def shutdown(self) -> None:
        """Shutdown the prefetcher thread gracefully and clean up resources."""
        self.stop_event.set()
        self.not_full_event.set()  # Wake up the thread if it's waiting
        if self.prefetch_thread and self.prefetch_thread.is_alive():
            self.prefetch_thread.join(timeout=0.1)

    def _batch_queue_full(self) -> bool:
        return 0 < self.queue_size <= self.queue.qsize()

    def _prefetch_loop(self, data_iterator: Iterator[TrainBatch]) -> None:
        """Main prefetch loop that runs in a background thread."""
        logger = logging.getLogger(__name__)
        terminal_error = None
        try:
            while not self.stop_event.is_set():
                # If queue is full, wait for not_full_event instead of polling
                if self._batch_queue_full():
                    self.not_full_event.wait(timeout=0.1)
                    continue

                # Try to get next batch
                batch: TrainBatch
                try:
                    batch = next(data_iterator)
                except StopIteration:
                    break

                # Transfer batch to GPU using dedicated CUDA stream
                with torch.cuda.stream(self.stream):
                    batch = move_batch_to_device(batch, self.stream.device, self.crop_cache)
                    # Record a CUDA event to mark when the data transfer is complete
                    # This event will be used by the main thread to wait for the transfer to finish
                    cuda_event: torch.cuda.Event = self.stream.record_event()

                # Put batch and associated event into queue
                self.queue.put((batch, cuda_event))

                # If queue is now full, clear the not_full_event
                if self._batch_queue_full():
                    self.not_full_event.clear()
        except SharedTensorPoolExhausted as error:
            terminal_error = error.with_traceback(None)
        except Exception as e:
            logger.error(f"Error in prefetch thread: {e}")
        finally:
            self.queue.put_nowait((terminal_error, None))

    def next(self) -> TrainBatch:
        """
        Get the next batch, with proper CUDA stream synchronization.

        Returns:
            The next batch.

        Raises:
            StopIteration: If no more batches are available.
            SharedTensorPoolExhausted: If a worker ran out of shared memory.
        """
        # Get batch and event from queue
        batch, cuda_event = self.queue.get()

        if isinstance(batch, SharedTensorPoolExhausted):
            raise batch
        if batch is None:
            raise StopIteration()

        # Wait for the CUDA event to ensure data transfer is complete
        if cuda_event is not None:
            torch.cuda.current_stream().wait_event(cuda_event)

        # IMPORTANT: Record this tensor in the current stream before notifying the prefetch thread
        # When a tensor is created in one CUDA stream and then used in another stream,
        # PyTorch needs to know this to avoid premature memory deallocation.
        # Without record_stream(), PyTorch might think the tensor is no longer needed in the
        # original stream after the operation completes, and could reclaim the memory too early.
        # This prevents potential race conditions where the prefetch thread starts loading a new
        # batch (after we set not_full_event) and deallocates our current batch before we've
        # registered it with the current stream.
        self._record_stream(batch, torch.cuda.current_stream())

        # Now that we've registered the tensors with the current stream, it's safe to
        # notify the prefetch thread that the queue has space for a new batch
        if not self.not_full_event.is_set():
            self.not_full_event.set()

        return batch

    def _record_stream(self, obj: Any, stream: torch.cuda.Stream) -> None:
        """Record stream for all tensors to prevent memory issues."""
        if isinstance(obj, torch.Tensor):
            obj.record_stream(stream)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                if isinstance(item, torch.Tensor):
                    item.record_stream(stream)
                elif isinstance(item, (list, tuple, dict)) or hasattr(item, "__dict__"):
                    self._record_stream(item, stream)
        elif isinstance(obj, dict):
            for value in obj.values():
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)
                elif isinstance(value, (list, tuple, dict)) or hasattr(value, "__dict__"):
                    self._record_stream(value, stream)
        elif hasattr(obj, "__dict__"):
            for value in vars(obj).values():
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)
                elif isinstance(value, (list, tuple, dict)) or hasattr(value, "__dict__"):
                    self._record_stream(value, stream)


@register_datamodule("so")
class SODataModule(BaseDataModule):
    config: SODatamoduleConfig

    _TRAIN_LOADER_GENERATOR_STATES_KEY = "train_loader_generator_states"
    _TRAIN_LOADER_GENERATOR_RANK_COUNT_KEY = "train_loader_generator_rank_count"

    @staticmethod
    def __batch_collate_fn(*args, **kwargs) -> DataBatch | DataAndRenderingBatch:
        """Intermediate function wrapping the collate_fn passed to the dataloader."""
        return batch_collate_fn(*args, **kwargs)

    def __init__(self, nurec_config: NuRecConfig) -> None:
        super().__init__()
        self.nurec_config = nurec_config
        assert isinstance(nurec_config.datamodule, SODatamoduleConfig)
        self.config = nurec_config.datamodule.model_copy()
        self._train_loader_generator: torch.Generator | None = None
        self.config.train_num_workers = adjust_num_workers_for_world_size(
            nurec_config.trainer,
            self.config.train_num_workers,
        )
        self.config.val_num_workers = adjust_num_workers_for_world_size(
            nurec_config.trainer,
            self.config.val_num_workers,
        )
        self.config.test_num_workers = adjust_num_workers_for_world_size(
            nurec_config.trainer,
            self.config.test_num_workers,
        )

        logger.info(
            "SODataModule: train_num_workers=%d val_num_workers=%d test_num_workers=%d",
            self.config.train_num_workers,
            self.config.val_num_workers,
            self.config.test_num_workers,
        )

        self.max_train_num_rays: int | None = None

        is_training = "train" in self.nurec_config.mode
        distributed = (
            self.nurec_config.trainer.world_size > 1
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        if is_training:
            self.train_dataset = make_dataset(
                self.nurec_config.dataset.name, self.nurec_config, split="train", share_cuboid_tracks=distributed
            )

        if "val" in self.nurec_config.mode or "test" in self.nurec_config.mode:
            # Train and validation use the same NCore datasource. Only the first split broadcasts it.
            self.val_dataset = make_dataset(
                self.nurec_config.dataset.name,
                self.nurec_config,
                split="val",
                share_cuboid_tracks=distributed and not is_training,
            )

    def get_datasource(self) -> BaseDataSource:
        if "train" in self.nurec_config.mode:
            return self.train_dataset.get_datasource()
        return self.val_dataset.get_datasource()

    def state_dict(self) -> dict[str, Any]:
        """Return rank-indexed training-loader generator states for checkpointing."""
        local_state = self._train_loader_generator.get_state() if self._train_loader_generator is not None else None
        # Lightning persists only rank 0's checkpoint, so gather every rank's independent DDP stream.
        states = distributed_all_gather_nested([local_state], only_on_rank_zero=False)
        return {
            self._TRAIN_LOADER_GENERATOR_STATES_KEY: states,
            self._TRAIN_LOADER_GENERATOR_RANK_COUNT_KEY: len(states),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore this rank's training-loader generator state when available."""
        states = state_dict.get(self._TRAIN_LOADER_GENERATOR_STATES_KEY)
        if states is None:
            return

        assert self.trainer is not None
        rank = self.trainer.global_rank
        if rank >= len(states):
            if rank < state_dict.get(self._TRAIN_LOADER_GENERATOR_RANK_COUNT_KEY, len(states)):
                raise ValueError(f"Checkpoint has no training-loader generator state for rank {rank}")
            return

        rank_state = states[rank]
        if rank_state is not None:
            self._train_loader_generator = torch.Generator(device="cpu")
            self._train_loader_generator.set_state(rank_state.cpu())

    def train_dataloader(self) -> DataLoader:
        """Returns a training dataloader with optional prefetching"""
        if self._train_loader_generator is None:
            # A private generator prevents worker seeding from consuming the process-global CPU RNG.
            self._train_loader_generator = torch.Generator(device="cpu")
            self._train_loader_generator.manual_seed(compute_process_local_rng_seed())

        # With accumulation, each loader item is a list of independent samples (see BaseSystem.training_step).
        accumulation_steps = self.nurec_config.trainer.gradient_accumulation_steps
        batch_size = self.config.train_batch_size * accumulation_steps
        collate_fn = _SharedBufferCollate(self.__batch_collate_fn if accumulation_steps == 1 else list)
        if self.config.prefetch.enabled:
            return PrefetchDataLoader(
                self.train_dataset,
                device="cuda",
                queue_size=self.config.prefetch.queue_size,
                crop_cache=self.crop_cache,
                num_workers=self.config.train_num_workers,
                persistent_workers=True if self.config.train_num_workers > 0 else False,
                batch_size=batch_size,
                pin_memory=True,
                collate_fn=collate_fn,
                generator=self._train_loader_generator,
            )
        else:
            DataLoaderClass = MockDataLoader if self.config.mock_dataloader else ForkSafeDataLoader
            return DataLoaderClass(
                self.train_dataset,
                num_workers=self.config.train_num_workers,
                persistent_workers=True if self.config.train_num_workers > 0 else False,
                batch_size=batch_size,
                pin_memory=True,
                collate_fn=collate_fn,
                generator=self._train_loader_generator,
            )

    def val_dataloader(self, dataloader_sampler: Sampler | None = None) -> DataLoader | None:
        """
        Returns a validation dataloader.
        Args:
            dataloader_sampler: Sampler to use for the dataloader. Note that this is not the same as the
        nurec.datasets.samplers!
        """
        if "val" in self.nurec_config.mode or "test" in self.nurec_config.mode:
            return ForkSafeDataLoader(
                self.val_dataset,
                num_workers=self.config.val_num_workers,
                persistent_workers=True if self.config.val_num_workers > 0 else False,
                batch_size=1,
                collate_fn=self.__batch_collate_fn,
                pin_memory=True,
                sampler=dataloader_sampler,
            )
        else:
            return None

    def test_dataloader(self, dataloader_sampler: Sampler | None = None) -> DataLoader | None:
        """
        Returns a test dataloader.
        Args:
            dataloader_sampler: Sampler to use for the dataloader. Note that this is not the same as the
        nurec.datasets.samplers!
        """
        if "test" in self.nurec_config.mode:
            return ForkSafeDataLoader(
                self.val_dataset,
                num_workers=self.config.test_num_workers,
                persistent_workers=True if self.config.test_num_workers > 0 else False,
                batch_size=1,
                collate_fn=self.__batch_collate_fn,
                pin_memory=True,
                sampler=dataloader_sampler,
            )
        else:
            return None

    def train_dataloader_sequential(self) -> DataLoader:
        """
        Returns a dataloader that sequentially goes over the potentially subsampled training set.
        Used for modules such as the uncertainty estimator that need to be fitted against training rays
        at the end of training.
        """

        return ForkSafeDataLoader(
            make_dataset(self.nurec_config.dataset.name, self.nurec_config, split="train-sequential"),
            num_workers=self.config.train_num_workers,
            persistent_workers=True if self.config.train_num_workers > 0 else False,
            batch_size=1,
            collate_fn=self.__batch_collate_fn,
            pin_memory=True,
        )

    def update_epoch(self, epoch: int, system, **kwargs) -> None:
        if "train" in self.nurec_config.mode:
            update_n_epochs = self.config.update_n_epochs
            assert update_n_epochs != 0 and (epoch + 1) % update_n_epochs == 0
            self.train_dataset.update_epoch(epoch, system, **kwargs)

    def get_max_train_num_rays(self) -> int:
        """Returns the number of rays per training batch"""
        assert "train" in self.nurec_config.mode, "can only be called if train mode is enabled"

        if self.max_train_num_rays is not None:
            return self.max_train_num_rays

        self.max_train_num_rays = self.config.train_batch_size * self.train_dataset.get_max_num_rays_per_train_sample()

        return self.max_train_num_rays
