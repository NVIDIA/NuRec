# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared process-spawn harness for aux-gen loader payload tests."""

import multiprocessing
import threading

from multiprocessing.connection import Connection

import numpy as np
import torch

from apps.av.aux_gen.device_frame import DeviceFrameContext, DeviceFramePipeline, DeviceFrameProcessorMetadata
from apps.av.aux_gen.device_frame_service import (
    DeviceFrameSharedBuffers,
    DeviceFrameStopSignal,
    SharedDeviceFrameClient,
    run_device_frame_service_process,
)
from apps.av.aux_gen.ncore_aux_data import (
    LoaderWorkerPayload,
    _close_queues_without_joining,
    _open_worker_sequence,
    _stop_processes_if_alive,
    _wait_for_segmentation_services,
)


SPAWN_TEST_TIMEOUT_SECONDS = 60.0
_CLEANUP_GRACE_SECONDS = 5.0


def _open_payload_worker(payload: LoaderWorkerPayload, sender: Connection) -> None:
    backend, loader = _open_worker_sequence(payload)
    sender.send((backend.name, str(loader.sequence_id)))
    sender.close()


def open_payload_in_spawned_process(payload: LoaderWorkerPayload) -> tuple[str, str]:
    """Reopen a payload in a fresh interpreter and return its identity."""

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_open_payload_worker, args=(payload, sender))
    process.start()
    sender.close()
    process.join(timeout=SPAWN_TEST_TIMEOUT_SECONDS)
    if process.is_alive():
        process.terminate()
        process.join()
        raise AssertionError("Timed out while reopening an NCore dataset in a spawned worker")
    if process.exitcode != 0:
        raise AssertionError(f"Spawned worker exited with code {process.exitcode}")
    if not receiver.poll():
        raise AssertionError("Spawned worker exited without returning a loader result")
    return receiver.recv()


class _ConditionProcessor:
    name = "conditions"

    def metadata(self):
        return DeviceFrameProcessorMetadata(storage={}, backend={})

    def output_specs(self, resolution):
        return ()

    def process_device(self, image_bgr_nchw, *, outputs, processor_inputs, stream, frame):
        return {"features": image_bgr_nchw[0, :, 0, 0].double()[None] + processor_inputs["prompt"]}

    def __call__(self, resolution):
        width, height = resolution
        return DeviceFramePipeline(input_spec=((1, 3, height, width), torch.uint8), processors={self.name: self})


def check_frame_conditions_in_spawned_service() -> None:
    """Exercise snapshots and variable results through a real spawned CUDA service."""
    if not torch.cuda.is_available():
        return
    context = multiprocessing.get_context("spawn")
    slots, requests, results, readiness = (context.Queue(maxsize=1) for _ in range(4))
    buffers = DeviceFrameSharedBuffers.create((4, 3), ())
    stop = DeviceFrameStopSignal.create(context)
    client = SharedDeviceFrameClient(
        worker_id=0, slot_queue=slots, request_queue=requests, result_queue=results, stop_event=stop
    )
    process = context.Process(
        target=run_device_frame_service_process,
        kwargs=dict(
            service_id=0,
            device_id=0,
            initial_resolution=(4, 3),
            request_queue=requests,
            result_queues=[results],
            ready_queue=readiness,
            stop_event=stop,
            pipeline_factory=_ConditionProcessor(),
            max_staging_slots=1,
            allowed_resolutions=frozenset({(4, 3)}),
        ),
    )
    watchdog = threading.Timer(SPAWN_TEST_TIMEOUT_SECONDS, stop.set)
    try:
        process.start()
        watchdog.start()
        _wait_for_segmentation_services(
            {0: process},
            readiness,
            sam2_enabled=False,
            mask2former_enabled=False,
            auxiliary_processor_name="conditions",
            timeout_s=SPAWN_TEST_TIMEOUT_SECONDS,
        )
        slots.put(buffers.slot)
        previous = None
        for index, values in enumerate(([2.0, 4.0], [9.0])):
            prompt = np.array(values, dtype=np.float64)[:, None]
            pending = None
            while pending is None:
                pending = client.submit(
                    index,
                    np.full((3, 4, 3), [1, 2, 3], np.uint8),
                    frozenset({"conditions"}),
                    frame=DeviceFrameContext(0, index, "camera", index, ()),
                    request_inputs={"prompt": prompt},
                )
                if pending is None:
                    client.wait_for_capacity()
            prompt.fill(-99)  # Queue feeders must see the client's snapshot.
            output = client.resolve(pending).outputs["features"]
            np.testing.assert_array_equal(output, np.array(values)[:, None] + [3, 2, 1])
            if previous is not None:
                np.testing.assert_array_equal(previous, np.array([[5, 4, 3], [7, 6, 5]]))
            previous = output
    finally:
        watchdog.cancel()
        if watchdog.ident is not None:
            watchdog.join(timeout=_CLEANUP_GRACE_SECONDS)
        stop.set()
        _stop_processes_if_alive([process], timeout_s=_CLEANUP_GRACE_SECONDS)
        client.close()
        buffers.close()
        stop.close()
        _close_queues_without_joining((slots, requests, results, readiness))
    assert process.exitcode == 0
