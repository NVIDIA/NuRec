# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import multiprocessing

from typing import Any
from unittest.mock import patch

import torch

from nurec.grpc import multiproc_serve
from nurec.grpc.cache_keys import BackendCacheKey, SceneCacheKey
from nurec.grpc.model_owner import send_worker_stop


class _TensorBackend:
    def __init__(self, scene_id: str, tensor: torch.Tensor) -> None:
        self.scene_id = scene_id
        self.backend_cache_key = BackendCacheKey(SceneCacheKey(scene_id=scene_id), "0" * 64)
        self.source_artifact = None
        self.cache_key: str | None = None
        self.tensor = tensor


def _build_backend(
    scene_id: str, _artifact_path: str, ipc_tensors: dict[str, torch.Tensor], _edit_journal: tuple[bytes, ...]
) -> _TensorBackend:
    return _TensorBackend(scene_id, ipc_tensors["weights"])


def _worker_with_tensor_backend(port_q: Any, lifecycle_rx: Any, scene_q: Any, scene_ack_q: Any) -> None:
    # Do not rely on automatic GC happening to collect the stopped worker's service and cache.
    gc.disable()
    config = multiproc_serve.WorkerSpawnConfig(renderer_name="default", enable_editing_actors=False)
    with patch.object(multiproc_serve, "_scene_backend_builder", return_value=_build_backend):
        multiproc_serve._worker(0, None, None, config, None, None, port_q, lifecycle_rx, scene_q, scene_ack_q)


def main() -> None:
    if not torch.cuda.is_available():
        print("SKIP: worker IPC shutdown requires a CUDA GPU")
        return

    ctx = multiprocessing.get_context("spawn")
    port_q, scene_q, scene_ack_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    lifecycle_rx, lifecycle_tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker_with_tensor_backend, args=(port_q, lifecycle_rx, scene_q, scene_ack_q))
    proc.start()
    lifecycle_rx.close()
    try:
        ready = port_q.get(timeout=120.0)
        assert ready[0] == "ready", ready
        baseline = torch.cuda.memory_allocated()
        tensor = torch.empty(1024, device="cuda")
        scene_q.put((multiproc_serve._SCENE_ATTACH, 1, "scene", "/unused", {"weights": tensor}, ()))
        ack = scene_ack_q.get(timeout=30.0)
        assert ack == (1, "ok", multiproc_serve._SCENE_ATTACH), ack

        scene_q.put((multiproc_serve._SCENE_STOP,))
        send_worker_stop(lifecycle_tx)
        proc.join(timeout=30.0)
        assert proc.exitcode == 0, f"worker exit code: {proc.exitcode}"

        del tensor
        torch.cuda.ipc_collect()
        allocated = torch.cuda.memory_allocated()
        assert allocated == baseline, f"CUDA allocation after worker STOP: {allocated} bytes, baseline: {baseline}"
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5.0)
        lifecycle_tx.close()
        for q in (port_q, scene_q, scene_ack_q):
            q.close()


if __name__ == "__main__":
    main()
