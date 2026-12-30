# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the CUDA IPC transport's IpcManager.

Covers the server-side buffer pool lifecycle (allocate/select/release) and, since
cudaIpcOpenMemHandle can only be called from a *different* process than the one
that called cudaIpcGetMemHandle, a cross-process roundtrip that opens an exported
handle in a child process and verifies the pack-kernel output byte-for-byte —
the actual correctness risk this transport design calls out. Needs a GPU.
"""

import ctypes
import subprocess
import sys

import pytest
import torch

from nurec.libs.cuda_ipc_transport import IpcManager  # type: ignore[attr-defined]
from nurec.libs.cuda_ipc_transport.ipc_test_client import child_open_and_read, expected_runtime_version


_EXPECTED_RUNTIME = expected_runtime_version()


def _reference_chw_u8_bytes(src_hwc_f32: torch.Tensor) -> bytes:
    # .numpy() would be the obvious way to get raw bytes out, but numpy isn't a
    # dependency of this test's hermetic venv; read the CPU tensor's own contiguous
    # storage directly instead.
    chw_u8 = (src_hwc_f32 * 255.0).clamp(0, 255).to(torch.uint8).permute(2, 0, 1).reshape(-1).contiguous().cpu()
    return ctypes.string_at(chw_u8.data_ptr(), chw_u8.numel())


@pytest.mark.parametrize("native_first", [False, True])
def test_runtime_is_independent_of_import_order(native_first):
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    script = """
import ctypes
import importlib
import sys

native = "nurec.libs.cuda_ipc_transport._nre_cuda_ipc"
order = [native, "torch"] if sys.argv[1] == "True" else ["torch", native]
for name in order:
    importlib.import_module(name)
module = importlib.import_module(native)
manager = module.IpcManager(0)
assert manager.runtime_version == int(sys.argv[2]), manager.runtime_version
if manager.runtime_version == 12090:
    library = ctypes.CDLL(module.__file__)
    assert not hasattr(library, "cudaRuntimeGetVersion"), "private runtime symbols are exported"
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(native_first), str(_EXPECTED_RUNTIME)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr


def test_open_session_allocates_requested_buffers():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    mgr = IpcManager(0)
    assert mgr.runtime_version == _EXPECTED_RUNTIME
    width, height, buffer_count = 8, 6, 2
    session_id, handles, buffer_size, device_uuid, actual_w, actual_h = mgr.open_session(width, height, buffer_count)
    try:
        assert len(handles) == buffer_count
        assert all(len(h) == 64 for h in handles)  # sizeof(cudaIpcMemHandle_t)
        assert buffer_size == width * height * 3
        assert (actual_w, actual_h) == (width, height)
        assert len(device_uuid) == 16
    finally:
        assert mgr.close_session(session_id) is True


@pytest.mark.parametrize("event_ordered", [False, True])
@pytest.mark.parametrize("extra_axis", [None, 0, 1])
def test_batch_packing_and_reuse_on_nondefault_stream(event_ordered, extra_axis):
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    mgr = IpcManager(0)
    width, height = 5, 3
    session, handles, size, *_ = mgr.open_session(width, height, 2, event_ordered=event_ordered)
    events = mgr.ready_event_handles(session)
    assert len(events) == (2 if event_ordered else 0)
    stream = torch.cuda.Stream()
    try:
        assert mgr.layout(session) == (width, height, event_ordered)
        assert mgr.allocation_size(width, height) == 2 * 1024**2
        previous = []
        for count in (2, 1, 2):
            ids = mgr.reserve_buffers(session, previous, count)
            shape = [height, width, 3]
            if extra_axis is not None:
                shape[extra_axis] += 1
            with torch.cuda.stream(stream):
                sources = [torch.rand(shape, device="cuda") * 2 - 0.5 for _ in ids]
                mgr.write_reserved_buffers(
                    session,
                    [(buffer_id, src.data_ptr(), src.stride(0), height, width) for buffer_id, src in zip(ids, sources)],
                    stream.cuda_stream,
                )
            for buffer_id, src in zip(ids, sources):
                actual = child_open_and_read(handles[buffer_id], size, events[buffer_id] if events else None)
                assert actual == _reference_chw_u8_bytes(src[:height, :width])
            previous = ids
    finally:
        stream.synchronize()
        mgr.close_session(session)


def test_event_ordered_session_rejects_legacy_writes_and_rolls_back_unpublished_buffers():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    mgr = IpcManager(0)
    session, *_ = mgr.open_session(3, 2, 1, event_ordered=True)
    try:
        source = torch.ones((2, 3, 3), device="cuda")
        with pytest.raises(ValueError, match="require batch_render_camera"):
            mgr.write_render_hwc_f32(session, None, source.data_ptr(), 2, 3)
        ids = mgr.reserve_buffers(session, [], 1)
        with pytest.raises(ValueError, match="require batch_render_camera"):
            mgr.write_reserved_buffer(session, ids[0], source.data_ptr(), 2, 3)
        mgr.write_reserved_buffers(
            session, [(ids[0], source.data_ptr(), 9, 2, 3)], torch.cuda.current_stream().cuda_stream
        )
        mgr.release_buffer(session, ids[0])
        assert mgr.reserve_buffers(session, [], 1) == ids
    finally:
        mgr.close_session(session)


def test_fit_policy_decides_which_frames_a_session_takes():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    mgr = IpcManager(0)
    exact, *_ = mgr.open_session(5, 3, 1)
    within, *_ = mgr.open_session(5, 3, 1, fit_within=True)
    wide, *_ = mgr.open_session(16384, 2, 1, fit_within=True)
    try:
        mgr.require_fit(wide, 2, 16384)
        with pytest.raises(ValueError, match="do not fit"):  # few enough pixels, but wider than any session
            mgr.require_fit(wide, 1, 16385)

        mgr.require_fit(exact, 3, 5)
        for height, width in ((3, 4), (2, 5), (5, 3), (0, 5)):
            with pytest.raises(ValueError, match="do not fit the exact CUDA IPC session of 5x3"):
                mgr.require_fit(exact, height, width)

        for height, width in ((3, 5), (5, 3), (1, 1)):  # anything of at most 15 pixels
            mgr.require_fit(within, height, width)
        for height, width in ((4, 4), (3, 6), (0, 5)):
            with pytest.raises(ValueError, match="do not fit the fit-within CUDA IPC session of 5x3"):
                mgr.require_fit(within, height, width)

        source = torch.zeros((3, 6, 3), device="cuda")
        for session in (exact, within):
            with pytest.raises(ValueError, match="frame dimensions 6x3 do not fit"):
                mgr.write_render_hwc_f32(session, None, source.data_ptr(), 3, 6)
            ids = mgr.reserve_buffers(session, [], 1)
            with pytest.raises(ValueError, match="frame dimensions 6x3 do not fit"):
                mgr.write_reserved_buffer(session, ids[0], source.data_ptr(), 3, 6)
            with pytest.raises(ValueError, match="frame dimensions 6x3 do not fit"):
                mgr.write_reserved_buffers(
                    session, [(ids[0], source.data_ptr(), 18, 3, 6)], torch.cuda.current_stream().cuda_stream
                )
    finally:
        mgr.close_session(exact)
        mgr.close_session(within)
        mgr.close_session(wide)


def test_reserve_batch_is_all_or_nothing_across_sessions():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    mgr = IpcManager(0)
    a, *_ = mgr.open_session(3, 2, 2)
    b, *_ = mgr.open_session(3, 2, 1)
    try:
        # One buffer per item, from the session each item names, in item order.
        assert mgr.reserve_batch([(a, None), (b, None), (a, None)]) == [0, 0, 1]

        # "b" is full: nothing is taken from "a", though the buffer the item hands back is freed.
        with pytest.raises(RuntimeError, match=f"insufficient free CUDA IPC buffers: requested 1, 0 free of 1 .* {b}"):
            mgr.reserve_batch([(a, 1), (b, None)])
        assert mgr.reserve_batch([(a, None)]) == [1]
        with pytest.raises(RuntimeError, match="insufficient free"):
            mgr.reserve_batch([(a, None)])

        # A release frees the buffer for the same call, and an unknown session changes nothing.
        assert mgr.reserve_batch([(b, 0)]) == [0]
        with pytest.raises(RuntimeError, match="session not found"):
            mgr.reserve_batch([(a, 0), ("missing", None)])
        with pytest.raises(RuntimeError, match="insufficient free"):
            mgr.reserve_batch([(a, None)])
        with pytest.raises(RuntimeError, match="released_buffer_id out of range: 5"):
            mgr.reserve_batch([(a, 5)])
        # An invalid release in one session frees nothing in another.
        with pytest.raises(RuntimeError, match="released_buffer_id out of range: 5"):
            mgr.reserve_batch([(a, 0), (b, 5)])
        with pytest.raises(RuntimeError, match="insufficient free"):
            mgr.reserve_batch([(a, None)])
        assert mgr.reserve_batch([]) == []
    finally:
        mgr.close_session(a)
        mgr.close_session(b)


def test_fit_within_session_packs_frames_of_different_sizes():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    mgr = IpcManager(0)
    session, handles, size, *_ = mgr.open_session(6, 4, 3, fit_within=True)
    stream = torch.cuda.Stream()

    def assert_buffer_holds(buffer_id, source):
        expected = _reference_chw_u8_bytes(source)  # planes packed for the frame's own size, from offset 0
        assert child_open_and_read(handles[buffer_id], size)[: len(expected)] == expected

    try:
        small = torch.rand((2, 3, 3), device="cuda") * 2 - 0.5
        single = mgr.write_render_hwc_f32(session, None, small.data_ptr(), 2, 3)
        assert_buffer_holds(single, small)

        ids = mgr.reserve_buffers(session, [single], 2)
        with torch.cuda.stream(stream):
            sources = [torch.rand((4, 6, 3), device="cuda") * 2 - 0.5, torch.rand((3, 2, 3), device="cuda") * 2 - 0.5]
            mgr.write_reserved_buffers(
                session,
                [
                    (buffer_id, source.data_ptr(), source.stride(0), source.shape[0], source.shape[1])
                    for buffer_id, source in zip(ids, sources)
                ],
                stream.cuda_stream,
            )
        for buffer_id, source in zip(ids, sources):
            assert_buffer_holds(buffer_id, source)
    finally:
        stream.synchronize()
        mgr.close_session(session)


def test_open_session_respects_configurable_max_buffer_count():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    # The compiled-in default (64) is generous enough that this needs its own lower cap to
    # actually exercise the check -- serve.py's --cuda-ipc-max-buffer-count wires this same
    # constructor argument through per-deployment.
    mgr = IpcManager(0, max_buffer_count=3)
    with pytest.raises(RuntimeError, match="requested_buffer_count exceeds the maximum of 3"):
        mgr.open_session(8, 6, 4)
    # At the cap, not over it, still succeeds.
    session_id, handles, _buffer_size, _uuid, _w, _h = mgr.open_session(8, 6, 3)
    try:
        assert len(handles) == 3
    finally:
        mgr.close_session(session_id)


def test_write_render_hwc_f32_errors_without_a_free_buffer():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA device")
    mgr = IpcManager(0)
    width, height = 4, 3
    session_id, _handles, _buffer_size, _uuid, _w, _h = mgr.open_session(width, height, 2)
    try:
        src = torch.zeros(height, width, 3, device="cuda", dtype=torch.float32)
        first = mgr.write_render_hwc_f32(session_id, None, src.data_ptr(), height, width)
        second = mgr.write_render_hwc_f32(session_id, None, src.data_ptr(), height, width)
        assert {first, second} == {0, 1}
        with pytest.raises(RuntimeError, match="no free CUDA IPC buffer"):
            mgr.write_render_hwc_f32(session_id, None, src.data_ptr(), height, width)
        # Releasing one frees it back up for the next request.
        third = mgr.write_render_hwc_f32(session_id, first, src.data_ptr(), height, width)
        assert third == first
    finally:
        mgr.close_session(session_id)


def test_ipc_handle_roundtrip_cross_process():
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC roundtrip needs a CUDA device")

    width, height = 4, 3
    mgr = IpcManager(0)
    session_id, handles, buffer_size, _uuid, _w, _h = mgr.open_session(width, height, 2)
    try:
        torch.manual_seed(0)
        src = (torch.rand(height, width, 3, device="cuda", dtype=torch.float32) * 1.4 - 0.2).contiguous()
        filled_id = mgr.write_render_hwc_f32(session_id, None, src.data_ptr(), height, width)

        result = child_open_and_read(handles[filled_id], buffer_size)

        assert result == _reference_chw_u8_bytes(src)
    finally:
        mgr.close_session(session_id)
