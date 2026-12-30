# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test-only CUDA IPC client that reads an exported buffer from a fresh process.

cudaIpcOpenMemHandle can only be called from a *different* process than the one that
called cudaIpcGetMemHandle, so a test that exports buffers from its own process reads
them through this child. Targets that use it set NRE_IPC_RUNTIME_CONFIG to
$(rlocationpath //nurec/libs/cuda_ipc_transport:runtime_test_config).

The child process is launched with subprocess.run(sys.executable, ...) rather than
the multiprocessing module: multiprocessing's "spawn" start method (required here —
forking a process that has already initialized a CUDA context is undefined behavior)
re-imports the running interpreter's __main__ module to bootstrap the child. Under
this repo's pytest runner (bazel/pytest/pytest_main.py), that module calls
pytest.main() unconditionally at import time with no `if __name__ == "__main__":`
guard, so the re-import recursively re-invokes pytest inside the spawn bootstrap and
trips Python's own reentrant-spawn guard (RuntimeError: "An attempt has been made to
start a new process before the current process has finished its bootstrapping
phase"). A plain subprocess sidesteps that machinery entirely: it's a fresh
interpreter with no relationship to the parent's __main__.
"""

import functools
import os
import subprocess
import sys

from pathlib import Path

from python.runfiles import runfiles


_RUNFILES = runfiles.Create()

_CHILD_OPEN_AND_READ_SCRIPT = """
import ctypes
import os
import sys
import time

_CUDA_SUCCESS = 0
_CUDA_MEMCPY_DEVICE_TO_HOST = 2
_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1


def _error_string(err):
    lib.cudaGetErrorString.restype = ctypes.c_char_p
    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    try:
        return lib.cudaGetErrorString(err).decode(errors="replace")
    except Exception:
        return "<cudaGetErrorString failed>"


def _check(err, what):
    if err != _CUDA_SUCCESS:
        # cudaGetErrorString turns e.g. cudaError_t=2 into "out of memory" -- worth the extra
        # call whenever this actually fails, since the bare numeric code alone isn't enough to
        # tell a real OOM apart from, say, a device/driver mismatch that happens to also map to
        # cudaErrorMemoryAllocation.
        raise RuntimeError(f"{what} failed: cudaError_t={err} ({_error_string(err)})")


# cudaIpcOpenMemHandle's real signature is
#   cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags)
# -- handle is a 64-byte struct passed BY VALUE, not a pointer. Without an explicit
# ctypes.Structure and argtypes, ctypes has no way to know that and instead passes
# whatever raw bytes/pointer it's given per its own (wrong) guess, corrupting the
# call. Declare the real struct and argtypes so the ABI matches.
class _CudaIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


handle_bytes = bytes.fromhex(sys.argv[1])
size = int(sys.argv[2])
cudart_path = sys.argv[3]

lib = ctypes.CDLL(cudart_path)
version = ctypes.c_int()
_check(lib.cudaRuntimeGetVersion(ctypes.byref(version)), "cudaRuntimeGetVersion")
if version.value != int(sys.argv[4]):
    raise RuntimeError(f"unexpected client CUDA runtime: {version.value}")
lib.cudaSetDevice.argtypes = [ctypes.c_int]
lib.cudaSetDevice.restype = ctypes.c_int
lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle, ctypes.c_uint]
lib.cudaIpcOpenMemHandle.restype = ctypes.c_int
lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
lib.cudaMemcpy.restype = ctypes.c_int
lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
lib.cudaIpcCloseMemHandle.restype = ctypes.c_int

# On DGX Spark (unified host/device memory) a CUDA primary context needs 2 MiB-contiguous
# pages, which a parallel Bazel build starves for seconds at a time -- the same transient race
# nurec/grpc/model_owner_test.py's _CUDA_IPC_WORKER_SRC retries around for its own bare-interpreter
# worker (see that file's comment). This script is the same kind of bare interpreter (no
# rules_python stage2 bootstrap, which retries this for a normal test process), so it needs the
# same retry: cudaSetDevice here is this process's first CUDA call, and is exactly where that
# race is observed (cudaErrorMemoryAllocation, decoded as "out of memory" below).
if os.uname().machine == "aarch64":
    _retryable = ("out of memory", "busy or unavailable")
    _deadline = time.monotonic() + 60.0
    while True:
        err = lib.cudaSetDevice(0)
        if err == _CUDA_SUCCESS:
            break
        if not any(m in _error_string(err).lower() for m in _retryable) or time.monotonic() >= _deadline:
            _check(err, "cudaSetDevice")
        time.sleep(0.5)
else:
    _check(lib.cudaSetDevice(0), "cudaSetDevice")

handle_struct = _CudaIpcMemHandle.from_buffer_copy(handle_bytes)
dev_ptr = ctypes.c_void_p()
_check(
    lib.cudaIpcOpenMemHandle(ctypes.byref(dev_ptr), handle_struct, _CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
    "cudaIpcOpenMemHandle",
)

host_buf = (ctypes.c_ubyte * size)()
if len(sys.argv) > 5:
    event = ctypes.c_void_p()
    stream = ctypes.c_void_p()
    lib.cudaIpcOpenEventHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle]
    lib.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.cudaStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    _check(lib.cudaIpcOpenEventHandle(ctypes.byref(event),
        _CudaIpcMemHandle.from_buffer_copy(bytes.fromhex(sys.argv[5]))), "cudaIpcOpenEventHandle")
    _check(lib.cudaStreamCreateWithFlags(ctypes.byref(stream), 1), "cudaStreamCreateWithFlags")
    _check(lib.cudaStreamWaitEvent(stream, event, 0), "cudaStreamWaitEvent")
    _check(lib.cudaMemcpyAsync(host_buf, dev_ptr, size, _CUDA_MEMCPY_DEVICE_TO_HOST, stream), "cudaMemcpyAsync")
    _check(lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")
    _check(lib.cudaStreamDestroy(stream), "cudaStreamDestroy")
    _check(lib.cudaEventDestroy(event), "cudaEventDestroy")
else:
    _check(lib.cudaMemcpy(host_buf, dev_ptr, size, _CUDA_MEMCPY_DEVICE_TO_HOST), "cudaMemcpy")
lib.cudaIpcCloseMemHandle(dev_ptr)
sys.stdout.write(bytes(host_buf).hex())
"""


@functools.cache
def _runtime_config() -> list[str]:
    return Path(_RUNFILES.Rlocation(os.environ["NRE_IPC_RUNTIME_CONFIG"])).read_text().splitlines()


def expected_runtime_version() -> int:
    """CUDA runtime version the IPC client and server are built against."""
    return int(_runtime_config()[0])


def _loaded_libcudart_path() -> str:
    """Absolute path of the libcudart.so this process already has mapped (via torch /
    the native IpcManager extension). Bare `ctypes.CDLL("libcudart.so")` relies on the
    default dynamic-linker search path (LD_LIBRARY_PATH, ld.so.cache, RPATH of the
    Python interpreter itself), which the compiled pybind extension gets for free from
    its own baked-in RPATH but a plain `python -c` child does not -- in a hermetic
    sandbox (e.g. CI) with no system-wide CUDA install, that bare name isn't found at
    all. Reading /proc/self/maps for what's actually mapped works regardless of how
    this environment's CUDA runtime happens to be packaged (system install, a pip
    wheel's bundled .so, etc.), so the child can be handed a real path instead of
    guessing a name.
    """
    with open("/proc/self/maps") as f:
        for line in f:
            path = line.rstrip("\n").split(maxsplit=5)[-1]
            if "libcudart.so" in path:
                return path
    raise RuntimeError("libcudart.so not found in /proc/self/maps -- is CUDA initialized in this process?")


def child_open_and_read(handle_bytes: bytes, size: int, ready_event: bytes | None = None) -> bytes:
    """Read IPC memory in a fresh process, waiting on ready_event when given."""
    config = _runtime_config()
    runtime_path = _RUNFILES.Rlocation(config[1]) if len(config) > 1 else _loaded_libcudart_path()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _CHILD_OPEN_AND_READ_SCRIPT,
            handle_bytes.hex(),
            str(size),
            runtime_path,
            str(expected_runtime_version()),
        ]
        + ([ready_event.hex()] if ready_event is not None else []),
        capture_output=True,
        text=True,
        timeout=90,
    )
    if result.returncode != 0:
        raise RuntimeError(f"child process failed (exit {result.returncode}): {result.stderr}")
    return bytes.fromhex(result.stdout.strip())
