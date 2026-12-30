# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AUX switches enable existing ScopedTimer contexts without changing timer settings."""

import os
import subprocess
import sys
import threading

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import nurec.utils.profiling as timing

from apps.av.aux_gen import profiling
from nurec.config.scopedtimer import ProfilerBackend, ScopedTimerConfig, VerbosityLevel
from nurec.utils.profiling import ScopedTimer


# Cold PyTorch imports can be slow on loaded CI runners.
_PYTHON_IMPORT_TIMEOUT_SECONDS = 60


@pytest.fixture
def nvtx(monkeypatch):
    """Enable mock NVTX while retaining deliberately conflicting global timer settings."""
    events = []
    monkeypatch.setenv(profiling._BACKEND_ENV, "NONE")
    monkeypatch.setattr(profiling, "_enabled", True)
    monkeypatch.setattr(ScopedTimer, "_global_backend", ProfilerBackend.NVTX)
    monkeypatch.setattr(ScopedTimer, "_step_window", None)
    monkeypatch.setattr(
        ScopedTimer, "_global_config", ScopedTimerConfig(verbosity=VerbosityLevel.DETAILS, synchronize=True)
    )
    monkeypatch.setattr(timing.torch.cuda.nvtx, "range_push", lambda name: events.append(name))
    monkeypatch.setattr(timing.torch.cuda.nvtx, "range_pop", lambda: events.append("pop"))
    return events


@pytest.mark.parametrize("enabled", [False, True])
def test_scopes_balance_recursion_and_exceptions_without_timing(nvtx, monkeypatch, enabled):
    monkeypatch.setattr(ScopedTimer._global_config, "enabled", enabled)

    @profiling.profile_scope("recursive")
    def recurse(depth):
        if depth:
            return recurse(depth - 1)
        raise ValueError("expected")

    with (
        patch.object(timing.torch.cuda, "synchronize") as synchronize,
        patch.object(timing.time, "perf_counter_ns") as clock,
    ):
        with pytest.raises(ValueError, match="expected"):
            with profiling.scope("outer"):
                recurse(1)
        synchronize.assert_not_called()
        clock.assert_not_called()
    assert nvtx == ["outer", "recursive", "recursive", "pop", "pop", "pop"]


def test_disabled_scopes_forward_calls_without_constructing_timers(nvtx, monkeypatch):
    profiling.configure_profiling(ProfilerBackend.NONE)
    with patch.object(profiling, "ScopedTimer") as timer:

        @profiling.profile_scope("off")
        def identity(value):
            return value

        assert identity(value=17) == 17
        with profiling.scope("off"):
            pass
        timer.assert_not_called()
    assert nvtx == []


def test_scopes_follow_capture_windows(nvtx, monkeypatch):
    monkeypatch.setattr(ScopedTimer, "_backend_active_for_step", lambda: False)
    with profiling.scope("outside-window"):
        pass
    assert nvtx == []


def test_scopes_reuse_tracy_backend(nvtx, monkeypatch):
    zone = MagicMock()
    monkeypatch.setattr(ScopedTimer, "_global_backend", ProfilerBackend.TRACY)
    monkeypatch.setattr(timing, "TRACY_AVAILABLE", True)
    monkeypatch.setattr(timing, "tracy", SimpleNamespace(TracyZone=lambda name: zone))
    with profiling.scope("tracy"):
        zone.__enter__.assert_called_once()
    zone.__exit__.assert_called_once_with(None, None, None)


def test_decorated_scopes_own_state_per_thread(nvtx, monkeypatch):
    events = []
    barrier = threading.Barrier(2)
    monkeypatch.setattr(timing.torch.cuda.nvtx, "range_push", lambda name: events.append((threading.get_ident(), 1)))
    monkeypatch.setattr(timing.torch.cuda.nvtx, "range_pop", lambda: events.append((threading.get_ident(), -1)))

    @profiling.profile_scope("concurrent")
    def work(value):
        barrier.wait(timeout=5)
        return value

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(work, range(2))) == [0, 1]
    owners = {owner for owner, _ in events}
    assert len(owners) == 2
    assert all([delta for owner, delta in events if owner == thread] == [1, -1] for thread in owners)


@pytest.mark.parametrize("backend", [ProfilerBackend.NONE, ProfilerBackend.NVTX])
def test_cli_backend_is_restored_in_fresh_python_processes(nvtx, monkeypatch, backend):
    monkeypatch.setenv(profiling._BACKEND_ENV, ProfilerBackend.NVTX.value)
    profiling.configure_profiling(backend)
    assert os.environ.get(profiling._BACKEND_ENV) == (backend.value if backend != ProfilerBackend.NONE else None)
    code = "from apps.av.aux_gen import profiling as p; print(p.ScopedTimer().profiler_backend.value, p._enabled)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=_PYTHON_IMPORT_TIMEOUT_SECONDS,
    )
    assert result.stdout.strip() == f"{backend.value} {backend != ProfilerBackend.NONE}"
