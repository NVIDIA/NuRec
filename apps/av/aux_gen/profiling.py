# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AUX annotations controlled by the binary's existing profiler-backend switch."""

import os

from contextlib import AbstractContextManager, nullcontext
from functools import wraps
from typing import Any, Callable, cast

from nurec.config.scopedtimer import ProfilerBackend, ScopedTimerConfig, VerbosityLevel
from nurec.utils.profiling import ScopedTimer


_BACKEND_ENV = "NUREC_AUX_PROFILING_BACKEND"
_enabled = False
_SCOPE_CONFIG = ScopedTimerConfig(enabled=True, verbosity=VerbosityLevel.NONE, synchronize=False)


def configure_profiling(backend: ProfilerBackend) -> None:
    """Select AUX annotations and propagate the CLI backend to spawned workers.

    NUREC_AUX_PROFILING_BACKEND is internal and owned by this function.
    The CLI owns the parent process's ScopedTimer configuration. Spawned workers
    restore only the backend at import; individual scopes use a separate config
    so timing verbosity and synchronization cannot perturb the detailed trace.
    """
    global _enabled
    _enabled = backend != ProfilerBackend.NONE
    if _enabled:
        os.environ[_BACKEND_ENV] = backend.value
    else:
        os.environ.pop(_BACKEND_ENV, None)


def scope(name: str) -> AbstractContextManager[Any]:
    """Return a fresh existing ScopedTimer, or a no-op when annotations are off."""
    return ScopedTimer(name, config=_SCOPE_CONFIG) if _enabled else nullcontext()


def profile_scope[F: Callable[..., Any]](name: str) -> Callable[[F], F]:
    """Annotate synchronous calls with independent state for recursion and threads."""

    def decorate(function: F) -> F:
        @wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not _enabled:
                return function(*args, **kwargs)
            with scope(name):
                return function(*args, **kwargs)

        return cast(F, wrapped)

    return decorate


# A spawn re-imports modules before invoking the worker. Restore the CLI-selected
# backend early enough to annotate worker startup and all nested model factories.
_inherited_backend = ProfilerBackend(os.environ.get(_BACKEND_ENV, ProfilerBackend.NONE.value))
if _inherited_backend != ProfilerBackend.NONE:
    ScopedTimer.set_global_config(ScopedTimerConfig(profiling_backend=_inherited_backend))
    configure_profiling(_inherited_backend)
