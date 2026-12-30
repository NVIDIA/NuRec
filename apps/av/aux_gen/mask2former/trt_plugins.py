# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT plugins used by the Mask2Former engines."""

import ctypes
import logging
import threading

from pathlib import Path
from typing import Any


MSDA_LIBRARY = Path(__file__).with_name("libmsda_plugin.so")

_lock = threading.Lock()
_registered = False
_installed = False
_logger: Any = None  # TensorRT keeps the logger it is given
_msda: ctypes.CDLL | None = None
_log = logging.getLogger(__name__)


def register_mask2former_plugins() -> bool:
    """Register TensorRT's built-in plugins and the MultiscaleDeformableAttnPlugin_TRT override.

    Call before an engine is deserialized. Idempotent and thread-safe. If the override cannot be installed, the
    engines run TensorRT's built-in kernel. Returns whether the override is installed.
    """
    global _installed, _logger, _msda, _registered
    with _lock:
        if not _registered:
            import tensorrt as trt  # type: ignore

            if _logger is None:
                _logger = trt.Logger(trt.Logger.WARNING)
            trt.init_libnvinfer_plugins(_logger, "")
            try:
                _msda = ctypes.CDLL(str(MSDA_LIBRARY))
                _installed = _msda.msda_plugin_override() == 1
            except (OSError, AttributeError):
                _log.warning("Could not install the override from %s", MSDA_LIBRARY, exc_info=True)
            if not _installed:
                _log.warning("MultiscaleDeformableAttnPlugin_TRT override not installed; using the built-in kernel")
            _registered = True
        return _installed
