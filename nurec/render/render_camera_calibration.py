# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-owned fixed calibration for explicit batch rendering, including one-view batches.

Only calibration and GPU camera-model tables live here. Frame poses, timestamps,
ray grids and rendered outputs remain owned by each render invocation.
"""

from __future__ import annotations

import copy

from collections import OrderedDict
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

import numpy as np
import torch

from ncore.data import ConcreteCameraModelParametersUnion
from nurec.libs.vren.interface import prepare_camera_models
from nurec.render.utils import transform_intrinsics_to_resolution


def _calibration_key(value: Any) -> tuple:
    """Build a hashable value snapshot so equal calibrations share cached camera data.

    Include array contents and scalar types, so editing an existing calibration
    invalidates its old key and values such as True and 1 stay distinguishable.
    """
    if isinstance(value, np.ndarray):
        # Snapshot actual values as well as dtype/shape; object identity would miss in-place edits.
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return _calibration_key(value.item())
    if isinstance(value, Enum):
        return (type(value), value.value)
    if is_dataclass(value):
        # Recursively include named calibration fields, including nested lens parameters.
        return (type(value), tuple((f.name, _calibration_key(getattr(value, f.name))) for f in fields(value)))
    if isinstance(value, dict):
        # Dictionary insertion order must not change the key for otherwise equal calibration data.
        return ("mapping", tuple(sorted((k, _calibration_key(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return ("sequence", tuple(_calibration_key(v) for v in value))
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return (type(value), value)
    if hasattr(value, "__dict__"):
        return (type(value), _calibration_key(vars(value)))
    raise TypeError(f"Unsupported camera calibration field: {type(value).__name__}")


@dataclass(frozen=True, eq=False)
class PreparedCameraInputs:
    """Explicit fixed-calibration snapshot for repeated batch calls.

    Prepare a replacement after changing lens parameters or output resolution.
    Source calibration mutation cannot change this independent snapshot.
    """

    # CPU lens parameters at the actual output resolution; private snapshot, read-only by contract.
    intrinsics: ConcreteCameraModelParametersUnion
    # Original requested (width, height), including width=1 for a height-only resize.
    requested_resolution: tuple[int, int]
    # Immutable value key computed once; never contains poses, timestamps or frame IDs.
    calibration_key: tuple
    # Opaque identity of the owning model cache; prevents reuse with a different renderable.
    owner: object


class _StaticCameraInputCache:
    """Model-owned, bounded cache of frame-independent calibration only.

    GPU pools are private to a device/stream. No current poses, timestamps, frame IDs,
    world rays or rendered images are retained here. Metadata layouts retain
    only fixed camera columns and zero placeholders for changing frame data.
    """

    def __init__(self):
        """Create independent least-recently-used stores for each kind of fixed camera data."""
        # (Calibration values, requested resolution) -> normalized intrinsic parameters.
        self.normalized = OrderedDict()
        # (CUDA device/stream, ordered unique calibrations) -> packed GPU camera-model table.
        self.pools = OrderedDict()
        # (CUDA device/stream, row-index pattern) -> GPU view-to-model selection tensor.
        self.selections = OrderedDict()
        # Prepared handles belong to this cache even if equal calibration exists in another model.
        self.prepared_owner = object()
        # Stable snapshot handles let downstream calibration caches recognize repeated preparation.
        self.prepared_cameras = OrderedDict()
        # Fixed collection schema and bounded camera-layout templates; neither retains frame inputs.
        self.metadata_config = None
        self.metadata_layouts = OrderedDict()

    @staticmethod
    def _remember(cache, key, value):
        """Remember an entry as most recently used, keeping at most 64 entries in this store."""
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > 64:
            # The first OrderedDict entry is the least recently used one.
            cache.popitem(last=False)
        return value

    def normalize(self, parameters, resolution):
        """Reuse resolution-adjusted intrinsics, detecting calibration changes by value."""
        key = (_calibration_key(parameters), tuple(resolution))
        if key not in self.normalized:
            self._remember(self.normalized, key, transform_intrinsics_to_resolution(parameters, resolution))
        self.normalized.move_to_end(key)
        return self.normalized[key]

    def models(self, parameters, device):
        """Return a GPU model table and one row index per requested view, on the current stream."""
        device = torch.device(device)
        stream = torch.cuda.current_stream(device)
        unique = {}
        indices = []
        for calibration in parameters:
            value = _calibration_key(calibration)
            if value not in unique:
                unique[value] = (len(unique), calibration)
            # Repeated calibration values reference one table row, even for different sensor IDs.
            indices.append(unique[value][0])
        context = (stream.device, stream.cuda_stream)
        return self._model_pool(context, unique, device), self._model_selection(context, indices, device)

    def prepare(self, parameters, resolution) -> PreparedCameraInputs:
        """Snapshot normalized calibration once; callers replace the handle after camera edits."""
        normalized = self.normalize(parameters, resolution)
        key = (_calibration_key(normalized), tuple(resolution))
        if key not in self.prepared_cameras:
            camera = PreparedCameraInputs(copy.deepcopy(normalized), tuple(resolution), key[0], self.prepared_owner)
            self._remember(self.prepared_cameras, key, camera)
        self.prepared_cameras.move_to_end(key)
        return self.prepared_cameras[key]

    def models_prepared(self, cameras, device):
        """Resolve resident camera tables using prepared keys without inspecting calibration arrays."""
        unique = {}
        indices = []
        for camera in cameras:
            if camera.owner is not self.prepared_owner:
                raise ValueError("Prepared camera belongs to a different renderable")
            key = camera.calibration_key
            if key not in unique:
                unique[key] = (len(unique), camera.intrinsics)
            indices.append(unique[key][0])
        stream = torch.cuda.current_stream(device)
        context = (stream.device, stream.cuda_stream)
        return self._model_pool(context, unique, device), self._model_selection(context, indices, device)

    def _model_pool(self, context, unique, device):
        """Upload each ordered unique calibration table once per device/stream context."""
        # Iterating the dictionary gives calibration keys in their assigned GPU row order.
        key = (context, tuple(unique))
        if key not in self.pools:
            # Only device/dtype are needed to construct fixed camera models; no frame poses are passed.
            reference = torch.empty(0, dtype=torch.float32, device=device)
            models = prepare_camera_models([p for _, p in unique.values()], reference)
            self._remember(self.pools, key, models)
        self.pools.move_to_end(key)
        return self.pools[key]

    def _model_selection(self, context, indices, device):
        """Reuse GPU row-index patterns independently of the calibration table they select from."""
        selection_key = (context, tuple(indices))
        if selection_key not in self.selections:
            selected = torch.tensor(indices, dtype=torch.int64, device="cpu", pin_memory=True).to(
                device=device, non_blocking=True
            )
            self._remember(self.selections, selection_key, selected)
        self.selections.move_to_end(selection_key)
        return self.selections[selection_key]
