# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python binding of the convergence tracker's fused per-step fold (tracker_fold_cuda.cu).

``fold_layers`` folds the contribution of up to ``fold_max_layers()`` layers in one launch, with no host
synchronisation and no intermediate tensor: the activated density computed inline (torch.sigmoid's float order) and
``opacity * radii**2 * visible`` lerped into each layer's running average in place. It reproduces the torch path's
float32 operations in torch's order (``ConvergenceTracker.fold_contribution``; see the .cu file's header); parity is
tested on the GPU by fold_kernels_test.py and nurec/systems/convergence_fused_fold_gpu_test.py. Inputs must be CUDA
tensors on one device: a bool mask, int32 / int64 / float32 radii, float32 density logits (any stride) and float32
contiguous averages. A wrong dtype or a CPU tensor raises RuntimeError naming the tensor and
``NUREC_TRACKER_FOLD=torch``; a wrong shape, a non-contiguous output or a mixed device raises naming the tensor.

The extension is imported on first use, so importing this module (e.g. on a CPU-only path) loads no CUDA library.
"""

from __future__ import annotations

import functools

from collections.abc import Sequence
from typing import Any

import torch


@functools.cache
def _extension() -> Any:
    import nurec.libs.convergence_tracker.libtracker_fold_cuda_cc as extension  # type: ignore  # loaded after torch

    return extension


def fold_max_layers() -> int:
    """The most layers ``fold_layers`` folds in one launch."""
    return int(_extension().fold_max_layers())


def fold_layers(
    visible: Sequence[torch.Tensor | None],
    radii: Sequence[torch.Tensor | None],
    density_logit: Sequence[torch.Tensor],
    average: Sequence[torch.Tensor],
    alpha: Sequence[float],
    *,
    mask_radii: bool,
) -> None:
    """The fold of several layers in one launch. Per layer: ``opacity = torch.sigmoid(density_logit)`` computed inline
    in torch's float order, ``opacity * radii**2 * visible`` lerped into ``average`` with the layer's ``alpha``
    (``visible`` and ``radii`` None for a layer not rendered this step; with ``mask_radii`` the radii are zeroed where
    ``visible`` is false first). At most ``fold_max_layers()`` layers."""
    _extension().fold_layers(
        list(visible),
        list(radii),
        list(density_logit),
        list(average),
        [float(value) for value in alpha],
        mask_radii=bool(mask_radii),
    )


def sigmoid(density_logit: torch.Tensor, *, out: torch.Tensor) -> None:
    """The fold's inline opacity of a contiguous float32 (N,) tensor into ``out``, for its parity test against
    ``torch.sigmoid``."""
    _extension().sigmoid(density_logit, out=out)
