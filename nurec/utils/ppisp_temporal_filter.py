# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sliding-window temporal filter of per-frame parameters, camera block by camera block.

Used by the PPISP post-processing's one-shot temporal filter (``model.post_processing.<key>.temporal_filter``): at the
configured points of the run the per-frame exposure and colour parameters are replaced by their filtered values, which
removes the frame-to-frame jitter a short run leaves in them.
"""

from __future__ import annotations

from typing import Literal, Sequence

import torch


def temporal_filter_per_frame_params(
    values: torch.Tensor,
    frames_per_camera: Sequence[int],
    window: int,
    kind: Literal["median", "mean"] = "median",
) -> torch.Tensor:
    """Sliding-window median (or mean) of per-frame parameters along time, one camera block at a time.

    ``values`` is ``[N]`` or ``[N, C]`` with the N training frames stored camera by camera, each camera's frames in time
    order, and ``frames_per_camera`` the number of frames of each camera block (they must sum to N). Each block is
    filtered on its own with an odd ``window``, its first and last frames repeated at the edges, so frames of two
    cameras are never mixed. A block shorter than the window is returned unchanged. ``median`` is robust to a single
    jittery frame; ``mean`` is a moving average.

    Returns a new tensor of the same shape and dtype; ``values`` is not modified.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError(f"temporal filter window must be odd and at least 3, got {window}")
    if kind not in ("median", "mean"):
        raise ValueError(f"temporal filter kind must be median or mean, got {kind!r}")
    if values.dim() not in (1, 2):
        raise ValueError(f"per-frame parameters must be [N] or [N, C], got shape {tuple(values.shape)}")
    counts = [int(n) for n in frames_per_camera]
    if any(n < 0 for n in counts):
        raise ValueError(f"frames per camera must be non-negative, got {counts}")
    flat = values.unsqueeze(1) if values.dim() == 1 else values  # [N, C]
    if sum(counts) != flat.shape[0]:
        raise ValueError(f"camera blocks hold {sum(counts)} frames but the parameters have {flat.shape[0]} rows")

    if not counts:
        return values.clone()
    half = window // 2
    blocks: list[torch.Tensor] = []
    start = 0
    for n in counts:
        block = flat[start : start + n]
        start += n
        if n < window:
            blocks.append(block.clone())
            continue
        padded = torch.cat([block[:1].expand(half, -1), block, block[-1:].expand(half, -1)], dim=0)
        windows = padded.unfold(0, window, 1)  # [n, C, window]
        blocks.append(windows.median(dim=-1).values if kind == "median" else windows.mean(dim=-1))
    return torch.cat(blocks, dim=0).reshape_as(values)
