# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Projection of learned canonical-z scales, without replacing Parameters."""

import math

from collections.abc import Iterable

import torch

from nurec.config.model import Thin3DGUTConfig


@torch.no_grad()
def constrained_log_scales(
    log_scales: torch.Tensor,
    config: Thin3DGUTConfig,
    log_scale_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return bounded log-scales, retaining x/y and valid z values exactly.

    Optional offsets are the owning track's log-scales, as added by the rigid
    collector. Constrain both the base Gaussian and its track-scaled form.
    The positive thickness floor takes precedence over the ratio cap for
    sub-floor tangential scales.
    """
    lower = log_scales.new_full((log_scales.shape[0],), math.log(config.min_thickness))
    upper = log_scales[:, :2].amin(dim=-1) + math.log(config.thickness_ratio)
    if log_scale_offsets is not None:
        lower = torch.maximum(lower, lower - log_scale_offsets[:, 2])
        effective = log_scales[:, :2] + log_scale_offsets[:, :2]
        effective_upper = effective.amin(dim=-1) + math.log(config.thickness_ratio) - log_scale_offsets[:, 2]
        upper = torch.minimum(upper, effective_upper)
    upper = torch.maximum(upper, lower)
    result = log_scales.clone()
    result[:, 2] = torch.minimum(torch.maximum(log_scales[:, 2], lower), upper)
    return result


@torch.no_grad()
def project_log_scales_(
    log_scales: torch.nn.Parameter,
    config: Thin3DGUTConfig,
    optimizers: Iterable[torch.optim.Optimizer] = (),
    log_scale_offsets: torch.Tensor | None = None,
) -> None:
    """Project live scales and clear Adam moments only for clipped z entries.

    Parameter identity, x/y optimizer state, valid z state, and step counters
    are preserved. This supports Adam, AMSGrad, SelectiveAdam and FusedAdam's
    per-parameter exp_avg/exp_avg_sq state layout. No device-to-host sync is
    needed to test whether any rows were clipped.
    """
    projected = constrained_log_scales(log_scales, config, log_scale_offsets)
    changed = projected[:, 2] != log_scales[:, 2]
    log_scales[:, 2].copy_(projected[:, 2])
    for optimizer in optimizers:
        state = optimizer.state.get(log_scales, {})
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
            moment = state.get(name)
            if isinstance(moment, torch.Tensor) and moment.shape == log_scales.shape:
                moment[:, 2].masked_fill_(changed, 0.0)
