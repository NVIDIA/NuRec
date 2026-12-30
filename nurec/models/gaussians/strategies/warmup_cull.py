# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warm-up cull of static layers (config ``model.strategy.warmup_cull``).

A static layer can start from many more rows than it should train with (for example every point of the
instant_nurec point cloud), train a short warm-up and then keep only the rows that contributed most. MCMC never
deletes a row and the step time grows with the row count, so the MCMC strategy shrinks the layer once, at the batch
end of ``cull_step``.

The rows are ranked by the convergence tracker's contribution running average (opacity times projected pixel radius
squared while visible), which the training system installs on the strategy (``ConvergenceTracking.contribution``) and
the strategy reads at the cull. That value alone
says whether a row was seen: the tracker folds every training step from a row's birth, starting the average at zero,
so a row with a positive average was visible in at least one camera render since it was born, and a row the tracker has
not folded yet (born in the cull's own batch end) carries NaN. A row is judged when its value is finite and positive;
the cull keeps the ``keep_n`` judged rows with the highest value (ties to the earlier row) and culls every unjudged
row. The tracker follows the layer's rows through every relocation, addition and reorder before the
cull, so this module keeps no per-row state of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from torch import Tensor


class WarmupCullError(RuntimeError):
    """The warm-up cull found its inputs not as its contract needs (it never falls back to a guess)."""


@dataclass(frozen=True)
class WarmupCullSettings:
    """The config block with its step converted once. ``cull_step`` is a trainer step (optimizer steps, unscaled),
    which the strategy compares with the trainer's counter; ``raw_cull_step`` keeps the config step it came from (30k
    scale, divided by training_step_scaling_factor), for the log and the messages."""

    layers: tuple[str, ...]
    cull_step: int
    raw_cull_step: int  # config step
    keep_n: int  # judged rows kept per layer


def keep_mask(values: Tensor, keep_n: int) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """The rows the cull keeps (the ``keep_n`` judged rows with the highest value), the judged rows (both bool) and the
    cull's counts. Refuses an empty keep set.

    A row is judged when its value is finite and positive: zero is a row the tracker never saw visible, NaN one it has
    not folded; every unjudged row is culled. ``threshold`` in the counts is the value of the ``keep_n``-th ranked
    judged row, or None when fewer rows are judged.

    The values are the tracker's averages, which start at zero at a row's birth and are not bias-corrected, so the
    ranking favours older rows: a row relocated or added within two half-lives (the tracker's ``window_steps``) of the
    cull holds at most three quarters of the average of a row seen as steadily since before, and ranks below it.
    """
    if values.ndim != 1:
        raise WarmupCullError(f"the cull ranks one value per row, got values of shape {tuple(values.shape)}")
    if keep_n < 1:
        raise WarmupCullError(f"the cull needs keep_n >= 1, got {keep_n}")
    rows = int(values.numel())
    finite = torch.isfinite(values)
    judged = finite & (values > 0)
    judged_index = judged.nonzero().squeeze(1)
    order = torch.sort(values[judged_index], descending=True, stable=True).indices
    chosen = judged_index[order[:keep_n]]
    keep = torch.zeros_like(judged)
    keep[chosen] = True
    counts = torch.stack([judged.sum(), (~judged).sum(), keep.sum(), (~finite).sum()]).tolist()
    stats: dict[str, Any] = {
        "rows_before": rows,
        "judged": int(counts[0]),
        "unjudged": int(counts[1]),
        "no_value": int(counts[3]),
        "culled": rows - int(counts[2]),
        "rows_after": int(counts[2]),
        "threshold": float(values[chosen[-1]]) if int(judged_index.numel()) >= keep_n else None,
    }
    if stats["rows_after"] == 0:
        raise WarmupCullError(f"the warm-up cull would keep no row of {rows} ({stats}); refused")
    return keep, judged, stats


def require_cull_ran(cull: WarmupCull, global_step: int) -> None:
    """At the end of training: refuse a run whose cull never ran (an epoch-based run shorter than the cull step, with
    no max_steps for the strategy to check against), so a full-size layer is never reported as culled."""
    if not cull.done:
        raise WarmupCullError(
            f"model.strategy.warmup_cull: training ended at step {global_step} and the cull (step "
            f"{cull.settings.cull_step}) never ran; the layer was trained at its full size"
        )


class WarmupCull:
    """The cull's schedule and rule; the MCMC strategy owns one when the block is on and applies the cull."""

    def __init__(self, settings: WarmupCullSettings) -> None:
        if not settings.layers:
            raise WarmupCullError("the warm-up cull needs at least one layer")
        if settings.cull_step < 1:
            raise WarmupCullError(
                f"cull step {settings.cull_step} is before the first batch end (trainer step 1); nothing would be "
                "trained to judge the rows by"
            )
        self.settings = settings
        self.done = False
        # The step a loaded state says the cull already ran at (a resume after the cull), else None.
        self.resumed_after_cull_at: int | None = None

    def is_cull_step(self, step: int) -> bool:
        return not self.done and step == self.settings.cull_step

    def decide(self, layer: str, rows: int, values: Tensor) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """The keep mask, the judged mask and the counts of ``layer`` (holding ``rows`` rows), ranked by ``values``: the
        tracker's contribution average per current row (float; zero for a row never seen visible and NaN for a row the
        tracker has not folded, both unjudged)."""
        if self.done:
            raise WarmupCullError("the warm-up cull has already culled")
        if values.shape != (rows,) or not values.is_floating_point():
            raise WarmupCullError(
                f"the cull needs one float value per row of layer {layer!r} ({rows}), got "
                f"{(tuple(values.shape), values.dtype)}"
            )
        return keep_mask(values.detach().to(torch.float32), self.settings.keep_n)

    def mark_culled(self) -> None:
        """Every layer is decided and its rows are about to change: the cull is done."""
        if self.done:
            raise WarmupCullError("the warm-up cull has already culled")
        self.done = True

    def mark_resumed_after_cull(self, step: int) -> None:
        """A run loaded from a state the cull already shrank (its marker says ``step``, the trainer step that run culled
        at): nothing to cull. The step is not compared with this run's cull step; it may differ under another step
        scaling, world size or schedule, and the layer is culled either way."""
        if self.done:
            raise WarmupCullError(f"a resume after the cull at step {step}, but this run's cull is already done")
        self.done = True
        self.resumed_after_cull_at = step
