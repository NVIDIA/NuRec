# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, field_validator, model_validator

from nurec.config.base_schema import BaseConfigSchema, Field


# Scheduler names that are known to be supported. The code also accepts any name from
# torch.optim.lr_scheduler via hasattr fallback, so this is not exhaustive.
COMPOSITE_SCHEDULER_NAMES = {"SequentialLR", "ChainedScheduler"}


class SchedulerConfig(BaseConfigSchema):
    """Configuration for a PyTorch learning rate scheduler.

    Supports simple schedulers (ExponentialLR, CosineAnnealingLR, etc.) and
    composite schedulers (SequentialLR, ChainedScheduler) via the `schedulers`
    and `milestones` fields.
    """

    name: str = Field(description="Name of the scheduler class (e.g. 'ExponentialLR', 'CosineAnnealingLR').")
    interval: Literal["epoch", "step"] = Field(
        default="epoch", description="Whether to step the scheduler per epoch or per training step."
    )
    args: dict[str, Any] = Field(
        default_factory=dict, description="Keyword arguments forwarded to the scheduler constructor."
    )

    # For composite schedulers (SequentialLR, ChainedScheduler)
    schedulers: list[SchedulerConfig] | None = Field(
        default=None, description="Nested scheduler configs for composite schedulers (SequentialLR, ChainedScheduler)."
    )
    milestones: list[int] | None = Field(
        default=None, description="Step milestones for SequentialLR to switch between nested schedulers."
    )

    @model_validator(mode="after")
    def _validate_composite_fields(self) -> SchedulerConfig:
        if self.name in COMPOSITE_SCHEDULER_NAMES:
            if self.schedulers is None:
                raise ValueError(f"{self.name} requires 'schedulers' to be set")
            if self.name == "SequentialLR":
                if self.milestones is None:
                    raise ValueError("SequentialLR requires 'milestones' to be set")
                if len(self.milestones) != len(self.schedulers) - 1:
                    raise ValueError(
                        f"SequentialLR: len(milestones) must equal len(schedulers) - 1, "
                        f"got {len(self.milestones)} milestones for {len(self.schedulers)} schedulers"
                    )
                if self.milestones != sorted(self.milestones):
                    raise ValueError(f"SequentialLR: milestones must be non-decreasing, got {self.milestones}")
        else:
            if self.schedulers is not None:
                raise ValueError(f"'schedulers' is only valid for composite schedulers, not '{self.name}'")
            if self.milestones is not None:
                raise ValueError(f"'milestones' is only valid for SequentialLR, not '{self.name}'")
        return self


class OptimizerConfig(BaseConfigSchema):
    """Configuration for a PyTorch optimizer."""

    name: Literal["fused_adam", "gsplat_fused_adam", "adam", "adamw", "sgd"] = Field(
        description=(
            "Optimizer factory name; fused_adam uses Apex and gsplat_fused_adam selects gsplat's native CUDA FP32 Adam."
        )
    )
    args: dict[str, Any] = Field(
        default_factory=dict, description="Keyword arguments forwarded to the optimizer constructor (lr, betas, etc.)."
    )
    params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Parameter group overrides: maps group names to their argument dicts. "
            "Kept as dict[str, Any] because the nesting varies (some groups have sub-groups)."
        ),
    )
    scheduler: SchedulerConfig | None = Field(
        default=None, description="Optional learning rate scheduler attached to this optimizer."
    )


class PoseLMOptimizerArgs(BaseConfigSchema):
    """Arguments of the Levenberg-Marquardt pose step (``nurec.utils.optim.PoseLM``).

    Every leaf is a hydra override, e.g. ``model.calib.optimizer.args.kappa=40``; unknown leaves are refused. The
    defaults are the shipped recipe (car2sim_15k): in particular ``kappa`` is 8, the value its runs used."""

    model_config = ConfigDict(extra="forbid")

    lr: float = Field(
        default=0.7,
        description="alpha, the fraction of the LM step taken, 0.01 to 1 (not a learning rate); the calibration's "
        "scheduler scales it like a rate.",
    )
    damping: float = Field(default=1.0e-2, ge=0.0, description="lambda in kappa H + lambda diag(kappa H) + P.")
    kappa: float = Field(
        default=8.0,
        gt=0.0,
        description="Scale of the per-pixel gradient outer-product sum relative to the loss curvature. 8 is the "
        "shipped recipe's value; larger values take shorter steps.",
    )
    prior_translation_m: float = Field(
        default=1.0e-3,
        gt=0.0,
        description="sigma_t of the prior P (the run-to-run floor, 0.1 cm) in NuRec units, which are metres when "
        "world_to_nurec.target_scale is 1 (the NCORE datasource sets 1).",
    )
    prior_rotation_deg: float = Field(default=0.01, gt=0.0, description="sigma_r of the prior P, degrees.")
    prior_loss_scale: float = Field(
        default=8.0e-3, gt=0.0, description="c in P = (c / n_pixels) diag(sigma^-2): per-pixel log-likelihood to loss."
    )
    trust_region_px: float = Field(
        default=1.0,
        gt=0.0,
        description="tau: RMS pixel motion cap of one step, in training pixels (the rendered frame's pixels; when "
        "the training images are subsampled, one training pixel spans several full-resolution pixels).",
    )
    trust_region_px_early: float = Field(
        default=0.5,
        gt=0.0,
        description="tau (training pixels) while a frame has had fewer than early_visits pose steps.",
    )
    early_visits: int = Field(default=1, ge=0, description="Pose steps of a frame that use trust_region_px_early.")
    min_opacity: float = Field(
        default=0.5, ge=0.0, lt=1.0, description="Rendered opacity below which a pixel has no surface (sky)."
    )
    drop_sky: bool = Field(default=True, description="Leave pixels without a surface out of the gradient and H.")

    @field_validator("lr")
    @classmethod
    def _alpha_is_a_step_fraction(cls, value: float) -> float:
        if not 0.01 <= value <= 1.0:
            raise ValueError(
                f"model.calib.optimizer.args.lr is alpha, the fraction of the Levenberg-Marquardt step taken (0.01 to 1), "
                f"not a learning rate; got {value} (an Adam rate override such as 3e-4 or 1e-4 would make the step a "
                "no-op)"
            )
        return value


class PoseLMOptimizerConfig(BaseConfigSchema):
    """The calibration's pose-row optimizer when it is the Levenberg-Marquardt step (``name: pose_lm``)."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["pose_lm"] = Field(description="Selects nurec.utils.optim.PoseLM.")
    args: PoseLMOptimizerArgs = Field(default_factory=PoseLMOptimizerArgs, description="Step constants.")


class TrackOptimConfig(BaseConfigSchema):
    """Configuration for track-level optimization (track_albedo, track_scale)."""

    start_global_step: int = Field(default=0, description="Global training step at which this optimization begins.")
    optimizer: OptimizerConfig = Field(description="Optimizer config for this track parameter.")
    scheduler: SchedulerConfig | None = Field(default=None, description="Optional scheduler for this track parameter.")
