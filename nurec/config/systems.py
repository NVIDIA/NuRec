# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

from collections.abc import Iterable
from typing import Any, Literal, Optional, Self, Tuple

from pydantic import ConfigDict, StrictInt, model_validator

from nurec.config.base_schema import BaseConfigSchema, Field


class PrecomputeExtraSignalsConfig(BaseConfigSchema):
    enabled: bool = False
    sample_every_n_frames: int = 0
    n_rays_per_frame: int = 0


class SystemTestConfig(BaseConfigSchema):
    save_results: bool = False
    save_inputs: bool = False
    save_videos: bool = False
    save_stats: bool = False
    save_metrics_parquet: bool = False
    save_extra_signals: bool = False
    separate_val_dir_per_step: bool = Field(
        default=False,
        description="When true, validation outputs are saved to a separate subdirectory per global step "
        "(e.g. val/000200/), preventing overwrites across epochs during trainval.",
    )
    use_camera_name_dirs: bool = False
    frame_naming: Literal["batch-index", "frame-end-timestamp"] = "batch-index"
    precompute_extra_signals: PrecomputeExtraSignalsConfig = Field(default_factory=PrecomputeExtraSignalsConfig)
    video_fps: int
    track_ply: Any
    track_orbit: Any
    track_rotation: Any
    background_removal: Any
    val_render_selected_nodes: Any
    metrics: Any


class SaveRendersConfig(BaseConfigSchema):
    enabled: bool = False
    root: Tuple[float, float, float] = Field(default=(0, 0, 0))
    look_dir: Tuple[float, float, float] = Field(default=(1, 0, 0))
    up_dir: Tuple[float, float, float] = Field(default=(0, 0, 1))
    radius: float = Field(default=0.04)


class FloatingPointFilterConfig(BaseConfigSchema):
    enabled: bool = False
    threshold: float = Field(default=0.02)
    # Source of the ray neighbourhood for the distance-gradient filter:
    #   "rangeview"  — 2D range-view image (structured lidar only; the original path).
    #   "angle"      — sensor-agnostic: bin sensor-frame ELEVATION into rows, sort azimuth within a
    #                  row, gradient along azimuth. Fits discrete-ring lidars and model-free
    #                  unstructured lidar; needs elevation rows separable in elevation.
    neighbor_source: Literal["rangeview", "angle"] = "rangeview"
    # Angle-path only.
    #   elevation_resolution_deg: elevation row (scanline) spacing. None => rings are auto-labelled
    #     from the elevation gaps; RAISES if the rings are not separable in elevation (interleaved-
    #     elevation sensors like ET30X) -- set it explicitly (~FOV_el / n_beams) there.
    #   azimuth_max_gap_deg: max azimuth gap for two rays to count as neighbours (skips scan holes).
    #     None => auto (3x the native azimuth spacing).
    elevation_resolution_deg: Optional[float] = None
    azimuth_max_gap_deg: Optional[float] = None


class LidarEvaluatorTestConfig(BaseConfigSchema):
    raydrop_threshold: float
    opacity_threshold: float = Field(
        default=0.0,
        description="Drop predicted lidar returns whose accumulated opacity is <= this value, "
        "applied before metric computation and visualization export (mirrors the gRPC "
        "SensorSim rendering path, see nurec/render/render.py). Range [0, 1]; 0 disables it.",
    )
    ROI: Any
    save_renders: SaveRendersConfig = Field(default_factory=SaveRendersConfig)
    floating_point_filter: FloatingPointFilterConfig = Field(default_factory=FloatingPointFilterConfig)


class LidarSystemTestConfig(SystemTestConfig):
    lidar: LidarEvaluatorTestConfig


class RecordTimingsConfig(BaseConfigSchema):
    train_interval: int
    val_interval: int


class RecordQualityMetricsConfig(BaseConfigSchema):
    psnr_interval: int


class BaseSystemConfig(BaseConfigSchema):
    """
    Collect config options common to all systems.

    NOTE: this may interfere with how docs for subclasses are rendered (we'd like them to list
    all properties each time) - in that case we will want to get rid of this class.
    """

    max_split_size_mb: Optional[int] = Field(
        default=None,
        description="Read docs before using: https://pytorch.org/docs/stable/notes/cuda.html#environment-variables",
    )

    save_logger: bool

    warmup_steps: int

    test: SystemTestConfig

    optimizer: Optional[Any] = None
    optimizers: Optional[list[Any]] = None


class TagDonorRule(BaseConfigSchema):
    """One exclusion rule of the tag donor gate (``convergence_tracker.donor_exclude_rules``).

    A live row (activated opacity above ``dead_opacity`` at the tracker's last refresh) whose low-contribution bit
    matches the rule is not a donor for MCMC relocation or addition; a row matching ANY rule is excluded. Dead rows are
    never matched: they are never donors already.
    """

    model_config = ConfigDict(extra="forbid")

    low_contribution: Optional[bool] = Field(
        default=None,
        strict=True,
        description=(
            "True = the rows carrying the low-contribution bit, False = the live rows without it. Must be set: a rule "
            "without it would exclude every live row."
        ),
    )

    @model_validator(mode="after")
    def _validate_rule(self) -> "TagDonorRule":
        if self.low_contribution is None:
            raise ValueError(
                "convergence_tracker.donor_exclude_rules: a rule sets no filter, so it would exclude every live row "
                "from the donor pool; set low_contribution."
            )
        return self


class ConvergenceTrackerConfig(BaseConfigSchema):
    """Per-row render contribution of the Gaussian layers, tracked during training for the warm-up cull and the tag
    donor gate.

    Every optimiser update folds each row's render contribution (activated opacity x projected radius squared x
    visible) into a running average with a half-life of ``window_steps`` updates; the warm-up cull
    (``model.strategy.warmup_cull``) ranks rows by it. Every ``refresh_steps`` the tracker writes a one-byte tag per
    row: the live bit (activated opacity above ``dead_opacity``) and the low-contribution bit (a live row past its
    warm-up whose average is at or below the layer's ``contribution_low_quantile``). The tag donor gate
    (``donor_from_step``) leaves the rows matching ``donor_exclude_rules`` out of the MCMC strategy's relocation and
    addition donor pools.

    Disabled by default; while ``enabled`` is false nothing is constructed and no training step runs any of this code.
    Unknown keys are refused, so a misspelled override fails at parse time instead of leaving a setting at its
    default. All step counts are global steps as the trainer reports them (after ``training_step_scaling_factor``).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        strict=True,
        description="Track the per-row contribution. Everything below is inert while false.",
    )
    refresh_steps: int = Field(
        default=250,
        strict=True,
        ge=1,
        description="Tags are refreshed every N global steps.",
    )
    window_steps: int = Field(
        default=100,
        strict=True,
        ge=1,
        description=(
            "Half-life of the contribution running average, in optimiser updates: alpha = 1 - 2**(-1/window_steps), "
            "so an update window_steps ago weighs half as much as the latest."
        ),
    )
    warmup_steps: int = Field(
        default=500,
        strict=True,
        ge=1,
        description=(
            "A row younger than this many steps since its birth never carries the low-contribution bit and is left "
            "out of the population its cut is taken over. At least refresh_steps."
        ),
    )
    dead_opacity: float = Field(
        default=0.005,
        gt=0.0,
        lt=1.0,
        allow_inf_nan=False,
        description=(
            "The MCMC opacity floor: a row whose activated opacity is at or below it at a refresh is dead (no live "
            "bit, never low-contribution, never matched by a donor rule)."
        ),
    )
    contribution_low_quantile: float = Field(
        default=0.25,
        gt=0.0,
        lt=1.0,
        allow_inf_nan=False,
        description=(
            "Live rows past their warm-up whose contribution running average is at or below this quantile of the "
            "layer's live rows past their warm-up carry the low-contribution bit at a refresh."
        ),
    )
    donor_from_step: Optional[StrictInt] = Field(
        default=None,
        description=(
            "The tag donor gate: from this global step on, rows of a donor layer whose tag matches any "
            "donor_exclude_rules entry are not donors for MCMC relocation or addition. None (the default) builds "
            "nothing. At least warmup_steps + refresh_steps: before that no row can carry the low-contribution bit."
        ),
    )
    donor_exclude_rules: tuple[TagDonorRule, ...] = Field(
        default=(),
        description=(
            "The donor gate's exclusion rules (a row matching ANY is excluded); at least one with donor_from_step, "
            "none without it."
        ),
    )
    donor_layers: Optional[tuple[str, ...]] = Field(
        default=None,
        description=(
            "The layers the donor gate acts on; None = every tracked layer (refused together with layers: name them "
            "explicitly then). Each must be sampled by the strategy's shared or own-pool relocation and addition (not "
            "excluded, not same-track). A name that is not a layer id of model.layers is refused when parsing the "
            "config; a named layer of model.layers that this clip does not build (a clip without pedestrian or "
            "vehicle tracks has no dynamic layer for them) is skipped with a warning; at least one named layer must "
            "be built."
        ),
    )
    donor_min_pool_share: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "When excluding would leave fewer than this share of a layer's live rows eligible as donors, the "
            "exclusion is skipped for that pass (counted as skipped); the pool is never empty. A value other than the "
            "default without donor_from_step is refused."
        ),
    )
    layers: Optional[tuple[str, ...]] = Field(
        default=None,
        description=(
            "The Gaussian layers the tracker tracks, kept in the model's order; None (the default) = every layer. An "
            "untracked layer gets no per-step fold and no refresh. Refused when parsing the config: a name that is "
            "not a layer id of model.layers (a misspelling); with the donor gate on (donor_from_step), donor_layers "
            "left None (name the gated layers explicitly), a donor_layers entry missing from this list, or (when "
            "training) a layer the warm-up cull ranks left untracked. Refused when training starts: no named layer "
            "built. Skipped with a warning when training starts: a named layer of model.layers that "
            "this clip does not build (a clip without pedestrian or vehicle tracks has no dynamic layer for them)."
        ),
    )

    @model_validator(mode="after")
    def _validate_warmup(self) -> "ConvergenceTrackerConfig":
        # A row is judged at the first refresh past its warm-up; with a warm-up shorter than one refresh window a row
        # born just before a refresh would be judged on an average that has seen only a few of its updates.
        if self.warmup_steps < self.refresh_steps:
            raise ValueError(
                f"convergence_tracker.warmup_steps ({self.warmup_steps}) must be at least refresh_steps "
                f"({self.refresh_steps})."
            )
        return self

    @model_validator(mode="after")
    def _validate_donor_gate(self) -> "ConvergenceTrackerConfig":
        if self.donor_from_step is not None:
            earliest = self.warmup_steps + self.refresh_steps
            if self.donor_from_step < earliest:
                raise ValueError(
                    f"convergence_tracker.donor_from_step ({self.donor_from_step}) must be at least warmup_steps + "
                    f"refresh_steps ({earliest}): no row carries the low-contribution bit before."
                )
            if not self.donor_exclude_rules:
                raise ValueError("convergence_tracker.donor_from_step is set but donor_exclude_rules is empty.")
        else:
            if self.donor_exclude_rules:
                raise ValueError(
                    "convergence_tracker.donor_exclude_rules is set but donor_from_step is not: the rules would never "
                    "act."
                )
            if self.donor_layers is not None:
                raise ValueError(
                    "convergence_tracker.donor_layers is set but donor_from_step is not: the gate would never act."
                )
            default_share = type(self).model_fields["donor_min_pool_share"].default
            if self.donor_min_pool_share != default_share:
                raise ValueError(
                    f"convergence_tracker.donor_min_pool_share is set to {self.donor_min_pool_share} (default "
                    f"{default_share}) but donor_from_step is not: the gate would never act."
                )
        if self.donor_layers is not None and (
            not self.donor_layers or len(set(self.donor_layers)) != len(self.donor_layers)
        ):
            raise ValueError(
                f"convergence_tracker.donor_layers must be None or non-empty with no duplicates, got "
                f"{list(self.donor_layers)}."
            )
        return self

    @model_validator(mode="after")
    def _validate_layers(self) -> "ConvergenceTrackerConfig":
        if self.layers is None:
            return self
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError(
                f"convergence_tracker.layers must be None or non-empty with no duplicates, got {list(self.layers)}."
            )
        if self.donor_from_step is not None and self.donor_layers is None:
            raise ValueError(
                f"convergence_tracker.layers ({list(self.layers)}) is set and the donor gate is on "
                f"(donor_from_step {self.donor_from_step}) with donor_layers None, which would gate the tracked "
                "layers only; set convergence_tracker.donor_layers to the layers the gate acts on."
            )
        if self.donor_layers is not None:
            untracked = [layer for layer in self.donor_layers if layer not in self.layers]
            if untracked:
                raise ValueError(
                    f"convergence_tracker.donor_layers names {untracked}, which convergence_tracker.layers "
                    f"({list(self.layers)}) leaves untracked."
                )
        return self


def check_tracker_layer_names(tracker: ConvergenceTrackerConfig, model_layer_ids: Iterable[str]) -> None:
    """Refuse a name in ``convergence_tracker.layers`` or ``donor_layers`` that is not a layer id of the model config
    (``model.layers``), so a misspelling fails when the config is parsed. A layer id of the model config that a clip does
    not build is not refused here: training skips it with a warning (one preset serves clips with and without dynamic
    tracks). Called by the full config, which holds both the system and the model."""

    known = list(model_layer_ids)
    for leaf in ("layers", "donor_layers"):
        named: Optional[tuple[str, ...]] = getattr(tracker, leaf)
        if named is None:
            continue
        unknown = [layer for layer in named if layer not in known]
        if unknown:
            raise ValueError(
                f"system.convergence_tracker.{leaf} names {unknown}, which are not layer ids of model.layers "
                f"({sorted(known)})."
            )


class BaseGaussiansSystemConfig(BaseSystemConfig):
    scheduler: Optional[Any] = Field(
        default=None,
        description="Examples: SequentialLR, ChainedScheduler",
    )
    record_timings: RecordTimingsConfig = Field(description="Controls the frequency of log timing.")
    record_quality_metrics: RecordQualityMetricsConfig = Field(
        description="Controls the frequency of quality metrics recording."
    )

    collect_garbage_mem_usage: Optional[float] = Field(
        default=None,
        description=(
            "Collect garbage and empty cache when this process's PyTorch reserved memory exceeds this fraction "
            "of free GPU memory plus its reservation (0.0-1.0). Checks are periodic and cannot guarantee headroom."
        ),
    )
    collect_garbage_min_free_bytes: int = Field(
        default=1024**3,
        ge=0,
        description=(
            "At scheduled checks when collect_garbage_mem_usage is set, also collect when free GPU memory "
            "is at or below this many bytes (default 1 GiB) or the process budget is zero. "
            "Use ++system.collect_garbage_min_free_bytes=0 to disable the floor only."
        ),
    )
    collect_garbage_check_interval: int = Field(
        default=10000,
        description="Check GPU memory usage every N global steps (to reduce overhead)",
    )
    convergence_tracker: ConvergenceTrackerConfig = Field(
        default_factory=ConvergenceTrackerConfig,
        description=(
            "Per-row convergence tags refreshed during training, read by the warm-up cull (its contribution "
            "average) and the tag donor gate. Disabled by default, so configs that do not opt in keep their behavior."
        ),
    )
    training_scale_cap_by_layer_m: dict[str, float] = Field(
        default_factory=dict,
        description="Optional per-layer projected-optimizer caps on activated Gaussian scale axes during training.",
    )

    @model_validator(mode="after")
    def _validate_training_scale_cap_configuration(self) -> Self:
        invalid_caps = {
            layer_id: cap_m
            for layer_id, cap_m in self.training_scale_cap_by_layer_m.items()
            if not math.isfinite(cap_m) or cap_m <= 0.0
        }
        if invalid_caps:
            raise ValueError(f"training_scale_cap_by_layer_m values must be finite and positive: {invalid_caps}")
        return self


class GaussiansSystemConfig(BaseGaussiansSystemConfig):
    name: Literal["gaussians-system"]
    test: LidarSystemTestConfig
