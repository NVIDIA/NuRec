# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On the GPU (skips without CUDA): the fused fold (one launch for every tracked layer, the kernel fold path) against
the torch fold (``ConvergenceTracker.fold_contribution``).

1. The inline opacity (``__fdiv_rn(1, __fadd_rn(1, expf(-x)))``) is bitwise ``torch.sigmoid``, NaN outputs
   included (both give the canonical CUDA NaN): by default on 2^22 float32 bit patterns covering every exponent of
   both signs (zeros, subnormals, infinities, quiet and signalling NaNs among them) and a random sample; on all 2^32
   bit patterns with ``NUREC_FULL_SIGMOID_SWEEP=1``.
2. One launch (``fold_layers_fused``) over the rest-phase shapes (background 1.85 M, road 227 k, rigids 83 k,
   deformables 69 k rows) and a 100 k-row case, over six steps: each layer's contribution average is bitwise the torch
   fold's (``fold_contribution`` with ``torch.sigmoid`` of the live density logits); int32, int64 and float32 radii
   (non-finite float radii outside the mask), both lerp branches, an unrendered layer, non-finite and extreme density
   logits. Density logits, masks and radii read through a row stride other than 1. More layers than one launch holds
   are split, and every refusal of nine layers comes before the first launch. The launch counts of both paths (and,
   printed, the GPU microseconds per step at the rest-phase and pre-cull shapes, with the L2 flushed before each timed
   call). The refusals.
3. The glue: two tracked runs of one fake CUDA system, the torch fold (``NUREC_TRACKER_FOLD=torch``) against the
   kernel fold, at 100 k and 1.85 M background rows, through a reorder between the optimiser step and the fold, a
   relocation, an addition and a strategy reorder: after every step the contribution averages and the tags are bitwise
   equal, and so are the decision and statistics of a real ``WarmupCull`` (background) that judges and ranks the rows
   by the tracking's contribution at its step. The steps without a refresh run the glue's ``after_step`` under
   ``torch.cuda.set_sync_debug_mode("error")``, so a host read-back in the per-step code fails the test. The preset's
   layers filter (road untracked between tracked layers) keeps the tracked layers' averages bitwise the unfiltered
   run's.

This file runs in CI on every GPU runner, so its default sizes are small. Two environment variables (set them with
``bazel test --test_env=NAME=1``) select the sizes the parity was first shown at:

- ``NUREC_FULL_SIGMOID_SWEEP=1``: the inline opacity on all 2^32 float32 bit patterns (64 chunks of 2^26, about
  1.5 GB of device memory per chunk) instead of the 2^22-pattern default.
- ``NUREC_FUSED_FOLD_FULL_SIZES=1``: the pre-cull timing profile at 4.19 M background rows (default 500 k) and the
  glue's large case at the rest-phase shapes, 1.85 M background rows (default 400 k).

Every comparison is bitwise at either size.
"""

from __future__ import annotations

import os

from collections.abc import Callable, Mapping
from typing import Any

import pytest
import torch

from torch import Tensor
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

import nurec.systems.convergence_tracking as tracking_module

from nurec.config.systems import ConvergenceTrackerConfig
from nurec.libs.convergence_tracker import bindings
from nurec.models.gaussians.strategies.warmup_cull import WarmupCull, WarmupCullSettings
from nurec.systems.convergence_testing import (
    FakeStrategy,
    FakeTrackedSystem,
    assert_bitwise,
    float_bits,
    strategy_config,
    tracker_config,
)
from nurec.systems.convergence_tracker import (
    FOLD_BACKEND_ENV,
    ConvergenceTracker,
    ConvergenceTrackerError,
    FusedFoldInput,
    fold_layers_fused,
)
from nurec.systems.convergence_tracking import build_convergence_tracking
from nurec.utils.tests import register_pytest_finalization_bypass


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused fold needs a CUDA device")

LAYERS = ("background", "road", "dynamic_rigids", "dynamic_deformables")
SHAPES: dict[str, tuple[int, ...]] = {
    "rest phase": (1_850_000, 227_000, 83_000, 69_000),
    "100k": (100_000, 1_000, 7, 1),
}
FULL_SIGMOID_SWEEP_ENV = "NUREC_FULL_SIGMOID_SWEEP"
FULL_SIZES_ENV = "NUREC_FUSED_FOLD_FULL_SIZES"


def _env_flag(name: str) -> bool:
    """An opt-in flag: unset, empty or 0 is off, 1 is on; anything else is refused (a typo must not run the default
    silently)."""
    value = os.environ.get(name, "")
    if value not in ("", "0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


FULL_SIZES = _env_flag(FULL_SIZES_ENV)
PRE_CULL_BACKGROUND = 4_190_000 if FULL_SIZES else 500_000
# The glue's large case: the rest-phase shapes with the full sizes, about a fifth of them by default.
GLUE_LARGE_ROWS: dict[str, int] = (
    {"background": 1_850_000, "road": 227_000, "dynamic_rigids": 83_000, "dynamic_deformables": 69_000}
    if FULL_SIZES
    else {"background": 400_000, "road": 50_000, "dynamic_rigids": 18_000, "dynamic_deformables": 15_000}
)
GLUE_SMALL_ROWS: dict[str, int] = {
    "background": 100_000,
    "road": 2_000,
    "dynamic_rigids": 1_000,
    "dynamic_deformables": 500,
}
RADIUS_TYPES = (torch.int32, torch.int64, torch.float32)
STEPS = 6
UNRENDERED_STEP = 3  # the last layer is not rendered at this step


def device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


# ----------------------------------------------------------------------------------------- tracker-level helpers
def _tracker(name: str, rows: int, window: int) -> ConvergenceTracker:
    config = ConvergenceTrackerConfig.model_validate({"enabled": True, "window_steps": window})
    return ConvergenceTracker(config, name, rows, 0, device())


def _densities(rows: int, generator: torch.Generator) -> Tensor:
    """Density logits (rows, 1) as the model holds them, with extreme and non-finite entries in the first rows."""
    values = 2.0 * torch.randn(rows, 1, generator=generator, device=device())
    specials = [float("nan"), float("inf"), -float("inf"), 100.0, -100.0, 1e4, -1e4, -0.0, 1e-40, 88.7, -88.7, 104.0]
    count = min(rows, len(specials))
    values[:count, 0] = torch.tensor(specials[:count], device=device())
    return values


def _render(
    rows: tuple[int, ...], radius_type: torch.dtype, generator: torch.Generator
) -> tuple[list[Tensor], list[Tensor]]:
    """One render's per-layer masks and radii: slices of one flat radii tensor and one flat mask, as the glue splits
    them. Float radii are non-finite on some rows outside the mask (the fold must zero them)."""
    dev = device()
    total = sum(rows)
    visible = torch.rand(total, generator=generator, device=dev) < 0.6
    if radius_type.is_floating_point:
        radii = 40.0 * torch.rand(total, generator=generator, device=dev)
        radii[torch.rand(total, generator=generator, device=dev) < 0.2] = 0.0
        outside = ~visible & (torch.rand(total, generator=generator, device=dev) < 0.3)
        radii = torch.where(outside, torch.full_like(radii, float("inf")), radii)
        radii[0] = float("nan")
    else:
        radii = torch.randint(0, 6, (total,), generator=generator, device=dev, dtype=radius_type)
    return list(torch.split(visible, list(rows))), list(torch.split(radii, list(rows)))


# --------------------------------------------------------------------------------- 1. the inline opacity
# Mantissas every exponent of both signs is swept with (zero: the zeros and infinities; one and the top: the smallest
# and largest subnormals and NaN payloads; the quiet bit alone and its neighbours), then random ones.
EDGE_MANTISSAS = (0, 1, 2, 3, 0x7FFFFF, 0x7FFFFE, 0x7FFFFD, 0x400000, 0x3FFFFF, 0x400001, 0x200000, 0x000800)
PER_EXPONENT = 6144  # 512 signs and exponents x 6144 = 3 x 2^20 structured patterns
RANDOM_PATTERNS = 1 << 20  # plus 2^20 uniformly random bit patterns: 2^22 in all
SAMPLE_CHUNK = 1 << 20


def _sampled_bit_patterns() -> Tensor:
    """The default sweep's 2^22 float32 bit patterns as int32: for each sign and each of the 256 exponents the edge
    mantissas and random ones, then uniformly random patterns (seeded)."""
    dev = device()
    generator = torch.Generator(device=dev).manual_seed(2026)
    signs_and_exponents = torch.arange(512, dtype=torch.int64, device=dev)  # bit 8 = sign, bits 0..7 = exponent
    mantissas = torch.randint(0, 1 << 23, (512, PER_EXPONENT), generator=generator, device=dev, dtype=torch.int64)
    mantissas[:, : len(EDGE_MANTISSAS)] = torch.tensor(EDGE_MANTISSAS, dtype=torch.int64, device=dev)
    structured = ((signs_and_exponents[:, None] << 23) | mantissas).reshape(-1)
    random = torch.randint(0, 1 << 32, (RANDOM_PATTERNS,), generator=generator, device=dev, dtype=torch.int64)
    bits = torch.cat([structured, random])
    return torch.where(bits >= 1 << 31, bits - (1 << 32), bits).to(torch.int32)


def _sigmoid_mismatches(logits: Tensor, out: Tensor) -> tuple[int, int]:
    """The inline opacity of ``logits`` into ``out`` against ``torch.sigmoid``: (NaN position mismatches, entries whose
    bits differ, NaN entries included)."""
    bindings.sigmoid(logits, out=out)
    expected = torch.sigmoid(logits)
    nan_mismatch = int((out.isnan() != expected.isnan()).sum())
    return nan_mismatch, int((float_bits(out) != float_bits(expected)).sum())


def test_the_inline_opacity_is_bitwise_torch_sigmoid_on_float32_bit_patterns() -> None:
    dev = device()
    nan_mismatch = 0
    differing = 0
    if _env_flag(FULL_SIGMOID_SWEEP_ENV):
        chunk = 1 << 26
        out = torch.empty(chunk, dtype=torch.float32, device=dev)
        for start in range(-(1 << 31), 1 << 31, chunk):
            logits = (
                torch.arange(start, start + chunk, dtype=torch.int64, device=dev).to(torch.int32).view(torch.float32)
            )
            nan, bits = _sigmoid_mismatches(logits, out)
            nan_mismatch, differing = nan_mismatch + nan, differing + bits
        swept = "all 2^32 float32 bit patterns"
    else:
        patterns = _sampled_bit_patterns()
        assert patterns.numel() == 1 << 22
        values = patterns.view(torch.float32)
        exponents = (patterns >> 23) & 0xFF
        assert torch.equal(torch.unique(exponents[patterns < 0]), torch.arange(256, device=dev))
        assert torch.equal(torch.unique(exponents[patterns >= 0]), torch.arange(256, device=dev))
        for wanted in (0x00000000, 0x80000000 - (1 << 32), 0x7F800000, 0xFF800000 - (1 << 32), 0x7FC00000, 0x7F800001):
            assert bool((patterns == wanted).any()), hex(wanted)  # +0, -0, +inf, -inf, quiet and signalling NaN
        subnormal = (exponents == 0) & ((patterns & 0x7FFFFF) != 0)
        assert bool((subnormal & (patterns < 0)).any()) and bool((subnormal & (patterns >= 0)).any())
        assert int(values.isnan().sum()) >= 2 * (PER_EXPONENT - 1)
        out = torch.empty(SAMPLE_CHUNK, dtype=torch.float32, device=dev)
        for start in range(0, patterns.numel(), SAMPLE_CHUNK):  # four chunks, as the full sweep's loop
            nan, bits = _sigmoid_mismatches(values[start : start + SAMPLE_CHUNK], out)
            nan_mismatch, differing = nan_mismatch + nan, differing + bits
        swept = f"2^22 float32 bit patterns (every exponent of both signs; {FULL_SIGMOID_SWEEP_ENV}=1 sweeps all 2^32)"
    assert nan_mismatch == 0 and differing == 0, (nan_mismatch, differing)
    print(f"inline opacity: bitwise torch.sigmoid, NaN bits included, on {swept}")


# --------------------------------------------------------------------------- 2. one launch, every layer
def _reference_step(
    step: int,
    trackers: list[ConvergenceTracker],
    densities: list[Tensor],
    visible: list[Tensor | None],
    radii: list[Tensor | None],
) -> None:
    """The torch fold (one sigmoid and one fold per layer; an unrendered layer as the glue folds it)."""
    for index, tracker in enumerate(trackers):
        mask, layer_radii = visible[index], radii[index]
        rows = tracker.rows
        if mask is None or layer_radii is None:
            mask = torch.zeros(rows, dtype=torch.bool, device=device())
            layer_radii = torch.zeros(rows, dtype=torch.float32, device=device())
        opacity = torch.sigmoid(densities[index]).reshape(-1)
        tracker.fold_contribution(step, mask, layer_radii, opacity)


def _fused_inputs(
    trackers: list[ConvergenceTracker],
    densities: list[Tensor],
    visible: list[Tensor | None],
    radii: list[Tensor | None],
) -> list[FusedFoldInput]:
    return [
        FusedFoldInput(tracker, visible[index], radii[index], densities[index].detach().reshape(-1))
        for index, tracker in enumerate(trackers)
    ]


@pytest.mark.parametrize("window", (4, 1))
@pytest.mark.parametrize("radius_type", RADIUS_TYPES)
@pytest.mark.parametrize("shape", list(SHAPES))
def test_one_launch_folds_every_layer_bitwise_the_torch_fold(shape: str, radius_type: torch.dtype, window: int) -> None:
    rows = SHAPES[shape]
    generator = torch.Generator(device=device()).manual_seed(4000 + window + sum(rows) % 997)
    densities = [_densities(count, generator) for count in rows]
    reference = [_tracker(name, count, window) for name, count in zip(LAYERS, rows)]
    fused = [_tracker(name, count, window) for name, count in zip(LAYERS, rows)]
    for step in range(1, STEPS + 1):
        masks, layer_radii = _render(rows, radius_type, generator)
        visible: list[Tensor | None] = list(masks)
        radii: list[Tensor | None] = list(layer_radii)
        if step == UNRENDERED_STEP:
            visible[-1] = radii[-1] = None
        for density in densities:  # an optimiser-like step of the live logits
            density.add_(0.1 * torch.randn(density.shape, generator=generator, device=device()))
        _reference_step(step, reference, densities, visible, radii)
        launches = fold_layers_fused(step, _fused_inputs(fused, densities, visible, radii))
        assert launches == 1
        for name, one, other in zip(LAYERS, fused, reference):
            assert_bitwise(f"{name} after step {step}", one.contribution_average(), other.contribution_average())
            assert one.updates_since_last_refresh == other.updates_since_last_refresh == step
    print(
        f"{shape}, {radius_type}, window {window}: one launch, bitwise over {STEPS} steps; NaN averages "
        f"{int(fused[0].contribution_average().isnan().sum())}"
    )


def test_more_layers_than_one_launch_holds_are_split_and_stay_bitwise() -> None:
    per_launch = bindings.fold_max_layers()
    assert per_launch == 8
    rows = tuple(1_000 + 37 * index for index in range(per_launch + 1))
    names = tuple(f"layer_{index}" for index in range(len(rows)))
    generator = torch.Generator(device=device()).manual_seed(77)
    densities = [_densities(count, generator) for count in rows]
    reference = [_tracker(name, count, 4) for name, count in zip(names, rows)]
    fused = [_tracker(name, count, 4) for name, count in zip(names, rows)]
    for step in range(1, 4):
        masks, layer_radii = _render(rows, torch.int32, generator)
        visible: list[Tensor | None] = list(masks)
        radii: list[Tensor | None] = list(layer_radii)
        _reference_step(step, reference, densities, visible, radii)
        launches = fold_layers_fused(step, _fused_inputs(fused, densities, visible, radii))
        assert launches == 2
        for one, other in zip(fused, reference):
            assert_bitwise(f"{one.layer} after step {step}", one.contribution_average(), other.contribution_average())


def test_the_fused_fold_refuses_what_it_cannot_fold() -> None:
    generator = torch.Generator(device=device()).manual_seed(5)
    rows = (100, 50)
    trackers = [_tracker(name, count, 4) for name, count in zip(LAYERS, rows)]
    densities = [_densities(count, generator) for count in rows]
    masks, layer_radii = _render(rows, torch.int32, generator)
    visible: list[Tensor | None] = list(masks)
    radii: list[Tensor | None] = list(layer_radii)

    def inputs(**changes: Any) -> list[FusedFoldInput]:
        built = _fused_inputs(trackers, densities, visible, radii)
        return [built[0]._replace(**changes), built[1]]

    with pytest.raises(ConvergenceTrackerError, match="radii differ in dtype"):
        fold_layers_fused(1, inputs(radii=layer_radii[0].to(torch.int64)))
    with pytest.raises(ConvergenceTrackerError, match="both given \\(rendered\\) or both None"):
        fold_layers_fused(1, inputs(radii=None))
    with pytest.raises(ConvergenceTrackerError, match="density_logit must be float32"):
        fold_layers_fused(1, inputs(density_logit=densities[0].reshape(-1).double()))
    with pytest.raises(ConvergenceTrackerError, match="density_logit has shape"):
        fold_layers_fused(1, inputs(density_logit=densities[0].reshape(-1)[:-1]))
    with pytest.raises(ConvergenceTrackerError, match="reads int32, int64 or float32 radii, got \\['torch.int16'\\]"):
        narrow = [
            built._replace(radii=None if built.radii is None else built.radii.to(torch.int16)) for built in inputs()
        ]
        fold_layers_fused(1, narrow)
    # The launch's own checks stay (the Python checks come first).
    with pytest.raises(RuntimeError, match="density_logit must be Float"):
        bindings.fold_layers(
            [visible[0]],
            [radii[0]],
            [densities[0].reshape(-1).double()],
            [trackers[0].contribution_average()],
            [0.5],
            mask_radii=False,
        )
    many = [_tracker(f"layer_{index}", 10, 4) for index in range(9)]
    with pytest.raises(RuntimeError, match="takes 1 to 8 layers per launch, got 9"):
        bindings.fold_layers(
            [None] * 9,
            [None] * 9,
            [torch.zeros(10, device=device())] * 9,
            [tracker.contribution_average() for tracker in many],
            [0.5] * 9,
            mask_radii=False,
        )
    # Nothing above folded anything; a good call folds; an older step is then refused.
    assert all(tracker.updates_since_last_refresh == 0 for tracker in trackers)
    fold_layers_fused(2, inputs())
    assert all(tracker.updates_since_last_refresh == 1 for tracker in trackers)
    with pytest.raises(ConvergenceTrackerError, match="update at step 2 after an update at step 2"):
        fold_layers_fused(2, inputs())


def _strided(values: Tensor, stride: int) -> Tensor:
    """``values`` (rows,) as every ``stride``-th entry of a larger tensor (the other entries hold junk the launch must
    not read)."""
    rows = values.shape[0]
    junk = torch.full((rows * stride,), 7, dtype=values.dtype, device=values.device)
    junk[::stride] = values
    view = junk[::stride]

    def as_bytes(tensor: Tensor) -> Tensor:  # a fresh unit-stride copy (a size-1 view keeps its stride)
        return torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device).copy_(tensor).view(torch.uint8)

    same_bytes = torch.equal(as_bytes(view), as_bytes(values))  # NaN entries compared by their bits
    assert view.stride(0) == stride and same_bytes
    return view


@pytest.mark.parametrize("radius_type", RADIUS_TYPES)
def test_strided_density_mask_and_radii_are_read_through_their_row_stride(radius_type: torch.dtype) -> None:
    """The launch reads the density logits, the mask and the radii through their row stride: every second (density),
    third (mask) and fourth (radii) entry of larger tensors, against the torch fold on contiguous copies, over three
    steps; bitwise."""
    rows = SHAPES["100k"]
    generator = torch.Generator(device=device()).manual_seed(321)
    densities = [_densities(count, generator) for count in rows]
    reference = [_tracker(name, count, 4) for name, count in zip(LAYERS, rows)]
    fused = [_tracker(name, count, 4) for name, count in zip(LAYERS, rows)]
    for step in range(1, 4):
        masks, layer_radii = _render(rows, radius_type, generator)
        visible: list[Tensor | None] = [mask.contiguous() for mask in masks]
        radii: list[Tensor | None] = [values.contiguous() for values in layer_radii]
        _reference_step(step, reference, densities, visible, radii)
        strided_inputs = [
            FusedFoldInput(
                tracker,
                _strided(masks[index], 3),
                _strided(layer_radii[index], 4),
                _strided(densities[index].reshape(-1), 2),
            )
            for index, tracker in enumerate(fused)
        ]
        assert fold_layers_fused(step, strided_inputs) == 1
        for name, one, other in zip(LAYERS, fused, reference):
            assert_bitwise(f"{name} after step {step}", one.contribution_average(), other.contribution_average())


def test_nine_layers_are_refused_before_the_first_launch() -> None:
    """A ninth layer's bad density logits or radius type is refused before the first of the two launches: the first
    eight layers are not folded; the good call then takes two launches and is bitwise."""
    rows = tuple(500 + 11 * index for index in range(9))
    names = tuple(f"layer_{index}" for index in range(len(rows)))
    generator = torch.Generator(device=device()).manual_seed(99)
    densities = [_densities(count, generator) for count in rows]
    reference = [_tracker(name, count, 4) for name, count in zip(names, rows)]
    fused = [_tracker(name, count, 4) for name, count in zip(names, rows)]
    masks, layer_radii = _render(rows, torch.int32, generator)
    visible: list[Tensor | None] = list(masks)
    radii: list[Tensor | None] = list(layer_radii)
    initial = [float_bits(tracker.contribution_average()) for tracker in fused]
    bad_densities = (
        (densities[8].reshape(-1).double(), "density_logit must be float32"),
        (torch.zeros(rows[8] + 1, device=device()), "density_logit has shape"),
    )
    for density, message in bad_densities:
        inputs = _fused_inputs(fused, densities, visible, radii)
        inputs[8] = inputs[8]._replace(density_logit=density)
        with pytest.raises(ConvergenceTrackerError, match=message):
            fold_layers_fused(1, inputs)
    with pytest.raises(ConvergenceTrackerError, match="reads int32, int64 or float32 radii"):
        short = [None if values is None else values.to(torch.int16) for values in radii]
        fold_layers_fused(1, _fused_inputs(fused, densities, visible, short))
    torch.cuda.synchronize()
    for tracker, before in zip(fused, initial):
        assert tracker.updates_since_last_refresh == 0
        assert torch.equal(float_bits(tracker.contribution_average()), before), tracker.layer
    _reference_step(1, reference, densities, visible, radii)
    assert fold_layers_fused(1, _fused_inputs(fused, densities, visible, radii)) == 2
    for one, other in zip(fused, reference):
        assert_bitwise(one.layer, one.contribution_average(), other.contribution_average())


# ------------------------------------------------------------------------------ launches and microseconds
@pytest.fixture(scope="module")
def bypass_profiler_finalization() -> None:
    # CUPTI callbacks can outlive Kineto's static state after the profiler tests finish.
    register_pytest_finalization_bypass()


def _device_operations(action: Callable[[], object]) -> list[str]:
    action()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        action()
        torch.cuda.synchronize()
    names = [
        event.name
        for event in prof.events()
        if event.device_type == DeviceType.CUDA and "sync" not in event.name.lower()
    ]
    if not names:
        raise RuntimeError("torch.profiler recorded no CUDA activity (is CUPTI available in this build?)")
    return names


def _microseconds(action: Callable[[], object], repeats: int = 50) -> float:
    """GPU microseconds of one call, the L2 flushed before each timed call (a 512 MB write)."""
    flush = torch.empty(128 << 20, dtype=torch.float32, device=device())
    action()
    total_ms = 0.0
    for _ in range(repeats):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        action()
        end.record()
        torch.cuda.synchronize()
        total_ms += start.elapsed_time(end)
    return 1000.0 * total_ms / repeats


@pytest.mark.usefixtures("bypass_profiler_finalization")
@pytest.mark.parametrize("phase", ("rest", "pre-cull"))
def test_the_fused_fold_is_one_launch_per_step_and_the_torch_fold_many(phase: str) -> None:
    rows = SHAPES["rest phase"] if phase == "rest" else (PRE_CULL_BACKGROUND, *SHAPES["rest phase"][1:])
    generator = torch.Generator(device=device()).manual_seed(9)
    densities = [_densities(count, generator) for count in rows]
    masks, layer_radii = _render(rows, torch.int32, generator)
    visible: list[Tensor | None] = list(masks)
    radii: list[Tensor | None] = list(layer_radii)
    reference = [_tracker(name, count, 4) for name, count in zip(LAYERS, rows)]
    fused = [_tracker(name, count, 4) for name, count in zip(LAYERS, rows)]
    steps = iter(range(1, 10_000))

    def default_path() -> None:
        _reference_step(next(steps), reference, densities, visible, radii)

    fused_steps = iter(range(1, 10_000))

    def fused_path() -> None:
        fold_layers_fused(next(fused_steps), _fused_inputs(fused, densities, visible, radii))

    default_ops, fused_ops = _device_operations(default_path), _device_operations(fused_path)
    assert len(fused_ops) == 1, fused_ops
    assert len(default_ops) >= 2 * len(LAYERS), default_ops
    default_us, fused_us = _microseconds(default_path), _microseconds(fused_path)
    print(
        f"{phase} ({', '.join(f'{count:,}' for count in rows)} rows): torch fold {len(default_ops)} device "
        f"operations {default_us:.1f} us per step; fused {len(fused_ops)} launch {fused_us:.1f} us per step (L2 "
        "flushed); "
        f"torch fold operations: {sorted(set(default_ops))}"
    )


# ------------------------------------------------------------------------------------------------ 3. the glue
CULL_LAYERS = ("background",)
CULL_STEP = 9
LAST_STEP = 9
REFRESH_STEPS = 2


def _strategy(keep_n: int) -> tuple[FakeStrategy, WarmupCull]:
    """The fake strategy with the warm-up cull of the background in its config, and a live ``WarmupCull`` that decides
    at step 9 from the tracking's contribution."""
    block = {"enabled": True, "layers": list(CULL_LAYERS), "cull_step": CULL_STEP, "keep_n": keep_n}
    cull = WarmupCull(
        WarmupCullSettings(layers=CULL_LAYERS, cull_step=CULL_STEP, raw_cull_step=CULL_STEP, keep_n=keep_n)
    )
    return FakeStrategy(strategy_config(block)), cull


def _row_moves(system: FakeTrackedSystem) -> dict[int, tuple[Callable[[], None] | None, Callable[[], None] | None]]:
    """Per step, the (before-fold, strategy) row moves: a reorder of the background between the optimiser step and the
    fold at 3 (the checkpoint's sort), a relocation of the background at 4, an addition of
    road children at 6, a strategy reorder of the background at 7."""

    def reorder() -> None:
        system.reorder("background")

    def relocate() -> None:
        system.relocate("background", 4, drop_share=0.1)

    def add() -> None:
        system.add(("background", "road"), 6, {"road": [0, 1, 1]})

    return {3: (reorder, None), 4: (None, relocate), 6: (None, add), 7: (None, reorder)}


def _run(
    rows: Mapping[str, int], *, kernel: bool, monkeypatch: pytest.MonkeyPatch, layers: tuple[str, ...] | None = None
) -> dict[str, Any]:
    """One tracked run of LAST_STEP steps with the cull deciding at 9 from the tracking's contribution; the readings.
    The steps without a refresh run ``after_step`` under ``torch.cuda.set_sync_debug_mode("error")``."""

    monkeypatch.setattr(tracking_module, "MCMCStrategy", FakeStrategy)
    if kernel:
        monkeypatch.delenv(FOLD_BACKEND_ENV, raising=False)
    else:
        monkeypatch.setenv(FOLD_BACKEND_ENV, "torch")
    strategy, cull = _strategy(rows["background"] // 2)
    system = FakeTrackedSystem(rows, device=device(), seed=17, strategy=strategy)
    filtered: dict[str, Any] = {} if layers is None else {"layers": layers, "donor_layers": layers}
    system.config_block = tracker_config(
        refresh_steps=REFRESH_STEPS,
        window_steps=4,
        warmup_steps=2,
        donor_from_step=4,
        donor_exclude_rules=[{"low_contribution": True}],
        **filtered,
    )
    tracking = build_convergence_tracking(system, system.config_block)
    assert tracking.fold_backend == ("kernel" if kernel else "torch")
    provider = tracking.contribution
    moves = _row_moves(system)
    averages: list[dict[str, Tensor]] = []
    tags: list[dict[str, Tensor]] = []
    decided: dict[str, Any] = {}
    guarded: list[int] = []
    for step in range(1, LAST_STEP + 1):
        before_fold, strategy_work = moves.get(step, (None, None))
        system.render()
        tracking.before_optimizer_step()
        for layer in system.rendered:
            tracking.note_layer_visibility(layer, system.visible[layer])
        system.optimiser_step()
        system.step = step
        if before_fold is not None:
            before_fold()
        if step % REFRESH_STEPS != 0 and step != LAST_STEP:
            # The per-step glue promises device-only work: any host read-back (an .item(), an int() of a tensor, a
            # boolean-mask index) raises here instead of stalling every training step unnoticed.
            previous = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                tracking.after_step(step)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
            guarded.append(step)
        else:
            tracking.after_step(step)
        if strategy_work is not None:
            strategy_work()
        if cull.is_cull_step(step):
            values = provider("background")
            assert values is not None
            keep, judged, stats = cull.decide("background", system.layer_rows("background"), values)
            decided = {"keep": keep, "judged": judged, "stats": stats}
            cull.mark_culled()
        tracking.after_strategy(step)
        averages.append(
            {layer: float_bits(tracking.tracker(layer).contribution_average()) for layer in tracking.layers}
        )
        tags.append({layer: tracking.tracker(layer).tags() for layer in tracking.layers})
    tracking.close(LAST_STEP)
    return {
        "averages": averages,
        "tags": tags,
        "decided": decided,
        "launches": tracking.fused_launches,
        "sync_guarded_steps": guarded,
        "tracked_layers": tracking.layers,
    }


def _assert_same_run(one: dict[str, Any], other: dict[str, Any], layers: tuple[str, ...]) -> None:
    for step, (first, second) in enumerate(zip(one["averages"], other["averages"], strict=True), start=1):
        for layer in layers:
            assert torch.equal(first[layer], second[layer]), (step, layer)
    for step, (first, second) in enumerate(zip(one["tags"], other["tags"], strict=True), start=1):
        for layer in layers:
            assert torch.equal(first[layer], second[layer]), (step, layer)
    assert torch.equal(one["decided"]["keep"], other["decided"]["keep"])
    assert torch.equal(one["decided"]["judged"], other["decided"]["judged"])
    assert one["decided"]["stats"] == other["decided"]["stats"]


@pytest.mark.parametrize("size", ("small", "large"))
def test_the_kernel_glue_keeps_the_averages_tags_and_the_culls_decision_bitwise(
    monkeypatch: pytest.MonkeyPatch, size: str
) -> None:
    """The large case is the rest-phase shapes with NUREC_FUSED_FOLD_FULL_SIZES=1, about a fifth of them by default."""
    rows = dict(GLUE_SMALL_ROWS if size == "small" else GLUE_LARGE_ROWS)
    torch_run = _run(rows, kernel=False, monkeypatch=monkeypatch)
    kernel_run = _run(rows, kernel=True, monkeypatch=monkeypatch)
    _assert_same_run(torch_run, kernel_run, LAYERS)
    stats = torch_run["decided"]["stats"]
    assert 0 < int(torch_run["decided"]["keep"].sum()) < rows["background"]
    assert stats["judged"] > stats["rows_after"] == rows["background"] // 2, stats
    assert kernel_run["launches"] == LAST_STEP and torch_run["launches"] == 0
    # Steps 1, 3, 5 and 7 fold only; step 3 follows a reorder, step 5 a relocation and step 7 precedes a reorder.
    assert torch_run["sync_guarded_steps"] == kernel_run["sync_guarded_steps"] == [1, 3, 5, 7]


def test_the_kernel_glue_with_road_untracked_between_tracked_layers_keeps_their_averages_bitwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preset's layers filter (background, dynamic_rigids, dynamic_deformables; road, untracked, renders between
    background and dynamic_rigids) on the kernel fold: every tracked layer's contribution average and tags and the
    cull's decision are bitwise the unfiltered run's at every step. A radii split over the tracked layers only would
    hand each dynamic layer the radii of road's rows."""

    rows = dict(GLUE_SMALL_ROWS)
    tracked = ("background", "dynamic_rigids", "dynamic_deformables")
    everything = _run(rows, kernel=True, monkeypatch=monkeypatch)
    filtered = _run(rows, kernel=True, monkeypatch=monkeypatch, layers=tracked)
    assert everything["tracked_layers"] == LAYERS and filtered["tracked_layers"] == tracked
    _assert_same_run(everything, filtered, tracked)
