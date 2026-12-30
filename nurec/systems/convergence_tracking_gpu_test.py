# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The convergence tracker inside real 60-step trainings of the small clip, on the GPU (skips without CUDA).

Trainings through the ``nurec.run.main`` entry point (the same invocation as ``nurec/run/main_test.py``), static
layers, the MCMC strategy, SelectiveAdam, the config's own ``model.renderer.absgrad`` (false; the tracker asks the
camera renderer to keep its meta itself) and seed 42:

1. the block on with relocation and addition every 20 steps from step 10 (so the trackers follow the real strategy's
   row events), refresh every 20 steps: right after every ``after_strategy`` each tracker holds its layer's rows; after
   every refresh the low-contribution bit sits only on live rows past their warm-up; the rows born by relocation and
   addition carry their event's step as their birth step, and at least one exists.
2. the block on and off, without densification events (their sampling would amplify any float nondeterminism of the
   backward pass): the final checkpoint's positions per layer must match up to the fixture's own run-to-run envelope
   (RMS and 99.9th-percentile per-row difference, sorted-x RMS, mean shift; floor ``POSITION_ATOL``).
3. the tag donor gate: at every relocation and addition after the gate acts, no row the gate excluded (its mask at
   the event, read in the tracker's row listener before it carries the rows) is a source or a parent.
4. the warm-up cull ranked by the tracker's contribution average, checked right after
   the cull on the real layer, its optimizer state and the tracker, and at the end of the run.
5. car2sim_15k's tracker block as a whole (parsed from the preset, steps scaled down) with its warm-up cull on the
   kernel fold: the cull keeps ``keep_n`` rows at its step.

Receipts with every number read are written to ``$TEST_UNDECLARED_OUTPUTS_DIR``.
"""

from __future__ import annotations

import gc
import json
import os
import shutil

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from click.testing import CliRunner
from python.runfiles import runfiles
from torch import Tensor

from nurec.config.model import MCMCStrategyConfig
from nurec.config.parse import parse_typed_config
from nurec.models.gaussians.gaussians_model import BaseGaussianModel
from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCRowRelocation, MCMCStrategy
from nurec.run.main import main
from nurec.systems.convergence_tracker import CONTRIBUTION_LOW_BIT, LIVE_BIT
from nurec.systems.convergence_tracking import CONVERGENCE_TRACKER_CHECKPOINT_KEY, ConvergenceTracking
from nurec.systems.gaussians import GaussiansSystem


RUNFILES = runfiles.Create()
SEED = 42
STEPS = 60
REFRESH = 20
# Two trainings with the same seed differ on this fixture by far more than float noise (atomics in the rasteriser's
# backward pass change the sums, and the row order follows), so the identity test judges the tracked run against the
# envelope three plain runs span (ENVELOPE_FACTOR); the tolerance below is only the floor.
POSITION_ATOL = 1e-5
# The tracked run may differ from a plain run by at most this factor of the most two plain runs differ by.
ENVELOPE_FACTOR = 3.0
# the identity test's judged measures of the final positions (see test_the_tracker_does_not_change_training)
JUDGED_MEASURES = ("rms_difference", "p999_difference", "sorted_x_rms_difference", "mean_position_shift")

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _dataset_argument() -> str:
    path = RUNFILES.Rlocation("test_data_ncore_v4/clipgt-9048443e-c482-4228-8326-5b3dff3be711.json")
    if path is None or not Path(path).exists():
        raise AssertionError(f"test dataset not found at {path}; this is a runfiles problem, not the code under test")
    return f'dataset.path="{path}"'


def _outputs_dir() -> Path:
    directory = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


CONFIG_NAME = "apps/AV/NV/3dgut_static_mcmc"


def _arguments(out_root: Path, run_id: str, extra: list[str], *, optimizer: str = "selective_adam") -> list[str]:
    """The Hydra arguments of one training (without ``--config-name``); *optimizer* names the Gaussian layers'
    optimizer (SelectiveAdam with its visibility masking, or ``fused_adam``)."""
    selective = "true" if optimizer == "selective_adam" else "false"
    return [
        _dataset_argument(),
        f"dataset.n_samples_per_epoch={STEPS}",
        "dataset.n_train_sample_lidar_rays=10",
        "dataset.lidar_ids=[lidar_gt_top_p128]",
        "dataset.camera_ids=[camera_front_wide_120fov]",
        "dataset.samplers.batch_sampler.camera_pixel_sampler.subsample=2",
        "trainer.max_epochs=1",
        f"++model.gaussian_optimizer_name={optimizer}",
        f"++model.gaussian_density_optimizer_name={optimizer}",
        f"++model.gaussian_scale_optimizer_name={optimizer}",
        f"++model.gaussian_selective={selective}",
        f"++seed={SEED}",
        "mode=train",
        f"out_dir={out_root}",
        "logger=dummy",
        f"logger.run_id={run_id}",
        *extra,
    ]


def _train(out_root: Path, run_id: str, extra: list[str], *, optimizer: str = "selective_adam") -> Path:
    arguments = [f"--config-name={CONFIG_NAME}", *_arguments(out_root, run_id, extra, optimizer=optimizer)]
    # Release unreachable CUDA owners from prior runs before new loader workers fork.
    gc.collect()
    result = CliRunner().invoke(main, arguments, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    checkpoint = out_root / run_id / "checkpoints" / "last.ckpt"
    assert checkpoint.is_file(), f"no checkpoint at {checkpoint}"
    return checkpoint


EVENTS = [
    "model.strategy.relocate.start_iteration=10",
    "model.strategy.relocate.frequency=20",
    "model.strategy.add.start_iteration=10",
    "model.strategy.add.frequency=20",
]


def _tracker_block(*, events: bool) -> list[str]:
    block = [
        "++system.convergence_tracker.enabled=true",
        f"++system.convergence_tracker.refresh_steps={REFRESH}",
        f"++system.convergence_tracker.warmup_steps={REFRESH}",
    ]
    return block + (EVENTS if events else [])


def _state_dict(checkpoint: Path) -> dict[str, torch.Tensor]:
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state: dict[str, torch.Tensor] = loaded["state_dict"]
    return state


def test_the_trainings_overrides_parse_into_the_intended_config() -> None:
    """CPU only: the Hydra arguments of run 1 give the tracker block, absgrad, SelectiveAdam and the event schedule;
    absgrad stays the recipe's (off), and nothing the factory refuses (the fixed camera render, controller
    distillation) is on."""

    config = parse_typed_config(
        CONFIG_NAME, _arguments(Path(os.environ["TEST_TMPDIR"]) / "parse", "parse", _tracker_block(events=True))
    )
    block = config.system.convergence_tracker
    assert block.enabled and block.refresh_steps == REFRESH and block.warmup_steps == REFRESH
    assert config.model.renderer.absgrad is False and config.model.renderer.packed is False
    assert config.fixed_camera_render.enabled is False
    for post_processing in (config.model.post_processing or {}).values():
        assert getattr(post_processing, "controller_distillation_steps", 0) == 0
    assert config.model.gaussian_optimizer_name == "selective_adam"
    strategy = config.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig)
    assert strategy.relocate.start_iteration == 10 and strategy.add.frequency == 20
    assert config.dataset.n_samples_per_epoch == STEPS and config.seed == SEED


@requires_cuda
def test_the_tracker_trains_without_selective_adam(monkeypatch: pytest.MonkeyPatch) -> None:
    """With fused Adam no layer reads SelectiveAdam's mask, yet the system builds the visibility union for the
    tracker, so every step hands every rendered layer's slice to it, and it folds (some rows get a non-zero average
    and, at a refresh, the low-contribution bit)."""
    handed: list[tuple[int, tuple[str, ...]]] = []
    averaged: list[bool] = []
    low: list[int] = []
    original_after_step = ConvergenceTracking.after_step
    original_after_strategy = ConvergenceTracking.after_strategy

    def after_step(self: ConvergenceTracking, step: int) -> None:
        handed.append((step, tuple(self._visibility_order)))
        original_after_step(self, step)
        averaged.append(any(bool((self.tracker(layer).contribution_average() > 0).any()) for layer in self.layers))

    def after_strategy(self: ConvergenceTracking, step: int) -> None:
        original_after_strategy(self, step)
        if step % REFRESH == 0:
            flagged = [(self.tracker(layer).tags() & CONTRIBUTION_LOW_BIT) != 0 for layer in self.layers]
            low.append(sum(int(bits.sum()) for bits in flagged))

    monkeypatch.setattr(ConvergenceTracking, "after_step", after_step)
    monkeypatch.setattr(ConvergenceTracking, "after_strategy", after_strategy)
    out_root = Path(os.environ["TEST_TMPDIR"]) / "fused_adam"
    _train(out_root, "fused_adam", _tracker_block(events=True), optimizer="fused_adam")
    assert [step for step, _ in handed] == list(range(1, STEPS + 1))
    assert all(layers for _, layers in handed), handed
    assert all(averaged) and any(count > 0 for count in low), (averaged, low)


@requires_cuda
def test_with_the_union_built_for_selective_adam_only_the_tracker_stops_at_the_first_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control of the run above: with the old rule (the union only for SelectiveAdam's layers) the fused-Adam run
    hands the tracker no mask and stops at its first step."""

    def selective_adam_only(self: GaussiansSystem, selective_layer_ids: list[str]) -> bool:
        return bool(selective_layer_ids) and not self.model.controller_distillation_active

    monkeypatch.setattr(GaussiansSystem, "_prepares_visibility_union", selective_adam_only)
    out_root = Path(os.environ["TEST_TMPDIR"]) / "old_rule"
    arguments = [
        f"--config-name={CONFIG_NAME}",
        *_arguments(out_root, "old_rule", _tracker_block(events=False), optimizer="fused_adam"),
    ]
    gc.collect()
    result = CliRunner().invoke(main, arguments, catch_exceptions=True)
    assert result.exit_code != 0, "the run trained without the union: the control proves nothing"
    messages = [result.output]
    error: BaseException | None = result.exception
    while error is not None:
        messages.append(str(error))
        error = error.__cause__ or error.__context__
    assert any("no visibility mask was handed over at step 1" in message for message in messages), messages[-3:]


@requires_cuda
def test_a_step_checkpoint_holds_the_tracker_in_the_sorted_order_and_a_resume_restores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run with a step checkpoint at the half and the checkpoint's Morton sort on (the default). The checkpoint
    callback runs before the system's batch end, so the tracker's step is pending when it is written; the sort reorders
    the rows, and the strategy's permutation listener the trackers, before the system's on_save_checkpoint captures
    them, so each saved average is the average before the sort permuted by the sort's order (bitwise). The run
    restarted from that checkpoint (resume=auto) restores exactly the saved state and trains to its end."""
    half = STEPS // 2
    out_root = Path(os.environ["TEST_TMPDIR"]) / "step_checkpoint"
    copy = out_root / "half.ckpt"
    events: list[tuple[str, int, Any]] = []
    original_permuted = ConvergenceTracking.rows_permuted
    original_save = GaussiansSystem.on_save_checkpoint
    original_bind = GaussiansSystem._bind_convergence_tracking

    def rows_permuted(self: ConvergenceTracking, orders: dict[str, Tensor]) -> None:
        tracked = [layer for layer in orders if layer in self.layers]
        before = {layer: self.tracker(layer).contribution_average().cpu() for layer in tracked}
        original_permuted(self, orders)
        moved = {layer: orders[layer].detach().cpu() for layer in tracked}
        events.append(("sort", self._system.global_step(), (before, moved)))

    def on_save_checkpoint(self: GaussiansSystem, checkpoint: dict[str, Any]) -> None:
        original_save(self, checkpoint)
        events.append(("save", self.global_step, checkpoint.get(CONVERGENCE_TRACKER_CHECKPOINT_KEY)))
        if self.global_step == half:
            torch.save(checkpoint, copy)

    restored: list[dict[str, Any]] = []

    def bind(self: GaussiansSystem) -> None:
        original_bind(self)
        if self._convergence_tracking is not None:
            restored.append(self._convergence_tracking.state_dict())

    monkeypatch.setattr(ConvergenceTracking, "rows_permuted", rows_permuted)
    monkeypatch.setattr(GaussiansSystem, "on_save_checkpoint", on_save_checkpoint)
    monkeypatch.setattr(GaussiansSystem, "_bind_convergence_tracking", bind)
    out_root.mkdir(parents=True, exist_ok=True)
    # No monitor: under manual optimisation Lightning defers a step save whose monitored metric (train/psnr) is not
    # logged yet until a validation, which this run has none of.
    step_checkpoint = [f"checkpoint.every_n_train_steps={half}", "checkpoint.monitor=null"]
    _train(out_root, "first", [*_tracker_block(events=True), *step_checkpoint])

    saved_at_half = [index for index, (kind, step, _) in enumerate(events) if kind == "save" and step == half]
    assert saved_at_half, [(kind, step) for kind, step, _ in events]
    moved_any = False
    for index in saved_at_half:
        state = events[index][2]
        assert state is not None and state["step_pending"] is True, "the step checkpoint was not written mid-step"
        kind, step, (before, orders) = events[index - 1]
        assert kind == "sort" and step == half, "no Morton sort reached the tracker right before the capture"
        for layer, average in before.items():
            order = orders[layer]
            moved_any = moved_any or not torch.equal(order, torch.arange(order.numel()))
            saved = state["trackers"][layer]["contribution"]
            assert torch.equal(saved.view(torch.int32), average[order].view(torch.int32)), layer
    assert moved_any, "the sort moved no tracked row: the order check proves nothing"
    at_end = [state for kind, step, state in events if kind == "save" and step == STEPS]
    assert any(state is not None and state["step_pending"] is False for state in at_end), "no post-batch-end save"

    # The restart of an interrupted job: resume=auto reloads the run's last.ckpt, here the step checkpoint.
    saved = events[saved_at_half[-1]][2]
    shutil.copyfile(copy, out_root / "first" / "checkpoints" / "last.ckpt")
    restored.clear()
    # No relocation or addition after the resume: on main, the first addition of an MCMC run resumed from a step
    # checkpoint fails in gsplat ("component_index must be on the splat device"), with or without the tracker.
    no_events_after = ["model.strategy.relocate.end_iteration=30", "model.strategy.add.end_iteration=30"]
    _train(out_root, "first", [*_tracker_block(events=True), *step_checkpoint, *no_events_after, "resume=auto"])
    assert len(restored) == 1, "the resumed run built no tracker"
    for layer, tracker_state in saved["trackers"].items():
        for name in ("contribution", "birth", "tags"):
            assert torch.equal(restored[0]["trackers"][layer][name], tracker_state[name]), (layer, name)
    assert restored[0]["updates_total"] == saved["updates_total"] == half - 1


@requires_cuda
def test_a_tracked_training_keeps_every_tracker_on_its_layers_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    readings: dict[int, dict[str, dict[str, Any]]] = {}
    original = ConvergenceTracking.after_strategy

    def recording(self: ConvergenceTracking, step: int) -> None:
        original(self, step)
        reading: dict[str, dict[str, Any]] = {}
        for layer in self.layers:
            tracker = self.tracker(layer)
            rows = self._system.layer_rows(layer)
            assert tracker.rows == rows, (step, layer, tracker.rows, rows)
            births = tracker.birth_steps().to(torch.int64)
            assert bool((births <= step).all()) and bool((births >= tracker.start_step).all()), (step, layer)
            entry: dict[str, Any] = {"rows": rows, "born_after_start": int((births > tracker.start_step).sum())}
            if step % REFRESH == 0:
                tags = tracker.tags().to(torch.int64)
                low = (tags & CONTRIBUTION_LOW_BIT) != 0
                live = (tags & LIVE_BIT) != 0
                settled = step - births >= REFRESH
                assert not bool((low & ~(live & settled)).any()), (step, layer)
                entry.update(low=int(low.sum()), live=int(live.sum()))
            reading[layer] = entry
        readings[step] = reading

    monkeypatch.setattr(ConvergenceTracking, "after_strategy", recording)
    _train(Path(os.environ["TEST_TMPDIR"]) / "tracked", "tracked", _tracker_block(events=True))
    (_outputs_dir() / "convergence_tracking_gpu_receipt.json").write_text(
        json.dumps({str(step): reading for step, reading in readings.items()}, indent=1, sort_keys=True)
    )
    assert max(readings) == STEPS and len(readings) == STEPS
    born = max(entry["born_after_start"] for reading in readings.values() for entry in reading.values())
    assert born > 0, "no relocation-born or addition-born row in the run: the test proves nothing"
    assert any(entry.get("low", 0) > 0 for reading in readings.values() for entry in reading.values())


@requires_cuda
def test_the_tracker_does_not_change_training() -> None:
    """Block on against block off at the same seed, judged against the fixture's own run-to-run envelope.

    Two plain runs with the same seed already differ here (atomics in the rasteriser's backward), so bitwise identity
    is not available on this fixture; the tracked run must sit inside the envelope three plain runs span, on four
    measures of the final positions that are stable over the layer's 732k rows: the RMS per-row difference, its
    99.9th percentile, the RMS difference of the order-invariant sorted first coordinate, and the mean position. The
    envelope is the largest of the three plain pairs' measures, because one pair alone is itself noisy: over four
    local repeats of this test the plain pair's sorted-x RMS ranged from 0.7e-4 to 2.3e-4 m, and the 0.7e-4 pair
    failed a tracked run whose own differences (2.2e-4 m) were in their usual range. The maxima of the per-row and
    sorted-x differences are recorded in the receipt but not judged: a single row's sensitivity to float noise sets
    them, and with exchangeable runs the odd one out is any of them (on an L40S CI runner the tracked run read a
    sorted-x maximum of 0.118 m against a 0.031 m plain pair while its mean shift and RMS sat inside the envelope;
    locally a plain run was the odd one out, 0.171 / 0.013 / 0.172). The four runs keep the rows in place: the Morton reorder at checkpoint capture (``checkpoint.morton_sort``) is off, because its
    2 m voxel key turns a float-noise step across a voxel edge into a shift of every row between the old and the new
    slot (seen on the same runner: 763 m against a 14 m plain pair for a run that trained the same). The tracker only
    reads parameters and renderer outputs, so a run with it on is a run with it off up to that nondeterminism; this
    test catches a tracker that writes to what it reads.
    """
    outputs = _outputs_dir()
    base = Path(os.environ["TEST_TMPDIR"])
    rows_in_place = ["checkpoint.morton_sort.enabled=false"]
    tracked = _train(base / "on", "on", _tracker_block(events=False) + rows_in_place)
    plain = _train(base / "off", "off", rows_in_place)
    plain2 = _train(base / "off2", "off2", rows_in_place)
    plain3 = _train(base / "off3", "off3", rows_in_place)
    on_state = _state_dict(tracked)
    plain_states = {"off": _state_dict(plain), "off2": _state_dict(plain2), "off3": _state_dict(plain3)}
    plain_pairs = [("off", "off2"), ("off", "off3"), ("off2", "off3")]

    def measures(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
        difference = (a.double() - b.double()).abs()
        if not difference.numel():
            return {
                "bitwise_equal": True,
                "rows_differing": 0,
                "max_abs_difference": 0.0,
                "sorted_x_max_abs_difference": 0.0,
                **{name: 0.0 for name in JUDGED_MEASURES},
            }
        per_row = difference.reshape(difference.shape[0], -1).amax(dim=1)
        sorted_difference = torch.sort(a[:, 0].double()).values - torch.sort(b[:, 0].double()).values
        return {
            "bitwise_equal": bool(torch.equal(a, b)),
            "rows_differing": int((per_row > 0).sum()),
            # the two maxima are recorded, not judged: one row's float-noise sensitivity sets them (see the docstring)
            "max_abs_difference": float(per_row.max()),
            "sorted_x_max_abs_difference": float(sorted_difference.abs().max()),
            "rms_difference": float(per_row.square().mean().sqrt()),
            "p999_difference": float(torch.quantile(per_row, 0.999)),
            "sorted_x_rms_difference": float(sorted_difference.square().mean().sqrt()),
            "mean_position_shift": float((a.double().mean(0) - b.double().mean(0)).abs().max()),
        }

    comparison: dict[str, Any] = {}
    # Every Gaussian layer's positions: an (N, 3) tensor whose key ends in "positions".
    keys = [key for key, value in on_state.items() if key.split(".")[-1] == "positions" and value.ndim == 2]
    assert keys, sorted(on_state)
    for key in keys:
        layer = key
        on = on_state[key]
        offs = {name: state[key] for name, state in plain_states.items()}
        if any(off.shape != on.shape for off in offs.values()):
            comparison[layer] = {
                "key": key,
                "shape_on": list(on.shape),
                **{f"shape_{name}": list(off.shape) for name, off in offs.items()},
            }
            continue
        comparison[layer] = {
            "key": key,
            "rows": int(on.shape[0]),
            **{f"on_vs_{name}": measures(on, off) for name, off in offs.items()},
            **{f"{a}_vs_{b}": measures(offs[a], offs[b]) for a, b in plain_pairs},
        }
    receipt = {
        "atol": POSITION_ATOL,
        "envelope_factor": ENVELOPE_FACTOR,
        "seed": SEED,
        "steps": STEPS,
        "checkpoints": {"on": str(tracked), "off": str(plain), "off2": str(plain2), "off3": str(plain3)},
        "absgrad": "the config's own (false)",
        "morton_sort": "off for the four runs (rows keep their index)",
        "rule": "each judged tracked-vs-plain measure <= max(envelope_factor x the largest plain-vs-plain measure, atol)",
        "judged_measures": list(JUDGED_MEASURES),
        "layers": comparison,
    }
    (outputs / "convergence_tracking_gpu_identity.json").write_text(json.dumps(receipt, indent=1, sort_keys=True))
    for layer, numbers in comparison.items():
        assert "shape_on" not in numbers, (layer, numbers)
        for measure in JUDGED_MEASURES:
            baseline = max(numbers[f"{a}_vs_{b}"][measure] for a, b in plain_pairs)
            allowed = max(ENVELOPE_FACTOR * baseline, POSITION_ATOL)
            for name in plain_states:
                value = numbers[f"on_vs_{name}"][measure]
                assert value <= allowed, (layer, f"on_vs_{name}", measure, value, allowed)
                assert np.isfinite(value)


DONOR_REFRESH = 10
DONOR_FROM_STEP = 20


def _donor_block() -> list[str]:
    """Refresh every 10 steps with a 10-step warm-up, the donor gate from step 20 with one rule excluding the
    low-contribution rows, relocation and addition every 20 steps after step 10."""

    return [
        "++system.convergence_tracker.enabled=true",
        f"++system.convergence_tracker.refresh_steps={DONOR_REFRESH}",
        f"++system.convergence_tracker.warmup_steps={DONOR_REFRESH}",
        f"++system.convergence_tracker.donor_from_step={DONOR_FROM_STEP}",
        "++system.convergence_tracker.donor_exclude_rules=[{low_contribution:true}]",
        *EVENTS,
    ]


@requires_cuda
def test_the_tag_donor_gate_keeps_the_excluded_rows_out_of_the_sources_and_parents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At every relocation and addition once the gate acts, the gate's mask for each pooled layer (read in the tracker's
    row listener, before it carries the rows: the mask the strategy drew with) excludes none of the event's sources
    (relocation) or parents (addition). The minimum-pool rule must not have skipped any pass (else a skipped pass could
    draw an excluded row legally); the gate must have excluded rows, and both kinds of event must have been checked
    with sources or parents, or the test proves nothing."""

    checked: list[dict[str, Any]] = []
    totals: dict[str, Any] = {}
    relocated, added = ConvergenceTracking.rows_relocated, ConvergenceTracking.rows_added
    after_strategy = ConvergenceTracking.after_strategy

    def masks(self: ConvergenceTracking, layers: list[str]) -> dict[str, torch.Tensor] | None:
        gate = self.donor_gate
        assert gate is not None
        if not gate.acting:
            return None
        found = {layer: gate.ineligible_rows(layer) for layer in layers}
        return {layer: mask for layer, mask in found.items() if mask is not None}

    def recording_relocation(self: ConvergenceTracking, relocation: MCMCRowRelocation) -> None:
        excluded = masks(self, list(relocation.keep_by_layer))
        if excluded is not None:
            for layer, mask in excluded.items():
                sources = relocation.appended_sources_by_layer[layer].to(mask.device)
                checked.append(
                    {
                        "step": relocation.step,
                        "kind": "relocate",
                        "layer": layer,
                        "drawn": int(sources.numel()),
                        "excluded_rows": int(mask.sum()),
                        "drawn_excluded": int(mask[sources].sum()),
                    }
                )
        relocated(self, relocation)

    def recording_addition(self: ConvergenceTracking, event: MCMCAdditionEvent) -> None:
        excluded = masks(self, list(event.layer_ids))
        if excluded is not None:
            pool = torch.cat(
                [
                    excluded.get(layer, torch.zeros(int(event.rows_before[layer]), dtype=torch.bool, device="cuda"))
                    for layer in event.layer_ids
                ]
            )
            parents = event.parent_indices.to(pool.device)
            checked.append(
                {
                    "step": event.step,
                    "kind": "add",
                    "layer": ",".join(event.layer_ids),
                    "drawn": int(parents.numel()),
                    "excluded_rows": int(pool.sum()),
                    "drawn_excluded": int(pool[parents].sum()),
                }
            )
        added(self, event)

    def recording_after_strategy(self: ConvergenceTracking, step: int) -> None:
        after_strategy(self, step)
        if step == STEPS:
            assert self.donor_gate is not None
            totals.update(self.donor_gate.totals(self.layers))

    monkeypatch.setattr(ConvergenceTracking, "rows_relocated", recording_relocation)
    monkeypatch.setattr(ConvergenceTracking, "rows_added", recording_addition)
    monkeypatch.setattr(ConvergenceTracking, "after_strategy", recording_after_strategy)
    _train(Path(os.environ["TEST_TMPDIR"]) / "donor", "donor", _donor_block())
    receipt = {"events": checked, "donor_totals": totals}
    (_outputs_dir() / "convergence_tracking_gpu_donor.json").write_text(json.dumps(receipt, indent=1, sort_keys=True))

    assert totals, "the run never reached its last step"
    assert all(counts["skipped_events"] == 0 for counts in totals.values()), totals
    assert sum(counts["excluded"] for counts in totals.values()) > 0, totals
    for kind in ("relocate", "add"):
        drawn = [item for item in checked if item["kind"] == kind and item["drawn"] > 0]
        assert drawn, (kind, checked)
    assert sum(item["excluded_rows"] for item in checked) > 0, checked
    for item in checked:
        assert item["drawn_excluded"] == 0, item


WARMUP_CULL_STEP = 30  # global step of the cull (the raw step is this times the config's step scaling factor)
WARMUP_KEEP = 2_000


def _warmup_cull_block(raw_cull_step: int) -> list[str]:
    """The tracker and the warm-up cull ranked by its contribution: every row seen once (a positive average) is judged,
    the unjudged rows are culled, the top ``WARMUP_KEEP`` judged rows of the background are kept."""

    return [
        "++system.convergence_tracker.enabled=true",
        "++model.strategy.warmup_cull.enabled=true",
        f"++model.strategy.warmup_cull.cull_step={raw_cull_step}",
        f"++model.strategy.warmup_cull.keep_n={WARMUP_KEEP}",
    ]


def _optimizer_state_rows(model: BaseGaussianModel) -> dict[str, list[int]]:
    """Per row parameter of the layer, the leading size of every per-row optimizer state tensor that holds it."""

    names = {id(parameter): name for name, parameter in model.get_parameters().items()}
    rows: dict[str, list[int]] = {}
    for optimizer_config in model.optimizers:
        optimizer = optimizer_config["optimizer"]
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                name = names.get(id(parameter))
                if name is None:
                    continue
                for value in optimizer.state.get(parameter, {}).values():
                    if isinstance(value, torch.Tensor) and value.ndim > 0:
                        rows.setdefault(name, []).append(int(value.shape[0]))
    return rows


@requires_cuda
def test_a_training_with_the_warmup_cull_shrinks_the_background_at_the_cull_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cull through the training system on the real layers, renderer and SelectiveAdam, ranked by the tracker's
    contribution average. Right after the cull at global step 30: the background holds ``WARMUP_KEEP`` rows, every row
    parameter and every per-row optimizer state of it holds that many, and so does the background's tracker, which
    followed the cull's relocation event before the batch ended. The run then trains to its last step and the final
    checkpoint holds ``WARMUP_KEEP`` background rows (no relocation or addition is due in 60 steps)."""

    run_id = "warmup-cull-training"
    out_root = Path(os.environ["TEST_TMPDIR"]) / "warmup-cull"
    probe = parse_typed_config(CONFIG_NAME, _arguments(out_root, run_id, []))
    scaling = float(probe.trainer.training_step_scaling_factor)
    raw_cull_step = int(round(WARMUP_CULL_STEP * scaling))
    strategy_config = probe.model.strategy
    assert isinstance(strategy_config, MCMCStrategyConfig)
    assert "background" in probe.model.layers and "background" not in strategy_config.exclude_layer_ids
    assert strategy_config.relocate.start_iteration > STEPS * scaling, "a relocation inside the run would move rows"
    assert strategy_config.add.start_iteration > STEPS * scaling, "an addition inside the run would add rows"

    at_cull: dict[str, Any] = {}
    after_cull: dict[str, Any] = {}
    steps_seen: list[int] = []
    run_cull = MCMCStrategy._run_warmup_cull
    after_strategy = ConvergenceTracking.after_strategy

    def recording_cull(
        self: MCMCStrategy, global_step: int, gaussians_nodes: Any, system: Any
    ) -> dict[str, dict[str, Any]]:
        decisions = run_cull(self, global_step, gaussians_nodes, system)
        layer = gaussians_nodes["background"]
        at_cull.update(
            step=global_step,
            stats=decisions["background"],
            rows=int(layer.get_num_gaussians()),
            parameter_rows={name: int(value.shape[0]) for name, value in layer.get_parameters().items()},
            optimizer_state_rows=_optimizer_state_rows(layer),
        )
        return decisions

    def recording_after_strategy(self: ConvergenceTracking, step: int) -> None:
        if step == WARMUP_CULL_STEP:
            # The cull ran in this step's strategy batch end; the tracker followed its relocation event.
            after_cull["tracker_rows_before_alignment"] = self.tracker("background").rows
        after_strategy(self, step)
        steps_seen.append(step)
        if step == WARMUP_CULL_STEP:
            after_cull["tracker_rows"] = self.tracker("background").rows

    monkeypatch.setattr(MCMCStrategy, "_run_warmup_cull", recording_cull)
    monkeypatch.setattr(ConvergenceTracking, "after_strategy", recording_after_strategy)
    checkpoint = _train(out_root, run_id, _warmup_cull_block(raw_cull_step))

    receipt = {
        "scaling": scaling,
        "raw_cull_step": raw_cull_step,
        "at_cull": at_cull,
        "after_cull": after_cull,
        "last_step": max(steps_seen, default=None),
    }
    (_outputs_dir() / "convergence_tracking_gpu_warmup_cull_training.json").write_text(
        json.dumps(receipt, indent=1, sort_keys=True)
    )
    assert at_cull, "the warm-up cull never ran"
    stats = at_cull["stats"]
    assert at_cull["step"] == WARMUP_CULL_STEP, at_cull["step"]
    assert stats["judged"] >= WARMUP_KEEP, f"too few rows judged to test the keep count: {stats}"
    assert stats["rows_before"] > WARMUP_KEEP, stats
    assert stats["rows_after"] == WARMUP_KEEP, stats
    assert at_cull["rows"] == WARMUP_KEEP
    assert set(at_cull["parameter_rows"].values()) == {WARMUP_KEEP}, at_cull["parameter_rows"]
    assert at_cull["optimizer_state_rows"], "no per-row optimizer state was found to check"
    assert {rows for values in at_cull["optimizer_state_rows"].values() for rows in values} == {WARMUP_KEEP}, at_cull
    assert after_cull["tracker_rows_before_alignment"] == after_cull["tracker_rows"] == WARMUP_KEEP, after_cull
    assert max(steps_seen) == STEPS and steps_seen.count(WARMUP_CULL_STEP) == 1, steps_seen[-5:]
    state = _state_dict(checkpoint)
    rows = [value.shape[0] for key, value in state.items() if key.split(".")[-2:] == ["background", "positions"]]
    assert rows == [WARMUP_KEEP], rows


# ------------------------------------------------------------------------------------ the preset's tracker block
PRESET = "configs/apps/prod/Hyperion-8.1/car2sim_15k"
PRESET_PLACEHOLDER_ARGS = ["dataset.path=/does/not/matter", "out_dir=/does/not/matter", "++logger.run_id=preset"]
# The preset's steps scaled into the 60-step run: refresh every 10 steps with a 10-step warm-up (the preset leaves
# refresh_steps and warmup_steps at their defaults, 250 and 500), so the donor gate may start at 10 + 10.
PRESET_REFRESH = 10
PRESET_DONOR_FROM_STEP = 20
PRESET_CULL_STEP = 30  # global; relocations at 20, 40 and 60, one addition at 50 (no topology event at the cull step)


def _hydra_value(value: Any) -> str:
    """A Hydra override value: lists and dicts in Hydra's grammar, booleans lower case, None as null."""

    if isinstance(value, bool):
        return str(value).lower()
    if value is None:
        return "null"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_hydra_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{_hydra_value(item)}" for key, item in value.items()) + "}"
    return str(value)


def _overrides(prefix: str, leaves: dict[str, Any]) -> list[str]:
    """``++prefix.leaf=value`` for every leaf, nested blocks flattened (lists kept whole)."""

    arguments: list[str] = []
    for key, value in leaves.items():
        if isinstance(value, dict):
            arguments += _overrides(f"{prefix}.{key}", value)
        else:
            arguments.append(f"++{prefix}.{key}={_hydra_value(value)}")
    return arguments


def _preset_tracker_and_cull_leaves(model_layers: tuple[str, ...], scaling: float) -> tuple[dict[str, Any], ...]:
    """The leaves car2sim_15k.yaml sets in ``system.convergence_tracker`` and ``model.strategy.warmup_cull`` (parsed,
    so the test follows the preset), with its steps scaled into the 60-step run and its layer lists narrowed to the
    layers the test model has. Returns (tracker leaves, cull leaves, the tracker leaves that were changed)."""

    preset = parse_typed_config(PRESET, PRESET_PLACEHOLDER_ARGS)
    tracker = preset.system.convergence_tracker.model_dump(mode="json", exclude_unset=True)
    strategy = preset.model.strategy
    assert isinstance(strategy, MCMCStrategyConfig)
    cull = strategy.warmup_cull.model_dump(mode="json", exclude_unset=True)
    assert tracker["enabled"], tracker
    assert cull["enabled"] and cull["keep_n"] > WARMUP_KEEP, cull
    scaled_tracker = {
        "refresh_steps": PRESET_REFRESH,
        "warmup_steps": PRESET_REFRESH,
        "donor_from_step": PRESET_DONOR_FROM_STEP,
        "layers": [layer for layer in tracker["layers"] if layer in model_layers],
        "donor_layers": [layer for layer in tracker["donor_layers"] if layer in model_layers],
    }
    scaled_cull = {"cull_step": int(round(PRESET_CULL_STEP * scaling)), "keep_n": WARMUP_KEEP}
    return {**tracker, **scaled_tracker}, {**cull, **scaled_cull}, scaled_tracker


@requires_cuda
def test_the_presets_tracker_block_trains_with_the_warmup_cull(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """car2sim_15k's ``system.convergence_tracker`` block as a whole (the layers filter, the donor gate) with its warm-up
    cull ranked by the tracker's contribution average, in one real training on the small clip, steps scaled down, on
    the kernel fold: the cull keeps ``keep_n`` judged rows at its step, and the tracker follows the cut."""

    run_id = "preset-tracker"
    out_root = Path(os.environ["TEST_TMPDIR"]) / "preset-tracker"
    probe = parse_typed_config(CONFIG_NAME, _arguments(out_root, run_id, []))
    scaling = float(probe.trainer.training_step_scaling_factor)
    model_layers = tuple(probe.model.layers)
    assert "background" in model_layers
    tracker_leaves, cull_leaves, scaled = _preset_tracker_and_cull_leaves(model_layers, scaling)
    events = [
        f"model.strategy.relocate.start_iteration={int(round(10 * scaling))}",
        f"model.strategy.relocate.frequency={int(round(20 * scaling))}",
        f"model.strategy.add.start_iteration={int(round(40 * scaling))}",
        f"model.strategy.add.frequency={int(round(25 * scaling))}",
    ]
    extra = (
        _overrides("system.convergence_tracker", tracker_leaves)
        + _overrides("model.strategy.warmup_cull", cull_leaves)
        + events
    )
    # The training's block is the preset's, leaf for leaf, except the scaled leaves.
    trained = parse_typed_config(CONFIG_NAME, _arguments(out_root, run_id, extra))
    preset = parse_typed_config(PRESET, PRESET_PLACEHOLDER_ARGS)
    expected_block = {**preset.system.convergence_tracker.model_dump(mode="json"), **scaled}
    assert trained.system.convergence_tracker.model_dump(mode="json") == expected_block

    at_cull: dict[str, Any] = {}
    at_end: dict[str, Any] = {}
    run_cull = MCMCStrategy._run_warmup_cull
    after_strategy = ConvergenceTracking.after_strategy

    def recording_cull(
        self: MCMCStrategy, global_step: int, gaussians_nodes: Any, system: Any
    ) -> dict[str, dict[str, Any]]:
        decisions = run_cull(self, global_step, gaussians_nodes, system)
        at_cull.update(
            step=global_step,
            stats=decisions["background"],
            rows=int(gaussians_nodes["background"].get_num_gaussians()),
        )
        return decisions

    def recording_after_strategy(self: ConvergenceTracking, step: int) -> None:
        after_strategy(self, step)
        if step == PRESET_CULL_STEP:
            at_cull["tracker_rows"] = self.tracker("background").rows
        if step == STEPS:
            at_end.update(
                layers=list(self.layers),
                fold_backend=self.fold_backend,
                fused_launches=self.fused_launches,
            )

    monkeypatch.setattr(MCMCStrategy, "_run_warmup_cull", recording_cull)
    monkeypatch.setattr(ConvergenceTracking, "after_strategy", recording_after_strategy)
    _train(out_root, run_id, extra)

    receipt = {"scaling": scaling, "overrides": extra, "at_cull": at_cull, "at_end": at_end}
    (_outputs_dir() / "convergence_tracking_gpu_preset_block.json").write_text(
        json.dumps(receipt, indent=1, sort_keys=True, default=str)
    )
    assert at_cull, "the warm-up cull never ran"
    stats = at_cull["stats"]
    assert at_cull["step"] == PRESET_CULL_STEP, at_cull
    assert stats["rows_before"] > WARMUP_KEEP and stats["rows_after"] == WARMUP_KEEP, stats
    assert at_cull["rows"] == at_cull["tracker_rows"] == WARMUP_KEEP, at_cull
    assert at_end, "the run never reached its last step"
    assert at_end["fold_backend"] == "kernel", at_end
    assert at_end["layers"] == tracker_leaves["layers"], at_end
    assert at_end["fused_launches"] >= STEPS, at_end
