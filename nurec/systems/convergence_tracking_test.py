# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The convergence-tracking glue and its factory on the CPU (the torch fold), over the shared fake system and fake
strategy (``convergence_testing``): what the factory refuses and builds, the per-step fold against a reference computed
here from the fake's renders and masks through every kind of row event, the refresh cadence, the call order, the row
checks, the layers filter, the donor gate's wiring and the warm-up cull's provider."""

from __future__ import annotations

import logging

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from torch import Tensor

import nurec.systems.convergence_tracking as tracking_module

from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCRowRelocation
from nurec.models.gaussians.strategies.warmup_cull import WarmupCull, WarmupCullSettings
from nurec.systems.convergence_testing import (
    FakeStrategy,
    FakeTrackedSystem,
    assert_bitwise,
    strategy_config,
    tracker_config,
    train_step,
)
from nurec.systems.convergence_tracker import (
    CONTRIBUTION_LOW_BIT,
    FOLD_BACKEND_ENV,
    LIVE_BIT,
    ConvergenceTrackerError,
    ema_alpha,
)
from nurec.systems.convergence_tracking import (
    CONVERGENCE_TRACKER_CHECKPOINT_KEY,
    ConvergenceTracking,
    ConvergenceTrackingError,
    LiveSystem,
    build_convergence_tracking,
    create_convergence_tracking,
    renderer_reduced_radii,
)
from nurec.systems.tag_donor_gate import TagDonorGateError
from nurec.utils.render_meta_keys import RADII_PER_ROW_KEY


CPU = torch.device("cpu")
ROWS = {"background": 12, "road": 6}


@pytest.fixture
def fake_mcmc(monkeypatch: pytest.MonkeyPatch) -> None:
    """The factory's isinstance check accepts the fake strategy."""
    monkeypatch.setattr(tracking_module, "MCMCStrategy", FakeStrategy)
    monkeypatch.delenv(FOLD_BACKEND_ENV, raising=False)


def _built(rows: Mapping[str, int] = ROWS, **overrides: object) -> tuple[ConvergenceTracking, FakeTrackedSystem]:
    system = FakeTrackedSystem(rows, seed=1)
    system.config_block = tracker_config(**overrides)
    return build_convergence_tracking(system, system.config_block), system


class _Reference:
    """The fold computed here from the fake's renders: per tracked layer ``sigmoid(density) * radius**2 * visible``
    lerped with the half-life weight, the radii the renderer's per-row reduction sliced in render order; carried
    through row moves by the test itself."""

    def __init__(self, system: FakeTrackedSystem, layers: tuple[str, ...], window: int) -> None:
        self.system = system
        self.alpha = ema_alpha(window)
        self.averages = {layer: torch.zeros(system.layer_rows(layer)) for layer in layers}

    def fold(self) -> None:
        meta = self.system.meta
        assert meta is not None
        counts = [self.system.layer_rows(layer) for layer in self.system.rendered]
        radii = dict(zip(self.system.rendered, torch.split(meta[RADII_PER_ROW_KEY], counts)))
        for layer, average in self.averages.items():
            visible = self.system.visible.get(layer)
            if visible is None:
                contribution = torch.zeros_like(average)
            else:
                opacity = self.system.layer_opacity(layer).reshape(-1)
                contribution = opacity * radii[layer].float().square() * visible
            average.lerp_(contribution, self.alpha)

    def carry(self, layer: str, transform: Callable[[Tensor], Tensor]) -> None:
        self.averages[layer] = transform(self.averages[layer])


# --------------------------------------------------------------------------------------------- the factory
def test_the_factory_returns_none_when_the_block_is_absent_or_off() -> None:
    no_block = SimpleNamespace(config=SimpleNamespace())
    assert create_convergence_tracking(no_block) is None
    off = SimpleNamespace(config=SimpleNamespace(convergence_tracker=tracker_config(enabled=False)))
    assert create_convergence_tracking(off) is None


def test_the_live_system_reads_each_value_from_its_named_attribute() -> None:
    densities = torch.zeros(3, 1)
    node = SimpleNamespace(
        densities=densities,
        get_num_gaussians=lambda: 3,
        get_densities=lambda preactivation=False: densities if preactivation else torch.sigmoid(densities),
    )
    radii = torch.ones(1, 1, 3, 2)
    per_row = torch.ones(3)
    renderer = SimpleNamespace(
        keep_rendering_meta=False,
        keep_radii_per_row=False,
        last_rendering_meta={"radii": radii, RADII_PER_ROW_KEY: per_row},
    )
    block = tracker_config()
    strategy = object()
    logged: list[tuple[str, float]] = []
    system = SimpleNamespace(
        config=SimpleNamespace(convergence_tracker=block),
        trainer_config=SimpleNamespace(world_size=1),
        model=SimpleNamespace(
            gaussians_strategy=strategy,
            gaussians_nodes={"background": node},
            get_gaussians_node_ids=lambda: ["background"],
            _renderer_for_sensor=lambda is_camera: renderer if is_camera else None,
            config=SimpleNamespace(post_processing={"p": SimpleNamespace(controller_distillation_steps=0)}),
        ),
        cached_config=SimpleNamespace(fixed_camera_render=SimpleNamespace(enabled=True)),
        device="cpu",
        global_step=12,
        logger_enabled=True,
        log=lambda name, value, prog_bar: logged.append((name, value)),
    )
    live = LiveSystem(system)
    assert live.tracker_config() is block
    assert live.world_size() == 1
    assert live.strategy() is strategy
    assert live.layer_ids() == ("background",)
    assert live.rendered_layer_ids() == ("background",)
    assert live.layer_rows("background") == 3
    assert live.layer_density_logits("background") is densities
    assert torch.equal(live.layer_opacity("background"), torch.full((3, 1), 0.5))
    live.keep_camera_rendering_meta()
    assert renderer.keep_rendering_meta is True and renderer.keep_radii_per_row is True
    assert live.camera_radii() is radii and live.camera_radii_per_row() is per_row
    assert live.fixed_camera_render_enabled() is True
    assert live.controller_distillation_steps() == {"p": 0}
    assert live.device() == CPU
    assert live.global_step() == 12
    live.log_scalar("convergence/x", 2)
    assert logged == [("convergence/x", 2.0)]
    renderer.config = SimpleNamespace(absgrad=True)
    live.release_camera_rendering_meta()
    assert live.camera_radii() is radii  # the strategy reads the absgrad meta itself
    renderer.config = SimpleNamespace(absgrad=False)
    live.release_camera_rendering_meta()
    assert renderer.last_rendering_meta is None
    assert live.camera_radii() is None and live.camera_radii_per_row() is None
    system.model._renderer_for_sensor = lambda is_camera: SimpleNamespace(config=None)
    with pytest.raises(ConvergenceTrackingError, match="cannot keep its rendering meta"):
        live.keep_camera_rendering_meta()


def test_the_live_system_says_a_layers_opacity_is_the_sigmoid_only_for_the_base_models_sigmoid() -> None:
    """``LiveSystem.layer_opacity_is_sigmoid``: true for a node whose ``get_densities`` is the base model's and whose
    activation is the forward ``SigmoidActivation``; false for another activation, the inverse sigmoid or a node that
    overrides ``get_densities``."""

    from nurec.models.gaussians.gaussians_model import BaseGaussianModel  # noqa: PLC0415
    from nurec.models.utils import ExpActivation, SigmoidActivation  # noqa: PLC0415

    class Node:
        get_densities = BaseGaussianModel.get_densities

        def __init__(self, activation: torch.nn.Module) -> None:
            self.density_activation = activation

    class Overriding(Node):
        def get_densities(self, preactivation: bool = False) -> Tensor:  # type: ignore[override]
            return torch.zeros(1)

    nodes = {
        "sigmoid": Node(SigmoidActivation()),
        "exp": Node(ExpActivation()),
        "inverse": Node(SigmoidActivation(inverse=True)),
        "overriding": Overriding(SigmoidActivation()),
    }
    live = LiveSystem(SimpleNamespace(model=SimpleNamespace(gaussians_nodes=nodes)))
    assert [live.layer_opacity_is_sigmoid(name) for name in nodes] == [True, False, False, False]


@pytest.mark.parametrize(
    "breakage, error, message",
    [
        ("world", RuntimeError, "world_size=2"),
        ("strategy", TypeError, "MCMC strategy"),
        ("fixed_camera", RuntimeError, "fixed_camera_render.enabled"),
        ("distillation", RuntimeError, "model.post_processing.p.controller_distillation_steps=5"),
    ],
)
def test_the_factory_refuses_runs_it_cannot_follow(
    fake_mcmc: None, breakage: str, error: type[Exception], message: str
) -> None:
    system = FakeTrackedSystem(ROWS)
    if breakage == "world":
        system.world = 2
    elif breakage == "strategy":
        system.strategy_object = object()
    elif breakage == "fixed_camera":
        system.fixed_camera = True
    elif breakage == "distillation":
        system.distillation = {"b": 0, "p": 5}
    with pytest.raises(error, match=message):
        build_convergence_tracking(system, tracker_config())
    assert not system.keep_meta_requested


def test_the_factory_builds_a_tracker_per_layer_on_the_torch_path_and_attaches_the_listeners(fake_mcmc: None) -> None:
    tracking, system = _built()
    assert tracking.layers == ("background", "road") and tracking.fold_backend == "torch"
    assert {layer: tracking.tracker(layer).rows for layer in tracking.layers} == ROWS
    assert system.keep_meta_requested
    strategy = system.strategy_object
    assert strategy.permutation_listeners == [tracking.rows_permuted]
    assert strategy.relocation_listeners == [tracking.rows_relocated]
    assert strategy.addition_listeners == [tracking.rows_added]
    assert tracking.donor_gate is None
    with pytest.raises(ConvergenceTrackingError, match="need a CUDA device"):
        ConvergenceTracking(
            config=tracker_config(),
            system=system,
            trackers={"background": tracking.tracker("background")},
            device=CPU,
            fold_backend="kernel",
        )


def test_on_the_cpu_the_glue_folds_on_the_torch_path_whatever_the_variable_says(
    fake_mcmc: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    for value in ("torch", "auto", ""):
        monkeypatch.setenv(FOLD_BACKEND_ENV, value)
        tracking, _ = _built()
        assert tracking.fold_backend == "torch"


def test_a_layer_whose_opacity_is_not_the_sigmoid_folds_every_layer_on_the_torch_path(
    fake_mcmc: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """On the kernel path the opacity is computed inside the launch as the sigmoid of the density logits; a layer whose
    opacity is something else sends the whole run to the torch path with a warning (never a refusal)."""

    monkeypatch.setattr(tracking_module, "select_fold_backend", lambda device: "kernel")
    system = FakeTrackedSystem(ROWS)
    system.not_sigmoid = {"road"}
    with caplog.at_level(logging.WARNING, logger="nurec.systems.convergence_tracking"):
        backend = tracking_module._fold_backend(system, ("background", "road"), CPU)
    assert backend == "torch"
    assert "['road']" in caplog.text
    system.not_sigmoid = set()
    assert tracking_module._fold_backend(system, ("background", "road"), CPU) == "kernel"


# --------------------------------------------------------------------------------------------- the per-step path
def test_the_glue_folds_each_step_from_the_renderers_per_row_radii_sliced_in_render_order(fake_mcmc: None) -> None:
    tracking, system = _built(window_steps=3)
    reference = _Reference(system, tracking.layers, 3)
    for step in range(1, 4):
        system.render()
        tracking.before_optimizer_step()
        for layer in system.rendered:
            tracking.note_layer_visibility(layer, system.visible[layer])
        system.optimiser_step()
        system.step = step
        reference.fold()  # before after_step, which releases the render's meta
        tracking.after_step(step)
        tracking.after_strategy(step)
        for layer in tracking.layers:
            assert_bitwise(
                f"{layer} at {step}", tracking.tracker(layer).contribution_average(), reference.averages[layer]
            )
    assert tracking.refreshes == 1  # step 2


def test_the_averages_follow_the_rows_through_every_row_event(fake_mcmc: None) -> None:
    """A reorder between the record and the fold (the checkpoint's sort: the masks and radii are carried too), a
    relocation and an addition by the strategy, and a strategy reorder: the averages stay the reference's, appended
    rows start at zero, and every tracker holds the model's rows after each step."""

    tracking, system = _built(window_steps=2)
    reference = _Reference(system, tracking.layers, 2)
    orders: dict[str, Tensor] = {}

    def reorder_before_fold() -> None:
        order = system.reorder("background")
        reference.carry("background", lambda values: values[order])
        orders["background"] = order

    def relocate() -> None:
        keep, sources = system.relocate("background", 3)
        reference.carry("background", lambda values: torch.cat([values[keep], torch.zeros(int(sources.numel()))]))

    def add() -> None:
        system.add(("background", "road"), 4, {"background": [0, 1], "road": [2]})
        reference.carry("background", lambda values: torch.cat([values, torch.zeros(2)]))
        reference.carry("road", lambda values: torch.cat([values, torch.zeros(1)]))

    def reorder_road() -> None:
        order = system.reorder("road")
        reference.carry("road", lambda values: values[order])

    before_fold = {2: reorder_before_fold}
    strategy_work = {3: relocate, 4: add, 5: reorder_road}
    for step in range(1, 7):
        orders.clear()
        system.render()
        tracking.before_optimizer_step()
        for layer in system.rendered:
            tracking.note_layer_visibility(layer, system.visible[layer])
        visible_before, meta = dict(system.visible), system.meta
        system.optimiser_step()
        system.step = step
        if step in before_fold:
            before_fold[step]()
        tracking.after_step(step)
        # The reference folds with the render's masks and radii carried to the new order, as the glue does.
        carried, system.visible = system.visible, visible_before
        _reference_fold_after_reorder(reference, system, meta, orders)
        system.visible = carried
        if step in strategy_work:
            strategy_work[step]()
        tracking.after_strategy(step)
        for layer in tracking.layers:
            tracker = tracking.tracker(layer)
            assert tracker.rows == system.layer_rows(layer), (step, layer)
            assert_bitwise(f"{layer} at {step}", tracker.contribution_average(), reference.averages[layer])
    assert tracking.tracker("background").birth_steps().tolist()[-2:] == [4, 4]


def _reference_fold_after_reorder(
    reference: _Reference, system: FakeTrackedSystem, meta: Mapping[str, Tensor] | None, orders: Mapping[str, Tensor]
) -> None:
    """The reference fold of a step whose rows were reordered between the record and the fold: the render's masks and
    radii (in the old order) carried by the order, the opacity read after the reorder."""
    assert meta is not None
    counts = [int(system.visible[layer].numel()) for layer in system.rendered]
    radii = dict(zip(system.rendered, torch.split(meta[RADII_PER_ROW_KEY], counts)))
    for layer, average in reference.averages.items():
        visible, layer_radii = system.visible[layer], radii[layer]
        if layer in orders:
            visible, layer_radii = visible[orders[layer]], layer_radii[orders[layer]]
        contribution = system.layer_opacity(layer).reshape(-1) * layer_radii.float().square() * visible
        average.lerp_(contribution, reference.alpha)


def test_a_layer_outside_the_render_is_folded_as_invisible(fake_mcmc: None) -> None:
    tracking, system = _built()
    system.rendered = ("background",)
    train_step(tracking, system, 1)
    assert tracking.tracker("road").contribution_average().tolist() == [0.0] * ROWS["road"]
    assert tracking.tracker("road").updates_since_last_refresh == 1


def test_the_refresh_runs_at_multiples_of_refresh_steps_and_writes_the_tags(fake_mcmc: None) -> None:
    tracking, system = _built(refresh_steps=3, warmup_steps=3, contribution_low_quantile=0.5)
    for step in range(1, 7):
        train_step(tracking, system, step)
        assert tracking.refreshes == step // 3
    tags = tracking.tracker("background").tags()
    opacity = system.layer_opacity("background").reshape(-1)
    live = ~(opacity <= 0.005)
    assert ((tags & LIVE_BIT) != 0).tolist() == live.tolist()
    assert bool(((tags & CONTRIBUTION_LOW_BIT) != 0).any())
    assert not bool((((tags & CONTRIBUTION_LOW_BIT) != 0) & ~live).any())


@pytest.mark.parametrize(
    "breakage, message",
    [
        ("order", "the model renders"),
        ("unknown", "which the tracker does not follow"),
        ("count", "the camera radii hold"),
        ("no radii", "held no last_rendering_meta"),
        ("no per-row radii", "holds no radii_per_row"),
    ],
)
def test_the_fold_refuses_inputs_it_cannot_slice(fake_mcmc: None, breakage: str, message: str) -> None:
    tracking, system = _built()
    system.render()
    assert system.meta is not None
    if breakage == "no radii":
        system.meta = None
    elif breakage == "no per-row radii":
        del system.meta[RADII_PER_ROW_KEY]
    elif breakage == "count":
        radii = system.meta["radii"][..., :-1, :]
        system.meta = {"radii": radii, RADII_PER_ROW_KEY: radii.amax(dim=-1).reshape(-1)}
    tracking.before_optimizer_step()
    layers = list(system.rendered)
    if breakage == "order":
        layers.reverse()
    for layer in layers:
        tracking.note_layer_visibility(layer, system.visible[layer])
    if breakage == "unknown":
        system.rendered = (*system.rendered, "trees")
        tracking.note_layer_visibility("trees", torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ConvergenceTrackingError, match=message):
        tracking.after_step(1)


def test_the_renderers_per_row_radii_are_checked_against_its_radii() -> None:
    raw = torch.arange(12, dtype=torch.int32).reshape(1, 1, 6, 2)
    assert renderer_reduced_radii(raw, raw.amax(dim=-1).reshape(-1)).tolist() == [1, 3, 5, 7, 9, 11]
    with pytest.raises(ConvergenceTrackingError, match="is not the per-row reduction"):
        renderer_reduced_radii(raw, raw.amax(dim=-1).reshape(-1)[:5])
    with pytest.raises(ConvergenceTrackingError, match="is not the per-row reduction"):
        renderer_reduced_radii(raw, raw.amax(dim=-1).reshape(-1).float())
    with pytest.raises(ConvergenceTrackingError, match="trailing per-axis extent of size 2"):
        renderer_reduced_radii(torch.zeros(1, 1, 6, 3, dtype=torch.int32), torch.zeros(6, dtype=torch.int32))


def test_the_call_order_is_enforced(fake_mcmc: None) -> None:
    tracking, system = _built()
    with pytest.raises(ConvergenceTrackingError, match="without before_optimizer_step"):
        tracking.after_step(1)
    with pytest.raises(ConvergenceTrackingError, match="without a pending step"):
        tracking.note_layer_visibility("background", torch.zeros(12, dtype=torch.bool))
    system.render()
    tracking.before_optimizer_step()
    with pytest.raises(ConvergenceTrackingError, match="already pending"):
        tracking.before_optimizer_step()
    tracking.note_layer_visibility("background", system.visible["background"])
    with pytest.raises(ConvergenceTrackingError, match="handed over twice"):
        tracking.note_layer_visibility("background", system.visible["background"])
    with pytest.raises(ConvergenceTrackingError, match="must be a flat bool mask"):
        tracking.note_layer_visibility("road", system.visible["road"].float())
    with pytest.raises(ConvergenceTrackingError, match="while a step is pending"):
        tracking.after_strategy(1)
    with pytest.raises(ConvergenceTrackingError, match="without its after_step"):
        tracking.close(1)
    with pytest.raises(ConvergenceTrackingError, match="closed"):
        tracking.before_optimizer_step()


def test_the_camera_meta_is_released_after_each_fold_and_a_step_without_a_render_is_refused(fake_mcmc: None) -> None:
    tracking, system = _built()
    train_step(tracking, system, 1)
    assert system.meta is None and system.releases == 1
    tracking.before_optimizer_step()  # no new render this step
    for layer in system.rendered:
        tracking.note_layer_visibility(layer, system.visible[layer])
    with pytest.raises(ConvergenceTrackingError, match="the step made no camera render"):
        tracking.after_step(2)
    # With absgrad the densification strategy reads the meta itself: it stays.
    tracking, system = _built()
    system.absgrad = True
    train_step(tracking, system, 1)
    assert system.meta is not None and system.releases == 1


@pytest.mark.parametrize("kind", ["relocation", "addition"])
def test_a_relocation_or_addition_between_the_record_and_the_fold_is_refused(fake_mcmc: None, kind: str) -> None:
    tracking, system = _built()
    system.render()
    tracking.before_optimizer_step()
    for layer in system.rendered:
        tracking.note_layer_visibility(layer, system.visible[layer])
    if kind == "relocation":
        system.relocate("background", 1)
    else:
        system.add(("background",), 1, {"background": [0]})
    with pytest.raises(ConvergenceTrackingError, match="between the optimiser step and after_step"):
        tracking.after_step(1)


def test_a_row_change_nobody_reported_is_refused(fake_mcmc: None) -> None:
    tracking, system = _built()
    train_step(tracking, system, 1)
    system.replace_rows("road", lambda tensor: tensor[:-1])
    with pytest.raises(ConvergenceTrackingError, match="'road' holds 5 rows, its tracker 6"):
        tracking.after_strategy(1)
    tracking, system = _built()
    with pytest.raises(ConvergenceTrackingError, match="counted 5 rows, the tracker holds 6"):
        tracking.rows_added(
            MCMCAdditionEvent(
                step=1,
                layer_ids=("road",),
                rows_before={"road": 5},
                parent_indices=torch.zeros(0, dtype=torch.int64),
            )
        )
    keep = torch.ones(12, dtype=torch.bool)
    with pytest.raises(ConvergenceTrackingError, match="the tracker holds 13 rows, the model 12"):
        tracking.rows_relocated(
            MCMCRowRelocation(
                step=1, keep_by_layer={"background": keep}, appended_sources_by_layer={"background": torch.tensor([0])}
            )
        )


# --------------------------------------------------------------------------------------------- the layers filter
def test_a_layers_filter_tracks_only_the_named_layers_and_reads_their_own_radii(fake_mcmc: None) -> None:
    """Road renders between the two tracked layers: the dynamic layer's radii are its own slice, not road's."""

    rows = {"background": 8, "road": 5, "dynamic_rigids": 4}
    tracking, system = _built(rows, layers=("background", "dynamic_rigids"), window_steps=2)
    assert tracking.layers == ("background", "dynamic_rigids")
    reference = _Reference(system, tracking.layers, 2)
    for step in range(1, 4):
        train_step(tracking, system, step, before_fold=reference.fold)
    for layer in tracking.layers:
        assert_bitwise(layer, tracking.tracker(layer).contribution_average(), reference.averages[layer])
    # An untracked layer's row moves are not followed (nothing reads them).
    system.relocate("road", 4)


def test_the_layers_filter_is_validated_against_the_model_and_the_cull(
    fake_mcmc: None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="nurec.systems.convergence_tracking"):
        tracking, _ = _built(layers=("background", "dynamic_rigids"))
    assert tracking.layers == ("background",) and "['dynamic_rigids']" in caplog.text
    with pytest.raises(ConvergenceTrackingError, match="none of which this model builds"):
        _built(layers=("trees",))
    # The config refuses a culled layer the tracker leaves out when it is parsed; a config built without validation
    # fails the assertion here.
    cull = {"enabled": True, "layers": ["road"], "cull_step": 10, "keep_n": 2}
    system = FakeTrackedSystem(ROWS, strategy=FakeStrategy(strategy_config(cull)))
    with pytest.raises(AssertionError, match=r"ranks \['road'\] by the tracker, which tracks \['background'\]"):
        build_convergence_tracking(system, tracker_config(layers=("background",)))


# --------------------------------------------------------------------------------------------- the donor gate
def test_the_donor_gate_is_built_and_its_excluded_share_logged_at_each_refresh(fake_mcmc: None) -> None:
    tracking, system = _built(
        refresh_steps=2,
        warmup_steps=2,
        donor_from_step=4,
        donor_exclude_rules=[{"low_contribution": True}],
        contribution_low_quantile=0.5,
    )
    gate = tracking.donor_gate
    assert gate is not None and gate.layer_ids == ("background", "road")
    for step in range(1, 4):
        train_step(tracking, system, step)
    assert gate.ineligible_rows("background") is None  # not acting before step 4
    system.strategy_object.donor_counts = {"background": torch.tensor([3, 9, 0, 1])}
    train_step(tracking, system, 4)
    assert system.logged == [("convergence/background_donor_excluded_share", 0.25)]
    mask = gate.ineligible_rows("background")
    tags = tracking.tracker("background").tags()
    assert (
        mask is not None and mask.tolist() == (((tags & CONTRIBUTION_LOW_BIT) != 0) & ((tags & LIVE_BIT) != 0)).tolist()
    )


def test_the_factory_refuses_a_donor_gate_it_cannot_drive(fake_mcmc: None) -> None:
    system = FakeTrackedSystem(ROWS, strategy=FakeStrategy(strategy_config()))
    system.strategy_object.config.exclude_layer_ids = ["road"]
    config = tracker_config(donor_from_step=4, donor_exclude_rules=[{"low_contribution": True}])
    with pytest.raises(TagDonorGateError, match=r"\['road'\]"):
        build_convergence_tracking(system, config)
    late = tracker_config(donor_from_step=20_000, donor_exclude_rules=[{"low_contribution": True}])
    with pytest.raises(TagDonorGateError, match="no donor draw to gate"):
        build_convergence_tracking(FakeTrackedSystem(ROWS), late)


def test_a_tracker_built_after_step_zero_warns_once_that_it_restarts(
    fake_mcmc: None, caplog: pytest.LogCaptureFixture
) -> None:
    system = FakeTrackedSystem(ROWS)
    system.step = 1200
    with caplog.at_level(logging.WARNING, logger="nurec.systems.convergence_tracking"):
        tracking = build_convergence_tracking(
            system, tracker_config(donor_from_step=1400, donor_exclude_rules=[{"low_contribution": True}])
        )
    warnings = [record.getMessage() for record in caplog.records if "a resumed run" in record.getMessage()]
    assert len(warnings) == 1 and "global step 1200" in warnings[0] and "donor gate" in warnings[0]
    assert tracking.tracker("background").birth_steps().tolist() == [1200] * ROWS["background"]


# --------------------------------------------------------------------------------------------- the warm-up cull
def test_the_cull_judges_and_ranks_rows_by_the_trackers_average_alone(fake_mcmc: None) -> None:
    """The warm-up cull reads nothing but the tracking's contribution: a row is judged when its contribution average
    is finite and positive, which is a row folded visible with a positive radius at least once (the reference counted
    here from the fake's renders and masks); the decision ranks the judged rows by the same average and culls the
    rest."""
    cull_block = {"enabled": True, "layers": ["background"], "cull_step": 4, "keep_n": 4}
    cull = WarmupCull(WarmupCullSettings(layers=("background",), cull_step=4, raw_cull_step=4, keep_n=4))
    strategy = FakeStrategy(strategy_config(cull_block))
    system = FakeTrackedSystem(ROWS, strategy=strategy, seed=4)
    system.config_block = tracker_config()
    tracking = build_convergence_tracking(system, system.config_block)
    provider = tracking.contribution
    assert tracking.restart_reason is None  # built at step 0, not a resume
    seen = torch.zeros(ROWS["background"], dtype=torch.bool)
    for step in range(1, 4):
        system.render()
        assert system.meta is not None
        system.visible["background"][:3] = False  # rows 0..2 are never folded visible
        counts = [system.layer_rows(layer) for layer in system.rendered]
        radii = dict(zip(system.rendered, torch.split(system.meta[RADII_PER_ROW_KEY], counts)))
        seen |= system.visible["background"] & (radii["background"] > 0)
        tracking.before_optimizer_step()
        for layer in system.rendered:
            tracking.note_layer_visibility(layer, system.visible[layer])
        system.optimiser_step()
        system.step = step
        tracking.after_step(step)
        tracking.after_strategy(step)
    values = provider("background")
    assert values is not None
    assert_bitwise("provider", values, tracking.tracker("background").contribution_average())
    assert provider("trees") is None
    keep, judged, stats = cull.decide("background", system.layer_rows("background"), values)
    assert torch.equal(judged, seen) and not bool(seen[:3].any()) and int(seen.sum()) > 4
    assert int((keep & judged).sum()) == 4 and stats["rows_before"] == ROWS["background"]
    assert not bool((keep & ~judged).any())  # unjudged rows are culled
    ranked = values[judged].sort(descending=True).values
    assert stats["threshold"] == float(ranked[3])
    # The cull is a relocation that drops rows and appends none; the tracker follows it.
    system.replace_rows("background", lambda tensor: tensor[keep])
    strategy.relocate(
        MCMCRowRelocation(
            step=4,
            keep_by_layer={"background": keep},
            appended_sources_by_layer={"background": torch.zeros(0, dtype=torch.int64)},
        )
    )
    assert tracking.tracker("background").rows == int(keep.sum())
    assert_bitwise("kept", tracking.tracker("background").contribution_average(), values[keep])


def test_the_tracker_errors_are_tracking_errors() -> None:
    assert issubclass(ConvergenceTrackingError, ConvergenceTrackerError)


# ------------------------------------------------------------------------------------------- the checkpoint
GATED: dict[str, Any] = {
    "refresh_steps": 2,
    "warmup_steps": 2,
    "donor_from_step": 4,
    "donor_exclude_rules": [{"low_contribution": True}],
    "contribution_low_quantile": 0.5,
}


def _events(system: FakeTrackedSystem, step: int) -> Callable[[], None] | None:
    """The strategy's batch-end work of the scenario: a relocation at step 3, an addition at step 7."""

    def relocation() -> None:
        system.relocate("background", step)

    def addition() -> None:
        system.add(("background", "road"), step, {"background": [0, 2], "road": [1]})

    return {3: relocation, 7: addition}.get(step)


def _run(tracking: ConvergenceTracking, system: FakeTrackedSystem, steps: range) -> None:
    for step in steps:
        train_step(tracking, system, step, strategy_work=_events(system, step))


def _copy_system(source: FakeTrackedSystem) -> FakeTrackedSystem:
    """A fake system holding the source's rows, parameters, random state and step (what a checkpoint restores)."""
    system = FakeTrackedSystem({layer: source.layer_rows(layer) for layer in source.densities}, seed=1)
    system.densities = {layer: densities.clone() for layer, densities in source.densities.items()}
    system.generator.set_state(source.generator.get_state())
    system.step = source.step
    return system


def _resumed_copy(
    source: FakeTrackedSystem, state: Mapping[str, object] | None, **overrides: object
) -> tuple[ConvergenceTracking, FakeTrackedSystem]:
    """A resumed run over a copy of ``source``, its tracking built from ``state``."""
    system = _copy_system(source)
    system.config_block = tracker_config(**{**GATED, **overrides})
    return build_convergence_tracking(system, system.config_block, resume_state=state), system


def _assert_same_trackers(actual: ConvergenceTracking, expected: ConvergenceTracking) -> None:
    for layer in expected.layers:
        got, want = actual.tracker(layer), expected.tracker(layer)
        assert_bitwise(f"{layer} average", got.contribution_average(), want.contribution_average())
        assert torch.equal(got.birth_steps(), want.birth_steps()), layer
        assert torch.equal(got.tags(), want.tags()), layer


def test_a_run_resumed_from_a_checkpoint_between_steps_continues_bitwise_as_the_uninterrupted_run(
    fake_mcmc: None, caplog: pytest.LogCaptureFixture
) -> None:
    """A checkpoint written after a batch end (the epoch-end save) holds every row's average, birth step and tag
    and the refresh counters: the resumed run's trackers, tags and donor exclusions follow the uninterrupted run's
    bitwise through relocation, addition and refreshes, with no restart warning."""
    uninterrupted, system = _built(**GATED)
    _run(uninterrupted, system, range(1, 6))
    state = uninterrupted.state_dict()
    assert state["step_pending"] is False and state["updates_total"] == 5
    with caplog.at_level(logging.INFO, logger="nurec.systems.convergence_tracking"):
        resumed, resumed_system = _resumed_copy(system, state)
    messages = [record.getMessage() for record in caplog.records]
    assert not any("restarts here" in message for message in messages)
    assert any("restored from the checkpoint at global step 5 (written after the batch end)" in m for m in messages)
    assert resumed.restart_reason is None  # the warm-up cull may resume inside its warm-up
    _assert_same_trackers(resumed, uninterrupted)

    _run(uninterrupted, system, range(6, 11))
    _run(resumed, resumed_system, range(6, 11))
    _assert_same_trackers(resumed, uninterrupted)
    for layer in ("background", "road"):
        gate, expected_gate = resumed.donor_gate, uninterrupted.donor_gate
        assert gate is not None and expected_gate is not None
        mask, expected = gate.ineligible_rows(layer), expected_gate.ineligible_rows(layer)
        assert mask is not None and expected is not None and torch.equal(mask, expected), layer
    assert resumed.state_dict()["updates_total"] == uninterrupted.state_dict()["updates_total"] == 10


def test_a_step_checkpoint_holds_the_sorted_rows_and_not_the_pending_fold(fake_mcmc: None) -> None:
    """The step checkpoint is written between the optimiser step and the system's batch end, after the Morton sort
    (reported through the strategy's permutation listener): the saved rows are the sorted ones, the step's fold is not
    in it, and the run resumed from it continues after that step without it (one fold fewer than the uninterrupted
    run, which then folds the step through the sort)."""
    uninterrupted, system = _built(**GATED)
    _run(uninterrupted, system, range(1, 6))
    captured: dict[str, object] = {}

    def checkpoint_callback() -> None:
        before = {layer: uninterrupted.tracker(layer).state_dict() for layer in uninterrupted.layers}
        order = system.reorder("background")
        captured["before"], captured["order"] = before, order
        captured["state"] = uninterrupted.state_dict()
        captured["system"] = _copy_system(system)  # the parameters and random state the checkpoint holds

    train_step(uninterrupted, system, 6, before_fold=checkpoint_callback)
    state = captured["state"]
    assert isinstance(state, dict) and state["step_pending"] is True and state["updates_total"] == 5
    before = captured["before"]
    order = captured["order"]
    assert isinstance(before, dict) and isinstance(order, Tensor) and not torch.equal(order, torch.arange(len(order)))
    for name in ("contribution", "birth", "tags"):
        assert torch.equal(state["trackers"]["background"][name], before["background"][name][order]), name
        assert torch.equal(state["trackers"]["road"][name], before["road"][name]), name

    copy = captured["system"]
    assert isinstance(copy, FakeTrackedSystem)
    resumed, resumed_system = _resumed_copy(copy, state)
    for layer in ("background", "road"):
        assert torch.equal(resumed.tracker(layer).tags(), state["trackers"][layer]["tags"]), layer
    _run(uninterrupted, system, range(7, 11))
    _run(resumed, resumed_system, range(7, 11))
    assert resumed.state_dict()["updates_total"] == uninterrupted.state_dict()["updates_total"] - 1 == 9


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"window_steps": 8}, "window_steps 4 -> 8"),
        (
            {"layers": ["background"], "donor_layers": ["background"]},
            "it tracks the layers ['background', 'road'], this run ['background']",
        ),
        ("version", "its format version is 0"),
    ],
)
def test_a_resume_state_that_does_not_fit_the_run_restarts_the_tracker_with_the_reason(
    fake_mcmc: None, caplog: pytest.LogCaptureFixture, change: object, reason: str
) -> None:
    tracking, system = _built(**GATED)
    _run(tracking, system, range(1, 5))
    state = tracking.state_dict()
    overrides: dict[str, object] = {}
    if change == "version":
        state["version"] = 0
    else:
        assert isinstance(change, dict)
        overrides = change
    with caplog.at_level(logging.WARNING, logger="nurec.systems.convergence_tracking"):
        resumed, _ = _resumed_copy(system, state, **overrides)
    warnings = [record.getMessage() for record in caplog.records if "restarts here" in record.getMessage()]
    assert len(warnings) == 1 and reason in warnings[0], warnings
    assert resumed.tracker("background").birth_steps().tolist() == [4] * system.layer_rows("background")
    # The warm-up cull refuses a resume inside its warm-up with this reason.
    assert resumed.restart_reason is not None and reason in resumed.restart_reason


def test_a_resume_without_tracker_state_restarts_with_its_reason(fake_mcmc: None) -> None:
    tracking, system = _built(**GATED)
    _run(tracking, system, range(1, 5))
    resumed, _ = _resumed_copy(system, None)
    assert resumed.restart_reason == "the checkpoint holds no tracker state"


def test_a_resume_state_over_other_row_counts_is_refused(fake_mcmc: None) -> None:
    tracking, system = _built(**GATED)
    _run(tracking, system, range(1, 3))
    state = tracking.state_dict()
    system.densities["road"] = system.densities["road"][:-1]
    with pytest.raises(ConvergenceTrackerError, match="covers 6 rows, the layer has 5"):
        _resumed_copy(system, state)


def test_the_checkpoint_key_names_the_tracker_state() -> None:
    assert CONVERGENCE_TRACKER_CHECKPOINT_KEY == "system.convergence_tracker"
