# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCMC strategy's warm-up cull on CPU layers.

Hand-built static layers with a stepped Adam optimizer, a ``row_ids`` buffer and the strategy's invisible-step counters.
The cull at its step's batch end must leave the parameters, every optimizer state tensor, the buffers, the counters,
the row lineage and a seed follower agreeing with the keep mask, with the lineage ids of the kept rows unchanged and in
order. The cull judges and ranks rows by the provider's value alone (finite and positive is judged, the rest is
culled) and follows no
rows itself: with the block on or off it adds no row listener, and with the block off nothing is built and no row is
touched. The config and the strategy refuse what the cull could not run.
"""

from __future__ import annotations

import logging

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from pydantic import ValidationError

from nurec.config.model import MCMCStrategyConfig
from nurec.models.gaussians.gaussians_model import BaseGaussianModel
from nurec.models.gaussians.strategies.mcmc import WARMUP_CULL_MARKER, MCMCRowRelocation, MCMCStrategy
from nurec.models.gaussians.strategies.selected_gaussian_nodes import SelectedGaussianNodes
from nurec.models.gaussians.strategies.test_utils import make_trainer_cfg
from nurec.models.gaussians.strategies.warmup_cull import WarmupCullError, require_cull_ran
from nurec.models.nn_extensions import TypedModuleDict
from nurec.systems.row_lineage import RowLineage


_MCMC = "nurec.models.gaussians.strategies.mcmc"
CPU = torch.device("cpu")
LIVE = 0.5
DEAD = 0.001
SCALING = 2.0  # trainer.training_step_scaling_factor
RAW_CULL_STEP = 200  # config step: trainer step 100 at the test scaling factor
CULL_STEP = 100
BACKGROUND_ROWS = 300
ROAD_ROWS = 20
PARAMETER_NAMES = (
    "positions",
    "rotations",
    "scales",
    "densities",
    "extra_signal",
    "camera_extra_signal",
    "lidar_extra_signal",
)


class _Layer(BaseGaussianModel):
    """A static layer with the row parameters, one stepped Adam optimizer (groups named ``<layer>.<parameter>`` as the
    real layers name them) and a ``row_ids`` buffer. ``frozen`` names parameters left out of the optimizer with
    ``requires_grad`` off."""

    config: Any
    row_ids: torch.Tensor

    def __init__(self, layer: str, opacities: list[float], first_id: int, frozen: tuple[str, ...] = ()) -> None:
        torch.nn.Module.__init__(self)
        self.config = cast(Any, SimpleNamespace(density_activation="sigmoid", scale_activation="exp"))
        self.density_activation = cast(Any, torch.sigmoid)
        self.register_buffer("_device_indicator", torch.tensor(0), persistent=False)
        count = len(opacities)
        rows = torch.arange(count, dtype=torch.float32) + first_id
        self.positions = torch.nn.Parameter(rows[:, None].expand(-1, 3).clone())
        self.rotations = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(count, -1).clone())
        self.scales = torch.nn.Parameter(torch.full((count, 3), -3.0) + rows[:, None] * 1e-3)
        self.densities = torch.nn.Parameter(torch.logit(torch.tensor(opacities))[:, None])
        self.extra_signal = torch.nn.Parameter(rows[:, None].expand(-1, 2).clone())
        self.camera_extra_signal = torch.nn.Parameter(rows[:, None].clone())
        self.lidar_extra_signal = torch.nn.Parameter(rows[:, None].clone())
        self.register_buffer("row_ids", torch.arange(count, dtype=torch.int64) + first_id)
        for name in frozen:
            getattr(self, name).requires_grad_(False)
        trained = [(name, getattr(self, name)) for name in PARAMETER_NAMES if name not in frozen]
        optimizer = torch.optim.Adam(
            [{"params": [parameter], "name": f"{layer}.{name}"} for name, parameter in trained]
        )
        self.optimizers = [{"optimizer": optimizer}]
        # One step with row-distinct gradients, so every row has its own optimizer state.
        for index, (_, parameter) in enumerate(trained):
            shape = (count,) + (1,) * (parameter.ndim - 1)
            parameter.grad = (rows.reshape(shape) + index + 1.0).expand_as(parameter).clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def get_additional_buffers(self) -> dict[str, torch.Tensor]:
        return {"row_ids": self.row_ids}

    def register_mcmc_parameter_hooks(self, name: str, parameter: torch.nn.Parameter) -> None:
        self.hooked = [*getattr(self, "hooked", []), name]


def _nodes(background_rows: int = BACKGROUND_ROWS, frozen: tuple[str, ...] = ()) -> TypedModuleDict[BaseGaussianModel]:
    background = [DEAD if row % 10 == 9 else LIVE for row in range(background_rows)]
    nodes: TypedModuleDict[BaseGaussianModel] = TypedModuleDict(
        cast(
            Any,
            {
                "background": _Layer("background", background, 0, frozen),
                "road": _Layer("road", [LIVE] * ROAD_ROWS, 10_000),
            },
        )
    )
    for layer_id, model in nodes.items():
        model.refresh_mcmc_scene(layer_id)
    return nodes


def _config(warmup_cull: dict[str, Any] | None, **overrides: Any) -> MCMCStrategyConfig:
    config: dict[str, Any] = {
        "name": "mcmc",
        "relocate": {
            "start_iteration": 2_000,
            "end_iteration": 100_000,
            "frequency": 2_000,
            "max_invisible_steps": 400,
        },
        "add": {"start_iteration": 2_000, "end_iteration": 100_000, "frequency": 2_000, "max_n_gaussians": 100_000},
        "perturb": {"start_iteration": 100_000, "end_iteration": 200_000},
        "binom_n_max": 51,
        "opacity_threshold": 0.005,
        "exclude_layer_ids": [],
    }
    if warmup_cull is not None:
        config["warmup_cull"] = warmup_cull
    config.update(overrides)
    return MCMCStrategyConfig.model_validate(config)


def _cull_block(**overrides: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "enabled": True,
        "layers": ["background"],
        "cull_step": RAW_CULL_STEP,
        "keep_n": 150,
    }
    block.update(overrides)
    return block


def _strategy(config: MCMCStrategyConfig, nodes: TypedModuleDict[BaseGaussianModel], **trainer: Any) -> MCMCStrategy:
    trainer_config = make_trainer_cfg().model_copy(update={"training_step_scaling_factor": SCALING, **trainer})
    with patch("gsplat.has_reloc", return_value=True):
        strategy = MCMCStrategy(
            config=config, trainer_config=trainer_config, init_from_datasource=False, gaussians_nodes=nodes
        )
    strategy.maybe_initialize_buffers(nodes)
    return strategy


def _system() -> Any:
    logged: dict[str, float] = {}
    return SimpleNamespace(
        logger_enabled=True, logged=logged, log=lambda name, value, prog_bar=False: logged.__setitem__(name, value)
    )


def _rank_by_row(nodes: TypedModuleDict[BaseGaussianModel]) -> Any:
    """A cull signal provider: background row r carries r + 1, except rows 0..9, which carry 0 (never seen visible, so
    unjudged); the top 150 of the 290 judged rows are rows 150..299."""

    def provider(layer: str) -> torch.Tensor | None:
        if layer != "background":
            return None
        values = torch.arange(nodes[layer].get_num_gaussians(), dtype=torch.float32) + 1.0
        values[:10] = 0.0
        return values

    return provider


def _batch_end(strategy: MCMCStrategy, nodes: TypedModuleDict[BaseGaussianModel], step: int, system: Any) -> None:
    strategy.update_step_train_batch_end(0, step, cast(Any, None), system, nodes)


def _lineage(nodes: TypedModuleDict[BaseGaussianModel], tmp_path: Path) -> RowLineage:
    return RowLineage(
        {"background": nodes["background"].get_num_gaussians(), "road": ROAD_ROWS},
        0,
        CPU,
        tmp_path / "lineage.jsonl",
        lambda layer: nodes[layer].get_num_gaussians(),
    )


class _SeedFollower:
    """A row listener that follows a few seed rows through every relocation's keep mask."""

    def __init__(self, rows: list[int]) -> None:
        self.rows = torch.tensor(rows, dtype=torch.int64)
        self.events: list[MCMCRowRelocation] = []

    def rows_relocated(self, relocation: MCMCRowRelocation) -> None:
        self.events.append(relocation)
        keep = relocation.keep_by_layer["background"]
        new_index = torch.cumsum(keep.to(torch.int64), dim=0) - 1
        self.rows = new_index[self.rows[keep[self.rows]]]


def test_the_cull_shrinks_every_row_state_and_tells_the_followers(tmp_path: Path) -> None:
    nodes = _nodes(frozen=("lidar_extra_signal",))
    strategy = _strategy(_config(_cull_block()), nodes)
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    cull = strategy.warmup_cull
    assert cull is not None
    # Raw steps are divided by the step scaling factor once: raw 200 is global step 100.
    assert (cull.settings.raw_cull_step, cull.settings.cull_step) == (RAW_CULL_STEP, CULL_STEP)
    background = cast(_Layer, nodes["background"])
    counters = torch.arange(BACKGROUND_ROWS, dtype=torch.int32)
    strategy.invisible_steps["background"] = torch.nn.Parameter(counters.clone(), requires_grad=False)
    # The cull follows no rows itself: the tracker behind its provider does.
    assert strategy._row_relocation_listeners is None and strategy._row_addition_listeners is None
    assert strategy._row_permutation_listeners is None
    lineage = _lineage(nodes, tmp_path)
    lineage.attach(strategy)
    follower = _SeedFollower([3, 160, 299, 40])
    strategy.add_row_relocation_listener(follower.rows_relocated)
    before = {name: getattr(background, name).detach().clone() for name in PARAMETER_NAMES}
    optimizer = background.optimizers[0]["optimizer"]
    state_before = {
        group["name"]: {key: value.clone() for key, value in optimizer.state[group["params"][0]].items()}
        for group in optimizer.param_groups
    }
    road_positions = nodes["road"].positions
    system = _system()

    _batch_end(strategy, nodes, 1, system)
    assert strategy.may_mutate_topology_at(CULL_STEP) and not strategy.may_mutate_topology_at(CULL_STEP - 1)
    with patch(f"{_MCMC}.log") as log:
        _batch_end(strategy, nodes, CULL_STEP, system)

    # Rows 0..9 carry 0 (never seen: unjudged, culled); the top 150 judged rows are rows 150..299.
    keep = torch.zeros(BACKGROUND_ROWS, dtype=torch.bool)
    keep[150:] = True
    kept = int(keep.sum())
    assert background.get_num_gaussians() == kept == 150
    for name in PARAMETER_NAMES:
        parameter = getattr(background, name)
        assert isinstance(parameter, torch.nn.Parameter)
        torch.testing.assert_close(parameter.detach(), before[name][keep], rtol=0, atol=0)
        assert parameter.requires_grad is (name != "lidar_extra_signal")
    assert background.row_ids.tolist() == keep.nonzero().squeeze(1).tolist()
    for group in optimizer.param_groups:
        name = group["name"].split(".")[-1]
        assert group["params"][0] is getattr(background, name)
        state = optimizer.state[group["params"][0]]
        for key, value in state_before[group["name"]].items():
            expected = value if value.ndim == 0 else value[keep]
            torch.testing.assert_close(state[key], expected, rtol=0, atol=0)
    assert strategy.invisible_steps["background"].tolist() == counters[keep].tolist()
    assert sorted(set(background.hooked)) == sorted(set(PARAMETER_NAMES))
    scene = background.get_mcmc_scene()
    assert scene is not None and scene.num_gaussians() == kept and scene.splats["means"] is background.positions
    # The road is untouched.
    assert nodes["road"].positions is road_positions and nodes["road"].get_num_gaussians() == ROAD_ROWS
    # The followers: one relocation event with the keep mask and no appended rows; the lineage keeps the kept rows'
    # ids in order and issues none; the seeds moved to their rank among the kept rows (rows 3 and 40 were culled).
    assert strategy.topology_step == CULL_STEP
    (event,) = follower.events
    assert event.step == CULL_STEP and event.keep_by_layer["background"].tolist() == keep.tolist()
    assert event.appended_sources_by_layer["background"].numel() == 0
    assert lineage.ids("background").tolist() == keep.nonzero().squeeze(1).tolist()
    assert lineage.next_id("background") == BACKGROUND_ROWS and lineage.rows("road") == ROAD_ROWS
    lineage.check({"background": kept, "road": ROAD_ROWS})
    assert follower.rows.tolist() == [10, 149]
    # The counts in the log line and the logged scalar: 290 judged, 10 unjudged culled, the 150th value is 151.
    (line,) = [call for call in log.info.call_args_list if "warmup_cull step" in call.args[0]]
    assert line.args[1:10] == (CULL_STEP, "background", 300, 150, 290, 10, 0, 150, 151.0)
    assert system.logged == {"warmup_cull/background_rows_kept": 150.0}
    # Done: no second cull. The topology flag still answers True at the cull step (the composite asks it after the
    # batch end) and False elsewhere.
    assert cull.done and not cull.is_cull_step(CULL_STEP)
    assert strategy.may_mutate_topology_at(CULL_STEP) and not strategy.may_mutate_topology_at(CULL_STEP + 1)
    # The marker the checkpoint carries.
    assert strategy.warmup_cull_culled_at == CULL_STEP
    assert int(strategy.state_dict()[WARMUP_CULL_MARKER]) == CULL_STEP
    require_cull_ran(cull, CULL_STEP + 1)
    # Later batch ends run as usual.
    _batch_end(strategy, nodes, CULL_STEP + 1, system)


def test_off_by_default_nothing_is_built_and_no_row_moves() -> None:
    assert MCMCStrategyConfig.model_validate({"name": "mcmc"}).warmup_cull.enabled is False
    nodes = _nodes()
    strategy = _strategy(_config(None), nodes)
    assert strategy.warmup_cull is None
    assert strategy._row_relocation_listeners is None
    assert strategy._row_addition_listeners is None
    assert strategy._row_permutation_listeners is None
    parameters = {name: getattr(nodes["background"], name) for name in PARAMETER_NAMES}
    assert not strategy.may_mutate_topology_at(CULL_STEP)
    _batch_end(strategy, nodes, 1, _system())
    _batch_end(strategy, nodes, CULL_STEP, _system())
    for name, parameter in parameters.items():
        assert getattr(nodes["background"], name) is parameter
    assert strategy.topology_step is None


def test_a_resume_inside_the_warm_up_with_a_restarted_tracker_is_refused() -> None:
    """The tracker restarted at the resume (no tracker state in the checkpoint, or one that does not fit this run): its
    averages would cover only the steps after the resume, so they cannot rank the rows."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason="the checkpoint holds no tracker state")
    with pytest.raises(RuntimeError, match="inside the warm-up.*restarted.*the checkpoint holds no tracker state"):
        _batch_end(strategy, nodes, 50, _system())
    assert nodes["background"].get_num_gaussians() == BACKGROUND_ROWS


def test_a_resume_inside_the_warm_up_with_a_restored_tracker_culls_at_its_step() -> None:
    """The tracker restored its averages from the checkpoint, so the resumed run ranks the rows by the whole warm-up
    and culls at the cull step as an uninterrupted run does."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    system = _system()
    _batch_end(strategy, nodes, 50, system)
    assert nodes["background"].get_num_gaussians() == BACKGROUND_ROWS
    _batch_end(strategy, nodes, CULL_STEP, system)
    assert nodes["background"].get_num_gaussians() == 150 and strategy.warmup_cull_culled_at == CULL_STEP
    assert cast(_Layer, nodes["background"]).row_ids.tolist() == list(range(150, BACKGROUND_ROWS))


def test_the_marker_is_in_the_strategy_state_only_when_the_cull_is_on() -> None:
    on = _strategy(_config(_cull_block()), _nodes())
    assert int(on.state_dict()[WARMUP_CULL_MARKER]) == -1 and on.warmup_cull_culled_at == -1
    off = _strategy(_config(None), _nodes())
    assert WARMUP_CULL_MARKER not in off.state_dict() and off.warmup_cull_culled_at is None


def test_a_resume_from_the_checkpoint_written_at_the_cull_step_is_refused() -> None:
    """Lightning's checkpoint callback runs before the strategy's batch end, so the checkpoint of step C holds the layer
    un-culled and no marker; the resumed run's first batch end is C + 1. Refused, not a silent full-size run."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    positions = nodes["background"].positions
    with pytest.raises(RuntimeError, match="holds no cull marker") as refused:
        _batch_end(strategy, nodes, CULL_STEP + 1, _system())
    assert nodes["background"].positions is positions
    # Each case its own remedy: turning the cull off does not shrink the restored un-culled layer, so it is offered
    # only for a state trained with the cull off.
    message = str(refused.value)
    checkpoint_case, cull_off_case = message.split("If it is a state trained with the cull off")
    assert "resume from a checkpoint written after the cull step, or start the run afresh" in checkpoint_case
    assert "warmup_cull.enabled=false" not in checkpoint_case
    assert "warmup_cull.enabled=false" in cull_off_case


def test_a_resume_from_a_culled_state_leaves_the_rows_alone() -> None:
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    # The marker as a checkpoint written after the cull holds it; no provider is needed once the cull is done.
    result = strategy.load_state_dict({WARMUP_CULL_MARKER: torch.tensor(CULL_STEP)}, strict=False)
    assert WARMUP_CULL_MARKER not in result.missing_keys and not result.unexpected_keys
    positions = nodes["background"].positions
    system = _system()
    _batch_end(strategy, nodes, CULL_STEP + 500, system)
    _batch_end(strategy, nodes, CULL_STEP + 501, system)
    cull = strategy.warmup_cull
    assert cull is not None and cull.done and cull.resumed_after_cull_at == CULL_STEP
    assert nodes["background"].positions is positions and not cull.is_cull_step(CULL_STEP)


@pytest.mark.parametrize(
    ("trainer", "cull_step"),
    [
        ({"world_size": 2}, CULL_STEP // 2),
        ({"training_step_scaling_factor": 1.0}, 2 * CULL_STEP),
        ({"relative_schedule": False}, RAW_CULL_STEP),
    ],
    ids=["two_processes", "step_scaling_1", "absolute_schedule"],
)
def test_a_culled_state_loads_under_another_schedule_and_the_cull_is_done(
    trainer: dict[str, Any], cull_step: int
) -> None:
    """A state culled at trainer step 100 (one process, step scaling 2) loads into a strategy whose cull step is another:
    validation or test on two processes, a fine-tune at step scaling 1, an absolute schedule. The marker says the layer
    is culled; its step is not compared with this run's, so the load passes and the cull is done. Training on two
    processes is still refused at the first batch end; a fine-tune passes its own cull step without culling again."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes, **trainer)
    cull = strategy.warmup_cull
    assert cull is not None and cull.settings.cull_step == cull_step
    result = strategy.load_state_dict({WARMUP_CULL_MARKER: torch.tensor(CULL_STEP)}, strict=False)
    assert WARMUP_CULL_MARKER not in result.missing_keys and not result.unexpected_keys
    assert cull.done and cull.resumed_after_cull_at == CULL_STEP and not cull.is_cull_step(cull_step)
    positions = nodes["background"].positions
    system = _system()
    if trainer.get("world_size", 1) > 1:
        with pytest.raises(RuntimeError, match="single-process only.*trainer.world_size=2"):
            _batch_end(strategy, nodes, 1, system)
        return
    for step in (1, cull_step, cull_step + 1):
        _batch_end(strategy, nodes, step, system)
    assert nodes["background"].positions is positions and nodes["background"].get_num_gaussians() == BACKGROUND_ROWS
    require_cull_ran(cull, cull_step + 1)


def test_a_state_loaded_after_this_run_culled_changes_nothing() -> None:
    """Fit, then test from one of the run's checkpoints (``trainer.test(ckpt_path=...)`` after ``fit``): a culled
    state is loaded into the strategy whose cull already ran. The cull is done either way, so the load is a no-op."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    _batch_end(strategy, nodes, CULL_STEP, system)
    cull = strategy.warmup_cull
    assert cull is not None and cull.done and strategy.warmup_cull_culled_at == CULL_STEP
    strategy.load_state_dict(strategy.state_dict())
    assert cull.done and cull.resumed_after_cull_at is None and strategy.warmup_cull_culled_at == CULL_STEP
    assert nodes["background"].get_num_gaussians() == 150


def test_the_strategy_refuses_a_culled_layer_excluded_at_run_time() -> None:
    """component_only excludes a layer from densification at run time (a layer with a frozen track, a background with
    mixed region states) through a model_copy of the parsed config, which runs no validator: the strategy refuses to
    cull a layer densification sits out."""
    config = _config(_cull_block()).model_copy(update={"exclude_layer_ids": ["background"]})
    with pytest.raises(ValueError, match="warmup_cull.layers names \\['background'\\], which exclude_layer_ids"):
        _strategy(config, _nodes())


def test_a_weights_only_fine_tune_from_a_culled_state_restarts_without_a_cull() -> None:
    """A weights-only resume (``++resume_weights_only=true``) restarts global_step at 0 with the culled layer and its
    marker. The marker is applied as it is loaded, so the first batch end passes and the cull step's batch end does not
    cull again: no second cull, no WarmupCullError."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    strategy.load_state_dict({WARMUP_CULL_MARKER: torch.tensor(CULL_STEP)}, strict=False)
    cull = strategy.warmup_cull
    assert cull is not None and cull.done and cull.resumed_after_cull_at == CULL_STEP
    assert not cull.is_cull_step(CULL_STEP)
    positions = nodes["background"].positions
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    _batch_end(strategy, nodes, CULL_STEP, system)
    _batch_end(strategy, nodes, CULL_STEP + 1, system)
    assert nodes["background"].positions is positions and nodes["background"].get_num_gaussians() == BACKGROUND_ROWS
    require_cull_ran(cull, CULL_STEP + 1)


def test_a_culled_state_loads_strictly_with_the_cull_off_or_stood_down(caplog: pytest.LogCaptureFixture) -> None:
    """The cull-off escape of a fine-tune from a culled checkpoint: the state carries the marker, this strategy has no
    buffer for it. Dropped with a log line, not an unexpected key; the same for a cull that stood down."""
    off = _strategy(_config(None), _nodes())
    state = {**off.state_dict(), WARMUP_CULL_MARKER: torch.tensor(CULL_STEP)}
    with caplog.at_level(logging.INFO, logger=_MCMC):
        result = off.load_state_dict(state, strict=True)
    assert not result.unexpected_keys and not result.missing_keys and off.warmup_cull_culled_at is None
    assert any("warmup_cull is off here, the marker is dropped" in record.getMessage() for record in caplog.records)
    short = _strategy(_config(_cull_block()), _nodes(), max_steps=50)
    state = {**short.state_dict(), WARMUP_CULL_MARKER: torch.tensor(CULL_STEP)}
    with caplog.at_level(logging.INFO, logger=_MCMC):
        result = short.load_state_dict(state, strict=True)
    assert not result.unexpected_keys and not result.missing_keys and short.warmup_cull_culled_at is None
    assert any("standing down here, the marker is dropped" in record.getMessage() for record in caplog.records)


def test_a_state_without_the_marker_loads_strictly_with_the_cull_on() -> None:
    """A checkpoint of a run without the cull (another preset): strict loading passes, the marker stays -1 and the
    cull keeps this run's schedule."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    state = {key: value for key, value in strategy.state_dict().items() if key != WARMUP_CULL_MARKER}
    result = strategy.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    cull = strategy.warmup_cull
    assert strategy.warmup_cull_culled_at == -1 and cull is not None and not cull.done and cull.is_cull_step(CULL_STEP)


def test_a_batch_end_past_the_cull_step_without_the_cull_is_refused() -> None:
    """The cull step's batch end never ran (as when a frozen strategy skips it): the next one refuses."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    with pytest.raises(RuntimeError, match="past the cull step 100 and the cull has not run"):
        _batch_end(strategy, nodes, CULL_STEP + 1, system)
    cull = strategy.warmup_cull
    assert cull is not None
    with pytest.raises(WarmupCullError, match="the cull \\(step 100\\) never ran"):
        require_cull_ran(cull, CULL_STEP + 1)


@pytest.mark.parametrize("start", [CULL_STEP, 50])
def test_a_cull_at_or_after_the_distillation_start_is_refused(start: int) -> None:
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    system = _system()
    system.model = SimpleNamespace(_distillation_start_step=start)
    with pytest.raises(RuntimeError, match="controller distillation start"):
        _batch_end(strategy, nodes, 1, system)
    # A distillation start after the cull step is accepted.
    later = _strategy(_config(_cull_block()), _nodes())
    later.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    system.model = SimpleNamespace(_distillation_start_step=CULL_STEP + 1)
    _batch_end(later, nodes, 1, system)


def test_a_cull_with_no_row_seen_is_refused_before_any_row_changes() -> None:
    """Every row's value is zero (never seen visible) or NaN (not folded): no row is judged, and unjudged rows are
    culled, so the cull would keep none; refused before any row changes, the marker unset."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)

    def provider(layer: str) -> torch.Tensor | None:
        values = torch.zeros(nodes[layer].get_num_gaussians())
        values[::2] = float("nan")
        return values

    strategy.set_cull_signal_provider(provider, restart_reason=None)
    positions = nodes["background"].positions
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    with pytest.raises(WarmupCullError, match="would keep no row"):
        _batch_end(strategy, nodes, CULL_STEP, system)
    assert nodes["background"].positions is positions and nodes["background"].get_num_gaussians() == BACKGROUND_ROWS
    assert strategy.warmup_cull_culled_at == -1


def test_an_optimizer_group_the_walk_cannot_name_is_refused() -> None:
    nodes = _nodes(background_rows=20)
    background = nodes["background"]
    optimizer = background.optimizers[0]["optimizer"]
    optimizer.param_groups[0]["name"] = "background.unnamed"  # holds positions under another name
    strategy = _strategy(_config(_cull_block(keep_n=5)), nodes)
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    parameters = {name: getattr(background, name) for name in PARAMETER_NAMES}
    with pytest.raises(RuntimeError, match="refused before any row changed"):
        _batch_end(strategy, nodes, CULL_STEP, system)
    # Refused before the walk: every parameter is the same object, nothing is latched, the marker is unset.
    for name, parameter in parameters.items():
        assert getattr(background, name) is parameter, name
    assert background.get_num_gaussians() == 20
    background.raise_if_publication_failed()
    assert strategy.warmup_cull_culled_at == -1


@pytest.mark.parametrize(
    ("block", "overrides", "message"),
    [
        (_cull_block(), {"exclude_layer_ids": ["background"]}, "exclude_layer_ids"),
        (_cull_block(), {"independent_layer_max_n_gaussians": {"background": 10}}, "independent_layer_max_n"),
        (_cull_block(cull_step=None), {}, "needs cull_step"),
        (_cull_block(layers=["background", "background"]), {}, "lists a layer twice"),
        (_cull_block(keep_n=100_000), {}, "at or above add.max_n_gaussians 100000"),
        # Every culled layer keeps keep_n rows of the shared pool.
        (
            _cull_block(layers=["background", "road"], keep_n=50_000),
            {},
            "keeps 100000 rows \\(2 layers x keep_n 50000\\)",
        ),
        (_cull_block(keep_n=0), {}, "keep_n"),
        # An unknown key is refused, not ignored.
        (_cull_block(unknown_leaf=True), {}, "warmup_cull.unknown_leaf"),
    ],
)
def test_the_config_refuses(block: dict[str, Any], overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _config(block, **overrides)


def test_the_strategy_refuses_a_cull_it_could_not_run() -> None:
    with pytest.raises(ValueError, match="which this model does not have"):
        _strategy(_config(_cull_block(layers=["sky"])), _nodes())


def test_a_cull_after_the_run_s_last_step_stands_down(caplog: pytest.LogCaptureFixture) -> None:
    """A run shorter than the cull step (an SQA smoke, a test-data generator, --debug): like the other schedules, a
    step the run never reaches does nothing. One warning, no cull, no marker, no listener; the layers keep their rows
    and the training end has nothing to require."""
    nodes = _nodes()
    with caplog.at_level(logging.WARNING, logger=_MCMC):
        strategy = _strategy(_config(_cull_block()), nodes, max_steps=50)
    assert strategy.warmup_cull is None and strategy.warmup_cull_stood_down
    assert strategy.warmup_cull_culled_at is None and WARMUP_CULL_MARKER not in strategy.state_dict()
    assert any(
        "after the run's last trainer step 50: the cull stands down" in record.getMessage() for record in caplog.records
    )
    positions = nodes["background"].positions
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    _batch_end(strategy, nodes, 50, system)
    assert nodes["background"].positions is positions and nodes["background"].get_num_gaussians() == BACKGROUND_ROWS
    # Off and stood down look the same from outside, and the layers were never culled.
    off = _strategy(_config(None), _nodes())
    assert not off.warmup_cull_stood_down and off.warmup_cull is None


def test_a_multi_process_run_is_refused_at_the_first_batch_end_not_at_construction() -> None:
    """Validation, test and serving build the strategy too and do not run the cull, so it does not check them there; a
    training run (the first batch end) with more than one process is refused."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes, world_size=2)
    assert strategy.warmup_cull is not None and not strategy.warmup_cull_stood_down
    strategy.set_cull_signal_provider(_rank_by_row(nodes), restart_reason=None)
    with pytest.raises(RuntimeError, match="single-process only.*trainer.world_size=2") as refused:
        _batch_end(strategy, nodes, 1, _system())
    # the refusal names every leaf a multi-process run sets
    for leaf in (
        "warmup_cull.enabled=false",
        "convergence_tracker.enabled=false",
        "num_point_cloud_points=850000",
        "model/calib=free_pose",
    ):
        assert leaf in str(refused.value), leaf


def test_the_cull_ranks_by_the_installed_provider_and_leaves_rows_without_a_value_unjudged() -> None:
    """The cull asks the provider once per culled layer, at the cull, for the layer's current rows: row r carries
    1000 - r (the lowest rows rank highest), every row divisible by 7 has no value (NaN: unjudged) and rows 0..9 carry
    0 (never seen visible: unjudged). keep_n=100: the lowest-numbered 100 rows from 10 up that are not multiples of 7;
    the unjudged rows are culled."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block(keep_n=100)), nodes)
    calls: list[tuple[str, int]] = []

    def provider(layer: str) -> torch.Tensor | None:
        rows = nodes[layer].get_num_gaussians()
        calls.append((layer, rows))
        values = 1000.0 - torch.arange(rows, dtype=torch.float32)
        values[torch.arange(rows) % 7 == 0] = float("nan")
        values[:10] = 0.0
        return values

    strategy.set_cull_signal_provider(provider, restart_reason=None)
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    assert calls == []  # nothing is read before the cull
    with patch(f"{_MCMC}.log") as log:
        _batch_end(strategy, nodes, CULL_STEP, system)

    assert calls == [("background", BACKGROUND_ROWS)]
    candidates = [row for row in range(10, BACKGROUND_ROWS) if row % 7 != 0][:100]
    assert nodes["background"].get_num_gaussians() == 100
    assert cast(_Layer, nodes["background"]).row_ids.tolist() == candidates
    unknown = len([row for row in range(10, BACKGROUND_ROWS) if row % 7 == 0])
    (line,) = [call for call in log.info.call_args_list if "warmup_cull step" in call.args[0]]
    # judged, unjudged, no value, culled.
    assert line.args[5:9] == (290 - unknown, 10 + unknown, unknown, BACKGROUND_ROWS - 100)


def test_a_cull_without_a_provider_is_refused() -> None:
    """The config refuses a cull with the tracker off when it is parsed; a strategy reached without the provider (a
    config built without validation) fails the assertion at its first batch end."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block()), nodes)
    with pytest.raises(AssertionError, match="no cull signal provider is installed"):
        _batch_end(strategy, nodes, 1, _system())


def test_row_listeners_are_refused_with_cuboid_grouped_topology() -> None:
    nodes = _nodes()
    strategy = _strategy(_config(None), nodes)
    strategy.config.cuboid_grouped_layer_ids = ["barriers"]
    with pytest.raises(ValueError, match="do not follow cuboid-grouped topology"):
        strategy.add_row_addition_listener(lambda event: None)


def _rank_both(nodes: TypedModuleDict[BaseGaussianModel]) -> Any:
    """A cull signal provider with a value for every row of both layers: row r carries r + 1."""
    return lambda layer: torch.arange(nodes[layer].get_num_gaussians(), dtype=torch.float32) + 1.0


@pytest.mark.parametrize("failure", ["raise", "miscount"])
def test_a_cull_that_fails_after_a_layer_shrank_latches_every_culled_layer(failure: str) -> None:
    """The cull judges every layer, then shrinks them one by one; a failure after the first shrink (an exception, or a
    shrink that keeps another count than the rule decided) leaves a partly culled model. Every culled layer is latched,
    so neither another step nor a checkpoint runs on it, the marker stays unset and no follower hears of the cull."""
    nodes = _nodes()
    strategy = _strategy(_config(_cull_block(layers=["background", "road"])), nodes)
    strategy.set_cull_signal_provider(_rank_both(nodes), restart_reason=None)
    events: list[MCMCRowRelocation] = []
    strategy.add_row_relocation_listener(events.append)
    system = _system()
    _batch_end(strategy, nodes, 1, system)
    shrink = MCMCStrategy._shrink_layer
    shrunk: list[str] = []

    def failing_shrink(self: MCMCStrategy, layer_id: str, model: BaseGaussianModel, keep: torch.Tensor) -> int:
        if layer_id == "road" and failure == "raise":
            raise RuntimeError("the road layer could not be shrunk")
        shrunk.append(layer_id)
        kept = shrink(self, layer_id, model, keep)
        return kept - 1 if failure == "miscount" else kept

    message = "could not be shrunk" if failure == "raise" else "background kept 149 rows, the rule counted 150"
    with patch.object(MCMCStrategy, "_shrink_layer", failing_shrink), pytest.raises(RuntimeError, match=message):
        _batch_end(strategy, nodes, CULL_STEP, system)

    # The first layer shrank before the failure.
    assert shrunk == ["background"] and nodes["background"].get_num_gaussians() == 150
    for layer_id in ("background", "road"):
        with pytest.raises(RuntimeError, match="publication previously failed"):
            nodes[layer_id].raise_if_publication_failed()
    assert strategy.warmup_cull_culled_at == -1 and int(strategy.state_dict()[WARMUP_CULL_MARKER]) == -1
    assert events == [] and system.logged == {}
    cull = strategy.warmup_cull
    assert cull is not None and cull.done
    with pytest.raises(RuntimeError, match="publication previously failed"):
        _batch_end(strategy, nodes, CULL_STEP + 1, system)


def test_an_addition_at_the_cap_is_logged_once_per_pool() -> None:
    """A cap below the pool (a warm-up cull keeping more rows than add.max_n_gaussians allows, or a lowered cap) makes
    every addition event add nothing: said once per pool with its size and cap, not at every event."""
    nodes = _nodes()
    strategy = _strategy(_config(None), nodes)
    strategy._topology_step = 2_000
    shared = SelectedGaussianNodes(nodes, exclude_layer_ids=[])
    road = SelectedGaussianNodes(nodes, exclude_layer_ids=["background"])
    with patch(f"{_MCMC}.log") as log:
        strategy._add_to_pool(shared, BACKGROUND_ROWS)
        strategy._add_to_pool(shared, BACKGROUND_ROWS)
        strategy._add_to_pool(road, ROAD_ROWS)
        strategy._add_to_pool(road, ROAD_ROWS)
    lines = [call for call in log.info.call_args_list if "at or above its cap" in call.args[0]]
    assert [line.args[1:] for line in lines] == [
        (2_000, ["background", "road"], BACKGROUND_ROWS + ROAD_ROWS, BACKGROUND_ROWS),
        (2_000, ["road"], ROAD_ROWS, ROAD_ROWS),
    ]
    assert nodes["background"].get_num_gaussians() == BACKGROUND_ROWS and nodes["road"].get_num_gaussians() == ROAD_ROWS
