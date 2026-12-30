# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``system.convergence_tracker``: defaults, validation, and the block through the real Hydra composition.

The block lives only in the schema (car2sim_6cam names none of it), so a config without it parses as "off" with the
schema's defaults, and a launcher turns it on with the ``+`` form. Every bad leaf, and every leaf the schema does not
know (including the leaves the tracker no longer has), is refused at parse time. The Hydra tests compose car2sim_6cam
with the classic MCMC strategy (``CLASSIC``): the tracker follows that strategy's rows only, and car2sim_6cam itself
trains TamingGS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf
from pydantic import ValidationError

from nurec.config.nurec import NuRecConfig
from nurec.config.parse import parse_typed_config
from nurec.config.systems import (
    BaseGaussiansSystemConfig,
    ConvergenceTrackerConfig,
    TagDonorRule,
    check_tracker_layer_names,
)


PLACEHOLDER_PATH_ARGS = ["dataset.path=/does/not/matter", "out_dir=/does/not/matter", "++logger.run_id=tracker"]

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "refresh_steps": 250,
    "window_steps": 100,
    "warmup_steps": 500,
    "dead_opacity": 0.005,
    "contribution_low_quantile": 0.25,
    "donor_from_step": None,
    "donor_exclude_rules": (),
    "donor_layers": None,
    "donor_min_pool_share": 0.25,
    "layers": None,
}

# Leaves the tracker had while it had a research mode, a dump and byte-identical A/B switches: refused now.
REMOVED_LEAVES: dict[str, Any] = {
    "lean": True,
    "class_consecutive": 2,
    "thresholds": {"log_scale": 0.02},
    "min_axis": 1.0e-4,
    "normalisation": "none",
    "position_unit": "metres",
    "position_class": "quantile",
    "trend_window_refreshes": 4,
    "opacity_trend": 0.1,
    "shape_trend": 0.02,
    "event_born_refreshes": 10,
    "strict_rows": True,
    "dump": {"enabled": False},
    "reuse_renderer_radii": True,
    "trusted_remap": True,
    "donor_mask_shortcut": True,
    "lineage_parents_files": False,
    "step_timer": False,
    "fused_fold": True,
}


@pytest.fixture(scope="module")
def classic(tmp_path_factory: pytest.TempPathFactory) -> str:
    """car2sim_6cam with the classic MCMC strategy option, the strategy the tracker follows."""
    config = tmp_path_factory.mktemp("classic") / "car2sim_6cam_mcmc.yaml"
    config.write_text(
        "# @package _global_\ndefaults:\n  - /apps/prod/Hyperion-8.1/car2sim_6cam\n"
        "  - override /apps/prod/Hyperion-8.1/options/strategy: mcmc\n  - _self_\n"
    )
    return str(config)


def _parse(classic: str, args: list[str]) -> NuRecConfig:
    return parse_typed_config(classic, PLACEHOLDER_PATH_ARGS + args)


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(node, dict) or not node:
        return {prefix: node}
    leaves: dict[str, Any] = {}
    for key, value in node.items():
        leaves.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return leaves


def _typed_leaves(classic: str, args: list[str]) -> dict[str, Any]:
    container = OmegaConf.to_container(_parse(classic, args).to_dictconfig(), resolve=True)
    assert isinstance(container, dict)
    return _flatten(container)


def test_defaults() -> None:
    assert ConvergenceTrackerConfig().model_dump() == DEFAULTS


def test_the_field_sits_on_the_gaussian_system_config_with_the_class_default() -> None:
    field = BaseGaussiansSystemConfig.model_fields["convergence_tracker"]
    assert field.annotation is ConvergenceTrackerConfig
    assert field.default_factory is ConvergenceTrackerConfig


@pytest.mark.parametrize(
    "leaves",
    [
        {"refresh_steps": 0},
        {"refresh_steps": -250},
        {"refresh_steps": 2.5},
        {"window_steps": 0},
        {"warmup_steps": 0},
        {"warmup_steps": 249},  # shorter than one refresh window
        {"dead_opacity": 0.0},
        {"dead_opacity": 1.0},
        {"dead_opacity": -0.005},
        {"dead_opacity": float("nan")},
        {"dead_opacity": "0.005x"},
        {"enabled": "yes"},
        {"refresh_stpes": 250},
        {"contribution_low_quantile": 0.0},
        {"contribution_low_quantile": 1.0},
        *({name: value} for name, value in REMOVED_LEAVES.items()),
    ],
    ids=lambda leaves: str(leaves),
)
def test_each_bad_or_removed_leaf_is_refused(leaves: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ConvergenceTrackerConfig.model_validate(leaves)


def test_the_warm_up_must_cover_one_refresh_window() -> None:
    with pytest.raises(ValidationError, match="warmup_steps \\(100\\) must be at least refresh_steps \\(250\\)"):
        ConvergenceTrackerConfig.model_validate({"warmup_steps": 100})
    config = ConvergenceTrackerConfig.model_validate({"refresh_steps": 100, "warmup_steps": 100})
    assert (config.refresh_steps, config.warmup_steps) == (100, 100)


def test_good_leaves_are_kept() -> None:
    config = ConvergenceTrackerConfig.model_validate(
        {
            "enabled": True,
            "refresh_steps": 100,
            "window_steps": 50,
            "warmup_steps": 300,
            "dead_opacity": 0.01,
            "contribution_low_quantile": 0.9,
        }
    )
    assert (config.refresh_steps, config.window_steps, config.warmup_steps) == (100, 50, 300)
    assert (config.dead_opacity, config.contribution_low_quantile) == (0.01, 0.9)


# ── Through the real Hydra composition ──────────────────────────────────────────────────────────────────


def test_a_config_without_the_block_parses_as_off_with_schema_defaults(classic: str) -> None:
    leaves = _typed_leaves(classic, [])
    for key, value in _flatten(DEFAULTS).items():
        # The Hydra container holds sequences as lists (donor_exclude_rules is a tuple in the schema).
        expected = list(value) if isinstance(value, tuple) else value
        assert leaves[f"system.convergence_tracker.{key}"] == expected, key


def test_a_launcher_turns_it_on_with_plus_overrides_and_changes_only_those_leaves(classic: str) -> None:
    control = _typed_leaves(classic, [])
    arm = _typed_leaves(
        classic, ["+system.convergence_tracker.enabled=true", "+system.convergence_tracker.refresh_steps=100"]
    )
    missing = object()
    changed = {path for path in set(control) | set(arm) if control.get(path, missing) != arm.get(path, missing)}
    assert changed == {"system.convergence_tracker.enabled", "system.convergence_tracker.refresh_steps"}


def test_the_bare_form_is_refused_because_no_yaml_names_the_block(classic: str) -> None:
    with pytest.raises(ConfigCompositionException):
        _parse(classic, ["system.convergence_tracker.enabled=true"])


def test_a_misspelled_invalid_or_removed_override_is_refused_at_parse_time(classic: str) -> None:
    for override in (
        "+system.convergence_tracker.enabeld=true",
        "+system.convergence_tracker.warmup_steps=10",
        "+system.convergence_tracker.lean=true",
        "+system.convergence_tracker.fused_fold=true",
        "+system.convergence_tracker.dump.enabled=false",
    ):
        with pytest.raises(ValidationError):
            _parse(classic, [override])


# ── The tag donor gate ──────────────────────────────────────────────────────────────────────────────────────

LOW = {"low_contribution": True}


@pytest.mark.parametrize(
    "leaves",
    [
        {"donor_from_step": 2500},  # a start step without rules
        {"donor_exclude_rules": [LOW]},  # rules without a start step
        {"donor_layers": ["background"]},  # layers without a start step
        {"donor_from_step": 2500.0, "donor_exclude_rules": [LOW]},
        {"donor_from_step": 749, "donor_exclude_rules": [LOW]},  # before warmup_steps + refresh_steps
        {"donor_from_step": 2500, "donor_exclude_rules": [LOW], "donor_layers": []},
        {"donor_from_step": 2500, "donor_exclude_rules": [LOW], "donor_layers": ["road", "road"]},
        {"donor_from_step": 2500, "donor_exclude_rules": [{}]},  # no filter: every live row
        {"donor_from_step": 2500, "donor_exclude_rules": [{"low_contribution": "yes"}]},
        {"donor_from_step": 2500, "donor_exclude_rules": [{**LOW, "unknown_key": 1}]},
        # The class, birth and age filters of the research tracker are gone.
        {"donor_from_step": 2500, "donor_exclude_rules": [{"opacity": ["fading"]}]},
        {"donor_from_step": 2500, "donor_exclude_rules": [{**LOW, "born": "event"}]},
        {"donor_from_step": 2500, "donor_exclude_rules": [{**LOW, "age_max_refreshes": 2}]},
        {"donor_min_pool_share": 0.0},
        {"donor_min_pool_share": 1.5},
        {"donor_min_pool_share": float("nan")},
        {"donor_min_pool_share": 0.5},  # a non-default share without a start step
    ],
    ids=lambda leaves: str(leaves),
)
def test_each_bad_donor_leaf_is_refused(leaves: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ConvergenceTrackerConfig.model_validate(leaves)


def test_the_donor_refusals_say_why() -> None:
    with pytest.raises(ValidationError, match="donor_from_step is set but donor_exclude_rules is empty"):
        ConvergenceTrackerConfig.model_validate({"donor_from_step": 2500})
    with pytest.raises(ValidationError, match="donor_exclude_rules is set but donor_from_step is not"):
        ConvergenceTrackerConfig.model_validate({"donor_exclude_rules": [LOW]})
    with pytest.raises(ValidationError, match="sets no filter"):
        ConvergenceTrackerConfig.model_validate({"donor_from_step": 2500, "donor_exclude_rules": [{}]})
    lone_share = "donor_min_pool_share is set to 0.5 \\(default 0.25\\) but donor_from_step is not"
    with pytest.raises(ValidationError, match=lone_share):
        ConvergenceTrackerConfig.model_validate({"donor_min_pool_share": 0.5})
    # The default share without a start step is the off state; so is a full dump and re-validation of it.
    off = ConvergenceTrackerConfig.model_validate({"donor_min_pool_share": 0.25})
    assert ConvergenceTrackerConfig.model_validate(off.model_dump()).donor_from_step is None
    earliest = "donor_from_step \\(749\\) must be at least warmup_steps \\+ refresh_steps \\(750\\)"
    with pytest.raises(ValidationError, match=earliest):
        ConvergenceTrackerConfig.model_validate({"donor_from_step": 749, "donor_exclude_rules": [LOW]})


def test_good_donor_leaves_are_kept() -> None:
    config = ConvergenceTrackerConfig.model_validate(
        {
            "donor_from_step": 750,
            "donor_exclude_rules": [LOW, {"low_contribution": False}],
            "donor_layers": ["background"],
            "donor_min_pool_share": 0.5,
        }
    )
    assert config.donor_from_step == 750 and config.donor_layers == ("background",)
    assert config.donor_min_pool_share == 0.5
    assert config.donor_exclude_rules == (
        TagDonorRule(low_contribution=True),
        TagDonorRule(low_contribution=False),
    )


def test_the_shipped_tracker_block_parses_through_hydra(classic: str) -> None:
    """The car2sim_15k recipe's tracker block as ``+`` overrides."""

    stack = [
        "+system.convergence_tracker.enabled=true",
        "+system.convergence_tracker.contribution_low_quantile=0.9",
        "+system.convergence_tracker.donor_min_pool_share=0.08",
        "+system.convergence_tracker.donor_from_step=2500",
        "+system.convergence_tracker.donor_exclude_rules=[{low_contribution:true}]",
        "+system.convergence_tracker.donor_layers=[background,dynamic_rigids,dynamic_deformables]",
        "+system.convergence_tracker.layers=[background,dynamic_rigids,dynamic_deformables]",
    ]
    block = _parse(classic, stack).system.convergence_tracker
    assert block.enabled is True
    assert block.contribution_low_quantile == 0.9 and block.donor_min_pool_share == 0.08
    assert block.donor_from_step == 2500
    assert block.donor_exclude_rules == (TagDonorRule(low_contribution=True),)
    assert block.donor_layers == block.layers == ("background", "dynamic_rigids", "dynamic_deformables")


# ── The layers filter ───────────────────────────────────────────────────────────────────────────────────────

TRACKER_ON = [
    "+system.convergence_tracker.enabled=true",
    "+system.convergence_tracker.donor_from_step=2500",
    "+system.convergence_tracker.donor_exclude_rules=[{low_contribution:true}]",
]
RECIPE_LEAVES: dict[str, Any] = {
    "donor_from_step": 2500,
    "donor_exclude_rules": [{"low_contribution": True}],
    "donor_layers": ["background", "dynamic_rigids", "dynamic_deformables"],
}


@pytest.mark.parametrize(
    ("leaves", "message"),
    [
        ({"layers": []}, "non-empty with no duplicates"),
        ({"layers": ["background", "background"]}, "non-empty with no duplicates"),
        (
            {**RECIPE_LEAVES, "layers": ["background"]},
            "donor_layers names \\['dynamic_rigids', 'dynamic_deformables'\\]",
        ),
    ],
    ids=lambda value: str(value),
)
def test_each_bad_layers_filter_is_refused_with_its_reason(leaves: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ConvergenceTrackerConfig.model_validate(leaves)


@pytest.mark.parametrize(
    ("overrides", "leaf", "unknown"),
    [
        (
            [
                "+system.convergence_tracker.layers=[background,dynamic_rigid]",
                "+system.convergence_tracker.donor_layers=[background]",
            ],
            "layers",
            "dynamic_rigid",
        ),
        (["+system.convergence_tracker.donor_layers=[background,dynamic_rigid]"], "donor_layers", "dynamic_rigid"),
        (["+system.convergence_tracker.donor_layers=[sky]"], "donor_layers", "sky"),
    ],
    ids=("layers", "donor_layers", "donor_layers_only_unknown"),
)
def test_a_tracker_layer_name_that_is_not_a_model_layer_id_is_refused_at_parse_time(
    classic: str, overrides: list[str], leaf: str, unknown: str
) -> None:
    """A misspelling such as ``dynamic_rigid`` is no layer id of the preset's model.layers: refused by the full config,
    which holds both the system and the model (the tracker block alone cannot know the model's layer ids)."""

    message = f"system.convergence_tracker.{leaf} names \\['{unknown}'\\], which are not layer ids of model.layers"
    with pytest.raises(ValidationError, match=message):
        _parse(classic, TRACKER_ON + overrides)


def test_every_model_layer_id_is_accepted_whether_or_not_a_clip_builds_it(classic: str) -> None:
    """Every layer id of the preset's model.layers parses in layers (a clip that does not build one, such as a clip
    without pedestrian tracks for dynamic_deformables, is handled when training starts: skipped with a warning)."""

    model_layers = tuple(_parse(classic, []).model.layers)
    assert {"background", "dynamic_rigids", "dynamic_deformables"} <= set(model_layers)
    names = "[" + ",".join(model_layers) + "]"
    config = _parse(
        classic, ["+system.convergence_tracker.enabled=true", f"+system.convergence_tracker.layers={names}"]
    )
    assert config.system.convergence_tracker.layers == model_layers


def test_the_layer_name_check_reads_the_model_layer_ids() -> None:
    tracker = ConvergenceTrackerConfig.model_validate(
        {**RECIPE_LEAVES, "layers": ["background", "dynamic_rigids", "dynamic_deformables"]}
    )
    check_tracker_layer_names(tracker, ("background", "road", "dynamic_rigids", "dynamic_deformables"))
    with pytest.raises(ValueError, match="convergence_tracker.layers names \\['dynamic_deformables'\\]"):
        check_tracker_layer_names(tracker, ("background", "dynamic_rigids", "road"))
    unset = ConvergenceTrackerConfig.model_validate({})
    check_tracker_layer_names(unset, ())  # nothing named, nothing to check


def test_a_layers_filter_with_the_donor_gate_needs_explicit_donor_layers(classic: str) -> None:
    """With ``layers`` set and the donor gate on, ``donor_layers`` None would quietly narrow the gate to the tracked
    layers: refused, asking for the gated layers by name. Named explicitly, or without the gate, it parses."""

    gate = {"donor_from_step": 2500, "donor_exclude_rules": [{"low_contribution": True}]}
    with pytest.raises(ValidationError, match="set convergence_tracker.donor_layers to the layers the gate acts on"):
        ConvergenceTrackerConfig.model_validate({**gate, "layers": ["background"]})
    explicit = ConvergenceTrackerConfig.model_validate(
        {**gate, "layers": ["background"], "donor_layers": ["background"]}
    )
    assert explicit.layers == explicit.donor_layers == ("background",)
    assert ConvergenceTrackerConfig.model_validate({"layers": ["background"]}).donor_layers is None
    assert ConvergenceTrackerConfig.model_validate(gate).donor_layers is None  # no filter: every tracked layer
    with pytest.raises(ValidationError, match="set convergence_tracker.donor_layers"):
        _parse(classic, TRACKER_ON + ["+system.convergence_tracker.layers=[background]"])


def test_the_layers_leaf_says_what_is_refused_and_what_is_skipped() -> None:
    description = ConvergenceTrackerConfig.model_fields["layers"].description
    assert description is not None
    for phrase in (
        "not a layer id of model.layers",
        "donor_layers left None",
        "a donor_layers entry missing from this list",
        "no named layer built",
        "a layer the warm-up cull ranks left untracked",
        "Skipped with a warning when training starts",
    ):
        assert phrase in description, phrase


def test_the_classic_base_trains_the_classic_mcmc_strategy(classic: str) -> None:
    assert Path(classic).is_file()
    assert _parse(classic, []).model.strategy.name == "mcmc"
