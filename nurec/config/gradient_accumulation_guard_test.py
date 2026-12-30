# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guard: trainer.gradient_accumulation_steps > 1 needs train_batch_size=1 and an MCMC strategy (classic or TamingGS),
and refuses the features that read one forward per step (convergence tracker, pose-LM).

The validator only reads trainer, datamodule, model and system, so it is exercised directly
with lightweight stand-ins instead of a full NuRecConfig. The AEB preset is also composed through
the real Hydra/pydantic path, so a change to the car2sim_6cam base it inherits cannot silently break it.
"""

from types import SimpleNamespace

import pytest

from nurec.config.model import GsplatStrategyConfig, MCMCStrategyConfig, TamingGSMCMCStrategyConfig
from nurec.config.nurec import NuRecConfig
from nurec.config.optim import PoseLMOptimizerConfig
from nurec.config.parse import parse_typed_config


def _run_guard(
    *, steps: int, strategy, train_batch_size: int = 1, convergence_tracker: bool = False, calib=None
) -> None:
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(gradient_accumulation_steps=steps),
        datamodule=SimpleNamespace(train_batch_size=train_batch_size),
        model=SimpleNamespace(strategy=strategy, calib=calib),
        system=SimpleNamespace(convergence_tracker=SimpleNamespace(enabled=convergence_tracker)),
    )
    # Pydantic's runtime-callable decorator proxy is marked non-callable in its stubs.
    NuRecConfig._validate_gradient_accumulation(cfg)  # type: ignore[operator]


def _mcmc() -> MCMCStrategyConfig:
    return MCMCStrategyConfig.model_construct(name="mcmc")


def _gsplat() -> GsplatStrategyConfig:
    return GsplatStrategyConfig.model_construct(name="gsplat")


def test_accumulation_allows_mcmc():
    _run_guard(steps=6, strategy=_mcmc())


def test_accumulation_forbids_gsplat():
    with pytest.raises(ValueError, match=r"gradient_accumulation_steps=6 requires an MCMC strategy .* got 'gsplat'"):
        _run_guard(steps=6, strategy=_gsplat())


def test_no_accumulation_allows_gsplat():
    _run_guard(steps=1, strategy=_gsplat(), train_batch_size=4)


def test_accumulation_forbids_train_batch_size_gt_one():
    with pytest.raises(ValueError, match=r"requires datamodule.train_batch_size=1, got 4"):
        _run_guard(steps=6, strategy=_mcmc(), train_batch_size=4)


def test_accumulation_allows_taminggs_mcmc():
    _run_guard(steps=6, strategy=TamingGSMCMCStrategyConfig.model_construct(name="taminggs_mcmc"))


def test_accumulation_forbids_convergence_tracker():
    with pytest.raises(ValueError, match=r"system.convergence_tracker.enabled=true read one forward per step"):
        _run_guard(steps=6, strategy=_mcmc(), convergence_tracker=True)


def test_accumulation_forbids_pose_lm():
    calib = SimpleNamespace(camera=SimpleNamespace(enabled=True), optimizer=PoseLMOptimizerConfig.model_construct())
    with pytest.raises(ValueError, match=r"model.calib.optimizer.name=pose_lm read one forward per step"):
        _run_guard(steps=6, strategy=_mcmc(), calib=calib)


def test_no_accumulation_allows_convergence_tracker_and_pose_lm():
    calib = SimpleNamespace(camera=SimpleNamespace(enabled=True), optimizer=PoseLMOptimizerConfig.model_construct())
    _run_guard(steps=1, strategy=_mcmc(), convergence_tracker=True, calib=calib)


def test_aeb_batch_size_6_preset_composes_and_validates():
    config = parse_typed_config(
        "configs/apps/prod/Hyperion-8.1/car2sim_6cam_aeb_batch_size_6",
        ["dataset.path=/does/not/matter", "out_dir=/does/not/matter", "++logger.run_id=aeb_batch_size_6"],
    )
    assert config.trainer.gradient_accumulation_steps == 6
    assert config.datamodule.train_batch_size == 1
    assert isinstance(config.model.strategy, (MCMCStrategyConfig, TamingGSMCMCStrategyConfig))
