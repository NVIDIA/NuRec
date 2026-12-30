# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import types

from typing import Any, cast
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch

from pytorch_lightning import LightningModule

from nurec.config.checkpoint import ArtifactConfig, MortonSortConfig
from nurec.config.model import GSplatRendererConfig
from nurec.config.systems import GaussiansSystemConfig
from nurec.models.gaussians.gaussians_composite import GaussiansComposite
from nurec.models.gaussians.strategies import gsplat_mcmc_adapter
from nurec.models.gaussians.strategies.gsplat_mcmc_adapter import FRESH_UNIQUE_ID_GENERATION_CHECKPOINT_KEY
from nurec.systems.base import BaseSystem, BaseSystemSO
from nurec.systems.gaussians import GaussiansSystem


class _ScaleNode(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scales = torch.nn.Parameter(torch.log(torch.tensor([[4.0, 2.0, 1.0]])))
        self.config = types.SimpleNamespace(scale_activation="exp", create_unique_gaussian_ids=False)


class _SerializationGuardStrategy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def serialization_state_dict_overrides(self, gaussians_nodes: torch.nn.ModuleDict) -> dict[str, torch.Tensor]:
        self.calls += 1
        scales = cast(torch.Tensor, gaussians_nodes["background"].scales)
        return {"background.scales": scales.clamp(max=torch.log(torch.tensor(3.0)))}


class _GaussianModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gaussians_nodes = torch.nn.ModuleDict({"background": _ScaleNode()})
        self.gaussians_strategy = _SerializationGuardStrategy()
        self.config = types.SimpleNamespace(renderer=GSplatRendererConfig(name="3dgut-gsplat"))

    gaussian_serialization_state_dict_overrides = GaussiansComposite.gaussian_serialization_state_dict_overrides
    _thin_3dgut_track_offsets = staticmethod(GaussiansComposite._thin_3dgut_track_offsets)

    def raise_if_publication_failed(self) -> None:
        pass


def _system_with_disabled_cap(model: Any) -> GaussiansSystem:
    system = GaussiansSystem.__new__(GaussiansSystem)
    torch.nn.Module.__init__(system)
    system.config = cast(
        GaussiansSystemConfig,
        types.SimpleNamespace(training_scale_cap_by_layer_m={}),
    )
    system.model = model
    return system


def _serialized_artifact_checkpoint(compression_enabled: bool) -> dict:
    artifact_config = ArtifactConfig()
    artifact_config.checkpoint.fp16 = True
    artifact_config.compression.enabled = compression_enabled
    artifact_cache = types.SimpleNamespace(
        artifact_config=artifact_config,
        checkpoint=None,
    )
    model = types.SimpleNamespace(raise_if_publication_failed=lambda: None)
    system = types.SimpleNamespace(artifact_cache=artifact_cache, model=model)
    checkpoint = {"state_dict": {"model.weight": torch.ones(1, dtype=torch.float32)}}

    GaussiansSystem.serialize_artifact_checkpoint(cast(GaussiansSystem, system), checkpoint)

    return torch.load(io.BytesIO(artifact_cache.checkpoint.serialized), weights_only=False, map_location="cpu")


def test_compact_artifact_checkpoint_keeps_fp32_tensors():
    checkpoint = _serialized_artifact_checkpoint(compression_enabled=True)

    assert checkpoint["state_dict"]["model.weight"].dtype == torch.float32


def test_normal_artifact_checkpoint_honors_fp16_setting():
    checkpoint = _serialized_artifact_checkpoint(compression_enabled=False)

    assert checkpoint["state_dict"]["model.weight"].dtype == torch.float16


@pytest.mark.parametrize(
    "entrypoint",
    [
        lambda system: GaussiansSystem.forward(system, cast(Any, None)),
        lambda system: GaussiansSystem.training_losses(system, cast(Any, None), 0),
        lambda system: GaussiansSystem.validation_step(system, cast(Any, None), 0),
        lambda system: GaussiansSystem.test_step(system, cast(Any, None), 0),
    ],
)
def test_render_and_loss_entrypoints_reject_failed_publication_before_work(entrypoint) -> None:
    failure = RuntimeError("unsafe MCMC state")
    gate = MagicMock(side_effect=failure)
    system = cast(GaussiansSystem, types.SimpleNamespace(_raise_if_publication_failed=gate))

    with pytest.raises(RuntimeError, match="unsafe MCMC state"):
        entrypoint(system)

    gate.assert_called_once_with()


def test_train_sample_start_reaches_the_gaussians_strategy() -> None:
    # Without the sample start, MCMC deduplicates every accumulated sample after the first as a repeat of the same
    # render; without the step start on the first sample only, the step's pending visibility would be dropped (or
    # never reset) between samples.
    strategy = Mock()
    system = Mock(spec=GaussiansSystem)
    system.model = types.SimpleNamespace(gaussians_strategy=strategy)

    for sample_index in range(3):
        GaussiansSystem.on_train_sample_start(system, sample_index)

    assert strategy.mock_calls == [
        call.on_train_step_start(),
        call.on_train_sample_start(),
        call.on_train_sample_start(),
        call.on_train_sample_start(),
    ]


def test_publication_gate_uses_broadcast_exceptions_in_ddp() -> None:
    trainer = object()
    gate = MagicMock()
    system = cast(
        GaussiansSystem,
        types.SimpleNamespace(
            _trainer=trainer,
            _raise_if_publication_failed=gate,
        ),
    )
    sentinel = object()
    with (
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(torch.distributed, "get_world_size", return_value=2),
        patch("nurec.utils.trainer.BroadcastExceptions", return_value=sentinel) as broadcast,
    ):
        context = GaussiansSystem._mcmc_exception_context(system)

    assert context is sentinel
    broadcast.assert_called_once_with(trainer)

    GaussiansSystem.preflight_distributed_checkpoint_state_dict(system)
    gate.assert_called_once_with()


def test_publication_gate_does_not_construct_broadcast_context_without_ddp() -> None:
    system = cast(GaussiansSystem, types.SimpleNamespace(_trainer=None))

    with (
        patch.object(torch.distributed, "is_initialized", return_value=False),
        patch("nurec.utils.trainer.BroadcastExceptions") as broadcast,
        GaussiansSystem._mcmc_exception_context(system),
    ):
        pass

    broadcast.assert_not_called()


def test_root_state_dict_hook_guards_checkpoint_without_mutating_live_state():
    system = _system_with_disabled_cap(_GaussianModel())
    cast(Any, system)._trainer = types.SimpleNamespace()
    system._serialization_state_dict_hook_handle = None
    system._register_serialization_state_dict_hook()
    system._register_serialization_state_dict_hook()

    state_dict = system.state_dict()

    scales_key = "model.gaussians_nodes.background.scales"
    expected_scales = torch.tensor([[3.0, 2.0, 1.0]])
    torch.testing.assert_close(torch.exp(state_dict[scales_key]), expected_scales)
    torch.testing.assert_close(
        torch.exp(system.model.gaussians_nodes["background"].scales),
        torch.tensor([[4.0, 2.0, 1.0]]),
    )
    assert system.model.gaussians_strategy.calls == 1

    artifact_config = ArtifactConfig()
    artifact_cache = types.SimpleNamespace(artifact_config=artifact_config, checkpoint=None)
    system.artifact_cache = artifact_cache
    system.serialize_artifact_checkpoint({"state_dict": state_dict})
    artifact_checkpoint = torch.load(
        io.BytesIO(artifact_cache.checkpoint.serialized),
        weights_only=False,
        map_location="cpu",
    )
    torch.testing.assert_close(torch.exp(artifact_checkpoint["state_dict"][scales_key]), expected_scales)


def _morton_sort_calls(morton_sort: MortonSortConfig) -> list[dict]:
    """Run the checkpoint-capture hook against a stub model and report how it was called."""
    calls: list[dict] = []
    model = types.SimpleNamespace(
        has_saved_training_parameters=lambda: False,
        morton_sort_gaussians=lambda **kwargs: calls.append(kwargs),
    )
    system = types.SimpleNamespace(
        cached_config=types.SimpleNamespace(checkpoint=types.SimpleNamespace(morton_sort=morton_sort)),
        model=model,
    )

    GaussiansSystem.maybe_morton_sort_gaussians(cast(GaussiansSystem, system))

    return calls


def test_morton_sort_hands_the_model_the_configured_settings():
    # A field the hook never forwards is silently ignored, and the run looks like it honoured the yaml.
    morton_sort = MortonSortConfig(enabled=True, sort_track_layers=True, voxel_size=0.25)

    assert _morton_sort_calls(morton_sort) == [{"sort_track_layers": True, "voxel_size": 0.25}]


def test_morton_sort_leaves_the_model_alone_when_disabled():
    assert _morton_sort_calls(MortonSortConfig(enabled=False)) == []


def test_checkpoint_capture_enforces_thin_scales_and_flushes_the_strategy_before_morton_sort():
    # Keep the representation constrained before checkpoint sorting captures it, and apply the strategy's pending
    # per-step state (accumulated visibility) before rows move. The Lightning-side wiring stops here, so nothing else
    # pins that the hook delegates.
    events = Mock()
    nodes = object()
    system = _system_with_disabled_cap(
        types.SimpleNamespace(
            enforce_thin_3dgut_parameters=events.enforce_thin,
            gaussians_strategy=events.strategy,
            gaussians_nodes=nodes,
            controller_distillation_active=False,
        )
    )
    system.maybe_morton_sort_gaussians = events.morton_sort

    GaussiansSystem.on_before_checkpoint_capture(system)

    assert events.mock_calls == [
        call.enforce_thin(preserve_teacher=False),
        call.strategy.on_before_checkpoint_capture(nodes),
        call.morton_sort(),
    ]


def test_state_dict_and_artifact_contain_thin_scales_after_strategy_guard():
    system = _system_with_disabled_cap(_GaussianModel())
    system.model.config.renderer.thin_3dgut.enabled = True
    system._serialization_state_dict_hook_handle = None
    system._register_serialization_state_dict_hook()
    state = system.state_dict()
    key = "model.gaussians_nodes.background.scales"
    torch.testing.assert_close(state[key].exp(), torch.tensor([[3.0, 2.0, 0.02]]))
    torch.testing.assert_close(system.model.gaussians_nodes["background"].scales.exp(), torch.tensor([[4.0, 2.0, 1.0]]))
    system.artifact_cache = types.SimpleNamespace(artifact_config=ArtifactConfig(), checkpoint=None)
    system.serialize_artifact_checkpoint({"state_dict": state})
    saved = torch.load(io.BytesIO(system.artifact_cache.checkpoint.serialized), weights_only=False, map_location="cpu")
    torch.testing.assert_close(
        saved["state_dict"][key].float().exp(), torch.tensor([[3.0, 2.0, 0.02]]), rtol=0.002, atol=1e-5
    )


def test_after_optimizer_hook_projects_before_topology_callbacks():
    system = _system_with_disabled_cap(
        types.SimpleNamespace(enforce_thin_3dgut_parameters=Mock(), controller_distillation_active=False)
    )
    GaussiansSystem._project_parameters_after_optimizer_step(system)
    system.model.enforce_thin_3dgut_parameters.assert_called_once_with(preserve_teacher=False)


class _IdNode(torch.nn.Module):
    """A Gaussian node reduced to its unique ids and the fresh-id allocation state."""

    gaussian_unique_ids: torch.Tensor

    def __init__(self, ids: list[int]) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(create_unique_gaussian_ids=True)
        self.register_buffer("gaussian_unique_ids", torch.tensor(ids, dtype=torch.int64))
        self.fresh_unique_id_generation = 0
        self.fresh_unique_id_step = -1
        self.fresh_unique_id_cursor = (-1, 0)


def _id_system(ids: list[int]) -> GaussiansSystem:
    system = GaussiansSystem.__new__(GaussiansSystem)
    LightningModule.__init__(system)
    model = _GaussianModel()
    model.gaussians_nodes = torch.nn.ModuleDict({"background": _IdNode(ids), "road": _IdNode([7])})
    cast(Any, model)._distillation_start_step = -1
    cast(Any, model).controller_distillation_active = False
    system.resume_weights_only = True
    system._convergence_tracking = None
    cast(Any, system).model = model
    artifact_config = ArtifactConfig()
    artifact_config.enabled = True
    cast(Any, system).artifact_cache = types.SimpleNamespace(artifact_config=artifact_config, checkpoint=None)
    cast(Any, system).cached_config = types.SimpleNamespace(
        checkpoint=types.SimpleNamespace(strip_optimizer=False, fp16=False)
    )
    return system


def test_restart_from_the_artifact_checkpoint_does_not_remint_its_ids() -> None:
    # A weights-only restart replays the step schedule, so the ids it mints must come from a generation the
    # checkpoint has never used. The artifact checkpoint is serialized inside the superclass save hook, so the
    # generation must be in the dict before that hook runs, or a restart from the artifact reuses generation 1.
    system = _id_system([3, 4])
    background = cast(_IdNode, system.model.gaussians_nodes["background"])
    for node in system.model.gaussians_nodes.values():
        cast(Any, node).fresh_unique_id_generation = 1
    background.fresh_unique_id_step = 600
    background.gaussian_unique_ids[1:] = gsplat_mcmc_adapter._mint_unique_ids(
        cast(Any, background), 1, torch.int64, torch.device("cpu")
    )

    def _serialize_only(checkpoint: dict) -> None:
        # Stands in for the rank-zero cache population; the artifact checkpoint is its first entry.
        system.serialize_artifact_checkpoint(cast(Any, checkpoint))

    checkpoint: dict[str, Any] = {"state_dict": system.state_dict()}
    with (
        patch.object(BaseSystem, "on_save_checkpoint"),
        patch.object(BaseSystemSO, "_populate_and_save_artifacts_rank_zero", side_effect=_serialize_only),
    ):
        system.on_save_checkpoint(cast(Any, checkpoint))
    artifact = torch.load(
        io.BytesIO(cast(Any, system.artifact_cache.checkpoint).serialized), weights_only=False, map_location="cpu"
    )
    assert checkpoint[FRESH_UNIQUE_ID_GENERATION_CHECKPOINT_KEY] == 1
    assert artifact[FRESH_UNIQUE_ID_GENERATION_CHECKPOINT_KEY] == 1
    saved_ids = set(artifact["state_dict"]["model.gaussians_nodes.background.gaussian_unique_ids"].tolist())

    restarted = _id_system([0, 0])
    with patch.object(
        BaseSystem,
        "on_load_checkpoint",
        side_effect=lambda loaded: torch.nn.Module.load_state_dict(restarted, loaded["state_dict"]),
    ):
        restarted.on_load_checkpoint(cast(Any, artifact))
    assert [cast(Any, node).fresh_unique_id_generation for node in restarted.model.gaussians_nodes.values()] == [2, 2]
    replayed = cast(_IdNode, restarted.model.gaussians_nodes["background"])
    replayed.fresh_unique_id_step = 600
    reminted = gsplat_mcmc_adapter._mint_unique_ids(cast(Any, replayed), 2, torch.int64, torch.device("cpu"))
    assert not set(reminted.tolist()) & saved_ids


def test_a_checkpoint_without_the_generation_key_is_bounded_by_its_ids() -> None:
    # Without the key, the ids the checkpoint holds still decide the generation: one minted in generation 3
    # moves the restart to generation 4, and a checkpoint with no fresh ids restarts in generation 1.
    for ids, expected in (([3, (1 << 62) | 3 << 54 | 600 << 34], 4), ([3, 4], 1)):
        source = _id_system(ids)
        restarted = _id_system([0, 0])
        checkpoint = {"state_dict": source.state_dict()}
        with patch.object(
            BaseSystem,
            "on_load_checkpoint",
            side_effect=lambda loaded: torch.nn.Module.load_state_dict(restarted, loaded["state_dict"]),
        ):
            restarted.on_load_checkpoint(cast(Any, checkpoint))
        generations = [cast(Any, node).fresh_unique_id_generation for node in restarted.model.gaussians_nodes.values()]
        assert generations == [expected, expected]


@pytest.mark.parametrize("legacy_generation", [None, 255])
def test_non_simuli_save_load_save_omits_id_generation(legacy_generation: int | None) -> None:
    source = _id_system([3, 4])
    restarted = _id_system([0, 0])
    for system in (source, restarted):
        for node in system.model.gaussians_nodes.values():
            cast(Any, node).config.create_unique_gaussian_ids = False
            delattr(node, "gaussian_unique_ids")
    checkpoint: dict[str, Any] = {"state_dict": source.state_dict()}
    with patch.object(BaseSystemSO, "on_save_checkpoint"):
        source.on_save_checkpoint(checkpoint)
    assert FRESH_UNIQUE_ID_GENERATION_CHECKPOINT_KEY not in checkpoint
    if legacy_generation is not None:
        checkpoint[FRESH_UNIQUE_ID_GENERATION_CHECKPOINT_KEY] = legacy_generation
    with patch.object(BaseSystemSO, "on_load_checkpoint"):
        restarted.on_load_checkpoint(checkpoint)
    # Reusing the loaded dict must also remove a legacy key from a non-ID run.
    with patch.object(BaseSystemSO, "on_save_checkpoint"):
        restarted.on_save_checkpoint(checkpoint)
    assert FRESH_UNIQUE_ID_GENERATION_CHECKPOINT_KEY not in checkpoint
    assert all(cast(Any, node).fresh_unique_id_generation == 0 for node in restarted.model.gaussians_nodes.values())
