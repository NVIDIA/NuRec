# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from nurec.config.model import GSplatRendererConfig, ModelConfig, Thin3DGUTConfig
from nurec.models.gaussians.gaussians_composite import GaussiansComposite
from nurec.models.gaussians.gaussians_model import RigidGaussianModel
from nurec.models.gaussians.thin_3dgut import constrained_log_scales, project_log_scales_


def _config():
    return Thin3DGUTConfig(enabled=True, thickness_ratio=0.01, min_thickness=1e-6)


def test_projection_clears_only_clipped_normal_moments_and_preserves_parameter_identity():
    param = torch.nn.Parameter(torch.tensor([[0.1, 0.2, 0.3], [0.2, 0.05, 0.0002], [0.1, 0.2, 1e-8]]).log())
    before = param.detach().clone()
    optimizer = torch.optim.Adam([param], amsgrad=True)
    param.sum().backward()
    optimizer.step()  # Materialize real Adam state.
    with torch.no_grad():
        param.copy_(before)
    state_before = {key: value.clone() for key, value in optimizer.state[param].items()}

    project_log_scales_(param, _config(), [optimizer])

    assert optimizer.param_groups[0]["params"][0] is param
    torch.testing.assert_close(param[:, :2], before[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(param[:, 2].exp(), torch.tensor([0.001, 0.0002, 1e-6]))
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        expected = state_before[key].clone()
        expected[[0, 2], 2] = 0
        torch.testing.assert_close(optimizer.state[param][key], expected, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state[param]["step"], state_before["step"], rtol=0, atol=0)


def test_actual_scales_remain_thin_after_repeated_optimizer_steps():
    param = torch.nn.Parameter(torch.tensor([[0.1, 0.2, 0.5]]).log())
    optimizer = torch.optim.Adam([param], lr=0.1)
    project_log_scales_(param, _config(), [optimizer])
    for _ in range(5):
        optimizer.zero_grad()
        # Deliberately try to thicken z while shrinking x; the cap must track x.
        (param[:, 0] - param[:, 2]).sum().backward()
        optimizer.step()
        project_log_scales_(param, _config(), [optimizer])
        scales = param.exp()
        torch.testing.assert_close(scales[:, 2], scales[:, :2].amin(dim=-1) * 0.01)
        assert optimizer.state[param]["exp_avg"][0, 2] == 0


@pytest.mark.parametrize("count", [0, 3])
def test_projection_floor_and_idempotence(count):
    raw = torch.full((count, 3), -100.0)
    constrained = constrained_log_scales(raw, _config())
    torch.testing.assert_close(constrained[:, :2], raw[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(constrained[:, 2].exp(), torch.full((count,), 1e-6))
    torch.testing.assert_close(constrained_log_scales(constrained, _config()), constrained, rtol=0, atol=0)


def test_projection_accounts_for_anisotropic_track_scales():
    base = torch.tensor([[0.1, 0.2, 0.3], [0.1, 0.2, 1e-10]]).log()
    offsets = torch.tensor([[1.0, 1.0, 10.0], [1.0, 1.0, 0.1]]).log()
    result = constrained_log_scales(base, _config(), offsets)
    torch.testing.assert_close(result.exp()[:, 2], torch.tensor([0.0001, 1e-5]))
    torch.testing.assert_close((result + offsets).exp()[:, 2], torch.tensor([0.001, 1e-6]))


class _Node(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scales = torch.nn.Parameter(torch.tensor([[0.1, 0.2, 0.3]]).log())
        self.config = SimpleNamespace(scale_activation="exp")
        self.optimizers = [{"optimizer": torch.optim.Adam([self.scales])}]

    def raise_if_publication_failed(self):
        pass


def _composite(*, enabled=True):
    model = GaussiansComposite.__new__(GaussiansComposite)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        renderer=GSplatRendererConfig.model_validate({"name": "3dgut-gsplat", "thin_3dgut": {"enabled": enabled}})
    )
    model.gaussians_nodes = torch.nn.ModuleDict({"background": _Node()})
    model.gaussians_strategy = SimpleNamespace(serialization_state_dict_overrides=lambda nodes: {})
    model._distillation_active = False
    return model


def test_composite_projection_reaches_live_and_replaced_mcmc_parameters():
    model = _composite()
    node = model.gaussians_nodes["background"]
    model.enforce_thin_3dgut_parameters()
    torch.testing.assert_close(node.scales.exp(), torch.tensor([[0.1, 0.2, 0.001]]))
    # Topology operations replace Parameters: do not retain a stale cached reference.
    node.scales = torch.nn.Parameter(torch.tensor([[0.2, 0.3, 0.4], [0.3, 0.1, 0.4]]).log())
    node.optimizers = [{"optimizer": torch.optim.Adam([node.scales])}]
    model.enforce_thin_3dgut_parameters()
    torch.testing.assert_close(node.scales.exp()[:, 2], torch.tensor([0.002, 0.001]))


def test_disabled_constraint_leaves_actual_parameters_and_serialization_unchanged():
    model = _composite(enabled=False)
    param = model.gaussians_nodes["background"].scales
    version = param._version
    model.enforce_thin_3dgut_parameters()
    assert param._version == version
    assert model.gaussian_serialization_state_dict_overrides() == {}


@pytest.mark.parametrize("selected", [None, [], ["background"], ["other"]])
def test_layer_selection_controls_parameters_optimizer_and_export(selected):
    model = _composite()
    model.gaussians_nodes["other"] = _Node()
    model.config.renderer.thin_3dgut.layer_names = selected
    snapshots = {}
    for name, node in model.gaussians_nodes.items():
        optimizer = node.optimizers[0]["optimizer"]
        node.scales.sum().backward()
        optimizer.step()
        snapshots[name] = (node.scales.detach().clone(), optimizer.state[node.scales]["exp_avg"].clone())
    exported = model.gaussian_serialization_state_dict_overrides()
    model.enforce_thin_3dgut_parameters()
    for name, node in model.gaussians_nodes.items():
        before, moment = snapshots[name]
        state = node.optimizers[0]["optimizer"].state[node.scales]
        if selected is None or name in selected:
            torch.testing.assert_close(node.scales, constrained_log_scales(before, model.config.renderer.thin_3dgut))
            torch.testing.assert_close(exported[f"{name}.scales"], node.scales)
            assert state["exp_avg"][0, 2] == 0
        else:
            torch.testing.assert_close(node.scales, before, rtol=0, atol=0)
            torch.testing.assert_close(state["exp_avg"], moment, rtol=0, atol=0)
            assert f"{name}.scales" not in exported


def test_unselected_layer_retains_strategy_serialization_override():
    model = _composite()
    model.config.renderer.thin_3dgut.layer_names = []
    guarded = torch.tensor([[0.1, 0.1, 0.1]]).log()
    model.gaussians_strategy.serialization_state_dict_overrides = lambda nodes: {"background.scales": guarded}
    assert model.gaussian_serialization_state_dict_overrides()["background.scales"] is guarded


@pytest.mark.parametrize("selected", [None, [], ["background"], ["typo"]])
def test_layer_names_validated_against_configured_layers(selected):
    model = _composite()
    model.config.renderer.thin_3dgut.layer_names = selected
    config = SimpleNamespace(renderer=model.config.renderer, layers={"background": object()})
    if selected == ["typo"]:
        with pytest.raises(ValueError, match="unknown layers"):
            ModelConfig.validate_thin_3dgut_layers(config)
    else:
        assert ModelConfig.validate_thin_3dgut_layers(config) is config


def test_composite_projects_frozen_rigid_parameters_with_track_offsets():
    model = _composite()
    node = RigidGaussianModel.__new__(RigidGaussianModel)
    torch.nn.Module.__init__(node)
    node.config = SimpleNamespace(scale_activation="exp")
    node.scales = torch.nn.Parameter(torch.tensor([[0.1, 0.2, 0.3]]).log(), requires_grad=False)
    node.track_scales = torch.nn.Parameter(torch.tensor([[1.0, 1.0, 10.0]]).log())
    node.gaussian_cuboid_ids = torch.tensor([0], dtype=torch.int32)
    model.gaussians_nodes = torch.nn.ModuleDict({"rigids": node})

    model.enforce_thin_3dgut_parameters()

    torch.testing.assert_close(node.scales.exp()[:, 2], torch.tensor([0.0001]))
    torch.testing.assert_close((node.scales + node.track_scales).exp()[:, 2], torch.tensor([0.001]))
    assert not node.scales.requires_grad


def test_serialization_composes_max_scale_guard_without_mutating_model():
    model = _composite()
    param = model.gaussians_nodes["background"].scales
    before = param.detach().clone()
    # The strategy can tighten the tangential scale just for export.
    model.gaussians_strategy.serialization_state_dict_overrides = lambda nodes: {
        "background.scales": torch.tensor([[0.01, 0.02, 0.001]]).log()
    }
    result = model.gaussian_serialization_state_dict_overrides()
    torch.testing.assert_close(result["background.scales"].exp(), torch.tensor([[0.01, 0.02, 0.0001]]))
    torch.testing.assert_close(param, before, rtol=0, atol=0)


def test_mcmc_noise_reads_projected_actual_scales(monkeypatch):
    import gsplat.strategy.ops as ops

    monkeypatch.setattr(ops, "_force_torch_backend", True)
    config = _config()
    scales = torch.nn.Parameter(torch.tensor([[0.1, 0.2, 0.3]]).log())
    project_log_scales_(scales, config)
    positions = torch.zeros(1, 3)
    ops.perturb_positions(
        positions=positions,
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        scales=scales,
        opacities=torch.tensor([-100.0]),
        noise_scale=1.0,
        noise=torch.ones_like(positions),
        k=0.0,  # Constant opacity weight sigmoid(0) = 1/2.
    )
    torch.testing.assert_close(positions, torch.tensor([[0.005, 0.02, 5e-7]]), atol=1e-12, rtol=1e-5)


@pytest.mark.parametrize("carry_scores", [False, True])
def test_mcmc_projects_after_each_topology_operation_before_noise(carry_scores):
    from nurec.models.gaussians.strategies.mcmc import MCMCStrategy

    model = _composite()
    node = model.gaussians_nodes["background"]
    observed = []
    relocate_config, add_config = object(), object()
    source_weights = {"background": torch.ones(1)} if carry_scores else None
    reindexed_weights = {"background": torch.full((1,), 2.0)} if carry_scores else None

    def mutate(nodes, **kwargs):
        with torch.no_grad():
            nodes["background"].scales[:, 2].fill_(0.0)
        if "reindex_values_by_owner" in kwargs:
            assert kwargs["reindex_values_by_owner"] is source_weights
            return reindexed_weights

    def observe_then_mutate(nodes, *, global_step, source_weights_by_owner):
        assert global_step == 1
        assert source_weights_by_owner is reindexed_weights
        observed.append(nodes["background"].scales.exp().detach().clone())
        mutate(nodes)

    strategy = SimpleNamespace(
        _warmup_cull=None,  # no warm-up cull (model.strategy.warmup_cull off)
        _topology_mutation_ops=lambda: [(relocate_config, mutate), (add_config, observe_then_mutate)],
        _is_topology_mutation_due=lambda step, config: True,
        _co_scheduled_source_weights=lambda due_operations, nodes: source_weights,
        _check_step_condition=lambda **kwargs: True,
        _is_max_scale_guard_due=lambda step: False,
        perturb_layers=lambda layers: observed.extend(gaussian.scales.exp().detach().clone() for _, gaussian in layers),
        config=SimpleNamespace(
            add=add_config,
            relocate=relocate_config,
            exclude_layer_ids=[],
            perturb=SimpleNamespace(start_iteration=0, end_iteration=10, frequency=1, max_position_offset_m={}),
        ),
    )
    MCMCStrategy._update_step_train_batch_end_impl(
        strategy,
        0,
        1,
        None,
        None,
        model.gaussians_nodes,
        parameter_constraint=model.enforce_thin_3dgut_parameters,
    )
    assert len(observed) == 2
    for scales in observed:
        torch.testing.assert_close(scales, torch.tensor([[0.1, 0.2, 0.001]]))
    assert node.scales is node.optimizers[0]["optimizer"].param_groups[0]["params"][0]
