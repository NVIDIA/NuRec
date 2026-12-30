# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract and integration tests for the gsplat depth/normal regularizer."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

from gsplat.losses import depth_normal_consistency

import nurec.libs.losses.models.loss_fns  # noqa: F401

from nurec.config.model import GSplatRendererConfig
from nurec.config.nurec import NuRecConfig
from nurec.config.trainer import TrainerConfig
from nurec.libs.losses.models.render_losses import DepthNormalConsistencyLoss
from nurec.libs.losses.orchestration.config import (
    LossAggregatorBatchReturn,
    LossAggregatorReturn,
    LossItemConfig,
)
from nurec.utils.batch import CameraFrameLabels
from nurec.utils.types import RayFlags


def plane(dtype=torch.float64, device="cpu"):
    y, x = torch.meshgrid(
        torch.linspace(-0.2, 0.2, 9, dtype=dtype, device=device),
        torch.linspace(-0.2, 0.2, 11, dtype=dtype, device=device),
        indexing="ij",
    )
    # Non-pinhole rays and varying origins (rolling-shutter-like geometry).
    origins = torch.stack((y * 0.05, x * 0, y * 0.02), -1)
    directions = F.normalize(torch.stack((x + x**3, y, torch.ones_like(x)), -1), dim=-1)
    normal = F.normalize(torch.tensor([0.2, -0.15, -1.0], dtype=dtype, device=device), dim=0)
    distance = (-4.0 - (origins * normal).sum(-1)) / (directions * normal).sum(-1)
    opacity = torch.full_like(distance, 0.8)
    normals = opacity[..., None] * normal
    rays = torch.cat((origins, directions), -1)
    return distance, normals, opacity, rays, normal


def test_expected_distance_reconstructs_tilted_plane_from_general_rays():
    distance, normals, opacity, rays, normal = plane()
    result = depth_normal_consistency(distance, normals, opacity, rays, render_mode="Ed")
    assert result.valid.sum() == 7 * 9
    torch.testing.assert_close(result.loss, torch.zeros_like(distance), atol=1e-12, rtol=0)
    torch.testing.assert_close(result.surface_normals[result.valid], normal.expand(63, 3))


def test_reduced_normal_magnitude_produces_nonzero_loss():
    distance, normals, opacity, rays, _ = plane()
    result = depth_normal_consistency(distance, normals * 0.5, opacity, rays, render_mode="Ed")
    torch.testing.assert_close(result.loss[result.valid], torch.full((63,), 0.5, dtype=distance.dtype))


@pytest.mark.parametrize("invalid", ["nan", "jump", "opacity", "mask", "rays"])
def test_invalid_pixel_excludes_five_stencils_and_keeps_gradients_finite(invalid):
    distance, normals, opacity, rays, _ = plane()
    mask = torch.ones_like(distance, dtype=torch.bool)
    if invalid == "nan":
        distance[4, 5] = float("nan")
    elif invalid == "jump":
        distance[4, 5] *= 10
    elif invalid == "opacity":
        opacity[4, 5] = 0.1
    elif invalid == "rays":
        rays[4, 5, 3:] = 0
    else:
        mask[4, 5] = False
    distance.requires_grad_()
    normals.requires_grad_()
    result = depth_normal_consistency(distance, normals, opacity, rays, mask, render_mode="Ed")
    assert result.valid.sum() == 63 - 5
    result.loss.sum().backward()
    assert torch.isfinite(distance.grad).all()
    assert torch.isfinite(normals.grad).all()


def test_depth_normal_gradients_and_detach_depth():
    distance, normals, opacity, rays, _ = plane()
    normals = (normals * 0.8 + torch.tensor([0.05, 0, 0])).requires_grad_()
    distance.requires_grad_()
    opacity.requires_grad_()

    def fn(d, n, a):
        return depth_normal_consistency(d, n, a, rays, render_mode="Ed").loss

    assert torch.autograd.gradcheck(fn, (distance, normals, opacity), fast_mode=True)
    loss = depth_normal_consistency(distance, normals, opacity, rays, render_mode="Ed", detach_depth=True).loss.sum()
    dg, ng = torch.autograd.grad(loss, (distance, normals), allow_unused=True)
    assert dg is None
    assert ng.abs().sum() > 0


@pytest.mark.parametrize("size", [2, 5])
def test_no_valid_stencils_produce_differentiable_zero(size):
    distance = torch.ones(size, size, requires_grad=True)
    normals = torch.zeros(size, size, 3, requires_grad=True)
    result = depth_normal_consistency(
        distance, normals, torch.zeros_like(distance), torch.zeros(size, size, 6), render_mode="Ed"
    )
    assert not result.valid.any()
    assert result.loss.sum() == 0
    result.loss.sum().backward()
    assert torch.isfinite(distance.grad).all()
    assert torch.isfinite(normals.grad).all()


def make_loss(**kwargs):
    config = LossItemConfig(fn="normal_cosine", reduce={"name": "mean"}, lambda_=0.05, start_step=7000, **kwargs)
    trainer = TrainerConfig(
        max_epochs=1,
        check_val_every_n_epoch=1,
        precision="32",
        log_every_n_steps=1,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    return DepthNormalConsistencyLoss(config, trainer)


def make_model(distance_mode="expected", enable_features=True, lidar_distance_mode="auto"):
    renderer = GSplatRendererConfig(
        name="3dgut-gsplat",
        use_rays=True,
        distance_mode_camera=distance_mode,
        distance_mode_lidar=lidar_distance_mode,
        outputs={"camera": {"enable_features": enable_features, "enable_distance": True, "enable_normals": True}},
    )
    return NS(config=NS(renderer=renderer))


@pytest.mark.parametrize("enable_features", [False, True])
@pytest.mark.parametrize("distance_mode", ["expected", "accumulated"])
@pytest.mark.parametrize("semantic_classes", [None, []])
def test_adapter_forwards_camera_render_mode_and_propagates_backend_rejection(
    monkeypatch, enable_features, distance_mode, semantic_classes
):
    distance, normals, opacity, rays, _ = plane()
    if distance_mode == "accumulated":
        distance = distance * opacity
    labels = CameraFrameLabels(flags=torch.zeros(1, 9, 11, 1, dtype=torch.int32))
    target = NS(data=NS(camera=NS(labels=labels)), rendering=NS(camera=NS(rays=rays[None])))
    results = NS(rendered_cam=NS(distance=distance, normal=normals, opacity=opacity))
    model = make_model(distance_mode=distance_mode, enable_features=enable_features)
    loss = make_loss(semantic_classes=semantic_classes)
    modes = []

    def backend(*args, **kwargs):
        # Record the adapter's mode while preserving the real backend validation.
        modes.append(kwargs["render_mode"])
        return depth_normal_consistency(*args, **kwargs)

    monkeypatch.setattr("nurec.libs.losses.models.render_losses.depth_normal_consistency", backend)
    if distance_mode == "accumulated":
        with pytest.raises(ValueError, match="requires expected along-ray distance"):
            loss(results, target, model)
        expected_mode = "RGB-d" if enable_features else "d"
    else:
        result = loss(results, target, model)
        assert result.reduce_mask.sum() == (0 if semantic_classes == [] else 63)
        assert result.reduced_value.item() == pytest.approx(0, abs=1e-12)
        expected_mode = "RGB-Ed" if enable_features else "Ed"
    assert modes == [expected_mode]


@pytest.mark.parametrize("distance_mode", ["expected", "accumulated"])
@pytest.mark.parametrize("weight", [0.0, 0.01])
@pytest.mark.parametrize("lidar_distance_mode", ["auto", "expected", "accumulated"])
def test_configuration_requires_expected_camera_distance_only_when_dn_enabled(
    distance_mode, weight, lidar_distance_mode
):
    cfg = NS(
        model=make_model(distance_mode=distance_mode, lidar_distance_mode=lidar_distance_mode).config,
        loss={"depth_normal_consistency": LossItemConfig(fn="normal_cosine", reduce={"name": "mean"}, lambda_=weight)},
    )
    if weight > 0 and distance_mode == "accumulated":
        with pytest.raises(ValueError, match="distance_mode_camera='expected'"):
            NuRecConfig._validate_depth_normal_consistency(cfg)
    else:
        assert NuRecConfig._validate_depth_normal_consistency(cfg) is cfg


def test_adapter_masks_sky_and_weights_once():
    distance, normals, opacity, rays, _ = plane()
    normals = (normals * 0.5).requires_grad_()
    flags = torch.zeros(1, 9, 11, 1, dtype=torch.int32)
    flags[0, 4, 5] = RayFlags.SKY_SEMANTIC.value
    labels = CameraFrameLabels(flags=flags)
    target = NS(data=NS(camera=NS(labels=labels)), rendering=NS(camera=NS(rays=rays[None])))
    results = NS(rendered_cam=NS(distance=distance.flatten(), normal=normals.reshape(-1, 3), opacity=opacity.flatten()))
    model = make_model()
    loss = make_loss()
    result = loss(results, target, model)
    assert result.reduce_mask.sum() == 58
    assert result.reduced_value.item() == pytest.approx(0.025)
    result.reduced_value.backward()
    assert normals.grad.abs().sum() > 0
    batch = LossAggregatorBatchReturn([LossAggregatorReturn({result.name: result})])
    logged = {}
    batch.log(lambda name, value, **kwargs: logged.update({name: value}))
    assert logged[f"loss/{result.name}"].item() == pytest.approx(0.025)
    assert logged[f"train_params/{result.name}_lambda"] == pytest.approx(0.05)


@pytest.mark.parametrize("bad_field", ["name", "use_rays", "enable_distance", "enable_normals"])
def test_configuration_rejects_incompatible_renderer(bad_field):
    camera = NS(enable_distance=True, enable_normals=True)
    renderer = NS(name="3dgut-gsplat", use_rays=True, outputs=NS(camera=camera))
    setattr(
        camera if bad_field.startswith("enable") else renderer, bad_field, "gsplat" if bad_field == "name" else False
    )
    cfg = NS(model=NS(renderer=renderer), loss={"depth_normal_consistency": NS(lambda_=0.05)})
    with pytest.raises(ValueError, match="depth_normal_consistency requires"):
        NuRecConfig._validate_depth_normal_consistency(cfg)


def semantic_dataset(mapping):
    return NS(get_datasource=lambda: NS(get_semantic_classes_map=lambda **kwargs: mapping))


@pytest.mark.parametrize(
    "classes,expected_count",
    [(None, 63), ([], 0), (["road"], 21), (["road", "building"], 63), (["vegetation"], 0)],
)
def test_semantic_selection_filters_stencil_gradients_and_normalizes_selected_pixels(classes, expected_count):
    distance, normals, opacity, rays, _ = plane()
    distance.requires_grad_()
    normals = (normals * 0.5 + torch.tensor([0.1, 0.0, 0.0])).requires_grad_()
    semantics = torch.full((1, 9, 11, 1), 7, dtype=torch.uint8)
    semantics[:, :, :5] = 3
    labels = CameraFrameLabels(flags=torch.zeros_like(semantics, dtype=torch.int32), semantic=semantics)
    target = NS(data=NS(camera=NS(labels=labels)), rendering=NS(camera=NS(rays=rays[None])))
    results = NS(rendered_cam=NS(distance=distance.flatten(), normal=normals.reshape(-1, 3), opacity=opacity.flatten()))
    model = make_model()
    loss = make_loss(semantic_classes=classes)
    loss.initialize(semantic_dataset({"road": 3, "building": 7, "vegetation": 11}))
    result = loss(results, target, model)
    assert result.reduce_mask.sum() == expected_count
    reference = make_loss()(results, target, model)
    if expected_count:
        expected_mean = reference.value[result.reduce_mask.bool()].mean() * loss.lambda_
        torch.testing.assert_close(result.reduced_value, expected_mean)
    else:
        assert result.reduced_value == 0
    result.reduced_value.backward()
    assert torch.isfinite(distance.grad).all() and torch.isfinite(normals.grad).all()
    if classes == ["road"]:
        assert (distance.grad[:, 5:] == 0).all()
        assert (normals.grad[:, 4:] == 0).all()  # Selected boundary centers also excluded.
        assert distance.grad[:, :5].abs().sum() > 0
    if classes == []:
        assert distance.grad.abs().sum() == normals.grad.abs().sum() == 0


@pytest.mark.parametrize("mapping", [None, {"building": 7}, {"road": -1}])
def test_semantic_selection_rejects_missing_mapping_unknown_class_or_invalid_id(mapping):
    with pytest.raises(ValueError, match="semantic_classes"):
        make_loss(semantic_classes=["road"]).initialize(semantic_dataset(mapping))


def test_semantic_selection_rejects_missing_labels_but_empty_selection_needs_no_labels():
    distance, normals, opacity, rays, _ = plane()
    normals.requires_grad_()
    labels = CameraFrameLabels(flags=torch.zeros(1, 9, 11, 1, dtype=torch.int32))
    target = NS(data=NS(camera=NS(labels=labels)), rendering=NS(camera=NS(rays=rays[None])))
    results = NS(rendered_cam=NS(distance=distance, normal=normals, opacity=opacity))
    model = make_model()
    loss = make_loss(semantic_classes=["road"])
    with pytest.raises(ValueError, match="initialized"):
        loss(results, target, model)
    loss.initialize(semantic_dataset({"road": 3}))
    with pytest.raises(ValueError, match="semantic labels"):
        loss(results, target, model)
    empty = make_loss(semantic_classes=[])(results, target, model)
    assert empty.reduced_value == 0
    empty.reduced_value.backward()
    assert (normals.grad == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for native 3DGUT")
def test_native_3dgut_expected_depth_normal_gradient_and_alignment():
    import gsplat

    device = "cuda"
    y, x = torch.meshgrid(
        torch.linspace(-0.9, 0.9, 7, device=device), torch.linspace(-0.9, 0.9, 7, device=device), indexing="ij"
    )
    means = torch.stack((x.flatten(), y.flatten(), torch.full_like(x.flatten(), 4)), -1).requires_grad_()
    quats = torch.tensor([1.0, 0.15, 0.10, 0], device=device).repeat(len(means), 1).requires_grad_()
    scales = torch.tensor([0.35, 0.35, 0.0035], device=device).repeat(len(means), 1).requires_grad_()
    opacity = torch.full((len(means),), 0.8, device=device, requires_grad=True)
    py, px = torch.meshgrid(torch.arange(32, device=device) + 0.5, torch.arange(32, device=device) + 0.5, indexing="ij")
    directions = F.normalize(torch.stack(((px - 16) / 50, (py - 16) / 50, torch.ones_like(px)), -1), dim=-1)
    rays = torch.cat((torch.zeros_like(directions), directions), -1)[None]
    optimizer = torch.optim.Adam([quats], lr=0.02)
    losses = []
    for step in range(25):
        optimizer.zero_grad(set_to_none=True)
        depth, alpha, meta = gsplat.rasterization(
            means,
            quats,
            scales,
            opacity,
            None,
            torch.eye(4, device=device)[None],
            torch.tensor([[[50.0, 0, 16], [0, 50.0, 16], [0, 0, 1]]], device=device),
            32,
            32,
            packed=False,
            with_ut=True,
            with_eval3d=True,
            return_normals=True,
            global_z_order=False,
            rays=rays,
            render_mode="Ed",
            renderer_config=gsplat.RendererConfig_ParallelBatch(),
        )
        result = depth_normal_consistency(depth[..., 0], meta["normals"], alpha[..., 0], rays, render_mode="Ed")
        assert result.valid.sum() > 100
        loss = result.loss.sum() / result.valid.sum()
        loss.backward()
        if step == 0:
            for parameter in (means, quats, scales, opacity):
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
                assert parameter.grad.abs().sum() > 0
        losses.append(loss.item())
        optimizer.step()
    assert losses[-1] < losses[0] * 0.6, losses
