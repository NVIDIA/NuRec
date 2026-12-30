# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Losses of one step with several camera views (``camera_views`` = k).

The total follows ``camera_view_total``. Its target is the sum of the k single-view objectives.
"""

from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
import torch

# Import to trigger loss function registration
import nurec.libs.losses.models.loss_fns  # noqa: F401

from nurec.config.trainer_testing import make_trainer_config
from nurec.libs.losses.models.render_losses import LPIPSLoss, RoadGaussiansLoss
from nurec.libs.losses.orchestration.config import (
    LossAccumulatorReturn,
    LossAggregatorReturn,
    LossConfig,
    LossItemConfig,
    LossReturn,
    camera_view_total,
)
from nurec.libs.losses.orchestration.loss_accumulator import LossAccumulator
from nurec.libs.losses.orchestration.loss_aggregator import LossAggregator
from nurec.models.gaussians.gaussians_composite import GaussiansComposite
from nurec.utils.batch import (
    CameraFrameLabels,
    DataAndRenderingBatch,
    DataBatch,
    FrameMeta,
    LidarFrameLabels,
    RenderingBatch,
    RenderingData,
)
from nurec.utils.types import ExtraSignal, GaussiansCompositeReturn, GaussiansRenderReturn, RayFlags


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


@pytest.fixture(autouse=True)
def _no_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    # TrainerConfig.model_post_init reads SLURM variables; keep the tests independent of the host.
    monkeypatch.delenv("SLURM_NTASKS_PER_NODE", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)


H, W, N_CLASSES, N_GAUSSIANS = 12, 16, 5, 32

CAMERA_LOSSES: dict[str, Any] = {
    "rgb": {"fn": "l1", "lambda_": 0.8, "reduce": {"name": "mean"}},
    "ssim": {
        "fn": "ssim",
        "lambda_": 0.2,
        "reduce": {"name": "mean"},
        "window_size": 11,
        "channel": 3,
        "mask": {"mode": "GT", "value": 0},
    },
    "semantic": {"fn": "cross_entropy", "lambda_": 0.5, "reduce": {"name": "mean"}},
    "background": {"fn": "mse", "lambda_": 0.05, "reduce": {"name": "mean"}},
}
FUSED_CAMERA_LOSS_NAMES = ("rgb_l1_mean", "ssim_ssim_mean", "semantic_cross_entropy_mean", "background_mse_mean")
# A per-Gaussian regularizer without a visibility filter: a k-view step counts it k times.
REGULARIZED_LOSSES: dict[str, Any] = CAMERA_LOSSES | {
    "gaussian_z_scale": {
        "fn": "abs",
        "lambda_": 0.3,
        "reduce": {"name": "mean"},
        "layer_name": "road",
        "road_z_scale": 0.01,
    }
}
RGB_LOSS: dict[str, Any] = {"rgb": CAMERA_LOSSES["rgb"]}
RGB_SUM_LOSS: dict[str, Any] = {"rgb": CAMERA_LOSSES["rgb"] | {"reduce": {"name": "sum"}}}
ROAD_LOSS: dict[str, Any] = {
    "road_gaussians": {
        "fn": "abs",
        "lambda_": 0.7,
        "reduce": {"name": "mean"},
        "layer_name": "road",
        "n_samples": 6,
        "grid_len": 1.0,
        "min": -2.0,
        "range": 4.0,
        "rotation_lambda": 0.1,
    }
}
ROAD_RANDOM_VALUES = torch.tensor([0.05, 0.2, 0.35, 0.5, 0.7, 0.9])
# Regularizers over all Gaussians. The filtered ones are linear in the visibility mask of the step.
VISIBILITY_FILTERED_LOSSES: dict[str, Any] = {
    "gaussian_scale": {"fn": "abs", "lambda_": 0.3, "reduce": {"name": "mean"}, "visibility_filter": True},
    "gaussian_density": {"fn": "abs", "lambda_": 0.2, "reduce": {"name": "mean"}, "visibility_filter": True},
}
UNFILTERED_LOSSES: dict[str, Any] = {
    name: item | {"visibility_filter": False} for name, item in VISIBILITY_FILTERED_LOSSES.items()
}
LIDAR_LOSS: dict[str, Any] = {"lidar": {"fn": "l1", "lambda_": 0.6, "reduce": {"name": "mean"}}}


def _views(n_views: int, device: torch.device, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    flags = torch.full((n_views, H, W, 1), RayFlags.RGB_LABEL.value, dtype=torch.int32)
    # The same sky pixels in every view keeps the per-view valid counts equal.
    flags[:, : H // 3] |= RayFlags.SKY_SEMANTIC.value
    return {
        "rgb_gt": torch.rand((n_views, H, W, 3), generator=generator).to(device),
        "rgb_pred": torch.rand((n_views * H * W, 3), generator=generator).to(device),
        "opacity": torch.rand((n_views * H * W,), generator=generator).to(device),
        "semantic": torch.randint(0, N_CLASSES, (n_views, H, W, 1), generator=generator).to(device, torch.uint8),
        "semantic_logits": torch.randn((n_views * H * W, N_CLASSES), generator=generator).to(device),
        "flags": flags.to(device),
    }


def _view_slice(views: dict[str, torch.Tensor], index: int) -> dict[str, torch.Tensor]:
    rows = slice(index * H * W, (index + 1) * H * W)
    return {
        key: value[rows] if value.ndim == 2 or key == "opacity" else value[index : index + 1]
        for key, value in views.items()
    }


def _batch(
    views: dict[str, torch.Tensor],
    poses: torch.Tensor | None = None,
    visibility: torch.Tensor | None = None,
    lidar: bool = False,
    visibility_count: torch.Tensor | None = None,
) -> tuple[GaussiansCompositeReturn, DataAndRenderingBatch]:
    """Rendered results and labels of one step.

    ``visibility`` [N_GAUSSIANS] is the visibility mask that the renderer reports for the step.
    ``lidar`` adds one lidar frame, which is the same for any number of camera views.
    """
    n_views = views["rgb_gt"].shape[0]
    device = views["rgb_gt"].device
    camera = DataBatch.Camera(
        meta=[FrameMeta(unique_sensor_idx=k, unique_frame_idx=0, training_frame_idx=0) for k in range(n_views)],
        labels=CameraFrameLabels(rgb=views["rgb_gt"], semantic=views["semantic"], flags=views["flags"]),
    )
    lidar_frame, rendered_lidar = None, None
    if lidar:
        generator = torch.Generator().manual_seed(11)
        lidar_frame = DataBatch.Lidar(
            meta=[FrameMeta(unique_sensor_idx=n_views, unique_frame_idx=0, training_frame_idx=0)],
            labels=LidarFrameLabels(
                flags=torch.zeros((1, 4, 6, 1), dtype=torch.int32, device=device),
                distance=(torch.rand((1, 4, 6, 1), generator=generator) * 10.0).to(device),
            ),
        )
        rendered_lidar = GaussiansRenderReturn(
            rgb=torch.zeros((24, 3), device=device),
            opacity=torch.ones(24, device=device),
            distance=(torch.rand((24,), generator=generator) * 10.0).to(device),
        )
    data = DataBatch(idx=0, worker_id=None, sequence_id=["dummy"], lidar=lidar_frame, camera=camera)
    rendered = GaussiansRenderReturn(
        rgb=views["rgb_pred"],
        opacity=views["opacity"],
        extra_ray_signals=ExtraSignal(semantic_logits=views["semantic_logits"]),
        visibility=visibility,
        visibility_count=visibility_count,
    )
    rendering = None
    if poses is not None:
        timestamps = torch.tensor([[0, 10]] * n_views, dtype=torch.int64)
        rendering = RenderingBatch(camera=_rendering_camera(poses, timestamps))
    return (
        GaussiansCompositeReturn(rendered_cam=rendered, rendered_lidar=rendered_lidar),
        DataAndRenderingBatch(data=data, rendering=rendering),
    )


def _model(
    scales: torch.Tensor,
    road: tuple[torch.Tensor, torch.Tensor] | None = None,
    densities: torch.Tensor | None = None,
) -> GaussiansComposite:
    """A composite with one ``road`` layer whose (pre- and post-activation) scales are ``scales``.

    ``road`` holds the layer's world positions [N,3] and raw wxyz rotations [N,4] for the road loss.
    ``densities`` [N,1] are the layer's activated densities for the density regularizer.
    """
    model = object.__new__(GaussiansComposite)
    torch.nn.Module.__init__(model)
    model.register_buffer("_device_indicator", torch.zeros((), device=scales.device), persistent=False)
    model.post_processings = cast(Any, [])
    node = SimpleNamespace(get_scales=lambda preactivation=False: scales)
    if densities is not None:
        node.get_densities = lambda preactivation=False: densities
    if road is not None:
        node.get_positions = lambda: road[0]
        node.get_rotations = lambda quaternion_format, preactivation: road[1]
    model.gaussians_nodes = cast(Any, {"road": node})
    model.get_gaussians_node_ids = cast(Any, lambda *_, **__: ["road"])
    return model


def _scales(device: torch.device) -> torch.Tensor:
    # Every z-scale exceeds road_z_scale, so the regularizer and its gradient are nonzero.
    return torch.rand((N_GAUSSIANS, 3), generator=torch.Generator().manual_seed(7)).to(device) + 0.1


def _densities(device: torch.device) -> torch.Tensor:
    return torch.rand((N_GAUSSIANS, 1), generator=torch.Generator().manual_seed(9)).to(device) + 0.1


def _loss_return(
    owner_cls,
    config: dict[str, Any],
    views,
    scales,
    camera_views: int,
    *,
    poses: torch.Tensor | None = None,
    road: tuple[torch.Tensor, torch.Tensor] | None = None,
    densities: torch.Tensor | None = None,
    visibility: torch.Tensor | None = None,
    visibility_count: torch.Tensor | None = None,
    lidar: bool = False,
):
    """The loss return of one step with ``camera_views`` passed by the caller."""
    owner = owner_cls(LossConfig.model_validate(config), make_trainer_config())
    results, target = _batch(views, poses, visibility, lidar, visibility_count)
    return owner(
        step=0, model=_model(scales, road, densities), results=results, target=target, camera_views=camera_views
    )


def _reported(loss_return) -> dict[str, torch.Tensor]:
    """Reported weighted per-loss values, as ``log`` reads them."""
    if isinstance(loss_return, LossAggregatorReturn):
        return {name: ret.reduced_value.detach() for name, ret in loss_return.loss_returns.items()}
    assert isinstance(loss_return, LossAccumulatorReturn)
    return {name: loss_return.weighted_value(name).detach() for name in loss_return.names}


OWNERS = pytest.mark.parametrize("owner_cls", [LossAggregator, LossAccumulator], ids=["python", "fused"])


@requires_cuda
@OWNERS
def test_camera_batch_total_equals_sum_of_single_view_totals_with_regularizers(owner_cls) -> None:
    device = torch.device("cuda")
    views = _views(2, device)

    def total_and_grads(split: bool):
        rgb_pred = views["rgb_pred"].detach().clone().requires_grad_()
        scales = _scales(device).requires_grad_()
        leaf_views = dict(views, rgb_pred=rgb_pred)
        if split:
            total = sum(
                _loss_return(owner_cls, REGULARIZED_LOSSES, _view_slice(leaf_views, k), scales, 1).compute_total()
                for k in range(2)
            )
        else:
            loss_return = _loss_return(owner_cls, REGULARIZED_LOSSES, leaf_views, scales, 2)
            assert "gaussian_z_scale_abs_mean" in loss_return.names
            total = loss_return.compute_total()
        return total.detach(), torch.autograd.grad(total, (rgb_pred, scales))

    multi_total, (multi_rgb_grad, multi_scale_grad) = total_and_grads(split=False)
    single_total, (single_rgb_grad, single_scale_grad) = total_and_grads(split=True)
    torch.testing.assert_close(multi_total, single_total, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(multi_rgb_grad, single_rgb_grad, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(multi_scale_grad, single_scale_grad, rtol=1e-5, atol=1e-8)
    assert multi_scale_grad.abs().sum() > 0


@requires_cuda
@OWNERS
def test_label_batch_with_one_camera_view_is_unscaled(owner_cls) -> None:
    """camera_views = 1 scales nothing: two label frames (multi-frame supervision) keep the plain
    sum. camera_views = 2 doubles only the total, never the reported values."""
    device = torch.device("cuda")
    views, scales = _views(2, device, seed=2), _scales(device)
    unscaled = _loss_return(owner_cls, REGULARIZED_LOSSES, views, scales, 1)
    reported = _reported(unscaled)
    expected = torch.stack(list(reported.values())).sum()
    scaled = _loss_return(owner_cls, REGULARIZED_LOSSES, views, scales, 2)
    scaled_reported = _reported(scaled)
    assert scaled_reported.keys() == reported.keys()
    if owner_cls is LossAggregator:
        # The eager path is deterministic: bitwise the unscaled sum, and bitwise doubled.
        assert torch.equal(unscaled.compute_total(), expected)
        assert torch.equal(scaled.compute_total(), 2 * unscaled.compute_total())
        for name, value in reported.items():
            assert torch.equal(scaled_reported[name], value), name
    else:
        # Fused kernels reduce with atomics, so two calls agree up to float32 rounding.
        torch.testing.assert_close(unscaled.compute_total(), expected, rtol=1e-6, atol=0)
        torch.testing.assert_close(scaled.compute_total(), 2 * unscaled.compute_total(), rtol=1e-6, atol=0)
        for name, value in reported.items():
            torch.testing.assert_close(scaled_reported[name], value, rtol=1e-6, atol=0, msg=name)
    if owner_cls is LossAccumulator:
        assert scaled.weights_by_name == unscaled.weights_by_name
        assert scaled.weights_by_name["rgb_l1_mean"] == pytest.approx(0.8)
    else:
        assert {name: ret.lambda_ for name, ret in scaled.loss_returns.items()} == {
            name: ret.lambda_ for name, ret in unscaled.loss_returns.items()
        }


@requires_cuda
@OWNERS
def test_unequal_valid_counts_pool_the_valid_pixels(owner_cls) -> None:
    """Every valid pixel has equal weight across the K views: K * sum_i S_i / sum_i n_i.

    This is the sum of the per-view means only when the views have equal valid counts.
    """
    device = torch.device("cuda")
    views = _views(2, device, seed=3)
    views["flags"] = views["flags"].clone()
    views["flags"][0, : H // 2] |= RayFlags.INVALID.value  # View 0 keeps half of the valid pixels of view 1.
    scales = _scales(device)
    total = _loss_return(owner_cls, RGB_LOSS, views, scales, 2).compute_total()

    valid = (views["flags"].reshape(-1) & RayFlags.INVALID.value) == 0
    errors = (views["rgb_pred"] - views["rgb_gt"].reshape(-1, 3)).abs()
    pooled = 2 * 0.8 * errors[valid].mean()
    torch.testing.assert_close(total, pooled, rtol=1e-5, atol=1e-6)
    per_view_sum = sum(
        _loss_return(owner_cls, RGB_LOSS, _view_slice(views, k), scales, 1).compute_total() for k in range(2)
    )
    assert not torch.allclose(total, per_view_sum, rtol=1e-3)


def _scalar_returns(values: torch.Tensor) -> dict[str, LossReturn]:
    return {
        f"loss_{index}": LossReturn(name=f"loss_{index}", value=value, lambda_=1.0, reduce_fn=lambda value, **_: value)
        for index, value in enumerate(values)
    }


def test_one_camera_view_total_is_the_plain_sum_bit_for_bit() -> None:
    """With one camera view the eager total is the one plain sum over all losses, also when a
    view-growing loss is configured. Two partial sums would differ in the last bit."""
    generator = torch.Generator().manual_seed(0)
    for _ in range(200):
        values = torch.rand(7, generator=generator) * 10.0
        loss_return = LossAggregatorReturn(_scalar_returns(values), 1, frozenset({"loss_2", "loss_5"}))
        assert torch.equal(loss_return.compute_total(), torch.sum(torch.stack(list(values))))


def test_camera_view_total_scales_all_but_the_view_growing_losses() -> None:
    values = torch.tensor([0.5, 2.0, 0.25, 4.0], dtype=torch.float64)
    loss_return = LossAggregatorReturn(_scalar_returns(values), 3, frozenset({"loss_1", "loss_3"}))
    assert loss_return.compute_total() == 3 * (0.5 + 0.25) + 2.0 + 4.0
    assert camera_view_total([values[0], values[2]], [values[1], values[3]], 3) == 3 * (0.5 + 0.25) + 2.0 + 4.0
    assert camera_view_total(list(values), [], 3) == 3 * 6.75
    assert camera_view_total([], list(values), 3) == 6.75
    # The individual loss returns stay unscaled.
    assert [ret.reduced_value.item() for ret in loss_return.loss_returns.values()] == values.tolist()


def test_large_view_growing_loss_does_not_overflow_in_float16() -> None:
    """Only the losses that are not view-growing are multiplied by k. A view-growing loss of 40000
    fits float16, and three times it does not: the total must stay 40000 and finite."""
    large = torch.tensor(40000.0, dtype=torch.float16)
    alone = LossAggregatorReturn(_scalar_returns(large.reshape(1)), 3, frozenset({"loss_0"}))
    assert alone.compute_total().dtype == torch.float16
    assert torch.equal(alone.compute_total(), large)
    # Next to a small loss that gets the factor: 3 * 0.5 + 40000 rounds to 40000 in float16.
    values = torch.stack([torch.tensor(0.5, dtype=torch.float16), large])
    mixed = LossAggregatorReturn(_scalar_returns(values), 3, frozenset({"loss_1"}))
    assert torch.equal(mixed.compute_total(), large)


@requires_cuda
@OWNERS
@pytest.mark.parametrize(
    "config", [RGB_SUM_LOSS, REGULARIZED_LOSSES | RGB_SUM_LOSS], ids=["rgb_sum", "rgb_sum_with_regularizers"]
)
def test_sum_reduced_camera_loss_equals_sum_of_single_views(owner_cls, config) -> None:
    """A ``reduce: sum`` camera loss already sums the K views and is not scaled by K; the other terms are."""
    device = torch.device("cuda")
    views = _views(2, device, seed=4)
    if config is RGB_SUM_LOSS:
        # Unequal valid counts do not matter for a sum (the pooled camera means need equal counts).
        views["flags"] = views["flags"].clone()
        views["flags"][0, : H // 2] |= RayFlags.INVALID.value

    def total_and_grads(split: bool):
        rgb_pred = views["rgb_pred"].detach().clone().requires_grad_()
        scales = _scales(device).requires_grad_()
        leaf_views = dict(views, rgb_pred=rgb_pred)
        if split:
            total = sum(
                _loss_return(owner_cls, config, _view_slice(leaf_views, k), scales, 1).compute_total() for k in range(2)
            )
        else:
            loss_return = _loss_return(owner_cls, config, leaf_views, scales, 2)
            assert "rgb_l1_sum" in loss_return.names
            total = loss_return.compute_total()
        return total.detach(), torch.autograd.grad(total, (rgb_pred, scales), allow_unused=True)

    multi_total, multi_grads = total_and_grads(split=False)
    single_total, single_grads = total_and_grads(split=True)
    torch.testing.assert_close(multi_total, single_total, rtol=1e-5, atol=1e-6)
    for multi_grad, single_grad in zip(multi_grads, single_grads):
        if single_grad is None:
            assert multi_grad is None
        else:
            torch.testing.assert_close(multi_grad, single_grad, rtol=1e-5, atol=1e-8)


def _view_visibility(n_views: int, overlap: bool, device: torch.device) -> torch.Tensor:
    """Per-view Gaussian visibility [n_views, N_GAUSSIANS] as 0/1 floats.

    With ``overlap`` every view sees the same half of the Gaussians. Without it no Gaussian is
    visible in two views, and some Gaussians are visible in none.
    """
    index = torch.arange(N_GAUSSIANS, device=device)
    if overlap:
        return (index % 2 == 0).float().expand(n_views, -1)
    return torch.stack([(index % (n_views + 1) == view).float() for view in range(n_views)])


def _regularizer_total_and_grads(owner_cls, config, views, visibility, camera_views: int, visibility_count=None):
    device = views["rgb_gt"].device
    scales, densities = _scales(device).requires_grad_(), _densities(device).requires_grad_()
    loss_return = _loss_return(
        owner_cls,
        config,
        views,
        scales,
        camera_views,
        densities=densities,
        visibility=visibility,
        visibility_count=visibility_count,
    )
    assert {
        f"{name}_{config[name]['fn']}_{config[name]['reduce']['name']}"
        for name in ("gaussian_scale", "gaussian_density")
    } <= set(loss_return.names)
    total = loss_return.compute_total()
    return total.detach(), torch.autograd.grad(total, (scales, densities))


@requires_cuda
@OWNERS
def test_visibility_filtered_regularizers_with_disjoint_views_equal_the_sum_of_single_views(owner_cls) -> None:
    """The visibility mask of a step is the union over its views, and the filtered regularizers
    are linear in it. For disjoint views the 3-view total equals the sum of the single-view totals."""
    device, n_views = torch.device("cuda"), 3
    views = _views(n_views, device, seed=12)
    config = RGB_LOSS | VISIBILITY_FILTERED_LOSSES
    visibility = _view_visibility(n_views, overlap=False, device=device)
    union = visibility.amax(dim=0)
    assert 0 < union.sum() < N_GAUSSIANS and torch.equal(union, visibility.sum(dim=0))

    multi_total, multi_grads = _regularizer_total_and_grads(
        owner_cls, config, views, union, n_views, visibility_count=union
    )
    singles = [
        _regularizer_total_and_grads(owner_cls, config, _view_slice(views, view), visibility[view], 1)
        for view in range(n_views)
    ]
    torch.testing.assert_close(multi_total, sum(total for total, _ in singles), rtol=1e-5, atol=1e-7)
    for index, multi_grad in enumerate(multi_grads):
        torch.testing.assert_close(multi_grad, sum(grads[index] for _, grads in singles), rtol=1e-5, atol=1e-9)
        assert multi_grad.abs().sum() > 0


@requires_cuda
@OWNERS
@pytest.mark.parametrize("fn", ["abs", "square"])
def test_visibility_filtered_regularizers_with_full_overlap_equal_the_sum_of_single_views(owner_cls, fn: str) -> None:
    """Each visible Gaussian contributes once per view, including overlapping views."""
    device, n_views = torch.device("cuda"), 3
    views = _views(n_views, device, seed=13)
    visibility = _view_visibility(n_views, overlap=True, device=device)
    config = {name: item | {"fn": fn} for name, item in VISIBILITY_FILTERED_LOSSES.items()}

    multi_total, multi_grads = _regularizer_total_and_grads(
        owner_cls,
        config,
        views,
        visibility.amax(dim=0),
        n_views,
        visibility_count=visibility.sum(dim=0),
    )
    single_total, single_grads = _regularizer_total_and_grads(
        owner_cls, config, _view_slice(views, 0), visibility[0], 1
    )
    assert single_total > 0
    torch.testing.assert_close(multi_total, n_views * single_total, rtol=1e-6, atol=0)
    for multi_grad, single_grad in zip(multi_grads, single_grads, strict=True):
        torch.testing.assert_close(multi_grad, n_views * single_grad, rtol=1e-6, atol=0)


@pytest.mark.parametrize("fn", ["abs", "square"])
@pytest.mark.parametrize("overlap", [False, True])
def test_cpu_visibility_counts_match_single_view_regularizers_and_gradients(fn: str, overlap: bool) -> None:
    device, n_views = torch.device("cpu"), 3
    views = _views(n_views, device, seed=13)
    visibility = _view_visibility(n_views, overlap=overlap, device=device)
    config = {name: item | {"fn": fn} for name, item in VISIBILITY_FILTERED_LOSSES.items()}
    multi_total, multi_grads = _regularizer_total_and_grads(
        LossAggregator,
        config,
        views,
        visibility.amax(dim=0),
        n_views,
        visibility_count=visibility.sum(dim=0),
    )
    singles = [
        _regularizer_total_and_grads(LossAggregator, config, _view_slice(views, view), visibility[view], 1)
        for view in range(n_views)
    ]
    torch.testing.assert_close(multi_total, sum(total for total, _ in singles), rtol=1e-6, atol=0)
    for index, multi_grad in enumerate(multi_grads):
        torch.testing.assert_close(multi_grad, sum(grads[index] for _, grads in singles), rtol=1e-6, atol=0)


@requires_cuda
@OWNERS
def test_unfiltered_regularizers_count_once_per_view(owner_cls) -> None:
    """Without the visibility filter the regularizers do not read the views: a 3-view step counts
    them three times, whatever visibility the renderer reports."""
    device, n_views = torch.device("cuda"), 3
    views = _views(n_views, device, seed=14)
    visibility = _view_visibility(n_views, overlap=False, device=device)

    multi_total, multi_grads = _regularizer_total_and_grads(
        owner_cls, UNFILTERED_LOSSES, views, visibility.amax(dim=0), n_views
    )
    single_total, single_grads = _regularizer_total_and_grads(
        owner_cls, UNFILTERED_LOSSES, _view_slice(views, 0), visibility[0], 1
    )
    assert single_total > 0
    torch.testing.assert_close(multi_total, n_views * single_total, rtol=1e-6, atol=0)
    for multi_grad, single_grad in zip(multi_grads, single_grads, strict=True):
        torch.testing.assert_close(multi_grad, n_views * single_grad, rtol=1e-6, atol=0)


@OWNERS
def test_view_growing_losses_are_the_sum_reduced_camera_and_visibility_filtered_losses(owner_cls) -> None:
    lpips: dict[str, Any] = {"fn": "lpips", "lambda_": 0.1}
    growing = RGB_SUM_LOSS | VISIBILITY_FILTERED_LOSSES | {"lpips": lpips | {"reduce": {"name": "sum"}}}
    owner = owner_cls(LossConfig.model_validate(growing), make_trainer_config())
    assert owner.view_growing_names == {
        "rgb_l1_sum",
        "gaussian_scale_abs_mean",
        "gaussian_density_abs_mean",
        "lpips_lpips_sum",
    }
    other = REGULARIZED_LOSSES | UNFILTERED_LOSSES | LIDAR_LOSS | {"lpips": lpips | {"reduce": {"name": "mean"}}}
    owner = owner_cls(LossConfig.model_validate(other), make_trainer_config())
    assert len(owner.configured_losses) == len(other)
    assert owner.view_growing_names == frozenset()


@OWNERS
def test_occlusion_aware_regularizers_are_not_view_growing(owner_cls) -> None:
    """Only camera counts sum over views. Occlusion-aware weights stay a union, so they get the factor k."""
    occlusion_aware = {name: item | {"occlusion_aware": True} for name, item in VISIBILITY_FILTERED_LOSSES.items()}
    owner = owner_cls(LossConfig.model_validate(occlusion_aware), make_trainer_config())
    assert len(owner.configured_losses) == len(occlusion_aware)
    assert owner.view_growing_names == frozenset()


@requires_cuda
@OWNERS
def test_camera_batch_without_visibility_counts_raises_only_for_the_count_weighted_regularizers(owner_cls) -> None:
    device = torch.device("cuda")
    views, scales, densities = _views(2, device, seed=19), _scales(device), _densities(device)
    visibility = _view_visibility(2, overlap=False, device=device).amax(dim=0)
    config = RGB_LOSS | VISIBILITY_FILTERED_LOSSES
    with pytest.raises(ValueError, match="visibility_count"):
        _loss_return(owner_cls, config, views, scales, 2, densities=densities, visibility=visibility)
    # One view needs no counts: the binary visibility is the count.
    _loss_return(owner_cls, config, _view_slice(views, 0), scales, 1, densities=densities, visibility=visibility)
    # Regularizers that do not read the counts keep working.
    _loss_return(owner_cls, RGB_LOSS | UNFILTERED_LOSSES, views, scales, 2, densities=densities, visibility=visibility)


class _FakeLPIPSNetwork:
    """One value per image [B,1,1,1], like ``LPIPSNetwork``: the mean absolute difference."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred - target).abs().mean(dim=(1, 2, 3), keepdim=True)


@requires_cuda
@OWNERS
@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_lpips_equals_sum_of_single_views(owner_cls, reduce) -> None:
    """LPIPS has one value per view. ``reduce: sum`` already sums the views and gets no factor;
    ``reduce: mean`` gets the factor k. Both equal the sum of the single-view values."""
    device = torch.device("cuda")
    views, scales = _views(2, device, seed=15), _scales(device)
    config = {"lpips": {"fn": "lpips", "lambda_": 0.4, "reduce": {"name": reduce}}}
    with mock.patch.object(LPIPSLoss, "_get_network", lambda self, device: _FakeLPIPSNetwork()):
        multi = _loss_return(owner_cls, config, views, scales, 2)
        assert multi.names == (f"lpips_lpips_{reduce}",)
        multi_total = multi.compute_total()
        single_totals = [
            _loss_return(owner_cls, config, _view_slice(views, view), scales, 1).compute_total() for view in range(2)
        ]
    assert not torch.allclose(single_totals[0], single_totals[1], rtol=1e-3)
    torch.testing.assert_close(multi_total, single_totals[0] + single_totals[1], rtol=1e-5, atol=1e-7)


@requires_cuda
@OWNERS
def test_lidar_loss_counts_once_per_view(owner_cls) -> None:
    """A lidar loss is not view-growing: a 3-view step with one lidar frame gives it the factor 3.
    The reported value stays unscaled."""
    device, n_views = torch.device("cuda"), 3
    views, scales = _views(n_views, device, seed=16), _scales(device)
    config = RGB_LOSS | LIDAR_LOSS
    unscaled = _loss_return(owner_cls, config, views, scales, 1, lidar=True)
    scaled = _loss_return(owner_cls, config, views, scales, n_views, lidar=True)
    reported, scaled_reported = _reported(unscaled), _reported(scaled)
    assert reported["lidar_l1_mean"] > 0
    torch.testing.assert_close(scaled_reported["lidar_l1_mean"], reported["lidar_l1_mean"], rtol=1e-6, atol=0)
    expected = n_views * (reported["rgb_l1_mean"] + reported["lidar_l1_mean"])
    torch.testing.assert_close(scaled.compute_total(), expected, rtol=1e-6, atol=0)


@requires_cuda
@OWNERS
def test_rescaled_and_appended_losses_follow_the_camera_view_rule(owner_cls) -> None:
    """``rescale_reduced_values`` and ``append_loss`` refresh the total under the same rule: a
    rescaled loss keeps its factor (k, or 1 when view-growing) and an appended scalar gets k."""
    device, n_views = torch.device("cuda"), 3
    views, scales, densities = _views(n_views, device, seed=17), _scales(device), _densities(device)
    visibility = _view_visibility(n_views, overlap=False, device=device).amax(dim=0)
    config = RGB_LOSS | {"background": CAMERA_LOSSES["background"]} | VISIBILITY_FILTERED_LOSSES
    loss_return = _loss_return(
        owner_cls,
        config,
        views,
        scales,
        n_views,
        densities=densities,
        visibility=visibility,
        visibility_count=visibility,
    )
    rgb, background, scale, density = (
        _reported(loss_return)[name]
        for name in ("rgb_l1_mean", "background_mse_mean", "gaussian_scale_abs_mean", "gaussian_density_abs_mean")
    )
    assert torch.stack([rgb, background, scale, density]).min() > 0
    torch.testing.assert_close(
        loss_return.compute_total(), n_views * (rgb + background) + scale + density, rtol=1e-5, atol=0
    )

    loss_return.rescale_reduced_values(
        {"rgb_l1_mean": torch.tensor(0.5, device=device), "gaussian_scale_abs_mean": torch.tensor(4.0, device=device)}
    )
    rescaled = n_views * (0.5 * rgb + background) + 4.0 * scale + density
    torch.testing.assert_close(loss_return.compute_total(), rescaled, rtol=1e-5, atol=0)

    loss_return.append_loss(name="extra", value=torch.tensor(0.25, device=device), weight=2.0)
    torch.testing.assert_close(loss_return.compute_total(), rescaled + n_views * 0.5, rtol=1e-5, atol=0)
    reported = _reported(loss_return)
    torch.testing.assert_close(reported["extra"], torch.tensor(0.5, device=device))
    torch.testing.assert_close(reported["rgb_l1_mean"], 0.5 * rgb, rtol=1e-6, atol=0)
    torch.testing.assert_close(reported["gaussian_scale_abs_mean"], 4.0 * scale, rtol=1e-6, atol=0)


def _road(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    positions = torch.randn((64, 3), generator=generator) * 2.0
    rotations = torch.randn((64, 4), generator=generator)
    return positions.to(device), rotations.to(device)


@requires_cuda
@OWNERS
def test_road_loss_equals_sum_of_single_view_road_losses(owner_cls) -> None:
    """The road loss is evaluated at each view's own pose; K views count like K single-view steps."""
    device = torch.device("cuda")
    poses = _rig_poses().to(device)
    views, scales = _views(2, device, seed=5), _scales(device)

    def total_and_grads(cameras: list[int]):
        positions, rotations = (value.clone().requires_grad_() for value in _road(device))
        total = _loss_return(
            owner_cls,
            ROAD_LOSS,
            _view_slice(views, cameras[0]) if len(cameras) == 1 else views,
            scales,
            len(cameras),
            poses=poses[cameras],
            road=(positions, rotations),
        ).compute_total()
        return total.detach(), torch.autograd.grad(total, (positions, rotations))

    with mock.patch.object(
        RoadGaussiansLoss, "_make_random_values", lambda self, device, dtype: ROAD_RANDOM_VALUES.to(device, dtype)
    ):
        multi_total, multi_grads = total_and_grads([0, 1])
        singles = [total_and_grads([k]) for k in range(2)]
    assert not torch.allclose(singles[0][0], singles[1][0], rtol=1e-3)
    torch.testing.assert_close(multi_total, singles[0][0] + singles[1][0], rtol=1e-5, atol=1e-7)
    for multi_grad, *single_grads in zip(multi_grads, singles[0][1], singles[1][1]):
        torch.testing.assert_close(multi_grad, sum(single_grads), rtol=1e-4, atol=1e-6)
        assert multi_grad.abs().sum() > 0


@requires_cuda
@OWNERS
def test_camera_order_does_not_change_the_total(owner_cls) -> None:
    device = torch.device("cuda")
    poses = _rig_poses().to(device)
    views = _views(2, device, seed=6)
    views["flags"] = views["flags"].clone()
    views["flags"][0, : H // 2] |= RayFlags.INVALID.value
    swapped = {key: torch.cat([_view_slice(views, 1)[key], _view_slice(views, 0)[key]]) for key in views}
    scales, road = _scales(device), _road(device)
    config = REGULARIZED_LOSSES | ROAD_LOSS

    with mock.patch.object(
        RoadGaussiansLoss, "_make_random_values", lambda self, device, dtype: ROAD_RANDOM_VALUES.to(device, dtype)
    ):
        total = _loss_return(owner_cls, config, views, scales, 2, poses=poses, road=road)
        assert "road_gaussians_abs_mean" in total.names
        swapped_total = _loss_return(owner_cls, config, swapped, scales, 2, poses=poses.flip(0), road=road)
    torch.testing.assert_close(total.compute_total(), swapped_total.compute_total(), rtol=1e-5, atol=1e-7)


@requires_cuda
def test_two_view_fused_and_python_paths_agree() -> None:
    views, scales = _views(2, torch.device("cuda"), seed=1), _scales(torch.device("cuda"))
    torch.testing.assert_close(
        _loss_return(LossAccumulator, CAMERA_LOSSES, views, scales, 2).compute_total().detach(),
        _loss_return(LossAggregator, CAMERA_LOSSES, views, scales, 2).compute_total().detach(),
        rtol=1e-5,
        atol=1e-6,
    )


def test_regularized_config_runs_fully_fused() -> None:
    accumulator = LossAccumulator(LossConfig.model_validate(REGULARIZED_LOSSES), make_trainer_config())
    assert not accumulator.accumulator_losses
    assert sorted(loss.name for loss in accumulator.in_accumulator.losses) == sorted(
        (*FUSED_CAMERA_LOSS_NAMES, "gaussian_z_scale_abs_mean")
    )


def _rendering_camera(poses: torch.Tensor, timestamps: torch.Tensor) -> RenderingData:
    n_views = poses.shape[0]
    return RenderingData(
        rays=torch.zeros((n_views, 2, 2, 6)),
        sensor_model_parameters=[None] * n_views,
        poses_tquat_startend=poses,
        timestamps_startend_us=timestamps,
        timestamps_startend_us_cpu=timestamps.clone(),
    )


def _rig_poses() -> torch.Tensor:
    # View 0: identity rotation at (1, 2, 3); view 1: a 90 degree yaw at (3, 0, 1).
    view0 = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    view1 = torch.tensor([3.0, 0.0, 1.0, 0.0, 0.0, 0.7071068, 0.7071068])
    return torch.stack([view0.expand(2, 7), view1.expand(2, 7)])


def test_road_loss_two_views_averages_the_single_view_losses() -> None:
    config = LossItemConfig.model_validate(
        {
            "fn": "abs",
            "lambda_": 1.0,
            "reduce": {"name": "mean"},
            "layer_name": "road",
            "n_samples": 4,
            "grid_len": 1.0,
            "min": -2.0,
            "range": 4.0,
            "rotation_lambda": 0.1,
        }
    )
    generator = torch.Generator().manual_seed(3)
    positions = torch.randn((64, 3), generator=generator) * 2.0
    rotations = torch.randn((64, 4), generator=generator)
    node = SimpleNamespace(
        get_positions=lambda: positions, get_rotations=lambda quaternion_format, preactivation: rotations
    )
    model = SimpleNamespace(gaussians_nodes={"road": node})
    random_values = torch.tensor([0.1, 0.4, 0.6, 0.9])

    def road(poses: torch.Tensor) -> torch.Tensor:
        loss = RoadGaussiansLoss(config, make_trainer_config(), use_cuda=False)
        loss.supported_model_types = cast(Any, (SimpleNamespace,))
        loss._make_random_values = mock.MagicMock(return_value=random_values)
        timestamps = torch.zeros((poses.shape[0], 2), dtype=torch.int64)
        target = SimpleNamespace(rendering=RenderingBatch(camera=_rendering_camera(poses, timestamps)))
        return loss(results=None, target=cast(Any, target), model=cast(Any, model)).reduced_value

    poses = _rig_poses()
    single_views = [road(poses[k : k + 1]) for k in range(2)]
    assert not torch.allclose(single_views[0], single_views[1])
    torch.testing.assert_close(road(poses), (single_views[0] + single_views[1]) / 2, rtol=1e-6, atol=0)
    torch.testing.assert_close(road(poses.flip(0)), road(poses), rtol=1e-6, atol=0)


@pytest.mark.parametrize("accumulate", [False, True], ids=["python", "independent-accumulator"])
def test_road_loss_applies_square_per_view_before_averaging(accumulate: bool) -> None:
    """The independent accumulator uses the same per-view function as the Python loss path."""
    config = LossItemConfig.model_validate(ROAD_LOSS["road_gaussians"] | {"fn": "square", "lambda_": 1.0})
    loss = RoadGaussiansLoss(config, make_trainer_config(), use_cuda=False)
    loss.supported_model_types = cast(Any, (SimpleNamespace,))
    node = SimpleNamespace(
        get_positions=lambda: torch.zeros((1, 3)),
        get_rotations=lambda quaternion_format, preactivation: torch.zeros((1, 4)),
    )
    model = SimpleNamespace(gaussians_nodes={"road": node})
    poses = _rig_poses()
    target = SimpleNamespace(
        rendering=RenderingBatch(camera=_rendering_camera(poses, torch.zeros((2, 2), dtype=torch.int64)))
    )
    per_view_values = torch.tensor([1.0, 3.0], requires_grad=True)
    with mock.patch.object(loss, "forward_direct", side_effect=per_view_values.unbind()):
        kwargs = dict(results=None, target=cast(Any, target), model=cast(Any, model))
        if accumulate:
            accumulated = loss.accumulate(**kwargs)
            assert accumulated is not None
            reduced = accumulated.reduce_unweighted()
        else:
            returned = loss(**kwargs)
            assert returned is not None
            reduced = returned.reduced_value

    total = camera_view_total([reduced], [], camera_views=2)
    torch.testing.assert_close(total, torch.tensor(10.0))
    total.backward()
    torch.testing.assert_close(per_view_values.grad, torch.tensor([2.0, 6.0]))
