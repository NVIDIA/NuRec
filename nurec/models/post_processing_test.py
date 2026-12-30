# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import warnings

from types import SimpleNamespace
from typing import Any, cast

import pydantic
import pytest
import torch
import torch.nn as nn

from omegaconf import DictConfig

import nurec.models.post_processing as post_processing_module

from nurec.config.model import (
    BilateralGridPostProcessingConfig,
    DINOv2PEPostProcessingConfig,
    PPISPLegacyPostProcessingConfig,
    PPISPPostProcessingConfig,
    PPISPTemporalFilterConfig,
)
from nurec.config.trainer import TrainerConfig
from nurec.models.post_processing import (
    BasePostProcessing,
    BilateralGridPerCamera,
    BilateralGridPerFrame,
    DinoV2PEPostProcessing,
    PPISPLegacyPostProcessing,
    PPISPPostProcessing,
)
from nurec.utils.batch import CameraFrameLabels, DataAndRenderingBatch, DataBatch, FrameMeta, RenderingBatch
from nurec.utils.types import ExtraSignal, GaussiansCompositeReturn, GaussiansRenderReturn


class MockTrainerConfig(TrainerConfig):
    def __init__(self):
        super().__init__(
            max_epochs=1,
            check_val_every_n_epoch=1,
            precision="32",
            log_every_n_steps=1,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
        )


def _make_pp(*, test_no_pe_map: bool, n_dims: int = 8) -> DinoV2PEPostProcessing:
    cfg = DictConfig(
        {
            "name": "dinov2-pe-post-processing",
            "test_no_pe_map": test_no_pe_map,
            "pe_height": 4,
            "pe_width": 4,
            "n_dims": n_dims,
        }
    )
    return DinoV2PEPostProcessing(
        DINOv2PEPostProcessingConfig.model_validate(cfg),
        MockTrainerConfig(),
        n_training_frames_per_camera=[1],
        n_training_frames_per_lidar=[1],
    )


def _make_render_results(extras: ExtraSignal | None) -> GaussiansCompositeReturn:
    h, w = 4, 4
    return GaussiansCompositeReturn(
        rendered_cam=GaussiansRenderReturn(
            rgb=torch.zeros((h, w, 3)),
            opacity=torch.ones((h, w)),
            distance=torch.zeros((h, w)),
            extra_ray_signals=extras,
        ),
    )


def _make_camera_data_batch() -> DataBatch:
    return DataBatch(
        camera=DataBatch.Camera(
            meta=[FrameMeta(unique_sensor_idx=0, unique_frame_idx=0, training_frame_idx=0)],
            labels=CameraFrameLabels(),
        )
    )


def test_dinov2_pe_post_processing_asserts_when_slot_missing_during_training() -> None:
    """Training: missing dinov2_feats is a real misconfiguration — fail loudly."""
    pp = _make_pp(test_no_pe_map=False)
    pp.train()
    with pytest.raises(AssertionError, match="during training"):
        pp.forward(_make_render_results(extras=ExtraSignal(dinov2_feats=None)), rays=torch.zeros((16, 6)))


def test_dinov2_pe_post_processing_does_not_raise_at_inference_when_slot_missing() -> None:
    """Inference: missing dinov2_feats is legitimate (the override defaults
    disabled the gate that produces it). The training assert must NOT fire.
    """
    pp = _make_pp(test_no_pe_map=False)
    pp.eval()
    pp.forward(_make_render_results(extras=ExtraSignal(dinov2_feats=None)), rays=torch.zeros((16, 6)))


def test_dinov2_pe_post_processing_modifies_dinov2_feats_during_training() -> None:
    """Positive path: with a populated dinov2_feats slot during training, forward
    must run the PE addition and actually modify the slot. Catches a regression
    that turns the PE step into a silent no-op.
    """
    pp = _make_pp(test_no_pe_map=False, n_dims=8)
    pp.train()

    n_rays = 16
    dinov2_feats = torch.zeros((n_rays, 8))
    initial = dinov2_feats.clone()
    results = _make_render_results(extras=ExtraSignal(dinov2_feats=dinov2_feats))

    pp.forward(
        results,
        rays=torch.zeros((n_rays, 6)),
        pixel_coords=torch.zeros((n_rays, 2)),
        resolution=(4, 4),
    )

    rendered_cam = results.rendered_cam
    assert rendered_cam is not None
    extras_after = rendered_cam.extra_ray_signals
    assert extras_after is not None
    dinov2_feats_after = extras_after.dinov2_feats
    assert dinov2_feats_after is not None
    assert not torch.equal(dinov2_feats_after, initial)


@pytest.mark.parametrize(
    ("batch", "match"),
    [
        (
            DataAndRenderingBatch(data=_make_camera_data_batch(), rendering=None),
            "requires batch.rendering",
        ),
        (
            DataAndRenderingBatch(data=_make_camera_data_batch(), rendering=RenderingBatch(camera=None)),
            "requires batch.rendering.camera",
        ),
        (
            DataAndRenderingBatch(
                data=DataBatch(camera=None),
                rendering=RenderingBatch(camera=cast(Any, object())),
            ),
            "requires batch.data.camera",
        ),
    ],
)
def test_ppisp_forward_rendered_batch_asserts_when_camera_batch_invariant_is_missing(
    batch: DataAndRenderingBatch, match: str
) -> None:
    ppisp = cast(PPISPPostProcessing, object.__new__(PPISPPostProcessing))

    with pytest.raises(AssertionError, match=match):
        ppisp.forward_rendered_batch(_make_render_results(extras=None), batch)


# --- one-shot temporal filter of the per-frame PPISP parameters (model.post_processing.<key>.temporal_filter) ---


class _FakePPISPModule(nn.Module):
    """CPU stand-in for the ppisp library module (which allocates on CUDA): the per-frame parameters and an identity."""

    def __init__(self, num_cameras: int, num_frames: int, config: Any) -> None:
        super().__init__()
        self.exposure_params = nn.Parameter(torch.zeros(num_frames))
        self.color_params = nn.Parameter(torch.zeros(num_frames, 8))

    def forward(self, rgb: torch.Tensor, pixel_coords: torch.Tensor, **_: Any) -> torch.Tensor:
        return rgb


PRESET_FILTER = PPISPTemporalFilterConfig(steps_before_end=[2000, 0], window=5, kind="median")


def _make_ppisp(
    monkeypatch: pytest.MonkeyPatch,
    frames_per_camera: list[int],
    temporal_filter: PPISPTemporalFilterConfig | None,
    max_steps: int = 15000,
) -> PPISPPostProcessing:
    """A PPISP post-processing on CPU in a run of ``max_steps`` optimizer updates (trainer.max_steps, as the system
    sets it before it builds the model)."""
    monkeypatch.setattr(post_processing_module, "PPISPModule", _FakePPISPModule)
    config = PPISPPostProcessingConfig(name="ppisp-post-processing", temporal_filter=temporal_filter)
    return PPISPPostProcessing(
        config,
        MockTrainerConfig().model_copy(update={"max_steps": max_steps}),
        n_training_frames_per_camera=frames_per_camera,
        n_training_frames_per_lidar=[1],
    )


def _jitter(pp: PPISPPostProcessing) -> None:
    """One spiky frame per camera block in the exposure and in one colour channel."""
    with torch.no_grad():
        start = 0
        for n in pp.n_training_frames_per_camera:
            pp.ppisp.exposure_params[start + n // 2] = 1.0
            pp.ppisp.color_params[start + n // 2, 3] = -1.0
            start += n


def _forward(pp: PPISPPostProcessing, global_step: int) -> None:
    """One camera forward through the post-processing, as the composite model calls it."""
    n = 16
    results = GaussiansCompositeReturn(
        rendered_cam=GaussiansRenderReturn(
            rgb=torch.zeros((n, 3)),
            opacity=torch.ones((n,)),
            distance=torch.zeros((n,)),
            extra_ray_signals=ExtraSignal(),
        ),
    )
    pp.forward(
        results,
        rays=torch.zeros((n, 6)),
        pixel_coords=torch.zeros((n, 2)),
        resolution=(4, 4),
        training_frame_idx=0,
        unique_sensor_idx=0,
        global_step=global_step,
    )


def _record_applications(monkeypatch: pytest.MonkeyPatch, pp: PPISPPostProcessing) -> list[int]:
    """The completed update counts the filter runs at; the filter itself still runs (and records its last count)."""
    fired: list[int] = []
    original = pp.apply_temporal_filter

    def record(completed_steps: int) -> None:
        fired.append(completed_steps)
        original(completed_steps)

    monkeypatch.setattr(pp, "apply_temporal_filter", record)
    return fired


def _run(pp: PPISPPostProcessing, updates: range) -> None:
    """The system's end-of-batch calls of a run: one per completed optimizer update."""
    for completed in updates:
        pp.apply_due_temporal_filter(completed)


def test_ppisp_temporal_filter_is_off_by_default() -> None:
    assert PPISPPostProcessingConfig(name="ppisp-post-processing").temporal_filter is None


def test_ppisp_temporal_filter_config_refuses_unknown_leaves_bad_points_and_even_windows() -> None:
    parsed = PPISPTemporalFilterConfig.model_validate(
        DictConfig({"steps_before_end": [2000, 0], "window": 5, "kind": "median"})
    )
    assert (parsed.steps_before_end, parsed.window, parsed.kind, parsed.apply_to) == ([2000, 0], 5, "median", "both")
    assert PPISPTemporalFilterConfig().steps_before_end == [0]  # after the last update
    with pytest.raises(pydantic.ValidationError, match="extra"):
        PPISPTemporalFilterConfig.model_validate({"step": 13000})  # the absolute step is gone
    with pytest.raises(pydantic.ValidationError, match="must be odd"):
        PPISPTemporalFilterConfig(window=4)
    with pytest.raises(pydantic.ValidationError):
        PPISPTemporalFilterConfig(kind="max")  # type: ignore[arg-type]
    for points in ([], [-1], [2000, 2000]):
        with pytest.raises(pydantic.ValidationError, match="distinct non-negative update counts"):
            PPISPTemporalFilterConfig(steps_before_end=points)


def test_ppisp_without_the_filter_never_touches_the_per_frame_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    pp = _make_ppisp(monkeypatch, [6, 6], None)
    pp.train()
    _jitter(pp)
    before = (pp.ppisp.exposure_params.detach().clone(), pp.ppisp.color_params.detach().clone())
    _run(pp, range(1, 15001))
    assert torch.equal(pp.ppisp.exposure_params, before[0]) and torch.equal(pp.ppisp.color_params, before[1])
    assert pp.get_extra_state() == {"ppisp_version": pp._ppisp_version}
    assert pp.temporal_filter_points() == []


@pytest.mark.parametrize(
    ("max_steps", "expected"),
    [
        (15000, [13000, 15000]),  # car2sim_15k: 2000 updates before the end and after the last one
        (7500, [5500, 7500]),  # two processes: 7,500 updates per process
        (30000, [28000, 30000]),  # step scaling factor 1
        (1500, [1500]),  # a run shorter than 2000 updates: only the point after the last update exists
    ],
)
def test_ppisp_temporal_filter_counts_back_from_the_end_of_any_run(
    monkeypatch: pytest.MonkeyPatch, max_steps: int, expected: list[int]
) -> None:
    pp = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER, max_steps=max_steps)
    pp.train()
    fired = _record_applications(monkeypatch, pp)
    assert pp.temporal_filter_points() == expected
    _run(pp, range(1, max_steps + 1))
    assert fired == expected


def test_ppisp_temporal_filter_runs_after_the_update_and_never_in_the_forward(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The system applies the filter at the end of a batch; no forward (training or not) filters, so the schedule does
    not depend on what a batch renders."""
    pp = _make_ppisp(monkeypatch, [6, 7], PPISPTemporalFilterConfig(steps_before_end=[0], window=3), max_steps=100)
    _jitter(pp)
    pp.train()
    for step in range(100):
        _forward(pp, step)
    pp.eval()
    _forward(pp, 200)
    assert float(pp.ppisp.exposure_params.abs().sum()) == pytest.approx(2.0)
    pp.train()
    _run(pp, range(1, 100))  # before the last update completes
    assert float(pp.ppisp.exposure_params.abs().sum()) == pytest.approx(2.0)
    with caplog.at_level(logging.INFO, logger=post_processing_module.__name__):
        pp.apply_due_temporal_filter(100)
    # the median of three removes the one spiky frame of each camera block, in both parameters
    assert torch.equal(pp.ppisp.exposure_params.detach(), torch.zeros(13))
    assert torch.equal(pp.ppisp.color_params.detach(), torch.zeros(13, 8))
    assert pp.ppisp.exposure_params.requires_grad
    assert "temporal_filter: after 100 updates, median window 3 over 2 camera blocks" in caplog.text
    assert pp.get_extra_state()["temporal_filter_last_step"] == 100
    # once per point: a new spike afterwards stays
    _jitter(pp)
    pp.apply_due_temporal_filter(100)
    assert float(pp.ppisp.exposure_params.abs().sum()) == pytest.approx(2.0)


def test_ppisp_temporal_filter_apply_to_exposure_only(monkeypatch: pytest.MonkeyPatch) -> None:
    pp = _make_ppisp(
        monkeypatch, [7], PPISPTemporalFilterConfig(steps_before_end=[0], window=3, apply_to="exposure"), max_steps=1
    )
    pp.train()
    _jitter(pp)
    pp.apply_due_temporal_filter(1)
    assert torch.equal(pp.ppisp.exposure_params.detach(), torch.zeros(7))
    assert float(pp.ppisp.color_params[3, 3]) == -1.0


def test_ppisp_temporal_filter_last_application_survives_a_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run resumed between the two applications fires once more after the last update, not at the first resumed
    batch; a resume from a checkpoint saved before a point catches that point at its first batch end."""
    pp = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER)
    pp.train()
    pp.apply_due_temporal_filter(13000)
    state = pp.state_dict()
    assert pp.get_extra_state()["temporal_filter_last_step"] == 13000

    resumed = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER)
    resumed.load_state_dict(state)
    resumed.train()
    fired = _record_applications(monkeypatch, resumed)
    _run(resumed, range(14001, 15001))
    assert fired == [15000]

    before_point = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER)
    before_point.train()
    fired = _record_applications(monkeypatch, before_point)
    _run(before_point, range(13100, 15001))  # resumed at 13099 completed updates, past the first point
    assert fired == [13100, 15000]


def test_ppisp_temporal_filter_weights_only_resume_runs_as_a_new_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A weights-only resume restores the last application of the finished run (after 15000 updates) while the update
    count starts again at 0: the filter forgets it and runs at its points, as in a fresh run."""
    finished = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER)
    finished.train()
    _run(finished, range(1, 15001))
    state = finished.state_dict()
    assert finished.get_extra_state()["temporal_filter_last_step"] == 15000

    resumed = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER)
    resumed.load_state_dict(state, assign=True)  # as nurec/systems/base.py loads a checkpoint
    assert resumed._temporal_filter_last_step == 15000
    resumed.train()
    fired = _record_applications(monkeypatch, resumed)
    with caplog.at_level(logging.INFO, logger=post_processing_module.__name__):
        _run(resumed, range(1, 15001))
    assert fired == [13000, 15000]
    assert "the restored last-applied update count 15000 is later than the current 1" in caplog.text


def test_ppisp_temporal_filters_are_applied_through_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """apply_due_ppisp_temporal_filters, which the Gaussian system calls at every batch end, reaches every PPISP
    post-processing of the model and skips a model without post-processings."""
    pp = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER)
    pp.train()
    fired = _record_applications(monkeypatch, pp)
    other = _make_pp(test_no_pe_map=True)
    for completed in range(1, 15001):
        post_processing_module.apply_due_ppisp_temporal_filters(
            SimpleNamespace(post_processings=[other, pp]), completed_steps=completed
        )
    assert fired == [13000, 15000]
    post_processing_module.apply_due_ppisp_temporal_filters(object(), completed_steps=15000)
    post_processing_module.apply_due_ppisp_temporal_filters(None, completed_steps=15000)


def test_ppisp_temporal_filter_refuses_a_run_without_a_step_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    pp = _make_ppisp(monkeypatch, [6, 6], PRESET_FILTER, max_steps=-1)
    with pytest.raises(RuntimeError, match=r"no step budget \(trainer.max_steps=-1\)"):
        pp.apply_due_temporal_filter(1)


def test_ppisp_temporal_filter_refuses_parameters_that_do_not_match_the_frame_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pp = _make_ppisp(monkeypatch, [6, 6], PPISPTemporalFilterConfig(window=3))
    pp.ppisp.exposure_params = nn.Parameter(torch.zeros(11))
    with pytest.raises(RuntimeError, match="expected one per training frame"):
        pp.apply_temporal_filter(15000)


# ---------------------------------------------------------------------------
# forward_batched: all views of a camera batch in one call
# ---------------------------------------------------------------------------

_N_FRAMES_PER_CAMERA = [3, 2, 4]
# Views of one camera batch: (training_frame_idx, unique_sensor_idx, (width, height) of the subsampled sensor).
# Each view has its own sensor resolution, which only the coordinate normalization sees. The last view is
# outside the training set.
_VIEWS = [(1, 0, (16, 8)), (4, 1, (32, 16)), (-1, 2, (24, 12))]
_VIEW_SETS = [[0], [1], [2], [0, 1, 2], [2, 0]]
# (height, width) of the rendered crop of each view.
_CROP = (4, 16)  # 64 rows: a multiple of the legacy PPISP warp size
_ODD_CROP = (5, 13)  # 65 rows
_CUDA = torch.device("cuda")
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="post-processing kernels need CUDA")


def _rendered(rgb: torch.Tensor, extras: ExtraSignal | None = None) -> GaussiansRenderReturn:
    return GaussiansRenderReturn(
        rgb=rgb, opacity=torch.ones(rgb.shape[0], 1, device=rgb.device), extra_ray_signals=extras
    )


_BATCHED_MODULES: dict[str, tuple[type[BasePostProcessing], Any]] = {
    "bilateral_grid_per_frame": (
        BilateralGridPerFrame,
        BilateralGridPostProcessingConfig(name="bilateral-grid-per-frame", width=4, height=3, depth=2),
    ),
    "bilateral_grid_per_camera": (
        BilateralGridPerCamera,
        BilateralGridPostProcessingConfig(name="bilateral-grid-per-camera", width=4, height=3, depth=2),
    ),
    "ppisp": (PPISPPostProcessing, PPISPPostProcessingConfig(name="ppisp-post-processing")),
    "ppisp_legacy": (
        PPISPLegacyPostProcessing,
        PPISPLegacyPostProcessingConfig(name="ppisp-post-processing-legacy"),
    ),
}


def _make_batched_module(module: str) -> BasePostProcessing:
    """The post-processing on CUDA, with parameters that are not the identity."""
    cls, config = _BATCHED_MODULES[module]
    pp = cls(config, MockTrainerConfig(), _N_FRAMES_PER_CAMERA, []).to(_CUDA)
    with torch.no_grad():
        for parameter in pp.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    return pp


def _view_pixel_coords(view: int, crop: tuple[int, int], device: torch.device = _CUDA) -> torch.Tensor:
    """Pixel centers of a (height, width) crop of the sensor of a view, offset per view."""
    h, w = crop
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    offset = view * (_VIEWS[view][2][0] - w) // 2
    return torch.stack([xs + offset + 0.5, ys + view + 0.5], dim=-1).reshape(-1, 2)


def _view_kwargs(views: list[int], crop: tuple[int, int], device: torch.device = _CUDA) -> dict[str, Any]:
    """The ``forward_batched`` arguments of the views."""
    return {
        "pixel_coords": torch.cat([_view_pixel_coords(view, crop, device) for view in views]),
        "resolutions": [_VIEWS[view][2] for view in views],
        "training_frame_idxs": [_VIEWS[view][0] for view in views],
        "unique_sensor_idxs": [_VIEWS[view][1] for view in views],
        "rows_per_view": crop[0] * crop[1],
    }


def _per_view_reference(pp: BasePostProcessing, rgb: torch.Tensor, view: int, crop: tuple[int, int]) -> torch.Tensor:
    """The transform of one view as the single-view forward computed it before batching."""
    training_frame_idx, unique_sensor_idx, (w, h) = _VIEWS[view]
    pixel_coords = _view_pixel_coords(view, crop)
    n = rgb.shape[0]
    if isinstance(pp, PPISPPostProcessing):
        return pp.ppisp(
            rgb, pixel_coords, resolution=(w, h), camera_idx=unique_sensor_idx, frame_idx=training_frame_idx
        )
    if isinstance(pp, PPISPLegacyPostProcessing):
        coords_xy = pixel_coords / torch.tensor([w - 1, h - 1], device=_CUDA, dtype=torch.float32)
        return pp.ppisp(
            rgb,
            coords_xy,
            torch.full((n,), unique_sensor_idx, dtype=torch.int16, device=_CUDA),
            torch.full((n,), training_frame_idx, dtype=torch.int32, device=_CUDA),
        )
    assert isinstance(pp, BilateralGridPerFrame | BilateralGridPerCamera)
    grid_idx = training_frame_idx if isinstance(pp, BilateralGridPerFrame) else unique_sensor_idx
    coords_xy = (pixel_coords - 0.5) / torch.tensor([w - 1, h - 1], device=_CUDA, dtype=torch.float32)
    return pp.bilateral_grid(rgb, coords_xy, torch.full((n,), grid_idx, dtype=torch.int32, device=_CUDA))


def _stacked_per_view_reference(
    pp: BasePostProcessing, rgb: torch.Tensor, views: list[int], crop: tuple[int, int]
) -> torch.Tensor:
    return torch.cat(
        [
            _per_view_reference(pp, view_rgb, view, crop)
            for view_rgb, view in zip(rgb.split(crop[0] * crop[1]), views, strict=True)
        ]
    )


@_needs_cuda
@pytest.mark.parametrize(
    ("module", "views", "crop"),
    [
        pytest.param(module, views, crop, id=f"{module}-views{views}-rows{crop[0] * crop[1]}".replace(" ", ""))
        for module in sorted(_BATCHED_MODULES)
        for views in _VIEW_SETS
        for crop in (_CROP, _ODD_CROP)
        # The parameter gradients of legacy PPISP are exact only if each view ends on a warp boundary.
        if not (module == "ppisp_legacy" and len(views) > 1 and crop == _ODD_CROP)
    ],
)
def test_forward_batched_equals_the_stacked_per_view_transforms(
    module: str, views: list[int], crop: tuple[int, int]
) -> None:
    torch.manual_seed(0)
    pp = _make_batched_module(module)
    rows = crop[0] * crop[1]
    rgb = torch.rand(len(views) * rows, 3, device=_CUDA)

    rgb_batched = rgb.clone().requires_grad_(True)
    results = GaussiansCompositeReturn(rendered_cam=_rendered(rgb_batched * 1.0))
    pp.forward_batched(results, **_view_kwargs(views, crop))
    rendered = results.rendered_cam
    assert rendered is not None and rendered.rgb is not None
    out = rendered.rgb
    upstream = torch.rand_like(out)
    (out * upstream).sum().backward()
    batched_grads = [p.grad.clone() for p in pp.parameters() if p.grad is not None]
    pp.zero_grad(set_to_none=True)

    rgb_views = rgb.clone().requires_grad_(True)
    reference = _stacked_per_view_reference(pp, rgb_views * 1.0, views, crop)
    (reference * upstream).sum().backward()
    reference_grads = [p.grad.clone() for p in pp.parameters() if p.grad is not None]

    # Forward: the same kernels on the same rows, so bit-identical.
    assert torch.equal(out, reference)
    # The CUDA bilateral grid leaves the input gradient of novel-view rows (frame -1) unwritten
    # (training never sees them), so only the other rows have a defined input gradient.
    defined_rows = torch.tensor(
        [not (module == "bilateral_grid_per_frame" and _VIEWS[view][0] == -1) for view in views], device=_CUDA
    ).repeat_interleave(rows)
    if defined_rows.any():
        assert not torch.equal(out[defined_rows], rgb[defined_rows]), "the test parameters must not be the identity"
    # Backward: bit-identical input gradients; parameter gradients are accumulated with atomics
    # in the bilateral grid kernel, so their summation order differs between one and B calls.
    assert torch.equal(
        cast(torch.Tensor, rgb_batched.grad)[defined_rows], cast(torch.Tensor, rgb_views.grad)[defined_rows]
    )
    assert len(batched_grads) == len(reference_grads) > 0
    for batched_grad, reference_grad in zip(batched_grads, reference_grads, strict=True):
        torch.testing.assert_close(batched_grad, reference_grad, rtol=1e-5, atol=1e-6)


@_needs_cuda
def test_ppisp_legacy_forward_batched_rejects_unaligned_views_with_gradients() -> None:
    pp = _make_batched_module("ppisp_legacy")
    views = [0, 1]
    rgb = torch.rand(len(views) * _ODD_CROP[0] * _ODD_CROP[1], 3, device=_CUDA, requires_grad=True)
    results = GaussiansCompositeReturn(rendered_cam=_rendered(rgb))
    with torch.enable_grad(), pytest.raises(AssertionError):
        pp.forward_batched(results, **_view_kwargs(views, _ODD_CROP))


@_needs_cuda
def test_ppisp_legacy_forward_batched_renders_views_that_end_inside_a_warp() -> None:
    """Without gradients, legacy PPISP has no limit on the rows of a view."""
    torch.manual_seed(0)
    pp = _make_batched_module("ppisp_legacy")
    views = [0, 1, 2]
    rgb = torch.rand(len(views) * _ODD_CROP[0] * _ODD_CROP[1], 3, device=_CUDA)
    results = GaussiansCompositeReturn(rendered_cam=_rendered(rgb))

    with torch.no_grad():
        pp.forward_batched(results, **_view_kwargs(views, _ODD_CROP))
        reference = _stacked_per_view_reference(pp, rgb, views, _ODD_CROP)

    assert results.rendered_cam is not None
    assert torch.equal(cast(torch.Tensor, results.rendered_cam.rgb), reference)


@_needs_cuda
@pytest.mark.parametrize(
    ("module", "indices"),
    [
        ("bilateral_grid_per_frame", ["training_frame_idx"]),
        ("bilateral_grid_per_camera", ["unique_sensor_idx"]),
        ("ppisp", ["training_frame_idx", "unique_sensor_idx"]),
        ("ppisp_legacy", ["training_frame_idx", "unique_sensor_idx"]),
    ],
)
def test_single_view_forward_needs_only_the_indices_that_the_post_processing_reads(
    module: str, indices: list[str]
) -> None:
    """The single-view contract from before batching: a grid per frame reads no sensor index, a grid per camera no frame."""
    torch.manual_seed(0)
    pp = _make_batched_module(module)
    rgb = torch.rand(_ODD_CROP[0] * _ODD_CROP[1], 3, device=_CUDA)
    training_frame_idx, unique_sensor_idx, resolution = _VIEWS[1]
    index_values = {"training_frame_idx": training_frame_idx, "unique_sensor_idx": unique_sensor_idx}
    results = GaussiansCompositeReturn(rendered_cam=_rendered(rgb))

    pp(
        results,
        rays=torch.zeros(rgb.shape[0], 6, device=_CUDA),
        pixel_coords=_view_pixel_coords(1, _ODD_CROP),
        resolution=resolution,
        **{name: index_values[name] for name in indices},
    )

    assert results.rendered_cam is not None
    assert torch.equal(cast(torch.Tensor, results.rendered_cam.rgb), _per_view_reference(pp, rgb, 1, _ODD_CROP))


@pytest.mark.parametrize("views", [[1], [0, 1, 2]])
def test_dinov2_pe_forward_batched_equals_the_stacked_per_view_transforms(views: list[int]) -> None:
    torch.manual_seed(0)
    cpu = torch.device("cpu")
    pp = _make_pp(test_no_pe_map=False, n_dims=8)
    pp.train()
    rows = _ODD_CROP[0] * _ODD_CROP[1]
    feats = torch.rand(len(views) * rows, 8)

    feats_batched = feats.clone().requires_grad_(True)
    results = GaussiansCompositeReturn(
        rendered_cam=_rendered(torch.zeros(len(views) * rows, 3), ExtraSignal(dinov2_feats=feats_batched * 1.0))
    )
    pp.forward_batched(results, **_view_kwargs(views, _ODD_CROP, cpu))
    assert results.rendered_cam is not None and results.rendered_cam.extra_ray_signals is not None
    out = cast(torch.Tensor, results.rendered_cam.extra_ray_signals.dinov2_feats)
    upstream = torch.rand_like(out)
    (out * upstream).sum().backward()
    batched_grads = [cast(torch.Tensor, p.grad).clone() for p in pp.parameters()]
    pp.zero_grad(set_to_none=True)

    # The embedding of each view as the single-view forward computed it before batching.
    feats_views = feats.clone().requires_grad_(True)
    reference = torch.cat(
        [
            view_feats
            + torch.nn.functional.grid_sample(
                pp.pe_head(pp.learnable_pe_map),
                (_view_pixel_coords(view, _ODD_CROP, cpu) / torch.tensor(_VIEWS[view][2])).reshape(1, 1, -1, 2) * 2 - 1,
                align_corners=False,
                mode="bilinear",
                padding_mode="border",
            )
            .squeeze(2)
            .squeeze(0)
            .permute(1, 0)
            for view_feats, view in zip((feats_views * 1.0).split(rows), views, strict=True)
        ]
    )
    (reference * upstream).sum().backward()

    # grid_sample samples each row on its own, so the batched rows equal the per-view rows.
    assert torch.equal(out, reference)
    assert not torch.equal(out, feats), "the embedding must not be zero"
    assert torch.equal(cast(torch.Tensor, feats_batched.grad), cast(torch.Tensor, feats_views.grad))
    # The embedding map gradient sums over all rows: the summation order differs between one and B calls.
    for batched_grad, parameter in zip(batched_grads, pp.parameters(), strict=True):
        torch.testing.assert_close(batched_grad, cast(torch.Tensor, parameter.grad), rtol=1e-5, atol=1e-6)


def _host_sync_warnings(call: Any) -> list[str]:
    """The synchronizing CUDA operations that a warm ``call`` reports in sync debug mode."""
    call()
    torch.cuda.synchronize()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            call()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    return [str(w.message) for w in caught if "called a synchronizing CUDA operation" in str(w.message)]


@_needs_cuda
@pytest.mark.parametrize("module", [*sorted(_BATCHED_MODULES), "dinov2_pe"])
@pytest.mark.parametrize("views", [[1], [0, 1, 2]], ids=["one-view", "three-views"])
@pytest.mark.parametrize("with_gradients", [False, True], ids=["render", "train"])
def test_post_processing_issues_no_host_sync(module: str, views: list[int], with_gradients: bool) -> None:
    """Render and training calls must not synchronize the host with the GPU."""
    pp = _make_pp(test_no_pe_map=False).to(_CUDA) if module == "dinov2_pe" else _make_batched_module(module)
    n = len(views) * _CROP[0] * _CROP[1]
    rgb = torch.rand(n, 3, device=_CUDA)
    feats = torch.rand(n, 8, device=_CUDA)
    rays = torch.zeros(n, 6, device=_CUDA)
    kwargs = _view_kwargs(views, _CROP)

    def call() -> None:
        call_rgb = rgb.detach().clone().requires_grad_(with_gradients)
        call_feats = feats.detach().clone().requires_grad_(with_gradients)
        results = GaussiansCompositeReturn(rendered_cam=_rendered(call_rgb, ExtraSignal(dinov2_feats=call_feats)))
        pp.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(with_gradients):
            if len(views) > 1:
                pp.forward_batched(results, **kwargs)
            else:
                # One view: the single-view entry point, as a camera render calls it.
                pp(
                    results,
                    rays=rays,
                    pixel_coords=kwargs["pixel_coords"],
                    resolution=kwargs["resolutions"][0],
                    training_frame_idx=kwargs["training_frame_idxs"][0],
                    unique_sensor_idx=kwargs["unique_sensor_idxs"][0],
                )
            if with_gradients:
                rendered = results.rendered_cam
                assert rendered is not None
                if module == "dinov2_pe":
                    assert rendered.extra_ray_signals is not None
                    output = rendered.extra_ray_signals.dinov2_feats
                else:
                    output = rendered.rgb
                assert output is not None
                output.backward(torch.ones_like(output))

    assert _host_sync_warnings(call) == []


def test_ragged_postprocessing_uses_each_views_coordinates_and_indices() -> None:
    counts = [2, 1, 3]
    coords = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    divisors = [(2, 4), (1, 1), (3, 6)]
    expected = torch.cat([view / torch.tensor(divisor) for view, divisor in zip(coords.split(counts), divisors)])
    torch.testing.assert_close(post_processing_module._divide_per_view(coords, divisors, counts), expected)
    ids = post_processing_module._repeat_per_row([4, 7, -1], counts, torch.int32, coords.device)
    assert ids.tolist() == [4, 4, 7, -1, -1, -1]


@_needs_cuda
def test_frozen_legacy_ppisp_accepts_unaligned_views_and_preserves_rgb_gradients() -> None:
    pp = _make_batched_module("ppisp_legacy").requires_grad_(False)
    views = [0, 1]
    rgb = torch.rand(130, 3, device=_CUDA, requires_grad=True)
    results = GaussiansCompositeReturn(rendered_cam=_rendered(rgb))
    pp.forward_batched(results, **_view_kwargs(views, _ODD_CROP))
    assert results.rendered_cam is not None and results.rendered_cam.rgb is not None
    expected = _stacked_per_view_reference(pp, rgb, views, _ODD_CROP)
    grad = torch.rand_like(expected)
    actual_grad = torch.autograd.grad(results.rendered_cam.rgb, rgb, grad)[0]
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, rgb, grad)[0])
