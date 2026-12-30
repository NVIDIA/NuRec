# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from torch.utils._python_dispatch import TorchDispatchMode

from nurec.models.gaussians.camera_batch_postprocessing import (
    _pixel_coordinates,
    _pixel_layout,
    finish_camera_batch,
)
from nurec.utils.batch import RectSubsampled
from nurec.utils.camera_batch_metadata import CameraBatchFrameSpec, prepare_camera_batch_metadata
from nurec.utils.tensor_views import shares_tensor_view
from nurec.utils.types import ExtraSignal, GaussiansCompositeReturn, GaussiansRenderReturn


class _Background:
    def __init__(self):
        """Initialize the test double and retain its configured inputs and recorded calls."""
        self.calls = 0

    def __call__(self, directions, output, is_training):
        """Apply the fixture behavior and record its inputs for later assertions."""
        assert not is_training
        self.calls += 1
        camera = output.rendered_cam
        camera.rgb = camera.rgb + directions * (1 - camera.opacity[:, None])
        if camera.extra_ray_signals is None:
            camera.extra_ray_signals = ExtraSignal()
        camera.extra_ray_signals.rgb_background = directions


def _batch(height, width, mask=None, subsample=None, sensor=0, frame=0):
    """Construct one camera render batch with the requested crop and training identities."""
    rays = torch.arange(height * width * 6, dtype=torch.float32).reshape(1, height, width, 6) / 100
    return SimpleNamespace(
        rendering=SimpleNamespace(camera=SimpleNamespace(h=height, w=width, rays=rays, active_tile_mask=mask)),
        data=SimpleNamespace(
            camera=SimpleNamespace(
                meta=[
                    SimpleNamespace(
                        subsample=subsample,
                        unique_sensor_idx=sensor,
                        training_frame_idx=frame,
                    )
                ]
            )
        ),
    )


def test_finishing_combines_pixels_once_and_preserves_per_camera_metadata():
    """Verify finishing combines pixels once and preserves per camera metadata."""
    batches = [
        _batch(3, 5, torch.tensor([[[True, False, True], [False, True, True]]])),
        _batch(2, 3),
        _batch(3, 5, torch.tensor([[[False, True, True], [True, False, True]]])),
    ]
    background = _Background()
    model = SimpleNamespace(
        training=False,
        background=background,
        post_processings=[],
        saturate_radiance=True,
        _active_camera_tile_size=lambda width, height: (2, 2),
    )
    outputs = []
    expected = []
    for index, batch in enumerate(batches):
        count = batch.rendering.camera.h * batch.rendering.camera.w
        rgb = torch.full((count, 3), 0.4)
        normal = torch.arange(count * 3, dtype=torch.float32).reshape(count, 3)
        opacity = torch.full((count,), 0.2)
        visibility = torch.tensor([True, False, index == 0])
        output = GaussiansCompositeReturn(
            rendered_cam=GaussiansRenderReturn(
                rgb=rgb,
                opacity=opacity,
                normal=normal,
                distance=torch.arange(count, dtype=torch.float32),
                visibility=visibility,
                frustum_visibility=~visibility,
                cumulated_weights=torch.tensor([index + 0.1]),
                extra_ray_signals=ExtraSignal(velocity=normal.clone()),
            ),
            deform_smoothness=torch.tensor([index + 0.2]),
        )
        expected_rgb = rgb + batch.rendering.camera.rays.reshape(-1, 6)[:, 3:] * 0.8
        mask = batch.rendering.camera.active_tile_mask
        if mask is not None:
            mask = mask.repeat_interleave(2, 1).repeat_interleave(2, 2)
            mask = mask[:, : batch.rendering.camera.h, : batch.rendering.camera.w].reshape(-1)
            expected_rgb[~mask] = 0
        expected.append(
            (
                expected_rgb.clamp(0, 1),
                F.normalize(normal, dim=-1),
                visibility,
                output.rendered_cam.frustum_visibility,
                output.rendered_cam.cumulated_weights,
                output.deform_smoothness,
            )
        )
        outputs.append(output)
    with torch.no_grad():
        actual = finish_camera_batch(model, batches, outputs)
    assert background.calls == 1
    for index, (result, reference) in enumerate(zip(actual, expected, strict=True)):
        camera = result.rendered_cam
        torch.testing.assert_close(camera.rgb, reference[0], rtol=0, atol=0)
        torch.testing.assert_close(camera.normal, reference[1], rtol=0, atol=0)
        assert camera.visibility is reference[2]
        assert camera.frustum_visibility is reference[3]
        assert camera.cumulated_weights is reference[4]
        assert result.deform_smoothness is reference[5]
        torch.testing.assert_close(
            camera.extra_ray_signals.rgb_background,
            batches[index].rendering.camera.rays.reshape(-1, 6)[:, 3:],
        )


def test_pixel_coordinates_preserves_crops_resolution_and_camera_frame_ids():
    """Verify pixel metadata preserves crops resolution and camera frame ids."""
    crops = [
        RectSubsampled.from_subsample(
            original_width=20, original_height=16, width=3, height=2, i=2, j=1, subsample_factor=2
        ),
        RectSubsampled.from_subsample(original_width=12, original_height=9, width=2, height=4, i=1, j=3),
    ]
    batches = [
        _batch(crop.height, crop.width, subsample=crop, sensor=4 - i, frame=-1 + i) for i, crop in enumerate(crops)
    ]
    layout = _pixel_layout(batches)
    coords = _pixel_coordinates(layout, "cpu")
    torch.testing.assert_close(coords, torch.cat([crop.pixel_coordinates().reshape(-1, 2) for crop in crops]))
    assert [(row[5], row[6]) for row in layout] == [(10, 8), (12, 9)]
    assert [row[7] for row in layout] == [4, 3]
    assert [row[8] for row in layout] == [-1, 0]


def test_gradient_recording_is_rejected():
    """Verify gradient recording is rejected."""
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        finish_camera_batch(SimpleNamespace(training=False), [_batch(1, 1)], [object()])


def test_broadcast_background_color_is_preserved_for_each_camera():
    """Verify broadcast background color is preserved for each camera."""
    color = torch.tensor([0.2, 0.4, 0.7])

    def background(directions, output, is_training):
        """Apply the test background while checking shared ray/output storage."""
        camera = output.rendered_cam
        camera.rgb = camera.rgb + color * (1 - camera.opacity[:, None])
        camera.extra_ray_signals = ExtraSignal(rgb_background=color)

    model = SimpleNamespace(training=False, background=background, post_processings=[], saturate_radiance=False)
    batches = [_batch(2, 3), _batch(3, 4)]
    outputs = [
        GaussiansCompositeReturn(
            rendered_cam=GaussiansRenderReturn(
                rgb=torch.zeros(batch.rendering.camera.h * batch.rendering.camera.w, 3),
                opacity=torch.zeros(batch.rendering.camera.h * batch.rendering.camera.w),
            )
        )
        for batch in batches
    ]
    with torch.no_grad():
        actual = finish_camera_batch(model, batches, outputs)
    for result in actual:
        assert result.rendered_cam.extra_ray_signals.rgb_background is color
        torch.testing.assert_close(result.rendered_cam.rgb, color.expand_as(result.rendered_cam.rgb))


def test_dinov2_postprocessing_matches_independent_camera_crops():
    """Verify dinov2 postprocessing matches independent camera crops."""
    from nurec.models.post_processing import DinoV2PEPostProcessing

    torch.manual_seed(19)
    stage = DinoV2PEPostProcessing.__new__(DinoV2PEPostProcessing)
    torch.nn.Module.__init__(stage)
    stage.config = SimpleNamespace(test_no_pe_map=False)
    stage.learnable_pe_map = torch.nn.Parameter(torch.randn(1, 2, 4, 5))
    stage.pe_head = torch.nn.Conv2d(2, 4, 1)
    stage.eval()
    crops = [
        RectSubsampled.from_subsample(original_width=20, original_height=16, width=3, height=2, i=2, j=1),
        RectSubsampled.from_subsample(original_width=12, original_height=9, width=2, height=4, i=1, j=3),
    ]
    batches = [_batch(crop.height, crop.width, subsample=crop) for crop in crops]
    outputs = []
    references = []
    for crop, batch in zip(crops, batches, strict=True):
        count = crop.height * crop.width
        features = torch.randn(count, 4)

        def result():
            """Construct one rendered camera result for the post-processing comparison."""
            return GaussiansCompositeReturn(
                rendered_cam=GaussiansRenderReturn(
                    rgb=torch.zeros(count, 3),
                    opacity=torch.ones(count),
                    extra_ray_signals=ExtraSignal(dinov2_feats=features.clone()),
                )
            )

        output, reference = result(), result()
        with torch.no_grad():
            stage(
                reference,
                rays=batch.rendering.camera.rays.reshape(-1, 6),
                pixel_coords=crop.pixel_coordinates().reshape(-1, 2),
                resolution=crop.downsampled_resolution(),
            )
        outputs.append(output)
        references.append(reference)
    model = SimpleNamespace(training=False, post_processings=[stage], saturate_radiance=False)
    with torch.no_grad():
        actual = finish_camera_batch(model, batches, outputs, render_background=False)
    for output, reference in zip(actual, references, strict=True):
        torch.testing.assert_close(
            output.rendered_cam.extra_ray_signals.dinov2_feats,
            reference.rendered_cam.extra_ray_signals.dinov2_feats,
            rtol=0,
            atol=0,
        )


@torch.no_grad()
def test_bilateral_grid_postprocessing_matches_independent_camera_crops():
    """Match scalar crop corrections while preserving each view's nonzero sensor slot."""
    from nurec.models.post_processing import BilateralGridPerCamera
    from nurec.models.post_processings.bilateral_grid.bilateral_grid import BilateralGrid

    stage = BilateralGridPerCamera.__new__(BilateralGridPerCamera)
    torch.nn.Module.__init__(stage)
    stage.num_cameras = 5
    stage.bilateral_grid = BilateralGrid(5, 4, 4, 3)
    stage.eval()
    grid = stage.bilateral_grid.grid
    # Distinct camera corrections and spatial/brightness variation expose wrong grid selection.
    grid.add_(torch.linspace(-0.08, 0.08, grid.numel()).reshape_as(grid))
    crops = [
        RectSubsampled.from_subsample(
            original_width=20, original_height=16, width=3, height=2, i=2, j=1, subsample_factor=2
        ),
        RectSubsampled.from_subsample(original_width=12, original_height=9, width=2, height=4, i=1, j=3),
    ]
    batches = [_batch(crop.height, crop.width, subsample=crop, sensor=3 - i) for i, crop in enumerate(crops)]
    outputs = []
    references = []
    for index, (crop, batch) in enumerate(zip(crops, batches, strict=True)):
        count = crop.height * crop.width
        rgb = torch.linspace(0.2, 0.7, count * 3).reshape(count, 3)
        output, reference = [
            GaussiansCompositeReturn(rendered_cam=GaussiansRenderReturn(rgb=rgb.clone(), opacity=torch.ones(count)))
            for _ in range(2)
        ]
        stage(
            reference,
            rays=batch.rendering.camera.rays.reshape(-1, 6),
            pixel_coords=crop.pixel_coordinates().reshape(-1, 2),
            resolution=crop.downsampled_resolution(),
            unique_sensor_idx=3 - index,
        )
        assert not torch.allclose(reference.rendered_cam.rgb, rgb, rtol=0, atol=1e-6)
        outputs.append(output)
        references.append(reference)

    model = SimpleNamespace(training=False, post_processings=[stage], saturate_radiance=False)
    actual = finish_camera_batch(model, batches, outputs, render_background=False)

    for output, reference in zip(actual, references, strict=True):
        torch.testing.assert_close(output.rendered_cam.rgb, reference.rendered_cam.rgb, rtol=0, atol=1e-6)


def _cropped_postprocessing_views(identities, *, device):
    """Build independent input/reference RGB buffers with unequal cropped sensor grids."""
    crops = [
        RectSubsampled.from_subsample(
            original_width=20, original_height=16, width=3, height=2, i=2, j=1, subsample_factor=2
        ),
        RectSubsampled.from_subsample(original_width=12, original_height=9, width=2, height=4, i=1, j=3),
    ]
    batches, outputs, references = [], [], []
    for index, (crop, (sensor, frame)) in enumerate(zip(crops, identities, strict=True)):
        batch = _batch(crop.height, crop.width, subsample=crop, sensor=sensor, frame=frame)
        batch.rendering.camera.rays = batch.rendering.camera.rays.to(device)
        count = crop.height * crop.width
        rgb = torch.linspace(0.2 + index * 0.1, 0.6 + index * 0.1, count * 3, device=device).reshape(count, 3)
        output, reference = [
            GaussiansCompositeReturn(
                rendered_cam=GaussiansRenderReturn(rgb=rgb.clone(), opacity=torch.ones(count, device=device))
            )
            for _ in range(2)
        ]
        batches.append(batch)
        outputs.append(output)
        references.append(reference)
    return crops, batches, outputs, references


@pytest.mark.parametrize("frame_indices", [(4, 2), (-1, 2)])
@torch.no_grad()
def test_per_frame_bilateral_grid_postprocessing_matches_independent_crops(frame_indices):
    """Preserve each frame's grid selection, including the -1 identity fallback."""
    from nurec.models.post_processing import BilateralGridPerFrame
    from nurec.models.post_processings.bilateral_grid.bilateral_grid import BilateralGrid

    stage = BilateralGridPerFrame.__new__(BilateralGridPerFrame)
    torch.nn.Module.__init__(stage)
    stage.bilateral_grid = BilateralGrid(6, 4, 4, 3)
    grid = stage.bilateral_grid.grid
    grid.add_(torch.linspace(-0.08, 0.08, grid.numel()).reshape_as(grid))
    stage.eval()
    identities = [(3, frame) for frame in frame_indices]
    crops, batches, outputs, references = _cropped_postprocessing_views(identities, device="cpu")
    for frame, crop, batch, output, reference in zip(frame_indices, crops, batches, outputs, references, strict=True):
        stage(
            reference,
            rays=batch.rendering.camera.rays.reshape(-1, 6),
            pixel_coords=crop.pixel_coordinates().reshape(-1, 2),
            resolution=crop.downsampled_resolution(),
            training_frame_idx=frame,
            unique_sensor_idx=3,
        )
        original_rgb = output.rendered_cam.rgb
        if frame == -1:
            torch.testing.assert_close(reference.rendered_cam.rgb, original_rgb, rtol=0, atol=0)
        else:
            assert not torch.allclose(reference.rendered_cam.rgb, original_rgb, rtol=0, atol=1e-6)
    model = SimpleNamespace(training=False, post_processings=[stage], saturate_radiance=False)
    actual = finish_camera_batch(model, batches, outputs, render_background=False)
    for output, reference in zip(actual, references, strict=True):
        torch.testing.assert_close(output.rendered_cam.rgb, reference.rendered_cam.rgb, rtol=0, atol=1e-6)


@pytest.mark.parametrize("identities", [((3, 7), (2, 5)), ((3, 7), (3, 6))])
@torch.no_grad()
def test_legacy_ppisp_postprocessing_matches_independent_crops(identities):
    """Match real scalar PPISP for distinct sensors/frames and its legacy pixel-center convention."""
    from nurec.models.post_processing import PPISPLegacyPostProcessing
    from nurec.models.post_processings.ppisp_legacy import PPISPLegacy

    device = torch.device("cuda")
    stage = PPISPLegacyPostProcessing.__new__(PPISPLegacyPostProcessing)
    torch.nn.Module.__init__(stage)
    stage.num_cameras, stage.num_frames = 5, 10
    stage.ppisp = PPISPLegacy(device, [2] * stage.num_cameras, stage.num_cameras, stage.num_frames)
    stage.ppisp.exposure_params.copy_(torch.linspace(-0.3, 0.4, stage.num_frames, device=device))
    stage.ppisp.color_params[:, 1] = torch.linspace(-0.02, 0.02, stage.num_frames, device=device)
    stage.ppisp.vignetting_params[..., :2] = torch.tensor([0.45, 0.55], device=device)
    stage.ppisp.vignetting_params[..., 2] = torch.linspace(-0.2, -0.6, stage.num_cameras, device=device)[:, None]
    stage.ppisp.vignetting_params[..., 3:] = -0.01
    stage.ppisp.crf_params[..., 6].add_(torch.linspace(-0.08, 0.08, stage.num_cameras, device=device)[:, None])
    stage.eval()
    crops, batches, outputs, references = _cropped_postprocessing_views(identities, device=device)
    for (sensor, frame), crop, batch, output, reference in zip(
        identities, crops, batches, outputs, references, strict=True
    ):
        stage(
            reference,
            rays=batch.rendering.camera.rays.reshape(-1, 6),
            pixel_coords=crop.pixel_coordinates().reshape(-1, 2).to(device),
            resolution=crop.downsampled_resolution(),
            unique_sensor_idx=sensor,
            training_frame_idx=frame,
        )
        assert torch.isfinite(reference.rendered_cam.rgb).all()
        assert not torch.allclose(reference.rendered_cam.rgb, output.rendered_cam.rgb, rtol=0, atol=1e-6)
    model = SimpleNamespace(training=False, post_processings=[stage], saturate_radiance=False)
    actual = finish_camera_batch(model, batches, outputs, render_background=False)
    for output, reference in zip(actual, references, strict=True):
        torch.testing.assert_close(output.rendered_cam.rgb, reference.rendered_cam.rgb, rtol=0, atol=1e-6)


@torch.no_grad()
def test_unsupported_postprocessing_stage_is_rejected():
    """Reject unknown enabled stages explicitly while allowing the post-processing bypass."""
    _, batches, outputs, references = _cropped_postprocessing_views([(3, 7), (2, 5)], device="cpu")
    model = SimpleNamespace(training=False, post_processings=[torch.nn.Identity()], saturate_radiance=False)
    actual = finish_camera_batch(model, batches, outputs, enable_pp=False, render_background=False)
    for output, reference in zip(actual, references, strict=True):
        torch.testing.assert_close(output.rendered_cam.rgb, reference.rendered_cam.rgb, rtol=0, atol=0)
    with pytest.raises(ValueError, match=r"Camera batching does not support postprocessing Identity\."):
        finish_camera_batch(model, batches, outputs, render_background=False)


def test_finishing_reuses_packed_color_opacity_and_strided_ray_views():
    """Verify finishing reuses packed color opacity and strided ray views."""
    rgb = torch.linspace(0.0, 0.8, 36).reshape(2, 6, 3)
    opacity = torch.full((2, 6), 0.75)
    rays = torch.linspace(0.0, 0.1, 72).reshape(2, 1, 2, 3, 6)
    batches = [_batch(2, 3), _batch(2, 3)]
    outputs = []
    for index, batch in enumerate(batches):
        batch.rendering.camera.rays = rays[index]
        outputs.append(
            GaussiansCompositeReturn(rendered_cam=GaussiansRenderReturn(rgb=rgb[index], opacity=opacity[index]))
        )
    calls = []

    def background(directions, output, is_training):
        """Apply the test background while checking shared ray/output storage."""
        assert not is_training
        assert shares_tensor_view(directions, rays.reshape(-1, 6)[:, 3:])
        assert shares_tensor_view(output.rendered_cam.rgb, rgb.reshape(-1, 3))
        assert shares_tensor_view(output.rendered_cam.opacity, opacity.reshape(-1))
        calls.append(directions.shape[0])
        output.rendered_cam.rgb = output.rendered_cam.rgb + directions * 0.25

    class NoPackingCopies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            """Observe tensor operations so the test can detect unexpected allocation or copying."""
            assert func not in (torch.ops.aten.cat.default, torch.ops.aten.stack.default)
            return func(*args, **(kwargs or {}))

    model = SimpleNamespace(training=False, background=background, post_processings=[], saturate_radiance=False)
    with torch.no_grad(), NoPackingCopies():
        actual = finish_camera_batch(model, batches, outputs)
    assert calls == [12]
    for index, output in enumerate(actual):
        expected = rgb[index] + rays[index].reshape(-1, 6)[:, 3:] * 0.25
        torch.testing.assert_close(output.rendered_cam.rgb, expected, rtol=0, atol=0)


def test_prepared_pixel_coordinates_reuses_table_without_host_upload():
    """Verify prepared pixel metadata reuses table without host upload."""
    layout = [(0, 6, 3, 1, 2, 10, 8, 4, -1), (6, 8, 2, 2, 3, 12, 9, 1, 2)]
    expected = _pixel_coordinates(layout, "cpu")
    table = torch.tensor(layout, dtype=torch.int64)
    with patch("torch.tensor", side_effect=AssertionError("Prepared layout must not be rebuilt")):
        actual = _pixel_coordinates(layout, "cpu", table)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("change", ["none", "reordered", "crop", "frame"])
def test_finishing_only_reuses_matching_prepared_postprocessing_layout(change):
    """Verify finishing only reuses matching prepared postprocessing layout."""
    batches = [_batch(2, 3, sensor=1, frame=2), _batch(2, 3, sensor=0, frame=3)]
    specs = [
        CameraBatchFrameSpec(3, 2, 100, 200, 1, 2),
        CameraBatchFrameSpec(3, 2, 110, 210, 0, 3),
    ]
    metadata = prepare_camera_batch_metadata([specs], device=torch.device("cpu"))[0]
    for index, batch in enumerate(batches):
        rd = batch.rendering.camera
        rd.camera_batch_metadata = metadata
        rd.camera_batch_index = index
        rd.timestamps_startend_us_cpu = torch.tensor([[specs[index].start_us, specs[index].end_us]])
    if change == "reordered":
        batches.reverse()
    elif change == "crop":
        batches[0].data.camera.meta[0].subsample = RectSubsampled.from_subsample(
            original_width=6, original_height=4, width=3, height=2, i=1, j=1
        )
    elif change == "frame":
        batches[0].data.camera.meta[0].training_frame_idx = 4
    outputs = [
        GaussiansCompositeReturn(rendered_cam=GaussiansRenderReturn(rgb=torch.zeros(6, 3), opacity=torch.ones(6)))
        for _ in batches
    ]
    model = SimpleNamespace(training=False, post_processings=[object()], saturate_radiance=False)
    with torch.no_grad(), patch("nurec.models.gaussians.camera_batch_postprocessing._apply_postprocessing") as apply:
        finish_camera_batch(model, batches, outputs, render_background=False)
    assert apply.call_args.args[3] is (metadata.prepared_postprocessing_layout if change == "none" else None)


@pytest.mark.parametrize(
    "stage_name",
    ["DinoV2PEPostProcessing", "BilateralGridPerCamera", "BilateralGridPerFrame", "PPISPLegacyPostProcessing"],
)
@pytest.mark.parametrize("second_crop_size", [(2, 4), (3, 2)])
def test_inference_uses_shared_stage_interface_with_unequal_views(monkeypatch, stage_name, second_crop_size):
    from nurec.models import post_processing
    from nurec.models.gaussians.camera_batch_postprocessing import _apply_postprocessing

    stage_type = getattr(post_processing, stage_name)
    stage = stage_type.__new__(stage_type)
    torch.nn.Module.__init__(stage)
    stage.config = SimpleNamespace(test_no_pe_map=False)
    stage.num_cameras = 5
    stage.num_frames = 3
    calls = []

    def transform(results, **kwargs):
        calls.append(kwargs)
        # A transformation owned by the common entry point must affect inference too.
        results.rendered_cam.rgb = results.rendered_cam.rgb + 0.125

    monkeypatch.setattr(stage, "forward_batched", transform)
    crops = [
        RectSubsampled.from_subsample(original_width=12, original_height=9, width=3, height=2, i=2, j=1),
        RectSubsampled.from_subsample(
            original_width=10, original_height=8, width=second_crop_size[0], height=second_crop_size[1], i=1, j=3
        ),
    ]
    batches = [_batch(c.height, c.width, subsample=c, sensor=4 - i, frame=i - 1) for i, c in enumerate(crops)]
    counts = [c.height * c.width for c in crops]
    output = GaussiansCompositeReturn(
        rendered_cam=GaussiansRenderReturn(
            rgb=torch.zeros(sum(counts), 3),
            opacity=torch.ones(sum(counts)),
            extra_ray_signals=ExtraSignal(dinov2_feats=torch.zeros(sum(counts), 1)),
        )
    )
    with torch.no_grad():
        _apply_postprocessing([stage], output, _pixel_layout(batches))
    torch.testing.assert_close(output.rendered_cam.rgb, torch.full((sum(counts), 3), 0.125))
    (call,) = calls
    actual_counts = call["rows_per_view"]
    assert ([actual_counts] * len(counts) if isinstance(actual_counts, int) else list(actual_counts)) == counts
    assert call["resolutions"] == [c.downsampled_resolution() for c in crops]
    assert call["unique_sensor_idxs"] == [4, 3]
    assert call["training_frame_idxs"] == [-1, 0]
    torch.testing.assert_close(call["pixel_coords"], torch.cat([c.pixel_coordinates().reshape(-1, 2) for c in crops]))


def test_inference_retains_fused_modern_ppisp_path(monkeypatch):
    from nurec.models.gaussians import camera_batch_postprocessing as finishing
    from nurec.models.post_processing import PPISPPostProcessing

    stage = PPISPPostProcessing.__new__(PPISPPostProcessing)
    torch.nn.Module.__init__(stage)
    stage.ppisp = torch.nn.Identity()
    calls = []
    metadata = object()

    def fused(module, rgb, layout, *, metadata_tensor):
        calls.append((module, layout, metadata_tensor))
        return rgb + 0.25

    monkeypatch.setattr(finishing, "apply_camera_batch", fused)
    batches = [_batch(2, 3), _batch(4, 2)]
    layout = _pixel_layout(batches)
    output = GaussiansCompositeReturn(
        rendered_cam=GaussiansRenderReturn(rgb=torch.zeros(14, 3), opacity=torch.ones(14))
    )
    with torch.no_grad():
        finishing._apply_postprocessing([stage], output, layout, metadata_tensor=metadata)
    assert calls == [(stage.ppisp, layout, metadata)]
    torch.testing.assert_close(output.rendered_cam.rgb, torch.full((14, 3), 0.25))
    assert output.rendered_cam.extra_ray_signals is None
