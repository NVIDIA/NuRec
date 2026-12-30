# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ppisp import PPISP, PPISPConfig

from nurec.models.post_processings.ppisp_batch import apply_camera_batch
from nurec.utils.camera_batch_metadata import PreparedCameraBatchLayout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("prepared", [False, True])
def test_batch_matches_pinned_ppisp_across_cameras_frames_and_crops(dtype, prepared):
    """Verify batch matches pinned ppisp across cameras frames and crops."""
    torch.manual_seed(531)
    module = PPISP(3, 5, config=PPISPConfig(use_controller=False)).cuda().eval()
    with torch.no_grad():
        module.exposure_params.uniform_(-0.4, 0.4)
        module.vignetting_params.uniform_(-0.05, 0.05)
        module.color_params.uniform_(-0.2, 0.2)
        module.crf_params.add_(torch.randn_like(module.crf_params) * 0.1)
        # Unequal crop sizes and resolutions, reordered cameras, shared camera
        # calibration across different frames, and novel-view identity correction.
        specifications = [
            (7, 11, 2, 3, 23, 19, 2, 4),
            (5, 9, 1, 0, 17, 13, 0, -1),
            (17, 31, 0, 2, 31, 29, 1, 2),
            (3, 8, 4, 1, 23, 19, 2, 0),
        ]
        expected = []
        images = []
        metadata = []
        offset = 0
        for height, width, x, y, sensor_width, sensor_height, camera, frame in specifications:
            rgb = (torch.rand(height * width, 3, device="cuda") * 1.4 - 0.1).to(dtype)
            rows, columns = torch.meshgrid(
                torch.arange(y, y + height, device="cuda", dtype=torch.float32),
                torch.arange(x, x + width, device="cuda", dtype=torch.float32),
                indexing="ij",
            )
            coords = torch.stack((columns + 0.5, rows + 0.5), dim=-1).reshape(-1, 2)
            expected.append(module(rgb, coords, (sensor_width, sensor_height), camera, frame))
            images.append(rgb)
            metadata.append((offset, height * width, width, x, y, sensor_width, sensor_height, camera, frame))
            offset += height * width
        # A non-default stream also checks the extension uses the caller's stream.
        layout = PreparedCameraBatchLayout(metadata, device="cuda") if prepared else None
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if prepared:
                with (
                    patch("torch.tensor", side_effect=AssertionError("Prepared metadata must not be uploaded again")),
                    patch.object(
                        torch.Tensor, "cpu", side_effect=AssertionError("Prepared metadata must not be read back")
                    ),
                ):
                    actual = apply_camera_batch(module, torch.cat(images), metadata, metadata_tensor=layout)
            else:
                actual = apply_camera_batch(module, torch.cat(images), metadata)
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)


def test_active_controller_is_rejected_before_launch():
    """Verify active controller is rejected before launch."""
    module = SimpleNamespace(
        _ppisp_scheduler=None,
        config=SimpleNamespace(use_controller=True, controller_activation_ratio=0.8),
        controllers=[object()],
    )
    with torch.no_grad(), pytest.raises(ValueError, match="trained PPISP controller"):
        apply_camera_batch(module, torch.zeros(1, 3), [(0, 1, 1, 0, 0, 1, 1, 0, 0)])


def test_gradient_recording_is_rejected():
    """Verify gradient recording is rejected."""
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        apply_camera_batch(None, torch.zeros(1, 3), [])


def test_invalid_frame_fails_before_launch():
    """Verify invalid frame fails before launch."""
    module = SimpleNamespace(
        _ppisp_scheduler=None,
        config=SimpleNamespace(use_controller=False, controller_activation_ratio=1.0),
        controllers=[],
        num_cameras=1,
        num_frames=2,
    )
    with torch.no_grad(), pytest.raises(ValueError, match="frame index"):
        apply_camera_batch(module, torch.zeros(1, 3), [(0, 1, 1, 0, 0, 1, 1, 0, 2)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_invalid_prepared_metadata_headers_are_rejected():
    """Verify invalid prepared metadata headers are rejected."""
    module = PPISP(1, 1, config=PPISPConfig(use_controller=False)).cuda().eval()
    rows = [(0, 1, 1, 0, 0, 1, 1, 0, 0)]
    rgb = torch.zeros(1, 3, device="cuda")
    invalid = [
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(rows, dtype=torch.int32, device="cuda"),
        torch.zeros(2, 9, dtype=torch.int64, device="cuda"),
        torch.zeros(1, 18, dtype=torch.int64, device="cuda")[:, ::2],
    ]
    with torch.no_grad():
        for layout in invalid:
            with pytest.raises(ValueError, match="Prepared PPISP metadata"):
                apply_camera_batch(module, rgb, rows, metadata_tensor=layout)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("column", range(9))
def test_stale_metadata_values_are_rejected_before_launch(prepared, column):
    """Reject same-shape tables whose layout, crop, camera or frame differs from the CPU rows."""
    from nurec.models.post_processings.ppisp_batch import libppisp_batch_cc

    module = PPISP(1, 1, config=PPISPConfig(use_controller=False)).cuda().eval()
    rows = [(0, 1, 1, 0, 0, 1, 1, 0, 0)]
    stale = list(rows[0])
    stale[column] += 1
    stale_rows = [tuple(stale)]
    table = (
        PreparedCameraBatchLayout(stale_rows, device="cuda")
        if prepared
        else torch.tensor(stale_rows, dtype=torch.int64, device="cuda")
    )
    rgb = torch.zeros(1, 3, device="cuda")
    with torch.no_grad(), patch.object(libppisp_batch_cc, "forward") as launch:
        with pytest.raises(ValueError, match="Prepared PPISP metadata"):
            apply_camera_batch(module, rgb, rows, metadata_tensor=table)
        launch.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_valid_raw_metadata_tensor_preserves_ppisp_output():
    """Keep the raw-tensor API compatible after checking its actual contents."""
    module = PPISP(1, 1, config=PPISPConfig(use_controller=False)).cuda().eval()
    rows = [(0, 2, 2, 0, 0, 2, 1, 0, 0)]
    table = torch.tensor(rows, dtype=torch.int64, device="cuda")
    rgb = torch.rand(2, 3, device="cuda")
    with torch.no_grad():
        expected = apply_camera_batch(module, rgb, rows)
        actual = apply_camera_batch(module, rgb, rows, metadata_tensor=table)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
