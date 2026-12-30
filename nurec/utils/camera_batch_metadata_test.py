# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from nurec.utils.camera_batch_metadata import (
    CameraBatchFrameSpec,
    CameraBatchParameterCache,
    PreparedCameraBatchLayout,
    get_camera_batch_metadata,
    prepare_camera_batch_metadata,
)


def _specs():
    """Create ordered camera/frame metadata specifications for these test cases."""
    return [
        [CameraBatchFrameSpec(13, 9, 100, 201, 2, 10), CameraBatchFrameSpec(11, 7, 450, 970, 1, -1)],
        [CameraBatchFrameSpec(13, 9, 1100, 1201, 2, 11), CameraBatchFrameSpec(11, 7, 1450, 1970, 1, -1)],
    ]


def _rendering(metadata):
    """Wrap metadata and rays in the rendering-data structure consumed by the tested helper."""
    return [
        SimpleNamespace(
            rays=torch.empty(1, height, width, 6, device=metadata.frame_timestamps_us.device),
            timestamps_startend_us_cpu=torch.tensor([window], dtype=torch.int64),
            camera_batch_metadata=metadata,
            camera_batch_index=index,
        )
        for index, ((width, height), window) in enumerate(zip(metadata.resolutions, metadata.frame_windows_cpu))
    ]


def test_selected_metadata_preserves_scalar_formulas_and_shared_storage():
    """Verify selected metadata preserves scalar formulas and shared storage."""
    config = (0, 2000, -1.0, 1.0)
    groups = prepare_camera_batch_metadata(
        _specs(), device=torch.device("cpu"), motion_ray_strides=(1, 7), fourier_time_configs=(config,)
    )
    assert groups[0].frame_timestamps_us.tolist() == [150, 710]
    assert groups[1].frame_timestamps_us.tolist() == [1150, 1710]
    assert (
        groups[0].frame_timestamps_us.untyped_storage()._cdata == groups[1].frame_timestamps_us.untyped_storage()._cdata
    )
    for metadata, specs in zip(groups, _specs()):
        for index, spec in enumerate(specs):
            midpoint = (spec.start_us + spec.end_us) // 2
            assert metadata.fourier_phases[config][index].item() == 2.0 * math.pi * (midpoint / 2000 * 2.0 - 1.0)
        assert metadata.motion_tables[7][1].tolist() == [
            117,
            11,
            7,
            2,
            4,
            specs[1].start_us,
            specs[1].end_us,
            (specs[1].start_us + specs[1].end_us) // 2,
            520,
            1,
            1,
        ]
        assert tuple(metadata.postprocessing_layout[1].tolist()) == metadata.postprocessing_layout_rows[1]
        assert get_camera_batch_metadata(_rendering(metadata)) is metadata


@pytest.mark.parametrize("change", ["order", "partial", "index", "timestamp", "resolution", "payload"])
def test_metadata_getter_rejects_mismatched_views(change):
    """Verify metadata getter rejects mismatched views."""
    metadata = prepare_camera_batch_metadata(_specs(), device="cpu")[0]
    rendering = _rendering(metadata)
    if change == "order":
        rendering.reverse()
    elif change == "partial":
        rendering.pop()
    elif change == "index":
        rendering[1].camera_batch_index = 0
    elif change == "timestamp":
        rendering[1].timestamps_startend_us_cpu.add_(1)
    elif change == "resolution":
        rendering[1].rays = torch.empty(1, 8, 11, 6)
    else:
        rendering[1].camera_batch_metadata = None
    assert get_camera_batch_metadata(rendering) is None


@torch.no_grad()
def test_parameter_cache_tracks_source_mutation_layout_and_mode():
    """Verify parameter cache tracks source mutation layout and mode."""
    cache = CameraBatchParameterCache()
    source = torch.arange(8).reshape(4, 2)
    first = cache.repeat_rows("raw", source, 3)
    assert cache.repeat_rows("raw", source.view_as(source), 3) is first
    source.add_(1)
    changed = cache.repeat_rows("raw", source, 3)
    assert changed is not first
    torch.testing.assert_close(changed, source.repeat(3, 1), rtol=0, atol=0)
    smaller = cache.repeat_rows("raw", source, 2)
    assert smaller.shape == (8, 2)
    with torch.inference_mode():
        inference = cache.repeat_rows("raw", source, 2)
    assert inference.is_inference()
    assert not cache.repeat_rows("raw", source, 2).is_inference()


@torch.no_grad()
def test_parameter_cache_offsets_ids_and_replaces_storage_safely():
    """Verify parameter cache offsets ids and replaces storage safely."""
    cache = CameraBatchParameterCache()
    ids = torch.tensor([0, 2, 1], dtype=torch.int64)
    first = cache.track_ids("tracks", ids, 2, 3)
    assert first.tolist() == [0, 2, 1, 3, 5, 4]
    assert cache.track_ids("tracks", ids, 2, 3) is first
    changed = cache.track_ids("tracks", ids.clone(), 2, 3)
    assert changed is not first
    torch.testing.assert_close(changed, first, rtol=0, atol=0)
    typed = cache.repeat_rows("deform", changed, 1, dtype=torch.int32)
    assert typed.dtype == torch.int32
    assert cache.repeat_rows("deform", changed, 1, dtype=torch.int32) is typed


def test_parameter_cache_rejects_autograd():
    """Verify parameter cache rejects autograd."""
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        CameraBatchParameterCache().repeat_rows("raw", torch.ones(2), 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@torch.no_grad()
def test_prepared_metadata_cross_stream_readiness_and_parameter_cache_reallocation():
    """Verify prepared metadata cross stream readiness and parameter cache reallocation."""
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        metadata = prepare_camera_batch_metadata(_specs(), device=torch.device("cuda"), motion_ray_strides=(7,))[0]
    with torch.cuda.stream(consumer):
        rendering = _rendering(metadata)
        assert get_camera_batch_metadata(rendering) is metadata
        observed = metadata.frame_timestamps_us.clone()
        cache = CameraBatchParameterCache()
        source = torch.arange(12, device="cuda").reshape(4, 3)
        first = cache.repeat_rows("raw", source, 2)
    producer.wait_stream(consumer)
    with torch.cuda.stream(producer):
        second = cache.repeat_rows("raw", source, 2)
    torch.cuda.current_stream().wait_stream(producer)
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert observed.tolist() == [150, 710]


@pytest.mark.parametrize("operation", ["repeat", "tracks"])
@torch.no_grad()
def test_parameter_cache_reuses_full_tail_layouts_with_bounded_storage(operation):
    """Verify parameter cache reuses full tail layouts with bounded storage."""
    cache = CameraBatchParameterCache()
    source = torch.tensor([0, 2, 1])

    def get(count):
        """Request a repeated-parameter layout and expose it to cache reuse assertions."""
        if operation == "repeat":
            return cache.repeat_rows("parameter", source, count)
        return cache.track_ids("parameter", source, count, 3)

    four = get(4)
    two = get(2)
    assert get(4) is four
    assert get(2) is two
    assert get(4) is four
    get(6)
    assert len(cache._entries["parameter"]) == 2
    assert get(2) is not two
    source.add_(1)
    changed = get(4)
    expected = source.repeat(4) if operation == "repeat" else (source[None] + torch.arange(4)[:, None] * 3).reshape(-1)
    torch.testing.assert_close(changed, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@pytest.mark.parametrize("global_shutters", [(False, False), (True, False), (True, True)])
def test_cached_layout_preserves_metadata_and_retained_frame_storage(device, global_shutters):
    """Reuse only fixed layout/margins; changing windows, IDs and phases match scalar formulas exactly."""
    from collections import OrderedDict

    from nurec.utils.camera_batch_metadata import prepare_cached_camera_batch_metadata

    layouts = OrderedDict()
    config = dict(motion_ray_strides=(1, 7), fourier_time_configs=((0, 2000, -1.0, 1.0),))
    previous = None
    previous_values = None
    for specs in _specs():
        specs = [replace(spec, global_shutter=global_shutter) for spec, global_shutter in zip(specs, global_shutters)]
        actual = prepare_cached_camera_batch_metadata(specs, layouts, device=device, **config)
        reference = prepare_camera_batch_metadata([specs], device=device, **config)[0]
        assert actual.motion_global_shutters == reference.motion_global_shutters == global_shutters
        assert actual.frame_windows_cpu == reference.frame_windows_cpu
        assert actual.postprocessing_layout_rows == reference.postprocessing_layout_rows
        for field in ["frame_timestamps_us", "motion_margins", "postprocessing_layout"]:
            assert torch.equal(getattr(actual, field), getattr(reference, field))
        for field in ["motion_tables", "fourier_phases"]:
            for key, value in getattr(reference, field).items():
                assert torch.equal(getattr(actual, field)[key], value)
        assert get_camera_batch_metadata(_rendering(actual)) is actual
        if previous is not None:
            assert actual.motion_margins.data_ptr() == previous.motion_margins.data_ptr()
            assert actual.frame_timestamps_us.data_ptr() != previous.frame_timestamps_us.data_ptr()
            assert torch.equal(previous.frame_timestamps_us, previous_values)
        previous, previous_values = actual, actual.frame_timestamps_us.clone()
    assert len(layouts) == 1


def test_cached_layout_rejects_invalid_frame_windows_and_separates_camera_order():
    """Current invalid timestamps fail; reordered camera metadata uses a distinct fixed layout."""
    from collections import OrderedDict

    from nurec.utils.camera_batch_metadata import prepare_cached_camera_batch_metadata

    layouts = OrderedDict()
    specs = _specs()[0]
    prepare_cached_camera_batch_metadata(specs, layouts, device="cpu")
    prepare_cached_camera_batch_metadata(specs[::-1], layouts, device="cpu")
    assert len(layouts) == 2
    invalid = [CameraBatchFrameSpec(13, 9, 202, 201, 2, 10), specs[1]]
    with pytest.raises(ValueError, match="ordered shutter"):
        prepare_cached_camera_batch_metadata(invalid, layouts, device="cpu")


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_prepared_layout_reuses_packet_without_readback_and_detects_alias_mutation(cached, inference, device):
    """Tie packet rows to storage without transfers and reject shared-view mutation in either mode."""
    from collections import OrderedDict

    from nurec.utils.camera_batch_metadata import prepare_cached_camera_batch_metadata

    with torch.inference_mode(inference):
        if cached:
            metadata = prepare_cached_camera_batch_metadata(_specs()[0], OrderedDict(), device=device)
        else:
            metadata = prepare_camera_batch_metadata(_specs(), device=device)[0]
        prepared = metadata.prepared_postprocessing_layout
        assert prepared is not None
        rows = metadata.postprocessing_layout_rows
        with (
            patch("torch.tensor", side_effect=AssertionError("Prepared layout must not allocate another upload")),
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Prepared layout must not read GPU data")),
            patch.object(
                torch.Tensor, "tolist", side_effect=AssertionError("Prepared layout must not inspect tensor values")
            ),
        ):
            assert prepared.tensor_for(rows, metadata.postprocessing_layout.device) is metadata.postprocessing_layout
        metadata.postprocessing_layout.view(-1)[0] += 1
        with pytest.raises(ValueError, match="Prepared PPISP metadata"):
            prepared.tensor_for(rows, metadata.postprocessing_layout.device)


def test_prepared_layout_freezes_host_rows_and_rejects_stale_frame_identity():
    """Keep the original CPU snapshot when a caller mutates a same-shaped row list."""
    rows = [[0, 1, 1, 0, 0, 1, 1, 0, 0]]
    prepared = PreparedCameraBatchLayout(rows, device="cpu")
    original = tuple(map(tuple, rows))
    rows[0][8] = -1
    with pytest.raises(ValueError, match="Prepared PPISP metadata"):
        prepared.tensor_for(rows, "cpu")
    assert prepared.tensor_for(original, "cpu").tolist() == [list(original[0])]


def test_global_shutter_motion_metadata_keeps_frame_midpoints_and_separates_cache_layouts():
    """Only motion queries use frame start; changing shutter policy cannot reuse the old template."""
    from collections import OrderedDict

    from nurec.utils.camera_batch_metadata import prepare_cached_camera_batch_metadata

    layouts = OrderedDict()
    specs = _specs()[0]
    config = (0, 2000, -1.0, 1.0)
    options = dict(device="cpu", motion_ray_strides=(7,), fourier_time_configs=(config,))
    rolling = prepare_cached_camera_batch_metadata(specs, layouts, **options)
    specs = [replace(specs[0], global_shutter=True), specs[1]]
    global_camera = prepare_cached_camera_batch_metadata(specs, layouts, **options)
    uploaded = prepare_camera_batch_metadata([specs], **options)[0]
    assert len(layouts) == 2
    assert rolling.motion_tables[7][:, 7].tolist() == [150, 710]
    assert global_camera.motion_tables[7][:, 7].tolist() == [100, 710]
    assert global_camera.motion_tables[7][:, 10].tolist() == [0, 1]
    assert global_camera.motion_global_shutters == (True, False)
    torch.testing.assert_close(global_camera.motion_tables[7], uploaded.motion_tables[7], rtol=0, atol=0)
    torch.testing.assert_close(global_camera.frame_timestamps_us, rolling.frame_timestamps_us, rtol=0, atol=0)
    torch.testing.assert_close(global_camera.fourier_phases[config], rolling.fourier_phases[config], rtol=0, atol=0)
