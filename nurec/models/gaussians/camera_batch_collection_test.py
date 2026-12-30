# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU parity tests for flattened camera/Gaussian collection."""

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

from nurec.models.gaussians import collect
from nurec.models.gaussians.camera_batch_collection import (
    _apply_track_albedos,
    _assemble_camera_batch,
    _collect_camera_batch_fallback,
    _collector_for_camera_batch,
    _prepare_fourier_folds,
    _prepare_layer_for_views,
    _repeat_rows,
    _single_view_collection_assembly,
    _vehicle_light_batch_albedo,
    collect_camera_batch,
    supports_camera_batch_collection,
)
from nurec.models.gaussians.collect.collector_slang import SlangGaussianParameterCollector
from nurec.models.gaussians.gaussians_composite import GaussiansComposite
from nurec.models.gaussians.gaussians_model import BaseGaussianModel, RigidGaussianModel, SHGaussianModel
from nurec.models.gaussians.renderers_batch_prepare import _camera_batch_fourier_phases
from nurec.models.gaussians.vehicle_light import VehicleLightRigidGaussianModel


@pytest.mark.parametrize("rigid", [False, True])
@pytest.mark.parametrize("temporal", [False, True])
@torch.no_grad()
def test_batched_collection_matches_independent_timestamps_and_poses(rigid, temporal):
    """Verify batched collection matches independent timestamps and poses."""
    device = torch.device("cuda")
    torch.manual_seed(125)
    b, n, t = 3, 19, 2
    cfg_type = collect.LayerConfigRigid if rigid else collect.LayerConfigSH
    config = cfg_type(
        rotation_activation=collect.RotationActivation.NORMALIZE,
        scale_activation=collect.ScaleActivation.EXP,
        density_activation=collect.DensityActivation.SIGMOID,
        fourier_features_dim=20 if rigid else 5,
        embed_config=collect.IndividualRemapTimeInputEmbeddingConfig(
            timestamps_us_ranges=torch.tensor([[0, 1000], [-100, 1100]], device=device, dtype=torch.int64),
            remap_min=-1,
            remap_max=1,
        )
        if rigid
        else collect.HolisticRemapTimeInputEmbeddingConfig(
            timestamps_us_min=0, timestamps_us_max=1000, remap_min=-1, remap_max=1
        ),
    )
    if not temporal:
        config = replace(config, fourier_features_dim=1, embed_config=None)
    layers = collect.LayersConfig(
        layers=[config],
        extra_signal_dim=20,
        camera_extra_signal_dim=0,
        lidar_extra_signal_dim=0,
        albedo_dim=3,
        specular_dim=45,
        sh_features_dtype="fp16",
    )
    original = collect.CreateGaussianParameterCollector(layers)
    batched = _collector_for_camera_batch(SimpleNamespace(collector=original))
    values = dict(
        positions=torch.randn(n, 3, device=device),
        rotations=torch.randn(n, 4, device=device),
        scales=torch.randn(n, 3, device=device),
        densities=torch.randn(n, 1, device=device),
        extra_signal=torch.randn(n, 20, device=device),
        camera_extra_signal=torch.empty(n, 0, device=device),
        lidar_extra_signal=torch.empty(n, 0, device=device),
        features_albedo=torch.randn(n, 20 if rigid else 5, 3, device=device),
        features_specular=torch.randn(n, 45, device=device),
        embed_data=None,
    )
    if not temporal:
        values["features_albedo"] = values["features_albedo"][:, 0].contiguous()
    timestamps = [121, 555, 989]
    poses = torch.randn(b, t, 7, device=device)
    poses[..., 3:] = torch.nn.functional.normalize(poses[..., 3:], dim=-1)
    keep = torch.tensor([[True, False], [False, True], [True, True]], device=device)
    track_ids = torch.arange(n, dtype=torch.int32, device=device).remainder(t)
    if rigid and temporal:
        values["embed_data"] = collect.IndividualRemapTimeInputEmbeddingData(instance_idx=track_ids)
    reference = []
    for i in range(b):
        layer = (
            collect.LayerDataRigid(**values, poses=poses[i], keep_mask=keep[i], tracks_ids=track_ids)
            if rigid
            else collect.LayerDataSH(**values)
        )
        reference.append(original.collect(collect.LayersData([layer], timestamps[i])))
    stacked = {
        name: _repeat_rows(value, b) if isinstance(value, torch.Tensor) else value for name, value in values.items()
    }
    if rigid:
        if temporal:
            stacked["embed_data"] = collect.IndividualRemapTimeInputEmbeddingData(
                instance_idx=_repeat_rows(track_ids, b)
            )
        ids = (track_ids[None] + torch.arange(b, device=device, dtype=torch.int32)[:, None] * t).reshape(-1)
        layer = collect.LayerDataRigid(
            **stacked, poses=poses.reshape(-1, 7), keep_mask=keep.reshape(-1), tracks_ids=ids
        )
    else:
        layer = collect.LayerDataSH(**stacked)
    result = batched.collect(collect.LayersData([layer], torch.tensor(timestamps, device=device, dtype=torch.int64)))
    for field in fields(result):
        expected = torch.cat([getattr(entry, field.name) for entry in reference])
        torch.testing.assert_close(getattr(result, field.name), expected, rtol=0, atol=0)


@torch.no_grad()
def test_rigid_layer_packing_preserves_each_views_motion(monkeypatch):
    """Each Gaussian indexes its own view's track pose and visibility after packing."""
    node = RigidGaussianModel.__new__(RigidGaussianModel)
    torch.nn.Module.__init__(node)
    node.track_scales = None
    monkeypatch.setattr(RigidGaussianModel, "get_motion_source", lambda self: self)
    track_ids = torch.tensor([1, 0, 1, 1, 0], dtype=torch.int32)
    poses = torch.zeros(3, 2, 7)
    poses[..., :3] = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
    poses[..., 6] = 1
    keep = torch.tensor([[True, False], [False, True], [True, True]])
    motion = {node: (poses, keep, torch.zeros(3, 2, dtype=torch.int64))}
    raw = collect.LayerDataSH(
        positions=torch.arange(15, dtype=torch.float32).reshape(5, 3),
        rotations=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(5, 1),
        scales=torch.zeros(5, 3),
        densities=torch.ones(5, 1),
        extra_signal=torch.empty(5, 0),
        camera_extra_signal=torch.empty(5, 0),
        lidar_extra_signal=torch.empty(5, 0),
        features_albedo=torch.ones(5, 3),
        features_specular=torch.zeros(5, 45),
        embed_data=None,
    )

    layer = _prepare_layer_for_views(None, node, {"gaussian_cuboid_ids": track_ids}, raw, [object()] * 3, motion, None)

    assert isinstance(layer, collect.LayerDataRigid)
    for view in range(3):
        span = slice(view * 5, (view + 1) * 5)
        torch.testing.assert_close(layer.positions[span], raw.positions, rtol=0, atol=0)
        torch.testing.assert_close(layer.poses[layer.tracks_ids[span]], poses[view][track_ids], rtol=0, atol=0)
        assert torch.equal(layer.keep_mask[layer.tracks_ids[span]], keep[view][track_ids])


@torch.no_grad()
def test_prepared_fourier_phases_follow_views_through_regrouping(monkeypatch):
    """Preserve prepared per-view phases through fold construction and raster regrouping."""
    config = collect.HolisticRemapTimeInputEmbeddingConfig(
        timestamps_us_min=0, timestamps_us_max=1000, remap_min=-1, remap_max=1
    )
    phases = torch.tensor([0.25, 1.5, 2.75], dtype=torch.float64)
    metadata = SimpleNamespace(fourier_phases={(0, 1000, -1.0, 1.0): phases})
    raw = SimpleNamespace(positions=torch.zeros(5, 3), features_albedo=torch.zeros(5, 5, 3))
    views = [SimpleNamespace(timestamp_us=time) for time in (121, 555, 989)]
    monkeypatch.setattr(BaseGaussianModel, "get_frame_timestamp", staticmethod(lambda rd: rd.timestamp_us))

    folds = _prepare_fourier_folds(raw, views, config, metadata, 7)

    assert len(folds) == 3
    torch.testing.assert_close(torch.cat([fold["theta_tensor"] for fold in folds]), phases, rtol=0, atol=0)
    torch.testing.assert_close(_camera_batch_fourier_phases(folds, [0, 1, 2]), phases, rtol=0, atol=0)
    torch.testing.assert_close(_camera_batch_fourier_phases(folds, [2, 0]), phases[[2, 0]], rtol=0, atol=0)


def _assembly_fixture(*, batch_size=3, dynamic_rows=2, device="cpu"):
    """Build collection results and model cache state for scratch-storage reuse tests."""
    model = SimpleNamespace(config=SimpleNamespace(renderer=SimpleNamespace(cache_static_gaussians=True)))
    static = {
        "positions": torch.arange(21, dtype=torch.float32, device=device).reshape(7, 3),
        "features": torch.arange(336, dtype=torch.float16, device=device).reshape(7, 48),
        "empty": torch.empty(7, 0, device=device),
    }
    dynamic = {
        name: torch.full((batch_size, dynamic_rows, value.shape[-1]), 23, dtype=value.dtype, device=device)
        for name, value in static.items()
    }
    outputs = [{name: value[None].expand(batch_size, -1, -1) for name, value in static.items()}, dynamic]
    return model, outputs, [static, None]


@torch.no_grad()
def test_camera_batch_assembly_refreshes_dynamic_rows_without_copying_static_volume(monkeypatch):
    """Verify camera batch assembly refreshes dynamic rows without copying static volume."""
    model, layers, sources = _assembly_fixture()
    first = _assemble_camera_batch(model, layers, sources)
    expected = {name: tensor.clone() for name, tensor in first.items()}
    pointers = {name: tensor.data_ptr() for name, tensor in first.items()}
    # Update a distinct dynamic state for every camera. Static inputs stay shared.
    for tensor in layers[1].values():
        tensor.copy_(torch.arange(tensor.numel(), dtype=tensor.dtype).reshape_as(tensor))
    for name, tensor in layers[1].items():
        expected[name][:, 7:].copy_(tensor)
    monkeypatch.setattr(torch, "cat", lambda *_args, **_kwargs: pytest.fail("Repeated static-volume concatenation"))
    second = _assemble_camera_batch(model, layers, sources)
    for name, value in second.items():
        assert value.data_ptr() == pointers[name]
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("change", ["batch_size", "dynamic_rows", "static_source", "dtype", "invalidate"])
@torch.no_grad()
def test_camera_batch_assembly_rebuilds_changed_layout_and_preserves_retained_previous_views(change):
    """Verify camera batch assembly rebuilds changed layout and preserves retained previous views."""
    model, layers, sources = _assembly_fixture()
    first = _assemble_camera_batch(model, layers, sources)
    retained = {name: value.clone() for name, value in first.items()}
    if change in ("batch_size", "dynamic_rows"):
        _, layers, sources = _assembly_fixture(**{change: 4})
    elif change == "static_source":
        sources[0] = {name: value.clone().add_(7) for name, value in sources[0].items()}
        layers[0] = {name: value[None].expand(3, -1, -1) for name, value in sources[0].items()}
    elif change == "dtype":
        layers = [{name: value.double() for name, value in layer.items()} for layer in layers]
    else:
        model._camera_batch_parameter_cache = {"previous_generation": object()}
        GaussiansComposite.clear_collect_caches(model)
        assert model._camera_batch_parameter_cache == {}
    second = _assemble_camera_batch(model, layers, sources)
    for name, tensor in second.items():
        if tensor.numel():
            assert tensor.data_ptr() != first[name].data_ptr()
        torch.testing.assert_close(tensor, torch.cat([layer[name] for layer in layers], dim=1), rtol=0, atol=0)
        torch.testing.assert_close(first[name], retained[name], rtol=0, atol=0)


@pytest.mark.parametrize("disabled", [False, True])
@torch.no_grad()
def test_camera_batch_assembly_does_not_cache_without_static_layers_or_when_disabled(disabled):
    """Verify camera batch assembly does not cache without static layers or when disabled."""
    model, layers, sources = _assembly_fixture()
    if disabled:
        model.config.renderer.cache_static_gaussians = False
    else:
        sources = [None, None]
    first = _assemble_camera_batch(model, layers, sources)
    second = _assemble_camera_batch(model, layers, sources)
    assert model._camera_batch_assembly_cache is None
    assert first["positions"].data_ptr() != second["positions"].data_ptr()
    torch.testing.assert_close(first["positions"], second["positions"], rtol=0, atol=0)


@torch.no_grad()
def test_camera_batch_assembly_does_not_overwrite_a_previous_stream():
    """Verify camera batch assembly does not overwrite a previous stream."""
    model, layers, sources = _assembly_fixture(device="cuda")
    original_stream = torch.cuda.current_stream()
    first = _assemble_camera_batch(model, layers, sources)
    first_saved = first["positions"].clone()
    other_stream = torch.cuda.Stream()
    other_stream.wait_stream(original_stream)
    with torch.cuda.stream(other_stream):
        changed = [layers[0], {name: value + 10 for name, value in layers[1].items()}]
        second = _assemble_camera_batch(model, changed, sources)
        expected = torch.cat([layer["positions"] for layer in changed], dim=1)
    original_stream.wait_stream(other_stream)
    assert first["positions"].data_ptr() != second["positions"].data_ptr()
    torch.testing.assert_close(first["positions"], first_saved, rtol=0, atol=0)
    torch.testing.assert_close(second["positions"], expected, rtol=0, atol=0)


def test_camera_batch_assembly_rebuilds_when_leaving_inference_mode():
    """Verify camera batch assembly rebuilds when leaving inference mode."""
    model, layers, sources = _assembly_fixture()
    with torch.inference_mode():
        first = _assemble_camera_batch(model, layers, sources)
    with torch.no_grad():
        second = _assemble_camera_batch(model, layers, sources)
        third = _assemble_camera_batch(model, layers, sources)
    assert first["positions"].is_inference()
    assert not second["positions"].is_inference()
    assert second["positions"].data_ptr() == third["positions"].data_ptr()
    torch.testing.assert_close(first["positions"], second["positions"], rtol=0, atol=0)


@pytest.mark.parametrize("active", [["background"], ["lights"], ["background", "special"], ["special"], []])
def test_collection_eligibility_uses_active_layers_and_keeps_specialized_fallback(active):
    """Verify collection eligibility uses active layers and keeps specialized fallback."""

    class SpecializedRigid(RigidGaussianModel):
        pass

    nodes = {
        "background": SHGaussianModel.__new__(SHGaussianModel),
        "lights": VehicleLightRigidGaussianModel.__new__(VehicleLightRigidGaussianModel),
        "special": SpecializedRigid.__new__(SpecializedRigid),
    }
    model = SimpleNamespace(
        collector=SlangGaussianParameterCollector.__new__(SlangGaussianParameterCollector),
        _edit_overrides=None,
        gaussians_nodes=nodes,
        get_gaussians_node_ids=lambda: active,
    )
    assert supports_camera_batch_collection(model) == bool(set(active) & {"background", "lights"})
    model._edit_overrides = object()
    assert not supports_camera_batch_collection(model)


@torch.no_grad()
def test_vehicle_light_batch_preserves_scalar_frame_lookup_at_transitions(monkeypatch):
    """Verify vehicle light batch preserves scalar frame lookup at transitions."""
    device = torch.device("cuda")
    node = VehicleLightRigidGaussianModel.__new__(VehicleLightRigidGaussianModel)
    torch.nn.Module.__init__(node)
    node.gaussian_cuboid_ids = torch.tensor([0, 1, 0], dtype=torch.int32, device=device)
    node.cuboid_tracks = SimpleNamespace(
        tracks_timestamps_us=torch.tensor([0, 100, 200, 0, 70], dtype=torch.int64, device=device),
        tracks_packinfo=torch.tensor([[0, 3], [3, 2]], dtype=torch.int64, device=device),
    )
    node._frame_slot_cache = None
    albedo = torch.arange(27, dtype=torch.float32, device=device).reshape(3, 3, 3)
    views = [SimpleNamespace(timestamp_us=t) for t in [-100, 49, 50, 51, 100, 1000]]
    monkeypatch.setattr(BaseGaussianModel, "get_frame_timestamp", staticmethod(lambda rd: rd.timestamp_us))
    monkeypatch.setattr(
        RigidGaussianModel,
        "get_layer_data",
        lambda _node, _context, _parameters: SimpleNamespace(
            features_albedo=albedo, tracks_ids=node.gaussian_cuboid_ids, embed_data=object()
        ),
    )
    reference = []
    for view in views:
        layer = node.get_layer_data(SimpleNamespace(rendering_data=view), {})
        assert layer.embed_data is None
        reference.append(layer.features_albedo)
    actual = _vehicle_light_batch_albedo(node, views, albedo).reshape(6, 3, 3)
    torch.testing.assert_close(actual, torch.stack(reference), rtol=0, atol=0)
    # Track 0 switches across 50us; track 1 already selects its 70us source frame.
    torch.testing.assert_close(actual[1, 0], albedo[0, 0], rtol=0, atol=0)
    torch.testing.assert_close(actual[3, 0], albedo[0, 1], rtol=0, atol=0)
    torch.testing.assert_close(actual[1, 1], albedo[1, 1], rtol=0, atol=0)
    saved = actual.clone()
    _vehicle_light_batch_albedo(node, list(reversed(views)), albedo)
    torch.testing.assert_close(actual, saved, rtol=0, atol=0)
    torch.testing.assert_close(albedo, torch.arange(27, dtype=torch.float32, device=device).reshape(3, 3, 3))


@torch.no_grad()
def test_specialized_layer_fallback_snapshots_only_that_layer(monkeypatch):
    """Verify specialized layer fallback snapshots only that layer."""
    shared = {field.name: torch.zeros(2, 3) for field in fields(collect.CollectorResult)}
    calls = []

    def collect_sensor(rd, _training, nodes, *_args, **_kwargs):
        """Supply fixture layer data for independent-view collection."""
        calls.append((rd, nodes))
        for tensor in shared.values():
            tensor.fill_(rd)
        return shared, None

    model = SimpleNamespace(_collect_sensor=collect_sensor, _build_frustum_cull=lambda _rd: None)
    result = _collect_camera_batch_fallback(model, "special", [2, 7, 11])
    assert calls == [(2, ["special"]), (7, ["special"]), (11, ["special"])]
    for tensor in shared.values():
        tensor.zero_()
    for tensor in result.values():
        torch.testing.assert_close(tensor, torch.tensor([2, 7, 11])[:, None, None].expand(3, 2, 3).float())


@torch.no_grad()
def test_mixed_collection_matches_scalar_layers_and_reuses_static_assembly(monkeypatch):
    """Verify mixed collection matches scalar layers and reuses static assembly."""

    class SpecializedSH(SHGaussianModel):
        pass

    device = torch.device("cuda")
    config = collect.LayerConfigSH(
        rotation_activation=collect.RotationActivation.NORMALIZE,
        scale_activation=collect.ScaleActivation.EXP,
        density_activation=collect.DensityActivation.SIGMOID,
        fourier_features_dim=1,
        embed_config=None,
    )
    collector = collect.CreateGaussianParameterCollector(
        collect.LayersConfig(
            layers=[config, config],
            extra_signal_dim=20,
            camera_extra_signal_dim=0,
            lidar_extra_signal_dim=0,
            albedo_dim=3,
            specular_dim=45,
            sh_features_dtype="fp16",
        )
    )
    torch.manual_seed(953)

    def parameters(rows):
        """Expose deterministic layer parameters for collection comparisons."""
        return dict(
            positions=torch.randn(rows, 3, device=device),
            rotations=torch.randn(rows, 4, device=device),
            scales=torch.randn(rows, 3, device=device),
            densities=torch.randn(rows, 1, device=device),
            features_albedo=torch.randn(rows, 3, device=device),
            features_specular=torch.randn(rows, 45, device=device),
            extra_signal=torch.randn(rows, 20, device=device),
            camera_extra_signal=torch.empty(rows, 0, device=device),
            lidar_extra_signal=torch.empty(rows, 0, device=device),
            embed_data=None,
        )

    static = parameters(7)
    dynamic = parameters(2)
    background = SHGaussianModel.__new__(SHGaussianModel)
    torch.nn.Module.__init__(background)
    special = SpecializedSH.__new__(SpecializedSH)
    torch.nn.Module.__init__(special)
    monkeypatch.setattr(SHGaussianModel, "get_parameters", lambda _node: static)
    monkeypatch.setattr(SHGaussianModel, "get_layer_data", lambda _node, _ctx, values: collect.LayerDataSH(**values))
    monkeypatch.setattr(BaseGaussianModel, "get_frame_timestamp", staticmethod(lambda rd: rd.timestamp_us))
    calls = []

    def collect_sensor(rd, _training, ids, *_args, **_kwargs):
        """Supply fixture layer data for independent-view collection."""
        assert ids == ["special"]
        calls.append(rd.timestamp_us)
        values = dict(dynamic, positions=dynamic["positions"] + rd.timestamp_us)
        result = collector.collect(
            collect.LayersData([collect.LayerDataSH(**values)], rd.timestamp_us), layer_indices=[1]
        )
        return {field.name: getattr(result, field.name) for field in fields(result)}, None

    model = SimpleNamespace(
        config=SimpleNamespace(renderer=SimpleNamespace(cache_static_gaussians=True)),
        collector=collector,
        gaussians_nodes={"background": background, "special": special},
        get_gaussians_node_ids=lambda: ["background", "special"],
        _edit_overrides=None,
        _sensor_render_honors_fold=lambda _camera: False,
        _collect_sensor=collect_sensor,
        _build_frustum_cull=lambda _rd: None,
        _camera_renderer=SimpleNamespace(),
    )
    for times in [[1, 2, 4], [3, 5, 8]]:
        views = [SimpleNamespace(rays=torch.empty(1, device=device), timestamp_us=t) for t in times]
        actual, folds = collect_camera_batch(model, views)
        assert folds == [None] * 3
        for index, time in enumerate(times):
            values = dict(dynamic, positions=dynamic["positions"] + time)
            reference = collector.collect(
                collect.LayersData(
                    [
                        collect.LayerDataSH(**static),
                        collect.LayerDataSH(**values),
                    ],
                    time,
                )
            )
            for field in fields(reference):
                torch.testing.assert_close(actual[index][field.name], getattr(reference, field.name), rtol=0, atol=0)
        pointer = actual[0]["positions"].data_ptr()
        if times[0] == 1:
            first_pointer = pointer
        else:
            assert pointer == first_pointer
    assert calls == [1, 2, 4, 3, 5, 8]


@torch.no_grad()
def test_camera_batch_assembly_reuses_alternating_full_tail_layouts_and_updates_dynamic_rows(monkeypatch):
    """Verify camera batch assembly reuses alternating full tail layouts and updates dynamic rows."""
    model, full, sources = _assembly_fixture(batch_size=4)
    tail = [
        {name: tensor[:2] for name, tensor in full[0].items()},
        {name: tensor[:2].clone() for name, tensor in full[1].items()},
    ]
    first_full = _assemble_camera_batch(model, full, sources)
    first_tail = _assemble_camera_batch(model, tail, sources)
    monkeypatch.setattr(torch, "cat", lambda *_args, **_kwargs: pytest.fail("Full/tail layout was discarded"))
    for step in range(3):
        for layers, first in ((full, first_full), (tail, first_tail)):
            for tensor in layers[1].values():
                tensor.fill_(step + 50)
            result = _assemble_camera_batch(model, layers, sources)
            for name, value in result.items():
                assert value.data_ptr() == first[name].data_ptr()
                torch.testing.assert_close(value[:, :7], layers[0][name], rtol=0, atol=0)
                torch.testing.assert_close(value[:, 7:], layers[1][name], rtol=0, atol=0)
    assert len(model._camera_batch_assembly_cache) == 2


@torch.no_grad()
def test_camera_batch_assembly_evicts_least_recent_layout():
    """Verify camera batch assembly evicts least recent layout."""
    model, layers, sources = _assembly_fixture(batch_size=6)

    def render(count):
        """Exercise collection using the requested layout to test cache eviction."""
        return _assemble_camera_batch(
            model, [{name: tensor[:count] for name, tensor in layer.items()} for layer in layers], sources
        )

    four = render(4)
    two = render(2)
    assert render(4)["positions"].data_ptr() == four["positions"].data_ptr()
    render(6)
    assert len(model._camera_batch_assembly_cache) == 2
    assert render(2)["positions"].data_ptr() != two["positions"].data_ptr()


@pytest.mark.parametrize("batch_size", [1, 2])
def test_track_albedo_preserves_empty_layer(batch_size):
    """Retain empty SH storage when an initialized tracked layer has no Gaussian rows."""
    node = RigidGaussianModel.__new__(RigidGaussianModel)
    torch.nn.Module.__init__(node)
    node.track_albedos = torch.eye(3, 4).unsqueeze(0)
    features = torch.empty(0, 48, dtype=torch.float16)
    result = SimpleNamespace(features=features)
    _apply_track_albedos(node, result, torch.empty(0, dtype=torch.int64), batch_size, 0)
    assert result.features is features
    assert result.features.shape == (0, 48)


@torch.no_grad()
def test_single_view_collect_destination_borrows_final_buffers_and_rejects_changed_rows():
    """Keep static scene rows intact while collection writes into reusable dynamic slices."""
    model, outputs, sources = _assembly_fixture(batch_size=1)
    widths = {
        "positions": 3,
        "rotations": 4,
        "scales": 3,
        "densities": 1,
        "extra_signal": 20,
        "camera_extra_signal": 0,
        "lidar_extra_signal": 0,
        "features": 48,
    }
    outputs = [
        {name: torch.full((1, count, width), float(i + 1)) for name, width in widths.items()}
        for i, count in enumerate((7, 2))
    ]
    tensors = _assemble_camera_batch(model, outputs, sources)
    nodes = {}
    for name, count in (("static", 7), ("dynamic", 2)):
        node = SHGaussianModel.__new__(SHGaussianModel)
        torch.nn.Module.__init__(node)
        node.positions = torch.nn.Parameter(torch.empty(count, 3))
        nodes[name] = node
    model.gaussians_nodes = nodes
    model._camera_batch_assembly_node_ids = tuple(nodes)
    collector = SimpleNamespace(layers_config=SimpleNamespace(sh_features_dtype="fp32"))
    destinations = _single_view_collection_assembly(model, list(nodes), {"static": sources[0]}, collector)
    assert destinations is not None
    assert destinations.layer_results[1].positions.data_ptr() == tensors["positions"][0, 7:].data_ptr()
    destinations.layer_results[1].positions.fill_(17)
    torch.testing.assert_close(tensors["positions"][0, :7], torch.ones(7, 3))
    torch.testing.assert_close(tensors["positions"][0, 7:], torch.full((2, 3), 17.0))
    assert _single_view_collection_assembly(model, list(reversed(nodes)), {"static": sources[0]}, collector) is None
    assert _single_view_collection_assembly(model, list(nodes), {"static": object()}, collector) is None
    nodes["dynamic"].positions = torch.nn.Parameter(torch.empty(3, 3))
    assert _single_view_collection_assembly(model, list(nodes), {"static": sources[0]}, collector) is None


@pytest.mark.parametrize("simuli", [False, True])
@pytest.mark.parametrize("batch_size", [1, 3])
@torch.no_grad()
def test_single_view_direct_collection_matches_scalar_across_timestamps(monkeypatch, simuli, batch_size):
    """Reused final buffers retain static rows and receive exact current-frame Fourier results."""
    device = torch.device("cuda")
    torch.manual_seed(1248)
    config = collect.LayerConfigSH(
        rotation_activation=collect.RotationActivation.NORMALIZE,
        scale_activation=collect.ScaleActivation.EXP,
        density_activation=collect.DensityActivation.SIGMOID,
        fourier_features_dim=1,
        embed_config=None,
    )
    temporal = replace(
        config,
        fourier_features_dim=5,
        embed_config=collect.HolisticRemapTimeInputEmbeddingConfig(
            timestamps_us_min=0, timestamps_us_max=1000, remap_min=-1, remap_max=1
        ),
    )
    collector = collect.CreateGaussianParameterCollector(
        collect.LayersConfig(
            layers=[config, temporal, config] if simuli else [config, temporal],
            extra_signal_dim=20,
            camera_extra_signal_dim=0,
            lidar_extra_signal_dim=0,
            albedo_dim=3,
            specular_dim=45,
            sh_features_dtype="fp16",
        )
    )
    nodes = {}
    values_by_node = {}
    for name, count, bands in (("static", 7, 1), ("dynamic", 19, 5)):
        node = SHGaussianModel.__new__(SHGaussianModel)
        torch.nn.Module.__init__(node)
        node.positions = torch.nn.Parameter(torch.randn(count, 3, device=device))
        nodes[name] = node
        values_by_node[node] = dict(
            positions=node.positions,
            rotations=torch.randn(count, 4, device=device),
            scales=torch.randn(count, 3, device=device),
            densities=torch.randn(count, 1, device=device),
            extra_signal=torch.randn(count, 20, device=device),
            camera_extra_signal=torch.empty(count, 0, device=device),
            lidar_extra_signal=torch.empty(count, 0, device=device),
            features_albedo=torch.randn((count, 3) if bands == 1 else (count, bands, 3), device=device),
            features_specular=torch.randn(count, 45, device=device),
            embed_data=None,
        )
    if simuli:
        # The LiDAR-only layer has real parameters and a valid collector handler;
        # accidentally rendering it changes both row count and camera appearance.
        nodes["depth"] = nodes["static"]
    monkeypatch.setattr(SHGaussianModel, "get_parameters", lambda node: values_by_node[node])
    monkeypatch.setattr(
        SHGaussianModel, "get_layer_data", lambda _node, _context, values: collect.LayerDataSH(**values)
    )
    monkeypatch.setattr(BaseGaussianModel, "get_frame_timestamp", staticmethod(lambda rd: rd.timestamp_us))
    model = SimpleNamespace(
        config=SimpleNamespace(renderer=SimpleNamespace(cache_static_gaussians=True)),
        collector=collector,
        gaussians_nodes=nodes,
        get_gaussians_node_ids=lambda: list(nodes),
        _sensor_render_honors_fold=lambda _camera: False,
        _camera_renderer=SimpleNamespace(),
    )
    model.config.lidar_layers = ["depth"] if simuli else None
    batched = _collector_for_camera_batch(model)
    original_collect = batched.collect
    destinations = []

    def observe_destination(*args, **kwargs):
        """Record whether the dynamic collection writes into caller-owned storage."""
        destinations.append(kwargs.get("out"))
        return original_collect(*args, **kwargs)

    monkeypatch.setattr(batched, "collect", observe_destination)
    for time in (121, 555, 989):
        actual, folds = collect_camera_batch(
            model, [SimpleNamespace(rays=torch.empty(1, device=device), timestamp_us=time)] * batch_size
        )
        expected = collector.collect(
            collect.LayersData(
                [collect.LayerDataSH(**values_by_node[nodes[name]]) for name in ("static", "dynamic")], time
            ),
            layer_indices=[0, 1],
        )
        for view in actual:
            for field in fields(expected):
                torch.testing.assert_close(view[field.name], getattr(expected, field.name), rtol=0, atol=0)
    assert destinations[0] is None
    if batch_size == 1:
        assert destinations[1] is not None and destinations[2] is destinations[1]


@pytest.mark.parametrize("batch_size", [1, 6])
@torch.no_grad()
def test_track_albedo_edits_preserve_collection_storage(batch_size):
    """Affine RGB edits update band zero exactly while retaining the final scene buffer."""
    node = RigidGaussianModel.__new__(RigidGaussianModel)
    torch.nn.Module.__init__(node)
    node.track_albedos = torch.tensor([[[1.2, 0.1, 0.0, 0.3], [0.0, 0.7, 0.2, -0.1], [0.1, 0.0, 1.1, 0.2]]])
    features = torch.arange(batch_size * 2 * 48, dtype=torch.float16).reshape(batch_size * 2, 48) / 100
    result = SimpleNamespace(features=features)
    original = features.clone().reshape(batch_size, 2, 48)
    albedo = original[..., :3].float()
    expected_rgb = (
        (node.track_albedos[None] @ torch.cat([albedo, torch.ones_like(albedo[..., :1])], -1).unsqueeze(-1))
        .squeeze(-1)
        .half()
    )
    _apply_track_albedos(node, result, torch.zeros(2, dtype=torch.long), batch_size, 2)
    assert result.features.data_ptr() == features.data_ptr()
    torch.testing.assert_close(features.reshape(batch_size, 2, 48)[..., :3], expected_rgb, rtol=0, atol=0)
    torch.testing.assert_close(features.reshape(batch_size, 2, 48)[..., 3:], original[..., 3:], rtol=0, atol=0)
