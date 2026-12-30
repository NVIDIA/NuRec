# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MultiscaleDeformableAttnPlugin_TRT override: same output bits as TensorRT's built-in kernel; loader fallbacks."""

import ctypes
import sys
import types

from dataclasses import dataclass

import pytest
import torch

from torch.profiler import ProfilerActivity, profile

import apps.av.aux_gen.mask2former.trt_plugins as trt_plugins


NAMES = ["value", "spatial_shapes", "level_start_index", "sampling_locations", "attention_weights"]
# Compute capabilities on which the plugin runs its own kernel; keep in sync with fastArch() in msda_plugin.cpp.
FAST_CCS = {(8, 6), (8, 9), (9, 0), (10, 0)}
FAST_KERNEL = "msdaIm2colFp16Kernel"
BUILTIN_KERNEL = "ms_deformable_im2col_gpu_kernel"
SKIP_LOC = 2.0  # normalized location outside every level: the sample is skipped


@dataclass
class Case:
    name: str
    inputs: dict[str, torch.Tensor]
    fast: bool  # the specialized kernel applies (8 heads x 32 channels, 3 levels, 4 points)


def make_case(
    name: str,
    levels: tuple[tuple[int, int], ...],
    batch: int = 1,
    queries: int | None = None,
    heads: int = 8,
    channels: int = 32,
    points: int = 4,
    snap: bool = False,
) -> Case:
    """Random inputs; queries=None is the encoder (one query per pixel). snap puts a third of the samples on edges."""
    g = torch.Generator().manual_seed(len(name) * 1000 + batch * 100 + sum(h * w for h, w in levels))
    spatial = sum(h * w for h, w in levels)
    q = spatial if queries is None else queries
    shapes = torch.tensor(levels, dtype=torch.int32)
    starts = torch.cat([torch.zeros(1, dtype=torch.int64), (shapes[:, 0] * shapes[:, 1]).cumsum(0)[:-1]]).int()
    loc = torch.rand(batch, q, heads, len(levels), points, 2, generator=g) * 1.1 - 0.05
    if snap:
        # Pixel coordinates (loc * size - 0.5) next to and on the edges: -0.75, -0.25, 0, size - 1, size - 0.75.
        size = shapes.flip(1).float()[None, None, None, :, None, :]  # (W, H) per level
        offsets = torch.tensor([-0.75, -0.25, 0.0, -1.0, -0.75])[torch.randint(0, 5, loc.shape, generator=g)]
        coord = torch.where(torch.arange(5)[torch.randint(0, 5, loc.shape, generator=g)] < 3, offsets, size + offsets)
        loc = torch.where(torch.rand(loc.shape, generator=g) < 1 / 3, (coord + 0.5) / size, loc)
    weights = torch.rand(batch, q, heads, len(levels), points, generator=g)
    weights /= weights.sum((-2, -1), keepdim=True)
    inputs = {
        "value": torch.randn(batch, spatial, heads, channels, generator=g),
        "spatial_shapes": shapes,
        "level_start_index": starts,
        "sampling_locations": loc,
        "attention_weights": weights,
    }
    fast = (heads, channels, len(levels), points) == (8, 32, 3, 4)
    return Case(name, {n: (t if t.dtype == torch.int32 else t.half()).cuda() for n, t in inputs.items()}, fast)


def edge_case(name: str, value_fn, loc_fn, att: float = 0.25) -> Case:
    """Levels (4, 6), (2, 3), (1, 2); one query; every sample skipped except level 0 point 0 of every head."""
    levels = ((4, 6), (2, 3), (1, 2))
    case = make_case(name, levels, queries=1)
    value = torch.ones_like(case.inputs["value"])
    value_fn(value[:, :24].view(1, 4, 6, 8, 32))  # level 0 as [B, H, W, heads, channels]
    loc = torch.full_like(case.inputs["sampling_locations"], SKIP_LOC)
    loc[:, :, :, 0, 0] = torch.tensor(loc_fn(), dtype=loc.dtype)
    case.inputs.update(
        value=value, sampling_locations=loc, attention_weights=torch.full_like(case.inputs["attention_weights"], att)
    )
    return case


def cases() -> list[Case]:
    encoder = ((24, 40), (12, 20), (6, 10))
    return [
        make_case("encoder", encoder),  # 1260 queries: a partial last pass
        make_case("encoder_b2", encoder, batch=2),
        make_case("decoder_q300", encoder, queries=300),
        make_case("decoder_q37_b2", encoder, batch=2, queries=37),
        make_case("singleton_dims", ((1, 1), (1, 9), (3, 1)), snap=True),
        make_case("width_2049", ((2, 2049), (1, 1025), (1, 513)), snap=True),
        make_case("edges", encoder, snap=True),
        # A sample of -2^-24 times attention 0.25 underflows to -0; the skipped samples after it must keep -0.
        edge_case("negative_zero", lambda v: v[:, 1, 1].fill_(-(2**-24)), lambda: (1.5 / 6, 1.5 / 4)),
        # Non-finite values next to edge samples are taps outside the level, so they must not be read.
        edge_case("inf_left_of_right_edge", lambda v: v[:, :, 4].fill_(float("inf")), lambda: (5.75 / 6, 1.5 / 4)),
        edge_case("inf_right_of_left_edge", lambda v: v[:, :, 1].fill_(float("inf")), lambda: (0.25 / 6, 1.5 / 4)),
        edge_case("inf_below_top_edge", lambda v: v[:, 1].fill_(float("inf")), lambda: (2.5 / 6, 0.25 / 4)),
        # Skipped samples with a NaN attention weight and a NaN at the pixel their coordinate clamps to.
        edge_case(
            "nan_skipped", lambda v: v[:, 0, 0].fill_(float("nan")), lambda: (SKIP_LOC, SKIP_LOC), att=float("nan")
        ),
        make_case("fallback_4x64", ((12, 20), (6, 10), (3, 5)), heads=4, channels=64),
    ]


def build(inputs: dict[str, torch.Tensor]) -> bytes:
    import tensorrt as trt  # type: ignore

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    dtype = {torch.int32: trt.int32, torch.float16: trt.float16}
    tensors = [net.add_input(n, dtype[inputs[n].dtype], tuple(inputs[n].shape)) for n in NAMES]
    creator = trt.get_plugin_registry().get_creator("MultiscaleDeformableAttnPlugin_TRT", "1", "")
    out = net.add_plugin_v2(tensors, creator.create_plugin("msda", trt.PluginFieldCollection([]))).get_output(0)
    out.name = "output"
    net.mark_output(out)
    return bytes(builder.build_serialized_network(net, builder.create_builder_config()))


def run(serialized: bytes, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, set[str]]:
    """Output (NaN-initialized buffer) and the names of the CUDA kernels launched."""
    import tensorrt as trt  # type: ignore

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()
    out = torch.full(tuple(context.get_tensor_shape("output")), float("nan"), dtype=torch.half, device="cuda")
    for name in NAMES:
        context.set_tensor_address(name, inputs[name].data_ptr())
    context.set_tensor_address("output", out.data_ptr())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())  # inputs and the NaN fill are written on the current stream
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
    return out, {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_override_matches_builtin() -> None:
    import tensorrt as trt  # type: ignore

    trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), "")
    all_cases = cases()
    builtin = []
    for case in all_cases:
        serialized = build(case.inputs)
        expected, kernels = run(serialized, case.inputs)
        assert any(BUILTIN_KERNEL in k for k in kernels), case.name
        builtin.append((serialized, expected))
    assert trt_plugins.register_mask2former_plugins()
    assert trt_plugins.register_mask2former_plugins()
    fast_arch = torch.cuda.get_device_capability() in FAST_CCS
    for case, (serialized, expected) in zip(all_cases, builtin):
        actual, kernels = run(serialized, case.inputs)
        uses_fast = case.fast and fast_arch
        assert any(FAST_KERNEL in k for k in kernels) == uses_fast, (case.name, kernels)
        assert any(BUILTIN_KERNEL in k for k in kernels) != uses_fast, (case.name, kernels)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), case.name
        assert torch.equal(actual.view(torch.int16), run(serialized, case.inputs)[0].view(torch.int16)), case.name
        assert not actual.isnan().any(), case.name
        if case.name == "negative_zero":
            assert bool((actual.view(torch.int16) == -0x8000).all()), "-0 must survive skipped samples"


@pytest.mark.parametrize("failure", ["load", "symbol", "override"])
def test_loader_falls_back_once(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    calls = {"cdll": 0, "init": 0}
    stub = types.ModuleType("tensorrt")
    stub.Logger = type("Logger", (), {"WARNING": 0, "__init__": lambda self, *a: None})  # type: ignore[attr-defined]
    stub.init_libnvinfer_plugins = lambda *a: calls.__setitem__("init", calls["init"] + 1)  # type: ignore[attr-defined]

    def cdll(path: str):
        calls["cdll"] += 1
        if failure == "load":
            raise OSError(f"cannot load {path}")
        if failure == "symbol":
            return types.SimpleNamespace()
        return types.SimpleNamespace(msda_plugin_override=lambda: 0)

    monkeypatch.setitem(sys.modules, "tensorrt", stub)
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    monkeypatch.setattr(trt_plugins, "_registered", False)
    monkeypatch.setattr(trt_plugins, "_installed", False)
    monkeypatch.setattr(trt_plugins, "_msda", None)
    monkeypatch.setattr(trt_plugins, "_logger", None)
    assert trt_plugins.register_mask2former_plugins() is False
    assert trt_plugins.register_mask2former_plugins() is False
    assert calls == {"cdll": 1, "init": 1}
