# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M2fHeadTail TensorRT plugin: matches the fp64 head tail and its output bits are fixed."""

import hashlib

from pathlib import Path

import numpy as np
import pytest
import tensorrt as trt  # type: ignore
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

TOL = 2e-3
# SHA-256 of the input bits of inputs(1, 37, 296, seed=0) and of the output bits at 128x1024; the same on every GPU.
FIXED_INPUT_SHA256 = "2f786530f2705adaef9d862e0637736d86eab16a3c69a392f8ea741c010ff4bb"
FIXED_SHA256 = "363667e59501216b062a186321d51ae59cb5141604eb9b60127002af86775e61"


def build(out_h: int, out_w: int):
    registry = trt.get_plugin_registry()
    if registry.get_creator("M2fHeadTail", "1", "nre") is None:
        assert registry.load_library(str(Path(__file__).with_name("libm2f_head_tail_plugin.so")))
    creator = registry.get_creator("M2fHeadTail", "1", "nre")
    assert creator is not None
    size = [np.array([out_h], np.int32), np.array([out_w], np.int32)]  # alive until create_plugin reads them
    fields = trt.PluginFieldCollection(
        [
            trt.PluginField("out_h", size[0], trt.PluginFieldType.INT32),
            trt.PluginField("out_w", size[1], trt.PluginFieldType.INT32),
        ]
    )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    mask_pred = net.add_input("mask_pred", trt.float16, (-1, 100, -1, -1))
    cls = net.add_input("cls", trt.float16, (-1, 100, 20))
    plugin = creator.create_plugin("head_tail", fields, trt.TensorRTPhase.BUILD)
    out = net.add_plugin_v3([mask_pred, cls], [], plugin).get_output(0)
    out.name = "out"
    net.mark_output(out)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape("mask_pred", (1, 100, 1, 1), (1, 100, 296, 592), (2, 100, 296, 592))
    profile.set_shape("cls", (1, 100, 20), (1, 100, 20), (2, 100, 20))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(net, config)
    assert serialized is not None
    return trt.Runtime(logger).deserialize_cuda_engine(serialized)


def uniform(seed: int, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
    """splitmix64 values mapped to [lo, hi) in fp16; the same bits on every platform."""
    z = np.uint64(seed) + np.arange(1, np.prod(shape) + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    u = ((z ^ (z >> np.uint64(31))) >> np.uint64(40)).astype(np.float64) / 2**24
    return torch.from_numpy((lo + (hi - lo) * u).astype(np.float16).reshape(shape)).cuda()


def inputs(B: int, Hm: int, Wm: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask logits mostly far below zero and class probabilities summing to about one, like the exported model's."""
    return uniform(2 * seed, (B, 100, Hm, Wm), -48.0, 8.0), uniform(2 * seed + 1, (B, 100, 20), 0.0, 0.02)


def reference(mask_pred: torch.Tensor, cls: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    r = F.interpolate(mask_pred.double(), size=(out_h, out_w), mode="bilinear", align_corners=False).sigmoid_()
    return torch.einsum("bqc,bqhw->bchw", cls.double(), r).float()


def run(context, mask_pred: torch.Tensor, cls: torch.Tensor, out_h: int, out_w: int, stream=None) -> torch.Tensor:
    out = torch.full((mask_pred.shape[0], 20, out_h, out_w), float("nan"), device="cuda")
    for name, tensor in (("mask_pred", mask_pred), ("cls", cls)):
        context.set_input_shape(name, tuple(tensor.shape))
        context.set_tensor_address(name, tensor.data_ptr())
    context.set_tensor_address("out", out.data_ptr())
    assert context.execute_async_v3((stream or torch.cuda.current_stream()).cuda_stream)
    return out


@pytest.mark.parametrize(
    "B,Hm,Wm,out_h,out_w",
    [
        (2, 296, 592, 1024, 2048),  # production
        (2, 37, 296, 128, 1024),  # production ratio, two images
        (2, 50, 70, 100, 130),  # other ratio
        (1, 64, 64, 32, 48),  # downsampling
    ],
)
def test_matches_reference_and_repeats(B: int, Hm: int, Wm: int, out_h: int, out_w: int) -> None:
    mask_pred, cls = inputs(B, Hm, Wm, seed=Hm)
    context = build(out_h, out_w).create_execution_context()
    actual = run(context, mask_pred, cls, out_h, out_w)
    again = run(context, mask_pred, cls, out_h, out_w)
    torch.cuda.synchronize()
    assert torch.equal(actual.view(torch.int32), again.view(torch.int32))
    torch.testing.assert_close(actual, reference(mask_pred, cls, out_h, out_w), atol=TOL, rtol=0)


def test_fixed_output_bits() -> None:
    mask_pred, cls = inputs(1, 37, 296, seed=0)
    digest = hashlib.sha256(mask_pred.cpu().numpy().tobytes() + cls.cpu().numpy().tobytes()).hexdigest()
    assert digest == FIXED_INPUT_SHA256
    out = run(build(128, 1024).create_execution_context(), mask_pred, cls, 128, 1024)
    torch.cuda.synchronize()
    assert hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest() == FIXED_SHA256


def test_runs_under_stream_capture() -> None:
    mask_pred, cls = inputs(1, 37, 296, seed=1)
    context = build(128, 1024).create_execution_context()
    expected = run(context, mask_pred, cls, 128, 1024)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run(context, mask_pred, cls, 128, 1024, stream)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int32), expected.view(torch.int32))


def test_rejects_missing_size() -> None:
    registry = trt.get_plugin_registry()
    if registry.get_creator("M2fHeadTail", "1", "nre") is None:
        assert registry.load_library(str(Path(__file__).with_name("libm2f_head_tail_plugin.so")))
    creator = registry.get_creator("M2fHeadTail", "1", "nre")
    assert creator.create_plugin("head_tail", trt.PluginFieldCollection([]), trt.TensorRTPhase.BUILD) is None
