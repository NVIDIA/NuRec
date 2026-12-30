# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialized FP16 fusion math, odd tails, changed addresses and stream replay."""

import os
import platform

from pathlib import Path

import pytest
import tensorrt as trt
import torch

from python.runfiles import runfiles


@pytest.fixture(scope="module")
def library():
    """Use the portable SM80+ library; budget this bounded suite at 60 seconds."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("FP16 component tests require SM80 or newer")
    path = os.environ.get("M2F_FP16_FUSIONS_LIBRARY") or runfiles.Create().Rlocation(
        "nurec_repo/apps/av/aux_gen/mask2former/libm2f_fp16_fusions.so"
    )
    assert Path(path).is_file() and trt.get_plugin_registry().load_library(path)
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield path
    torch.backends.cuda.matmul.allow_tf32 = previous


def serialize(name, shapes, library, dtype=trt.float16, *, portable=False):
    """Build one strongly typed plugin, embedding its runtime library."""
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    inputs = [net.add_input(f"x{i}", dtype, shape) for i, shape in enumerate(shapes)]
    creator = trt.get_plugin_registry().get_creator(name, "1", "nre")
    plugin = creator.create_plugin("test", trt.PluginFieldCollection([]), trt.TensorRTPhase.BUILD)
    node = net.add_plugin_v3(inputs, [], plugin)
    if node is None:
        return None
    output = node.get_output(0)
    output.name = "y"
    net.mark_output(output)
    config = builder.create_builder_config()
    if portable:
        config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.AMPERE_PLUS
    config.plugins_to_serialize = [library]
    return builder.build_serialized_network(net, config)


def execute(name, inputs, library, *, portable=False):
    """Reuse a context with new pointers, then poison output and replay a CUDA graph."""
    plan = serialize(name, [tuple(x.shape) for x in inputs], library, portable=portable)
    assert plan is not None
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    assert engine.hardware_compatibility_level == (
        trt.HardwareCompatibilityLevel.AMPERE_PLUS if portable else trt.HardwareCompatibilityLevel.NONE
    )
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for repetition in range(2):
        with torch.cuda.stream(stream):
            bound_inputs = [x.clone() for x in inputs]
            if repetition == 0:
                bound_inputs[0].zero_()  # Different data catches stale cached input pointers.
            output = torch.full(tuple(context.get_tensor_shape("y")), float("nan"), device="cuda", dtype=torch.float16)
            for i, x in enumerate(bound_inputs):
                assert context.set_tensor_address(f"x{i}", x.data_ptr())
            assert context.set_tensor_address("y", output.data_ptr())
            assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        assert torch.isfinite(output).all()
    expected = output.clone()
    torch.cuda.current_stream().synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        assert context.execute_async_v3(stream.cuda_stream)
    with torch.cuda.stream(stream):
        output.fill_(float("nan"))
        graph.replay()
    stream.synchronize()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    return output


@pytest.mark.parametrize("batch,sequence,portable", [(1, 1, True), (2, 65, False), (5, 2739, False)])
def test_swiglu(library, batch, sequence, portable):
    torch.manual_seed(17)
    x, w, bias = [
        torch.randn(s, device="cuda", dtype=torch.float16) * 0.1
        for s in [(batch, sequence, 1024), (2, 1024, 2736), (2, 2736)]
    ]
    x[:, 0] = 0
    bias[:, 0] = bias.new_tensor([0.2, 0.1])
    left, right = [(x.float() @ w[i].float() + bias[i].float()).half().float() for i in range(2)]
    activated = torch.nn.functional.silu(left)
    if platform.machine() == "aarch64":
        activated = activated.half().float()
    expected = (activated * right).half()
    actual = execute("M2fSwiGLU", [x, w, bias], library, portable=portable)
    torch.testing.assert_close(actual, expected, atol=5e-4, rtol=2e-3)
    # Bias-only first column distinguishes the native SiLU store from a float product.
    torch.testing.assert_close(actual[:, 0, 0], expected[:, 0, 0], atol=0, rtol=0)


@pytest.mark.parametrize("width,sequence,portable", [(1024, 1, False), (2736, 65, True)])
def test_linear_residual(library, width, sequence, portable):
    torch.manual_seed(31)
    x, skip, w, bias, gamma = [
        torch.randn(s, device="cuda", dtype=torch.float16) * 0.1
        for s in [(1, sequence, width), (1, sequence, 1024), (1024, width), (1024,), (1024,)]
    ]
    round_fc2 = width == 2736 and platform.machine() == "aarch64"
    if round_fc2:
        x[:, 0] = 0
        bias[0], gamma[0], skip[0, 0, 0] = 0.1, 0.3, -0.1
    rounded = (x.float() @ w.float().T + bias.float()).half()
    scaled = (rounded.float() * gamma.float()).half().float() if round_fc2 else rounded.float() * gamma.float()
    expected = (scaled + skip.float()).half()
    actual = execute("M2fLinearResidual", [x, skip, w, bias, gamma], library, portable=portable)
    torch.testing.assert_close(actual, expected, atol=5e-4, rtol=2e-3)
    if round_fc2:
        torch.testing.assert_close(actual[0, 0, 0], expected[0, 0, 0], atol=0, rtol=0)


@pytest.mark.parametrize("length,portable", [(1, False), (65, False), (2738, True), (43808, False)])
def test_shared_binary_rows(library, length, portable):
    mask = (torch.arange(100 * length, device="cuda").reshape(1, 100, length) % 3 == 0).half()
    mask[:, 0] = 1
    mask[:, 1] = 0
    mask[:, 2] = 1
    mask[:, 2, -1] = 0
    flags = mask.bool().all(-1).half()
    expected = mask * (1 - flags.unsqueeze(-1))
    torch.testing.assert_close(
        execute("M2fClearFullMaskRows", [mask], library, portable=portable), expected, atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "name,shapes,dtype",
    [
        ("M2fSwiGLU", [(6, 1, 1024), (2, 1024, 2736), (2, 2736)], trt.float16),
        ("M2fSwiGLU", [(1, 4097, 1024), (2, 1024, 2736), (2, 2736)], trt.float16),
        ("M2fSwiGLU", [(1, 1, 1024), (2, 1024, 2736), (2, 2736)], trt.float32),
        ("M2fLinearResidual", [(1, 1, 1024), (1, 2, 1024), (1024, 1024), (1024,), (1024,)], trt.float16),
        ("M2fClearFullMaskRows", [(2, 100, 65)], trt.float16),
        ("M2fClearFullMaskRows", [(1, 99, 65)], trt.float16),
    ],
)
def test_reject_invalid_contract(library, name, shapes, dtype):
    assert serialize(name, shapes, library, dtype) is None
