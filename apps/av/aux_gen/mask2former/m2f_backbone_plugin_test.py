# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the serialized SM8x/SM90 plugins against independent attention math."""

import os
import subprocess
import sys

from pathlib import Path

import numpy as np
import pytest
import tensorrt as trt
import torch


BACKEND_PROBE_TIMEOUT_SECONDS = 30


@pytest.fixture(scope="module")
def libraries():
    """Load the Bazel-built libraries, or an explicitly supplied target build."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {
        (8, 0),
        (8, 6),
        (8, 7),
        (8, 9),
        (9, 0),
    }:
        pytest.skip("External attention requires SM80/86/87/89/90")
    supplied = os.environ.get("M2F_BACKBONE_PLUGIN_DIR")
    if supplied:
        directory = Path(supplied)
    else:
        from python.runfiles import runfiles

        resolver = runfiles.Create()
        assert resolver is not None
        directory = Path(resolver.Rlocation("nurec_repo/apps/av/aux_gen/mask2former/libm2f_attention.so")).parent
    paths = [str((directory / ("libm2f_" + name + ".so")).resolve()) for name in ("attention",)]
    for path in paths:
        assert Path(path).is_file(), f"Required native plugin is missing: {path}"
        assert trt.get_plugin_registry().load_library(path)
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield paths
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def serialize(shapes, libraries, dtype=trt.float16):
    """Build a real TensorRT network, including all plugin serialization dependencies."""
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    strongly_typed = dtype != trt.float16
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if strongly_typed else 0
    )
    inputs = [network.add_input(f"x{i}", dtype, shape) for i, shape in enumerate(shapes)]
    creator = trt.get_plugin_registry().get_creator("M2F_Attention_FP16", "1", "")
    assert creator is not None
    plugin = creator.create_plugin("test", trt.PluginFieldCollection([]), trt.TensorRTPhase.BUILD)
    assert plugin is not None
    layer = network.add_plugin_v3(inputs, [], plugin)
    if layer is None:
        return None
    output = layer.get_output(0)
    output.name = "y"
    if not strongly_typed:
        output.dtype = trt.float16
    network.mark_output(output)
    config = builder.create_builder_config()
    if not strongly_typed:
        config.set_flag(trt.BuilderFlag.FP16)
    config.plugins_to_serialize = libraries
    return builder.build_serialized_network(network, config)


def execute(inputs, libraries, plan=None):
    """Poison outputs, execute on a nondefault stream, and verify exact graph replay."""
    plan = serialize([tuple(value.shape) for value in inputs], libraries) if plan is None else plan
    assert plan is not None
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        output = torch.full(tuple(context.get_tensor_shape("y")), float("nan"), device="cuda", dtype=torch.float16)
        for i, value in enumerate(inputs):
            value.record_stream(stream)
            assert context.set_tensor_address(f"x{i}", value.data_ptr())
        assert context.set_tensor_address("y", output.data_ptr())
        for _ in range(2):
            assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = output.clone()
    torch.cuda.current_stream().synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        assert context.execute_async_v3(stream.cuda_stream)
    with torch.cuda.stream(stream):
        output.fill_(float("nan"))
        graph.replay()
    stream.synchronize()
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    return output


@pytest.fixture(autouse=True)
def fa3_default(monkeypatch, libraries):
    """Load the packaged backend without deployment environment or library-path setup."""
    from apps.av.aux_gen.trt_engine_selection import fa3_backend_available

    monkeypatch.delenv("NUREC_ATTENTION_LIBRARY", raising=False)
    if os.environ.get("M2F_BACKBONE_PLUGIN_DIR"):
        monkeypatch.setenv("NUREC_ATTENTION_LIBRARY", str(Path(libraries[0]).with_name("libm2f_fa3.so")))
    assert fa3_backend_available(".".join(map(str, torch.cuda.get_device_capability())))


@pytest.mark.parametrize("batch,sequence", [(1, 1), (1, 65), (2, 129), (5, 2739), (5, 4096)])
def test_plugin_reference_and_capture(libraries, batch, sequence):
    torch.manual_seed(107)
    # Retain the short-sequence normalization regression input.
    packed = (
        torch.from_numpy(np.random.default_rng(107).standard_normal((batch, sequence, 3072)).astype(np.float16)).cuda()
        if sequence == 65
        else torch.randn((batch, sequence, 3072), device="cuda", dtype=torch.float16)
    )
    output = execute([packed], libraries)
    q, k, v = [value.transpose(1, 2).float() for value in packed.reshape(batch, sequence, 3, 16, 64).unbind(2)]
    # Bound oracle memory at production length while retaining all keys.
    reference = (
        torch.cat([((part @ k.transpose(-1, -2)) * 0.125).softmax(-1) @ v for part in q.split(128, dim=2)], dim=2)
        .transpose(1, 2)
        .reshape_as(output)
    )
    if sequence == 1:
        torch.testing.assert_close(output, v.transpose(1, 2).reshape_as(output).half(), atol=0, rtol=0)
    # Seeded regression bounds constrain the backend and near-zero outputs;
    # they do not establish a bound for arbitrary model activations.
    atol, rtol, mean_limit = 5e-4, 1e-3, 4e-5
    error = (output.float() - reference).abs()
    print(
        f"attention B={batch} S={sequence}: max_abs={error.max().item():.8g} mean_abs={error.mean().item():.8g}",
        flush=True,
    )
    assert error.mean().item() < mean_limit
    torch.testing.assert_close(output.float(), reference, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "shapes,dtype",
    [
        ([(0, 1, 3072)], trt.float16),
        ([(6, 1, 3072)], trt.float16),
        ([(1, 4097, 3072)], trt.float16),
        ([(1, 2, 3071)], trt.float16),
        ([(1, 2, 3072)], trt.float32),
    ],
)
def test_invalid_contract_is_rejected(libraries, shapes, dtype):
    assert serialize(shapes, libraries, dtype) is None


def test_fused_plan_requires_compatible_backend(libraries, monkeypatch):
    """Invalid external backends fail; native engine fallback happens before loading this plan."""
    from apps.av.aux_gen.trt_engine_selection import fa3_backend_available

    inputs = [torch.randn((1, 65, 3072), device="cuda", dtype=torch.float16)]
    plan = serialize([tuple(inputs[0].shape)], libraries)
    assert plan is not None
    reference = execute(inputs, libraries, plan)
    assert fa3_backend_available("8.6")
    with monkeypatch.context() as override:
        override.delenv("NUREC_ATTENTION_LIBRARY", raising=False)
        assert not fa3_backend_available("8.6", "missing/fa3.so")
        override.setenv("NUREC_ATTENTION_LIBRARY", str(Path(libraries[0]).with_name("libm2f_fa3.so")))
        assert fa3_backend_available("8.6", "missing/fa3.so")
        override.setenv("NUREC_ATTENTION_LIBRARY", "")
        assert not fa3_backend_available("8.6")
    # A fresh loader namespace must reject an earlier invalid SONAME winner,
    # even when the packaged library subsequently loads by absolute path.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import ctypes, os, sys; "
            "from apps.av.aux_gen.trt_engine_selection import fa3_backend_available; "
            "os.environ.pop('NUREC_ATTENTION_LIBRARY', None); "
            "os.environ['NUREC_FA3_TEST_FAILURE'] = 'sm'; "
            "ctypes.CDLL(sys.argv[1]); "
            "assert not fa3_backend_available('8.6', "
            "'nurec_repo/apps/av/aux_gen/mask2former/libm2f_fa3.so')",
            str(Path(libraries[0]).with_name("libm2f_invalid_backend.so")),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        timeout=BACKEND_PROBE_TIMEOUT_SECONDS,
    )
    torch.testing.assert_close(execute(inputs, libraries, plan), reference, atol=0, rtol=0)
    for path, fault in [("/missing/fa3.so", ""), (libraries[0], "")] + [
        (str(Path(libraries[0]).with_name("libm2f_invalid_backend.so")), fault)
        for fault in ("abi", "sm", "workspace", "small-shape")
    ]:
        monkeypatch.setenv("NUREC_ATTENTION_LIBRARY", path)
        monkeypatch.setenv("NUREC_FA3_TEST_FAILURE", fault)
        assert not fa3_backend_available("8.6")
        with pytest.raises(AssertionError):
            execute(inputs, libraries, plan)
    monkeypatch.setenv("NUREC_FA3_TEST_FAILURE", "enqueue")
    assert fa3_backend_available("8.6")
    with pytest.raises(AssertionError):
        execute(inputs, libraries, plan)
