# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Legacy and combined TensorRT decoder plugins match the torch entry points bit for bit."""

from pathlib import Path

import numpy as np
import pytest
import tensorrt as trt  # type: ignore
import torch

from apps.av.aux_gen.mask2former.attn_mask_testing import attention_mask
from apps.av.aux_gen.mask2former.masked_attention import masked_cross_attention


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

MAX_L = 4096


def creator(name: str):
    registry = trt.get_plugin_registry()
    if registry.get_creator(name, "1", "nre") is None:
        assert registry.load_library(str(Path(__file__).with_name("libm2f_xattn_plugin.so")))
    found = registry.get_creator(name, "1", "nre")
    assert found is not None
    return found


def build(max_batch: int, lmin: int, lopt: int, lmax: int, mask_size: tuple[int, int] | None = None):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    q = net.add_input("q", trt.float16, (-1, 100, 32))
    k = net.add_input("k", trt.float16, (-1, -1, 32))
    v = net.add_input("v", trt.float16, (-1, -1, 32))
    inputs = [q, k, v]
    if mask_size is None:
        inputs.append(net.add_input("mask", trt.float16, (-1, 100, -1)))
        name, fields = "M2fMaskedXattn", trt.PluginFieldCollection([])
    else:
        H, W = mask_size
        inputs.append(net.add_input("embed", trt.float16, (-1, 100, 2)))
        inputs.append(net.add_input("features", trt.float16, (-1, 2, 2 * H, 2 * W)))
        name, fields = "M2fXattnFromFeatures", mask_fields(H, W)
    plugin = creator(name).create_plugin("xattn", fields, trt.TensorRTPhase.BUILD)
    out = net.add_plugin_v3(inputs, [], plugin).get_output(0)
    out.name = "out"
    out.dtype = trt.float16
    net.mark_output(out)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape("q", (8, 100, 32), (8, 100, 32), (8 * max_batch, 100, 32))
    profile.set_shape("k", (8, lmin, 32), (8, lopt, 32), (8 * max_batch, lmax, 32))
    profile.set_shape("v", (8, lmin, 32), (8, lopt, 32), (8 * max_batch, lmax, 32))
    if mask_size is None:
        profile.set_shape("mask", (1, 100, lmin), (1, 100, lopt), (max_batch, 100, lmax))
    else:
        for name, shape in (("embed", (100, 2)), ("features", (2, 2 * H, 2 * W))):
            profile.set_shape(name, (1, *shape), (1, *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(net, config)
    assert serialized is not None
    return trt.Runtime(logger).deserialize_cuda_engine(serialized)


@pytest.fixture(scope="module")
def engine():
    return build(2, 1, MAX_L, MAX_L)


@pytest.fixture(scope="module")
def split_engine():
    # Spans the switch from 112 chunks of 512 keys to 106 chunks of 544 (the workspace is not monotonic in L).
    return build(1, 57344, 57344, 57345)


def run_plugin(context, q, k, v, **mask_inputs):
    B, L = q.shape[0], k.shape[2]
    tensors = {
        "q": q.reshape(B * 8, 100, 32),
        "k": k.reshape(B * 8, L, 32),
        "v": v.reshape(B * 8, L, 32),
        **mask_inputs,
    }
    out = torch.full((B * 8, 100, 32), float("nan"), dtype=torch.half, device="cuda")
    for name, tensor in tensors.items():
        context.set_input_shape(name, tuple(tensor.shape))
        context.set_tensor_address(name, tensor.data_ptr())
    context.set_tensor_address("out", out.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return out.reshape(B, 8, 100, 32)


@pytest.mark.parametrize("B,L", [(1, 1), (1, 513), (2, 2000), (1, MAX_L)])
def test_matches_torch_entry_point(engine, B, L):
    g = torch.Generator().manual_seed(L)
    q = (torch.randn(B, 8, 100, 32, generator=g) * 0.22).half().cuda()
    k = (torch.randn(B, 8, L, 32, generator=g) * 1.3).half().cuda()
    v = (torch.randn(B, 8, L, 32, generator=g) * 0.86).half().cuda()
    mask = (torch.rand(B, 100, L, generator=g) < 0.8).cuda()
    mask[:, ::7] = True
    context = engine.create_execution_context()
    actual = run_plugin(context, q, k, v, mask=mask.half())
    again = run_plugin(context, q, k, v, mask=mask.half())
    expected = masked_cross_attention(q, k, v, mask)
    torch.cuda.synchronize()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(actual.view(torch.int16), again.view(torch.int16))


@pytest.mark.parametrize("L", [57344, 57345])
def test_adaptive_split_keeps_last_key(split_engine, L):
    # Only the last key is kept, so every output is its value exactly: the last chunk's tail is consumed.
    g = torch.Generator().manual_seed(L)
    q = (torch.randint(-128, 128, (1, 8, 100, 32), generator=g) / 512).half().cuda()
    k = (torch.randint(-128, 128, (1, 8, L, 32), generator=g) / 64).half().cuda()
    v = (torch.randint(1, 128, (1, 8, L, 32), generator=g) / 128).half().cuda()
    mask = torch.ones(1, 100, L, dtype=torch.bool, device="cuda")
    mask[..., -1] = False
    actual = run_plugin(split_engine.create_execution_context(), q, k, v, mask=mask.half())
    torch.cuda.synchronize()
    assert torch.equal(actual, v[:, :, -1:].expand(-1, -1, 100, -1))


def mask_fields(out_h: int, out_w: int) -> trt.PluginFieldCollection:
    return trt.PluginFieldCollection(
        [
            trt.PluginField(name, np.array([value], dtype=np.int32), trt.PluginFieldType.INT32)
            for name, value in (("out_h", out_h), ("out_w", out_w))
        ]
    )


@pytest.mark.parametrize("B,H,W", [(1, 4, 8), (1, 7, 9), (2, 3, 171)])
def test_combined_matches_separate_kernels(B, H, W):
    L = H * W
    g = torch.Generator().manual_seed(L)
    q = torch.randn(B, 8, 100, 32, generator=g).half().cuda()
    k = torch.randn(B, 8, L, 32, generator=g).half().cuda()
    v = torch.randn(B, 8, L, 32, generator=g).half().cuda()
    embed = torch.randint(-2, 3, (B, 100, 2), generator=g).half().cuda()
    features = torch.randint(-2, 3, (B, 2, 2 * H, 2 * W), generator=g).half().cuda()
    embed[:, 0] = torch.tensor([0, -1], device="cuda")
    embed[:, 1] = torch.tensor([1, 0], device="cuda")
    features[:, 1] = 1  # query 0 is fully masked before the row fix
    features[:, 0] = -1
    features[:, 0, -2:, -2:] = 1  # query 1 keeps only the last key
    mask = attention_mask(embed, features, H, W).bool()
    expected = masked_cross_attention(q, k, v, mask)
    engine = build(B, L, L, L, (H, W))
    actual = run_plugin(engine.create_execution_context(), q, k, v, embed=embed, features=features)
    torch.cuda.synchronize()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(actual[:, :, 1], v[:, :, -1])


def test_combined_rejects_empty_output():
    plugin = creator("M2fXattnFromFeatures").create_plugin("combined", mask_fields(0, 8), trt.TensorRTPhase.BUILD)
    assert plugin is None
