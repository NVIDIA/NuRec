# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for the numerical contract of the native TCNN repairs."""

import sys

from types import SimpleNamespace

import pytest
import torch

from nurec.utils import tcnn_launch_partition
from nurec.utils.tcnn_backward_io import install_on_module
from nurec.utils.tcnn_launch_partition import padded_launch_bound, partitioned_forward


def _repair_modules(backward):
    class Forward:
        @staticmethod
        def forward(ctx, *args, **kwargs):
            return args, kwargs

    return SimpleNamespace(
        _module_function=Forward, _module_function_backward=backward, null_tensor_like=torch.empty_like
    )


@pytest.mark.parametrize("rows", [3, 7, 23])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_partition_preserves_every_output_and_global_loss_gradient(rows, dtype):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(rows, 3, dtype=dtype, generator=generator, requires_grad=True)
    weights = torch.randn(3, 4, dtype=dtype, generator=generator, requires_grad=True)
    row_weights = torch.arange(1, rows + 1, dtype=dtype)[:, None]
    reference = torch.tanh(x @ weights)
    expected = torch.autograd.grad((reference * row_weights).sum(), (x, weights))
    calls = []

    def original(module, part):
        calls.append(part.shape[0])
        return torch.tanh(part @ module)

    actual = partitioned_forward(original, weights, x, 7, torch)
    gradients = torch.autograd.grad((actual * row_weights).sum(), (x, weights))
    assert sum(calls) == rows
    assert all(count <= 7 for count in calls)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, reference)
    for value, wanted in zip(gradients, expected):
        torch.testing.assert_close(value, wanted)


# 65,535 CUDA grid-y blocks of 128 rows, rounded down to a whole native batch.
@pytest.mark.parametrize(
    ("granularity", "expected_bound"),
    [(1, 8_388_480), (128, 8_388_480), (256, 8_388_352), (1024, 8_387_584)],
)
def test_padding_stays_within_native_grid_extent(granularity, expected_bound):
    assert padded_launch_bound(granularity) == expected_bound


@pytest.mark.parametrize("granularity", [0, -1, 8_388_481])
def test_invalid_native_granularity_is_rejected(granularity):
    with pytest.raises(ValueError, match="granularity"):
        padded_launch_bound(granularity)


def test_partition_installer_keeps_encoding_only_path_and_is_idempotent(monkeypatch):
    calls = []

    class Module:
        def forward(self, x):
            calls.append((type(self).__name__, len(x)))
            return x * 2

    class Network(Module):
        pass

    class NetworkWithInputEncoding(Module):
        pass

    class Encoding(Module):
        pass

    modules = SimpleNamespace(
        Module=Module,
        Network=Network,
        NetworkWithInputEncoding=NetworkWithInputEncoding,
        _C=SimpleNamespace(batch_size_granularity=lambda: 1),
    )
    monkeypatch.setitem(sys.modules, "tinycudann", SimpleNamespace(modules=modules))
    monkeypatch.setattr(tcnn_launch_partition, "CUDA_GRID_Y_BLOCKS", 1)
    monkeypatch.setattr(tcnn_launch_partition, "CUTLASS_BATCH_TILE", 4)
    tcnn_launch_partition.install_tcnn_launch_partition()
    installed = Module.forward
    tcnn_launch_partition.install_tcnn_launch_partition()
    assert Module.forward is installed
    x = torch.arange(14, dtype=torch.float32).reshape(7, 2).requires_grad_()
    for cls in (Network, NetworkWithInputEncoding, Encoding):
        calls.clear()
        actual = cls().forward(x)
        torch.testing.assert_close(actual, x * 2, rtol=0, atol=0)
        assert [rows for _, rows in calls] == ([7] if cls is Encoding else [4, 3])
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], torch.full_like(x, 2))


@pytest.mark.parametrize("layout", ["strided", "expanded"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_backward_packs_strided_gradients_without_changing_values_or_dtype(layout, dtype):
    class Backward:
        pass

    saved = []
    calls = []
    modules = _repair_modules(Backward)
    install_on_module(modules, torch)
    installed = Backward.forward
    install_on_module(modules, torch)
    assert Backward.forward is installed
    doutput = (
        torch.arange(12, dtype=dtype).reshape(3, 4).T
        if layout == "strided"
        else torch.arange(3, dtype=dtype).expand(4, 3)
    )
    assert not doutput.is_contiguous()
    inputs = torch.ones(4, 2)
    parameters = torch.ones(2)
    output = torch.ones_like(doutput)

    def bwd(native_ctx, input_, params, output_, gradient):
        calls.append(gradient)
        assert native_ctx is sentinel
        assert input_ is inputs and params is parameters and output_ is output
        return inputs * 128, parameters * 128

    sentinel = object()
    forward_ctx = SimpleNamespace(loss_scale=128.0, native_ctx=sentinel, native_tcnn_module=SimpleNamespace(bwd=bwd))
    ctx = SimpleNamespace(save_for_backward=lambda *values: saved.extend(values))
    input_gradient, parameter_gradient = Backward.forward(ctx, forward_ctx, doutput, inputs, parameters, output)
    assert len(calls) == 1 and calls[0].is_contiguous()
    assert calls[0].dtype == doutput.dtype and calls[0].device == doutput.device
    torch.testing.assert_close(calls[0], doutput * 128, rtol=0, atol=0)
    assert saved[2] is doutput
    torch.testing.assert_close(input_gradient, inputs)
    torch.testing.assert_close(parameter_gradient, parameters)


def test_native_failure_remains_fatal_without_retry():
    class Backward:
        pass

    modules = _repair_modules(Backward)
    install_on_module(modules, torch)
    calls = []
    failure = RuntimeError("native backward failure")

    def bwd(*args):
        calls.append(args)
        raise failure

    forward_ctx = SimpleNamespace(loss_scale=1.0, native_ctx=object(), native_tcnn_module=SimpleNamespace(bwd=bwd))
    ctx = SimpleNamespace(save_for_backward=lambda *args: None)
    value = torch.ones(2, 2)
    with pytest.raises(RuntimeError) as raised:
        Backward.forward(ctx, forward_ctx, value.T, value, value, value)
    assert raised.value is failure and len(calls) == 1
    assert calls[0][-1].is_contiguous()


def test_backward_installer_leaves_forward_unchanged():
    class Backward:
        pass

    modules = _repair_modules(Backward)
    original = modules._module_function.forward
    install_on_module(modules, torch)
    install_on_module(modules, torch)
    assert modules._module_function.forward is original
    args, kwargs = (object(),), {"value": object()}
    assert original(SimpleNamespace(), *args, **kwargs) == (args, kwargs)
