# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact entropy/threshold parity and captured-input regression checks."""

import hashlib

import pytest
import torch
import torch.nn.functional as F

from apps.av.aux_gen.mask2former.entropy import (
    _native,
    _quantile,
    categorical_entropy,
    mask2former_postprocess,
    mask2former_postprocess_lowres,
)


def reference(x):
    """Independent pinned Torch entropy oracle, with no native dispatch."""
    return torch.special.entr(x.softmax(0)).sum(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pixels", [128, 4096])
def test_native_entropy(pixels):
    """Pin stream ordering, replay after input changes, and special-value propagation."""
    torch.manual_seed(5)
    x = torch.randn(20, 1, pixels, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = categorical_entropy(x)
        expected = reference(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = categorical_entropy(x)
        x.mul_(20)
        graph.replay()
        changed = reference(x)
    stream.synchronize()
    # Exact parity targets Torch 2.11.0+cu128.nre1. On upgrades, recheck entropy.cu:
    # categorical_entropy_kernel's spatial-softmax ordering,
    # four-accumulator sum and pixels >= 128 and pixels % 4 == 0 vectorized-reduction gate.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(captured, changed, rtol=0, atol=0)
    threshold = torch.quantile(captured, 0.9)
    torch.testing.assert_close(threshold, torch.quantile(changed, 0.9), rtol=0, atol=0)
    assert torch.equal(captured > threshold, changed > threshold)
    x[:, :, 0] = -torch.inf
    x[0, :, 1] = torch.nan
    torch.testing.assert_close(categorical_entropy(x), reference(x), rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_argmax():
    """Labels follow torch.argmax: first maximum, first NaN; entropy is unchanged."""
    torch.manual_seed(7)
    x = torch.randn(20, 1, 4096, device="cuda")
    x[:, 0, 0] = -1
    x[[3, 7], 0, 0] = 2
    x[:, 0, 1] = 0.5
    x[:, 0, 2] = -torch.inf
    x[[2, 9], 0, 3] = torch.inf
    x[[5, 9], 0, 4] = torch.nan
    x[1, 0, 5] = torch.inf
    x[6, 0, 5] = torch.nan
    x[:, 0, 6] = -1
    x[0, 0, 6] = -0.0
    x[4, 0, 6] = 0.0
    entropy = torch.empty(1, 4096, device="cuda")
    labels = torch.empty(1, 4096, device="cuda", dtype=torch.uint8)
    _native.categorical_entropy_out(x, entropy, labels)
    assert torch.equal(labels, x.argmax(0).to(torch.uint8))
    assert labels[0, :7].tolist() == [3, 0, 0, 2, 5, 6, 0]
    torch.testing.assert_close(entropy, categorical_entropy(x), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("shape", [(7, 2, 3), (20, 3, 101)])
def test_generic_entropy_and_grad(shape):
    """CPU float64 must bypass native dispatch without changing values or derivatives."""
    x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    actual = categorical_entropy(x)
    expected = reference(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "pixels,dtype,update,scale",
    [
        (128, torch.int64, False, 1),
        (128, torch.int32, True, None),
        (4096, torch.uint8, True, 1),
        (2160 * 3840, torch.int64, True, 20),
        (2160 * 3840, None, True, 20),
        (4096**2 + 4, torch.int32, True, 1),
    ],
)
def test_native_postprocess(pixels, dtype, update, scale):
    """Cover label dtypes and exact FP32 selection across Torch's input-size limit."""
    torch.manual_seed(31)
    if scale is None:
        # Quantile neighbors in distinct histogram bins: zero versus log(20).
        x = torch.zeros(20, 1, pixels, device="cuda")
        x[0, :, :115] = 1000
    else:
        x = (torch.randn(20, 1, pixels, device="cuda") * scale).bfloat16().float()
    predictions = None if dtype is None else torch.randint(20, (1, 1, pixels), device="cuda", dtype=dtype)
    expected_logits = x.clone()
    entropy = reference(x)
    if pixels <= 4096**2:
        threshold = torch.quantile(entropy, 0.9)
    else:
        values = entropy.flatten().sort().values
        # Extend Torch's FP32 rank/lerp rule beyond its public API size limit.
        rank = torch.tensor(0.9, device=x.device) * (pixels - 1)
        threshold = torch.lerp(values[rank.floor().long()], values[rank.ceil().long()], rank - rank.floor())
    expected_mask = entropy > threshold
    expected_labels = (x.argmax(0) if predictions is None else predictions.squeeze(0)).to(torch.uint8)
    expected_labels[expected_mask] = 3
    if update:
        expected_logits[:, expected_mask] = 0
        expected_logits[3, expected_mask] = 1
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        labels, logits, mask = mask2former_postprocess(x, predictions, 3, update)
    stream.synchronize()
    # In entropy.cu, also recheck histogram_quantile_state's FP32 rank calculation
    # and quantile_value's lerp on Torch upgrades before changing these exact assertions. Above 2^24,
    # the native rule extends Torch's arithmetic beyond its public API size limit.
    for actual, expected in ((labels, expected_labels), (logits, expected_logits), (mask, expected_mask)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert logits.data_ptr() == x.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_postprocess_graph_and_nan():
    """Replay must clear prior NaN state and leave tied entropy values unmasked."""
    x = torch.zeros(20, 1, 128, device="cuda")
    predictions = torch.zeros(1, 1, 128, device="cuda", dtype=torch.int64)
    # Uniform entropy ties must stay unmasked; a NaN quantile masks nothing.
    mask2former_postprocess(x, predictions, 3, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        labels, _, mask = mask2former_postprocess(x, predictions, 3, True)
    for value in (None, torch.nan, 0.0):
        if value is None:
            x.zero_()
        else:
            x.normal_()
            x[0, 0, 0] = value
        entropy = reference(x)
        expected_mask = entropy > torch.quantile(entropy, 0.9)
        graph.replay()
        assert torch.equal(mask, expected_mask)
        assert torch.equal(labels, expected_mask.to(torch.uint8) * 3)


@pytest.mark.parametrize("shape,dim,keepdim", [((2, 3), 1, True), ((200, 300), None, False)])
def test_quantile(shape, dim, keepdim):
    """Preserve dimension/keepdim and flattened quantiles after moving the helper."""
    a = torch.randn(shape)
    torch.testing.assert_close(
        _quantile(a, 0.90, dim=dim, keepdim=keepdim), torch.quantile(a, 0.90, dim=dim, keepdim=keepdim)
    )


def test_quantile_large():
    """The legacy interpolation works beyond torch.quantile's input-size limit."""
    # Revisit the workaround if a Torch upgrade lifts this limit.
    a = torch.randn(4096**2 + 1)
    with pytest.raises(RuntimeError):
        torch.quantile(a, 0.90)
    _quantile(a, 0.90)


def tensorrt_resize(x, size):
    """TensorRT LINEAR / HALF_PIXEL resize of FP32 [C,h,w] to [C,H,W], as the engine's final resize."""
    import tensorrt as trt  # type: ignore

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    resize = network.add_resize(network.add_input("x", trt.float32, (1, *x.shape)))
    resize.resize_mode = trt.InterpolationMode.LINEAR
    resize.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
    resize.selector_for_single_pixel = trt.ResizeSelector.FORMULA
    resize.shape = (1, x.shape[0], *size)
    network.mark_output(resize.get_output(0))
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    y = torch.empty((x.shape[0], *size), device=x.device)
    context.set_tensor_address(engine.get_tensor_name(0), x.data_ptr())
    context.set_tensor_address(engine.get_tensor_name(1), y.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return y


def upsample(lowres, size):
    """upsample_logits_out into a fresh [20,H,W] tensor."""
    out = torch.full((lowres.shape[0], *size), torch.nan, device=lowres.device)
    _native.upsample_logits_out(lowres, out)
    return out


# Scale pairs of the engine's resize: production ratio (1024x2048 -> 2160x3840) at a quarter, 2x up, odd, identity,
# 3x down.
RESIZES = [((256, 512), (540, 960)), ((4, 8), (8, 16)), ((3, 5), (12, 11)), ((7, 9), (7, 9)), ((12, 15), (4, 5))]
UPSAMPLE_SHA256 = "8eaa3ea44c73ceda80fb1bf061bea6ff5f1bb2f5f872949093b8966584a3eaba"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("low,size", RESIZES)
def test_upsample_matches_tensorrt_resize(low, size):
    """Bit for bit TensorRT's resize before Blackwell; within 1e-4 on Blackwell, where TensorRT's rounding differs."""
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.rand((20, *low), device="cuda", generator=g) * 1.02
    x[0] = torch.randn(low, device="cuda", generator=g) * 50
    atol = 0 if torch.cuda.get_device_capability() < (10, 0) else 1e-4
    torch.testing.assert_close(upsample(x, size), tensorrt_resize(x, size), rtol=0, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_upsample_hash():
    """The upsampled bits are the same on every GPU, from inputs built with integer arithmetic only."""
    digest = hashlib.sha256()
    # The production ratio at 1/64 scale instead of the 41 MB first case.
    for low, size in [((16, 32), (34, 60))] + RESIZES[1:]:
        i = torch.arange(20 * low[0] * low[1], dtype=torch.int64)
        x = (((i * 2654435761) % 65521) - 32760).float().div(256).view(20, *low)
        digest.update(bytes(upsample(x.cuda(), size).cpu().contiguous().untyped_storage()))
    assert digest.hexdigest() == UPSAMPLE_SHA256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("low,size", RESIZES)
def test_upsample_close_to_float64(low, size):
    """Bilinear with half-pixel centers (align_corners=False), up to FP32 rounding of the source coordinates."""
    x = torch.randn((20, *low), device="cuda", generator=torch.Generator(device="cuda").manual_seed(4))
    expected = F.interpolate(x[None].double(), size=size, mode="bilinear", align_corners=False)[0]
    torch.testing.assert_close(upsample(x, size).double(), expected, rtol=0, atol=1e-3)


def lowres_logits(kind, h, w):
    """Low-resolution logits: real-like smooth class fields or adversarial values."""
    g = torch.Generator(device="cuda").manual_seed(h * w + len(kind))

    def smooth():
        # Non-negative, about [0, 1.02], one dominant class per area, like the engine's resize input.
        coarse = torch.rand((1, 20, h // 32 + 2, w // 32 + 2), device="cuda", generator=g)
        x = F.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=False)[0].clamp_min(0) ** 6
        x = x / x.sum(0, keepdim=True).clamp_min(1e-12) * 1.02
        return x + torch.rand((20, h, w), device="cuda", generator=g) * 1e-4

    special = {"nan": torch.nan, "inf": torch.inf, "neg_inf": -torch.inf}
    if kind == "smooth":
        x = smooth()
    elif kind == "wide":
        x = torch.randn((20, h, w), device="cuda", generator=g) * 50
    elif kind == "int_ties":
        x = torch.randint(-3, 4, (20, h, w), device="cuda", generator=g).float()
    elif kind == "equal":
        x = torch.rand((1, h, w), device="cuda", generator=g).expand(20, h, w).contiguous()
    elif kind == "neg_inf_class0":
        x = smooth()
        x[0] = -torch.inf
    elif kind == "all_neg_inf":
        x = torch.full((20, h, w), -torch.inf, device="cuda")
    elif kind == "sprinkle":
        x = smooth().view(-1)
        for value in special.values():
            x[torch.randint(0, x.numel(), (max(1, x.numel() // 300),), device="cuda", generator=g)] = value
        x = x.view(20, h, w)
    elif kind in special:
        x = smooth()
        x[7, h // 2, w // 3] = special[kind]
    elif kind == "huge":
        x = (torch.rand((20, h, w), device="cuda", generator=g) - 0.5) * 2e30
    elif kind == "tiny_diff":
        x = 1.0 + torch.randint(0, 3, (20, h, w), device="cuda", generator=g).float() * 1e-7
    elif kind == "small_diff":
        x = torch.randint(0, 3, (20, h, w), device="cuda", generator=g).float() * 1e-30
    elif kind == "signed_zero":
        x = torch.where(torch.rand((20, h, w), device="cuda", generator=g) < 0.5, -0.0, 0.0)
    else:
        raise ValueError(kind)
    return x.contiguous()


FUSED_CASES = [
    ("smooth", (1024, 2048), (2160, 3840)),
    ("wide", (1024, 2048), (2160, 3840)),
    ("sprinkle", (1024, 2048), (2160, 3840)),
    ("smooth", (1, 1), (4, 32)),
    ("smooth", (7, 9), (33, 4)),
    ("smooth", (1024, 2048), (1, 128)),
    ("smooth", (128, 256), (64, 128)),
    ("int_ties", (128, 256), (256, 512)),
    ("equal", (128, 256), (270, 480)),
    ("neg_inf_class0", (128, 256), (270, 480)),
    ("all_neg_inf", (128, 256), (270, 480)),
    ("nan", (128, 256), (270, 480)),
    ("inf", (128, 256), (270, 480)),
    ("sprinkle", (128, 256), (128, 256)),
    ("sprinkle", (384, 768), (128, 256)),
    ("huge", (128, 256), (270, 480)),
    ("tiny_diff", (128, 256), (270, 480)),
    ("small_diff", (128, 256), (270, 480)),
    ("signed_zero", (128, 256), (270, 480)),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("nan_threshold", [False, True])
@pytest.mark.parametrize("kind,low,size", FUSED_CASES)
def test_fused_matches_upsample_then_native(kind, low, size, nan_threshold):
    """Fused labels, entropy and mask equal upsample_logits_out followed by the native postprocessing, bit for bit.

    A NaN logit in the taps of output pixel (0, 0) makes the threshold NaN, so no pixel is masked and every label is
    the argmax.
    """
    x = lowres_logits(kind, *low)
    if nan_threshold:
        x[5, int(max(low[0] / size[0] * 0.5 - 0.5, 0)), int(max(low[1] / size[1] * 0.5 - 0.5, 0))] = torch.nan
    full = upsample(x, size)
    expected = [torch.empty(size, device="cuda", dtype=dtype) for dtype in (torch.float32, torch.uint8, torch.bool)]
    _native.mask2former_postprocess_out(full, None, 2, False, *expected)
    actual = [
        torch.full(size, torch.nan, device="cuda"),
        torch.full(size, 0xAB, device="cuda", dtype=torch.uint8),
        torch.ones(size, device="cuda", dtype=torch.bool),
    ]
    _native.mask2former_postprocess_lowres_out(x, 2, *actual)
    entropy, expected_entropy = actual[0], expected[0]
    assert torch.equal(torch.isnan(entropy), torch.isnan(expected_entropy))
    finite = ~torch.isnan(entropy)
    assert torch.equal(entropy.view(torch.int32)[finite], expected_entropy.view(torch.int32)[finite])
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])
    if nan_threshold:
        assert not actual[2].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("size", [(540, 960), (257, 257), (8, 8)])  # fused; odd pixel count; below 128 pixels
@pytest.mark.parametrize("estimate_logits", [False, True])
def test_lowres_postprocess(estimate_logits, size):
    """The low-resolution path returns what the frame-size path returns for the upsampled logits."""
    x = lowres_logits("smooth", 256, 512)
    labels, logits, mask = mask2former_postprocess_lowres(x, size, 3, estimate_logits)
    expected_labels, expected_logits, expected_mask = mask2former_postprocess(upsample(x, size), None, 3, True)
    assert torch.equal(labels, expected_labels)
    assert torch.equal(mask, expected_mask)
    if estimate_logits:
        assert logits is not None
        assert torch.equal(logits, expected_logits)
    else:
        assert logits is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lowres_contract():
    """Inputs outside the native contract are rejected."""
    x = lowres_logits("smooth", 8, 16)
    outputs = [torch.empty((16, 32), device="cuda", dtype=dtype) for dtype in (torch.float32, torch.uint8, torch.bool)]
    _native.mask2former_postprocess_lowres_out(x, 0, *outputs)
    misaligned = torch.empty(x.numel() + 1, device="cuda")[1:].view_as(x).copy_(x)
    for bad in (misaligned, x.transpose(1, 2).contiguous().transpose(1, 2), x[:19].contiguous()):
        with pytest.raises(RuntimeError):
            _native.mask2former_postprocess_lowres_out(bad, 0, *outputs)
    odd = [torch.empty((15, 31), device="cuda", dtype=output.dtype) for output in outputs]
    with pytest.raises(RuntimeError):
        _native.mask2former_postprocess_lowres_out(x, 0, *odd)
    for bad, size in ((x[:19], (16, 32)), (x.transpose(1, 2), (16, 32)), (x.cpu(), (16, 32))):
        with pytest.raises(ValueError):
            mask2former_postprocess_lowres(bad, size, 0, False)
