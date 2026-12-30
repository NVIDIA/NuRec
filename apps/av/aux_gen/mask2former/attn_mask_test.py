# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decoder attention mask against an fp64 reference, determinism and edge cases."""

import hashlib

import pytest
import torch

from apps.av.aux_gen.mask2former.attn_mask_testing import attention_mask


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

PRODUCTION = [(148, 296), (74, 148), (37, 74)]  # attention resolutions of the 296x592 mask features


def taps(out: int, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Half-pixel bilinear source indices and weights, in fp32 with one rounding per operation."""
    o = torch.arange(out, dtype=torch.float32)
    s = ((o + 0.5) * torch.tensor(size / out, dtype=torch.float32) - 0.5).clamp(min=0.0)
    i0 = s.long().clamp(max=size - 1)
    i1 = (i0 + 1).clamp(max=size - 1)
    w1 = s - i0.float()
    return i0, i1, 1.0 - w1, w1


def logits(E: torch.Tensor, F: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """fp64 E . bilinear(F) [B,Q,out_h*out_w] with the kernel's fp32 tap weights."""
    y0, y1, wy0, wy1 = (t.to(F.device) for t in taps(out_h, F.shape[2]))
    x0, x1, wx0, wx1 = (t.to(F.device) for t in taps(out_w, F.shape[3]))
    f = F.double()
    top = wx0.double() * f[:, :, y0][..., x0] + wx1.double() * f[:, :, y0][..., x1]
    bot = wx0.double() * f[:, :, y1][..., x0] + wx1.double() * f[:, :, y1][..., x1]
    pooled = wy0.double()[:, None] * top + wy1.double()[:, None] * bot
    return torch.einsum("bqc,bchw->bqhw", E.double(), pooled).flatten(2)


def mask_of(x: torch.Tensor) -> torch.Tensor:
    m = x < 0
    return (m & ~m.all(-1, keepdim=True)).half()


def integer_inputs(B, Q, C, Hf, Wf, seed=0, lo=-4, hi=5):
    """Small integers: with integer downscale factors every pooled value and every sum is exact in fp32."""
    g = torch.Generator().manual_seed(seed)
    E = torch.randint(lo, hi, (B, Q, C), generator=g).half()
    F = torch.randint(lo, hi, (B, C, Hf, Wf), generator=g).half()
    return E.cuda(), F.cuda()


@pytest.mark.parametrize(
    "B,Q,C,Hf,Wf,out_h,out_w",
    [(1, 100, 256, 296, 592, h, w) for h, w in PRODUCTION]
    + [(2, 100, 256, 16, 32, 8, 16), (1, 37, 100, 24, 40, 6, 10), (1, 100, 256, 8, 8, 1, 1), (1, 3, 5, 9, 7, 9, 7)],
)
def test_bitwise_on_exact_inputs(B, Q, C, Hf, Wf, out_h, out_w):
    E, F = integer_inputs(B, Q, C, Hf, Wf)
    assert torch.equal(attention_mask(E, F, out_h, out_w), mask_of(logits(E, F, out_h, out_w)))


def test_packed_taps_fall_back_for_unaligned_features():
    E, F = integer_inputs(1, 3, 3, 2, 592)
    unaligned = F.new_empty(F.numel() + 1)[1:].view_as(F)
    unaligned.copy_(F)
    out_h, out_w = PRODUCTION[0]
    assert F.shape[-1] == 2 * out_w
    assert F.data_ptr() % 4 == 0
    assert unaligned.data_ptr() % 4 != 0
    assert torch.equal(attention_mask(E, unaligned, out_h, out_w), attention_mask(E, F, out_h, out_w))


@pytest.mark.parametrize(
    "Hf,Wf,out_h,out_w", [(75, 121, 38, 61), (3, 5, 2, 3), (37, 74, 74, 148), (296, 592, 148, 296), (12, 12, 5, 7)]
)
def test_matches_fp64_reference(Hf, Wf, out_h, out_w):
    g = torch.Generator().manual_seed(1)
    E = (torch.randn(1, 100, 256, generator=g) * 0.3).half().cuda()
    F = torch.randn(1, 256, Hf, Wf, generator=g).half().cuda()
    x = logits(E, F, out_h, out_w)
    got = attention_mask(E, F, out_h, out_w)
    differ = got != mask_of(x)
    bound = 1e-6 * torch.einsum("bqc,bcl->bql", E.double().abs(), logits_abs_pooled(F, out_h, out_w))
    assert not (differ & (x.abs() > bound)).any()


def logits_abs_pooled(F: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """sum over the taps of |w| |F|, [B,C,out_h*out_w]: scale of each pooled value."""
    eye = torch.eye(F.shape[1], dtype=torch.float16, device=F.device)[None]
    return logits(eye, F.abs(), out_h, out_w)


def test_special_values():
    E, F = integer_inputs(1, 100, 256, 32, 64)
    F[0, 1, 0, 0] = float("nan")
    F[0, 2, 5, 5] = float("inf")
    F[0, 3, 7, 7] = float("-inf")
    F[0, 5, 11, 11] = 65504
    F[0, 6, 13, 13] = -65504
    E[0, 3, 1] = float("nan")
    E[0, 4, 7] = float("inf")
    assert torch.equal(attention_mask(E, F, 16, 32), mask_of(logits(E, F, 16, 32)))


def test_zero_logits_and_fully_masked_rows():
    E, F = integer_inputs(1, 100, 256, 32, 64)
    E[0, :3] = 0
    E[0, 1, 0] = -1
    F[0, 0] = 1  # row 1: every logit is -1, so the row is cleared
    E[0, 2, 6] = -1
    F[0, 6] = 1
    F[0, 6, :2, :2] = 0  # row 2: logit -0 at p 0, unmasked; -1 elsewhere
    got = attention_mask(E, F, 16, 32)
    assert torch.equal(got, mask_of(logits(E, F, 16, 32)))
    assert not got[0, 0].any() and not got[0, 1].any()
    assert got[0, 2, 0] == 0 and got[0, 2, 1:].all()


def test_ten_percent_fully_masked_rows():
    E, F = integer_inputs(1, 100, 256, 32, 64, lo=1, hi=4)
    E[0, ::10] = -E[0, ::10]
    got = attention_mask(E, F, 16, 32)
    assert torch.equal(got, mask_of(logits(E, F, 16, 32)))
    assert not got.any()


def test_bit_identical_across_runs_and_streams():
    E, F = integer_inputs(1, 100, 256, 296, 592, lo=-300, hi=300)
    first = attention_mask(E, F, 74, 148)
    for stream in (torch.cuda.Stream(), torch.cuda.Stream()):
        with torch.cuda.stream(stream):
            again = attention_mask(E, F, 74, 148)
        stream.synchronize()
        assert torch.equal(again, first)


def test_rejects_invalid_inputs():
    E, F = integer_inputs(1, 4, 8, 4, 4)
    with pytest.raises(RuntimeError):
        attention_mask(E.float(), F, 2, 2)
    with pytest.raises(RuntimeError):
        attention_mask(E, F[:, :4], 2, 2)
    with pytest.raises(RuntimeError):
        attention_mask(E, F[:, :, :0].contiguous(), 2, 2)
    with pytest.raises(RuntimeError):
        attention_mask(torch.zeros(1, 65536, 1, dtype=torch.float16, device="cuda"), F[:, :1].contiguous(), 2, 2)


@pytest.mark.parametrize("out_h,out_w", PRODUCTION)
def test_fixed_output_bits(out_h, out_w):
    """Pins the result across GPUs and builds: any change in pooling or summation order changes the hash."""
    g = torch.Generator().manual_seed(7)
    E = (torch.randint(-2048, 2048, (1, 100, 256), generator=g).float() / 4096).half().cuda()
    F = (torch.randint(-2048, 2048, (1, 256, 296, 592), generator=g).float() / 1024).half().cuda()
    digest = hashlib.sha256(bytes(attention_mask(E, F, out_h, out_w).cpu().contiguous().untyped_storage())).hexdigest()
    assert digest == FIXED[(out_h, out_w)]


FIXED = {
    (148, 296): "85be7679f2b20c9e9ffc546415c40ca3c09f127d60a205a80912e6e953797e83",
    (74, 148): "3a4b8f339b0d0ed06e3aed26446d2dd5936ee74f40bc0b9286ad4c08c5b4bddd",
    (37, 74): "0b2eebc7d63cfe4072ee61b7ed93cefea981b84b3046529216cf5bb059da5ad3",
}
