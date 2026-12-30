# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Masked cross-attention against an fp64 reference, determinism and edge cases."""

import hashlib

import pytest
import torch

from apps.av.aux_gen.mask2former.masked_attention import masked_cross_attention


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def reference(q, k, v, mask):
    """fp64 softmax(q k^T + mask) v; rows with every key masked give zeros."""
    s = torch.einsum("bhqd,bhld->bhql", q.double(), k.double()).masked_fill(mask[:, None], float("-inf"))
    return torch.einsum("bhql,bhld->bhqd", torch.softmax(s, -1).nan_to_num(0.0), v.double())


def inputs(B, L, masked=0.8, score_scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(B, 8, 100, 32, generator=g) * 0.22 * score_scale).half()
    k = (torch.randn(B, 8, L, 32, generator=g) * 1.3).half()
    v = (torch.randn(B, 8, L, 32, generator=g) * 0.86).half()
    mask = torch.rand(B, 100, L, generator=g) < masked
    return [t.cuda() for t in (q, k, v, mask)]


@pytest.mark.parametrize(
    "B,L,masked,score_scale",
    [
        (1, 1, 0.0, 1.0),
        (1, 63, 0.5, 1.0),
        (2, 513, 0.8, 1.0),
        (1, 4096, 0.95, 1.0),
        (1, 4096, 0.5, 30.0),
        (1, 10952, 0.8, 1.0),
    ],
)
def test_matches_fp64_reference(B, L, masked, score_scale):
    q, k, v, mask = inputs(B, L, masked, score_scale)
    mask[..., 0] &= ~mask.all(-1)  # Mask2Former un-masks rows with every key masked
    expected = reference(q, k, v, mask)
    actual = masked_cross_attention(q, k, v, mask)
    torch.testing.assert_close(actual.double(), expected, rtol=4e-3, atol=4e-3)


def test_bit_identical_across_runs_and_streams():
    q, k, v, mask = inputs(1, 10952)
    first = masked_cross_attention(q, k, v, mask)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        second = masked_cross_attention(q, k, v, mask)
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(first.view(torch.int16), second.view(torch.int16))


def test_masked_keys_and_rows():
    q, k, v, mask = inputs(1, 2000, masked=0.7)
    mask[:, ::10] = True
    before = masked_cross_attention(q, k, v, mask)
    assert torch.equal(before[:, :, ::10], torch.zeros_like(before[:, :, ::10]))
    k[..., mask[0, 1].nonzero().squeeze(1), :] += 50
    v[..., mask[0, 1].nonzero().squeeze(1), :] -= 50
    after = masked_cross_attention(q, k, v, mask)
    assert torch.equal(before[:, :, 1], after[:, :, 1])


def test_rejects_invalid_inputs():
    q, k, v, mask = inputs(1, 128)
    with pytest.raises(RuntimeError):
        masked_cross_attention(q.float(), k, v, mask)
    with pytest.raises(RuntimeError):
        masked_cross_attention(q, k, v, mask[:, :50])


def test_zero_keys():
    q, k, v, mask = inputs(1, 0)
    assert torch.equal(masked_cross_attention(q, k, v, mask), torch.zeros_like(q))


# Output bits of a fixed input, identical on every GPU generation.
FIXED_OUTPUT_SHA256 = "1f7a0804608dee1d734c7911e54500167f2248d0bb3b9c428430b270cfa93d34"


def test_fixed_output_bits():
    # Integer RNG scaled by powers of two: the inputs are exact in fp16 and identical on every host.
    g = torch.Generator().manual_seed(0)
    q = (torch.randint(-128, 128, (2, 8, 100, 32), generator=g) / 512).half()
    k = (torch.randint(-128, 128, (2, 8, 3000, 32), generator=g) / 64).half()
    v = (torch.randint(-128, 128, (2, 8, 3000, 32), generator=g) / 128).half()
    mask = torch.randint(0, 10, (2, 100, 3000), generator=g) < 7
    mask[:, ::9] = True
    out = masked_cross_attention(*(t.cuda() for t in (q, k, v, mask)))
    assert hashlib.sha256(bytes(out.cpu().contiguous().untyped_storage())).hexdigest() == FIXED_OUTPUT_SHA256
