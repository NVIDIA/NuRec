# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage and value contracts for inference view reassembly."""

import pytest
import torch

from torch.utils._python_dispatch import TorchDispatchMode

from nurec.utils.tensor_views import cat_views_or_copy, shares_tensor_view, stack_views_or_copy


class NoCopies(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        """Observe tensor operations so the test can detect unexpected allocation or copying."""
        assert func not in (torch.ops.aten.cat.default, torch.ops.aten.stack.default, torch.ops.aten.clone.default)
        return func(*args, **(kwargs or {}))


def test_adjacent_slices_rejoin_without_a_copy_and_preserve_nonzero_offset():
    """Verify adjacent slices rejoin without a copy and preserve nonzero offset."""
    source = torch.arange(80).reshape(20, 4)
    pieces = [source[2:5], source[5:11], source[11:14]]
    with NoCopies():
        joined = cat_views_or_copy(pieces)
    assert shares_tensor_view(joined, source[2:14])
    torch.testing.assert_close(joined, torch.cat(pieces), rtol=0, atol=0)


def test_strided_camera_directions_rejoin_without_a_copy():
    """Verify strided camera directions rejoin without a copy."""
    rays = torch.arange(2 * 3 * 4 * 6).reshape(2, 3, 4, 6)
    pieces = [rays[index].reshape(-1, 6)[:, 3:] for index in range(2)]
    with NoCopies():
        joined = cat_views_or_copy(pieces)
        stacked = stack_views_or_copy(pieces)
    assert joined.stride() == (6, 1)
    assert shares_tensor_view(joined, rays.reshape(-1, 6)[:, 3:])
    torch.testing.assert_close(stacked, torch.stack(pieces), rtol=0, atol=0)


def test_equal_camera_views_stack_without_a_copy():
    """Verify equal camera views stack without a copy."""
    source = torch.arange(5 * 4 * 3).reshape(5, 4, 3)
    pieces = [source[index] for index in (1, 2, 3)]
    with NoCopies():
        stacked = stack_views_or_copy(pieces)
    assert shares_tensor_view(stacked, source[1:4])


@pytest.mark.parametrize("selection", [(1, 0), (0, 2), (0, 0)])
def test_reordered_gapped_or_repeated_slices_copy(selection):
    """Verify reordered gapped or repeated slices copy."""
    source = torch.arange(3 * 4 * 3).reshape(3, 4, 3)
    pieces = [source[index] for index in selection]
    for operation, expected in ((cat_views_or_copy, torch.cat), (stack_views_or_copy, torch.stack)):
        result = operation(pieces)
        torch.testing.assert_close(result, expected(pieces), rtol=0, atol=0)
        assert result.untyped_storage()._cdata != source.untyped_storage()._cdata


def test_independent_allocations_copy():
    """Verify independent allocations copy."""
    pieces = [torch.zeros(3, 4), torch.ones(3, 4)]
    for operation, expected in ((cat_views_or_copy, torch.cat), (stack_views_or_copy, torch.stack)):
        result = operation(pieces)
        torch.testing.assert_close(result, expected(pieces), rtol=0, atol=0)
        assert all(result.untyped_storage()._cdata != piece.untyped_storage()._cdata for piece in pieces)


def test_empty_and_other_dimension_inputs_keep_torch_behavior():
    """Verify empty and other dimension inputs keep torch behavior."""
    pieces = [torch.empty(0, 3), torch.arange(6).reshape(2, 3)]
    torch.testing.assert_close(cat_views_or_copy(pieces), torch.cat(pieces))
    pieces = [torch.arange(12).reshape(3, 4)[:, :2], torch.ones(3, 2)]
    torch.testing.assert_close(cat_views_or_copy(pieces, dim=1), torch.cat(pieces, dim=1))
    # Preserve the installed PyTorch version's exception type and message for empty input.
    with pytest.raises((RuntimeError, ValueError)) as reference:
        torch.cat(())
    with pytest.raises(type(reference.value)) as actual:
        cat_views_or_copy([])
    assert str(actual.value) == str(reference.value)
    with pytest.raises(RuntimeError):
        stack_views_or_copy([torch.ones(2, 3), torch.ones(4, 3)])


def test_differentiable_slices_keep_all_gradient_paths():
    """Verify differentiable slices keep all gradient paths."""
    source = torch.arange(12.0, requires_grad=True)
    pieces = [source[:6].reshape(2, 3), source[6:].reshape(2, 3)]
    for operation in (cat_views_or_copy, stack_views_or_copy):
        source.grad = None
        result = operation(pieces)
        result.sum().backward()
        torch.testing.assert_close(source.grad, torch.ones_like(source))
        assert result.untyped_storage()._cdata != source.untyped_storage()._cdata
    with torch.no_grad(), NoCopies():
        assert cat_views_or_copy(pieces).untyped_storage()._cdata == source.untyped_storage()._cdata


def test_view_identity_includes_offset_shape_stride_and_conjugation():
    """Verify view identity includes offset shape stride and conjugation."""
    source = torch.arange(24.0).reshape(4, 6)
    assert shares_tensor_view(source[1:3], source[1:3])
    assert not shares_tensor_view(source[1:3], source[2:4])
    assert not shares_tensor_view(source, source.clone())
    assert not shares_tensor_view(source, source.view(6, 4))
    complex_source = source.to(torch.complex64)
    assert not shares_tensor_view(complex_source, complex_source.conj())
    assert not shares_tensor_view(torch.empty(0), torch.empty(0))
