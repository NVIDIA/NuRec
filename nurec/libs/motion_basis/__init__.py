# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused motion-basis transforms with a first-order CUDA backward."""

import importlib

from functools import cache

import torch


@cache
def _native():
    return importlib.import_module("nurec.libs.motion_basis.libmotion_basis_cc")


@torch.library.custom_op("nurec::motion_basis_transform", mutates_args=())
def _transform(
    positions: torch.Tensor,
    logits: torch.Tensor,
    rotations: torch.Tensor,
    translations: torch.Tensor,
    track_ids: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    query: torch.Tensor,
    return_offsets: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    transformed = torch.empty_like(positions)
    quaternions = positions.new_empty((positions.shape[0], 4))
    _native().transform_forward(
        positions,
        logits,
        rotations,
        translations,
        track_ids,
        starts,
        ends,
        counts,
        offsets,
        query,
        transformed,
        quaternions,
        return_offsets,
    )
    return transformed, quaternions


@_transform.register_fake
def _transform_fake(
    positions, logits, rotations, translations, track_ids, starts, ends, counts, offsets, query, return_offsets
):
    return torch.empty_like(positions), positions.new_empty((positions.shape[0], 4))


@torch.library.custom_op("nurec::motion_basis_transform_backward", mutates_args=())
def _transform_backward(
    positions: torch.Tensor,
    logits: torch.Tensor,
    rotations: torch.Tensor,
    translations: torch.Tensor,
    track_ids: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    query: torch.Tensor,
    grad_positions: torch.Tensor,
    grad_quaternions: torch.Tensor,
    return_offsets: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    grad_input_positions = torch.empty_like(positions)
    grad_logits = torch.empty_like(logits)
    grad_rotations = torch.zeros_like(rotations)
    grad_translations = torch.zeros_like(translations)
    _native().transform_backward(
        positions,
        logits,
        rotations,
        translations,
        track_ids,
        starts,
        ends,
        counts,
        offsets,
        query,
        grad_positions,
        grad_quaternions,
        grad_input_positions,
        grad_logits,
        grad_rotations,
        grad_translations,
        return_offsets,
    )
    return grad_input_positions, grad_logits, grad_rotations, grad_translations


@_transform_backward.register_fake
def _transform_backward_fake(
    positions,
    logits,
    rotations,
    translations,
    track_ids,
    starts,
    ends,
    counts,
    offsets,
    query,
    grad_positions,
    grad_quaternions,
    return_offsets,
):
    return (
        torch.empty_like(positions),
        torch.empty_like(logits),
        torch.empty_like(rotations),
        torch.empty_like(translations),
    )


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-1])
    ctx.return_offsets = inputs[-1]
    ctx.set_materialize_grads(False)


def _transform_autograd(ctx, grad_positions, grad_quaternions):
    inputs = ctx.saved_tensors
    has_position_gradient = grad_positions is not None
    if grad_positions is None:
        grad_positions = torch.zeros_like(inputs[0])
    if grad_quaternions is None:
        grad_quaternions = inputs[0].new_zeros((inputs[0].shape[0], 4))
    grad_input_positions, grad_logits, grad_rotations, grad_translations = _transform_backward(
        *inputs, grad_positions.contiguous(), grad_quaternions.contiguous(), ctx.return_offsets
    )
    if not has_position_gradient:
        # Quaternion offsets have no dependency on positions or translations.
        # Preserve absent gradients so optimizers skip these parameters.
        grad_input_positions = grad_translations = None
    return (
        grad_input_positions,
        grad_logits,
        grad_rotations,
        grad_translations,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_transform.register_autograd(_transform_autograd, setup_context=_setup_context)


def transform_motion_bases(
    positions: torch.Tensor,
    logits: torch.Tensor,
    rotations: torch.Tensor,
    translations: torch.Tensor,
    track_ids: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    query: torch.Tensor,
    *,
    return_offsets: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform Gaussians with softmax-blended, linearly interpolated motion bases.

    All tensor inputs must share one CUDA device. Value tensors are float32, track IDs
    are int32, and all remaining tensors are int64. Noncontiguous inputs are
    accepted and made contiguous as needed; dtypes and devices are not converted.
    N is the number of Gaussians, T tracks, B > 0 bases, and K packed knots.

    Args:
        positions: [N, 3] object-local Gaussian positions.
        logits: [N, B] coefficient logits, softmax-normalized over the bases.
        rotations: [K, B, 6] identity-centered 6D rotations; zero is identity.
        translations: [K, B, 3] object-local translations at each knot and basis.
        track_ids: [N] track indices in [0, T).
        starts: [T] first-knot timestamps in int64 microseconds.
        ends: [T] last-knot timestamps in int64 microseconds, with ends >= starts.
        counts: [T] positive knot counts for each track.
        offsets: [T] first-knot indices into rotations and translations. Track t
            uses the interval [offsets[t], offsets[t] + counts[t]) within [0, K).
            These intervals must be disjoint across tracks.
        query: Scalar [] or per-track [T] timestamps in int64 microseconds.
            Queries clamp to each track's bounds; knots are uniformly spaced
            between those bounds. Zero-duration tracks use their first knot.
        return_offsets: Return transformed positions minus input positions when True.

    Callers must provide valid IDs, ordered timestamp bounds, positive counts,
    and nonnegative offsets with offsets + counts <= K. Shape/dtype checks do
    not fully validate these values; the kernel trusts the packed layout.

    Returns:
        Transformed positions [N, 3] (position offsets if return_offsets=True)
        and XYZW quaternion offsets [N, 4], both float32 on the input device.
        Quaternion offsets are q - [0, 0, 0, 1], so an identity rotation produces zeros.

    Forward and backward use the current CUDA stream for the input device.
    Only first-order gradients for positions, logits, rotations and translations
    are supported. Nonempty backward uses nondeterministic atomic accumulation
    and raises when strict deterministic algorithms are enabled.
    """
    return _transform(
        positions.contiguous(),
        logits.contiguous(),
        rotations.contiguous(),
        translations.contiguous(),
        track_ids.contiguous(),
        starts.contiguous(),
        ends.contiguous(),
        counts.contiguous(),
        offsets.contiguous(),
        query.contiguous(),
        return_offsets,
    )
