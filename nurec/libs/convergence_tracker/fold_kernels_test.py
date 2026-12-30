# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On the GPU (skips without CUDA): the fused fold kernel against a torch fold written out here.

The torch fold is the tracker's (``ConvergenceTracker.fold_contribution`` in nurec/systems/convergence_tracker.py):
``torch.sigmoid`` of the density logits, floating-point radii zeroed outside the mask, ``opacity * radii**2 * visible``
and ``lerp_``. Per case, two layers take the same 50 updates, once through the torch fold and once through
``bindings.fold_layers`` (one launch for both layers). After every update the averages must be bitwise equal (the same
NaN positions, the same bits everywhere else). Cases: 1, 7, 1,000 and 100,003 rows; int32, int64 and float32 radii
(non-finite float radii outside the mask); both branches of torch's lerp (window 4: alpha < 0.5; window 1:
alpha = 0.5); non-finite and extreme density logits. Also: two runs are identical, one call is one launch (the torch
fold's operation count is printed), and the refusals name the tensor (and, for a dtype or a CPU tensor,
NUREC_TRACKER_FOLD=torch).
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torch import Tensor
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from nurec.libs.convergence_tracker import bindings


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fold kernels need a CUDA device")

UPDATES = 50
ROW_COUNTS = (1, 7, 1_000, 100_003)
RADIUS_TYPES = (torch.int32, torch.int64, torch.float32)
WINDOWS = (4, 1)  # alpha 0.159 (torch's small-weight lerp branch) and 0.5 (the other branch)


def device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def alpha_of(window: int) -> float:
    return 1.0 - 2.0 ** (-1.0 / window)


def float_bits(values: Tensor) -> Tensor:
    return values.contiguous().view(torch.int32)


def assert_bitwise(name: str, actual: Tensor, expected: Tensor) -> None:
    same_nan = torch.equal(actual.isnan(), expected.isnan())
    differing = float_bits(actual) != float_bits(expected)
    count = int(differing.sum())
    assert same_nan and count == 0, f"{name}: NaN positions equal {same_nan}, {count} entries differ in bits"


def torch_fold(
    average: Tensor, visible: Tensor, radii: Tensor, density: Tensor, alpha: float, *, mask_radii: bool
) -> None:
    """The tracker's torch fold of one layer, in place."""
    opacity = torch.sigmoid(density)
    if mask_radii:
        radii = torch.where(visible, radii, torch.zeros((), dtype=radii.dtype, device=radii.device))
    contribution = opacity.float() * radii.float().square() * visible
    average.lerp_(contribution, alpha)


def step_inputs(rows: int, radius_type: torch.dtype, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """One update's mask, radii and density logits: float radii non-finite on some rows outside the mask, extreme and
    non-finite logits in the first rows."""
    dev = device()
    visible = torch.rand(rows, generator=generator, device=dev) < 0.6
    if radius_type.is_floating_point:
        radii = 40.0 * torch.rand(rows, generator=generator, device=dev)
        outside = ~visible & (torch.rand(rows, generator=generator, device=dev) < 0.3)
        radii = torch.where(outside, torch.full_like(radii, float("inf")), radii)
    else:
        radii = torch.randint(0, 6, (rows,), generator=generator, device=dev, dtype=radius_type)
    density = 2.0 * torch.randn(rows, generator=generator, device=dev)
    specials = [float("nan"), float("inf"), -float("inf"), 100.0, -100.0, 88.7, -88.7]
    count = min(rows, len(specials))
    density[:count] = torch.tensor(specials[:count], device=dev)
    return visible, radii, density


@pytest.mark.parametrize("radius_type", RADIUS_TYPES)
@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("rows", ROW_COUNTS)
def test_one_launch_folds_two_layers_bitwise_the_torch_fold(rows: int, window: int, radius_type: torch.dtype) -> None:
    generator = torch.Generator(device=device()).manual_seed(2000 + rows + window)
    sizes = (rows, rows // 2 + 1)
    alpha = alpha_of(window)
    mask_radii = radius_type.is_floating_point
    reference = [torch.zeros(size, device=device()) for size in sizes]
    fused = [torch.zeros(size, device=device()) for size in sizes]
    for update in range(1, UPDATES + 1):
        inputs = [step_inputs(size, radius_type, generator) for size in sizes]
        for average, (visible, radii, density) in zip(reference, inputs):
            torch_fold(average, visible, radii, density, alpha, mask_radii=mask_radii)
        bindings.fold_layers(
            [visible for visible, _, _ in inputs],
            [radii for _, radii, _ in inputs],
            [density for _, _, density in inputs],
            fused,
            [alpha, alpha],
            mask_radii=mask_radii,
        )
        for index, (one, other) in enumerate(zip(fused, reference)):
            assert_bitwise(f"layer {index} after update {update}", one, other)
    print(f"{rows} rows, {radius_type}, window {window}: bitwise over {UPDATES} updates")


def test_two_runs_of_the_kernel_are_identical() -> None:
    def run() -> Tensor:
        generator = torch.Generator(device=device()).manual_seed(7)
        average = torch.zeros(10_007, device=device())
        for _ in range(10):
            visible, radii, density = step_inputs(10_007, torch.int32, generator)
            bindings.fold_layers([visible], [radii], [density], [average], [alpha_of(4)], mask_radii=False)
        return average

    assert_bitwise("run 2 against run 1", run(), run())


def device_operations(action: Callable[[], object]) -> list[str]:
    """The device operations (kernels, copies, memsets) one call of ``action`` runs, from torch.profiler."""
    action()  # warm-up: the extension's import and the allocator
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        action()
        torch.cuda.synchronize()
    names = [
        event.name
        for event in prof.events()
        if event.device_type == DeviceType.CUDA and "sync" not in event.name.lower()
    ]
    if not names:
        raise RuntimeError("torch.profiler recorded no CUDA activity (is CUPTI available in this build?)")
    return names


def test_one_call_is_one_launch_and_the_torch_fold_takes_more() -> None:
    rows = 100_003
    generator = torch.Generator(device=device()).manual_seed(11)
    visible, radii, density = step_inputs(rows, torch.int32, generator)
    average = torch.zeros(rows, device=device())

    def kernel() -> None:
        bindings.fold_layers([visible], [radii], [density], [average], [0.1], mask_radii=False)

    def torch_path() -> None:
        torch_fold(average, visible, radii, density, 0.1, mask_radii=False)

    kernel_ops, torch_ops = device_operations(kernel), device_operations(torch_path)
    print(f"device operations per update: kernel {kernel_ops}; torch fold {len(torch_ops)} {sorted(set(torch_ops))}")
    assert len(kernel_ops) == 1 and "tracker_fold_layers_kernel" in kernel_ops[0], kernel_ops
    assert len(torch_ops) > len(kernel_ops)


def test_the_kernel_refuses_what_it_cannot_read_and_names_the_way_out() -> None:
    rows = 8
    generator = torch.Generator(device=device()).manual_seed(3)
    visible, radii, density = step_inputs(rows, torch.int32, generator)
    average = torch.zeros(rows, device=device())

    def fold(**changes: object) -> None:
        inputs: dict[str, object] = {
            "visible": visible,
            "radii": radii,
            "density": density,
            "average": average,
        }
        inputs.update(changes)
        bindings.fold_layers(
            [inputs["visible"]],  # type: ignore[list-item]
            [inputs["radii"]],  # type: ignore[list-item]
            [inputs["density"]],  # type: ignore[list-item]
            [inputs["average"]],  # type: ignore[list-item]
            [0.1],
            mask_radii=False,
        )

    with pytest.raises(RuntimeError, match=r"density_logit must be Float.*NUREC_TRACKER_FOLD=torch"):
        fold(density=density.double())
    with pytest.raises(RuntimeError, match=r"visible must be a CUDA tensor.*NUREC_TRACKER_FOLD=torch"):
        fold(visible=visible.cpu())
    with pytest.raises(RuntimeError, match=r"radii must be int32, int64 or float32.*NUREC_TRACKER_FOLD=torch"):
        fold(radii=radii.to(torch.int16))
    with pytest.raises(RuntimeError, match=r"visible must be Bool"):
        fold(visible=visible.float())
    with pytest.raises(RuntimeError, match=r"contribution average must be contiguous"):
        fold(average=torch.zeros((rows, 2), device=device())[:, 0])
    with pytest.raises(RuntimeError, match=r"radii has shape"):
        fold(radii=radii[:-1])
    with pytest.raises(RuntimeError, match=r"both given \(rendered\) or both None"):
        fold(radii=None)
    with pytest.raises(RuntimeError, match="takes 1 to 8 layers per launch, got 9"):
        bindings.fold_layers(
            [None] * 9,
            [None] * 9,
            [density] * 9,
            [torch.zeros(rows, device=device()) for _ in range(9)],
            [0.1] * 9,
            mask_radii=False,
        )
    assert bindings.fold_max_layers() == 8
    assert not bool(average.any())  # nothing above folded anything
