# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fakes of the convergence tracker tests (test-only).

``FakeStrategy`` is the MCMC strategy surface the glue reads (its configuration, the three row-listener registries and
the donor counters). ``FakeTrackedSystem`` implements every read of
:class:`~nurec.systems.convergence_tracking.TrackedSystem` over plain tensors on one device, renders gsplat's non-packed
radii with the renderer's per-row reduction in the kept meta, and drives the row events the way the strategy does (the
model's rows change first, then the listeners hear of it).
``CountOps`` counts the device operations of a block; ``assert_bitwise`` compares float32 tensors bit for bit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from nurec.config.model import MCMCStrategyConfig
from nurec.config.systems import ConvergenceTrackerConfig
from nurec.models.gaussians.strategies.mcmc import MCMCAdditionEvent, MCMCRowRelocation
from nurec.systems.convergence_tracking import ConvergenceTracking
from nurec.utils.render_meta_keys import RADII_PER_ROW_KEY


def tracker_config(**overrides: Any) -> ConvergenceTrackerConfig:
    """A small tracker block for the tests: refresh every 2 steps, half-life 4 updates, warm-up 2 steps."""

    block: dict[str, Any] = {"enabled": True, "refresh_steps": 2, "window_steps": 4, "warmup_steps": 2}
    block.update(overrides)
    return ConvergenceTrackerConfig.model_validate(block)


def strategy_config(warmup_cull: Mapping[str, Any] | None = None) -> MCMCStrategyConfig:
    block: dict[str, Any] = {
        "name": "mcmc",
        "relocate": {"start_iteration": 100, "end_iteration": 10_000, "frequency": 100},
        "add": {"start_iteration": 100, "end_iteration": 10_000, "frequency": 100, "max_n_gaussians": 10**8},
        "binom_n_max": 51,
        "opacity_threshold": 0.005,
        "exclude_layer_ids": [],
    }
    if warmup_cull is not None:
        block["warmup_cull"] = dict(warmup_cull)
    return MCMCStrategyConfig.model_validate(block)


class FakeStrategy:
    """The strategy surface the glue uses."""

    def __init__(self, config: MCMCStrategyConfig | None = None) -> None:
        self.config: Any = config or strategy_config()
        self.permutation_listeners: list[Callable[[dict[str, Tensor]], None]] = []
        self.relocation_listeners: list[Callable[[MCMCRowRelocation], None]] = []
        self.addition_listeners: list[Callable[[MCMCAdditionEvent], None]] = []
        self.donor_counts: dict[str, Tensor] = {}

    def donor_exclusion_counts(self) -> dict[str, Tensor]:
        return dict(self.donor_counts)

    def add_row_permutation_listener(self, listener: Callable[[dict[str, Tensor]], None]) -> None:
        self.permutation_listeners.append(listener)

    def add_row_relocation_listener(self, listener: Callable[[MCMCRowRelocation], None]) -> None:
        self.relocation_listeners.append(listener)

    def add_row_addition_listener(self, listener: Callable[[MCMCAdditionEvent], None]) -> None:
        self.addition_listeners.append(listener)

    def permute(self, orders: dict[str, Tensor]) -> None:
        for listener in self.permutation_listeners:
            listener(orders)

    def relocate(self, relocation: MCMCRowRelocation) -> None:
        for listener in self.relocation_listeners:
            listener(relocation)

    def add(self, event: MCMCAdditionEvent) -> None:
        for listener in self.addition_listeners:
            listener(event)


class FakeTrackedSystem:
    """:class:`TrackedSystem` over plain tensors: per layer its density logits (rows, 1), a visibility mask and the
    camera render's meta (gsplat's non-packed radii (1, 1, N, 2) over the rendered layers in render order, and the
    renderer's per-row reduction of them). ``radius_type`` float32 gives float radii, infinite on some rows."""

    def __init__(
        self,
        rows: Mapping[str, int],
        *,
        device: torch.device | str = "cpu",
        seed: int = 0,
        strategy: FakeStrategy | None = None,
        radius_type: torch.dtype = torch.int32,
    ) -> None:
        self.dev = torch.device(device)
        self.generator = torch.Generator(device=self.dev).manual_seed(seed)
        self.densities: dict[str, Tensor] = {}
        for layer, count in rows.items():
            densities = 2.0 * torch.randn(count, 1, generator=self.generator, device=self.dev)
            densities[: max(count // 10, 1)] = -10.0  # dead rows (opacity below the floor)
            self.densities[layer] = densities
        self.rendered: tuple[str, ...] = tuple(rows)
        self.visible: dict[str, Tensor] = {}
        self.meta: dict[str, Tensor] | None = None
        self.radius_type = radius_type
        self.config_block: ConvergenceTrackerConfig | None = None
        self.strategy_object: Any = strategy if strategy is not None else FakeStrategy()
        self.world = 1
        self.keep_meta_requested = False
        self.fixed_camera = False
        self.distillation: dict[str, int] = {}
        self.not_sigmoid: set[str] = set()
        self.absgrad = False
        self.releases = 0
        self.step = 0
        self.logged: list[tuple[str, float]] = []

    # TrackedSystem.
    def tracker_config(self) -> ConvergenceTrackerConfig | None:
        return self.config_block

    def world_size(self) -> int:
        return self.world

    def strategy(self) -> Any:
        return self.strategy_object

    def layer_ids(self) -> tuple[str, ...]:
        return tuple(self.densities)

    def rendered_layer_ids(self) -> tuple[str, ...]:
        return self.rendered

    def layer_rows(self, layer: str) -> int:
        return int(self.densities[layer].shape[0])

    def layer_density_logits(self, layer: str) -> Tensor:
        return self.densities[layer]

    def layer_opacity(self, layer: str) -> Tensor:
        return torch.sigmoid(self.densities[layer])

    def layer_opacity_is_sigmoid(self, layer: str) -> bool:
        return layer not in self.not_sigmoid

    def log_scalar(self, name: str, value: float) -> None:
        self.logged.append((name, value))

    def keep_camera_rendering_meta(self) -> None:
        self.keep_meta_requested = True

    def camera_radii(self) -> Tensor | None:
        return None if self.meta is None else self.meta["radii"]

    def camera_radii_per_row(self) -> Tensor | None:
        return None if self.meta is None else self.meta.get(RADII_PER_ROW_KEY)

    def release_camera_rendering_meta(self) -> None:
        self.releases += 1
        if not self.absgrad:
            self.meta = None

    def fixed_camera_render_enabled(self) -> bool:
        return self.fixed_camera

    def controller_distillation_steps(self) -> dict[str, int]:
        return dict(self.distillation)

    def device(self) -> torch.device:
        return self.dev

    def global_step(self) -> int:
        return self.step

    # Drivers.
    def render(self) -> None:
        """A new camera render over the rendered layers and fresh visibility masks."""
        total = sum(self.layer_rows(layer) for layer in self.rendered)
        if self.radius_type.is_floating_point:
            radii = 20.0 * torch.rand(1, 1, total, 2, generator=self.generator, device=self.dev)
            radii[torch.rand(1, 1, total, 2, generator=self.generator, device=self.dev) < 0.2] = 0.0
            radii[..., 0, :] = float("inf")  # one row's float radius is infinite (masked out when invisible)
        else:
            radii = torch.randint(
                0, 4, (1, 1, total, 2), generator=self.generator, device=self.dev, dtype=self.radius_type
            )
        self.meta = {"radii": radii, RADII_PER_ROW_KEY: radii.amax(dim=-1).reshape(-1)}
        self.visible = {
            layer: torch.rand(self.layer_rows(layer), generator=self.generator, device=self.dev) < 0.7
            for layer in self.rendered
        }

    def optimiser_step(self) -> None:
        for densities in self.densities.values():
            densities.add_(0.1 * torch.randn(densities.shape, generator=self.generator, device=self.dev))

    def replace_rows(self, layer: str, transform: Callable[[Tensor], Tensor]) -> None:
        self.densities[layer] = transform(self.densities[layer])
        if layer in self.visible:
            self.visible[layer] = transform(self.visible[layer])

    def reorder(self, layer: str) -> Tensor:
        """A random reorder of ``layer`` (the checkpoint's sort), told to the strategy's listeners."""
        order = torch.randperm(self.layer_rows(layer), generator=self.generator, device=self.dev)
        self.replace_rows(layer, lambda tensor: tensor[order])
        self.strategy_object.permute({layer: order})
        return order

    def relocate(self, layer: str, step: int, *, drop_share: float = 0.2) -> tuple[Tensor, Tensor]:
        """A relocation of ``layer``: a random share of its rows dropped and as many copies of kept rows appended."""
        rows = self.layer_rows(layer)
        keep = torch.rand(rows, generator=self.generator, device=self.dev) >= drop_share
        sources = torch.nonzero(keep).squeeze(1)[: rows - int(keep.sum())]
        self.replace_rows(layer, lambda tensor: torch.cat([tensor[keep], tensor[sources]]))
        self.strategy_object.relocate(
            MCMCRowRelocation(step=step, keep_by_layer={layer: keep}, appended_sources_by_layer={layer: sources})
        )
        return keep, sources

    def add(self, layers: tuple[str, ...], step: int, parents_per_layer: Mapping[str, list[int]]) -> None:
        """An addition over the pool ``layers``: each layer's children are copies of its listed rows, appended."""
        rows_before = {layer: self.layer_rows(layer) for layer in layers}
        pool: list[int] = []
        start = 0
        for layer in layers:
            parents = list(parents_per_layer.get(layer, []))
            pool += [start + parent for parent in parents]
            if parents:
                index = torch.tensor(parents, dtype=torch.int64, device=self.dev)

                def append_children(tensor: Tensor, index: Tensor = index) -> Tensor:
                    return torch.cat([tensor, tensor[index]])

                self.replace_rows(layer, append_children)
            start += rows_before[layer]
        self.strategy_object.add(
            MCMCAdditionEvent(
                step=step,
                layer_ids=layers,
                rows_before=rows_before,
                parent_indices=torch.tensor(pool, dtype=torch.int64, device=self.dev),
            )
        )


def train_step(
    tracking: ConvergenceTracking,
    system: FakeTrackedSystem,
    step: int,
    *,
    before_fold: Callable[[], None] | None = None,
    strategy_work: Callable[[], None] | None = None,
) -> None:
    """One training step in the system's order: forward (render), the tracker's record, the visibility loop, the
    optimiser step, [checkpoint callbacks], batch end (fold), [the strategy], after the strategy."""
    system.render()
    tracking.before_optimizer_step()
    for layer in system.rendered:
        tracking.note_layer_visibility(layer, system.visible[layer])
    system.optimiser_step()
    system.step = step
    if before_fold is not None:
        before_fold()
    tracking.after_step(step)
    if strategy_work is not None:
        strategy_work()
    tracking.after_strategy(step)


class CountOps(TorchDispatchMode):
    """Counts the aten operations dispatched inside the block (names in ``names``)."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        self.names.append(str(func))
        return func(*args, **(kwargs or {}))

    def __len__(self) -> int:
        return len(self.names)


def float_bits(values: Tensor) -> Tensor:
    return values.contiguous().view(torch.int32)


def assert_bitwise(name: str, actual: Tensor, expected: Tensor) -> None:
    """Float32 tensors with the same bits everywhere, NaN entries included: both paths compute every NaN with the same
    arithmetic, so no NaN payload is exempt."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.float32, name
    same_nan = torch.equal(actual.isnan(), expected.isnan())
    differing = int((float_bits(actual) != float_bits(expected)).sum())
    assert same_nan and differing == 0, f"{name}: NaN positions equal {same_nan}, {differing} entries differ in bits"
