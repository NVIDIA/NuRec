# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging

from abc import abstractmethod
from collections.abc import Sequence
from typing import Any, List, Type, TypeVar

import ppisp as ppisp_lib  # type: ignore[import-not-found]
import torch
import torch.nn as nn

from ppisp import PPISP as PPISPModule  # type: ignore[import-not-found]
from ppisp import PPISPConfig  # type: ignore[import-not-found]

from nurec.config.model import (
    BasePostProcessingConfig,
    BilateralGridPostProcessingConfig,
    DINOv2PEPostProcessingConfig,
    PPISPPostProcessingConfig,
    PPISPTemporalFilterConfig,
)
from nurec.config.trainer import TrainerConfig
from nurec.models.base import BaseModel
from nurec.models.nn_extensions import module_call_type
from nurec.models.post_processings.bilateral_grid.bilateral_grid import BilateralGrid
from nurec.models.post_processings.bilateral_grid.bilateral_grid_cuda import BilateralGridCUDA
from nurec.models.post_processings.ppisp_legacy import PPISPLegacy
from nurec.utils.batch import DataAndRenderingBatch, RectSubsampled
from nurec.utils.misc import unpack_optional
from nurec.utils.optim import OptimizerLRSchedulerConfig, configure_optimizers
from nurec.utils.ppisp_temporal_filter import temporal_filter_per_frame_params
from nurec.utils.prober import get_global_prober
from nurec.utils.types import ExtraSignal, GaussiansCompositeReturn


logger = logging.getLogger(__name__)


# Use the global prober instance
prober = get_global_prober()


# ---------------------------------------------------------------------------
# PPISP version detection
# ---------------------------------------------------------------------------

PPISP_VERSION_LEGACY = "legacy"
"""Sentinel value indicating the old in-tree PPISP implementation (no version stored in checkpoint)."""


def detect_ppisp_version(
    ppisp_post_processing: "PPISPLegacyPostProcessing | PPISPPostProcessing",
) -> str:
    """Return the PPISP version string for a loaded PPISP post-processing module.

    Returns ``PPISP_VERSION_LEGACY`` for old checkpoints that have no version
    metadata, or the library version string (e.g. ``"1.0.1"``) for new ones.
    """
    return ppisp_post_processing._ppisp_version


class BasePostProcessing(BaseModel):
    variants: dict[str, Type[BasePostProcessing]] = {}
    config: BasePostProcessingConfig  # type: ignore[assignment] # Override type annotation from BaseModel

    def __init__(
        self,
        config: BasePostProcessingConfig,
        trainer_config: TrainerConfig,
        n_training_frames_per_camera: List[int],
        n_training_frames_per_lidar: List[int],
    ):
        super().__init__(config.to_dictconfig())
        self.config = config  # type: ignore[assignment] # Override with typed config
        self.trainer_config = trainer_config
        logger.info(f"{self.__call__.__name__}/n_training_frames_per_camera: {n_training_frames_per_camera}")
        logger.info(f"{self.__call__.__name__}/n_training_frames_per_lidar: {n_training_frames_per_lidar}")

    @classmethod
    def factory(
        cls,
        name: str,
        config: BasePostProcessingConfig,
        trainer_config: TrainerConfig,
        n_training_frames_per_camera: List[int],
        n_training_frames_per_lidar: List[int],
    ) -> BasePostProcessing:
        if name not in cls.variants:
            raise ValueError(f"Unknown variant: {name}")
        variant_class = cls.variants[name]
        return variant_class(
            config=config,
            trainer_config=trainer_config,
            n_training_frames_per_camera=n_training_frames_per_camera,
            n_training_frames_per_lidar=n_training_frames_per_lidar,
        )

    @classmethod
    def register_variant(cls, name: str, variant: Type[BasePostProcessing]) -> None:
        cls.variants[name] = variant

    @abstractmethod
    def forward_batched(
        self,
        results: GaussiansCompositeReturn,
        pixel_coords: torch.Tensor,  # [N, 2] pixel center coordinates in original sensor space
        resolutions: Sequence[tuple[int, int]],  # per view: (width, height) of the original sensor
        training_frame_idxs: Sequence[int],  # per view
        unique_sensor_idxs: Sequence[int],  # per view
        rows_per_view: int | Sequence[int],
        global_step: int = 0,
    ) -> None:
        """Post-process the camera views of ``results.rendered_cam`` in place.

        The per-ray tensors hold the views in input order. Pass an integer for equal-size views
        or a sequence with one row count per view for different crop sizes.
        """
        raise NotImplementedError

    def forward(
        self,
        results: GaussiansCompositeReturn,
        rays: torch.Tensor | None = None,  # [N, 6]
        pixel_coords: torch.Tensor | None = None,  # [N, 2] pixel center coordinates in original sensor space
        resolution: tuple[int, int] | None = None,  # (width, height) of the original sensor
        training_frame_idx: int | None = None,
        unique_sensor_idx: int | None = None,
        global_step: int = 0,
    ) -> None:
        """Post-process one camera view: ``forward_batched`` with one view."""
        if rays is None:
            return
        assert pixel_coords is not None, f"{self.__class__.__name__} requires pixel_coords"
        assert resolution is not None, f"{self.__class__.__name__} requires resolution"
        self.forward_batched(
            results,
            pixel_coords=pixel_coords,
            resolutions=[resolution],
            # An index that is None gives an empty list. Only a post-processing that reads the index fails.
            training_frame_idxs=[] if training_frame_idx is None else [training_frame_idx],
            unique_sensor_idxs=[] if unique_sensor_idx is None else [unique_sensor_idx],
            rows_per_view=pixel_coords.shape[0],
            global_step=global_step,
        )

    __call__ = module_call_type(forward)


def _divide_per_view(
    values: torch.Tensor, divisors: Sequence[tuple[int, int]], rows_per_view: int | Sequence[int]
) -> torch.Tensor:  # [N, 2]
    """Divide the ``(x, y)`` rows of each view by the ``(x, y)`` divisor of that view."""
    divisor = torch.tensor(divisors, dtype=values.dtype)  # [B, 2]
    if values.is_cuda:
        divisor = divisor.pin_memory()  # the copy from pinned memory does not block the host
    divisor = divisor.to(values.device, non_blocking=True)
    if not isinstance(rows_per_view, int):
        return torch.cat(
            [part / scale for part, scale in zip(values.split(tuple(rows_per_view)), divisor.unbind(), strict=True)]
        )
    return (values.reshape(len(divisors), rows_per_view, 2) / divisor[:, None]).reshape(-1, 2)


def _repeat_per_row(
    indices: Sequence[int], rows_per_view: int | Sequence[int], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:  # [N]
    """One index per row: the index of each view, repeated over the rows of the view."""
    if not isinstance(rows_per_view, int):
        per_row = torch.empty(sum(rows_per_view), dtype=dtype, device=device)
        for part, index in zip(per_row.split(tuple(rows_per_view)), indices, strict=True):
            part.fill_(index)
        return per_row
    per_row = torch.empty(len(indices), rows_per_view, dtype=dtype, device=device)
    for view, index in enumerate(indices):
        per_row[view].fill_(index)  # on the device: no copy from the host
    return per_row.view(-1)


class DinoV2PEPostProcessing(BasePostProcessing):
    """
    Positional embedding post-processing for DINOv2.
    """

    config: DINOv2PEPostProcessingConfig

    def __init__(
        self,
        config: DINOv2PEPostProcessingConfig,
        trainer_config: TrainerConfig,
        n_training_frames_per_camera: List[int],
        n_training_frames_per_lidar: List[int],
    ):
        super().__init__(config, trainer_config, n_training_frames_per_camera, n_training_frames_per_lidar)

        # Globally-shared post-processing for all cameras.
        self.n_dims = int(config.n_dims)
        self.learnable_pe_map = nn.Parameter(
            0.05
            * torch.randn(
                1,
                self.n_dims // 2,
                self.config.pe_height,
                self.config.pe_width,
            ),
            requires_grad=True,
        )
        # positional embedding head to decode the PE map to create some correalation.
        self.pe_head = nn.Sequential(
            nn.Conv2d(self.n_dims // 2, self.n_dims, 1),
        )

    def forward(
        self,
        results: GaussiansCompositeReturn,
        rays: torch.Tensor | None = None,  # [N, 6]
        pixel_coords: torch.Tensor | None = None,  # [N, 2]
        resolution: tuple[int, int] | None = None,  # (width, height)
        training_frame_idx: int | None = None,
        unique_sensor_idx: int | None = None,
        global_step: int = 0,
    ) -> None:
        # A call without dinov2_feats needs no pixel_coords and no resolution, so it must end before
        # the base class asserts on them.
        if self._extras_with_dinov2_feats(results) is not None:
            super().forward(results, rays, pixel_coords, resolution, training_frame_idx, unique_sensor_idx, global_step)

    def _extras_with_dinov2_feats(self, results: GaussiansCompositeReturn) -> ExtraSignal | None:
        """Return the extra ray signals that hold ``dinov2_feats``, or ``None`` if there are none."""
        if not self.training and self.config.test_no_pe_map:
            return None

        rendered_cam = results.rendered_cam
        if rendered_cam is None or rendered_cam.extra_ray_signals is None:
            assert not self.training, (
                f"[{self.__class__.__name__}] extra_ray_signals is None during training; "
                f"expected populated by the rasterizer."
            )
            return None
        extras = rendered_cam.extra_ray_signals
        if extras.dinov2_feats is None:
            # Training: the rasterizer must produce dinov2_feats; a None means a
            # real misconfiguration and we want to fail loudly. Inference: the
            # override defaults can legitimately disable the producing gate.
            assert not self.training, (
                f"[{self.__class__.__name__}] extra_ray_signals.dinov2_feats is None "
                f"during training; expected populated by the rasterizer."
            )
            return None
        return extras

    def forward_batched(
        self,
        results: GaussiansCompositeReturn,
        pixel_coords: torch.Tensor,  # [N, 2]
        resolutions: Sequence[tuple[int, int]],  # per view (width, height)
        training_frame_idxs: Sequence[int],
        unique_sensor_idxs: Sequence[int],
        rows_per_view: int | Sequence[int],
        global_step: int = 0,
    ) -> None:
        extras = self._extras_with_dinov2_feats(results)
        if extras is not None:
            # Normalize pixel_coords to [0, 1] range, then to [-1, 1] for grid_sample
            coords_normalized = _divide_per_view(pixel_coords, resolutions, rows_per_view)

            pe_map = self.pe_head(self.learnable_pe_map)
            pe_ray = (
                (
                    torch.nn.functional.grid_sample(
                        pe_map,
                        coords_normalized.reshape(1, 1, -1, 2) * 2 - 1,
                        align_corners=False,
                        mode="bilinear",
                        padding_mode="border",
                    )
                )
                .squeeze(2)
                .squeeze(0)
                .permute(1, 0)
            )

            extras.dinov2_feats = unpack_optional(extras.dinov2_feats) + pe_ray


BasePostProcessing.register_variant("dinov2-pe-post-processing", DinoV2PEPostProcessing)


def create_bilateral_grid(config: BilateralGridPostProcessingConfig, n_frames: int):
    logger.info(f"Creating bilateral grid with {n_frames} frames")
    use_cuda = getattr(config, "use_cuda", True)
    CurrentBilateralGrid = BilateralGridCUDA if use_cuda else BilateralGrid
    return CurrentBilateralGrid(
        n_frames,
        config.width,
        config.height,
        config.depth,
        getattr(config, "enable_gridsize1_optimization", True),
    )


class BilateralGridPerFrame(BasePostProcessing):
    """
    Implementation of "Bilateral Guided Radiance Field Processing (Bilarf)".
    This approach follows the published work and learns one bilateral grid per frame.
    """

    config: BilateralGridPostProcessingConfig

    def __init__(
        self,
        config: BilateralGridPostProcessingConfig,
        trainer_config: TrainerConfig,
        n_training_frames_per_camera: List[int],
        n_training_frames_per_lidar: List[int],
    ):
        super().__init__(config, trainer_config, n_training_frames_per_camera, n_training_frames_per_lidar)

        self.bilateral_grid = create_bilateral_grid(self.config, sum(n_training_frames_per_camera))

        # This is used so that we don't apply temporal variation loss across frames belonging to different cameras
        self.same_camera_as_next_frame = nn.Buffer(
            torch.ones(sum(n_training_frames_per_camera) - 1, dtype=torch.bool), persistent=False
        )
        offset = 0
        for camera_n_frames in n_training_frames_per_camera[:-1]:
            self.same_camera_as_next_frame[offset + camera_n_frames - 1] = 0
            offset += camera_n_frames

    def forward_batched(
        self,
        results: GaussiansCompositeReturn,
        pixel_coords: torch.Tensor,  # [N, 2]
        resolutions: Sequence[tuple[int, int]],  # per view (width, height)
        training_frame_idxs: Sequence[int],
        unique_sensor_idxs: Sequence[int],
        rows_per_view: int | Sequence[int],
        global_step: int = 0,
    ) -> None:
        assert results.rendered_cam is not None, "rendered_cam should not be None if rays is not None"
        if results.rendered_cam.rgb is None:
            return
        assert len(training_frame_idxs) == len(resolutions), (
            f"{type(self).__name__} requires training_frame_idx per view"
        )
        rgb = unpack_optional(results.rendered_cam.rgb)

        for training_frame_idx in training_frame_idxs:
            assert training_frame_idx == -1 or 0 <= training_frame_idx < self.bilateral_grid.num_grids, (
                f"training_frame_idx={training_frame_idx} out of valid range "
                f"[-1, 0..{self.bilateral_grid.num_grids - 1}] (num_frames={self.bilateral_grid.num_grids})"
            )

        # Bilateral grids need [0, 1] normalized coordinates (align_corners=True convention).
        # pixel_coords are pixel centers (k + 0.5), so subtract 0.5 and divide by (size - 1)
        # to map the first pixel center to 0 and the last to 1.
        coords_xy = _divide_per_view(pixel_coords - 0.5, [(w - 1, h - 1) for w, h in resolutions], rows_per_view)

        frame_idcs = _repeat_per_row(training_frame_idxs, rows_per_view, torch.int32, rgb.device)
        # The kernel reads the three tensors row by row and does not check their sizes.
        assert rgb.shape[0] == coords_xy.shape[0] == frame_idcs.shape[0]
        results.rendered_cam.rgb = self.bilateral_grid(rgb, coords_xy, frame_idcs)

        if (
            prober_result := prober(
                global_step,
                "bilateral_grid_per_frame",
                rgb=rgb,
                coords_xy=coords_xy,
                grid_idcs=frame_idcs,
                bilateral_grid=self.bilateral_grid.grid,
                output_rgb_grad=results.rendered_cam.rgb,
            )
        ) is not None:
            # Connect the gradient probing to the rest of the computation graph
            (results.rendered_cam.rgb,) = prober_result

    def configure_optimizers(self, name_prefix: str = "") -> List[OptimizerLRSchedulerConfig]:
        return configure_optimizers(self.config.to_dictconfig(), self.trainer_config, self, name_prefix)


BasePostProcessing.register_variant("bilateral-grid-per-frame", BilateralGridPerFrame)


class BilateralGridPerCamera(BasePostProcessing):
    """
    Learn one bilateral grid per camera.
    """

    config: BilateralGridPostProcessingConfig

    def __init__(
        self,
        config: BilateralGridPostProcessingConfig,
        trainer_config: TrainerConfig,
        n_training_frames_per_camera: List[int],
        n_training_frames_per_lidar: List[int],
    ):
        super().__init__(config, trainer_config, n_training_frames_per_camera, n_training_frames_per_lidar)

        self.num_cameras = len(n_training_frames_per_camera)
        if self.num_cameras == 1:
            logger.warning(
                "Single camera training with per-camera bilateral grids may reduce quality! It's recommended to disable per-camera bilateral grids in this configuration."
            )

        self.bilateral_grid = create_bilateral_grid(self.config, self.num_cameras)

    def forward_batched(
        self,
        results: GaussiansCompositeReturn,
        pixel_coords: torch.Tensor,  # [N, 2]
        resolutions: Sequence[tuple[int, int]],  # per view (width, height)
        training_frame_idxs: Sequence[int],
        unique_sensor_idxs: Sequence[int],
        rows_per_view: int | Sequence[int],
        global_step: int = 0,
    ) -> None:
        assert results.rendered_cam is not None, "rendered_cam should not be None if rays_cam is not None"
        if results.rendered_cam.rgb is None:
            return
        assert len(unique_sensor_idxs) == len(resolutions), f"{type(self).__name__} requires unique_sensor_idx per view"
        rgb = unpack_optional(results.rendered_cam.rgb)

        for unique_sensor_idx in unique_sensor_idxs:
            assert unique_sensor_idx < self.num_cameras, "Camera indices out of bounds"

        # Bilateral grids need [0, 1] normalized coordinates (align_corners=True convention).
        # pixel_coords are pixel centers (k + 0.5), so subtract 0.5 and divide by (size - 1)
        # to map the first pixel center to 0 and the last to 1.
        coords_xy = _divide_per_view(pixel_coords - 0.5, [(w - 1, h - 1) for w, h in resolutions], rows_per_view)

        sensor_idcs = _repeat_per_row(unique_sensor_idxs, rows_per_view, torch.int32, rgb.device)
        # The kernel reads the three tensors row by row and does not check their sizes.
        assert rgb.shape[0] == coords_xy.shape[0] == sensor_idcs.shape[0]
        transformed_rgb = self.bilateral_grid(rgb, coords_xy, sensor_idcs)
        results.rendered_cam.rgb = transformed_rgb

        if (
            prober_result := prober(
                global_step,
                "bilateral_grid_per_camera",
                rgb=rgb,
                coords_xy=coords_xy,
                grid_idcs=sensor_idcs,
                bilateral_grid=self.bilateral_grid.grid,
                output_rgb_grad=results.rendered_cam.rgb,
            )
        ) is not None:
            # Connect the gradient probing to the rest of the computation graph
            (results.rendered_cam.rgb,) = prober_result

    def configure_optimizers(self, name_prefix: str = "") -> List[OptimizerLRSchedulerConfig]:
        return configure_optimizers(self.config.to_dictconfig(), self.trainer_config, self, name_prefix)


BasePostProcessing.register_variant("bilateral-grid-per-camera", BilateralGridPerCamera)

BilateralGridT = TypeVar("BilateralGridT", BilateralGridPerFrame, BilateralGridPerCamera)


# ppisp_legacy is intentionally retained: it is the target of the
# 26.5.58->26.5.59 checkpoint upgrade (upgrade_config_2605_58_to_2605_59_rename_ppisp_to_ppisp_legacy)
# and has live consumers in nurec/models. Removing NRend does not unblock deleting it.
class PPISPLegacyPostProcessing(BasePostProcessing):
    """
    Legacy PPISP post-processing module (render-only).

    Uses the old in-tree Slang-kernel PPISP implementation for rendering
    backwards compatibility with old checkpoints. Training is not supported.
    """

    def __init__(
        self,
        config: BasePostProcessingConfig,
        trainer_config: TrainerConfig,
        n_training_frames_per_camera: list[int],
        n_training_frames_per_lidar: list[int],
    ):
        super().__init__(config, trainer_config, n_training_frames_per_camera, n_training_frames_per_lidar)

        self.num_cameras = len(n_training_frames_per_camera)
        self.num_frames = sum(n_training_frames_per_camera)

        self.ppisp = PPISPLegacy(self.device, n_training_frames_per_camera, self.num_cameras, self.num_frames)

        # Version tracking
        self._ppisp_version: str = PPISP_VERSION_LEGACY

    def forward_batched(
        self,
        results: GaussiansCompositeReturn,
        pixel_coords: torch.Tensor,  # [N, 2]
        resolutions: Sequence[tuple[int, int]],  # per view (width, height)
        training_frame_idxs: Sequence[int],
        unique_sensor_idxs: Sequence[int],
        rows_per_view: int | Sequence[int],
        global_step: int = 0,
    ) -> None:
        assert results.rendered_cam is not None, "rendered_cam should not be None if rays_cam is not None"
        if results.rendered_cam.rgb is None:
            return
        assert len(training_frame_idxs) == len(resolutions), (
            f"{type(self).__name__} requires training_frame_idx per view"
        )
        assert len(unique_sensor_idxs) == len(resolutions), f"{type(self).__name__} requires unique_sensor_idx per view"
        rgb = unpack_optional(results.rendered_cam.rgb)

        # Legacy PPISP Slang kernel expects [0, 1] normalized coords (divide by size-1).
        # This matches the old convention trained checkpoints were optimized with.
        coords_xy = _divide_per_view(pixel_coords, [(w - 1, h - 1) for w, h in resolutions], rows_per_view)

        for unique_sensor_idx in unique_sensor_idxs:
            assert unique_sensor_idx == -1 or 0 <= unique_sensor_idx < self.num_cameras, (
                f"unique_sensor_idx={unique_sensor_idx} out of valid range "
                f"[-1, 0..{self.num_cameras - 1}] (num_cameras={self.num_cameras})"
            )
        unique_camera_idcs = _repeat_per_row(unique_sensor_idxs, rows_per_view, torch.int16, rgb.device)

        for training_frame_idx in training_frame_idxs:
            assert training_frame_idx == -1 or 0 <= training_frame_idx < self.num_frames, (
                f"training_frame_idx={training_frame_idx} out of valid range "
                f"[-1, 0..{self.num_frames - 1}] (num_frames={self.num_frames})"
            )
        frame_idcs = _repeat_per_row(training_frame_idxs, rows_per_view, torch.int32, rgb.device)

        # The backward kernel adds the parameter gradients of a warp (32 rows) to the camera and the
        # frame of the first row of the warp. They are exact only if no warp holds rows of two views.
        if len(resolutions) > 1 and torch.is_grad_enabled():
            aligned = (
                rows_per_view % 32 == 0
                if isinstance(rows_per_view, int)
                else all(count % 32 == 0 for count in rows_per_view[:-1])
            )
            assert aligned or not any(p.requires_grad for p in self.ppisp.parameters()), (
                "Legacy PPISP parameter gradients require warp-aligned view boundaries"
            )

        transformed_rgb = self.ppisp(rgb, coords_xy, unique_camera_idcs, frame_idcs)
        results.rendered_cam.rgb = transformed_rgb

    def get_extra_state(self) -> dict[str, Any]:
        return {"ppisp_version": self._ppisp_version}

    def set_extra_state(self, state: dict[str, Any] | None) -> None:
        if state is not None and "ppisp_version" in state:
            self._ppisp_version = state["ppisp_version"]
        else:
            self._ppisp_version = PPISP_VERSION_LEGACY

    def configure_optimizers(self, name_prefix: str = "") -> List[OptimizerLRSchedulerConfig]:
        raise RuntimeError(
            "Training with legacy PPISP is not supported. Legacy PPISP is render-only "
            "for backwards compatibility with old checkpoints. Use the new PPISP library "
            "for training."
        )


BasePostProcessing.register_variant("ppisp-post-processing-legacy", PPISPLegacyPostProcessing)


class PPISPPostProcessing(BasePostProcessing):
    """Post-processing module wrapping the new PPISP library.

    Supports both training and rendering.  Delegates to ``ppisp.PPISP`` for the
    ISP pipeline, optimizer/scheduler creation, and regularization loss.
    """

    config: PPISPPostProcessingConfig

    def __init__(
        self,
        config: PPISPPostProcessingConfig,
        trainer_config: TrainerConfig,
        n_training_frames_per_camera: list[int],
        n_training_frames_per_lidar: list[int],
    ):
        super().__init__(config, trainer_config, n_training_frames_per_camera, n_training_frames_per_lidar)

        self.num_cameras = len(n_training_frames_per_camera)
        self.num_frames = sum(n_training_frames_per_camera)
        # Per-camera training frame counts: the per-frame parameters hold the training frames camera by camera, each
        # camera's frames in time order (NCOREDataSource.setup_training_frame_mapping), which the temporal filter needs.
        self.n_training_frames_per_camera: list[int] = [int(n) for n in n_training_frames_per_camera]

        self.ppisp = PPISPModule(
            num_cameras=self.num_cameras,
            num_frames=self.num_frames,
            config=self._to_ppisp_config(),
        )

        # Version tracking: store the library version
        self._ppisp_version: str = ppisp_lib.__version__

        # One-shot temporal filter of the per-frame parameters (config.temporal_filter; None never filters), applied by
        # the system after an optimizer update (apply_due_temporal_filter). The completed update count it last ran at
        # goes into the checkpoint's extra state, so a resumed run does not filter twice.
        self._temporal_filter: PPISPTemporalFilterConfig | None = config.temporal_filter
        self._temporal_filter_last_step: int | None = None

    def _to_ppisp_config(self) -> PPISPConfig:
        """Convert NuRec's pydantic config to the library's PPISPConfig."""
        cfg = self.config
        return PPISPConfig(
            use_controller=cfg.use_controller,
            controller_distillation=cfg.controller_distillation,
            controller_activation_ratio=cfg.controller_activation_ratio,
            exposure_mean=cfg.exposure_mean,
            vig_center=cfg.vig_center,
            vig_channel=cfg.vig_channel,
            vig_non_pos=cfg.vig_non_pos,
            color_mean=cfg.color_mean,
            crf_channel=cfg.crf_channel,
            ppisp_lr=cfg.ppisp_lr,
            ppisp_eps=cfg.ppisp_eps,
            ppisp_betas=cfg.ppisp_betas,
            controller_lr=cfg.controller_lr,
            controller_eps=cfg.controller_eps,
            controller_betas=cfg.controller_betas,
            scheduler_type=cfg.scheduler_type,
            scheduler_base_lr=cfg.scheduler_base_lr,
            scheduler_warmup_steps=cfg.scheduler_warmup_steps,
            scheduler_start_factor=cfg.scheduler_start_factor,
            scheduler_decay_max_steps=cfg.scheduler_decay_max_steps,
            scheduler_final_factor=cfg.scheduler_final_factor,
        )

    def forward_batched(
        self,
        results: GaussiansCompositeReturn,
        pixel_coords: torch.Tensor,  # [N, 2]
        resolutions: Sequence[tuple[int, int]],  # per view (width, height)
        training_frame_idxs: Sequence[int],
        unique_sensor_idxs: Sequence[int],
        rows_per_view: int | Sequence[int],
        global_step: int = 0,
    ) -> None:
        assert results.rendered_cam is not None, "rendered_cam should not be None if rays_cam is not None"
        if results.rendered_cam.rgb is None:
            return
        assert len(training_frame_idxs) == len(resolutions), (
            f"{type(self).__name__} requires training_frame_idx per view"
        )
        assert len(unique_sensor_idxs) == len(resolutions), f"{type(self).__name__} requires unique_sensor_idx per view"
        rgb = unpack_optional(results.rendered_cam.rgb)

        # The library applies one camera and one frame per call: one call per view.
        transformed_rgbs = []
        sizes = rows_per_view if isinstance(rows_per_view, int) else tuple(rows_per_view)
        for view_rgb, view_pixel_coords, resolution, unique_sensor_idx, training_frame_idx in zip(
            # One view: rgb without a split, so that the graph gets no extra node.
            (rgb,) if len(resolutions) == 1 else rgb.split(sizes),
            pixel_coords.split(sizes),
            resolutions,
            unique_sensor_idxs,
            training_frame_idxs,
            strict=True,
        ):
            assert 0 <= unique_sensor_idx < self.num_cameras, (
                f"unique_sensor_idx={unique_sensor_idx} out of valid range "
                f"[0..{self.num_cameras - 1}] (num_cameras={self.num_cameras})"
            )

            assert training_frame_idx == -1 or (0 <= training_frame_idx < self.num_frames), (
                f"training_frame_idx={training_frame_idx} out of valid range "
                f"[-1, 0..{self.num_frames - 1}] (num_frames={self.num_frames})"
            )

            # The new library expects pixel coordinates and (W, H) resolution
            transformed_rgbs.append(
                self.ppisp(
                    view_rgb,
                    view_pixel_coords,
                    resolution=resolution,
                    camera_idx=unique_sensor_idx,
                    frame_idx=training_frame_idx,
                )
            )

        # One view: the result of the library without a copy.
        results.rendered_cam.rgb = transformed_rgbs[0] if len(resolutions) == 1 else torch.cat(transformed_rgbs)

    def temporal_filter_points(self) -> list[int]:
        """The completed optimizer update counts after which the temporal filter runs in this run:
        ``trainer.max_steps - k`` for each k in ``temporal_filter.steps_before_end`` (k = 0: after the last update). A
        point before the first update (k at least the run length) does not exist and is dropped."""
        cfg = self._temporal_filter
        if cfg is None:
            return []
        max_steps = self.trainer_config.max_steps
        if max_steps < 1:
            raise RuntimeError(
                f"PPISPPostProcessing/temporal_filter: the run has no step budget (trainer.max_steps={max_steps}) to "
                "count temporal_filter.steps_before_end back from"
            )
        return sorted({max_steps - k for k in cfg.steps_before_end if max_steps - k >= 1})

    def apply_due_temporal_filter(self, completed_steps: int) -> None:
        """Apply the temporal filter if a point is due. The system calls this at the end of every training batch, after
        the optimizer update, with the number of completed updates (``global_step``); the filter runs at the first call
        at or after each point it has not run for yet, so a resumed run catches a point it passed.

        A last-applied count later than ``completed_steps`` comes from a checkpoint whose step counter this run did not
        restore (a weights-only resume starts again at 0): the run is then a new one, and the filter runs at its points
        as in a fresh run.
        """
        if self._temporal_filter is None:
            return
        last = self._temporal_filter_last_step
        if last is not None and last > completed_steps:
            logger.info(
                f"PPISPPostProcessing/temporal_filter: the restored last-applied update count {last} is later than the "
                f"current {completed_steps} (a resume without the step counter); the filter runs as in a new run"
            )
            self._temporal_filter_last_step = last = None
        if any(point <= completed_steps and (last is None or point > last) for point in self.temporal_filter_points()):
            self.apply_temporal_filter(completed_steps)

    def apply_temporal_filter(self, completed_steps: int) -> None:
        """Replace the per-frame exposure and/or colour parameters by their temporal filter within each camera block.

        Writes in place without a gradient (the optimizer state is kept) and logs the RMS change of each filtered
        parameter, so the effect of the step is on record.
        """
        cfg = self._temporal_filter
        if cfg is None:
            raise RuntimeError("PPISPPostProcessing.apply_temporal_filter called without a temporal_filter config")
        targets: list[tuple[str, torch.Tensor]] = []
        if cfg.apply_to in ("exposure", "both"):
            targets.append(("exposure", self.ppisp.exposure_params))
        if cfg.apply_to in ("color", "both"):
            targets.append(("color", self.ppisp.color_params))
        changes: list[str] = []
        with torch.no_grad():
            for name, param in targets:
                if param.shape[0] != self.num_frames:
                    raise RuntimeError(
                        f"PPISP {name} parameters have {param.shape[0]} rows, expected one per training frame "
                        f"({self.num_frames})"
                    )
                filtered = temporal_filter_per_frame_params(
                    param.detach(), self.n_training_frames_per_camera, cfg.window, cfg.kind
                )
                rms = float((filtered - param).pow(2).mean().sqrt())
                param.copy_(filtered)
                changes.append(f"{name} rms change {rms:.5f}")
        self._temporal_filter_last_step = completed_steps
        logger.info(
            f"PPISPPostProcessing/temporal_filter: after {completed_steps} updates, {cfg.kind} window {cfg.window} "
            f"over {len(self.n_training_frames_per_camera)} camera blocks: " + ", ".join(changes)
        )

    def forward_rendered_batch(
        self,
        results: GaussiansCompositeReturn,
        batch: DataAndRenderingBatch,
        *,
        global_step: int = 0,
        is_training_batch: bool = False,
    ) -> None:
        """Apply PPISP to a rendered camera batch.

        This is used by controller distillation, where the scene is rendered
        without autograd first and only PPISP/controller remains in the
        gradient path.
        """
        assert batch.rendering is not None, (
            "PPISPPostProcessing.forward_rendered_batch requires batch.rendering. "
            "Controller distillation must run after view-geometry preprocessing."
        )
        assert batch.rendering.camera is not None, (
            "PPISPPostProcessing.forward_rendered_batch requires batch.rendering.camera. "
            "Controller distillation only supports camera batches."
        )
        assert batch.data.camera is not None, (
            "PPISPPostProcessing.forward_rendered_batch requires batch.data.camera. "
            "Controller distillation only supports camera batches."
        )

        assert batch.rendering.camera.b == 1, "PPISP post-processing only supports batch size 1."

        if is_training_batch:
            training_frame_idx = batch.data.camera.meta[0].training_frame_idx
            assert training_frame_idx >= 0, (
                f"training_frame_idx={training_frame_idx} during training batch "
                f"(unique_frame_idx={batch.data.camera.meta[0].unique_frame_idx}). "
                f"This indicates a validation holdout frame leaked into the training sampler."
            )

        subsample = batch.data.camera.meta[0].subsample
        if subsample is None:
            subsample = RectSubsampled.from_subsample(
                original_width=batch.rendering.camera.w,
                original_height=batch.rendering.camera.h,
                width=batch.rendering.camera.w,
                height=batch.rendering.camera.h,
            )

        pixel_coords = subsample.pixel_coordinates(device=batch.rendering.camera.rays.device)
        self(
            results=results,
            rays=batch.rendering.camera.rays.reshape(-1, 6),
            pixel_coords=pixel_coords.reshape(-1, 2),
            resolution=subsample.downsampled_resolution(),
            training_frame_idx=batch.data.camera.meta[0].training_frame_idx,
            unique_sensor_idx=batch.data.camera.meta[0].unique_sensor_idx,
            global_step=global_step,
        )

    def freeze_for_controller_distillation(self) -> None:
        """Freeze PPISP static params and leave only controller params trainable."""
        self.requires_grad_(False)
        controllers = getattr(self.ppisp, "controllers", None)
        if controllers is None:
            raise RuntimeError(
                "PPISP controller distillation is enabled, but the PPISP module has no controllers. "
                "Enable PPISP controllers or disable controller distillation."
            )
        controllers.requires_grad_(True)

    def get_extra_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"ppisp_version": self._ppisp_version}
        if self._temporal_filter is not None:
            state["temporal_filter_last_step"] = self._temporal_filter_last_step
        return state

    def set_extra_state(self, state: dict[str, Any] | None) -> None:
        if state is not None and "ppisp_version" in state:
            self._ppisp_version = state["ppisp_version"]
        else:
            self._ppisp_version = PPISP_VERSION_LEGACY
        if state is not None and "temporal_filter_last_step" in state:
            last = state["temporal_filter_last_step"]
            self._temporal_filter_last_step = None if last is None else int(last)

    def configure_optimizers(self, name_prefix: str = "") -> List[OptimizerLRSchedulerConfig]:
        max_steps = self.trainer_config.max_steps
        assert max_steps > 0, "trainer_config.max_steps must be set before configuring PPISP optimizers"

        ppisp_optimizers = self.ppisp.create_optimizers()
        ppisp_schedulers = self.ppisp.create_schedulers(ppisp_optimizers, max_steps)

        result: List[OptimizerLRSchedulerConfig] = []

        # First optimizer: PPISP main params with scheduler
        result.append(
            {
                "optimizer": ppisp_optimizers[0],
                "lr_scheduler": {
                    "scheduler": ppisp_schedulers[0],
                    "interval": "step",
                },
            }
        )

        # Second optimizer: controller (if present) — fixed LR, no scheduler
        if self.config.use_controller:
            result.append(
                {
                    "optimizer": ppisp_optimizers[1],
                }
            )
        return result


BasePostProcessing.register_variant("ppisp-post-processing", PPISPPostProcessing)


def apply_due_ppisp_temporal_filters(model: Any, completed_steps: int) -> None:
    """Called by the Gaussian system at the end of every training batch, after the optimizer update: applies the
    temporal filter of every PPISP post-processing that has one due (``PPISPPostProcessing.apply_due_temporal_filter``).
    A model without post-processings is skipped."""
    for pp in getattr(model, "post_processings", ()):
        if isinstance(pp, PPISPPostProcessing):
            pp.apply_due_temporal_filter(completed_steps)


def get_ppisp_from_model(model: Any) -> PPISPModule | None:
    """Extract the PPISP library module from the model.

    Returns the ``ppisp.PPISP`` module if the model has a new-library
    ``PPISPPostProcessing``, or ``None`` if no PPISP is present.

    Raises ``RuntimeError`` for legacy PPISP (not supported for export).
    Logs an informational note if the controller is active; the export
    command authors the controller graph by default in ``spg-runtime``
    mode unless the caller forces the static path.
    """
    if not hasattr(model, "post_processings"):
        return None

    for pp in model.post_processings:
        if isinstance(pp, PPISPLegacyPostProcessing):
            raise RuntimeError(
                "SPG export is not supported for legacy PPISP checkpoints. "
                "Retrain with the new PPISP library to enable SPG export."
            )
        if isinstance(pp, PPISPPostProcessing):
            if pp.config.use_controller:
                logger.info(
                    "PPISP controller is enabled in the model. spg-runtime export "
                    "will use the controller graph unless explicitly disabled."
                )
            return pp.ppisp

    return None
