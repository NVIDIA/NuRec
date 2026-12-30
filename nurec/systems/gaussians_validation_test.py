# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for validation behavior in ``GaussiansSystem``."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import imageio
import pytest
import torch

from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from nurec.systems import registry
from nurec.systems.base import BaseSystemSO
from nurec.systems.gaussians import GaussiansSystem, reject_lidar_layers_with_training_harmonizer_under_ddp
from nurec.utils import optim as optim_module
from nurec.utils.optim import SelectiveAdam
from nurec.utils.types import PointCloud, RayFlags


def _bare_system() -> GaussiansSystem:
    system = object.__new__(GaussiansSystem)
    torch.nn.Module.__init__(system)
    system.cpu()
    return system


def test_rangeview_pngs_use_each_clouds_own_returns(tmp_path: Path) -> None:
    system = mock.Mock(device="cpu", val_dir=tmp_path)
    system.get_max_dist_m.return_value = 100.0
    lidar = mock.Mock(n_rows=2, n_columns=2)
    elements = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])

    # In row-major order, both clouds return, only prediction, only ground truth, neither.
    start = torch.zeros(4, 3)
    end = torch.tensor([[10.0, 0.0, 0.0]]).repeat(4, 1)
    drop = RayFlags.DROPPED
    pred = PointCloud(xyz_start=start, xyz_end=end, flags=torch.tensor([0, 0, drop, drop]))
    gt = PointCloud(xyz_start=start, xyz_end=end, flags=torch.tensor([0, drop, 0, drop]))

    GaussiansSystem.save_rangeview(system, 0, pred, gt, elements, lidar)

    # Missing returns must be black, even where the other cloud has a point.
    pred_image = imageio.v2.imread(tmp_path / "pred_pc/000000.png")
    gt_image = imageio.v2.imread(tmp_path / "pred_pc/000000_gt.png")
    assert pred_image.any(axis=-1).tolist() == [[True, True], [False, False]]
    assert gt_image.any(axis=-1).tolist() == [[True, False], [True, False]]


def test_camera_rank_reports_camera_when_another_rank_has_lidar() -> None:
    system = _bare_system()
    batch: Any = SimpleNamespace(data=SimpleNamespace(camera=object()))

    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=2),
        mock.patch("torch.distributed.all_reduce") as all_reduce,
    ):
        assert system._any_rank_has_camera(batch)

    all_reduce.assert_called_once()


def test_lidar_rank_reports_camera_when_another_rank_has_camera() -> None:
    system = _bare_system()
    batch: Any = SimpleNamespace(data=SimpleNamespace(camera=None))

    def report_camera_peer(has_camera: torch.Tensor, **_kwargs: Any) -> None:
        has_camera.fill_(1)

    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=2),
        mock.patch("torch.distributed.all_reduce", side_effect=report_camera_peer) as all_reduce,
    ):
        assert system._any_rank_has_camera(batch)

    all_reduce.assert_called_once()


def test_lidar_rank_runs_selected_node_forwards_when_camera_peer_exists() -> None:
    system = _bare_system()
    system.val_out_types = ["rgb"]
    system_config: Any = SimpleNamespace(
        test=SimpleNamespace(
            val_render_selected_nodes={
                "road_only": ["road"],
                "background_only": ["background"],
            }
        )
    )
    system.config = system_config
    system.forward = mock.MagicMock(return_value=SimpleNamespace(rendered_cam=None))
    batch: Any = SimpleNamespace(data=SimpleNamespace(camera=None))

    with mock.patch.object(system, "_any_rank_has_camera", return_value=True):
        system.validation_selected_nodes_step(batch)

    assert system.forward.call_count == 2


def _split_config(*, world_size: int, harmonizer_training: bool, lidar_layers: list[str] | None) -> Any:
    return SimpleNamespace(
        mode="trainval",
        model=SimpleNamespace(lidar_layers=lidar_layers),
        harmonizer=SimpleNamespace(training=SimpleNamespace(enabled=harmonizer_training)),
        trainer=SimpleNamespace(world_size=world_size),
    )


def test_gaussians_system_stays_registered() -> None:
    assert registry.systems["gaussians-system"] is GaussiansSystem


def test_lidar_layers_reject_the_training_harmonizer_on_several_gpus() -> None:
    # The Harmonizer gives each rank a single-modality batch on its own random draw, while the split lays out a
    # rank's visibility union by the sensors it rendered: ranks would all-reduce unions of different lengths.
    with pytest.raises(ValueError, match="harmonizer.training.enabled"):
        reject_lidar_layers_with_training_harmonizer_under_ddp(
            cast(Any, _split_config(world_size=2, harmonizer_training=True, lidar_layers=["background_depth"]))
        )
    for world_size, harmonizer_training, lidar_layers in (
        (1, True, ["background_depth"]),
        (2, False, ["background_depth"]),
        (2, True, None),
    ):
        reject_lidar_layers_with_training_harmonizer_under_ddp(
            cast(
                Any,
                _split_config(
                    world_size=world_size, harmonizer_training=harmonizer_training, lidar_layers=lidar_layers
                ),
            )
        )


def test_setup_defers_lpips_until_first_use() -> None:
    built: list[dict[str, Any]] = []

    class FakeLPIPS(LearnedPerceptualImagePatchSimilarity):
        def __init__(self, **kwargs: Any) -> None:
            torch.nn.Module.__init__(self)
            built.append(kwargs)

        def to(self, *args: Any, **kwargs: Any) -> "FakeLPIPS":
            return self

    system: Any = _bare_system()
    system.model = mock.MagicMock()
    system.cached_config = SimpleNamespace(in_process_instant_nurec=None)
    system._in_process_instant_nurec_initialized = False
    system._active_tile_mapping_prewarmer = mock.MagicMock()
    system._training_harmonizer = mock.MagicMock()

    with (
        mock.patch.object(BaseSystemSO, "setup"),
        mock.patch.object(GaussiansSystem, "_validate_training_harmonizer_component_only_compatibility"),
        mock.patch.object(GaussiansSystem, "_validate_component_only_loss_normalization_compatibility"),
        mock.patch.object(GaussiansSystem, "_register_serialization_state_dict_hook"),
        mock.patch("nurec.systems.gaussians.PSNRMetric"),
        mock.patch("nurec.systems.gaussians.MetricManager"),
        mock.patch("nurec.systems.gaussians.MetricFactory"),
        mock.patch("nurec.systems.gaussians.StructuralSimilarityIndexMeasure"),
        mock.patch("nurec.systems.gaussians.LearnedPerceptualImagePatchSimilarity", FakeLPIPS),
    ):
        system.setup("fit")
        assert built == []
        first = system.get_lpips_criterion()
        assert system.get_lpips_criterion() is first

    assert built == [{"normalize": True}]


@pytest.mark.parametrize(
    ("save_extra_signals", "is_training_batch", "keeps"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_forward_keeps_the_rgb_before_post_processing_only_for_renders_the_extra_signal_dump_saves(
    save_extra_signals: bool, is_training_batch: bool, keeps: bool
) -> None:
    system: Any = _bare_system()
    system.config = SimpleNamespace(test=SimpleNamespace(save_extra_signals=save_extra_signals))
    system.model = mock.MagicMock()
    system._trainer = None

    with mock.patch.object(GaussiansSystem, "_raise_if_publication_failed"):
        system.forward(mock.MagicMock(), is_training_batch=is_training_batch)

    assert system.model.call_args.kwargs["keep_rgb_before_post_processing"] is keeps


def test_runtime_selective_sync_updates_every_parameter_group() -> None:
    parameters = [torch.nn.Parameter(torch.zeros(4, width)) for width in (3, 1, 3)]
    groups = [
        {"params": [parameters[0]], "name": "node.positions"},
        {"params": [parameters[1]], "name": "node.densities"},
        {"params": [parameters[2]], "name": "node.scales"},
    ]
    with mock.patch.object(optim_module, "has_adam", return_value=True):
        optimizer = SelectiveAdam(groups, selective_enabled=True)

    enabled = {"general": False, "density": True, "scale": False}
    model = SimpleNamespace(
        gaussians_nodes={"node": SimpleNamespace(optimizers=[{"optimizer": optimizer}])},
        _initial_selective_enabled=enabled.__getitem__,
    )
    system = _bare_system()
    system.model = cast(Any, model)

    system._sync_selective_enabled()

    assert [group["mask_mode"] for group in optimizer.param_groups] == [
        "dense",
        "visibility",
        "dense",
    ]


def test_runtime_selective_sync_reads_each_kind_once_and_follows_a_flipped_setting() -> None:
    parameters = [torch.nn.Parameter(torch.zeros(4, width)) for width in (3, 4, 1, 3, 2)]
    groups = [
        {"params": [parameters[0]], "name": "node.positions"},
        {"params": [parameters[1]], "name": "node.rotations"},
        {"params": [parameters[2]], "name": "node.densities"},
        {"params": [parameters[3]], "name": "node.scales"},
        {"params": [parameters[4]]},
    ]
    with mock.patch.object(optim_module, "has_adam", return_value=True):
        optimizer = SelectiveAdam(groups, selective_enabled=True)

    enabled = {"general": False, "density": True, "scale": False}
    asked: list[str] = []

    def configured(group: str) -> bool:
        asked.append(group)
        return enabled[group]

    model = SimpleNamespace(
        gaussians_nodes={"node": SimpleNamespace(optimizers=[{"optimizer": optimizer}])},
        _initial_selective_enabled=configured,
    )
    system = _bare_system()
    system.model = cast(Any, model)

    system._sync_selective_enabled()

    assert [group["mask_mode"] for group in optimizer.param_groups] == [
        "dense",
        "dense",
        "visibility",
        "dense",
        "dense",
    ]
    assert sorted(asked) == ["density", "general", "scale"]

    enabled["general"] = True
    system._sync_selective_enabled()

    assert [group["mask_mode"] for group in optimizer.param_groups] == [
        "visibility",
        "visibility",
        "visibility",
        "dense",
        "visibility",
    ]
