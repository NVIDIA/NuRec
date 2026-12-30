# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose run-nurec's 3DGUT template against NuRec's config tree.

The template and mixins reference option blocks from NuRec's ``configs/`` rather than
copying their values, so a renamed, moved or restructured block changes or
breaks every run the skill launches. These tests fill the template and mixins,
write them into one config directory as run-nurec does, compose them through
NuRec's parser, and validate them against the typed schema on both bases.
"""

from __future__ import annotations

import re
import tempfile
import unittest

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from nurec.config.parse import parse_typed_config, parse_untyped_config


_RUN_NUREC = Path(__file__).parents[4] / "skills" / "run-nurec"
_CONFIGS = _RUN_NUREC / "assets"
_TEMPLATE = _CONFIGS / "3dgut_template.yaml"
_LIDAR_WORKFLOW = _CONFIGS / "_workflow_lidar.yaml"
_DATASET_CONFIG_NAME = "waymo_3dgut_lidar.yaml"
_STANDALONE_CONFIG_NAME = "3dgut_lidar.yaml"
_DYNAMIC_LAYERS = _CONFIGS / "_dynamic_layers_mixin.yaml"
_CAMERA_IDS = ["camera_front"]
_LIDAR_IDS = ["lidar_top"]
_VIDEO_FPS = 10
_DYNAMIC_LAYER_KEYS = ("dynamic_rigids", "dynamic_deformables")
_LABEL_CLASS_PLACEHOLDERS = {
    "dynamic_rigids": "FILL_IN_rigid_label_classes",
    "dynamic_deformables": "FILL_IN_deformable_label_classes",
}
_CUSTOM_VEHICLE = "custom_vehicle"
_CUSTOM_PEDESTRIAN = "custom_pedestrian"
_LABEL_CLASSES = {
    "dynamic_rigids": ["automobile", _CUSTOM_VEHICLE],
    "dynamic_deformables": ["pedestrian", _CUSTOM_PEDESTRIAN],
}
_HYDRA_ARGS = [
    "mode=trainval",
    "logger=dummy",
    "dataset.path=/nonexistent/sequence.json",
    "out_dir=/nonexistent/out",
]


def _assert_filled(text: str, name: str) -> None:
    """Fail when a ``FILL IN`` placeholder survives outside a comment."""
    code = re.sub(r"#.*", "", text)
    assert "<" not in code and "FILL_IN" not in code, f"{name} gained a FILL IN marker this test does not resolve"


def _drop_label_classes(text: str, name: str) -> str:
    """Drop the trailing ``label_classes`` block, as the SKILL allows when every class ID is bundled."""
    label_classes = re.search(r"^# Pin label_classes", text, flags=re.M)
    assert label_classes is not None, f"{name} lost its label_classes block"
    return text[: label_classes.start()]


def _filled_dynamic_layers(label_classes: dict[str, list[str]] | None) -> str:
    """Resolve every ``FILL IN`` marker of the dynamic-layers mixin.

    Args:
        label_classes: Dynamic layer key to the list to pin on that layer, or
            None to drop the ``label_classes`` block.

    Returns:
        The mixin's text, ready to write under its own name.
    """
    text = _DYNAMIC_LAYERS.read_text()
    if label_classes is None:
        text = _drop_label_classes(text, _DYNAMIC_LAYERS.name)
    else:
        for layer, placeholder in _LABEL_CLASS_PLACEHOLDERS.items():
            marker = f"label_classes: ${{{placeholder}}}"
            assert text.count(marker) == 1, f"{_DYNAMIC_LAYERS.name} lost its own {layer} label_classes placeholder"
            text = text.replace(marker, f"label_classes: [{', '.join(label_classes[layer])}]")
    _assert_filled(text, _DYNAMIC_LAYERS.name)
    return text


def _filled_template(base: str, *, dynamic_layers: bool) -> str:
    """Select the base and mixins and fill the camera IDs and video FPS.

    Args:
        base: ``"dynamic"`` or ``"static"``.
        dynamic_layers: Whether to include the dynamic-layer mixin.

    Returns:
        The filled app config text.
    """
    text = _TEMPLATE.read_text()
    text = text.replace("<base_config>", f"/apps/AV/_base_3dgut_{base}.yaml")
    text = text.replace("<workflow_mixin>", _LIDAR_WORKFLOW.stem)
    if dynamic_layers:
        text = text.replace("<dynamic_layers_mixin>", _DYNAMIC_LAYERS.stem)
    else:
        text = text.replace("  - <dynamic_layers_mixin>\n", "")
    text = text.replace("[<cam0>, <cam1>]", f"[{', '.join(_CAMERA_IDS)}]")
    text = text.replace("<val_video_fps>", str(_VIDEO_FPS))
    _assert_filled(text, _TEMPLATE.name)
    return text


def _filled_lidar_workflow() -> str:
    """Fill the selected training LiDAR IDs in the workflow mixin."""
    text = _LIDAR_WORKFLOW.read_text()
    text = text.replace("[<lidar0>, ...]", f"[{', '.join(_LIDAR_IDS)}]")
    _assert_filled(text, _LIDAR_WORKFLOW.name)
    return text


def _compose_files(config_filename: str, config_text: str, mixins: dict[str, str]) -> dict[Any, Any]:
    """Compose an authored app config from its directory, as run-nurec launches it.

    Args:
        config_filename: Name of the authored app config as passed to NuRec.
        config_text: Filled app config text.
        mixins: File name to text for the neighboring mixins.

    Returns:
        The resolved untyped config as a dict, after the typed config validates.
    """
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in mixins.items():
            (Path(tmp) / name).write_text(text)
        path = Path(tmp) / config_filename
        path.write_text(config_text)
        untyped = OmegaConf.to_container(parse_untyped_config(str(path), _HYDRA_ARGS), resolve=True)
        parse_typed_config(str(path), _HYDRA_ARGS)
    assert isinstance(untyped, dict)
    return untyped


def _dynamic_layer_files(dynamic_layers: bool, label_classes: dict[str, list[str]] | None) -> dict[str, str]:
    """Return the shared dynamic-layers mixin run-nurec writes on the dynamic base, if any."""
    return {_DYNAMIC_LAYERS.name: _filled_dynamic_layers(label_classes)} if dynamic_layers else {}


def _assert_pedestrian_model(test: unittest.TestCase, config: dict[Any, Any]) -> None:
    """Assert the interpolated-table pedestrian layer and the MCMC policy that keeps its topology."""
    strategy = config["model"]["strategy"]
    test.assertIn("dynamic_deformables", strategy["add"]["fixed_count_layer_ids"])
    test.assertIn("dynamic_deformables", strategy["relocate"]["same_track_layer_ids"])
    test.assertEqual(
        config["model"]["layers"]["dynamic_deformables"]["name"], "interpolated-table-deformable-gaussians"
    )


def _assert_checkpoint_before_validation(test: unittest.TestCase, config: dict[Any, Any]) -> None:
    """Assert one untracked step checkpoint at the last training step.

    Under ``logger=dummy`` no metric is logged, so a tracked monitor would make
    Lightning skip the step save, leaving only ``last.ckpt``, written after
    validation.

    Args:
        test: The running test case, used for its assertions.
        config: The composed, resolved config.
    """
    checkpoint = config["checkpoint"]
    test.assertIsNone(checkpoint["monitor"], "step checkpoint skipped while the monitor is missing")
    test.assertEqual(
        checkpoint["every_n_train_steps"],
        config["trainer"]["max_epochs"] * config["dataset"]["n_samples_per_epoch"],
        "step checkpoints no longer land only at the last training step",
    )


class TestConfigSkeletonComposes(unittest.TestCase):
    """Verify the shared template and LiDAR workflow compose as run-nurec expects."""

    def _compose(
        self,
        base: str,
        *,
        dynamic_layers: bool | None = None,
        label_classes: dict[str, list[str]] | None = None,
        config_filename: str = _DATASET_CONFIG_NAME,
    ) -> dict[Any, Any]:
        if dynamic_layers is None:
            dynamic_layers = base == "dynamic"
        return _compose_files(
            config_filename,
            _filled_template(base, dynamic_layers=dynamic_layers),
            {
                _LIDAR_WORKFLOW.name: _filled_lidar_workflow(),
                **_dynamic_layer_files(dynamic_layers, label_classes),
            },
        )

    def test_dynamic_base_resolves_to_the_skeleton_decisions(self) -> None:
        """Every referenced block lands where the SKILL says it does."""
        config = self._compose("dynamic")
        strategy = config["model"]["strategy"]
        self.assertEqual(strategy["name"], "mcmc")
        n_steps = config["trainer"]["max_epochs"] * config["dataset"]["n_samples_per_epoch"]
        self.assertLessEqual(strategy["add"]["end_iteration"], n_steps, "schedule outlasts the run")
        self.assertLessEqual(strategy["relocate"]["end_iteration"], n_steps, "schedule outlasts the run")
        _assert_pedestrian_model(self, config)
        dataset = config["dataset"]
        self.assertEqual(dataset["camera_ids"], _CAMERA_IDS)
        self.assertEqual(dataset["lidar_ids"], _LIDAR_IDS)
        for resolution in (
            dataset["samplers"]["batch_sampler"]["camera_pixel_sampler"]["resolution"],
            dataset["n_val_image_resolution"],
            dataset["n_train_sequential_image_resolution"],
        ):
            self.assertEqual(resolution, {"mode": "relative", "subsample": 1})
        self.assertEqual(dataset["val_camera_frame_step"], 1, "validation no longer covers every camera frame")
        self.assertIsNone(
            dataset["cuboid_tracks_params"]["track_label_sources"], "cuboid tracks are gated by label source"
        )
        self.assertIs(config["system"]["test"]["metrics"]["ssim"]["enabled"], True)
        self.assertIs(config["system"]["test"]["metrics"]["lpips"]["enabled"], True)
        self.assertEqual(config["system"]["test"]["video_fps"], _VIDEO_FPS)
        _assert_checkpoint_before_validation(self, config)

    def test_dynamic_layers_pin_label_classes_per_layer(self) -> None:
        """Each layer's filled label_classes list replaces that layer's bundled one."""
        layers = self._compose("dynamic", label_classes=_LABEL_CLASSES)["model"]["layers"]
        for layer in _DYNAMIC_LAYER_KEYS:
            with self.subTest(layer=layer):
                self.assertEqual(layers[layer]["tracks"]["label_classes"], _LABEL_CLASSES[layer])

    def test_custom_labels_match_only_their_own_layer(self) -> None:
        """A custom vehicle label reaches only the rigid layer, a custom pedestrian only the deformable one."""
        layers = self._compose("dynamic", label_classes=_LABEL_CLASSES)["model"]["layers"]
        rigid = layers["dynamic_rigids"]["tracks"]["label_classes"]
        deformable = layers["dynamic_deformables"]["tracks"]["label_classes"]
        self.assertIn(_CUSTOM_VEHICLE, rigid)
        self.assertNotIn(_CUSTOM_VEHICLE, deformable)
        self.assertIn(_CUSTOM_PEDESTRIAN, deformable)
        self.assertNotIn(_CUSTOM_PEDESTRIAN, rigid)

    def test_bundled_label_classes_are_disjoint(self) -> None:
        """The bundled per-layer lists the mixin tells run-nurec to paste share no class ID."""
        layers = self._compose("dynamic")["model"]["layers"]
        rigid = set(layers["dynamic_rigids"]["tracks"]["label_classes"])
        deformable = set(layers["dynamic_deformables"]["tracks"]["label_classes"])
        self.assertTrue(rigid and deformable, "a dynamic layer lost its bundled label_classes")
        self.assertEqual(rigid & deformable, set())

    def test_unfilled_label_classes_fail(self) -> None:
        """A label_classes placeholder left in place fails instead of matching no cuboids."""
        with self.assertRaisesRegex(Exception, "FILL_IN_[a-z]+_label_classes"):
            _compose_files(
                _DATASET_CONFIG_NAME,
                _filled_template("dynamic", dynamic_layers=True),
                {
                    _LIDAR_WORKFLOW.name: _filled_lidar_workflow(),
                    _DYNAMIC_LAYERS.name: _DYNAMIC_LAYERS.read_text(),
                },
            )

    def test_static_base_composes_without_the_dynamic_layers(self) -> None:
        """The static-base edit the SKILL prescribes yields a valid config."""
        config = self._compose("static")
        self.assertEqual(config["model"]["strategy"]["name"], "mcmc")
        self.assertEqual(config["dataset"]["lidar_ids"], _LIDAR_IDS)
        _assert_checkpoint_before_validation(self, config)
        for layer in _DYNAMIC_LAYER_KEYS:
            self.assertNotIn(layer, config["model"]["layers"])

    def test_standalone_config_without_dataset_prefix_composes(self) -> None:
        """Standalone inputs without a dataset name can launch the unprefixed config."""
        config = self._compose("dynamic", config_filename=_STANDALONE_CONFIG_NAME)
        self.assertEqual(config["dataset"]["lidar_ids"], _LIDAR_IDS)

    def test_static_base_rejects_the_dynamic_layers(self) -> None:
        """Keeping the dynamic layers on the static base fails at composition."""
        with self.assertRaisesRegex(Exception, r"Could not override 'model/gaussians/[a-z]+@model\.layers\.dynamic_"):
            self._compose("static", dynamic_layers=True)


if __name__ == "__main__":
    unittest.main()
