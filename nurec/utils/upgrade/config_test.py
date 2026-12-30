# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from omegaconf import DictConfig, OmegaConf

from nurec.config.version import Version
from nurec.utils.upgrade.config import upgrade_config


def _config(**model) -> DictConfig:
    cfg = OmegaConf.create(
        {"version": {"version_major": 26, "version_minor": 10, "version_patch": 103}, "model": model}
    )
    assert isinstance(cfg, DictConfig)
    return cfg


class LegacyInstantNuRecNamesUpgradeTest(unittest.TestCase):
    TARGET = Version.from_components(26, 10, 103)

    def test_saved_artifact_names_upgrade_even_at_current_version(self) -> None:
        cfg = OmegaConf.create(
            {
                "version": {"version_major": 26, "version_minor": 10, "version_patch": 103},
                "dataset": {
                    "name": "nrm",
                    "train": {"name": "nrm-ncore"},
                    "val": {"name": "nrm-mixed", "datasets": [{"name": "nrm-dataverse"}]},
                },
                "system": {"name": "base-nrm-system"},
                "model": {
                    "layers": {
                        "background": {"initialization": {"name": "nrm-ply"}},
                        "road": {"initialization": {"name": "in-process-nrm-road"}},
                    }
                },
            }
        )
        out = upgrade_config(cfg, version_target=self.TARGET)
        self.assertEqual(out.dataset.name, "instant_nurec")
        self.assertEqual(out.dataset.train.name, "instant_nurec-ncore")
        self.assertEqual(out.dataset.val.datasets[0].name, "instant_nurec-dataverse")
        self.assertEqual(out.system.name, "base-instant_nurec-system")
        self.assertEqual(out.model.layers.background.initialization.name, "instant_nurec-ply")
        self.assertEqual(out.model.layers.road.initialization.name, "in-process-instant_nurec-road")
        self.assertEqual(cfg.model.layers.background.initialization.name, "nrm-ply")

    def test_names_upgrade_without_version_and_leave_unrelated_names_alone(self) -> None:
        cfg = OmegaConf.create(
            {
                "model": {"layers": {"background": {"initialization": {"name": "in-process-nrm"}}}},
                "other": {"name": "normal"},
            }
        )
        out = upgrade_config(cfg, version_target=self.TARGET)
        self.assertEqual(out.model.layers.background.initialization.name, "in-process-instant_nurec")
        self.assertEqual(out.other.name, "normal")


class TranslateWorldToNurecUpgradeTest(unittest.TestCase):
    TARGET = Version.from_components(26, 10, 104)

    def test_old_key_is_renamed_under_every_initialization_node(self) -> None:
        cfg = _config(
            initialization={"name": "ply", "translate_world_to_nre": False},
            layers={"background": {"initialization": {"name": "instant_nurec_ply", "translate_world_to_nre": True}}},
        )
        original = OmegaConf.to_container(cfg, resolve=False)
        out = upgrade_config(cfg, version_target=self.TARGET)
        self.assertEqual(
            OmegaConf.to_container(out.model),
            {
                "initialization": {"name": "ply", "translate_world_to_nurec": False},
                "layers": {
                    "background": {"initialization": {"name": "instant_nurec_ply", "translate_world_to_nurec": True}}
                },
            },
        )
        self.assertEqual(out.version.version_string, "26.10.104")
        out.model.initialization.name = "changed"
        self.assertEqual(OmegaConf.to_container(cfg, resolve=False), original)

    def test_new_key_is_unchanged(self) -> None:
        cfg = _config(initialization={"translate_world_to_nurec": True})
        out = upgrade_config(cfg, version_target=self.TARGET)
        self.assertEqual(OmegaConf.to_container(out.model), {"initialization": {"translate_world_to_nurec": True}})

    def test_equal_duplicates_collapse(self) -> None:
        cfg = _config(initialization={"translate_world_to_nurec": True, "translate_world_to_nre": True})
        out = upgrade_config(cfg, version_target=self.TARGET)
        self.assertEqual(OmegaConf.to_container(out.model), {"initialization": {"translate_world_to_nurec": True}})

    def test_conflicting_duplicates_are_rejected(self) -> None:
        cfg = _config(initialization={"translate_world_to_nurec": True, "translate_world_to_nre": False})
        original = OmegaConf.to_container(cfg, resolve=False)
        with self.assertRaisesRegex(ValueError, "translate_world_to_nre"):
            upgrade_config(cfg, version_target=self.TARGET)
        self.assertEqual(OmegaConf.to_container(cfg, resolve=False), original)

    def test_missing_mandatory_values_are_skipped(self) -> None:
        cfg = _config(initialization={"translate_world_to_nre": True, "path": "???"}, out_dir="???")
        out = upgrade_config(cfg, version_target=self.TARGET)
        self.assertTrue(out.model.initialization.translate_world_to_nurec)
        self.assertTrue(OmegaConf.is_missing(out.model.initialization, "path"))

    def test_older_configs_reach_the_rename_across_the_version_gap(self) -> None:
        cfg = _config(initialization={"translate_world_to_nre": True})
        cfg.version.version_minor = 9
        out = upgrade_config(cfg, version_target=self.TARGET)
        self.assertIn("translate_world_to_nurec", out.model.initialization)


class UpgradeConfigIndependenceTest(unittest.TestCase):
    def test_upgrade_does_not_resolve_the_callers_cached_interpolation(self) -> None:
        value = ["before"]
        OmegaConf.register_new_resolver("upgrade_input_value", lambda: value[0], use_cache=True)
        try:
            cfg = _config(value="${upgrade_input_value:}")
            out = upgrade_config(cfg, version_target=Version.from_components(26, 10, 104))
            value[0] = "after"
            self.assertEqual(out.model.value, "before")
            self.assertEqual(cfg.model.value, "after")
        finally:
            OmegaConf.clear_resolver("upgrade_input_value")

    def test_paths_without_version_upgrades_preserve_independent_unresolved_values(self) -> None:
        version = {"version_major": 26, "version_minor": 10, "version_patch": 104}
        cases: tuple[tuple[dict[str, object], Version], ...] = (
            ({}, Version.from_components(26, 10, 104)),
            ({"version": version}, Version.from_components(26, 10, 104)),
            ({"version": version}, Version.from_components(26, 10, 105)),
            ({"version": version, "dataset": {"name": "instant_nurec"}}, Version.from_components(26, 10, 105)),
        )
        for extra, target in cases:
            for interpolated in (False, True):
                with self.subTest(extra=extra, target=target, interpolated=interpolated):
                    cfg = OmegaConf.create({"model": {"weights": [1, 2], "path": "???"}, **extra})
                    if interpolated:
                        cfg.selected = "${model.weights.0}"
                    original = OmegaConf.to_container(cfg, resolve=False)
                    out = upgrade_config(cfg, version_target=target)
                    self.assertTrue(OmegaConf.is_missing(out.model, "path"))
                    out.model.weights[0] = 99
                    if interpolated:
                        self.assertTrue(OmegaConf.is_interpolation(out, "selected"))
                        self.assertEqual(out.selected, 99)
                    self.assertEqual(OmegaConf.to_container(cfg, resolve=False), original)


if __name__ == "__main__":
    unittest.main()
