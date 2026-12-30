# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import pathlib
import re

from apps.av.benchmark.rollup import COLUMNS, FIXED_COLUMNS, NOT_RUN, main, rollup


def row(clip, **extra):
    r = {
        "clip_id": clip,
        "expected_camera_count": 7,
        "gpu_driver_version": "580.65.06",
        "camera_psnr": 30.1,
        "fidelity_absent_reason": "validate wrote no metrics file",
    }
    r.update(extra)
    return r


def test_each_metric_is_followed_by_its_reason():
    header, records, errors = rollup(
        ["a", "b"],
        [row("b", camera_ssim_absent_reason="render metrics carry no ssim average"), row("a", camera_ssim=0.9)],
    )
    assert not errors
    assert header[:6] == [
        "clip_id",
        "expected_camera_count",
        "gpu_driver_version",
        "gpu_driver_version_absent_reason",
        "camera_psnr",
        "camera_psnr_absent_reason",
    ]
    assert [r["clip_id"] for r in records] == ["a", "b"]
    assert records[1]["camera_ssim_absent_reason"] == "render metrics carry no ssim average"
    assert records[0]["camera_ssim_absent_reason"] is None
    # Stages no row produced keep their reason column.
    assert records[0]["fidelity_absent_reason"] == "validate wrote no metrics file"
    assert records[0]["policy_absent_reason"] == NOT_RUN


def test_tier_2_5_columns_are_present_before_the_detector_runs():
    reason = "no detector configured"
    header, records, errors = rollup(["a"], [row("a", detection_absent_reason=reason)])
    assert not errors and "detection_absent_reason" not in header
    for name in FIXED_COLUMNS:
        assert header[header.index(name) + 1] == name + "_absent_reason"
        assert (records[0][name], records[0][name + "_absent_reason"]) == (None, reason)


def test_optional_render_quality_score_reason_and_metadata():
    score = "render_quality_worst_5_frame_mean"
    reason = score + "_absent_reason"
    metadata = {"checkpoint_sha256": "a" * 64, "window_frames": 5, "frames_scored": 7}
    header, records, errors = rollup(
        ["scored", "short"],
        [
            row("scored", **{score: 0.0}, render_quality_metadata=metadata),
            row("short", **{reason: "no camera has 5 consecutive indexed renders"}),
        ],
    )
    assert not errors
    assert header[header.index(score) + 1] == reason
    assert records[0][score] == 0.0 and records[0][reason] is None
    assert json.loads(records[0]["render_quality_metadata"]) == metadata
    assert records[1][score] is None and records[1]["render_quality_metadata"] is None
    assert records[1][reason] == "no camera has 5 consecutive indexed renders"


def test_render_quality_is_not_added_to_a_cohort_that_did_not_request_it():
    header, _, errors = rollup(["off"], [row("off")])
    assert not errors
    assert not any(name.startswith("render_quality_") for name in header)


def test_tier_2_5_columns_of_a_cohort_without_the_stage_are_not_run():
    records = rollup(["a"], [row("a")])[1]
    assert {records[0][n + "_absent_reason"] for n in FIXED_COLUMNS} == {NOT_RUN}


def test_a_clip_listed_twice_fails():
    errors = rollup(["a", "a", "b"], [row("a"), row("b")])[2]
    assert errors == ["clip a listed more than once"]


def test_missing_extra_and_duplicate_clips_fail():
    errors = rollup(["a", "b"], [row("a"), row("a"), row("c")])[2]
    assert "duplicate row for clip a" in errors
    assert "missing row for clip b" in errors
    assert "row for clip c not in the clip list" in errors


def test_value_and_reason_both_set_or_both_empty_fail():
    both = rollup(["a"], [row("a", camera_ssim=0.9, camera_ssim_absent_reason="no ssim")])[2]
    assert both == ["clip a: camera_ssim has a value and an absent reason"]
    neither = rollup(["a", "b"], [row("a"), {k: v for k, v in row("b").items() if k != "camera_psnr"}])[2]
    assert neither == ["clip b: camera_psnr has neither a value nor an absent reason"]


def test_a_stage_reason_given_by_some_rows_must_be_given_by_all():
    errors = rollup(["a", "b"], [row("a", detection_absent_reason="no detector configured"), row("b")])[2]
    assert errors == [f"clip b: {n} has neither a value nor an absent reason" for n in sorted(FIXED_COLUMNS)]


def test_undocumented_fields_fail():
    errors = rollup(["a"], [row("a", camera_flip=1.0, warnings_absent_reason="x")])[2]
    assert errors == ["clip a: undocumented field camera_flip", "clip a: undocumented field warnings_absent_reason"]


def test_transient_reasons_fail():
    errors = rollup(["a"], [row("a", policy_absent_reason="producer timed out after 3600 s")])[2]
    assert errors == ["clip a: policy_absent_reason looks transient, rerun: producer timed out after 3600 s"]


def test_readme_documents_exactly_the_columns():
    readme = pathlib.Path(__file__).with_name("README.md").read_text()
    table = readme.split("## Cohort roll-up", 1)[1]
    documented = re.findall(r"^\| `([^`]+)` +\| (?:`([^`]+)`|-) ", table, re.MULTILINE)
    assert documented == [(p, r or "") for p, r in COLUMNS]


def test_cli_writes_the_csv_or_nothing(tmp_path):
    (tmp_path / "clips.txt").write_text("a\nb\n")
    paths = []
    for r in (row("a", detection_metadata={"iou": 0.5}), row("b", detection_metadata={"iou": 0.5})):
        paths.append(tmp_path / f"{r['clip_id']}.json")
        paths[-1].write_text(json.dumps(r))
    out = tmp_path / "rows.csv"
    assert main([f"--clips={tmp_path / 'clips.txt'}", f"--output={out}", *map(str, paths)]) == 0
    lines = list(csv.DictReader(out.open()))
    assert lines[0]["detection_metadata"] == '{"iou": 0.5}'
    assert main([f"--clips={tmp_path / 'clips.txt'}", f"--output={tmp_path / 'no.csv'}", str(paths[0])]) == 1
    assert not (tmp_path / "no.csv").exists()
