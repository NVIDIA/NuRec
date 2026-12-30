# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from apps.av.benchmark.compare import compare, main


POLICY = {"model": "m", "revision": "r", "dataset_revision": "d", "gpus": ["L40"], "seeds": [0, 1], "num_samples": 6}
DETECTOR = {"model": "det", "revision": "abc", "weights_sha256": None, "transformers": "5.17.0"}


def row(clip, gap=1.0, gap_se=0.05, tp=80, fn=20, fp=10, version="26.12.1-aaaaaaaa", **extra):
    r = {
        "clip_id": clip,
        "nre_version": version,
        "policy_trajectory_gap_m": gap,
        "policy_trajectory_gap_se_m": gap_se,
        "policy_trajectory_spread_change_m": 0.0,
        "policy_trajectory_spread_change_se_m": 0.01,
        "policy_t0_count": 6,
        "policy_metadata": dict(POLICY),
        "detection_metadata": {"confidence": 0.5, "iou": 0.5, "sample_every": 10, "detector": dict(DETECTOR)},
    }
    for group in ("vehicle", "vru"):
        r |= {f"detection_tp_{group}": tp, f"detection_fn_{group}": fn, f"detection_fp_{group}": fp}
        r[f"detection_recall_{group}"] = tp / (tp + fn)
        r[f"detection_precision_{group}"] = tp / (tp + fp)
    r.update(extra)
    return r


def rows(*items):
    return {r["clip_id"]: r for r in items}


BASE = rows(row("a", version="26.11.0-bbbbbbbb"), row("b", version="26.11.0-bbbbbbbb"))


def test_unchanged_rows_pass():
    result = compare(rows(row("a"), row("b")), BASE)
    assert result["overall"] == "PASS", result
    assert result["fields"]["policy_trajectory_gap_m"]["pooled"]["uncertainty_source"] == "within-run"


def test_checks_are_one_sided():
    worse = compare(rows(row("a", gap=1.3), row("b", gap=1.3)), BASE)["fields"]["policy_trajectory_gap_m"]
    better = compare(rows(row("a", gap=0.7), row("b", gap=0.7)), BASE)["fields"]["policy_trajectory_gap_m"]
    assert (worse["status"], better["status"]) == ("REGRESSED", "PASS")
    assert worse["pooled"]["delta"] == pytest.approx(0.3)


def test_detection_drop_beyond_tolerance_regresses_and_a_rise_passes():
    fields = compare(rows(row("a", tp=60, fn=40), row("b", tp=95, fn=5)), BASE)["fields"]
    # Clip a drops 0.20, clip b rises 0.15; pooled drops 0.025.
    recall = fields["detection_recall_vehicle"]
    assert recall["pooled"]["per_clip_regressed"] == ["a"]
    assert recall["status"] == "PASS"
    assert recall["pooled"]["delta"] == pytest.approx(-0.025)


def test_different_policy_settings_give_no_verdict_but_detection_is_still_compared():
    other = dict(POLICY, seeds=[0, 1, 2])
    fields = compare(rows(row("a", policy_metadata=other), row("b")), BASE)["fields"]
    assert fields["policy_trajectory_gap_m"]["status"] == "NO_VERDICT"
    assert fields["policy_trajectory_gap_m"]["clips"]["a"]["reason"] == "policy settings differ"
    assert fields["detection_recall_vehicle"]["status"] == "PASS"


def test_detector_identity_ignores_library_versions():
    newer = {"confidence": 0.5, "iou": 0.5, "sample_every": 10, "detector": dict(DETECTOR, transformers="5.18.0")}
    other = {"confidence": 0.5, "iou": 0.5, "sample_every": 10, "detector": dict(DETECTOR, revision="def")}
    assert compare(rows(row("a", detection_metadata=newer), row("b")), BASE)["overall"] == "PASS"
    fields = compare(rows(row("a", detection_metadata=other), row("b")), BASE)["fields"]
    assert fields["detection_recall_vru"]["status"] == "NO_VERDICT"


def test_different_frame_selection_gives_no_verdict():
    shifted = {"confidence": 0.5, "iou": 0.5, "sample_every": 10, "detector": dict(DETECTOR), "frames_sha256": "f"}
    fields = compare(rows(row("a", detection_metadata=shifted), row("b")), BASE)["fields"]
    assert fields["detection_recall_vehicle"]["status"] == "NO_VERDICT"
    assert fields["detection_recall_vehicle"]["clips"]["a"]["reason"] == "detection settings differ"
    assert fields["policy_trajectory_gap_m"]["status"] == "PASS"


def test_missing_values_are_reported_never_passed():
    gone = row("a")
    del gone["policy_trajectory_gap_m"]
    gone["policy_trajectory_gap_m_absent_reason"] = "policy run failed"
    fields = compare(rows(gone, row("b")), BASE)["fields"]
    assert fields["policy_trajectory_gap_m"]["clips"]["a"] == {"status": "ABSENT", "reason": "policy run failed"}
    assert fields["policy_trajectory_gap_m"]["status"] == "NO_VERDICT"
    missing_clip = compare(rows(row("a")), BASE)
    assert missing_clip["fields"]["detection_recall_vru"]["clips"]["b"]["reason"] == "no candidate row"
    assert missing_clip["overall"] == "NO_VERDICT"


def test_fields_no_row_has_are_not_measured():
    def bare(clip, version):
        return {k: v for k, v in row(clip, version=version).items() if not k.startswith("detection_")}

    result = compare(rows(bare("a", "26.12.1-aaaaaaaa")), rows(bare("a", "26.11.0-bbbbbbbb")))
    assert result["fields"]["detection_recall_vehicle"]["status"] == "NOT_MEASURED"
    assert result["overall"] == "PASS"


def test_repeat_run_gives_the_uncertainty():
    repeat = rows(row("a", gap=1.1, version="26.11.0-bbbbbbbb"), row("b", gap=0.9, version="26.11.0-bbbbbbbb"))
    gap = compare(rows(row("a"), row("b")), BASE, repeat)["fields"]["policy_trajectory_gap_m"]
    assert gap["pooled"]["uncertainty_source"] == "repeat"
    assert gap["pooled"]["uncertainty"] == pytest.approx(0.1)


def test_repeat_from_another_build_gives_no_verdict():
    candidate = rows(row("a", gap=2.0), row("b", gap=0.0))
    result = compare(candidate, BASE, repeat=candidate)
    assert (result["overall"], result["repeat_reason"]) == ("NO_VERDICT", "repeat build differs from baseline")
    assert result["fields"]["policy_trajectory_gap_m"]["pooled"]["uncertainty_source"] == "within-run"


@pytest.mark.parametrize("tp, status", [(700, "PASS"), (699, "REGRESSED")])
def test_a_drop_of_exactly_the_tolerance_passes(tp, status):
    base = rows(row("a", tp=800, fn=200, version="26.11.0-bbbbbbbb"))
    result = compare(rows(row("a", tp=tp, fn=1000 - tp)), base)
    assert result["fields"]["detection_recall_vehicle"]["pooled"]["status"] == status


@pytest.mark.parametrize(
    "version, status, overall",
    [
        ("26.12.150-180fde62", "verified", "PASS"),
        ("27.1.0-180fde62", "verified", "PASS"),
        ("26.11.0-180fde62", "rejected", "NO_VERDICT"),
        ("26.10.40-180fde62", "rejected", "NO_VERDICT"),
        ("26.12.150-180fde62+dirty", "rejected", "NO_VERDICT"),
        ("weekly-20261207", "rejected", "NO_VERDICT"),
        (None, "unverified", "NO_VERDICT"),
    ],
)
def test_candidate_build(version, status, overall):
    result = compare(rows(row("a", version=version), row("b", version=version)), BASE)
    assert (result["candidate_build"]["status"], result["overall"]) == (status, overall)


def test_candidate_rows_from_two_builds_are_rejected():
    result = compare(rows(row("a"), row("b", version="26.12.2-cccccccc")), BASE)
    assert result["candidate_build"]["reason"] == "candidate rows come from more than one build"


def test_unverified_build_keeps_a_regression():
    result = compare(rows(row("a", version=None, gap=2.0), row("b", version=None, gap=2.0)), BASE)
    assert result["overall"] == "REGRESSED"


def test_candidate_equal_to_baseline_is_rejected():
    result = compare(BASE, BASE)
    assert result["candidate_build"]["reason"] == "candidate is the baseline build"


def test_cli_writes_the_result_and_exit_code(tmp_path):
    for side, items in (("cand", [row("a", gap=2.0), row("b", gap=2.0)]), ("base", BASE.values())):
        for r in items:
            (tmp_path / side / r["clip_id"]).mkdir(parents=True)
            (tmp_path / side / r["clip_id"] / "benchmark_row.json").write_text(json.dumps(r))
    out = tmp_path / "compare.json"
    code = main([f"--candidate={tmp_path / 'cand'}", f"--baseline={tmp_path / 'base'}", f"--output={out}"])
    doc = json.loads(out.read_text())
    assert (code, doc["overall"], doc["schema"]) == (3, "REGRESSED", "nurec-benchmark-compare/1")
    assert doc["unconfirmed"]["k"] == 2.0
