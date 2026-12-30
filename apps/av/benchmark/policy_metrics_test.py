# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import numpy as np
import pytest

from apps.av.benchmark.policy_metrics import load_policy_metrics, reduce_policy_probe, reduce_policy_trajectories


def _trajectories():
    """Two timestamps with hand-computable gap, floor, spread and standard errors."""
    entries = []
    for t, scale in enumerate((1, 2)):
        real = np.zeros((3, 2, 2, 2))  # seed, sample, horizon, XY
        real[..., 0] = np.array([0, 3, 9])[:, None, None] * scale
        real[..., 0] += np.array([-1, 1])[None, :, None]
        nurec = real.copy()
        nurec[..., 0] += np.array([-1, 1])[None, :, None] * np.array([2, 4]) * scale
        nurec[..., 1] = np.array([2, 6]) * scale
        entries.append({"t0_us": t * 2000000, "real": real.tolist(), "nurec": nurec.tolist()})
    return {
        "schema": "nurec-t3-trajectories/1",
        "clip_id": "clip-a",
        "seeds": [0, 1, 2],
        "num_samples": 2,
        "model": "test-policy",
        "revision": "pinned-revision",
        "dataset_revision": "pinned-dataset-revision",
        "gpus": ["test-gpu"],
        "t0": entries,
    }


def test_gap_floor_spread_and_standard_errors_over_t0():
    row = reduce_policy_trajectories(_trajectories(), "clip-a")
    # Per-t0 gap [4, 8], floor [6, 12], spread change [3, 6]. Each t0 has equal weight.
    for metric, mean, se in (
        ("trajectory_gap", 6, 2),
        ("trajectory_gap_floor", 9, 3),
        ("trajectory_spread_change", 4.5, 1.5),
    ):
        assert row[f"policy_{metric}_m"] == pytest.approx(mean)
        assert row[f"policy_{metric}_se_m"] == pytest.approx(se)
    assert row["policy_t0_count"] == 2
    assert row["policy_metadata"]["revision"] == "pinned-revision"
    assert row["policy_metadata"]["dataset_revision"] == "pinned-dataset-revision"
    assert row["policy_metadata"]["seeds"] == [0, 1, 2]
    json.dumps(row, allow_nan=False)


def test_identical_conditions_have_zero_gap_but_nonzero_sampling_floor():
    doc = _trajectories()
    for entry in doc["t0"]:
        entry["nurec"] = copy.deepcopy(entry["real"])
    row = reduce_policy_trajectories(doc)
    assert row["policy_trajectory_gap_m"] == 0
    assert row["policy_trajectory_gap_floor_m"] == 9
    assert row["policy_trajectory_spread_change_m"] == 0


def test_spread_change_is_signed():
    doc = _trajectories()
    for entry in doc["t0"]:
        entry["real"], entry["nurec"] = entry["nurec"], entry["real"]
    row = reduce_policy_trajectories(doc)
    assert row["policy_trajectory_spread_change_m"] == -4.5
    assert row["policy_trajectory_gap_m"] == 6


def test_candidates_are_unordered_and_gap_is_paired_by_seed():
    doc = _trajectories()
    for entry in doc["t0"]:
        entry["nurec"] = [samples[::-1] for samples in entry["nurec"]]
    assert reduce_policy_trajectories(doc) == reduce_policy_trajectories(_trajectories())
    # A change in opposite directions on different seeds must not cancel to a zero gap.
    for entry in doc["t0"]:
        real = np.asarray(entry["real"])
        nurec = real.copy()
        nurec[..., 1] += np.array([-3, 0, 3])[:, None, None]
        entry["nurec"] = nurec.tolist()
    assert reduce_policy_trajectories(doc)["policy_trajectory_gap_m"] == 2


def test_spread_is_rms_distance_in_xy():
    doc = _trajectories()
    doc["num_samples"] = 3
    for entry in doc["t0"]:
        real = np.zeros((3, 3, 2, 2))
        nurec = np.broadcast_to(np.array([[0, 0], [0, 0], [9, 12]])[None, :, None, :], real.shape)
        entry.update(real=real.tolist(), nurec=nurec.tolist())
    row = reduce_policy_trajectories(doc)
    assert row["policy_trajectory_gap_m"] == 5
    # Distances from the centroid (3, 4) are 5, 5, 10: RMS differs from mean distance.
    assert row["policy_trajectory_spread_change_m"] == pytest.approx(np.sqrt(50))
    assert row["policy_trajectory_gap_floor_m"] == 0


def test_one_t0_reports_means_but_not_zero_standard_errors():
    doc = _trajectories()
    doc["t0"] = doc["t0"][:1]
    row = reduce_policy_trajectories(doc)
    assert row["policy_trajectory_gap_m"] == 4
    for name in ("trajectory_gap", "trajectory_gap_floor", "trajectory_spread_change"):
        assert f"policy_{name}_se_m" not in row
        assert "at least two t0" in row[f"policy_{name}_se_m_absent_reason"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "unknown"),
        ("clip_id", None),
        ("seeds", [0]),
        ("seeds", [0, 0, 1]),
        ("seeds", [0, 1, "2"]),
        ("num_samples", 1),
        ("num_samples", 3),
        ("t0", []),
        ("t0", [None]),
        ("model", float("nan")),
    ],
)
def test_invalid_metadata_is_absent(tmp_path, field, value):
    doc = _trajectories()
    doc[field] = value
    path = tmp_path / "trajectories.json"
    path.write_text(json.dumps(doc))
    row = load_policy_metrics(str(path))
    assert list(row) == ["policy_absent_reason"]


@pytest.mark.parametrize("damage", ["mismatch", "ragged", "nonfinite", "missing", "duplicate_t0", "empty_horizon"])
def test_invalid_trajectories_are_absent(tmp_path, damage):
    doc = _trajectories()
    if damage == "mismatch":
        doc["t0"][0]["nurec"] = doc["t0"][0]["nurec"][:1]
    elif damage == "ragged":
        doc["t0"][0]["real"][0][0].pop()
    elif damage == "nonfinite":
        doc["t0"][0]["real"][0][0][0][0] = float("inf")
    elif damage == "missing":
        del doc["t0"][0]["real"]
    elif damage == "duplicate_t0":
        doc["t0"][1]["t0_us"] = doc["t0"][0]["t0_us"]
    elif damage == "empty_horizon":
        for entry in doc["t0"]:
            entry.update(real=[[[], []]] * 3, nurec=[[[], []]] * 3)
    path = tmp_path / "trajectories.json"
    path.write_text(json.dumps(doc))
    assert list(load_policy_metrics(str(path))) == ["policy_absent_reason"]


def test_wrong_clip_is_absent(tmp_path):
    path = tmp_path / "trajectories.json"
    path.write_text(json.dumps(_trajectories()))
    row = load_policy_metrics(str(path), "another-clip")
    assert "differs from row" in row["policy_absent_reason"]


@pytest.mark.parametrize("contents", [None, "not json", "null", "[]", "{}", b"\xff"])
def test_unreadable_or_invalid_files_are_absent(tmp_path, contents):
    path = tmp_path / "trajectories.json"
    if isinstance(contents, bytes):
        path.write_bytes(contents)
    elif contents is not None:
        path.write_text(contents)
    row = load_policy_metrics(str(path))
    assert list(row) == ["policy_absent_reason"]
    assert str(path) in row["policy_absent_reason"]


def _probe():
    doc = _trajectories()
    doc.update(schema="nurec-t3-probe/1", levels=[["blur", 0], ["blur", 8]], cameras=["cam"])
    for entry in doc["t0"]:
        entry["degraded"] = {"blur:0": copy.deepcopy(entry["real"]), "blur:8": entry.pop("nurec")}
    return doc


def test_probe_reports_gap_per_level_against_the_floor():
    row = reduce_policy_probe(_probe(), "clip-a")
    assert row["policy_probe_blur_0_gap_m"] == 0
    assert row["policy_probe_blur_8_gap_m"] == pytest.approx(6)
    assert row["policy_probe_blur_8_gap_se_m"] == pytest.approx(2)
    assert row["policy_probe_gap_floor_m"] == pytest.approx(9)
    assert row["policy_probe_gap_ratio"] == pytest.approx(6 / 9)
    assert row["policy_probe_t0_count"] == 2
    assert row["policy_probe_metadata"]["schema"] == "nurec-t3-probe/1"
    assert row["policy_probe_metadata"]["levels"] == [["blur", 0], ["blur", 8]]
    assert row["policy_probe_metadata"]["cameras"] == ["cam"]
    assert row["policy_probe_metadata"]["t0_us"] == [0, 2000000]
    json.dumps(row, allow_nan=False)


def test_probe_with_identical_seeds_has_no_ratio():
    doc = _probe()
    for entry in doc["t0"]:
        entry["real"] = [entry["real"][0]] * 3
        entry["degraded"] = {key: [value[0]] * 3 for key, value in entry["degraded"].items()}
    row = reduce_policy_probe(doc)
    assert "policy_probe_gap_ratio" not in row
    assert "policy_probe_gap_ratio_absent_reason" in row


@pytest.mark.parametrize("damage", ["schema", "missing_level"])
def test_invalid_probe_is_absent(tmp_path, damage):
    doc = _probe()
    if damage == "schema":
        doc["schema"] = "nurec-t3-trajectories/1"
    else:
        del doc["t0"][0]["degraded"]["blur:8"]
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(doc))
    assert list(load_policy_metrics(str(path), None, reduce_policy_probe, "policy_probe")) == [
        "policy_probe_absent_reason"
    ]
