# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reduce policy_openloop.py's paired XY trajectories to per-clip Tier 3 metrics."""

from __future__ import annotations

import json

from itertools import combinations
from typing import Any, Callable

import numpy as np


def reduce_policy_trajectories(doc: dict, clip_id: str | None = None) -> dict:
    """Compute gap, real cross-seed floor and spread change in metres, with SEs over t0.

    Gap is the horizon-averaged distance between sample-mean trajectories, paired by seed.
    Floor uses the same distance between every distinct pair of real seeds. Spread is the
    RMS distance of candidates from their sample mean at each horizon step, averaged over
    the horizon and seeds. Its change is NuRec minus real. Seeds are averaged within each
    t0 before computing any standard error; neither seeds nor horizon steps are replicates.
    """
    if not isinstance(doc, dict) or doc.get("schema") != "nurec-t3-trajectories/1":
        raise ValueError("expected schema nurec-t3-trajectories/1")
    if not isinstance(doc.get("clip_id"), str) or not doc["clip_id"]:
        raise ValueError("missing clip_id")
    if clip_id is not None and doc["clip_id"] != clip_id:
        raise ValueError(f"trajectories clip_id {doc['clip_id']!r} differs from row {clip_id!r}")
    seeds = doc["seeds"]
    if (
        not isinstance(seeds, list)
        or len(seeds) < 2
        or any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("at least two distinct integer seeds are required for the cross-seed floor")
    num_samples = doc["num_samples"]
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("num_samples must be at least two to measure spread")
    entries = doc["t0"]
    if not isinstance(entries, list) or not entries or any(not isinstance(e, dict) for e in entries):
        raise ValueError("t0 must be a nonempty list of trajectory records")
    timestamps = [entry["t0_us"] for entry in entries]
    if any(type(t) is not int for t in timestamps) or len(set(timestamps)) != len(timestamps):
        raise ValueError("t0_us values must be distinct integers")

    # Axes: condition, t0, seed, sample, horizon, XY. A single array also enforces matching
    # shapes across conditions and timestamps, rather than allowing NumPy broadcasting.
    xy = np.asarray([[entry[condition] for entry in entries] for condition in ("real", "nurec")])
    if (
        xy.ndim != 6
        or xy.shape[2:4] != (len(seeds), num_samples)
        or xy.shape[4] == 0
        or xy.shape[5] != 2
        or xy.dtype.kind not in "fiu"
    ):
        raise ValueError("real and nurec must have matching numeric [seed, sample, horizon, 2] shapes")
    xy = xy.astype(np.float64)
    if not np.isfinite(xy).all():
        raise ValueError("trajectories must contain only finite coordinates")

    with np.errstate(over="raise", invalid="raise"):
        mean = xy.mean(axis=3)
        gap = np.linalg.norm(mean[1] - mean[0], axis=-1).mean(axis=(1, 2))
        floor = np.mean(
            [
                np.linalg.norm(mean[0, :, i] - mean[0, :, j], axis=-1).mean(axis=1)
                for i, j in combinations(range(len(seeds)), 2)
            ],
            axis=0,
        )
        squared_distance = np.square(xy - mean[:, :, :, None]).sum(axis=-1)
        spread = np.sqrt(squared_distance.mean(axis=3)).mean(axis=(2, 3))
        row: dict[str, Any] = {"policy_t0_count": len(entries)}
        for name, values in (
            ("trajectory_gap", gap),
            ("trajectory_gap_floor", floor),
            ("trajectory_spread_change", spread[1] - spread[0]),
        ):
            row[f"policy_{name}_m"] = float(values.mean())
            if len(entries) > 1:
                row[f"policy_{name}_se_m"] = float(values.std(ddof=1) / np.sqrt(len(entries)))
            else:
                row[f"policy_{name}_se_m_absent_reason"] = "at least two t0 values are required for a standard error"

    # Carry the runner's provenance so downstream comparisons can check compatibility.
    row["policy_metadata"] = {
        key: doc[key]
        for key in (
            "schema",
            "clip_id",
            "model",
            "revision",
            "dataset_revision",
            "policy_version",
            "torch",
            "gpus",
            "seeds",
            "num_samples",
            "top_p",
            "temperature",
        )
        if key in doc
    }
    return row


def reduce_policy_probe(doc: dict, clip_id: str | None = None) -> dict:
    """Gap between real and degraded-real trajectories per level, against the real cross-seed floor.

    Each level is reduced as if its degraded frames were the NuRec condition. The gap ratio is the
    largest strongest-level gap over the floor across kinds; levels are stored mildest first.
    """
    if not isinstance(doc, dict) or doc.get("schema") != "nurec-t3-probe/1":
        raise ValueError("expected schema nurec-t3-probe/1")
    levels = doc.get("levels")
    if not isinstance(levels, list) or not levels:
        raise ValueError("levels must be a nonempty list")
    row: dict[str, Any] = {}
    strongest: dict[str, float] = {}
    for kind, level in levels:
        level_doc = {
            **doc,
            "schema": "nurec-t3-trajectories/1",
            "t0": [
                {"t0_us": entry["t0_us"], "real": entry["real"], "nurec": entry["degraded"][f"{kind}:{level}"]}
                for entry in doc["t0"]
            ],
        }
        reduced = reduce_policy_trajectories(level_doc, clip_id)
        for suffix in ("m", "se_m", "se_m_absent_reason"):
            if f"policy_trajectory_gap_{suffix}" in reduced:
                row[f"policy_probe_{kind}_{level}_gap_{suffix}"] = reduced[f"policy_trajectory_gap_{suffix}"]
        row["policy_probe_gap_floor_m"] = reduced["policy_trajectory_gap_floor_m"]
        row["policy_probe_t0_count"] = reduced["policy_t0_count"]
        row["policy_probe_metadata"] = {
            **reduced["policy_metadata"],
            "schema": doc["schema"],
            "levels": levels,
            "cameras": doc.get("cameras"),
            "t0_us": [entry["t0_us"] for entry in doc["t0"]],
        }
        strongest[kind] = reduced["policy_trajectory_gap_m"]
    if row["policy_probe_gap_floor_m"] > 0:
        row["policy_probe_gap_ratio"] = max(strongest.values()) / row["policy_probe_gap_floor_m"]
    else:
        row["policy_probe_gap_ratio_absent_reason"] = "real seeds agree exactly, so the floor is zero"
    return row


def load_policy_metrics(
    path: str,
    clip_id: str | None = None,
    reduce: Callable[[dict, str | None], dict] = reduce_policy_trajectories,
    prefix: str = "policy",
) -> dict:
    """An explicitly requested but unreadable/invalid file is an absent metric, never zero."""
    try:
        with open(path) as handle:
            row = reduce(json.load(handle), clip_id)
        json.dumps(row, allow_nan=False)  # Reject non-finite provenance values too.
        return row
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, OverflowError, FloatingPointError) as exc:
        return {f"{prefix}_absent_reason": f"cannot reduce {path}: {exc}"}
