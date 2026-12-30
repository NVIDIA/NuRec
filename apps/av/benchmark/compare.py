# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a candidate build's benchmark rows with a baseline release's rows on the same clips.

Each field gets a one-sided check: only a change in the worse direction beyond its tolerance, or
beyond K times the uncertainty of the change, is a regression. Rows produced with different policy
or detector settings yield no verdict, and a value missing on one side is reported with its reason.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys

from typing import Any, Optional


SCHEMA = "nurec-benchmark-compare/1"
K = 2.0
EXIT = {"PASS": 0, "NO_VERDICT": 2, "REGRESSED": 3}

# field: (worse direction, tolerance, family). +1 means an increase is worse.
FIELDS = {
    "policy_trajectory_gap_m": (+1, 0.0, "policy"),
    "policy_trajectory_spread_change_m": (+1, 0.0, "policy"),
    "detection_recall_vehicle": (-1, 0.10, "detection"),
    "detection_recall_vru": (-1, 0.10, "detection"),
    "detection_precision_vehicle": (-1, 0.10, "detection"),
    "detection_precision_vru": (-1, 0.10, "detection"),
}
GROUP_REASON = {"policy": "policy_absent_reason", "detection": "detection_absent_reason"}
POLICY_KEYS = ("model", "revision", "dataset_revision", "gpus", "seeds", "num_samples", "top_p", "temperature")
DETECTION_KEYS = ("confidence", "iou", "sample_every", "camera", "image_size", "ego_mask_sha256", "frames_sha256")
# nre_version as program_version writes it: MAJOR.MINOR.PATCH-SHA, "+dirty" for uncommitted changes.
NRE_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)-[0-9a-f]{8,}(\+dirty)?")


def load_rows(root: str) -> dict[str, dict[str, Any]]:
    """Every benchmark_row.json under root, by clip."""
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(pathlib.Path(root).rglob("benchmark_row.json")):
        row = json.loads(path.read_text())
        clip = row.get("clip_id")
        if not clip or clip in rows:
            raise ValueError(f"{path}: missing or duplicate clip_id {clip!r}")
        rows[clip] = row
    if not rows:
        raise ValueError(f"no benchmark_row.json under {root}")
    return rows


def settings(row: dict[str, Any], family: str) -> Any:
    """What must match for two rows' values of a family to be comparable."""
    if family == "policy":
        meta = row.get("policy_metadata") or {}
        return [meta.get(k) for k in POLICY_KEYS] + [row.get("policy_t0_count")]
    meta = row.get("detection_metadata") or {}
    detector = meta.get("detector") or {}
    # Library versions and the checkpoint's local path are reported but do not change the detector.
    identity = detector.get("weights_sha256") or [detector.get("model"), detector.get("revision")]
    return [meta.get(k) for k in DETECTION_KEYS] + [identity]


def counts(row: dict[str, Any], field: str) -> Optional[tuple[int, int]]:
    """Detection (successes, trials) behind a recall or precision value."""
    kind, group = field.split("_")[1:]
    tp, miss = row.get(f"detection_tp_{group}"), row.get(f"detection_{'fn' if kind == 'recall' else 'fp'}_{group}")
    if tp is None or miss is None or tp + miss == 0:
        return None
    return tp, tp + miss


def pool_counts(items: list[Optional[tuple[int, int]]]) -> Optional[tuple[int, int]]:
    if not items or any(i is None for i in items):
        return None
    return sum(i[0] for i in items if i), sum(i[1] for i in items if i)


def binomial_se(successes: int, trials: int) -> float:
    p = successes / trials
    return math.sqrt(p * (1 - p) / trials)


def side_se(row: dict[str, Any], field: str) -> Optional[float]:
    """Within-run standard error of one side's value."""
    if field.startswith("detection_"):
        c = counts(row, field)
        return binomial_se(*c) if c else None
    return row.get(field[: -len("_m")] + "_se_m")


def reason(row: Optional[dict[str, Any]], field: str, side: str) -> Optional[str]:
    if row is None:
        return f"no {side} row"
    if field in row:
        return None
    return row.get(field + "_absent_reason") or row.get(GROUP_REASON[FIELDS[field][2]]) or f"{side} row has no {field}"


def judge(worse: float, tolerance: float, uncertainty: Optional[float]) -> tuple[str, Optional[str]]:
    if uncertainty is None and tolerance == 0:
        return "NO_VERDICT", "no uncertainty for a zero tolerance"
    bound = max(tolerance, K * (uncertainty or 0.0))
    # A change of exactly the bound passes; isclose absorbs float error such as 0.8 - 0.7 > 0.1.
    return ("REGRESSED" if worse > bound and not math.isclose(worse, bound) else "PASS"), None


def compare_field(
    field: str,
    candidate: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    repeat: Optional[dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    sign, tolerance, family = FIELDS[field]
    rows = list(candidate.values()) + list(baseline.values())
    if not any(field in r or field + "_absent_reason" in r or GROUP_REASON[family] in r for r in rows):
        return {"status": "NOT_MEASURED", "clips": {}}
    noise = None
    if repeat is not None:
        drift = [
            repeat[c][field] - baseline[c][field]
            for c in baseline
            if field in baseline[c] and field in repeat.get(c, {})
        ]
        noise = statistics.stdev(drift) if len(drift) > 1 else None
    u: Optional[float]
    source: Optional[str]
    clips: dict[str, dict[str, Any]] = {}
    pooled_blockers: list[str] = []
    shared: list[str] = []
    for clip in sorted(set(candidate) | set(baseline)):
        c, b = candidate.get(clip), baseline.get(clip)
        rc, rb = reason(c, field, "candidate"), reason(b, field, "baseline")
        if c is not None and b is not None and rc and rb:
            clips[clip] = {"status": "ABSENT", "reason": f"both: {rb}"}
            continue
        if c is None or b is None or rc or rb:
            clips[clip] = {"status": "ABSENT", "reason": rc or rb}
            pooled_blockers.append(f"{clip}: {rc or rb}")
            continue
        if settings(c, family) != settings(b, family):
            clips[clip] = {"status": "NO_VERDICT", "reason": f"{family} settings differ"}
            pooled_blockers.append(f"{clip}: {family} settings differ")
            continue
        delta = c[field] - b[field]
        if noise is not None:
            u, source = noise, "repeat"
        else:
            sc, sb = side_se(c, field), side_se(b, field)
            u, source = (math.hypot(sc, sb), "within-run") if sc is not None and sb is not None else (None, None)
        status, why = judge(sign * delta, tolerance, u)
        clips[clip] = {"status": status, "delta": delta, "uncertainty": u, "uncertainty_source": source}
        if why:
            clips[clip]["reason"] = why
        shared.append(clip)

    pooled: dict[str, Any] = {"tolerance": tolerance, "k": K, "clips": len(shared)}
    if pooled_blockers:
        pooled.update(status="NO_VERDICT", reason="; ".join(pooled_blockers))
    elif not shared:
        pooled.update(status="NO_VERDICT", reason="no clip with a value on both sides")
    else:
        pc: Optional[tuple[int, int]] = None
        pb: Optional[tuple[int, int]] = None
        if family == "detection":
            pc = pool_counts([counts(candidate[c], field) for c in shared])
            pb = pool_counts([counts(baseline[c], field) for c in shared])
        if pc and pb:
            # Ratio of summed counts, as the row's own pooling over frames.
            delta = pc[0] / pc[1] - pb[0] / pb[1]
            u, source = math.hypot(binomial_se(*pc), binomial_se(*pb)), "within-run"
        else:
            delta = statistics.fmean(clips[c]["delta"] for c in shared)
            us = [clips[c]["uncertainty"] for c in shared]
            u = math.sqrt(sum(x * x for x in us)) / len(us) if None not in us else None
            source = clips[shared[0]]["uncertainty_source"]
        if noise is not None:
            u, source = noise / math.sqrt(len(shared)), "repeat"
        status, why = judge(sign * delta, tolerance, u)
        pooled.update(status=status, delta=delta, uncertainty=u, uncertainty_source=source)
        if why:
            pooled["reason"] = why
    pooled["per_clip_regressed"] = sorted(c for c, v in clips.items() if v["status"] == "REGRESSED")
    return {"status": pooled["status"], "pooled": pooled, "clips": clips}


def _semver(version: str) -> tuple[int, ...]:
    match = NRE_VERSION.fullmatch(version)
    assert match
    return tuple(int(x) for x in match.groups()[:3])


def candidate_build(candidate: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The candidate's build from its rows' nre_version, which must be one build newer than the baseline's."""
    versions = {r.get("nre_version") for r in candidate.values()}
    base: set[str] = {r["nre_version"] for r in baseline.values() if r.get("nre_version")}
    build: dict[str, Any] = {"nre_versions": sorted(v for v in versions if v)}
    if None in versions:
        build.update(status="unverified", reason="candidate rows without nre_version")
    elif len(versions) > 1:
        build.update(status="rejected", reason="candidate rows come from more than one build")
    elif not (match := NRE_VERSION.fullmatch(version := next(iter(versions)) or "")):
        build.update(status="rejected", reason=f"nre_version {version} is not a NuRec build version")
    elif match.group(4):
        build.update(status="rejected", reason="candidate was built with uncommitted changes")
    elif version in base:
        build.update(status="rejected", reason="candidate is the baseline build")
    elif not base or not all(NRE_VERSION.fullmatch(b) for b in base):
        build.update(status="unverified", reason="baseline rows without a NuRec build version")
    elif _semver(version) <= max(_semver(b) for b in base):
        build.update(status="rejected", reason="candidate is not newer than the baseline")
    else:
        build["status"] = "verified"
    return build


def repeat_mismatch(repeat: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> Optional[str]:
    """Why a repeat run cannot stand for the baseline's run-to-run noise, if it cannot."""
    if {r.get("nre_version") for r in repeat.values()} != {r.get("nre_version") for r in baseline.values()}:
        return "repeat build differs from baseline"
    if set(repeat) != set(baseline):
        return "repeat clips differ from baseline"
    for family in GROUP_REASON:
        if any(settings(repeat[c], family) != settings(baseline[c], family) for c in baseline):
            return f"repeat {family} settings differ from baseline"
    return None


def compare(candidate, baseline, repeat=None) -> dict[str, Any]:
    mismatch = repeat_mismatch(repeat, baseline) if repeat is not None else None
    fields = {f: compare_field(f, candidate, baseline, None if mismatch else repeat) for f in FIELDS}
    judged = [v["status"] for v in fields.values() if v["status"] != "NOT_MEASURED"]
    build = candidate_build(candidate, baseline)
    if build["status"] == "rejected" or mismatch or not judged:
        overall = "NO_VERDICT"
    elif "REGRESSED" in judged:
        overall = "REGRESSED"
    elif "NO_VERDICT" in judged or build["status"] == "unverified":
        overall = "NO_VERDICT"
    else:
        overall = "PASS"
    return {
        "schema": SCHEMA,
        "overall": overall,
        "candidate_build": build,
        **({"repeat_reason": mismatch} if mismatch else {}),
        "baseline_nre_versions": sorted({r.get("nre_version") for r in baseline.values()} - {None}),
        "unconfirmed": {"k": K} | {f"{f}.tolerance": FIELDS[f][1] for f in FIELDS},
        "fields": fields,
    }


def _fmt(x: Any) -> str:
    return "-" if x is None else f"{x:+.4f}" if isinstance(x, float) else str(x)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, help="Directory with the candidate build's rows.")
    parser.add_argument("--baseline", required=True, help="Directory with the baseline release's rows.")
    parser.add_argument("--repeat", help="Directory with a second run of the baseline build (run-to-run noise).")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = compare(
        load_rows(args.candidate), load_rows(args.baseline), load_rows(args.repeat) if args.repeat else None
    )
    pathlib.Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    print(f"candidate build: {result['candidate_build']['status']} {result['candidate_build'].get('reason', '')}")
    for field, v in result["fields"].items():
        p = v.get("pooled", {})
        print(
            f"{field:36} {v['status']:12} delta {_fmt(p.get('delta')):>8} u {_fmt(p.get('uncertainty')):>8}"
            f" ({p.get('uncertainty_source')}) regressed clips {p.get('per_clip_regressed', [])} {p.get('reason', '')}"
        )
    print(f"overall: {result['overall']}")
    return EXIT[result["overall"]]


if __name__ == "__main__":
    sys.exit(main())
