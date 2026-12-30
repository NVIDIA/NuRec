# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Roll per-clip benchmark rows up into one CSV, every metric followed by its absent reason.

The roll-up refuses to write a CSV with a missing, extra or duplicate clip, a value that also has a
reason, a value with no reason, a field the column list does not document, or a reason that looks
transient and should be rerun.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import pathlib
import re
import sys

from typing import Any, Optional


# (pattern, reason key) in CSV order. A reason key of None means the column carries no absent
# reason. The README's "Published columns" table lists the same patterns.
COLUMNS: list[tuple[str, Optional[str]]] = [
    ("clip_id", None),
    ("expected_camera_count", None),
    ("warnings", None),
    ("gpu_driver_version", "gpu_driver_version_absent_reason"),
    ("nre_version", "fidelity_absent_reason"),
    ("hardware", "fidelity_absent_reason"),
    ("metrics_schema_version", "fidelity_absent_reason"),
    ("camera_count", "fidelity_absent_reason"),
    ("camera_psnr_*cam", "fidelity_absent_reason"),
    ("lidar_*", "fidelity_absent_reason"),
    ("camera_psnr", "rgb_absent_reason"),
    ("camera_ssim", "rgb_absent_reason"),
    ("camera_lpips", "rgb_absent_reason"),
    ("rgb_frame_count", "rgb_absent_reason"),
    ("render_camera_count", "rgb_absent_reason"),
    ("render_quality_worst_5_frame_mean", "rgb_absent_reason"),
    ("render_quality_metadata", None),
    ("single_camera_render_rate_fps", "render_rate_absent_reason"),
    ("render_rate_timing_method", "render_rate_absent_reason"),
    ("render_ms_mean", "render_rate_absent_reason"),
    ("object_*", "object_level_absent_reason"),
    ("reconstruction_seconds", "reconstruction_seconds_absent_reason"),
    ("phase_seconds_*", "reconstruction_seconds_absent_reason"),
    ("detection_metadata", None),
    ("detection_*", "detection_absent_reason"),
    ("policy_metadata", None),
    ("policy_trajectory_*", "policy_absent_reason"),
    ("policy_t0_count", "policy_absent_reason"),
    ("policy_probe_metadata", None),
    ("policy_probe_*", "policy_probe_absent_reason"),
]
GROUP_REASONS = {r for _, r in COLUMNS if r}
# Tier 2.5 columns of the published schema, present even in a cohort the detector has not run on.
FIXED_COLUMNS = [
    f"detection_{metric}_{group}"
    for metric in ("recall", "precision", "tp", "fp", "fn")
    for group in ("vehicle", "vru")
] + ["detection_frame_count"]
NOT_RUN = "not run for this cohort"
TRANSIENT = re.compile(
    r"time(d )?out|connection (reset|refused|aborted|error)|temporar(il)?y unavailable|out of memory|\bOOM\b"
    r"|(HTTP|status)\W*5\d\d|\b5\d\d (server|bad gateway|service unavailable|gateway timeout)"
    r"|too many requests|rate limit|name resolution|max retries",
    re.IGNORECASE,
)


def column_of(key: str) -> Optional[tuple[str, Optional[str]]]:
    return next(((p, r) for p, r in COLUMNS if fnmatch.fnmatchcase(key, p)), None)


def rollup(clips: list[str], rows: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """CSV header and records, or the errors that stop the roll-up."""
    errors: list[str] = []
    by_clip: dict[str, dict[str, Any]] = {}
    for row in rows:
        clip = str(row.get("clip_id"))
        if clip in by_clip:
            errors.append(f"duplicate row for clip {clip}")
        by_clip[clip] = row
    errors += [f"clip {c} listed more than once" for c in dict.fromkeys(c for c in clips if clips.count(c) > 1)]
    errors += [f"missing row for clip {c}" for c in clips if c not in by_clip]
    errors += [f"row for clip {c} not in the clip list" for c in by_clip if c not in clips]

    names: dict[str, tuple[str, Optional[str]]] = {}  # column -> (pattern, reason key)
    seen: set[Optional[str]] = set()  # stages some row has a value or a reason for
    for row in by_clip.values():
        for key in row:
            if key in GROUP_REASONS:
                seen.add(key)
                continue
            base = key.removesuffix("_absent_reason")
            column = column_of(base)
            if column is None or (key != base and column[1] is None):
                errors.append(f"clip {row.get('clip_id')}: undocumented field {key}")
            else:
                names[base] = column
                seen.add(column[1])
    for name in FIXED_COLUMNS:
        column = column_of(name)
        assert column
        names.setdefault(name, column)
    order = {p: i for i, (p, _) in enumerate(COLUMNS)}
    ordered = sorted(names, key=lambda n: (order[names[n][0]], n))
    # A stage with no value columns in the cohort still gets its reason column: the stage's own
    # reason where rows give one, or "not run for this cohort" when no row mentions the stage.
    used = {r for _, r in names.values()}
    bare = [r for r in dict.fromkeys(r for _, r in COLUMNS if r) if r not in used]
    mentioned = {r for r in bare for row in by_clip.values() if r in row}
    header: list[str] = []
    for name in ordered:
        header += [name, name + "_absent_reason"] if names[name][1] else [name]
    header += bare

    records = []
    for clip in clips:
        if clip not in by_clip:
            continue
        row = by_clip[clip]
        record: dict[str, Any] = {}
        for name in ordered:
            value, group = row.get(name), names[name][1]
            record[name] = json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
            if not group:
                continue
            reason = row.get(name + "_absent_reason") or row.get(group) or (NOT_RUN if group not in seen else None)
            if value is not None and reason:
                errors.append(f"clip {clip}: {name} has a value and an absent reason")
            elif value is None and not reason:
                errors.append(f"clip {clip}: {name} has neither a value nor an absent reason")
            record[name + "_absent_reason"] = reason if value is None else None
        for group in bare:
            reason = row.get(group) if group in mentioned else NOT_RUN
            if not reason:
                errors.append(f"clip {clip}: {group.removesuffix('_absent_reason')} has no values and no reason")
            record[group] = reason
        for key, reason in record.items():
            if key.endswith("_absent_reason") and reason and TRANSIENT.search(reason):
                errors.append(f"clip {clip}: {key} looks transient, rerun: {reason}")
        records.append(record)
    return header, records, errors


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", required=True, help="Text file with one expected clip ID per line.")
    parser.add_argument("--output", required=True, help="CSV to write.")
    parser.add_argument("rows", nargs="+", help="benchmark_row.json files.")
    args = parser.parse_args(argv)
    clips = [line.strip() for line in pathlib.Path(args.clips).read_text().splitlines() if line.strip()]
    header, records, errors = rollup(clips, [json.loads(pathlib.Path(p).read_text()) for p in args.rows])
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(f"{len(errors)} errors; no CSV written", file=sys.stderr)
        return 1
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, header)
        writer.writeheader()
        writer.writerows(records)
    print(f"wrote {args.output}: {len(records)} clips, {len(header)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
