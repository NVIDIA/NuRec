# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reduce one clip's metric files to a benchmark row, with reasons for missing values."""

from __future__ import annotations

import json
import math
import os
import re

from typing import Any, Optional

import click
import yaml

from apps.av.benchmark.policy_metrics import load_policy_metrics, reduce_policy_probe


# The published render rate is the CUDA-event measurement. Wall clock is carried beside it, never
# substituted: mixing the two across releases reads as a regression that did not happen.
RENDER_RATE_SOURCE = "cuda_ms"
RENDER_RATE_FALLBACK = "render_time_ms"
TIMING_METHOD = {"cuda_ms": "cuda_event", "render_time_ms": "wall_clock"}

# Group object metrics into vehicles, vulnerable road users and other objects.
# Unlisted classes count as "other".
VEHICLE_CLASSES = frozenset(
    {"automobile", "car", "heavy_truck", "truck", "bus", "trailer", "train", "train_or_tram_car", "other_vehicle"}
)
VRU_CLASSES = frozenset(
    {
        "pedestrian",
        "person",
        "person_group",
        "stroller",
        "rider",
        "bicycle",
        "bicycle_with_rider",
        "cyclist",
        "cycle",
        "motorcycle",
        "motorcycle_with_rider",
    }
)
DRIVER_VERSION_FILE = "/proc/driver/nvidia/version"


def _load(path: Optional[str]) -> Optional[dict]:
    if not path:
        return None
    with open(path) as handle:
        return yaml.safe_load(handle)


def _aggregated(doc: Optional[dict], key: str) -> Optional[float]:
    value = ((doc or {}).get("aggregated_metrics") or {}).get(key)
    return value.get("value") if isinstance(value, dict) else None


def _cameras(doc: Optional[dict]) -> set[str]:
    cameras: set[str] = set()
    for sensors in (((doc or {}).get("metrics") or {}).get("per_sequence") or {}).values():
        cameras |= set((sensors or {}).get("per_camera") or {})
    return cameras


def _object_result(doc: dict, metric: str) -> dict:
    for entry in ((doc.get("metrics") or {}).get(metric) or {}).get("aggregated_results") or []:
        if entry.get("method") == "mean":
            return entry.get("result") or {}
    return {}


def _group(name: str) -> str:
    name = name.lower()
    if name in VEHICLE_CLASSES:
        return "vehicle"
    return "vru" if name in VRU_CLASSES else "other"


def _weighted(per_class: dict, names: list[str], key: str) -> Optional[float]:
    """Mean over classes weighted by the values behind each class mean, the evaluator's own weighting.

    The weight is the class's `<metric>_count` of finite values, or `num_objects` where the evaluator
    reports no count. A class with no finite value drops out.
    """
    count_key = key.removesuffix("_mean") + "_count"
    weights = {n: per_class[n].get(count_key, per_class[n].get("num_objects")) or 0 for n in names}
    used = [n for n in names if weights[n]]
    if not used or any(key not in per_class[n] for n in used):
        return None
    weights_used = [weights[n] for n in used]
    return sum(per_class[n][key] * w for n, w in zip(used, weights_used)) / sum(weights_used)


def gpu_driver_version(text: Optional[str]) -> Optional[str]:
    """Kernel driver version from the first line of /proc/driver/nvidia/version."""
    match = re.search(r"\s(\d+\.\d+(?:\.\d+)*)(?:\s|$)", (text or "").splitlines()[0] if text else "")
    return match.group(1) if match else None


def camera_count(cameras: str) -> int:
    """Number of cameras in a Hydra list string such as "[a,b,c]"."""
    return len([c for c in cameras.strip().strip("[]").split(",") if c.strip()])


def _put(row: dict[str, Any], field: str, value: Any, reason: str) -> None:
    """Write a published metric, or the reason it has no value."""
    if isinstance(value, float) and not math.isfinite(value):
        # An aggregate over zero finite samples is NaN; published as absent, since NaN is not JSON.
        row[field + "_absent_reason"] = "%s is not finite (%r)" % (field, value)
    elif value is None:
        row[field + "_absent_reason"] = reason
    else:
        row[field] = value


def detection_fields(path: str) -> dict[str, Any]:
    """Pool eval-detection-consistency's per-class counts into vehicle and VRU agreement."""
    try:
        with open(path) as handle:
            doc = json.load(handle)
        if not isinstance(doc, dict) or doc.get("schema") != "nurec-detection-consistency/1":
            raise ValueError("expected schema nurec-detection-consistency/1")
        if "absent_reason" in doc:
            return {"detection_absent_reason": doc["absent_reason"]}
        counts_valid = all(
            type(c[k]) is int and c[k] >= 0 for c in doc["per_class"].values() for k in ("tp", "fp", "fn")
        )
        if type(doc["frame_pairs"]) is not int or doc["frame_pairs"] < 1 or not counts_valid:
            raise ValueError("frame_pairs must be a positive integer and counts non-negative integers")
        row: dict[str, Any] = {"detection_frame_count": doc["frame_pairs"]}
        groups = {}
        for group in ("vehicle", "vru"):
            groups[group] = [n for n in doc["labels"] if _group(n) == group]
            counts = [c for n, c in doc["per_class"].items() if _group(n) == group]
            tp, fp, fn = (sum(c[k] for c in counts) for k in ("tp", "fp", "fn"))
            row.update({f"detection_tp_{group}": tp, f"detection_fp_{group}": fp, f"detection_fn_{group}": fn})
            recall, precision = (tp / (tp + n) if tp + n else None for n in (fn, fp))
            _put(row, "detection_recall_" + group, recall, f"no {group} detected in recorded frames")
            _put(row, "detection_precision_" + group, precision, f"no {group} detected in NuRec frames")
        keys = (
            "detector",
            "confidence",
            "iou",
            "sample_every",
            "camera",
            "image_size",
            "ego_mask_sha256",
            "frames_sha256",
            "seconds",
        )
        row["detection_metadata"] = {k: doc[k] for k in keys} | {"class_groups": groups}
        json.dumps(row, allow_nan=False)  # Reject non-finite metadata here, not in the row's final write.
        return row
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"detection_absent_reason": f"cannot read detection consistency {path}: {exc}"}


def _render_quality_fields(summary: Any, clip_id: str | None) -> dict[str, Any]:
    """Only the five-frame metric is published; other window sizes stay in the summary."""
    field = "render_quality_worst_5_frame_mean"
    try:
        if not clip_id:
            raise ValueError("a benchmark row --clip-id is required for the classifier score")
        if summary["clip_id"] != clip_id:
            raise ValueError("summary clip_id does not match the benchmark row")
        window = summary["window_frames"]
        if type(window) is not int or window < 1:
            raise ValueError("invalid window_frames")
        if window != 5:
            return {}
        if "absent_reason" in summary:
            return {field + "_absent_reason": summary["absent_reason"]}
        score = summary["minimum_quality"]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("minimum_quality must be a number in [0, 1]")
        metadata = {key: summary[key] for key in ("checkpoint_sha256", "window_frames", "frames_scored")}
        if "model" in summary:
            metadata.update(model=summary["model"], revision=summary["revision"])
        return {field: score, "render_quality_metadata": metadata}
    except (ValueError, TypeError, KeyError) as exc:
        return {field + "_absent_reason": f"invalid render quality summary: {exc}"}


def build_row(
    validate_metrics: Optional[dict],
    rgb_metrics: Optional[dict],
    render_metrics: Optional[dict],
    manifest: Optional[dict] = None,
    clip_id: Optional[str] = None,
    object_metrics: Optional[dict] = None,
    expected_camera_count: int = 7,
    driver_version: Optional[str] = None,
) -> dict[str, Any]:
    """Map the chain's metric files onto the published row."""
    row: dict[str, Any] = {"clip_id": clip_id, "expected_camera_count": expected_camera_count}
    _put(row, "gpu_driver_version", driver_version, "no " + DRIVER_VERSION_FILE)

    if validate_metrics is None:
        row["fidelity_absent_reason"] = "validate wrote no metrics file"
    else:
        # The published "LiDAR return agreement" is raydrop accuracy; raydrop IoU is a different
        # quantity and is carried beside it rather than under the same name.
        for field, key in (
            ("camera_psnr_%dcam" % expected_camera_count, "test/psnr"),
            ("lidar_distance_mae", "test/depth_mae"),
            ("lidar_return_agreement", "test/raydrop_accuracy"),
            ("lidar_raydrop_iou", "test/raydrop_IoU"),
        ):
            _put(row, field, _aggregated(validate_metrics, key), "validate metrics carry no " + key)
        row["metrics_schema_version"] = validate_metrics.get("schema_version")
        row["hardware"] = validate_metrics.get("hardware")
        _put(
            row,
            "nre_version",
            (validate_metrics.get("program_version") or {}).get("version_string"),
            "validate metrics carry no program_version",
        )
        cameras = _cameras(validate_metrics)
        row["camera_count"] = len(cameras)
        if cameras and len(cameras) < expected_camera_count:
            # Silent on its own: a camera whose validation rays were all invalid vanishes here
            # while the renders still look correct.
            row["warnings"] = ["camera_dropout:%d/%d" % (len(cameras), expected_camera_count)]

    if rgb_metrics is None:
        row["rgb_absent_reason"] = "render metrics wrote no file"
    else:
        masked = ((rgb_metrics.get("cross_sequence_metrics") or {}).get("static_camera_mask")) or {}
        for source, published in (("psnr", "camera_psnr"), ("ssim", "camera_ssim"), ("lpips", "camera_lpips")):
            _put(row, published, (masked.get(source) or {}).get("avg"), "render metrics carry no %s average" % source)
        row["rgb_frame_count"] = (masked.get("psnr") or {}).get("cnt")
        row["render_camera_count"] = 1
        if "render_quality" in rgb_metrics:
            row.update(_render_quality_fields(rgb_metrics["render_quality"], clip_id))

    if render_metrics is None:
        row["render_rate_absent_reason"] = "render command wrote no metrics file"
    else:
        source = RENDER_RATE_SOURCE
        milliseconds = _aggregated(render_metrics, source)
        if milliseconds is None or not math.isfinite(milliseconds):
            source = RENDER_RATE_FALLBACK
            milliseconds = _aggregated(render_metrics, source)
        if milliseconds is not None and math.isfinite(milliseconds) and milliseconds > 0:
            row["single_camera_render_rate_fps"] = 1000.0 / milliseconds
            row["render_rate_timing_method"] = TIMING_METHOD[source]
            row["render_ms_mean"] = milliseconds
        else:
            row["render_rate_absent_reason"] = "render metrics carry no timing metric"

    if object_metrics is None:
        row["object_level_absent_reason"] = "object-level metrics wrote no file"
    else:
        perceptual = _object_result(object_metrics, "perceptual")
        semantic = _object_result(object_metrics, "semantic")
        for field, result, key in (
            ("object_perceptual_score", perceptual, "object_level_perceptual"),
            ("object_semantic_score", semantic, "object_level_semantic"),
        ):
            _put(row, field, (result.get("values") or {}).get(key), "object metrics carry no " + key)
        per_class = (perceptual.get("metadata") or {}).get("per_class") or {}
        semantic_per_class = (semantic.get("metadata") or {}).get("per_class") or {}
        row["object_count"] = sum(c.get("num_objects") or 0 for c in per_class.values())
        row["object_track_count"] = len((perceptual.get("metadata") or {}).get("per_track") or {})
        for group in ("vehicle", "vru", "other"):
            names = [n for n in per_class if _group(n) == group]
            count = sum(per_class[n].get("num_objects") or 0 for n in names)
            row["object_count_" + group] = count
            for field, classes, key in (
                ("object_perceptual_", per_class, "perceptual_score_mean"),
                ("object_semantic_", semantic_per_class, "semantic_raw_mean"),
                ("object_psnr_", per_class, "psnr_mean"),
            ):
                reason = "no %s objects scored" % group if not count else "object metrics carry no " + key
                present = [n for n in names if n in classes]
                value = _weighted(classes, present, key) if count and len(present) == len(names) else None
                _put(row, field + group, value, reason)

    # Runners update the manifest after each task, so the benchmark-row task can publish the
    # completed reconstruction phase timings. The row still supports callers without a manifest.
    if manifest is None:
        row["reconstruction_seconds_absent_reason"] = "runner manifest not supplied"
    else:
        _put(
            row,
            "reconstruction_seconds",
            manifest.get("reconstruction_seconds"),
            "runner manifest carries no reconstruction_seconds",
        )
        for phase, seconds in (manifest.get("phase_seconds") or {}).items():
            row["phase_seconds_" + phase] = seconds

    return row


@click.command("benchmark-row")
@click.option(
    "--validate-metrics",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="metrics.yaml written by the validate task.",
)
@click.option(
    "--rgb-metrics",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="rendering_metrics.yaml written by the render-metrics task.",
)
@click.option(
    "--render-metrics",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="metrics.yaml written by the render task.",
)
@click.option(
    "--manifest",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Runner manifest, for the reconstruction-time rows.",
)
@click.option(
    "--object-metrics",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="metrics.yaml written by the object-level render-metrics task.",
)
@click.option(
    "--policy-trajectories",
    type=click.Path(readable=False),  # Let the reducer report unreadable files as absent too.
    default=None,
    help="Optional policy_openloop.py JSON; missing or invalid files produce a policy absence reason.",
)
@click.option(
    "--policy-probe",
    type=click.Path(readable=False),
    default=None,
    help="Optional policy_openloop.py --degrade JSON; missing or invalid files produce a probe absence reason.",
)
@click.option(
    "--detection-consistency",
    type=click.Path(readable=False),  # Let the reducer report unreadable files as absent too.
    default=None,
    help="Optional eval-detection-consistency JSON; missing or invalid files produce a detection absence reason.",
)
@click.option(
    "--cameras",
    required=True,
    help="Trained and validated camera set, as the spec's Hydra list, e.g. [a,b,c].",
)
@click.option("--clip-id", default=None, help="Clip the row describes.")
@click.option("--output-file", type=click.Path(dir_okay=False), required=True)
def cli(
    validate_metrics,
    rgb_metrics,
    render_metrics,
    manifest,
    object_metrics,
    policy_trajectories,
    policy_probe,
    detection_consistency,
    cameras,
    clip_id,
    output_file,
):
    """Reduce one clip's metric files to the benchmark's published row."""
    expected = camera_count(cameras)
    if not expected:
        raise click.BadParameter("names no camera", param_hint="--cameras")
    driver = None
    if os.path.exists(DRIVER_VERSION_FILE):
        with open(DRIVER_VERSION_FILE) as handle:
            driver = gpu_driver_version(handle.read())
    row = build_row(
        _load(validate_metrics),
        _load(rgb_metrics),
        _load(render_metrics),
        _load(manifest),
        clip_id,
        object_metrics=_load(object_metrics),
        expected_camera_count=expected,
        driver_version=driver,
    )
    if policy_trajectories:
        row.update(load_policy_metrics(policy_trajectories, clip_id))
    if policy_probe:
        # Without --clip-id, the probe must still describe the trajectories' clip.
        probe_clip = clip_id or row.get("policy_metadata", {}).get("clip_id")
        row.update(load_policy_metrics(policy_probe, probe_clip, reduce_policy_probe, "policy_probe"))
    if detection_consistency:
        row.update(detection_fields(detection_consistency))
    with open(output_file, "w") as handle:
        json.dump(row, handle, indent=2, sort_keys=True, allow_nan=False)
    click.echo("wrote %s" % output_file)


if __name__ == "__main__":
    cli()
