# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agreement between object detections on NuRec renders and on the recorded frames they replay.

One detector runs on both images of each frame pair. Boxes of the same class match one-to-one at
an IoU threshold; matched boxes are true positives, unmatched NuRec boxes false positives and
unmatched recorded boxes false negatives. Recorded-frame detections are pseudo-ground-truth, not
annotations, and objects the detector misses in both images do not count.

The detector is not bundled: the caller supplies a transformers object-detection checkpoint
(local directory or hub id). The README names the reference detector and where to get it.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

from typing import Any

import click
import numpy as np
import torch
import transformers

from PIL import Image
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

from nurec.benchmark.eval_rendering_metrics import find_image


SCHEMA = "nurec-detection-consistency/1"
NO_DETECTOR = "no detector configured (bring your own; see apps/av/benchmark/README.md)"


def match_counts(
    reference: tuple[np.ndarray, list[str]], rendered: tuple[np.ndarray, list[str]], iou: float
) -> dict[str, dict[str, int]]:
    """Per-class TP/FP/FN of a one-to-one matching of same-class boxes at IoU >= `iou`.

    The assignment maximises the number of matches first and their total IoU second.
    """
    counts = {}
    for label in sorted(set(reference[1]) | set(rendered[1])):
        real = torch.as_tensor(reference[0][[n == label for n in reference[1]]], dtype=torch.float64).reshape(-1, 4)
        fake = torch.as_tensor(rendered[0][[n == label for n in rendered[1]]], dtype=torch.float64).reshape(-1, 4)
        overlaps = box_iou(real, fake).numpy()
        valid = overlaps >= iou
        rows, cols = linear_sum_assignment(
            valid * (min(overlaps.shape) + 1) + np.where(valid, overlaps, 0), maximize=True
        )
        tp = int(valid[rows, cols].sum())
        counts[label] = {"tp": tp, "fp": len(fake) - tp, "fn": len(real) - tp}
    return counts


def frame_pairs(render_dir: str, gt_dir: str, camera: str, sample_every: int) -> list[tuple[str, str]]:
    """Every `sample_every`-th rendered PNG with the recorded frame of the same stem."""
    renders = sorted(f for f in os.listdir(os.path.join(render_dir, camera)) if f.lower().endswith(".png"))
    if not renders:
        raise ValueError(f"no rendered PNG for camera {camera} in {render_dir}")
    return [
        (
            os.path.join(render_dir, camera, name),
            find_image(os.path.join(gt_dir, "camera_images", camera, os.path.splitext(name)[0])),
        )
        for name in renders[::sample_every]
    ]


def _image(path: str, mode: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def _sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _size(path: str) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def load_detector(model: str, revision: str | None, device: str):
    # The reference evaluator's preprocessing; the fast processor moves more scores across the threshold.
    processor = transformers.AutoImageProcessor.from_pretrained(model, revision=revision, use_fast=False)
    detector = transformers.AutoModelForObjectDetection.from_pretrained(model, revision=revision, use_safetensors=True)
    return processor, detector.to(device).eval()


def detector_provenance(model: str, revision: str | None, processor: Any, detector: Any) -> dict[str, Any]:
    """What was run: the checkpoint's resolved hub commit or its local weights' SHA-256, the processor
    configuration and library versions. A checkpoint with neither commit nor weights is refused."""
    weights = sorted(f for f in os.listdir(model) if f.endswith(".safetensors")) if os.path.isdir(model) else []
    resolved = getattr(detector.config, "_commit_hash", None) or None
    if not weights and not resolved:
        raise ValueError(f"cannot identify detector {model}: no resolved hub commit and no local weights")
    return {
        "model": model,
        "revision": resolved,
        "requested_revision": revision,
        "weights_sha256": {f: _sha256(os.path.join(model, f)) for f in weights} or None,
        "architecture": type(detector).__name__,
        "processor": type(processor).__name__,
        "processor_config": json.loads(processor.to_json_string()),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
    }


def measure(
    pairs: list[tuple[str, str]],
    mask_path: str,
    confidence: float,
    iou: float,
    device: str,
    model: str,
    revision: str | None = None,
) -> dict[str, Any]:
    """Detect on every pair and sum per-class counts. Sizes and mask are checked before the model loads."""
    sizes = {_size(path) for pair in pairs for path in pair}
    if len(sizes) != 1:
        raise ValueError(f"resolution mismatch between renders and recorded frames: {sorted(sizes)}")
    if not os.path.isfile(mask_path):
        raise ValueError(f"missing camera mask {mask_path}")
    invalid = _image(mask_path, "L").astype(bool)  # nonzero = ego vehicle
    ((width, height),) = sizes
    if invalid.shape != (height, width):
        raise ValueError(f"camera mask {invalid.shape[::-1]} differs from frames {(width, height)}")

    processor, detector = load_detector(model, revision, device)
    names = detector.config.id2label
    totals: dict[str, dict[str, int]] = {}
    for pair in pairs:
        images = [_image(path, "RGB") for path in pair]
        for image in images:
            image[invalid] = 0
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = detector(**inputs)
        detections = []
        for d in processor.post_process_object_detection(
            outputs, threshold=confidence, target_sizes=[(height, width)] * 2
        ):
            # Clip to the frame and drop boxes left with no area.
            boxes = d["boxes"].cpu().numpy().clip(0, [width, height, width, height])
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            detections.append((boxes[keep], [names[int(i)] for i, k in zip(d["labels"], keep) if k]))
        rendered, recorded = detections  # each pair is (render, recorded frame)
        for label, counts in match_counts(recorded, rendered, iou).items():
            total = totals.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})
            for key, value in counts.items():
                total[key] += value
    frames = [os.path.splitext(os.path.basename(render))[0] for render, _ in pairs]
    return {
        "frame_pairs": len(pairs),
        "frames": frames,
        "frames_sha256": hashlib.sha256("\n".join(frames).encode()).hexdigest(),
        "image_size": [width, height],
        "labels": sorted(set(names.values()) - {"N/A"}),
        "per_class": totals,
        "detector": detector_provenance(model, revision, processor, detector),
    }


@click.command("eval-detection-consistency")
@click.option("--render-dir", type=click.Path(file_okay=False), required=True, help="Renders, one folder per camera.")
@click.option("--gt-dir", type=click.Path(file_okay=False), required=True, help="export-ncore-benchmark-gt output.")
@click.option("--camera-id", required=True)
@click.option("--sample-every", type=click.IntRange(min=1), default=10, show_default=True, help="Use every Nth frame.")
@click.option("--confidence", type=click.FloatRange(0, 1), default=0.5, show_default=True)
@click.option("--iou", type=click.FloatRange(0, 1, min_open=True), default=0.5, show_default=True, help="Inclusive.")
@click.option("--model", default="", help="Object-detection checkpoint: local directory or hub id. Empty: absent.")
@click.option("--model-revision", default="", help="Hub revision (commit) of --model.")
@click.option("--device", default="cuda", show_default=True)
@click.option("--output-file", type=click.Path(dir_okay=False), required=True)
def eval_detection_consistency(
    render_dir, gt_dir, camera_id, sample_every, confidence, iou, model, model_revision, device, output_file
):
    """Count detections that agree between NuRec renders and recorded frames.

    Any failure is written to the output as an absent reason and exits 0, so the measurement
    never stops the chain that runs it.
    """
    start = time.monotonic()
    doc: dict[str, Any] = {"schema": SCHEMA}
    try:
        if not model:
            raise ValueError(NO_DETECTOR)
        pairs = frame_pairs(render_dir, gt_dir, camera_id, sample_every)
        mask = os.path.join(gt_dir, "camera_ego_masks", camera_id + ".png")
        doc.update(measure(pairs, mask, confidence, iou, device, model, model_revision or None))
        doc.update(
            camera=camera_id, confidence=confidence, iou=iou, sample_every=sample_every, ego_mask_sha256=_sha256(mask)
        )
        doc["seconds"] = time.monotonic() - start
    except Exception as exc:  # noqa: BLE001 - every failure becomes the published absent reason
        doc = {"schema": SCHEMA, "absent_reason": f"{type(exc).__name__}: {exc}"}
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w") as handle:
        json.dump(doc, handle, indent=2, sort_keys=True)
    click.echo(f"wrote {output_file}" + (f" ({doc['absent_reason']})" if "absent_reason" in doc else ""))
