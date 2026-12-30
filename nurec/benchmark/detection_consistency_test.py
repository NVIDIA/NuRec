# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from click.testing import CliRunner
from PIL import Image

from nurec.benchmark.detection_consistency import (
    NO_DETECTOR,
    SCHEMA,
    eval_detection_consistency,
    frame_pairs,
    load_detector,
    match_counts,
    measure,
)


def boxes(*items):
    return np.array([box for box, _ in items], dtype=np.float32).reshape(-1, 4), [label for _, label in items]


def test_match_is_one_to_one():
    reference = boxes(([0, 0, 10, 10], "car"))
    rendered = boxes(([0, 0, 10, 10], "car"), ([0, 0, 10, 10], "car"))
    assert match_counts(reference, rendered, 0.5) == {"car": {"tp": 1, "fp": 1, "fn": 0}}


def test_iou_threshold_is_inclusive():
    # Intersection 50, union 100.
    assert match_counts(boxes(([0, 0, 10, 10], "car")), boxes(([0, 0, 10, 5], "car")), 0.5)["car"]["tp"] == 1
    assert match_counts(boxes(([0, 0, 10, 10], "car")), boxes(([0, 0, 10, 4], "car")), 0.5)["car"]["tp"] == 0


def test_classes_never_match_each_other():
    counts = match_counts(boxes(([0, 0, 10, 10], "car")), boxes(([0, 0, 10, 10], "truck")), 0.5)
    assert counts == {"car": {"tp": 0, "fp": 0, "fn": 1}, "truck": {"tp": 0, "fp": 1, "fn": 0}}


def test_assignment_maximises_matches_before_iou():
    # Greedy best-IoU pairs the first reference with the first render (0.67) and leaves the second unmatched.
    reference = boxes(([0, 0, 10, 10], "person"), ([5, 0, 15, 10], "person"))
    rendered = boxes(([2, 0, 12, 10], "person"), ([-3, 0, 7, 10], "person"))
    assert match_counts(reference, rendered, 0.5)["person"] == {"tp": 2, "fp": 0, "fn": 0}


def test_empty_sides():
    assert match_counts(boxes(), boxes(([0, 0, 1, 1], "bus")), 0.5) == {"bus": {"tp": 0, "fp": 1, "fn": 0}}
    assert match_counts(boxes(), boxes(), 0.5) == {}


def write_clip(root: Path, frames: int = 25, gt_size=(8, 6), mask: bool = True) -> tuple[Path, Path]:
    render, gt = root / "renders", root / "gt"
    (render / "cam").mkdir(parents=True)
    (gt / "camera_images/cam").mkdir(parents=True)
    (gt / "camera_ego_masks").mkdir()
    for i in range(frames):
        Image.new("RGB", (8, 6)).save(render / "cam" / f"{i:020d}.png")
        Image.new("RGB", gt_size).save(gt / "camera_images/cam" / f"{i:020d}.jpg")
    (render / "cam/cam.mp4").write_bytes(b"")
    if mask:
        Image.new("L", (8, 6)).save(gt / "camera_ego_masks/cam.png")
    return render, gt


def test_sampling_takes_every_nth_pair(tmp_path):
    render, gt = write_clip(tmp_path)
    pairs = frame_pairs(str(render), str(gt), "cam", 10)
    assert [Path(r).stem for r, _ in pairs] == [f"{i:020d}" for i in (0, 10, 20)]
    assert all(Path(g).suffix == ".jpg" for _, g in pairs)


def run(render, gt, output, camera="cam", model="fake"):
    result = CliRunner().invoke(
        eval_detection_consistency,
        [
            f"--render-dir={render}",
            f"--gt-dir={gt}",
            f"--camera-id={camera}",
            f"--model={model}",
            "--device=cpu",
            f"--output-file={output}",
        ],
    )
    assert result.exit_code == 0, result.output
    return json.loads(output.read_text())


@pytest.mark.parametrize(
    "case, reason",
    [
        ("size", "resolution mismatch"),
        ("missing_gt", "No image found"),
        ("mask", "missing camera mask"),
        ("camera", "No such file"),
        ("mask_size", "camera mask"),
    ],
)
def test_failures_become_absent_reasons_before_the_model_loads(tmp_path, case, reason):
    render, gt = write_clip(tmp_path, gt_size=(4, 3) if case == "size" else (8, 6), mask=case != "mask")
    if case == "missing_gt":
        (gt / "camera_images/cam" / f"{10:020d}.jpg").unlink()
    if case == "mask_size":
        Image.new("L", (4, 3)).save(gt / "camera_ego_masks/cam.png")
    with patch("nurec.benchmark.detection_consistency.load_detector", side_effect=AssertionError("loaded")):
        doc = run(render, gt, tmp_path / "out.json", camera="other" if case == "camera" else "cam")
    assert doc["schema"] == SCHEMA
    assert reason in doc["absent_reason"]


def test_no_detector_is_absent_without_loading_anything(tmp_path):
    render, gt = write_clip(tmp_path)
    with patch("nurec.benchmark.detection_consistency.load_detector", side_effect=AssertionError("loaded")):
        doc = run(render, gt, tmp_path / "out.json", model="")
    assert NO_DETECTOR in doc["absent_reason"]


@patch("transformers.AutoModelForObjectDetection.from_pretrained")
@patch("transformers.AutoImageProcessor.from_pretrained")
def test_detector_is_the_given_checkpoint(processor, model):
    load_detector("some/detector", "abc123", "cpu")
    for loader in (processor, model):
        assert loader.call_args.args == ("some/detector",)
        assert loader.call_args.kwargs["revision"] == "abc123"
    assert processor.call_args.kwargs["use_fast"] is False


class FakeProcessor:
    """Two cars in the render and one in the recorded frame; the processor sees (render, recorded)."""

    def __call__(self, images, return_tensors):
        return SimpleNamespace(to=lambda device: {})

    def to_json_string(self):
        return '{"size": {"height": 640, "width": 640}}'

    def post_process_object_detection(self, outputs, threshold, target_sizes):
        car = torch.tensor([[0.0, 0.0, 4.0, 3.0]])
        return [
            {"boxes": torch.cat([car, car + 3]), "labels": torch.tensor([3, 3])},
            {"boxes": car, "labels": torch.tensor([3])},
        ]


class FakeModel:
    config = SimpleNamespace(id2label={3: "car"}, _commit_hash="c0ffee")

    def __call__(self, **inputs):
        return None


def test_render_detections_are_the_false_positives(tmp_path):
    render, gt = write_clip(tmp_path, frames=1)
    pairs = frame_pairs(str(render), str(gt), "cam", 1)
    with patch("nurec.benchmark.detection_consistency.load_detector", return_value=(FakeProcessor(), FakeModel())):
        doc = measure(pairs, str(gt / "camera_ego_masks/cam.png"), 0.5, 0.5, "cpu", "fake")
    assert doc["per_class"] == {"car": {"tp": 1, "fp": 1, "fn": 0}}
    assert doc["detector"]["model"] == "fake" and doc["detector"]["weights_sha256"] is None
    assert doc["detector"]["revision"] == "c0ffee" and doc["detector"]["requested_revision"] is None
    assert doc["detector"]["processor_config"] == {"size": {"height": 640, "width": 640}}


def test_a_detector_without_commit_or_local_weights_is_refused(tmp_path):
    render, gt = write_clip(tmp_path, frames=1)
    pairs = frame_pairs(str(render), str(gt), "cam", 1)
    model = FakeModel()
    model.config = SimpleNamespace(id2label={3: "car"})
    with patch("nurec.benchmark.detection_consistency.load_detector", return_value=(FakeProcessor(), model)):
        with pytest.raises(ValueError, match="cannot identify detector fake"):
            measure(pairs, str(gt / "camera_ego_masks/cam.png"), 0.5, 0.5, "cpu", "fake")


def test_a_missing_frame_changes_the_recorded_selection(tmp_path):
    def selection(root, missing):
        render, gt = write_clip(root, frames=25)
        for i in missing:
            (render / "cam" / f"{i:020d}.png").unlink()
        pairs = frame_pairs(str(render), str(gt), "cam", 10)
        with patch("nurec.benchmark.detection_consistency.load_detector", return_value=(FakeProcessor(), FakeModel())):
            return measure(pairs, str(gt / "camera_ego_masks/cam.png"), 0.5, 0.5, "cpu", "fake")

    full, gap = selection(tmp_path / "a", []), selection(tmp_path / "b", [5])
    assert full["frame_pairs"] == gap["frame_pairs"] == 3
    assert full["frames"] == [f"{i:020d}" for i in (0, 10, 20)]
    assert gap["frames"] == [f"{i:020d}" for i in (0, 11, 21)]
    assert full["frames_sha256"] != gap["frames_sha256"]
