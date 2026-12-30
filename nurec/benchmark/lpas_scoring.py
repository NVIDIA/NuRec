# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render-only LPAS evaluation over consecutive frames in the renderer index."""

import csv
import json
import math
import re

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from numbers import Real
from pathlib import Path
from typing import Any

import cv2
import torch

from nurec.metrics import LpasMetric, MetricFactory, MetricType


@dataclass(frozen=True)
class Frame:
    camera: str
    render_index: int
    timestamp_us: int
    file_name: str


def read_frames(render_dir: Path, camera: str) -> Iterator[Frame]:
    """Read the camera's PNG index in render order. Timestamps are frame-end microseconds."""
    camera_dir = render_dir / camera
    rows = json.loads((camera_dir / "timestamps.json").read_text())
    previous = None
    for row in sorted(rows, key=lambda row: row["render_frame_idx"]):
        index = row["render_frame_idx"]
        timestamp = row["frame_end_timestamp_us"]
        if previous is not None and (index <= previous[0] or timestamp <= previous[1]):
            raise ValueError(f"{camera}: duplicate or non-increasing render indices or timestamps")
        previous = index, timestamp
        # The local renderer's `valid` describes CUDA timing, not the saved pixels.
        # gRPC indexes the same images without a timing flag.
        name = row["file_name"]
        if Path(name).name != name or not name.endswith(".png"):
            raise ValueError(f"{camera}: expected a PNG basename in the render index, got {name!r}")
        yield Frame(camera, index, timestamp, name)


def worst_window(rows: Iterable[tuple[Frame, float]], size: int) -> dict[str, Any] | None:
    """Find the consecutive same-camera window of length ``size`` with the highest mean severity.

    ``rows`` must be grouped by camera in strictly increasing ``render_index`` order; any camera
    change or index gap resets the window. ``size`` must be positive. On a tie the earliest
    first-frame timestamp wins, then the camera name. Both bounds are frame-end timestamps.
    Return ``None`` when no window is complete.
    """
    if size < 1:
        raise ValueError("window size must be positive")
    window: deque[tuple[Frame, float]] = deque(maxlen=size)
    best: dict[str, Any] | None = None
    for frame, severity in rows:
        if window and (frame.camera != window[-1][0].camera or frame.render_index != window[-1][0].render_index + 1):
            window.clear()
        window.append((frame, severity))
        if len(window) == size:
            mean = math.fsum(value for _, value in window) / size
            if (
                best is None
                or mean > best["mean_severity"]
                or (
                    mean == best["mean_severity"]
                    and (window[0][0].timestamp_us, frame.camera) < (best["start_timestamp_us"], best["camera"])
                )
            ):
                best = {
                    "camera": frame.camera,
                    "start_timestamp_us": window[0][0].timestamp_us,
                    "end_timestamp_us": frame.timestamp_us,
                    "mean_severity": mean,
                    "quality": 1.0 - mean,
                }
    return best


def score_renders(
    render_dir: Path,
    cameras: tuple[str, ...],
    output_dir: Path,
    score: Callable[[list[Path]], list[float]],
    *,
    batch_size: int,
    window_size: int,
    clip_id: str | None,
    checkpoint_sha256: str,
    model: str | None = None,
    revision: str | None = None,
    max_frames: int | None = None,
) -> tuple[list[tuple[Frame, float]], dict[str, Any]]:
    """Score indexed renders across ``cameras`` and write ``frames.csv`` and ``summary.json``.

    ``score`` must return one finite severity in ``[0, 1]`` (higher is worse) per input PNG path;
    written outputs also record ``quality = 1.0 - severity``. Raises ``ValueError`` if any camera
    has no indexed renders, if scores are not numeric values in range, or if no camera
    contains ``window_size`` consecutive render indices.
    """
    scored: list[tuple[Frame, float]] = []
    for camera in cameras:
        frames = list(islice(read_frames(render_dir, camera), max_frames))
        if not frames:
            raise ValueError(f"{camera}: no indexed renders to score")
        for offset in range(0, len(frames), batch_size):
            batch = frames[offset : offset + batch_size]
            values = score([render_dir / camera / frame.file_name for frame in batch])
            if len(values) != len(batch) or any(
                not isinstance(s, Real) or isinstance(s, bool) or not 0 <= s <= 1 for s in values
            ):
                raise ValueError("checkpoint must return one finite severity in [0, 1] per frame")
            scored.extend(zip(batch, values, strict=True))

    worst = worst_window(scored, window_size)
    if worst is None:
        raise ValueError(f"no camera has {window_size} consecutive indexed renders")
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_file = output_dir / "frames.csv"
    with frames_file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*asdict(scored[0][0]), "severity", "quality"])
        writer.writeheader()
        for frame, severity in scored:
            writer.writerow({**asdict(frame), "severity": severity, "quality": 1.0 - severity})
    summary = {
        "schema_version": 1,
        "clip_id": clip_id,
        "checkpoint_sha256": checkpoint_sha256,
        "cameras": list(cameras),
        "frames_scored": len(scored),
        "window_frames": window_size,
        "minimum_quality": worst["quality"],
        "worst_window": worst,
    }
    if model is not None:
        summary.update(model=model, revision=revision)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return scored, summary


def load_scorer(checkpoint: Path, device: str) -> tuple[Callable[[list[Path]], list[float]], str]:
    """Return a callable yielding severity in input PNG order and the SHA-256 of the loaded weights."""
    metric = MetricFactory[MetricType.LPAS](checkpoint=checkpoint, device=device)

    def score(paths: list[Path]) -> list[float]:
        images = []
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot decode render: {path}")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(LpasMetric.prepare_frame(rgb))
        return metric.compute(torch.stack(images))["severity"].cpu().tolist()

    return score, metric.metadata()["checkpoint_sha256"]


def resolve_quality_checkpoint(checkpoint: str, model: str, revision: str) -> Path:
    """Prefer a local checkpoint; fetch only a validated hosted reference in the scorer environment."""
    path = Path(checkpoint)
    if path.is_absolute():
        return path
    if not model:
        raise ValueError(
            "provide a local checkpoint path (absolute) or a Hugging Face model ID, revision, and filename"
        )
    if not checkpoint or ".." in path.parts or "://" in checkpoint:
        raise ValueError("with a Hugging Face model ID, the checkpoint must be a repo-relative filename")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Hugging Face models require a full 40-character commit SHA")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        return Path(hf_hub_download(repo_id=model, filename=checkpoint, revision=revision.lower()))
    except HfHubHTTPError as exc:
        raise ValueError(f"could not fetch Hugging Face checkpoint {model}@{revision}/{checkpoint}") from exc
