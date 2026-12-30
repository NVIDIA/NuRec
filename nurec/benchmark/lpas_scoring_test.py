# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
import json

from unittest.mock import Mock

import pytest
import yaml

from nurec.benchmark.lpas_scoring import Frame, score_renders, worst_window


def test_windows_do_not_cross_camera_or_missing_render():
    # Camera "b" starts at render_index=4 (consecutive after camera "a"'s 3) so only
    # the camera-boundary check prevents (("a", 3, 1.0), ("b", 4, 0.9)) from merging.
    rows = [
        (Frame(camera, index, index, "x.png"), score)
        for camera, index, score in (("a", 0, 0.8), ("a", 1, 0.5), ("a", 3, 1.0), ("b", 4, 0.9), ("b", 5, 0.2))
    ]
    assert worst_window(rows, 1)["mean_severity"] == 1.0
    winner = worst_window(rows, 2)
    assert winner == {
        "camera": "a",
        "start_timestamp_us": 0,
        "end_timestamp_us": 1,
        "mean_severity": 0.65,
        "quality": 0.35,
    }
    assert worst_window(rows, 3) is None


@pytest.mark.parametrize("rows", [[], [(Frame("a", 0, 0, "one.png"), 1.0)]])
def test_window_size_must_be_positive(rows):
    with pytest.raises(ValueError, match="positive"):
        worst_window(rows, 0)


@pytest.mark.parametrize("start_b, winner", [(50, "b"), (100, "a")])
def test_window_ties_are_independent_of_camera_order(start_b, winner):
    rows = [(Frame("a", 0, 100, "a.png"), 0.5), (Frame("b", 0, start_b, "b.png"), 0.5)]
    assert worst_window(rows, 1)["camera"] == worst_window(reversed(rows), 1)["camera"] == winner


def test_scores_indexed_frames_and_ignores_stale_files(tmp_path):
    render_dir = tmp_path / "renders"
    camera = render_dir / "a"
    camera.mkdir(parents=True)
    (camera / "timestamps.json").write_text(
        json.dumps(
            [
                {"render_frame_idx": i, "frame_end_timestamp_us": 100 + i, "file_name": f"{i}.png"}
                for i in [3, 1, 5, 2, 0, 4]
            ]
        )
    )
    (camera / "999.png").touch()
    calls = []

    def score(paths):
        calls.append([p.name for p in paths])
        return [float(p.stem != "0") for p in paths]

    output_dir = tmp_path / "metrics"
    score_renders(
        render_dir,
        ("a",),
        output_dir,
        score,
        batch_size=3,
        window_size=5,
        clip_id="clip-a",
        checkpoint_sha256="abc",
    )
    assert calls == [["0.png", "1.png", "2.png"], ["3.png", "4.png", "5.png"]]
    with (output_dir / "frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["severity"]) for row in rows] == [0, 1, 1, 1, 1, 1]
    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["frames_scored"] == 6
    assert summary["minimum_quality"] == 0
    assert summary["worst_window"]["start_timestamp_us"] == 101
    assert summary["worst_window"]["end_timestamp_us"] == 105
    assert summary["checkpoint_sha256"] == "abc"


@pytest.mark.parametrize("scores", [[float("nan")], [1.1], [None], [], [0.1, 0.2]])
def test_rejects_bad_model_outputs(tmp_path, scores):
    camera = tmp_path / "a"
    camera.mkdir()
    (camera / "timestamps.json").write_text(
        json.dumps([{"render_frame_idx": 0, "frame_end_timestamp_us": 10, "file_name": "0.png", "valid": True}])
    )
    with pytest.raises(ValueError, match="one finite severity"):
        score_renders(
            tmp_path,
            ("a",),
            tmp_path / "metrics",
            lambda _: scores,
            batch_size=1,
            window_size=1,
            clip_id="clip-a",
            checkpoint_sha256="abc",
        )


@pytest.mark.parametrize(
    "source_args, expected_error",
    [
        (["--lpas-checkpoint="], "provide a local checkpoint path"),
        (["--lpas-checkpoint=https://example.com/model.pt"], "provide a local checkpoint path"),
        (["--lpas-model=test/quality", "--lpas-checkpoint=model.pt"], "full 40-character commit SHA"),
        (
            ["--lpas-model=test/quality", "--lpas-revision=main", "--lpas-checkpoint=model.pt"],
            "full 40-character commit SHA",
        ),
    ],
)
def test_cli_rejects_invalid_checkpoint(tmp_path, source_args, expected_error):
    from click.testing import CliRunner

    from nurec.benchmark.eval_rendering_metrics import eval_rendering_metrics

    args = ["--render-dir", str(tmp_path), "--metrics=lpas", "--output-dir", str(tmp_path), "--clip-id", "clip"]
    result = CliRunner().invoke(eval_rendering_metrics, [*args, *source_args])
    assert result.exit_code == 1
    assert expected_error in result.output


@pytest.mark.parametrize(
    "source",
    [
        "local",
        "huggingface",
        "local_override",
        "local_no_ref_masks",
        "corrupt_weights",
        "short_clip",
        "missing_weights",
    ],
)
def test_cli_loads_torchscript_scores_png_and_records_digest(tmp_path, monkeypatch, source):
    import hashlib

    import cv2
    import numpy as np
    import torch

    from click.testing import CliRunner

    from nurec.benchmark.eval_rendering_metrics import eval_rendering_metrics

    class RGBChannelScore(torch.nn.Module):
        def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            assert rgb.ndim == 4 and rgb.shape[1] == 252 and rgb.shape[2] == 448 and rgb.shape[3] == 3
            score = rgb[..., 0].float().mean(dim=(1, 2)) / 255.0
            return score, torch.zeros_like(score, dtype=torch.long)

    checkpoint = tmp_path / "scorer.pt"
    torch.jit.script(RGBChannelScore()).save(str(checkpoint))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    checkpoint_args = ["--lpas-checkpoint", str(checkpoint)]
    if source == "huggingface":
        revision = "a" * 40
        checkpoint_args = [
            "--lpas-model",
            "test/quality",
            "--lpas-revision",
            revision,
            "--lpas-checkpoint",
            "models/scorer.pt",
        ]
    if source in {"huggingface", "local_override"}:
        download = Mock(return_value=str(checkpoint))
        monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    if source == "local_override":
        checkpoint_args += ["--lpas-model", "test/quality", "--lpas-revision", "a" * 40]
    render_dir = tmp_path / "renders"
    camera_dir = render_dir / "front"
    camera_dir.mkdir(parents=True)
    image = np.zeros((504, 896, 3), dtype=np.uint8)
    image[..., 2] = 255  # OpenCV writes BGR, whereas the scorer must receive RGB.
    index = []
    for i in range(4 if source == "short_clip" else 5):
        name = f"{123 + i:020d}.png"
        assert cv2.imwrite(str(camera_dir / name), image)
        row = {"render_frame_idx": i, "frame_end_timestamp_us": 123 + i, "file_name": name}
        if source != "huggingface":  # The gRPC renderer omits the local renderer's timing flag.
            row["valid"] = i != 2
        index.append(row)
    (camera_dir / "timestamps.json").write_text(json.dumps(index))
    output = tmp_path / "metrics"
    args = [
        "--render-dir",
        str(render_dir),
        "--metrics=lpas",
        "--save-yaml",
        "--save-csv",
        "--output-dir",
        str(output),
        "--clip-id",
        "clip-a",
        *checkpoint_args,
    ]
    unavailable = source in {"corrupt_weights", "short_clip", "missing_weights"}
    if source in {"local", "local_no_ref_masks"} or unavailable:
        gt = tmp_path / "gt"
        images = gt / "camera_images/front"
        masks = gt / "camera_ego_masks"
        images.mkdir(parents=True)
        masks.mkdir()
        # All-red renders must still score 1.0 unmasked, independent of GT and its mask.
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[:, : mask.shape[1] // 2] = 255
        assert cv2.imwrite(str(masks / "front.png"), mask)
        for row in index:
            assert cv2.imwrite(str(images / row["file_name"]), np.zeros_like(image))
        args.append(f"--gt-dir={gt}")
        if source == "local_no_ref_masks":
            # REF permits an existing mask root with individual frames missing.
            road_masks = tmp_path / "road_masks"
            road_masks.mkdir()
            args.extend(["--metrics=ref", f"--road-masks-dir={road_masks}"])
        else:
            args.append("--metrics=psnr")
    if unavailable:
        detail = output / "render_quality"
        detail.mkdir(parents=True)
        (detail / "frames.csv").write_text("stale scores")
        (detail / "summary.json").write_text('{"minimum_quality": 1}')
    if source == "corrupt_weights":
        checkpoint.write_bytes(b"not a TorchScript archive")
    elif source == "missing_weights":
        checkpoint.unlink()
    result = CliRunner().invoke(eval_rendering_metrics, args)
    if unavailable:
        assert result.exit_code == 0, result.exception
        summary = json.loads((detail / "summary.json").read_text())
        reason = {
            "corrupt_weights": "RuntimeError",
            "short_clip": "5 consecutive",
            "missing_weights": "FileNotFoundError",
        }
        assert reason[source] in summary["absent_reason"]
        assert summary["clip_id"] == "clip-a" and "minimum_quality" not in summary
        assert not (detail / "frames.csv").exists()
        rgb = yaml.safe_load((output / "rendering_metrics.yaml").read_text())
        assert rgb["render_quality"] == summary
        assert "psnr" in rgb["cross_sequence_metrics"]["static_camera_mask"]
        return
    if source == "local_no_ref_masks":
        assert (output / "render_quality/summary.json").is_file(), result.output
        assert result.exit_code == 1, result.output
        assert "image-level metrics scored no frames" in result.output
        assert not (output / "rendering_metrics.yaml").exists()
        return
    assert result.exit_code == 0, result.exception
    summary = json.loads((output / "render_quality/summary.json").read_text())
    rgb = yaml.safe_load((output / "rendering_metrics.yaml").read_text())
    assert rgb["render_quality"] == summary
    assert rgb["cross_sequence_metrics"]["full_frame"]["lpas"]["avg"] == 1.0
    assert ("static_camera_mask" in rgb["cross_sequence_metrics"]) == (source == "local")
    with (output / "rendering_metrics.csv").open() as stream:
        assert sum(row["lpas"] == "1.0" for row in csv.DictReader(stream)) == 5
    assert summary["frames_scored"] == summary["window_frames"] == 5
    assert (summary["worst_window"]["start_timestamp_us"], summary["worst_window"]["end_timestamp_us"]) == (123, 127)
    assert summary["minimum_quality"] == 0.0
    assert summary["checkpoint_sha256"] == digest
    if source != "huggingface":
        assert "model" not in summary and "revision" not in summary
    if source == "huggingface":
        assert (summary["model"], summary["revision"]) == ("test/quality", revision)
        download.assert_called_once_with(repo_id="test/quality", revision=revision, filename="models/scorer.pt")
    elif source == "local_override":
        download.assert_not_called()


def test_load_scorer_rejects_non_tuple_or_non_float_outputs(tmp_path):
    import cv2
    import numpy as np
    import torch

    from nurec.benchmark.lpas_scoring import load_scorer

    class SingleTensorModel(torch.nn.Module):
        def forward(self, rgb: torch.Tensor) -> torch.Tensor:
            return torch.zeros((rgb.shape[0], 1), dtype=torch.float32)

    class IntFirstModel(torch.nn.Module):
        def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            zeros = torch.zeros((rgb.shape[0],), dtype=torch.long)
            return zeros, zeros.float()

    png = tmp_path / "0.png"
    assert cv2.imwrite(str(png), np.zeros((16, 16, 3), dtype=np.uint8))

    single_ckpt = tmp_path / "single.pt"
    torch.jit.script(SingleTensorModel()).save(str(single_ckpt))
    score_single, _ = load_scorer(single_ckpt, "cpu")
    with pytest.raises(ValueError, match="unexpected checkpoint output container"):
        score_single([png])

    int_ckpt = tmp_path / "int_first.pt"
    torch.jit.script(IntFirstModel()).save(str(int_ckpt))
    score_int, _ = load_scorer(int_ckpt, "cpu")
    with pytest.raises(ValueError, match="unexpected checkpoint severity tensor"):
        score_int([png])
