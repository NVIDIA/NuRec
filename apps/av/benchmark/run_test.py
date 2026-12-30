# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shlex
import sys

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from click.testing import CliRunner

from apps.av.benchmark import runner
from apps.av.benchmark.benchmark_row import cli as row_cli
from apps.av.benchmark.run import main


@pytest.fixture
def benchmark_inputs(tmp_path: Path):
    saved = tmp_path / "saved"
    saved.mkdir()
    for name in ("scene.json", "scene.usdz", "weights.ckpt", "training.yaml"):
        (saved / name).write_text("original input")
    output = tmp_path / "evaluation"
    for relative in (
        "validation/benchmark/val/metrics.yaml",
        "metrics/rgb/rendering_metrics.yaml",
        "renders/metrics.yaml",
        "metrics/objects/a/metrics.yaml",
    ):
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    manifest = saved / "timings.json"
    manifest.write_text(json.dumps({"reconstruction_seconds": 123, "phase_seconds": {"input_preparation": 23}}))
    return [
        f"--dataset-path={saved}/scene.json",
        f"--artifact-path={saved}/scene.usdz",
        f"--checkpoint={saved}/weights.ckpt",
        f"--config={saved}/training.yaml",
        "--clip-id=clip-a",
        "--cameras=[a,b]",
        "--render-camera=a",
        f"--output-dir={output}",
        "--binary=nurec=nurec-external",
        "--binary=nurec_tools=tools-external",
    ]


@pytest.mark.parametrize("with_timings", [False, True])
def test_benchmark_existing_artifacts_without_workflow_layout(
    tmp_path: Path, monkeypatch, with_timings, benchmark_inputs
):
    """Exercise the standalone CLI and real row reducer with inputs outside its output directory."""
    saved, output = tmp_path / "saved", tmp_path / "evaluation"
    manifest = saved / "timings.json"
    args = list(benchmark_inputs)
    original_manifest = manifest.read_bytes()
    calls = []

    def launch(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "benchmark-row":
            result = CliRunner().invoke(row_cli, cmd[2:])
            assert result.exit_code == 0, result.output
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    monkeypatch.setattr(runner, "_binary_path", lambda binary: pytest.fail("external launcher ignored"))
    if with_timings:
        args.append(f"--reconstruction-manifest={manifest}")
    assert main(args) == 0
    assert all("mode=train" not in cmd for cmd in calls)
    assert f"--dataset-path={saved}/scene.json" in calls[0]
    validate = next(cmd for cmd in calls if "mode=val" in cmd)
    assert f"--config-name={saved}/training.yaml" in validate
    assert f"resume={saved}/weights.ckpt" in validate
    statistics = next(cmd for cmd in calls if "gaussian-statistics" in cmd)
    assert f"dataset.path={saved}/scene.json" in statistics
    assert any(f"--artifact-path={saved}/scene.usdz" in cmd for cmd in calls)
    row = json.loads((output / "metrics/benchmark_row.json").read_text())
    assert row["clip_id"] == "clip-a"
    assert row["expected_camera_count"] == 2
    assert row["detection_absent_reason"]  # The fake launcher writes no detection file.
    assert manifest.read_bytes() == original_manifest
    assert (saved / "weights.ckpt").read_text() == "original input"
    if with_timings:
        assert row["reconstruction_seconds"] == 123
        assert row["phase_seconds_input_preparation"] == 23
    else:
        assert row["reconstruction_seconds_absent_reason"]
    assert (output / "benchmark_manifest.json").is_file()


@pytest.mark.parametrize("mode", ["disabled", "inputs_only", "success", "failure", "silent"])
def test_policy_producer_to_metric_row(tmp_path: Path, monkeypatch, benchmark_inputs, mode):
    """A real subprocess stands in for inference; the real CLI consumes its output after it exits."""
    output = tmp_path / "evaluation"
    doc: dict[str, Any] = {
        "schema": "nurec-t3-trajectories/1",
        "clip_id": "clip-a",
        "seeds": [0, 1],
        "num_samples": 2,
        "t0": [
            {
                "t0_us": 3100000,
                "real": [[[[0, 0]], [[2, 0]]], [[[2, 0]], [[4, 0]]]],
                "nurec": [[[[3, 0]], [[5, 0]]], [[[5, 0]], [[7, 0]]]],
            }
        ],
    }
    trajectories = output / "metrics/policy_trajectories.json"
    stale = {**doc, "t0": [{**doc["t0"][0], "nurec": doc["t0"][0]["real"]}]}
    trajectories.write_text(json.dumps(stale))
    producer = tmp_path / "fake policy.py"
    producer.write_text(
        "import sys\nfrom pathlib import Path\n"
        "args = dict(arg.split('=', 1) for arg in sys.argv[1:])\n"
        "assert args['--clip-id'] == 'clip-a'\n"
        f"assert args['--work-dir'] == {str(output)!r}\n"
        + (
            "sys.exit(7)\n"
            if mode == "failure"
            else "sys.exit(0)\n"
            if mode == "silent"
            else f"Path(args['--output']).write_text({json.dumps(doc)!r})\n"
        )
    )
    real_subprocess_run = runner.subprocess.run

    def launch(cmd, **kwargs):
        if cmd[0] == sys.executable:
            return real_subprocess_run(cmd, **kwargs)
        if cmd[1] == "benchmark-row":
            result = CliRunner().invoke(row_cli, cmd[2:])
            assert result.exit_code == 0, result.output
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    options = []
    if mode == "inputs_only":
        options = ["--with", "ego_hood", "--with", "render_policy"]
    elif mode in ("success", "failure", "silent"):
        options = ["--with", "policy_openloop"]
    code = main(
        [
            *benchmark_inputs,
            *options,
            "--binary",
            "policy_openloop=" + shlex.join([sys.executable, str(producer)]),
        ]
    )
    assert code == (7 if mode == "failure" else 0)
    tasks = json.loads((output / "benchmark_manifest.json").read_text())["tasks"]
    by_name = {task["task"]: task for task in tasks}
    for name in ("ego_hood", "render_policy", "policy_openloop"):
        skipped = mode == "disabled" or (mode == "inputs_only" and name == "policy_openloop")
        assert by_name[name].get("skipped", False) == skipped
    row_file = output / "metrics/benchmark_row.json"
    if mode == "failure":
        assert not row_file.exists()
        assert "benchmark_row" not in by_name
        assert not trajectories.exists()
    else:
        row = json.loads(row_file.read_text())
        if mode == "success":
            assert row["policy_trajectory_gap_m"] == 3
            assert row["policy_trajectory_gap_floor_m"] == 2
            assert row["policy_trajectory_spread_change_m"] == 0
        elif mode == "silent":
            assert row["policy_absent_reason"]
            assert "policy_trajectory_gap_m" not in row
            assert not trajectories.exists()
        else:
            assert json.loads(trajectories.read_text()) == stale
            assert not any(key.startswith("policy_") for key in row)


@pytest.mark.parametrize("command", [None, ""])
def test_policy_requires_launcher_before_any_metric_task(monkeypatch, benchmark_inputs, command):
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("started metric task"))
    options = [] if command is None else ["--binary", f"policy_openloop={command}"]
    with pytest.raises(ValueError, match="requires --binary policy_openloop=CMD"):
        main([*benchmark_inputs, "--with", "policy_openloop", *options])


def test_missing_quality_checkpoint_fails_before_render(benchmark_inputs, monkeypatch):
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("started benchmark tasks"))
    with pytest.raises(ValueError, match="local checkpoint path"):
        main([*benchmark_inputs, "--with=render_quality_classifier"])


def test_render_quality_uses_existing_renderer_metrics_and_row(tmp_path, benchmark_inputs, monkeypatch):
    calls = []

    def launch(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "eval-rendering-metrics":
            args = dict(arg.split("=", 1) for arg in cmd[2:] if "=" in arg)
            rgb = {}
            if "--metrics=lpas" in cmd:
                rgb["render_quality"] = {
                    "clip_id": args["--clip-id"],
                    "window_frames": 5,
                    "minimum_quality": 0.42,
                    "checkpoint_sha256": "a" * 64,
                    "frames_scored": 20,
                }
            (Path(args["--output-dir"]) / "rendering_metrics.yaml").write_text(json.dumps(rgb))
        elif cmd[1] == "benchmark-row":
            result = CliRunner().invoke(row_cli, cmd[2:])
            assert result.exit_code == 0, result.output
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    output = tmp_path / "evaluation"
    row_file = output / "metrics/benchmark_row.json"
    assert main(benchmark_inputs) == 0
    baseline = json.loads(row_file.read_text())
    assert not any(k.startswith("render_quality_") for k in baseline)
    calls.clear()
    options = ["--with=render_quality_classifier", "--set=QUALITY_CLASSIFIER_CHECKPOINT=/models/v2.pt"]
    assert main([*benchmark_inputs, *options]) == 0
    (render,) = [cmd for cmd in calls if cmd[1] == "render"]
    (metrics,) = [cmd for cmd in calls if cmd[1] == "eval-rendering-metrics"]
    assert metrics[0] == render[0]
    assert [arg for arg in metrics if arg.startswith("--metrics=")] == [
        "--metrics=psnr",
        "--metrics=ssim",
        "--metrics=lpips",
        "--metrics=lpas",
    ]
    assert f"--render-dir={output}/renders/color" in metrics
    assert "--camera-id=a" in render and "--lpas-checkpoint=/models/v2.pt" in metrics
    assert json.loads(row_file.read_text()) == {
        **baseline,
        "render_quality_worst_5_frame_mean": 0.42,
        "render_quality_metadata": {"window_frames": 5, "checkpoint_sha256": "a" * 64, "frames_scored": 20},
    }
    assert not any(cmd[1] == "score-render-quality" for cmd in calls)
    # A rerun in the same directory with scoring disabled must not publish the previous score.
    assert main(benchmark_inputs) == 0 and json.loads(row_file.read_text()) == baseline
