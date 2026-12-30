# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark an existing reconstruction using explicit NCore, model and configuration inputs."""

import argparse

from pathlib import Path

from apps.av.benchmark.runner import load_spec, parse_launchers, parse_overrides, run_workflow


OPTIONAL_TASKS = frozenset({"ego_hood", "render_policy", "policy_openloop", "render_quality_classifier"})


def load_benchmark_spec(overrides: dict[str, str] | None, enabled_optional: frozenset[str]) -> dict:
    """Apply defaults and reject missing classifier settings before reconstruction."""
    spec = load_spec(Path(__file__).with_name("spec.yaml"))
    settings = spec["vars"]
    settings.update(overrides or {})
    if "render_quality_classifier" in enabled_optional:
        checkpoint = settings["QUALITY_CLASSIFIER_CHECKPOINT"]
        if not checkpoint:
            raise ValueError("set QUALITY_CLASSIFIER_CHECKPOINT to a local checkpoint path or a Hugging Face filename")
        if not settings["QUALITY_CLASSIFIER_MODEL"] and not Path(checkpoint).is_absolute():
            raise ValueError("QUALITY_CLASSIFIER_CHECKPOINT must be an absolute local checkpoint path")
        if (
            settings["QUALITY_CLASSIFIER_MODEL"]
            and not Path(checkpoint).is_absolute()
            and not settings["QUALITY_CLASSIFIER_MODEL_REVISION"]
        ):
            raise ValueError("a hosted quality checkpoint requires a Hugging Face commit SHA")
    return spec


def run_benchmark(
    *,
    dataset_path: str,
    artifact_path: str,
    checkpoint: str,
    config: str,
    clip_id: str,
    cameras: str,
    render_camera: str,
    output_dir: Path,
    reconstruction_manifest: str | None = None,
    overrides: dict[str, str] | None = None,
    enabled_optional: frozenset[str] = frozenset(),
    launchers: dict[str, list[str]] | None = None,
) -> int:
    spec = load_benchmark_spec(overrides, enabled_optional)
    if "policy_openloop" in enabled_optional:
        enabled_optional |= {"ego_hood", "render_policy"}
    variables = {str(k): str(v) for k, v in spec.get("vars", {}).items()}
    variables.update(
        WORK=str(output_dir.resolve()),
        DATASET_PATH=dataset_path,
        ARTIFACT=artifact_path,
        CHECKPOINT=checkpoint,
        CONFIG=config,
        CLIP_ID=clip_id,
        CAMERAS=cameras,
        RENDER_CAMERA=render_camera,
    )
    optional_names = {task["name"] for task in spec["tasks"] if task.get("optional")}
    for task in spec["tasks"]:
        for option, args in task.get("optional_args", {}).items():
            optional_names.add(option)
            if option in enabled_optional:
                task["args"].extend(args)
    if unknown := enabled_optional - optional_names:
        raise ValueError(f"unknown optional benchmark tasks: {sorted(unknown)}")
    if reconstruction_manifest:
        row = next(task for task in spec["tasks"] if task["name"] == "benchmark_row")
        row["args"].append(f"--manifest={reconstruction_manifest}")
    if "policy_openloop" in enabled_optional:
        (output_dir / "metrics/policy_trajectories.json").unlink(missing_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return run_workflow(
        spec, variables, output_dir, enabled_optional, launchers, manifest_name="benchmark_manifest.json"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True, help="NCore sequence JSON with the original sensor data")
    parser.add_argument("--artifact-path", required=True, help="Reconstructed USDZ to render")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint for validation and Gaussian statistics")
    parser.add_argument("--config", required=True, help="Resolved training configuration for this checkpoint")
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--cameras", required=True, help="Camera list in Hydra syntax, e.g. [camera_front_wide_120fov]")
    parser.add_argument("--render-camera", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reconstruction-manifest", help="Optional original reconstruction timings")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="Override a metric setting")
    parser.add_argument("--with", dest="with_tasks", action="append", default=[], help="Enable an optional task")
    parser.add_argument("--binary", action="append", default=[], metavar="NAME=CMD", help="Override a binary launcher")
    args = parser.parse_args(argv)
    return run_benchmark(
        dataset_path=args.dataset_path,
        artifact_path=args.artifact_path,
        checkpoint=args.checkpoint,
        config=args.config,
        clip_id=args.clip_id,
        cameras=args.cameras,
        render_camera=args.render_camera,
        output_dir=args.output_dir,
        reconstruction_manifest=args.reconstruction_manifest,
        overrides=parse_overrides(args.set),
        enabled_optional=frozenset(args.with_tasks),
        launchers=parse_launchers(args.binary),
    )


if __name__ == "__main__":
    raise SystemExit(main())
