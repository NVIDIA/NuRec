# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct and benchmark a PhysicalAI-AV clip."""

import argparse
import shlex
import sys

from pathlib import Path

from python.runfiles import runfiles  # type: ignore[import-not-found]

from apps.av.benchmark import runner
from apps.av.benchmark.run import OPTIONAL_TASKS, load_benchmark_spec
from apps.av.benchmark.runner import load_spec, parse_launchers, parse_overrides, run_workflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="Path to the workflow spec YAML")
    parser.add_argument("--work-dir", type=Path, required=True, help="Directory for all task outputs")
    parser.add_argument(
        "--reconstruct-only",
        action="store_true",
        help="Stop after training and export; skip evaluation and publication",
    )
    parser.add_argument(
        "--clip-root",
        type=str,
        help="Directory holding a raw PhysicalAI-AV clip; required unless --with download is enabled.",
    )
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="Override a spec variable")
    parser.add_argument(
        "--with",
        dest="with_tasks",
        action="append",
        default=[],
        metavar="NAME",
        help="Enable an optional task by name. Repeatable.",
    )
    parser.add_argument(
        "--binary",
        action="append",
        default=[],
        metavar="NAME=CMD",
        help="Run a spec binary with CMD (e.g. a docker run prefix) instead of its runfiles path. Repeatable.",
    )
    args = parser.parse_args(argv)

    spec = load_spec(args.spec)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    variables: dict[str, str] = {str(k): str(v) for k, v in (spec.get("vars") or {}).items()}
    variables["WORK"] = str(args.work_dir.resolve())
    # The public CLI takes configs by absolute path only (no root flag reaches it
    # anymore): locate the spec's repo-relative preset in runfiles so it composes
    # regardless of the caller's cwd. An absolute (--set) CONFIG is left untouched.
    if "CONFIG" in variables and not Path(variables["CONFIG"]).is_absolute():
        runfiles_path = f"_main/{variables['CONFIG']}"
        located = runfiles.Create().Rlocation(runfiles_path)
        if not located or not Path(located).exists():
            raise FileNotFoundError(f"CONFIG is not in runfiles at {runfiles_path}")
        variables["CONFIG"] = str(Path(located))
    if args.clip_root is not None:
        variables["CLIP_ROOT"] = args.clip_root

    overrides = parse_overrides(args.set)
    variables.update(overrides)

    optional_names = {task["name"] for task in spec["tasks"] if task.get("optional")}
    benchmark_task = next((task for task in spec["tasks"] if task["binary"] == "benchmark"), None)
    if benchmark_task is not None:
        optional_names |= OPTIONAL_TASKS
    unknown = sorted(set(args.with_tasks) - optional_names)
    if unknown:
        raise SystemExit(f"--with names no optional task: {unknown}; optional tasks are {sorted(optional_names)}")

    if "download" not in args.with_tasks and (not args.clip_root or not variables.get("CLIP_ROOT")):
        parser.error("--clip-root is required unless --with download is enabled")

    launchers = parse_launchers(args.binary)
    if benchmark_task is not None:
        if args.reconstruct_only:
            spec["tasks"] = spec["tasks"][: spec["tasks"].index(benchmark_task)]
        else:
            benchmark_options = set(args.with_tasks) & OPTIONAL_TASKS
            if "policy_openloop" in benchmark_options and not launchers.get("policy_openloop"):
                raise ValueError("policy_openloop: requires --binary policy_openloop=CMD from the policy environment")
            benchmark_task["args"] += [f"--with={name}" for name in sorted(benchmark_options)]
            if "render_quality_classifier" in benchmark_options:
                # The app owns the defaults. Preflight and forward only explicit CLI overrides.
                load_benchmark_spec(overrides, frozenset(benchmark_options))
                benchmark_task["args"].extend(f"--set={key}=${key}" for key in overrides if key.startswith("QUALITY_"))
            # Forward the parent's actual commands, including image launchers. The benchmark app
            # does not need to know how this workflow acquires or launches NuRec.
            for binary in ("nurec", "nurec_tools"):
                command = launchers.get(binary) or [runner._binary_path(binary)]
                benchmark_task["args"].append(f"--binary={binary}={shlex.join(command)}")
            if launchers.get("policy_openloop"):
                benchmark_task["args"].append(f"--binary=policy_openloop={shlex.join(launchers['policy_openloop'])}")
    return run_workflow(spec, variables, args.work_dir, frozenset(args.with_tasks), launchers)


if __name__ == "__main__":
    sys.exit(main())
