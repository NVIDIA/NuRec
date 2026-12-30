# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute ordered benchmark and reconstruction tasks from declarative specs.

Tasks run in order; `$VAR` placeholders resolve from spec vars and earlier tasks' outputs.
No DAG, retries, parallelism or scheduling -- an external orchestrator owns those.
"""

import json
import re
import shlex
import subprocess
import time

from pathlib import Path
from typing import Any

import yaml

from python.runfiles import runfiles  # type: ignore[import-not-found]


# Runfiles locations of the binaries a task may name; None requires an external launcher.
BINARIES: dict[str, str | None] = {
    "nurec": "_main/run",
    "nurec_tools": "_main/apps/nurec_tools",
    "benchmark": "_main/apps/av/benchmark/run_launcher",
    "policy_openloop": None,
}

# Published "reconstruction time by phase" breakdown. Unphased tasks are timed but excluded.
RECONSTRUCTION_PHASES = ("input_preparation", "training_and_optimization", "export_and_packaging")

_VAR = re.compile(r"\$([A-Z_][A-Z0-9_]*)")


def parse_overrides(values: list[str]) -> dict[str, str]:
    overrides = {}
    for value in values:
        key, sep, contents = value.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {value!r}")
        overrides[key] = contents
    return overrides


def parse_launchers(values: list[str]) -> dict[str, list[str]]:
    launchers = {}
    for value in values:
        name, sep, command = value.partition("=")
        if not sep or name not in BINARIES:
            raise SystemExit(f"--binary expects NAME=CMD with NAME in {sorted(BINARIES)}, got {value!r}")
        launchers[name] = shlex.split(command)
    return launchers


def resolve(value: str, variables: dict[str, str]) -> str:
    """Substitute $VAR placeholders, failing loudly on an unknown name."""

    def _sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise KeyError(f"undefined variable ${name}")
        return variables[name]

    return _VAR.sub(_sub, value)


def load_spec(path: Path) -> dict[str, Any]:
    spec = yaml.safe_load(path.read_text())
    if not isinstance(spec, dict) or not isinstance(spec.get("tasks"), list) or not spec["tasks"]:
        raise ValueError(f"{path}: spec must define a non-empty 'tasks' list")
    if not isinstance(spec.get("vars") or {}, dict):
        raise ValueError(f"{path}: 'vars' must be a mapping")
    for task in spec["tasks"]:
        if not isinstance(task, dict):
            raise ValueError(f"{path}: every task must be a mapping, got {type(task).__name__}")
        if not isinstance(task.get("name"), str) or not task["name"]:
            raise ValueError(f"{path}: every task must define a non-empty 'name'")
        if task.get("binary") not in BINARIES:
            raise ValueError(f"{path}: task {task.get('name')!r} has unknown binary {task.get('binary')!r}")
        if not isinstance(task.get("args"), list):
            raise ValueError(f"{path}: task {task.get('name')!r} must define an 'args' list")
        if not isinstance(task.get("produces") or {}, dict):
            raise ValueError(f"{path}: task {task['name']!r} must define 'produces' as a mapping")
        if not isinstance(task.get("optional", False), bool):
            raise ValueError(f"{path}: task {task['name']!r} must define 'optional' as a boolean")
        if (phase := task.get("phase")) is not None and phase not in RECONSTRUCTION_PHASES:
            raise ValueError(
                f"{path}: task {task['name']!r} has unknown phase {phase!r}, "
                f"expected one of {', '.join(RECONSTRUCTION_PHASES)}"
            )
    return spec


def _binary_path(binary: str) -> str:
    location = BINARIES[binary]
    if location is None:
        raise ValueError(f"{binary}: requires --binary {binary}=CMD from the policy environment")
    resolved = runfiles.Create().Rlocation(location)
    if not resolved or not Path(resolved).exists():
        raise FileNotFoundError(f"{binary}: not in runfiles at {BINARIES[binary]}")
    return resolved


def run_workflow(
    spec: dict[str, Any],
    variables: dict[str, str],
    work_dir: Path,
    enabled_optional: frozenset[str] = frozenset(),
    launchers: dict[str, list[str]] | None = None,
    manifest_name: str = "manifest.json",
) -> int:
    for task in spec["tasks"]:
        if task.get("optional") and task["name"] not in enabled_optional:
            continue
        if BINARIES[task["binary"]] is None and not (launchers or {}).get(task["binary"]):
            _binary_path(task["binary"])
    results: list[dict[str, Any]] = []
    phase_seconds: dict[str, float] = {}
    exit_code = 0
    manifest = work_dir / manifest_name

    def write_manifest() -> None:
        manifest.write_text(
            json.dumps(
                {
                    "name": spec.get("name"),
                    "tasks": results,
                    "phase_seconds": {phase: round(seconds, 1) for phase, seconds in phase_seconds.items()},
                    "reconstruction_seconds": round(sum(phase_seconds.values()), 1),
                },
                indent=2,
            )
        )

    write_manifest()

    for task in spec["tasks"]:
        name = task["name"]
        phase = task.get("phase")
        # Recorded as skipped rather than dropped, so a manifest shows what was not run.
        if task.get("optional") and name not in enabled_optional:
            print(f"\n=== [{name}] optional, not enabled; skipping", flush=True)
            results.append({"task": name, "phase": phase, "skipped": True})
            # No `produces`: a task that did not run wrote nothing to point later tasks at.
            write_manifest()
            continue
        args = [resolve(str(a), variables) for a in task["args"]]
        cmd = [*((launchers or {}).get(task["binary"]) or [_binary_path(task["binary"])]), *args]
        print(f"\n=== [{name}] {shlex.join(cmd)}", flush=True)

        started = time.monotonic()
        completed = subprocess.run(cmd, check=False)
        elapsed = time.monotonic() - started
        print(f"=== [{name}] exit={completed.returncode} in {elapsed:.1f}s", flush=True)

        results.append({"task": name, "phase": phase, "returncode": completed.returncode, "seconds": round(elapsed, 1)})
        if phase is not None:
            phase_seconds[phase] = phase_seconds.get(phase, 0.0) + elapsed
        write_manifest()
        if completed.returncode != 0:
            exit_code = completed.returncode
            print(f"=== [{name}] failed; stopping", flush=True)
            break

        for key, template in (task.get("produces") or {}).items():
            variables[key] = resolve(str(template), variables)

    write_manifest()
    print(f"\nWrote {manifest}", flush=True)
    return exit_code
