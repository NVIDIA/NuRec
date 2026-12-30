# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test that example scripts can be run via run_script."""

import json
import sys

from pathlib import Path

import pytest

from click.testing import CliRunner
from python.runfiles import runfiles

from nurec.run.run_script import run_script


def test_examples_script() -> None:
    """Test that all example scripts run successfully."""
    # Discover all Python example scripts in the examples directory
    examples_path = Path(runfiles.Create().Rlocation("_main/nurec/libs/losses/examples"))
    if not examples_path.exists():
        raise AssertionError(
            f"Examples directory not found. This is an issue with your filesystem/test suite. Missing {examples_path=}"
        )

    example_scripts = sorted(examples_path.glob("*.py"))
    assert len(example_scripts) > 0, "No example scripts found in nurec/libs/losses/examples"

    for script_path in example_scripts:
        print(f"\n{'=' * 60}")
        print(f"Testing example script: {script_path.name}")
        print("=" * 60)

        result = CliRunner().invoke(
            run_script,
            [str(script_path)],
            catch_exceptions=False,
        )

        assert result.exit_code == 0, (
            f"Script {script_path.name} failed with exit code {result.exit_code}\nOutput: {result.output}"
        )


def test_run_script_forwards_trailing_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every argument after the script path reaches the script's sys.argv, options included."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    out = tmp_path / "argv.json"
    script = tmp_path / "echo_argv.py"
    script.write_text(f"import json, sys\nopen({str(out)!r}, 'w').write(json.dumps(sys.argv[1:]))\n")
    args = ["--usdz_path", "a b", "--render-args=", "--help"]
    result = CliRunner().invoke(run_script, [str(script), *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text()) == args


def test_run_script_imports_modules_next_to_the_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "run_script_sibling.py").write_text("VALUE = 42\n")
    out = tmp_path / "value.txt"
    script = tmp_path / "uses_sibling.py"
    script.write_text(f"import run_script_sibling\nopen({str(out)!r}, 'w').write(str(run_script_sibling.VALUE))\n")
    result = CliRunner().invoke(run_script, [str(script)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert out.read_text() == "42"
