# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""nurec_tools launched from the runfiles of //workflows/av_benchmark:run, as the benchmark launches it.

That tree also holds //:run, so nurec_tools sees the first-party sources of both binaries but only its own
third-party packages: a tool importing a package whose ``__init__.py`` needs //:run-only packages fails here,
while nurec_tools on its own runfiles imports fine.
"""

import os
import subprocess

from python.runfiles import runfiles


def test_nurec_tools_imports_its_tools():
    r = runfiles.Create()
    nurec_tools = r.Rlocation("_main/apps/nurec_tools")
    assert nurec_tools is not None, "nurec_tools not in runfiles"
    # --help loads the generated entrypoint, which imports every enabled tool.
    completed = subprocess.run(
        [nurec_tools, "--help"], env={**os.environ, **r.EnvVars()}, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
