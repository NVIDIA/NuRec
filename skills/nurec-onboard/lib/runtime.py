# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a NuRec checkout and its pinned build environment."""

from __future__ import annotations

import os
import re
import subprocess
import sys

from pathlib import Path

from lib.parse_input import parse_input


def release_image(source: Path) -> str | None:
    """Derive the public dependency-image tag from the checkout's release version."""
    version_file = source / "bazel/version/VERSION_FILE"
    if not version_file.is_file():
        return None
    version = {}
    for line in version_file.read_text().splitlines():
        key, _, value = line.strip().partition("=")
        if key in {"VERSION_MAJOR", "VERSION_MINOR"} and value.isascii() and value.isdecimal():
            version[key] = value
    if "VERSION_MAJOR" not in version or "VERSION_MINOR" not in version:
        return None
    tag = f"{int(version['VERSION_MAJOR']):02d}.{int(version['VERSION_MINOR']):02d}"
    return f"ghcr.io/nvidia/nurec/nurec_dev_deps:{tag}"


def development_image(source: Path) -> str | None:
    """Read the development image CI pins for a development checkout, if this is one."""
    ci = source / ".gitlab-ci.yml"
    if not ci.is_file():
        return None
    match = re.search(
        r"^default:\s*\n\s+image:\s*\n(?:\s*#[^\n]*\n)*\s+name:\s*(\S+)",
        ci.read_text(),
        re.MULTILINE,
    )
    if not match:
        return None
    if match[1].endswith(":latest"):
        raise ValueError("The checkout development image must not use latest")
    return match[1]


def require_pinned_image(image: str) -> None:
    """Require an image reference pinned to a release tag or a sha256 digest.

    Args:
        image: Container image reference, optionally with a tag and a digest.

    Raises:
        ValueError: If the reference has a malformed digest, a malformed or
            ``latest`` tag, or neither a tag nor a digest.
    """
    name, has_digest, digest = image.partition("@")
    tag = name.rsplit("/", 1)[-1].partition(":")[2]
    if has_digest and not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError(f"nurec.dev_deps_image has a malformed digest: {image}")
    if tag == "latest" or not (tag or has_digest) or (tag and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", tag)):
        raise ValueError(f"nurec.dev_deps_image must name a release tag or digest; latest is not supported: {image}")


def resolve_runtime(input_path: str, source: Path) -> str:
    """Resolve the pinned dev dependencies image for the enclosing checkout.

    A development checkout uses the image its ``.gitlab-ci.yml`` pins. A
    released checkout uses ``nurec.dev_deps_image`` when set, and otherwise
    the image tagged with the release version in ``bazel/version/VERSION_FILE``.

    Args:
        input_path: Path to the operator's input YAML.
        source: NuRec checkout enclosing this skill.

    Returns:
        The checkout's dev dependencies image.

    Raises:
        ValueError: If the checkout is not a NuRec source tree or no pinned
            image can be resolved for it.
    """
    settings = parse_input(input_path).get("nurec", {})
    if (
        not all((source / name).is_file() for name in ("MODULE.bazel", "run.py", ".bazelversion"))
        or not (source / "configs").is_dir()
    ):
        raise ValueError("NuRec source needs MODULE.bazel, run.py, .bazelversion and configs/")
    pinned = development_image(source)
    if pinned:
        image = settings.get("dev_deps_image") or pinned
        if image != pinned:
            raise ValueError(f"nurec.dev_deps_image must match this checkout's pinned development image: {pinned}")
        return pinned
    image = settings.get("dev_deps_image") or release_image(source)
    if not image:
        raise ValueError(
            "Could not read VERSION_MAJOR and VERSION_MINOR from bazel/version/VERSION_FILE; "
            "set nurec.dev_deps_image to the image for this release"
        )
    require_pinned_image(image)
    return image


if __name__ == "__main__":
    try:
        input_path, root = sys.argv[1:]
        source = Path(root)
        image = resolve_runtime(input_path, source)
        netrc = None
        if development_image(source):
            netrc = Path.home() / ".netrc"
            if not netrc.is_file() or not os.access(netrc, os.R_OK):
                raise ValueError(
                    "This development checkout needs a readable ~/.netrc; follow its README authentication setup"
                )
        git_common = ""
        if (source / ".git").is_file():
            git_common = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
            ).strip()
        print(image)
        print(netrc or "")
        print(git_common)
    except (ValueError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
