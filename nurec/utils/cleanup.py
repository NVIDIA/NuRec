# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cleanup that preserves a caller's primary failure."""

from typing import Callable


def run_cleanup(cleanup: Callable[[], None], error: BaseException | None = None) -> None:
    """Run cleanup, raising its failure only when no primary error exists.

    Otherwise attach the cleanup failure to the primary error as a diagnostic note.
    """
    try:
        cleanup()
    except BaseException as cleanup_error:
        if error is None:
            raise
        error.add_note(f"Cleanup also failed: {cleanup_error!r}")
