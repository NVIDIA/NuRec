# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed TensorRT engine identity; native loading is imported only on use."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from ._trt_engine_pack import TensorRTReader


@dataclass(frozen=True)
class PackedEngine:
    """A selected plan and the immutable packs supplying its shared chunks."""

    archive: Path
    name: str
    bases: tuple[Path, ...] = ()

    def open_reader(self) -> "TensorRTReader":
        """Map the selected plan for TensorRT; its consumer must retain this reader."""
        from ._trt_engine_pack import TensorRTReader

        return TensorRTReader(str(self.archive), self.name, [str(path) for path in self.bases])
