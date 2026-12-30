# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run-length encoded class-map masks stored as ``.rle.npz`` files.

Its bazel target depends on numpy only, so mask producers can use it without depending on the vehicle-light reader.
"""

from __future__ import annotations

import zipfile
import zlib

from pathlib import Path
from typing import BinaryIO, Callable, Literal, Mapping, NamedTuple

import numpy as np


RLE_MASK_SUFFIX = ".rle.npz"
# Per-frame mask file formats and the file suffix of each.
PixelMaskFormat = Literal["png", "rle"]
PIXEL_MASK_SUFFIXES: Mapping[str, str] = {"png": ".png", "rle": RLE_MASK_SUFFIX}
_RLE_MASK_ARRAYS = frozenset({"shape", "runs", "values"})
# OpenCV's default decode limit (CV_IO_MAX_IMAGE_PIXELS), so an RLE mask can't be larger than a PNG mask.
_MAX_RLE_MASK_PIXELS = 1 << 30


def encode_pixel_mask_rle(mask_image: np.ndarray) -> dict[str, np.ndarray]:
    """Losslessly run-length encode a single-channel uint8 class map into the arrays of one ``.rle.npz`` file.

    ``shape`` is uint32 ``[2]`` holding (height, width).
    ``runs`` is uint32 ``[R, 2]`` holding (start, length) of each run of equal nonzero pixels, sorted by start.
    ``values`` is uint8 ``[R]`` holding each run's label ID.
    A start is the row-major flat pixel index ``y * width + x``, so a run may continue onto the next row.
    Zero pixels are unassigned and are not stored, an all-zero image has ``R == 0``.
    """

    if mask_image.ndim != 2 or mask_image.dtype != np.uint8:
        raise ValueError(f"RLE encoding needs a 2D uint8 image, got {mask_image.dtype} with shape {mask_image.shape}")
    height, width = mask_image.shape
    if height == 0 or width == 0 or height * width > _MAX_RLE_MASK_PIXELS:
        raise ValueError(f"RLE mask shape {mask_image.shape} is empty or over {_MAX_RLE_MASK_PIXELS} pixels")
    flat = mask_image.reshape(-1)
    # Segments of equal value start at pixel 0 and wherever the value changes, each ends where the next starts.
    bounds = np.concatenate(([0], np.flatnonzero(flat[1:] != flat[:-1]) + 1, [flat.size]))
    starts = bounds[:-1]
    values = flat[starts]
    labeled = values != 0
    runs = np.stack((starts[labeled], np.diff(bounds)[labeled]), axis=1).astype(np.uint32)
    return {"shape": np.array([height, width], dtype=np.uint32), "runs": runs, "values": values[labeled]}


def write_mask_file_atomically(mask_path: Path, write: Callable[[BinaryIO], None], *, overwrite: bool = False) -> None:
    """Publish one mask file through a temporary sibling, which is removed if ``write`` or the rename fails.

    ``write`` serializes the mask into the open temporary file, so mask formats only differ in their serializer.
    """

    if mask_path.exists() and not overwrite:
        raise FileExistsError(f"Mask already exists: {mask_path}")
    temporary = mask_path.with_name(f".{mask_path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            write(stream)
        temporary.replace(mask_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_pixel_mask_rle(mask_path: Path, mask_image: np.ndarray, *, overwrite: bool = False) -> None:
    """Atomically write one uint8 class map as an uncompressed ``.rle.npz`` file."""

    if not mask_path.name.endswith(RLE_MASK_SUFFIX):
        raise ValueError(f"RLE mask path must end with {RLE_MASK_SUFFIX}: {mask_path}")
    arrays = encode_pixel_mask_rle(mask_image)
    # np.savez appends .npz to path names that lack it, so it writes through an open handle.
    write_mask_file_atomically(mask_path, lambda stream: np.savez(stream, **arrays), overwrite=overwrite)


class PixelMaskRle(NamedTuple):
    """One validated ``.rle.npz`` mask."""

    shape: tuple[int, int]
    starts: np.ndarray
    lengths: np.ndarray
    values: np.ndarray


def read_pixel_mask_rle(mask_path: Path) -> PixelMaskRle:
    """Read and validate one ``.rle.npz`` mask in O(runs).

    Returns (height, width), the int64 run starts and lengths, and the uint8 run label IDs.
    """

    try:
        archive = np.load(mask_path, allow_pickle=False)
    except FileNotFoundError:
        raise FileNotFoundError(f"Required pixel mask is missing: {mask_path}") from None
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"RLE mask {mask_path} is not a readable .npz archive: {error}") from error
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"RLE mask {mask_path} must be an .npz archive, got a bare {type(archive).__name__}")
    with archive:
        if set(archive.files) != _RLE_MASK_ARRAYS:
            raise ValueError(f"RLE mask {mask_path} must hold exactly {sorted(_RLE_MASK_ARRAYS)}, got {archive.files}")
        try:
            shape = archive["shape"]
            runs = archive["runs"]
            values = archive["values"]
        except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as error:
            raise ValueError(f"RLE mask {mask_path} has unreadable arrays: {error}") from error
    # NpzFile returns raw bytes for a member without the .npy header.
    for name, array in (("shape", shape), ("runs", runs), ("values", values)):
        if not isinstance(array, np.ndarray):
            raise ValueError(f"RLE mask {mask_path} {name} is not an .npy array")
    if shape.dtype != np.uint32 or shape.shape != (2,):
        raise ValueError(f"RLE mask {mask_path} shape must be uint32 [2], got {shape.dtype} {shape.shape}")
    if runs.dtype != np.uint32 or runs.ndim != 2 or runs.shape[1] != 2:
        raise ValueError(f"RLE mask {mask_path} runs must be uint32 [R, 2], got {runs.dtype} {runs.shape}")
    if values.dtype != np.uint8 or values.shape != runs.shape[:1]:
        raise ValueError(
            f"RLE mask {mask_path} values must be uint8 [{runs.shape[0]}], got {values.dtype} {values.shape}"
        )
    height, width = int(shape[0]), int(shape[1])
    if height == 0 or width == 0:
        raise ValueError(f"RLE mask {mask_path} has an empty shape {(height, width)}")
    if height * width > _MAX_RLE_MASK_PIXELS:
        raise ValueError(f"RLE mask {mask_path} shape {(height, width)} is over {_MAX_RLE_MASK_PIXELS} pixels")
    starts = runs[:, 0].astype(np.int64)
    lengths = runs[:, 1].astype(np.int64)
    if runs.shape[0] > 0:
        ends = starts + lengths
        if lengths.min() == 0:
            raise ValueError(f"RLE mask {mask_path} has zero-length runs")
        if np.any(starts[1:] < ends[:-1]):
            raise ValueError(f"RLE mask {mask_path} runs must be sorted by start and must not overlap")
        if ends[-1] > height * width:
            raise ValueError(f"RLE mask {mask_path} runs end at pixel {ends[-1]}, outside its {height}x{width} shape")
        if values.min() == 0:
            raise ValueError(f"RLE mask {mask_path} stores unassigned runs, value 0 must be left implicit")
    return PixelMaskRle((height, width), starts, lengths, values)


def rle_runs_to_flat_idxs(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Expand validated runs into sorted int64 row-major flat pixel indices."""

    # Each output position is its rank among all expanded pixels plus the gap skipped before its run.
    run_offsets = np.cumsum(lengths) - lengths
    return np.arange(int(lengths.sum()), dtype=np.int64) + np.repeat(starts - run_offsets, lengths)


def rle_to_mask_image(rle: PixelMaskRle) -> np.ndarray:
    """Rebuild the dense uint8 class map an RLE mask was encoded from."""

    mask_image = np.zeros(rle.shape[0] * rle.shape[1], dtype=np.uint8)
    mask_image[rle_runs_to_flat_idxs(rle.starts, rle.lengths)] = np.repeat(rle.values, rle.lengths)
    return mask_image.reshape(rle.shape)
