# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import zipfile

from pathlib import Path
from typing import get_args

import numpy as np
import pytest

from nurec.utils import pixel_mask_rle as pixel_mask_rle_module
from nurec.utils.pixel_mask_rle import (
    PIXEL_MASK_SUFFIXES,
    PixelMaskFormat,
    encode_pixel_mask_rle,
    read_pixel_mask_rle,
    rle_to_mask_image,
    save_pixel_mask_rle,
)


def test_every_pixel_mask_format_has_a_suffix() -> None:
    assert tuple(PIXEL_MASK_SUFFIXES) == get_args(PixelMaskFormat)


def test_rle_encoding_is_lossless_for_class_maps(tmp_path: Path) -> None:
    """Touching runs with different labels stay separate."""
    image = np.array([[0, 1, 1, 2], [2, 2, 0, 3], [3, 0, 0, 7]], dtype=np.uint8)
    rle_path = tmp_path / "000000.rle.npz"
    save_pixel_mask_rle(rle_path, image)

    rle = read_pixel_mask_rle(rle_path)

    assert rle.shape == (3, 4)
    assert np.stack((rle.starts, rle.lengths), axis=1).tolist() == [[1, 2], [3, 3], [7, 2], [11, 1]]
    assert rle.values.tolist() == [1, 2, 3, 7]
    np.testing.assert_array_equal(rle_to_mask_image(rle), image)


_VALID_RLE_ARRAYS: dict[str, np.ndarray] = {
    "shape": np.array([3, 4], dtype=np.uint32),
    "runs": np.array([[1, 2], [5, 3]], dtype=np.uint32),
    "values": np.array([255, 255], dtype=np.uint8),
}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"runs": np.array([[1, 0], [5, 3]], dtype=np.uint32)}, "zero-length runs"),
        ({"runs": np.array([[1, 5], [5, 3]], dtype=np.uint32)}, "sorted by start and must not overlap"),
        ({"runs": np.array([[5, 3], [1, 2]], dtype=np.uint32)}, "sorted by start and must not overlap"),
        ({"runs": np.array([[1, 2], [10, 3]], dtype=np.uint32)}, r"end at pixel 13, outside its 3x4 shape"),
        ({"runs": np.array([[1, 2], [5, 3]], dtype=np.int64)}, r"runs must be uint32 \[R, 2\]"),
        ({"runs": np.array([[1, 2, 0], [5, 3, 0]], dtype=np.uint32)}, r"runs must be uint32 \[R, 2\]"),
        ({"values": np.array([255], dtype=np.uint8)}, r"values must be uint8 \[2\]"),
        ({"values": np.array([255, 255], dtype=np.int64)}, r"values must be uint8 \[2\]"),
        ({"values": np.array([255, 0], dtype=np.uint8)}, "value 0 must be left implicit"),
        ({"shape": np.array([0, 4], dtype=np.uint32)}, "empty shape"),
        ({"shape": np.array([3, 4, 1], dtype=np.uint32)}, r"shape must be uint32 \[2\]"),
        ({"shape": np.array([3, 4], dtype=np.int64)}, r"shape must be uint32 \[2\]"),
        ({"shape": np.array([1 << 15, (1 << 15) + 1], dtype=np.uint32)}, "is over 1073741824 pixels"),
        ({"values": None}, "must hold exactly"),
        ({"extra": np.zeros(1)}, "must hold exactly"),
    ],
    ids=[
        "zero length",
        "overlap",
        "unsorted",
        "out of bounds",
        "int64 runs",
        "runs width 3",
        "values count",
        "int64 values",
        "unassigned value",
        "empty shape",
        "3D shape",
        "int64 shape",
        "oversized shape",
        "missing values",
        "unknown array",
    ],
)
def test_rle_reader_rejects_corrupt_arrays(tmp_path: Path, overrides: dict, message: str) -> None:
    arrays = {name: array for name, array in {**_VALID_RLE_ARRAYS, **overrides}.items() if array is not None}
    rle_path = tmp_path / "000000.rle.npz"
    with rle_path.open("wb") as stream:
        np.savez(stream, **arrays)

    with pytest.raises(ValueError, match=message):
        read_pixel_mask_rle(rle_path)


def test_rle_reader_accepts_a_shape_at_the_pixel_cap(tmp_path: Path) -> None:
    rle_path = tmp_path / "000000.rle.npz"
    with rle_path.open("wb") as stream:
        np.savez(stream, **{**_VALID_RLE_ARRAYS, "shape": np.array([1 << 15, 1 << 15], dtype=np.uint32)})

    assert read_pixel_mask_rle(rle_path).shape == (1 << 15, 1 << 15)


def test_rle_reader_rejects_unreadable_files(tmp_path: Path) -> None:
    rle_path = tmp_path / "000000.rle.npz"
    with rle_path.open("wb") as stream:
        np.save(stream, _VALID_RLE_ARRAYS["runs"])
    with pytest.raises(ValueError, match="must be an .npz archive"):
        read_pixel_mask_rle(rle_path)

    save_pixel_mask_rle(rle_path, np.full((3, 4), 255, dtype=np.uint8), overwrite=True)
    rle_path.write_bytes(rle_path.read_bytes()[:100])
    with pytest.raises(ValueError, match="not a readable .npz archive"):
        read_pixel_mask_rle(rle_path)

    rle_path.write_bytes(b"not a mask")
    with pytest.raises(ValueError, match="not a readable .npz archive"):
        read_pixel_mask_rle(rle_path)

    with zipfile.ZipFile(rle_path, "w") as archive:
        archive.writestr("shape.npy", b"garbage")
        for name in ("runs", "values"):
            buffer = io.BytesIO()
            np.save(buffer, _VALID_RLE_ARRAYS[name])
            archive.writestr(f"{name}.npy", buffer.getvalue())
    with pytest.raises(ValueError, match="shape is not an .npy array"):
        read_pixel_mask_rle(rle_path)

    with pytest.raises(FileNotFoundError, match="Required pixel mask is missing"):
        read_pixel_mask_rle(tmp_path / "missing.rle.npz")


def test_rle_writer_refuses_to_clobber_and_rejects_non_uint8_images(tmp_path: Path) -> None:
    rle_path = tmp_path / "000000.rle.npz"
    save_pixel_mask_rle(rle_path, np.zeros((2, 2), dtype=np.uint8))

    with pytest.raises(FileExistsError, match="Mask already exists"):
        save_pixel_mask_rle(rle_path, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="needs a 2D uint8 image"):
        encode_pixel_mask_rle(np.zeros((2, 2), dtype=np.bool_))
    with pytest.raises(ValueError, match="must end with .rle.npz"):
        save_pixel_mask_rle(tmp_path / "000000.npz", np.zeros((2, 2), dtype=np.uint8))


def test_rle_encoder_rejects_masks_over_the_reader_pixel_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pixel_mask_rle_module, "_MAX_RLE_MASK_PIXELS", 12)
    assert encode_pixel_mask_rle(np.full((3, 4), 255, dtype=np.uint8))["shape"].tolist() == [3, 4]

    monkeypatch.setattr(pixel_mask_rle_module, "_MAX_RLE_MASK_PIXELS", 11)
    with pytest.raises(ValueError, match="is empty or over 11 pixels"):
        encode_pixel_mask_rle(np.full((3, 4), 255, dtype=np.uint8))


def test_rle_writer_removes_its_temporary_file_when_the_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rle_path = tmp_path / "000000.rle.npz"

    def failing_savez(stream, **arrays) -> None:
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pixel_mask_rle_module.np, "savez", failing_savez)
    with pytest.raises(OSError, match="disk full"):
        save_pixel_mask_rle(rle_path, np.full((3, 4), 255, dtype=np.uint8))
    assert not rle_path.exists()
    assert not list(tmp_path.glob(".*.tmp"))
