# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import logging
import threading
import time

from functools import partial
from pathlib import Path
from typing import Any, Generator, Iterator
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from ncore.data import OpenCVPinholeCameraModelParameters, ShutterType
from ncore.sensors import camera_model_from_parameters
from nurec.datasets import vehicle_light as vehicle_light_module
from nurec.datasets.tracks import CuboidTracks, TrackFlags
from nurec.datasets.vehicle_light import (
    _assign_frame_batch,
    _AssignmentTotals,
    _CameraFrameCache,
    _CameraFrameRays,
    _cgroup_cpu_quota,
    _count_tracks_overlapping_interval,
    _flatten_ray_intersections,
    _frame_batch_is_full,
    _frame_load_workers,
    _FrameKey,
    _load_class_pixel_mask,
    _load_frame,
    _load_masked_pixel_idxs,
    _load_rle_class_pixel_idxs,
    _OrderedPrefetch,
    _PlannedFrame,
    _select_frontmost_intersection_rows,
    convert_pixel_masks_to_rle,
    get_masked_camera_track_point_clouds,
    load_source_indexed_pixel_mask_paths,
    shared_vehicle_light_frame_cache,
)
from nurec.utils import pixel_mask_rle as pixel_mask_rle_module
from nurec.utils.pixel_mask_rle import encode_pixel_mask_rle, save_pixel_mask_rle


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_manifest(
    path: Path,
    sampled_frames: list[dict],
    *,
    camera_ids: list[str] | None = None,
    source_dataset_path: Path | None = None,
    mask_format: object = None,
    path_template: str | None = None,
) -> None:
    for frame in sampled_frames:
        frame.setdefault("active_label_ids", [255])
    identity_sha256 = _canonical_sha256(sampled_frames)
    source_provenance: dict[str, object] = {
        "camera_ids": camera_ids or sorted({str(frame["camera_id"]) for frame in sampled_frames}),
        "sampled_frames": sampled_frames,
        "sampled_frame_identity_count": len(sampled_frames),
        "sampled_frame_identity_sha256": identity_sha256,
    }
    if source_dataset_path is not None:
        source_provenance["dataset"] = {
            "filename": source_dataset_path.name,
            "size_bytes": source_dataset_path.stat().st_size,
            "sha256": hashlib.sha256(source_dataset_path.read_bytes()).hexdigest(),
        }
    label_schema: dict[str, object] = {"classes": [{"label_id": 255, "name": "vehicle_light", "outputs": ["semantic"]}]}
    if mask_format is not None:
        label_schema["mask_format"] = mask_format
    if path_template is not None:
        label_schema["path_template"] = path_template
    path.write_text(
        json.dumps(
            {
                "schema_version": 4,
                "label_schema": label_schema,
                "source_provenance": source_provenance,
            }
        ),
        encoding="utf-8",
    )


def _manifest_fixture(tmp_path: Path) -> tuple[Path, Path, list[dict]]:
    mask_root = tmp_path / "masks"
    camera_root = mask_root / "camera_front"
    camera_root.mkdir(parents=True)
    (camera_root / "000003.png").touch()
    sampled_frames = [
        {
            "camera_id": "camera_front",
            "source_frame_index": 3,
            "source_frame_file": "000003.jpg",
        }
    ]
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(manifest_path, sampled_frames)
    return mask_root, manifest_path, sampled_frames


@pytest.mark.parametrize(
    "field,value,message",
    [("schema_version", version, "schema_version must be 4") for version in (1, 2, 3)]
    + [("label_schema", {"classes": []}, "one semantic vehicle_light")]
    + [
        (
            "label_schema",
            {"classes": [{"label_id": label_id, "name": "vehicle_light", "outputs": ["semantic"]}]},
            "one semantic vehicle_light",
        )
        for label_id in (0, 256, True)
    ],
)
def test_source_index_manifest_requires_valid_schema_and_light_class(tmp_path: Path, field, value, message) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


@pytest.mark.parametrize("light_id,empty", [(255, False), (7, False), (7, True)])
def test_source_index_manifest_maps_exact_camera_frames(tmp_path: Path, light_id: int, empty: bool) -> None:
    mask_root, manifest_path, original = _manifest_fixture(tmp_path)
    frames = (
        []
        if empty
        else [
            {**original[0], "active_label_ids": [light_id]},
            {**original[0], "source_frame_index": 4, "source_frame_file": "000004.jpg", "active_label_ids": [2]},
            {**original[0], "source_frame_index": 5, "source_frame_file": "000005.jpg", "active_label_ids": [3]},
        ]
    )
    if not empty:
        (mask_root / "camera_front" / "000005.png").touch()
    _write_manifest(manifest_path, frames)
    manifest = json.loads(manifest_path.read_text())
    manifest["label_schema"]["classes"] = [
        {"label_id": light_id, "name": "vehicle_light", "outputs": ["semantic"]},
        {"label_id": 2, "name": "cone", "outputs": ["instances"]},
        {"label_id": 3, "name": "pole", "outputs": ["semantic"]},
    ]
    manifest_path.write_text(json.dumps(manifest))
    paths = load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])
    assert paths == {"camera_front": {} if empty else {3: mask_root / "camera_front" / "000003.png"}}


@pytest.mark.parametrize("camera_ids", [["camera_front"], ["camera_front", "camera_front_fisheye"]])
def test_source_index_manifest_supports_flat_single_sampled_camera(tmp_path: Path, camera_ids: list[str]) -> None:
    """An unsampled RGB camera must not turn a valid flat SAM3 layout into a multi-camera layout."""
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    camera_root = mask_root / "camera_front"
    (camera_root / "000003.png").rename(mask_root / "000003.png")
    camera_root.rmdir()

    paths = load_source_indexed_pixel_mask_paths(mask_root, manifest_path, camera_ids)

    assert paths["camera_front"] == {3: mask_root / "000003.png"}
    assert all(not paths[camera_id] for camera_id in camera_ids if camera_id != "camera_front")


@pytest.mark.parametrize("camera_ids", [["camera_front"], ["camera_front", "camera_front_fisheye"]])
def test_source_index_manifest_requires_subdirectories_for_multiple_sampled_cameras(
    tmp_path: Path, camera_ids: list[str]
) -> None:
    """Selecting one camera from a multi-camera artifact must not allow ambiguous flat masks."""
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    camera_root = mask_root / "camera_front"
    (camera_root / "000003.png").rename(mask_root / "000003.png")
    camera_root.rmdir()
    _write_manifest(manifest_path, [*sampled_frames, {**sampled_frames[0], "camera_id": "camera_rear"}])

    with pytest.raises(FileNotFoundError, match="Multi-camera pixel masks require a subdirectory for camera_front"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, camera_ids)


@pytest.mark.parametrize(
    "camera_ids",
    [
        ["camera_front", "camera_front_fisheye"],
        ["camera_front_fisheye", "camera_front", "camera_left_fisheye"],
        ["camera_front_fisheye", "camera_left_fisheye"],
    ],
)
def test_source_index_manifest_skips_unsampled_cameras(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, camera_ids: list[str]
) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)

    paths = load_source_indexed_pixel_mask_paths(mask_root, manifest_path, camera_ids)

    assert paths == {
        camera_id: {3: mask_root / "camera_front" / "000003.png"} if camera_id == "camera_front" else {}
        for camera_id in camera_ids
    }
    assert "vehicle-light initialization only" in caplog.text
    assert "RGB supervision is unaffected" in caplog.text


@pytest.mark.parametrize("failure", ["missing_mask", "missing_directory", "extra_mask"])
def test_source_index_manifest_still_validates_masks_with_unsampled_cameras(tmp_path: Path, failure: str) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    camera_root = mask_root / "camera_front"
    if failure == "extra_mask":
        (camera_root / "000004.png").touch()
    else:
        (camera_root / "000003.png").unlink()
        if failure == "missing_directory":
            camera_root.rmdir()

    with pytest.raises(FileNotFoundError, match="camera_front"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front", "camera_front_fisheye"])


def test_source_index_manifest_rejects_declared_camera_without_samples(tmp_path: Path) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    _write_manifest(manifest_path, sampled_frames, camera_ids=["camera_front", "camera_rear"])

    with pytest.raises(ValueError, match="must match sampled-frame cameras"):
        load_source_indexed_pixel_mask_paths(
            mask_root, manifest_path, ["camera_front", "camera_rear", "camera_front_fisheye"]
        )


def test_source_index_manifest_rejects_filename_index_mismatch(tmp_path: Path) -> None:
    mask_root = tmp_path / "masks"
    camera_root = mask_root / "camera_front"
    camera_root.mkdir(parents=True)
    (camera_root / "000003.png").touch()
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [{"camera_id": "camera_front", "source_frame_index": 3, "source_frame_file": "000004.jpg"}],
    )

    with pytest.raises(ValueError, match="filename/index mismatch"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


@pytest.mark.parametrize(
    ("field_name", "message"),
    [
        (
            "sampled_frame_identity_count",
            "source_provenance sampled-frame count mismatch",
        ),
        (
            "sampled_frame_identity_sha256",
            "invalid source_provenance sampled_frame_identity_sha256",
        ),
    ],
)
def test_source_index_manifest_requires_identity_fields(
    tmp_path: Path,
    field_name: str,
    message: str,
) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["source_provenance"][field_name]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


def test_source_index_manifest_rejects_identity_hash_mismatch(tmp_path: Path) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_provenance"]["sampled_frame_identity_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="source_provenance sampled_frame_identity_sha256 mismatch"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


@pytest.mark.parametrize("camera_ids", [["camera_rear"], ["camera_front", "camera_rear"]])
def test_source_index_manifest_requires_sampled_camera_provenance(tmp_path: Path, camera_ids) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    _write_manifest(manifest_path, sampled_frames, camera_ids=camera_ids)

    with pytest.raises(ValueError, match="must match sampled-frame cameras"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


def test_source_index_manifest_validates_local_dataset_provenance(tmp_path: Path) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    dataset_path = tmp_path / "clip.json"
    dataset_path.write_text('{"clip": 1}', encoding="utf-8")
    _write_manifest(manifest_path, sampled_frames, source_dataset_path=dataset_path)

    load_source_indexed_pixel_mask_paths(
        mask_root,
        manifest_path,
        ["camera_front"],
        source_dataset_path=dataset_path,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_provenance"]["dataset"]["size_bytes"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset provenance mismatch"):
        load_source_indexed_pixel_mask_paths(
            mask_root,
            manifest_path,
            ["camera_front"],
            source_dataset_path=dataset_path,
        )


def test_source_index_manifest_rejects_missing_source_dataset(tmp_path: Path) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    missing_dataset = tmp_path / "missing.ncore"

    with pytest.raises(FileNotFoundError, match="missing.ncore"):
        load_source_indexed_pixel_mask_paths(
            mask_root,
            manifest_path,
            ["camera_front"],
            source_dataset_path=missing_dataset,
        )


_PNG_PATH_TEMPLATE = "masks/{camera_id}/{source_frame_index:06d}.png"
_RLE_PATH_TEMPLATE = "masks/{camera_id}/{source_frame_index:06d}.rle.npz"


@pytest.mark.parametrize(
    ("mask_format", "path_template", "suffix"),
    [
        (None, None, ".png"),
        ("png", None, ".png"),
        ("rle", None, ".rle.npz"),
        ("rle", _PNG_PATH_TEMPLATE, ".rle.npz"),
        ("rle", _RLE_PATH_TEMPLATE, ".rle.npz"),
    ],
    ids=["field absent", "png", "rle", "rle converted from png", "rle written by the producer"],
)
def test_source_index_manifest_selects_the_mask_format(
    tmp_path: Path,
    mask_format: str | None,
    path_template: str | None,
    suffix: str,
) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    # Both formats sit side by side after a conversion, and each check only sees its own files.
    (mask_root / "camera_front" / "000003.rle.npz").touch()
    _write_manifest(manifest_path, sampled_frames, mask_format=mask_format, path_template=path_template)

    paths = load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])

    assert paths == {"camera_front": {3: mask_root / "camera_front" / f"000003{suffix}"}}


@pytest.mark.parametrize("mask_format", ["jpeg", ["rle"], 1])
def test_source_index_manifest_rejects_unknown_mask_formats(tmp_path: Path, mask_format: object) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    _write_manifest(manifest_path, sampled_frames, mask_format=mask_format)

    with pytest.raises(ValueError, match="mask_format must be one of"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


@pytest.mark.parametrize(("mask_format", "stored"), [(None, "missing"), ("png", "'png'")])
def test_source_index_manifest_rejects_rle_path_template_without_rle_format(
    tmp_path: Path, mask_format: str | None, stored: str
) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    (mask_root / "camera_front" / "000003.rle.npz").touch()
    _write_manifest(manifest_path, sampled_frames, mask_format=mask_format, path_template=_RLE_PATH_TEMPLATE)

    with pytest.raises(ValueError, match=f"names RLE masks, but label_schema.mask_format is {stored}"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


def test_rle_manifest_requires_the_exact_rle_file_set(tmp_path: Path) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    camera_root = mask_root / "camera_front"
    _write_manifest(manifest_path, sampled_frames, mask_format="rle")

    # The PNG is there, but an RLE manifest must not fall back to it.
    with pytest.raises(FileNotFoundError, match=r"missing=\['000003.rle.npz'\] extra=\[\]"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])

    (camera_root / "000003.rle.npz").touch()
    (camera_root / "000004.rle.npz").touch()
    with pytest.raises(FileNotFoundError, match=r"missing=\[\] extra=\['000004.rle.npz'\]"):
        load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])


def test_source_index_manifest_rejects_same_size_dataset_content_change(tmp_path: Path) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    dataset_path = tmp_path / "clip.json"
    dataset_path.write_text('{"clip": 1}', encoding="utf-8")
    _write_manifest(manifest_path, sampled_frames, source_dataset_path=dataset_path)

    dataset_path.write_text('{"clip": 2}', encoding="utf-8")

    with pytest.raises(ValueError, match="dataset provenance mismatch"):
        load_source_indexed_pixel_mask_paths(
            mask_root,
            manifest_path,
            ["camera_front"],
            source_dataset_path=dataset_path,
        )


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.zeros((2, 2, 3), dtype=np.uint8), "single-channel"),
        (np.zeros((2, 2), dtype=np.uint16), "uint8 storage"),
        (np.zeros((2, 3), dtype=np.uint8), "aspect ratio"),
    ],
)
def test_class_mask_loader_rejects_ambiguous_encodings(
    tmp_path: Path,
    image: np.ndarray,
    message: str,
) -> None:
    mask_path = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask_path), image)

    with pytest.raises(ValueError, match=message):
        _load_class_pixel_mask(
            mask_path,
            frame_width=2,
            frame_height=2,
            camera_id="camera_front",
            label_id=7,
        )


@pytest.mark.parametrize("value,expected", [(0, False), (255, True), (17, False)])
def test_class_mask_loader_accepts_uniform_maps(tmp_path, value, expected):
    """Uniform class maps preserve requested-label selection and boolean storage."""
    mask_path = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask_path), np.full((2, 2), value, dtype=np.uint8))
    mask = _load_class_pixel_mask(mask_path, frame_width=2, frame_height=2, camera_id="camera_front", label_id=255)
    assert mask.dtype == np.bool_
    assert bool(mask.all()) is expected
    assert bool(mask.any()) is expected


def test_class_mask_loader_selects_only_requested_label_when_resizing(tmp_path: Path) -> None:
    mask_path = tmp_path / "mask.png"
    image = np.array([[0, 7], [2, 0]], dtype=np.uint8)
    assert cv2.imwrite(str(mask_path), image)

    mask = _load_class_pixel_mask(
        mask_path,
        frame_width=4,
        frame_height=4,
        camera_id="camera_front",
        label_id=7,
    )

    assert mask.shape == (4, 4)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, np.repeat(np.repeat(image == 7, 2, axis=0), 2, axis=1))


def _write_png_and_rle(directory: Path, image: np.ndarray) -> tuple[Path, Path]:
    png_path = directory / "000000.png"
    rle_path = directory / "000000.rle.npz"
    assert cv2.imwrite(str(png_path), image)
    save_pixel_mask_rle(rle_path, image)
    return png_path, rle_path


@pytest.mark.parametrize(
    ("lit_pixels", "expected_runs"),
    [
        ([], []),
        (list(range(12)), [[0, 12]]),
        ([3, 4, 5], [[3, 3]]),
        ([11], [[11, 1]]),
    ],
    ids=["empty", "full", "run crossing a row", "last pixel"],
)
def test_rle_mask_matches_the_png_loader(
    tmp_path: Path,
    lit_pixels: list[int],
    expected_runs: list[list[int]],
) -> None:
    image = np.zeros(12, dtype=np.uint8)
    image[lit_pixels] = 255
    image = image.reshape(3, 4)
    png_path, rle_path = _write_png_and_rle(tmp_path, image)
    frame: dict[str, Any] = {"frame_width": 4, "frame_height": 3, "camera_id": "camera_front", "label_id": 255}

    rle_idxs = _load_rle_class_pixel_idxs(rle_path, **frame)

    assert encode_pixel_mask_rle(image)["runs"].tolist() == expected_runs
    assert rle_idxs.dtype == np.int64
    assert rle_idxs.tolist() == lit_pixels
    np.testing.assert_array_equal(rle_idxs, np.flatnonzero(_load_class_pixel_mask(png_path, **frame)))
    # The frame loop's entry point returns the same indices for both formats.
    png_idxs = _load_masked_pixel_idxs(png_path, **frame)
    assert png_idxs.dtype == np.int64
    np.testing.assert_array_equal(_load_masked_pixel_idxs(rle_path, **frame), png_idxs)


@pytest.mark.parametrize(
    ("label_id", "expected"),
    [(1, [1, 2]), (2, [3, 4, 5]), (3, [7, 8]), (7, [11]), (255, [])],
)
def test_rle_class_map_selects_only_the_requested_label(tmp_path: Path, label_id: int, expected: list[int]) -> None:
    image = np.array([[0, 1, 1, 2], [2, 2, 0, 3], [3, 0, 0, 7]], dtype=np.uint8)
    png_path, rle_path = _write_png_and_rle(tmp_path, image)
    frame: dict[str, Any] = {"frame_width": 4, "frame_height": 3, "camera_id": "camera_front", "label_id": label_id}

    rle_idxs = _load_rle_class_pixel_idxs(rle_path, **frame)

    assert rle_idxs.tolist() == expected
    np.testing.assert_array_equal(rle_idxs, np.flatnonzero(_load_class_pixel_mask(png_path, **frame)))


def test_rle_mask_resizes_like_the_png_loader(tmp_path: Path) -> None:
    png_path, rle_path = _write_png_and_rle(tmp_path, np.array([[0, 7], [2, 0]], dtype=np.uint8))
    frame: dict[str, Any] = {"frame_width": 4, "frame_height": 4, "camera_id": "camera_front", "label_id": 7}

    rle_idxs = _load_rle_class_pixel_idxs(rle_path, **frame)

    assert rle_idxs.tolist() == np.flatnonzero(_load_class_pixel_mask(png_path, **frame)).tolist()
    assert rle_idxs.tolist() == [2, 3, 6, 7]
    with pytest.raises(ValueError, match="incompatible aspect ratio"):
        _load_rle_class_pixel_idxs(rle_path, frame_width=4, frame_height=3, camera_id="camera_front", label_id=7)


def test_converter_writes_rle_for_every_semantic_frame_and_marks_the_manifest(tmp_path: Path) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    camera_root = mask_root / "camera_front"
    # Frame 5 holds only another semantic class, but its mask is still part of the file set the loader checks.
    frames = [
        {**sampled_frames[0], "active_label_ids": [255, 3]},
        {**sampled_frames[0], "source_frame_index": 5, "source_frame_file": "000005.jpg", "active_label_ids": [3]},
    ]
    _write_manifest(manifest_path, frames)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["label_schema"]["classes"].append({"label_id": 3, "name": "pole", "outputs": ["semantic"]})
    manifest["label_schema"]["path_template"] = "masks/{camera_id}/{source_frame_index:06d}.png"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    light_image = np.zeros((3, 4), dtype=np.uint8)
    light_image[1, 2:] = 255
    light_image[0, 0] = 3
    assert cv2.imwrite(str(camera_root / "000003.png"), light_image)
    assert cv2.imwrite(str(camera_root / "000005.png"), np.full((3, 4), 3, dtype=np.uint8))

    assert convert_pixel_masks_to_rle(mask_root, manifest_path) == 2

    # Only mask_format is added, so the identity hash still validates and path_template still names the kept PNGs.
    converted = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert converted["label_schema"].pop("mask_format") == "rle"
    assert converted == manifest
    assert (camera_root / "000003.png").is_file()
    assert (camera_root / "000005.rle.npz").is_file()
    paths = load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])
    rle_path = camera_root / "000003.rle.npz"
    assert paths == {"camera_front": {3: rle_path}}
    frame: dict[str, Any] = {"frame_width": 4, "frame_height": 3, "camera_id": "camera_front"}
    assert _load_rle_class_pixel_idxs(rle_path, label_id=255, **frame).tolist() == [6, 7]
    assert _load_rle_class_pixel_idxs(rle_path, label_id=3, **frame).tolist() == [0]
    with pytest.raises(ValueError, match="Only PNG SAM3 mask manifests"):
        convert_pixel_masks_to_rle(mask_root, manifest_path)


def test_converter_rejects_stray_rle_files_and_keeps_the_png_manifest(tmp_path: Path) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    camera_root = mask_root / "camera_front"
    assert cv2.imwrite(str(camera_root / "000003.png"), np.full((3, 4), 255, dtype=np.uint8))
    # Left behind by an earlier conversion of a larger frame set, the PNG check never sees it.
    (camera_root / "000009.rle.npz").touch()
    before = manifest_path.read_bytes()

    with pytest.raises(FileNotFoundError, match=r"missing=\[\] extra=\['000009.rle.npz'\]"):
        convert_pixel_masks_to_rle(mask_root, manifest_path)

    assert manifest_path.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp"))
    paths = load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])
    assert paths == {"camera_front": {3: camera_root / "000003.png"}}


def test_converter_rejects_rle_that_differs_from_the_png(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    assert cv2.imwrite(str(mask_root / "camera_front" / "000003.png"), np.full((3, 4), 255, dtype=np.uint8))
    before = manifest_path.read_bytes()

    def encode_without_runs(image: np.ndarray) -> dict[str, np.ndarray]:
        return {**encode_pixel_mask_rle(image), "runs": np.zeros((0, 2), np.uint32), "values": np.zeros(0, np.uint8)}

    monkeypatch.setattr(pixel_mask_rle_module, "encode_pixel_mask_rle", encode_without_runs)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        convert_pixel_masks_to_rle(mask_root, manifest_path)
    assert manifest_path.read_bytes() == before


def test_converter_removes_the_temporary_manifest_on_any_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mask_root, manifest_path, _ = _manifest_fixture(tmp_path)
    assert cv2.imwrite(str(mask_root / "camera_front" / "000003.png"), np.full((3, 4), 255, dtype=np.uint8))
    before = manifest_path.read_bytes()
    load_paths = vehicle_light_module._load_semantic_mask_paths

    def interrupted(root: Path, path: Path, camera_ids: list[str]):
        if path.name.endswith(".tmp"):
            raise RuntimeError("interrupted")
        return load_paths(root, path, camera_ids)

    monkeypatch.setattr(vehicle_light_module, "_load_semantic_mask_paths", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        convert_pixel_masks_to_rle(mask_root, manifest_path)
    assert manifest_path.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp"))


def test_converter_failing_partway_keeps_the_png_manifest_and_retries_with_overwrite(tmp_path: Path) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    camera_root = mask_root / "camera_front"
    second_frame = {**sampled_frames[0], "source_frame_index": 5, "source_frame_file": "000005.jpg"}
    _write_manifest(manifest_path, [*sampled_frames, second_frame])
    assert cv2.imwrite(str(camera_root / "000003.png"), np.full((3, 4), 255, dtype=np.uint8))
    # The 3-channel second mask fails after the first frame's RLE file is already written.
    assert cv2.imwrite(str(camera_root / "000005.png"), np.full((3, 4, 3), 255, dtype=np.uint8))
    before = manifest_path.read_bytes()

    with pytest.raises(ValueError, match="must be single-channel"):
        convert_pixel_masks_to_rle(mask_root, manifest_path)

    assert manifest_path.read_bytes() == before
    paths = load_source_indexed_pixel_mask_paths(mask_root, manifest_path, ["camera_front"])
    assert paths == {"camera_front": {3: camera_root / "000003.png", 5: camera_root / "000005.png"}}

    assert cv2.imwrite(str(camera_root / "000005.png"), np.full((3, 4), 255, dtype=np.uint8))
    with pytest.raises(FileExistsError, match="000003.rle.npz"):
        convert_pixel_masks_to_rle(mask_root, manifest_path)
    assert convert_pixel_masks_to_rle(mask_root, manifest_path, overwrite=True) == 2
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["label_schema"]["mask_format"] == "rle"


@pytest.mark.parametrize(
    ("interval_start_us", "interval_end_us", "expected_count"),
    [
        (0, 9, 0),
        (10, 10, 1),
        (19, 20, 2),
        (25, 35, 2),
        (41, 50, 0),
    ],
)
def test_count_tracks_overlapping_interval_is_inclusive(
    interval_start_us: int,
    interval_end_us: int,
    expected_count: int,
) -> None:
    count = _count_tracks_overlapping_interval(
        torch.tensor([10, 20, 30]),
        torch.tensor([19, 29, 40]),
        interval_start_us,
        interval_end_us,
    )

    assert count == expected_count


@pytest.mark.parametrize("n_rays", [4, 10], ids=["exact ray count", "oversized ray count"])
def test_frontmost_ray_intersection_selects_one_visible_track_per_ray(n_rays: int) -> None:
    intersection_ts = torch.tensor(
        [
            [8.0, 12.0],
            [3.0, 5.0],
            [4.0, 6.0],
            [2.0, 3.0],
        ]
    )
    intersection_idxs = torch.tensor(
        [
            [0, 4],
            [0, 2],
            [1, 7],
            [3, 1],
        ],
        dtype=torch.int32,
    )

    selected = _select_frontmost_intersection_rows(intersection_ts, intersection_idxs, n_rays=n_rays)

    assert selected.tolist() == [1, 2, 3]


def test_flatten_ray_intersections_uses_only_reported_dense_slots() -> None:
    intersection_ts, intersection_idxs = _flatten_ray_intersections(
        torch.tensor([2, 0, 1], dtype=torch.int32),
        torch.tensor([[4, 2], [-1, -1], [7, -1]], dtype=torch.int32),
        torch.tensor(
            [
                [[8.0, 12.0], [3.0, 5.0]],
                [[0.0, 0.0], [0.0, 0.0]],
                [[4.0, 6.0], [0.0, 0.0]],
            ]
        ),
    )

    assert intersection_ts.tolist() == [[8.0, 12.0], [3.0, 5.0], [4.0, 6.0]]
    assert intersection_idxs.tolist() == [[0, 4], [0, 2], [2, 7]]


@pytest.mark.parametrize("n_rays", [2, 5], ids=["exact ray count", "oversized ray count"])
def test_frontmost_ray_intersection_breaks_equal_distance_ties_by_track_index(n_rays: int) -> None:
    intersection_ts = torch.tensor([[3.0, 5.0], [3.0, 4.0], [-1.0, 2.0]])
    intersection_idxs = torch.tensor([[0, 8], [0, 3], [1, 5]], dtype=torch.int32)

    selected = _select_frontmost_intersection_rows(intersection_ts, intersection_idxs, n_rays=n_rays)

    assert selected.tolist() == [1, 2]


def _rotation_about_y(angle: float) -> np.ndarray:
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]], dtype=np.float32)


def _random_frames_and_tracks(
    device: torch.device, return_color: bool
) -> tuple[CuboidTracks, list[_CameraFrameRays], list[int]]:
    """Moving, overlapping cuboids with uneven lifetimes, and frames of timed rays that hit several of them."""
    rng = np.random.default_rng(7)
    poses, timestamps, dims = [], [], []
    for _ in range(9):
        start = int(rng.integers(-60_000, 180_000))
        n_poses = int(rng.integers(2, 7))
        track_timestamps = start + np.cumsum(rng.integers(8_000, 40_000, size=n_poses)).astype(np.int64)
        track_poses = np.repeat(np.eye(4, dtype=np.float32)[None], n_poses, axis=0)
        origin = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-0.5, 0.5), rng.uniform(6, 15)], dtype=np.float32)
        velocity = rng.uniform(-20, 20, size=3).astype(np.float32) * 1e-6
        for pose_index, timestamp in enumerate(track_timestamps):
            track_poses[pose_index, :3, :3] = _rotation_about_y(float(rng.uniform(-0.6, 0.6)))
            track_poses[pose_index, :3, 3] = origin + velocity * float(timestamp)
        poses.append(track_poses)
        timestamps.append(track_timestamps)
        dims.append(rng.uniform(1.5, 4.0, size=3).astype(np.float32))
    tracks = CuboidTracks.Factory.from_numpy(
        tracks_id=[f"track_{index}" for index in range(len(poses))],
        tracks_poses=poses,
        tracks_timestamps_us=timestamps,
        tracks_label_class=["car"] * len(poses),
        tracks_flags=[TrackFlags.NONE] * len(poses),
        cuboids_dims=dims,
        device=torch.device("cpu"),
    ).to_device(device)

    track_starts = torch.tensor([int(track_timestamps[0]) for track_timestamps in timestamps])
    track_ends = torch.tensor([int(track_timestamps[-1]) for track_timestamps in timestamps])
    frames, max_intersections = [], []
    for frame_index in range(11):
        start_us = frame_index * 20_000
        end_us = start_us + 12_000
        overlapping = _count_tracks_overlapping_interval(track_starts, track_ends, start_us, end_us)
        if overlapping == 0:
            continue
        n_rays = int(rng.integers(20, 300))
        directions = np.concatenate([rng.uniform(-0.3, 0.3, size=(n_rays, 2)), np.ones((n_rays, 1))], axis=1)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        frame_color = rng.integers(0, 256, size=(n_rays, 3), dtype=np.uint8)
        frames.append(
            _CameraFrameRays(
                origins=torch.as_tensor(rng.normal(0, 0.05, size=(n_rays, 3)), dtype=torch.float32, device=device),
                directions=torch.as_tensor(directions, dtype=torch.float32, device=device),
                rays_timestamps_us=torch.as_tensor(rng.integers(start_us, end_us + 1, size=n_rays), device=device),
                footprints=torch.as_tensor(rng.uniform(1e-3, 1e-2, size=n_rays), dtype=torch.float32, device=device),
                color=torch.as_tensor(frame_color, device=device) if return_color else None,
            )
        )
        max_intersections.append(overlapping)
    return tracks, frames, max_intersections


def _one_frame_reference(
    frame_rays: _CameraFrameRays,
    max_intersections_per_ray: int,
    tracks: CuboidTracks,
    cuboid_dims_padding: torch.Tensor,
    scaled_cuboid_dims: torch.Tensor,
) -> tuple[list[tuple[str, int, list[torch.Tensor | None]]], int]:
    """The frame-by-frame assignment the batched pass has to reproduce, as the frame loop wrote it before batching."""
    result = tracks.ray_intersection(
        frame_rays.origins,
        frame_rays.directions,
        frame_rays.rays_timestamps_us,
        cuboids_dims_padding=cuboid_dims_padding,
        max_intersections_per_ray=max_intersections_per_ray,
        with_intersections_ts=True,
    )
    assert result.intersections_ts is not None
    intersection_ts, intersection_idxs = _flatten_ray_intersections(
        result.intersections_cnt, result.intersections_tracks_idx, result.intersections_ts
    )
    selected_rows = _select_frontmost_intersection_rows(
        intersection_ts, intersection_idxs, n_rays=frame_rays.origins.shape[0]
    )
    if selected_rows.numel() == 0:
        return [], 0
    selected_ray_idxs = intersection_idxs[selected_rows, 0].long()
    selected_track_idxs = intersection_idxs[selected_rows, 1]
    selected_entry_ts = torch.clamp_min(intersection_ts[selected_rows, 0], 0)
    selected_world_origins = frame_rays.origins[selected_ray_idxs]
    selected_world_entries = selected_world_origins + frame_rays.directions[selected_ray_idxs] * (
        selected_entry_ts + 0.01
    ).unsqueeze(-1)
    selected_world_to_local = tracks.interpolate_tracks_poses(
        frame_rays.rays_timestamps_us[selected_ray_idxs], selected_track_idxs
    ).inv()
    selected_local_origins = selected_world_to_local * selected_world_origins
    selected_local_entries = selected_world_to_local * selected_world_entries
    clouds = []
    for track_index_tensor in torch.unique(selected_track_idxs):
        track_index = int(track_index_tensor.item())
        point_mask = selected_track_idxs == track_index
        ray_idxs = selected_ray_idxs[point_mask]
        half_extent = scaled_cuboid_dims[track_index, :3] / 2
        inward_epsilon = torch.minimum(torch.full_like(half_extent, 0.01), half_extent * 0.01)
        inner_half_extent = torch.clamp(half_extent - inward_epsilon, min=1.0e-4)
        local_end = torch.maximum(
            torch.minimum(selected_local_entries[point_mask], inner_half_extent), -inner_half_extent
        )
        track_start = int(tracks.tracks_packinfo[track_index, 0].item())
        track_count = int(tracks.tracks_packinfo[track_index, 1].item())
        track_timestamps_us = tracks.tracks_timestamps_us[track_start : track_start + track_count]
        representative_timestamp_us = frame_rays.rays_timestamps_us[ray_idxs].median()
        track_pose_index = int(torch.argmin(torch.abs(track_timestamps_us - representative_timestamp_us)).item())
        color = frame_rays.color[ray_idxs] if frame_rays.color is not None else None
        clouds.append(
            (
                tracks.tracks_id[track_index],
                track_pose_index,
                [
                    selected_local_origins[point_mask],
                    local_end,
                    color,
                    frame_rays.footprints[ray_idxs] * selected_entry_ts[point_mask],
                ],
            )
        )
    return clouds, int(selected_rows.numel())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
@pytest.mark.parametrize("batch_size", [1, 3, 16])
@pytest.mark.parametrize("return_color", [True, False])
def test_frame_batches_yield_the_same_clouds_as_one_frame_at_a_time(batch_size: int, return_color: bool) -> None:
    """Bit-identical clouds in the same order, though the batch shares one intersection pass and a wider slot count."""
    device = torch.device("cuda")
    tracks, frames, max_intersections = _random_frames_and_tracks(device, return_color)
    scaled_cuboid_dims = tracks.cuboids_dims.to(device)
    cuboid_dims_padding = torch.full_like(scaled_cuboid_dims, 0.3)
    half_extents = scaled_cuboid_dims[:, :3] / 2
    inner_half_extents = torch.clamp(
        half_extents - torch.minimum(torch.full_like(half_extents, 0.01), half_extents * 0.01), min=1.0e-4
    )

    expected, expected_assigned = [], 0
    for frame_rays, frame_max in zip(frames, max_intersections, strict=True):
        clouds, assigned = _one_frame_reference(frame_rays, frame_max, tracks, cuboid_dims_padding, scaled_cuboid_dims)
        expected.extend(clouds)
        expected_assigned += assigned
    totals = _AssignmentTotals()
    actual: list[Any] = []
    for start in range(0, len(frames), batch_size):
        actual.extend(
            _assign_frame_batch(
                frames[start : start + batch_size],
                max(max_intersections[start : start + batch_size]),
                tracks,
                cuboid_dims_padding,
                inner_half_extents,
                totals,
            )
        )

    # Several frames, several tracks per frame, and slot counts that differ inside a batch, or the test proves little.
    assert len(frames) >= 6 and len(expected) > len(frames) and len(set(max_intersections)) > 1
    assert len({track_pose_index for _, track_pose_index, _ in expected}) > 1
    assert [(o.track_id, o.track_pose_index) for o in actual] == [(i, p) for i, p, _ in expected]
    for observation, (_, _, tensors) in zip(actual, expected, strict=True):
        cloud = observation.point_cloud
        for got, want in zip(
            (cloud.xyz_start, cloud.xyz_end, cloud.color, cloud.camera_footprint_scale), tensors, strict=True
        ):
            if want is None:
                assert got is None
            else:
                assert got.dtype == want.dtype and torch.equal(got, want)
    assert totals.assigned_pixels == expected_assigned
    assert totals.track_ids == {track_id for track_id, _, _ in expected}


def test_frontmost_ray_intersection_handles_no_hits() -> None:
    selected = _select_frontmost_intersection_rows(
        torch.empty((0, 2)),
        torch.empty((0, 2), dtype=torch.int32),
        n_rays=0,
    )

    assert selected.shape == (0,)
    assert selected.dtype == torch.long


def test_masked_initializer_rejects_cpu_device() -> None:
    observations = get_masked_camera_track_point_clouds(
        Mock(),
        ["camera_front"],
        Mock(),
        pixel_mask_dir="unused",
        pixel_mask_manifest_path="unused",
        device=torch.device("cpu"),
    )

    with pytest.raises(RuntimeError, match="requires a CUDA device, got cpu"):
        next(observations)


def test_masked_initializer_without_sampled_cameras_does_not_initialize_datasource(tmp_path: Path) -> None:
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    dataset_path = tmp_path / "clip.ncore"
    dataset_path.touch()
    _write_manifest(manifest_path, sampled_frames, source_dataset_path=dataset_path)
    camera_ids = ["camera_front_fisheye", "camera_left_fisheye"]
    datasource = Mock(camera_ids=camera_ids)
    datasource.get_path.return_value = dataset_path
    tracks = Mock()

    observations = list(
        get_masked_camera_track_point_clouds(
            datasource,
            camera_ids,
            tracks,
            pixel_mask_dir=str(mask_root),
            pixel_mask_manifest_path=str(manifest_path),
        )
    )

    assert observations == []
    assert camera_ids == ["camera_front_fisheye", "camera_left_fisheye"]
    assert datasource.camera_ids is camera_ids
    datasource._maybe_init_worker.assert_not_called()
    tracks.to_device.assert_not_called()


@pytest.mark.parametrize(
    "n_frames,n_rays,max_intersections,full",
    [(3, 100, 4, False), (4, 100, 4, True), (1, 2_000, 4, True), (2, 999, 4, False), (2, 500, 8, True)],
    ids=["below both", "frame count", "one big frame", "just under the slot cap", "slot cap from the wider frame"],
)
def test_frame_batch_fills_at_the_frame_count_or_the_ray_slot_cap(
    monkeypatch: pytest.MonkeyPatch, n_frames: int, n_rays: int, max_intersections: int, full: bool
) -> None:
    monkeypatch.setattr(vehicle_light_module, "_FRAME_BATCH_SIZE", 4)
    monkeypatch.setattr(vehicle_light_module, "_FRAME_BATCH_MAX_RAY_SLOTS", 4_000)

    assert _frame_batch_is_full(n_frames, n_rays, max_intersections) is full


def _two_by_two_camera() -> tuple[OpenCVPinholeCameraModelParameters, np.ndarray]:
    """The 2x2 rolling-shutter pinhole camera of the CUDA scenes, with its pixels in mask order."""
    camera_params = OpenCVPinholeCameraModelParameters(
        resolution=np.array([2, 2], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        principal_point=np.array([1, 1], dtype=np.float32),
        focal_length=np.array([10, 10], dtype=np.float32),
        radial_coeffs=np.zeros(6, dtype=np.float32),
        tangential_coeffs=np.zeros(2, dtype=np.float32),
        thin_prism_coeffs=np.zeros(4, dtype=np.float32),
    )
    return camera_params, np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)


def _cuda_scene_fixture(tmp_path: Path, device: torch.device) -> dict:
    """Build a four-pixel single-camera scene for the CUDA initializer tests."""
    mask_root, manifest_path, sampled_frames = _manifest_fixture(tmp_path)
    assert cv2.imwrite(str(mask_root / "camera_front" / "000003.png"), np.full((2, 2), 255, dtype=np.uint8))
    dataset_path = tmp_path / "clip.ncore"
    dataset_path.touch()
    _write_manifest(manifest_path, sampled_frames, source_dataset_path=dataset_path)

    camera_params, all_pixels = _two_by_two_camera()
    camera_sensor = Mock(model_parameters=camera_params)
    camera_sensor.frames_timestamps_us = np.array([[10, 20]] * 4, dtype=np.int64)
    camera_sensor.get_frames_T_sensor_target.return_value = torch.eye(4, device=device).repeat(2, 1, 1)
    colors = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    datasource = Mock(
        simplejpeg_fastdct=False,
        simplejpeg_fastupsample=False,
        camera_unique_ids={"camera_front": Mock(id="front")},
        camera_sensors={"camera_front": camera_sensor},
        camera_models={"camera_front": camera_model_from_parameters(camera_params)},
        cameras_all_pixels={"camera_front": all_pixels},
        cameras_all_footprints={"camera_front": np.full(4, 0.01, dtype=np.float32)},
        camera_frame_ranges={"camera_front": [3]},
    )
    datasource.get_path.return_value = dataset_path
    datasource.decode_image_cpu.return_value = colors
    datasource.world_to_nurec.transform_poses.side_effect = lambda poses: poses

    # The nearest cuboid is inactive. Both active tracks bracket the exposure
    # without having a keyframe inside it; all four rays hit both of them.
    poses = [np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0) for _ in range(3)]
    for track_poses, depth in zip(poses, [2, 5, 10], strict=True):
        track_poses[:, 2, 3] = depth
    tracks = CuboidTracks.Factory.from_numpy(
        tracks_id=["inactive", "front", "behind"],
        tracks_poses=poses,
        tracks_timestamps_us=[np.array(interval, dtype=np.int64) for interval in ([40, 50], [0, 30], [0, 30])],
        tracks_label_class=["car"] * 3,
        tracks_flags=[TrackFlags.NONE] * 3,
        cuboids_dims=[np.full(3, 2, dtype=np.float32)] * 3,
        device=torch.device("cpu"),
    )

    return {
        "datasource": datasource,
        "camera_ids": ["camera_front"],
        "camera_sensor": camera_sensor,
        "tracks": tracks,
        "mask_root": mask_root,
        "manifest_path": manifest_path,
        "colors": colors,
    }


def _initializer(scene: dict, device: torch.device, camera_ids: list[str] | None = None) -> Generator:
    """The masked initializer over a test scene's cameras, or over ``camera_ids`` when given."""
    return get_masked_camera_track_point_clouds(
        scene["datasource"],
        scene["camera_ids"] if camera_ids is None else camera_ids,
        scene["tracks"],
        pixel_mask_dir=str(scene["mask_root"]),
        pixel_mask_manifest_path=str(scene["manifest_path"]),
        cuboid_clamp_distance_m=0,
        device=device,
    )


def _run_cuda_initializer(scene: dict, device: torch.device) -> list:
    return list(_initializer(scene, device))


def _assert_same_clouds(actual: list, expected: list) -> None:
    assert [(o.track_id, o.track_pose_index) for o in actual] == [(o.track_id, o.track_pose_index) for o in expected]
    for got, want in zip(actual, expected, strict=True):
        for name in ("xyz_start", "xyz_end", "color", "camera_footprint_scale"):
            torch.testing.assert_close(getattr(got.point_cloud, name), getattr(want.point_cloud, name), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_masked_initializer_assigns_multiple_pixels_through_cuda(tmp_path: Path) -> None:
    """Exercise track transfer, camera rays, the CUDA binding, and frontmost assignment."""
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)

    observations = _run_cuda_initializer(scene, device)

    assert len(observations) == 1
    observation = observations[0]
    assert observation.track_id == "front"
    points = observation.point_cloud
    assert points.xyz_end.shape == (4, 3)
    assert torch.isfinite(points.xyz_end).all()
    assert (points.xyz_end.abs() <= 0.99).all()
    torch.testing.assert_close(points.xyz_end[:, 2], torch.full((4,), -0.99, device=device))
    torch.testing.assert_close(points.color, torch.as_tensor(scene["colors"].reshape(4, 3), device=device))


def _multi_frame_scene_fixture(tmp_path: Path, device: torch.device) -> dict:
    """Build two cameras with five frames each, varied masks and a varied number of tracks per frame."""
    # Lit pixels of the 2x2 masks, frame 2 of camera_front is empty.
    lit_pixels = {
        "camera_front": [[0, 1, 2, 3], [0, 3], [], [1, 2, 3], [0, 1, 2, 3]],
        "camera_rear": [[2], [0, 1, 2, 3], [0, 1], [3], [0, 2]],
    }
    mask_root = tmp_path / "masks"
    sampled_frames = []
    for camera_id, frames in lit_pixels.items():
        (mask_root / camera_id).mkdir(parents=True)
        for index, pixels in enumerate(frames):
            image = np.zeros(4, dtype=np.uint8)
            image[pixels] = 255
            assert cv2.imwrite(str(mask_root / camera_id / f"{index:06d}.png"), image.reshape(2, 2))
            sampled_frames.append(
                {"camera_id": camera_id, "source_frame_index": index, "source_frame_file": f"{index:06d}.jpg"}
            )
    dataset_path = tmp_path / "clip.ncore"
    dataset_path.touch()
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(manifest_path, sampled_frames, source_dataset_path=dataset_path)

    camera_params, all_pixels = _two_by_two_camera()
    rng = np.random.default_rng(0)
    colors = {
        (camera_id, index): rng.integers(0, 256, (2, 2, 3), dtype=np.uint8)
        for camera_id in lit_pixels
        for index in range(5)
    }
    camera_sensors = {}
    for camera_id in lit_pixels:
        camera_sensor = Mock(model_parameters=camera_params)
        # Frame i is exposed from 100 * i + 10 to 100 * i + 20.
        camera_sensor.frames_timestamps_us = np.array([[100 * i + 10, 100 * i + 20] for i in range(5)], dtype=np.int64)
        sensor_pose = torch.eye(4, device=device)
        # camera_rear sits 0.25 m to the side, so frames from the wrong camera change the points.
        sensor_pose[0, 3] = 0.25 if camera_id == "camera_rear" else 0.0
        camera_sensor.get_frames_T_sensor_target.return_value = sensor_pose.repeat(2, 1, 1)
        camera_sensor.get_frame_handle.side_effect = partial(lambda camera_id, index: (camera_id, index), camera_id)
        camera_sensors[camera_id] = camera_sensor
    datasource = Mock(
        simplejpeg_fastdct=False,
        simplejpeg_fastupsample=False,
        camera_unique_ids={"camera_front": Mock(id="front"), "camera_rear": Mock(id="rear")},
        camera_sensors=camera_sensors,
        camera_models={camera_id: camera_model_from_parameters(camera_params) for camera_id in lit_pixels},
        cameras_all_pixels={camera_id: all_pixels for camera_id in lit_pixels},
        cameras_all_footprints={
            "camera_front": np.full(4, 0.01, dtype=np.float32),
            "camera_rear": np.full(4, 0.02, dtype=np.float32),
        },
        camera_frame_ranges={camera_id: list(range(5)) for camera_id in lit_pixels},
    )
    datasource.get_path.return_value = dataset_path
    datasource.decode_image_cpu.side_effect = lambda handle: colors[handle]
    datasource.world_to_nurec.transform_poses.side_effect = lambda poses: poses

    # Frame 0 reaches near and far, frame 1 also mid, frame 2 near and far, frame 3 only far, frame 4 none.
    poses = [np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0) for _ in range(3)]
    for track_poses, depth in zip(poses, [2, 3, 6], strict=True):
        track_poses[:, 2, 3] = depth
    tracks = CuboidTracks.Factory.from_numpy(
        tracks_id=["mid", "near", "far"],
        tracks_poses=poses,
        tracks_timestamps_us=[np.array(interval, dtype=np.int64) for interval in ([90, 130], [0, 250], [0, 350])],
        tracks_label_class=["car"] * 3,
        tracks_flags=[TrackFlags.NONE] * 3,
        cuboids_dims=[np.full(3, 2, dtype=np.float32)] * 3,
        device=torch.device("cpu"),
    )
    return {
        "datasource": datasource,
        "camera_ids": list(lit_pixels),
        "tracks": tracks,
        "mask_root": mask_root,
        "manifest_path": manifest_path,
        "colors": colors,
        "lit_pixels": lit_pixels,
    }


# The frames of the multi-frame scene that reach a track, in the order their clouds come out, one cloud each.
_MULTI_FRAME_CLOUD_FRAMES = [
    ("camera_front", 0),
    ("camera_front", 1),
    ("camera_front", 3),
    ("camera_rear", 0),
    ("camera_rear", 1),
    ("camera_rear", 2),
    ("camera_rear", 3),
]


def _assert_colors_follow_their_frames(clouds: list, scene: dict) -> None:
    """Every cloud carries the colors of its own frame's lit pixels, in pixel order."""
    assert len(clouds) == len(_MULTI_FRAME_CLOUD_FRAMES)
    for cloud, (camera_id, index) in zip(clouds, _MULTI_FRAME_CLOUD_FRAMES, strict=True):
        frame_colors = scene["colors"][(camera_id, index)].reshape(-1, 3)[scene["lit_pixels"][camera_id][index]]
        expected = torch.as_tensor(frame_colors, device=cloud.point_cloud.color.device)
        torch.testing.assert_close(cloud.point_cloud.color, expected, rtol=0, atol=0)


def _record_frame_batches(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Record every batch as (frames, ray slots of its dense intersection output)."""
    batches: list[tuple[int, int]] = []
    assign_frame_batch = vehicle_light_module._assign_frame_batch

    def recording_assign(batch: list[_CameraFrameRays], max_intersections_per_ray: int, *args: Any) -> Iterator:
        n_rays = sum(frame_rays.origins.shape[0] for frame_rays in batch)
        batches.append((len(batch), n_rays * max_intersections_per_ray))
        return assign_frame_batch(batch, max_intersections_per_ray, *args)

    monkeypatch.setattr(vehicle_light_module, "_assign_frame_batch", recording_assign)
    return batches


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
@pytest.mark.parametrize(
    ("batch_size", "max_ray_slots", "workers", "batches"),
    [
        # Full by frame count, each batch starts again from its own widest frame.
        (2, 1 << 24, 2, [(2, 18), (2, 8), (2, 18), (1, 1)]),
        (3, 1 << 24, 0, [(3, 27), (3, 21), (1, 1)]),
        (16, 1 << 24, 3, [(7, 51)]),
        # Front frame 3 would take the batch to 9 rays at 3 slots each, past the cap, so it starts a new batch.
        (16, 20, 2, [(2, 18), (2, 8), (2, 18), (1, 1)]),
        # Frames over the cap run alone, from an empty batch and right after a flush.
        (16, 7, 2, [(1, 8), (1, 6), (1, 3), (1, 2), (1, 12), (2, 6)]),
    ],
    ids=["pairs", "threes inline", "one batch across cameras", "slot cap flushes", "lone frames over the cap"],
)
def test_masked_initializer_is_bit_identical_across_batching_and_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    max_ray_slots: int,
    workers: int,
    batches: list[tuple[int, int]],
) -> None:
    """Both cameras in one run, batched inline or on workers, match running one camera at a time frame by frame."""
    device = torch.device("cuda")
    scene = _multi_frame_scene_fixture(tmp_path, device)
    monkeypatch.setattr(vehicle_light_module, "_FRAME_BATCH_SIZE", 1)
    monkeypatch.setattr(vehicle_light_module, "_frame_load_workers", lambda: 0)
    expected = [*_initializer(scene, device, ["camera_front"]), *_initializer(scene, device, ["camera_rear"])]
    inline = list(_initializer(scene, device))
    monkeypatch.setattr(vehicle_light_module, "_FRAME_BATCH_SIZE", batch_size)
    monkeypatch.setattr(vehicle_light_module, "_FRAME_BATCH_MAX_RAY_SLOTS", max_ray_slots)
    monkeypatch.setattr(vehicle_light_module, "_frame_load_workers", lambda: workers)
    recorded = _record_frame_batches(monkeypatch)

    actual = list(_initializer(scene, device))

    # The mid groups' lower median, 110 us, is equally far from mid's two poses, so the first one wins.
    assert [(o.track_id, o.track_pose_index) for o in expected] == [
        ("near", 0),
        ("mid", 0),
        ("far", 1),
        ("near", 0),
        ("mid", 0),
        ("near", 1),
        ("far", 1),
    ]
    _assert_colors_follow_their_frames(expected, scene)
    _assert_same_clouds(inline, expected)
    _assert_same_clouds(actual, expected)
    assert recorded == batches


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_initializer_outliving_its_cache_scope_matches_an_uncached_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cuda")
    scene = _multi_frame_scene_fixture(tmp_path, device)
    monkeypatch.setattr(vehicle_light_module, "_FRAME_BATCH_SIZE", 1)
    expected = list(_initializer(scene, device))

    with shared_vehicle_light_frame_cache():
        list(_initializer(scene, device))
        cache = vehicle_light_module._active_frame_cache.get()
        assert cache is not None and len(cache.pixel_idxs) == 10
        observations = _initializer(scene, device)
        # The plan sees every frame cached, the frames after this one run once the scope has emptied the cache.
        first = next(observations)
    actual = [first, *observations]

    _assert_same_clouds(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_cached_masks_without_cached_rays_match_an_uncached_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Masks cached by a layer whose tracks reach no frame still give every frame its own colors."""
    device = torch.device("cuda")
    scene = _multi_frame_scene_fixture(tmp_path, device)
    decode = scene["datasource"].decode_image_cpu
    expected = list(_initializer(scene, device))
    planned = _record_planned_frames(monkeypatch)

    with shared_vehicle_light_frame_cache():
        decodes = decode.call_count
        assert list(_initializer({**scene, "tracks": _idle_track_set()}, device)) == []
        idle_plans = [(frame.load_mask, frame.decode_rgb) for frame in planned]
        idle_decodes = decode.call_count - decodes
        cache = vehicle_light_module._active_frame_cache.get()
        assert cache is not None and len(cache.pixel_idxs) == 10 and not cache.frame_rays
        mask_hits = cache.mask_hits
        planned.clear()
        decodes = decode.call_count
        actual = list(_initializer(scene, device))
        assert cache.mask_hits - mask_hits == 10

    # The idle layer reads every mask and decodes nothing.
    assert idle_plans == [(True, False)] * 10
    assert idle_decodes == 0
    # Frames that reach the ray stage read their mask again on a worker, so the colors are gathered on the host.
    # The others are front frame 2 (empty mask) and frame 4 of both cameras (no track), which need no load at all.
    # Workers record their frames in any order, so the plans are compared by frame.
    reach, skip = (True, True), (False, False)
    assert len(planned) == 10
    assert {(f.frame_key.camera_id, f.frame_key.camera_frame_index): (f.load_mask, f.decode_rgb) for f in planned} == {
        **{("camera_front", index): plan for index, plan in enumerate([reach, reach, skip, reach, skip])},
        **{("camera_rear", index): plan for index, plan in enumerate([reach, reach, reach, reach, skip])},
    }
    assert decode.call_count - decodes == 7
    _assert_colors_follow_their_frames(actual, scene)
    _assert_same_clouds(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
@pytest.mark.parametrize("layout", ["per_camera", "flat"])
def test_masked_initializer_ignores_unsampled_cameras_without_changing_points(tmp_path: Path, layout: str) -> None:
    """Both supported mask layouts preserve covered-camera points and the RGB camera list."""
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)
    if layout == "flat":
        camera_root = scene["mask_root"] / "camera_front"
        (camera_root / "000003.png").rename(scene["mask_root"] / "000003.png")
        camera_root.rmdir()
    expected = _run_cuda_initializer(scene, device)
    camera_ids = ["camera_front_fisheye", "camera_front", "camera_left_fisheye"]
    # Only camera_front has sensor metadata in this fixture. Accessing an unsampled camera would fail.
    scene["datasource"].camera_ids = camera_ids

    actual = list(_initializer(scene, device, camera_ids))

    assert camera_ids == ["camera_front_fisheye", "camera_front", "camera_left_fisheye"]
    assert scene["datasource"].camera_ids is camera_ids
    assert [o.track_id for o in expected] == ["front"]
    _assert_same_clouds(actual, expected)


def _alternate_track_set() -> CuboidTracks:
    """The same cuboids with only the far one active, so a different track wins."""
    poses = [np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0) for _ in range(3)]
    for track_poses, depth in zip(poses, [2, 5, 10], strict=True):
        track_poses[:, 2, 3] = depth
    return CuboidTracks.Factory.from_numpy(
        tracks_id=["inactive", "front", "behind"],
        tracks_poses=poses,
        tracks_timestamps_us=[np.array(interval, dtype=np.int64) for interval in ([40, 50], [40, 50], [0, 30])],
        tracks_label_class=["car"] * 3,
        tracks_flags=[TrackFlags.NONE] * 3,
        cuboids_dims=[np.full(3, 2, dtype=np.float32)] * 3,
        device=torch.device("cpu"),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_shared_cache_keeps_two_track_sets_independent(tmp_path: Path) -> None:
    """The two vehicle-light layers differ only in their tracks, so no entry may carry them."""
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)
    other_scene = {**scene, "tracks": _alternate_track_set()}
    datasource = scene["datasource"]

    uncached = _run_cuda_initializer(other_scene, device)

    with shared_vehicle_light_frame_cache():
        first = _run_cuda_initializer(scene, device)
        decodes_after_first = datasource.decode_image_cpu.call_count
        cached = _run_cuda_initializer(other_scene, device)

    # Without this the test would also pass if nothing were ever cached.
    assert datasource.decode_image_cpu.call_count == decodes_after_first
    assert [o.track_id for o in first] == ["front"]
    assert [o.track_id for o in uncached] == ["behind"]
    _assert_same_clouds(cached, uncached)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_shared_cache_keeps_two_datasources_independent(tmp_path: Path) -> None:
    """Datasources that share masks but not camera poses must not share rays."""
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)
    shifted = {
        **_cuda_scene_fixture(tmp_path / "shifted", device),
        "mask_root": scene["mask_root"],
        "manifest_path": scene["manifest_path"],
    }
    shifted_poses = torch.eye(4, device=device).repeat(2, 1, 1)
    shifted_poses[:, 0, 3] = 0.25
    shifted["camera_sensor"].get_frames_T_sensor_target.return_value = shifted_poses

    uncached = _run_cuda_initializer(shifted, device)

    with shared_vehicle_light_frame_cache():
        first = _run_cuda_initializer(scene, device)
        cached = _run_cuda_initializer(shifted, device)
        held = vehicle_light_module._active_frame_cache.get()
        assert held is not None
        held_datasources = set(held.datasources.values())

    # Without this the test would also pass if both datasources produced the same rays.
    assert not torch.equal(first[0].point_cloud.xyz_start, uncached[0].point_cloud.xyz_start)
    assert len(uncached) == 1
    _assert_same_clouds(cached, uncached)
    assert held_datasources == {scene["datasource"], shifted["datasource"]}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_shared_frame_cache_reuses_frame_work_without_changing_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second layer finds the frame cached, so its workers get no host work and nothing is decoded again."""
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)
    datasource = scene["datasource"]
    planned = _record_planned_frames(monkeypatch)

    with shared_vehicle_light_frame_cache():
        first = _run_cuda_initializer(scene, device)
        first_layer = [(frame.load_mask, frame.decode_rgb) for frame in planned]
        decodes_after_first = datasource.decode_image_cpu.call_count
        planned.clear()
        second = _run_cuda_initializer(scene, device)

    assert first_layer == [(True, True)]
    assert [(frame.load_mask, frame.decode_rgb) for frame in planned] == [(False, False)]
    assert decodes_after_first == datasource.decode_image_cpu.call_count == 1
    assert len(first) == 1
    _assert_same_clouds(second, first)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_frame_work_repeats_without_a_cache_scope(tmp_path: Path) -> None:
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)

    _run_cuda_initializer(scene, device)
    _run_cuda_initializer(scene, device)

    assert scene["datasource"].decode_image_cpu.call_count == 2


def _idle_track_set() -> CuboidTracks:
    """The fixture's cuboids, none active during the frame, so the frame stops before the ray stage."""
    poses = [np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0) for _ in range(3)]
    return CuboidTracks.Factory.from_numpy(
        tracks_id=["inactive", "front", "behind"],
        tracks_poses=poses,
        tracks_timestamps_us=[np.array([40, 50], dtype=np.int64)] * 3,
        tracks_label_class=["car"] * 3,
        tracks_flags=[TrackFlags.NONE] * 3,
        cuboids_dims=[np.full(3, 2, dtype=np.float32)] * 3,
        device=torch.device("cpu"),
    )


def _record_planned_frames(monkeypatch: pytest.MonkeyPatch) -> list[_PlannedFrame]:
    planned: list[_PlannedFrame] = []
    load_frame = vehicle_light_module._load_frame

    def recording_load(datasource: Any, frame: _PlannedFrame) -> Any:
        planned.append(frame)
        return load_frame(datasource, frame)

    monkeypatch.setattr(vehicle_light_module, "_load_frame", recording_load)
    return planned


def _frame_worker_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name.startswith("vl-frame")]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
def test_closing_the_initializer_early_stops_its_frame_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)
    prefetches: list[_OrderedPrefetch] = []
    existing_threads = set(_frame_worker_threads())
    monkeypatch.setattr(vehicle_light_module, "_frame_load_workers", lambda: 2)
    # A full batch yields inside the frame loop, while the pool is still open.
    monkeypatch.setattr(vehicle_light_module, "_FRAME_BATCH_SIZE", 1)

    class HeldPrefetch(_OrderedPrefetch):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # Holding it keeps garbage collection from stopping the workers in place of close().
            prefetches.append(self)

    monkeypatch.setattr(vehicle_light_module, "_OrderedPrefetch", HeldPrefetch)
    observations = _initializer(scene, device)

    next(observations)
    # Without this the test would also pass if no worker had started.
    assert set(_frame_worker_threads()) - existing_threads
    observations.close()

    assert set(_frame_worker_threads()) - existing_threads == set()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA intersection binding")
@pytest.mark.parametrize("lit_pixels", [[0, 1, 3], []], ids=["three pixels", "empty"])
def test_rle_masks_yield_the_same_point_clouds_as_png_masks(
    tmp_path: Path,
    lit_pixels: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    device = torch.device("cuda")
    scene = _cuda_scene_fixture(tmp_path, device)
    image = np.zeros(4, dtype=np.uint8)
    # Pixel 2 holds another class, which neither format may load as a vehicle light.
    image[2] = 3
    image[lit_pixels] = 255
    assert cv2.imwrite(str(scene["mask_root"] / "camera_front" / "000003.png"), image.reshape(2, 2))

    def own_logs() -> list[str]:
        # caplog sits on the root logger, so drop records from other libraries.
        return [record.getMessage() for record in caplog.records if record.name == vehicle_light_module.__name__]

    with caplog.at_level(logging.INFO, logger=vehicle_light_module.__name__):
        from_png = _run_cuda_initializer(scene, device)
        png_logs = own_logs()
        caplog.clear()
        assert convert_pixel_masks_to_rle(scene["mask_root"], scene["manifest_path"]) == 1
        from_rle = _run_cuda_initializer(scene, device)
        rle_logs = own_logs()

    # The summary line carries total_mask_pixels, so equal logs mean equal pixel totals and empty-mask skips.
    assert rle_logs == png_logs
    assert any(f"/{len(lit_pixels)} SAM3" in message for message in png_logs) == bool(lit_pixels)
    assert len(from_png) == (1 if lit_pixels else 0)
    _assert_same_clouds(from_rle, from_png)


def test_cache_scope_is_released_when_the_body_raises() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with shared_vehicle_light_frame_cache(byte_budget=1024):
            assert vehicle_light_module._active_frame_cache.get() is not None
            raise RuntimeError("boom")

    assert vehicle_light_module._active_frame_cache.get() is None


def test_nested_cache_scope_leaves_the_outer_cache_in_place() -> None:
    with shared_vehicle_light_frame_cache(byte_budget=1024):
        outer = vehicle_light_module._active_frame_cache.get()
        with shared_vehicle_light_frame_cache(byte_budget=1):
            assert vehicle_light_module._active_frame_cache.get() is outer
        assert vehicle_light_module._active_frame_cache.get() is outer

    assert vehicle_light_module._active_frame_cache.get() is None


def test_cache_scope_empties_entries_so_a_live_generator_cannot_hold_them() -> None:
    held: _CameraFrameCache | None = None
    with shared_vehicle_light_frame_cache(byte_budget=1024):
        held = vehicle_light_module._active_frame_cache.get()
        assert held is not None
        held.put_pixel_idxs(_FrameKey(0, "camera_front", 3, "mask.png", "cpu"), torch.arange(4))
        assert held.cached_bytes > 0

    assert held.pixel_idxs == {}
    assert held.cached_bytes == 0
    held.put_pixel_idxs(_FrameKey(0, "camera_front", 4, "mask.png", "cpu"), torch.arange(4))
    assert held.pixel_idxs == {}
    assert held.cached_bytes == 0


def test_cache_scope_without_cuda_defaults_to_a_zero_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with shared_vehicle_light_frame_cache():
        cache = vehicle_light_module._active_frame_cache.get()
        assert cache is not None
        cache.put_pixel_idxs(_FrameKey(0, "camera_front", 3, "mask.png", "cpu"), torch.arange(4))
        assert cache.byte_budget == 0
        assert cache.cached_bytes == 0


def test_cache_budget_is_measured_when_the_cache_is_first_used(monkeypatch: pytest.MonkeyPatch) -> None:
    free_bytes = [10_000]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free_bytes[0], 20_000))
    with shared_vehicle_light_frame_cache():
        cache = vehicle_light_module._active_frame_cache.get()
        assert cache is not None
        # Earlier layers take most of the device before the vehicle-light layers start caching.
        free_bytes[0] = 400
        cache.put_pixel_idxs(_FrameKey(0, "camera_front", 3, "mask.png", "cpu"), torch.arange(4))
        assert cache.byte_budget == 40


def test_zero_budget_cache_refuses_every_entry() -> None:
    cache = _CameraFrameCache(byte_budget=0)
    key = _FrameKey(0, "camera_front", 3, "mask.png", "cpu")

    cache.put_pixel_idxs(key, torch.arange(4))
    cache.put_pixel_idxs(key, torch.empty(0, dtype=torch.long))

    assert cache.get_pixel_idxs(key) is None
    assert cache.cached_bytes == 0
    assert cache.over_budget == 2


def test_over_budget_entries_do_not_block_smaller_later_ones() -> None:
    cache = _CameraFrameCache(byte_budget=64)
    small = _FrameKey(0, "camera_front", 1, "a.png", "cpu")
    large = _FrameKey(0, "camera_front", 2, "b.png", "cpu")
    later = _FrameKey(0, "camera_front", 3, "c.png", "cpu")

    cache.put_pixel_idxs(small, torch.arange(4))
    cache.put_pixel_idxs(large, torch.arange(64))
    cache.put_pixel_idxs(later, torch.arange(2))

    assert cache.get_pixel_idxs(small) is not None
    assert cache.get_pixel_idxs(large) is None
    assert cache.get_pixel_idxs(later) is not None
    assert cache.over_budget == 1


def test_frame_cache_separates_class_labels():
    cache = _CameraFrameCache(byte_budget=64)
    key = _FrameKey(0, "camera", 0, "labels.png", "cpu")
    cache.put_pixel_idxs(key, torch.tensor([1]))
    assert cache.get_pixel_idxs(key).tolist() == [1]
    assert cache.get_pixel_idxs(key._replace(label_id=2)) is None


def _counted_requests(count: int, pulled: list[int]) -> Iterator[int]:
    for request in range(count):
        pulled.append(request)
        yield request


@pytest.mark.parametrize("workers", [0, 3])
def test_ordered_prefetch_keeps_request_order_and_bounds_lookahead(workers: int) -> None:
    pulled: list[int] = []

    def load(request: int) -> int:
        # Later requests finish first, so completion order differs from request order.
        time.sleep(0.001 * (10 - request))
        return request * 10

    results: list[int] = []
    with _OrderedPrefetch(_counted_requests(10, pulled), load, workers=workers, lookahead=4) as prefetch:
        for result in prefetch:
            # At most the current request plus the lookahead have been taken from the plan.
            assert len(pulled) <= len(results) + 1 + 4
            results.append(result)

    assert results == [request * 10 for request in range(10)]


@pytest.mark.parametrize("workers", [0, 2])
def test_ordered_prefetch_raises_a_failed_load_at_its_position(workers: int) -> None:
    def load(request: int) -> int:
        if request == 3:
            raise ValueError("bad frame 3")
        return request

    results: list[int] = []
    with _OrderedPrefetch(range(6), load, workers=workers, lookahead=4) as prefetch:
        with pytest.raises(ValueError, match="bad frame 3"):
            for result in prefetch:
                results.append(result)

    assert results == [0, 1, 2]


def test_ordered_prefetch_close_cancels_queued_loads_and_joins_its_workers() -> None:
    pulled: list[int] = []
    loaded: list[int] = []
    release = threading.Event()
    existing_threads = set(_frame_worker_threads())

    def load(request: int) -> int:
        if request > 0:
            release.wait(timeout=10)
        loaded.append(request)
        return request

    prefetch = _OrderedPrefetch(_counted_requests(100, pulled), load, workers=2, lookahead=8)
    assert next(iter(prefetch)) == 0
    queued = list(prefetch._pending)
    # The two workers are blocked on later frames, close() has to let them finish and drop the rest.
    closer = threading.Thread(target=prefetch.close)
    closer.start()
    # Release the workers only once close() has cancelled the loads still in the queue.
    deadline = time.monotonic() + 10
    while sum(future.cancelled() for future in queued) < len(queued) - 2 and time.monotonic() < deadline:
        time.sleep(0.001)
    release.set()
    closer.join(timeout=10)

    assert not closer.is_alive()
    assert len(pulled) == 9
    assert len(loaded) <= 3
    assert set(_frame_worker_threads()) - existing_threads == set()


@pytest.mark.parametrize("mask_format", ["png", "rle"])
@pytest.mark.parametrize("lit_pixels", [[1, 3], []], ids=["two pixels", "empty"])
def test_frame_load_gathers_colors_and_skips_the_decode_for_empty_masks(
    tmp_path: Path, mask_format: str, lit_pixels: list[int]
) -> None:
    image = np.zeros(4, dtype=np.uint8)
    image[lit_pixels] = 255
    png_path, rle_path = _write_png_and_rle(tmp_path, image.reshape(2, 2))
    rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    datasource = Mock(simplejpeg_fastdct=False, simplejpeg_fastupsample=False)
    datasource.camera_sensors = {"camera_front": Mock()}
    datasource.decode_image_cpu.return_value = rgb
    frame = _PlannedFrame(
        frame_key=_FrameKey(0, "camera_front", 0, "mask", "cuda:0"),
        mask_path=png_path if mask_format == "png" else rle_path,
        frame_width=2,
        frame_height=2,
        timestamp_start_us=10,
        timestamp_end_us=20,
        max_intersections_per_ray=1,
        load_mask=True,
        decode_rgb=True,
    )

    frame_load = _load_frame(datasource, frame)

    assert frame_load.pixel_idxs is not None
    assert frame_load.pixel_idxs.tolist() == lit_pixels
    if lit_pixels:
        assert frame_load.colors is not None
        np.testing.assert_array_equal(frame_load.colors, rgb.reshape(-1, 3)[lit_pixels])
    else:
        assert frame_load.colors is None
        datasource.decode_image_cpu.assert_not_called()


def test_frame_load_names_the_frame_when_it_fails(tmp_path: Path) -> None:
    datasource = Mock(simplejpeg_fastdct=False, simplejpeg_fastupsample=False)
    frame = _PlannedFrame(
        frame_key=_FrameKey(0, "camera_front", 7, "missing.png", "cuda:0"),
        mask_path=tmp_path / "missing.png",
        frame_width=2,
        frame_height=2,
        timestamp_start_us=10,
        timestamp_end_us=20,
        max_intersections_per_ray=1,
        load_mask=True,
        decode_rgb=True,
    )

    with pytest.raises(FileNotFoundError) as inline:
        _load_frame(datasource, frame)
    with _OrderedPrefetch([frame], partial(_load_frame, datasource), workers=2, lookahead=2) as loads:
        with pytest.raises(FileNotFoundError) as threaded:
            list(loads)

    # The note survives the hop from the worker thread to the consumer.
    for error in (inline.value, threaded.value):
        notes = " ".join(getattr(error, "__notes__", []))
        assert "frame 7 of camera camera_front" in notes
        assert "missing.png" in notes


@pytest.mark.parametrize(
    ("env", "affinity", "quota", "workers"),
    [
        ({}, 48, None, 6),
        ({}, 8, None, 6),
        ({}, 4, None, 3),
        ({}, 2, None, 1),
        ({}, 1, None, 0),
        ({}, 48, 8.0, 6),
        ({}, 48, 2.5, 1),
        ({}, 48, 0.5, 0),
        ({"WORLD_SIZE": "4"}, 48, None, 6),
        ({"WORLD_SIZE": "4"}, 16, None, 3),
        ({"WORLD_SIZE": "4"}, 48, 8.0, 1),
        ({"WORLD_SIZE": "8"}, 8, None, 0),
        ({"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "2"}, 48, 8.0, 3),
        ({"WORLD_SIZE": "1"}, 48, 8.0, 6),
        ({"WORLD_SIZE": "not a number"}, 48, 8.0, 6),
    ],
    ids=[
        "48 cpus",
        "8 cpus",
        "4 cpus",
        "2 cpus",
        "1 cpu",
        "quota 8",
        "fractional quota",
        "quota under one cpu",
        "4 ranks, many cpus",
        "4 ranks, few cpus",
        "4 ranks, quota",
        "fewer cpus than ranks",
        "local count wins",
        "one rank",
        "bad value",
    ],
)
def test_frame_load_workers_take_this_ranks_share_of_the_cpus(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], affinity: int, quota: float | None, workers: int
) -> None:
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(vehicle_light_module.os, "sched_getaffinity", lambda pid: set(range(affinity)))
    monkeypatch.setattr(vehicle_light_module, "_cgroup_cpu_quota", lambda: quota)

    assert _frame_load_workers() == workers


@pytest.mark.parametrize(
    ("group", "cpu_max", "quota"),
    [
        ("/", "max 100000", None),
        ("/", "800000 100000", 8.0),
        ("/kubepods/pod1/c1", "250000 100000", 2.5),
        ("/", None, None),
    ],
    ids=["unlimited", "eight", "nested group", "no cpu.max"],
)
def test_cgroup_cpu_quota_reads_the_process_group(
    tmp_path: Path, group: str, cpu_max: str | None, quota: float | None
) -> None:
    proc_cgroup = tmp_path / "cgroup"
    proc_cgroup.write_text(f"0::{group}\n")
    group_dir = tmp_path / "fs" / group.lstrip("/")
    group_dir.mkdir(parents=True, exist_ok=True)
    if cpu_max is not None:
        (group_dir / "cpu.max").write_text(f"{cpu_max}\n")

    assert _cgroup_cpu_quota(proc_cgroup, tmp_path / "fs") == quota


def test_cgroup_cpu_quota_takes_the_tightest_quota_up_the_hierarchy(tmp_path: Path) -> None:
    proc_cgroup = tmp_path / "cgroup"
    proc_cgroup.write_text("0::/system.slice/job.scope\n")
    leaf = tmp_path / "fs" / "system.slice" / "job.scope"
    leaf.mkdir(parents=True)
    (leaf / "cpu.max").write_text("max 100000\n")
    (leaf.parent / "cpu.max").write_text("200000 100000\n")
    (tmp_path / "fs" / "cpu.max").write_text("800000 100000\n")

    assert _cgroup_cpu_quota(proc_cgroup, tmp_path / "fs") == 2.0
