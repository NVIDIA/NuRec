# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from nurec.utils.body_data import BodyTrack
from nurec.utils.ncore_utils import (
    BODY_BASE_GROUP,
    INSTANCE_SEG_BASE_GROUP,
    OBJECT_INSTANCE_SEG_BASE_GROUP,
    AuxDataWriter,
    AuxShardDataLoader,
)


def _body_track(frames=(4, 5), segments=(0, 0)):
    count = len(frames)
    return BodyTrack(
        track_id="original/原始..actor",
        camera_id="front",
        timestamps_us=612079777000 + np.array(frames, dtype=np.int64) * 33333,
        frame_indices=np.array(frames, dtype=np.int64),
        segment_ids=np.array(segments, dtype=np.int64),
        joint_names=("Hips",),
        joint_parents=np.array([-1]),
        joints_world=np.zeros((count, 1, 3)),
        joints_camera=np.ones((count, 1, 3)),
        joint_rotations_world=np.broadcast_to(np.eye(3), (count, 1, 3, 3)).copy(),
        vertices_world=np.broadcast_to(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), (count, 3, 3)).copy(),
        faces=np.array([[0, 1, 2]]),
        detector_scores=np.ones((count, 1)),
        projection_valid=np.ones((count, 1), dtype=bool),
        crop_valid=np.zeros((count, 1), dtype=bool),
    )


@pytest.mark.parametrize("store_type", ["directory", "itar"])
def test_body_track_round_trip(tmp_path, store_type):
    track = _body_track(frames=(4, 5, 7, 8), segments=(0, 0, 1, 1))
    origin = np.array([1e7, -4e6, 5e6]) + track.frame_indices[:, None] * np.array([0.1, 0.2, 0.3])
    track.joints_world[:] += origin[:, None, :]
    track.vertices_world[:] += origin[:, None, :] + 0.123456789
    track.detector_scores[0, 0] = np.nan
    writer = AuxDataWriter(tmp_path, "scene", "scene", 0, 1, store_type)
    writer.store_body_track(track)
    stored = next(writer.get_base_group(BODY_BASE_GROUP).groups())[1]
    assert stored.array("origin_world").dtype == np.float64
    assert stored.array("vertices_offsets").dtype == stored.array("joints_offsets").dtype == np.float32
    writer.store_body_meta("gemx", "weights.pt")
    writer.finalize()

    loader = AuxShardDataLoader("scene", [tmp_path / "scene.zarr.itar"])
    assert loader.has_body()
    loaded = loader.get_body_tracks()[track.track_id]
    assert loaded.camera_id == track.camera_id
    assert loaded.joint_names == track.joint_names
    for name in BodyTrack.STATIC_ARRAYS:
        np.testing.assert_array_equal(getattr(loaded, name), getattr(track, name))
    for name in BodyTrack.FRAME_ARRAYS:
        expected = getattr(track, name)
        if name in ("vertices_world", "joints_world"):
            np.testing.assert_allclose(getattr(loaded, name), expected, rtol=0, atol=1e-6)
        else:
            np.testing.assert_array_equal(getattr(loaded, name), expected)
    metadata = loader.base_groups[BODY_BASE_GROUP][0].attrs
    assert metadata["model"] == "gemx"
    assert metadata["checkpoint"] == "weights.pt"
    assert "encoder_backend" not in metadata  # Archives written before backend reporting.


def test_incomplete_body_collection_is_rejected(tmp_path):
    writer = AuxDataWriter(tmp_path, "scene", "scene", 0, 1, "directory")
    writer.store_body_track(_body_track())
    writer.finalize()
    with pytest.raises(ValueError, match="Incomplete body collection"):
        AuxShardDataLoader("scene", [tmp_path / "scene.zarr"]).get_body_tracks()


@pytest.mark.parametrize("store_type", ["directory", "itar"])
def test_body_assembly_preserves_independent_input_boundaries(tmp_path, store_type):
    parts = [_body_track(frames=(0, 1, 3), segments=(0, 0, 1)), _body_track(frames=(0, 1, 3), segments=(0, 0, 1))]
    parts[1].timestamps_us[:] += 1_000_000
    paths = [tmp_path / str(index) / "scene.zarr.itar" for index in range(2)]
    for shard_id, (path, track) in enumerate(zip(paths, parts, strict=True)):
        writer = AuxDataWriter(path.parent, "scene", "scene", shard_id, 2, store_type)
        writer.store_body_track(track)
        writer.store_body_meta("gemx", "weights.pt")
        writer.finalize()

    loaded = AuxShardDataLoader("scene", paths[::-1]).get_body_tracks()[parts[0].track_id]
    np.testing.assert_array_equal(loaded.frame_indices, [0, 1, 3, 4, 5, 7])
    np.testing.assert_array_equal(loaded.segment_ids, [0, 0, 1, 2, 2, 3])
    for name in BodyTrack.FRAME_ARRAYS:
        if name not in ("frame_indices", "segment_ids"):
            np.testing.assert_array_equal(
                getattr(loaded, name), np.concatenate([getattr(part, name) for part in parts])
            )
    # Assembly never changes the saved input-local numbering or single-input reads.
    for path, expected in zip(paths, parts, strict=True):
        single = AuxShardDataLoader("scene", [path]).get_body_tracks()[expected.track_id]
        for name in BodyTrack.FRAME_ARRAYS:
            np.testing.assert_array_equal(getattr(single, name), getattr(expected, name))


@pytest.mark.parametrize("store_type", ["directory", "itar"])
def test_instance_stores_remain_separate_in_one_writer(tmp_path, store_type):
    """Both native stores remain readable after writing through the same writer."""
    writer = AuxDataWriter(tmp_path, "scene", "scene", 0, 1, store_type)
    for object_instances in (False, True):
        masks = np.array([[[object_instances, not object_instances]]], dtype=bool)
        prefix = "object_instance" if object_instances else "instance"
        getattr(writer, f"store_{prefix}_segmentation")(
            "cam", 20, np.packbits(masks), np.ones(1), np.zeros(1, dtype=np.int32)
        )
        getattr(writer, f"store_{prefix}_meta")("cam", [2, 1], "test", "test", "", ["object"], [[255, 128, 0]])
        group = OBJECT_INSTANCE_SEG_BASE_GROUP if object_instances else INSTANCE_SEG_BASE_GROUP
        assert writer.get_base_group(group).name == f"/aux/{group}"
        np.testing.assert_array_equal(getattr(writer, f"get_{prefix}_segmentation")("cam", 20)["instance_masks"], masks)
    writer.finalize()
    loader = AuxShardDataLoader("scene", [tmp_path / "scene.zarr"])
    for object_instances in (False, True):
        prefix = "object_instance" if object_instances else "instance"
        expected = np.array([[[object_instances, not object_instances]]], dtype=bool)
        np.testing.assert_array_equal(
            getattr(loader, f"get_{prefix}_segmentation")("cam", 20)["instance_masks"], expected
        )
        suffix = "object-iseg" if object_instances else "iseg"
        extension = ".itar" if store_type == "itar" else ""
        assert (tmp_path / f"scene.aux.{suffix}.zarr{extension}").exists()


@pytest.mark.parametrize("store_type", ["directory", "itar"])
@pytest.mark.parametrize("reader_type", ["writer", "loader"])
@pytest.mark.parametrize("resolution", [(129, 97), (128, 96), (7, 1), (1, 1)])
@pytest.mark.parametrize("instance_count", [0, 1, 2, 8])
def test_instance_masks_round_trip(tmp_path, store_type, reader_type, resolution, instance_count):
    """Read the producer's packed input, trimming only the final byte's padding."""
    width, height = resolution
    masks = np.random.default_rng(0).integers(0, 2, (instance_count, height, width), dtype=np.uint8).astype(bool)
    scores = np.linspace(0.5, 1.0, instance_count, dtype=np.float32)
    classes = np.zeros(instance_count, dtype=np.int32)
    writer = AuxDataWriter(tmp_path, "scene", "scene", 0, 1, store_type)
    # Same whole-tensor packing and metadata order as ObjectInstanceGeneration.
    packed = np.packbits(masks)
    writer.store_instance_segmentation("cam", 20, packed, scores, classes)
    writer.store_instance_meta("cam", list(resolution), "test", "test", "", ["object"], [[255, 128, 0]])
    frame = writer.get_base_group(INSTANCE_SEG_BASE_GROUP).group("cam/20")
    np.testing.assert_array_equal(frame.array("instance_masks").read(), packed)
    reader: AuxDataWriter | AuxShardDataLoader
    if reader_type == "loader":
        writer.finalize()
        reader = AuxShardDataLoader("scene", [tmp_path / "scene.zarr"])
    else:
        reader = writer
    try:
        result = reader.get_instance_segmentation("cam", 20)
        np.testing.assert_array_equal(result["instance_masks"], masks)
        assert result["instance_masks"].dtype == np.uint8
        np.testing.assert_array_equal(result["scores"], scores)
        np.testing.assert_array_equal(result["classes"], classes)
    finally:
        if reader_type == "writer":
            writer.finalize()


@pytest.mark.parametrize("store_type", ["directory", "itar"])
@pytest.mark.parametrize("reader_type", ["writer", "loader"])
def test_instance_masks_pack_across_instance_boundary(tmp_path, store_type, reader_type):
    """Two 1x7 masks share a byte; no padding may be inserted between instances."""
    masks = np.array([[[1, 0, 1, 0, 1, 0, 1]], [[1, 1, 0, 0, 1, 0, 0]]], dtype=bool)
    # The producer uses packbits without an axis: C-order and MSB-first.
    packed = np.packbits(masks)
    np.testing.assert_array_equal(packed, np.array([0xAB, 0x90], dtype=np.uint8))
    separately_packed = np.packbits(masks.reshape(2, -1), axis=1)
    assert separately_packed.size == packed.size
    assert not np.array_equal(separately_packed.ravel(), packed)
    writer = AuxDataWriter(tmp_path, "scene", "scene", 0, 1, store_type)
    writer.store_instance_segmentation("cam", 20, packed, np.ones(2), np.zeros(2, dtype=np.int32))
    writer.store_instance_meta("cam", [7, 1], "test", "test", "", ["object"], [[255, 128, 0]])
    reader: AuxDataWriter | AuxShardDataLoader
    if reader_type == "loader":
        writer.finalize()
        reader = AuxShardDataLoader("scene", [tmp_path / "scene.zarr"])
    else:
        reader = writer
    try:
        np.testing.assert_array_equal(reader.get_instance_segmentation("cam", 20)["instance_masks"], masks)
    finally:
        if reader_type == "writer":
            writer.finalize()


@pytest.mark.parametrize("store_type", ["directory", "itar"])
@pytest.mark.parametrize("invalid", ["per_instance", "raw", "dtype"])
@pytest.mark.parametrize("object_instances", [False, True])
def test_instance_mask_writer_rejects_invalid_arrays(tmp_path, store_type, invalid, object_instances):
    """Reject arrays that do not satisfy the packed-input interface."""
    masks = np.ones((2, 1, 7), dtype=np.uint8)
    if invalid == "per_instance":
        packed = np.packbits(masks.reshape(2, -1), axis=1)
    elif invalid == "raw":
        packed = masks
    else:
        packed = np.packbits(masks).astype(np.int32)
    writer = AuxDataWriter(tmp_path, "scene", "scene", 0, 1, store_type)
    store = writer.store_object_instance_segmentation if object_instances else writer.store_instance_segmentation
    with pytest.raises(ValueError, match="flat uint8 bitstream"):
        store("cam", 20, packed, np.ones(2), np.zeros(2, dtype=np.int32))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("store_type", ["directory", "itar"])
@pytest.mark.parametrize("reader_type", ["writer", "loader"])
@pytest.mark.parametrize("invalid", ["per_instance", "per_row", "truncated", "extra_byte", "dtype"])
def test_instance_mask_readers_reject_invalid_arrays(tmp_path, store_type, reader_type, invalid):
    """Reject malformed stored arrays before unpackbits can flatten or zero-fill them."""
    masks = np.ones((2, 1, 7), dtype=np.uint8)
    packed = np.packbits(masks)
    if invalid == "per_instance":
        packed = np.packbits(masks.reshape(2, -1), axis=1)
    elif invalid == "per_row":
        packed = np.packbits(masks, axis=-1)
    elif invalid == "truncated":
        packed = packed[:-1]
    elif invalid == "extra_byte":
        packed = np.append(packed, np.uint8(0))
    elif invalid == "dtype":
        packed = packed.astype(np.int32)
    writer = AuxDataWriter(tmp_path, "scene", "scene", 0, 1, store_type)
    writer.store_instance_meta("cam", [7, 1], "test", "test", "", ["object"], [[255, 128, 0]])
    # Construct a stored frame directly to exercise validation of existing data.
    frame = writer.get_base_group(INSTANCE_SEG_BASE_GROUP).require_group("cam").create_group("20")
    frame.create_array("instance_masks", packed)
    frame.create_array("scores", np.ones(2))
    frame.create_array("classes", np.zeros(2, dtype=np.int32))
    reader: AuxDataWriter | AuxShardDataLoader
    if reader_type == "loader":
        writer.finalize()
        reader = AuxShardDataLoader("scene", [tmp_path / "scene.zarr"])
    else:
        reader = writer
    try:
        message = "bytes; expected" if invalid in ["truncated", "extra_byte"] else "flat uint8 bitstream"
        with pytest.raises(ValueError, match=message):
            reader.get_instance_segmentation("cam", 20)
    finally:
        if reader_type == "writer":
            writer.finalize()
