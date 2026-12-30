# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import stat
import threading
import time
import types

import imageio as iio
import numpy as np
import pytest
import torch

from nurec.grpc import ego_hood
from nurec.grpc.ego_hood import EgocarHood, EgocarRig, EgocarRigBank
from nurec.grpc.protos.sensorsim_pb2 import RGBRenderRequest


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Records the sleeps of the module instead of sleeping."""
    seconds = []
    monkeypatch.setattr(ego_hood.time, "sleep", seconds.append)
    return seconds


@pytest.fixture
def decoded_paths(monkeypatch):
    """Records the path of every hood image the module decodes."""
    paths = []
    imread = ego_hood.iio.imread
    monkeypatch.setattr(ego_hood.iio, "imread", lambda path: paths.append(path) or imread(path))
    return paths


@pytest.fixture
def listed_dirs(monkeypatch):
    """Records every directory the module lists."""
    paths = []
    scandir = ego_hood.os.scandir
    monkeypatch.setattr(ego_hood.os, "scandir", lambda path: paths.append(str(path)) or scandir(path))
    return paths


@pytest.fixture
def test_image_rgba():
    # Create a simple RGBA test image (100x100 with a red square in the middle)
    img = np.zeros((100, 100, 4), dtype=np.uint8)
    # Set the middle 50x50 area to red with alpha=255
    img[25:75, 25:75, 0] = 255  # Red
    img[25:75, 25:75, 3] = 255  # Alpha
    return img


@pytest.fixture
def test_rig_bank_dir(test_image_rgba, tmp_path):
    rig_ids = ["rig1", "rig2"]
    camera_ids = ["front", "left", "right"]

    # Create multiple rig subdirectories in the pytest-provided temporary directory
    for rig_id in rig_ids:
        rig_dir = tmp_path / rig_id
        rig_dir.mkdir()

        # Create multiple hood images for each rig
        for camera_id in camera_ids:
            image_path = rig_dir / f"{camera_id}.png"
            iio.imwrite(image_path, test_image_rgba)

    # Return the base directory, rig IDs, camera IDs,
    # a specific hood image path, and a specific rig directory path
    hood_image_path = tmp_path / rig_ids[0] / f"{camera_ids[0]}.png"
    rig_dir_path = tmp_path / rig_ids[0]

    return {
        "base_dir": tmp_path,
        "rig_ids": rig_ids,
        "camera_ids": camera_ids,
        "hood_image_path": hood_image_path,
        "rig_dir_path": rig_dir_path,
    }


class TestEgocarHood:
    def test_load(self, test_rig_bank_dir):
        hood_path = test_rig_bank_dir["hood_image_path"]
        hood = EgocarHood("front", "rig1", str(hood_path))

        assert hood.camera_logical_id == "front"
        assert hood.rig_id == "rig1"

        hood_rgba = hood.load()
        assert hood_rgba.shape == (4, 100, 100)  # RGBA, channels first
        assert hood_rgba.dtype == torch.float32
        assert torch.max(hood_rgba) <= 1.0  # Normalized to [0, 1]

    def test_load_rejects_non_rgba(self, tmp_path):
        hood_path = tmp_path / "front.png"
        iio.imwrite(hood_path, np.zeros((10, 10, 3), dtype=np.uint8))
        hood = EgocarHood("front", "rig1", str(hood_path))

        with pytest.raises(ValueError, match="front.png is not an RGBA image"):
            hood.load()

    def test_draw_egocar(self, test_rig_bank_dir):
        # Test overlaying the hood on a render
        hood_path = test_rig_bank_dir["hood_image_path"]
        hood = EgocarHood("front", "rig1", str(hood_path))

        # Create a test render (blue background)
        render = torch.zeros(100, 100, 3, dtype=torch.float32)
        render[:, :, 2] = 1.0  # Blue background

        # Apply the hood to the render
        result = EgocarRigBank.empty().overlay_on_image(hood, render)

        # The result should have red pixels where the hood was and blue pixels elsewhere
        assert result.shape == (100, 100, 3)

        # Check middle pixel (should be hood/red)
        assert result[50, 50, 0] > 0.9  # Red channel high
        assert result[50, 50, 1] < 0.1  # Green channel low
        assert result[50, 50, 2] < 0.1  # Blue channel low

        # Check corner pixel (should be render/blue)
        assert result[0, 0, 0] < 0.1  # Red channel low
        assert result[0, 0, 1] < 0.1  # Green channel low
        assert result[0, 0, 2] > 0.9  # Blue channel high

    def test_metadata(self):
        # Metadata never touches the file
        hood = EgocarHood("front", "rig1", "/nonexistent/front.png")
        metadata = hood.metadata

        assert metadata.ego_mask_id.camera_logical_id == "front"
        assert metadata.ego_mask_id.rig_config_id == "rig1"


class TestEgocarRig:
    def test_from_dir(self, test_rig_bank_dir):
        # Test creating an EgocarRig from a directory
        rig_dir = test_rig_bank_dir["rig_dir_path"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        rig = EgocarRig.from_dir("test_rig", rig_dir)

        assert rig.rig_id == "test_rig"
        assert len(rig._hoods) == len(camera_ids)
        for camera_id in camera_ids:
            assert camera_id in rig._hoods

    def test_from_dir_ignores_non_png_files_and_directories(self, test_rig_bank_dir):
        rig_dir = test_rig_bank_dir["rig_dir_path"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        (rig_dir / "notes.txt").write_text("ignore me")
        (rig_dir / "nested.png").mkdir()

        rig = EgocarRig.from_dir("test_rig", rig_dir)

        assert len(rig._hoods) == len(camera_ids)
        assert "nested" not in rig._hoods

    def test_get(self, test_rig_bank_dir):
        # Test the get method
        rig_dir = test_rig_bank_dir["rig_dir_path"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        rig = EgocarRig.from_dir("test_rig", rig_dir)

        # Existing camera_id
        hood = rig.get(camera_ids[0])
        assert hood is not None
        assert hood.camera_logical_id == camera_ids[0]

        # Non-existent camera_id
        hood = rig.get("nonexistent")
        assert hood is None

    def test_available_metadata(self, test_rig_bank_dir):
        # Test that available_metadata returns the correct list
        rig_dir = test_rig_bank_dir["rig_dir_path"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        rig = EgocarRig.from_dir("test_rig", rig_dir)

        metadata_list = rig.available_metadata()
        assert len(metadata_list) == len(camera_ids)

        camera_ids_in_metadata = [m.ego_mask_id.camera_logical_id for m in metadata_list]
        for camera_id in camera_ids:
            assert camera_id in camera_ids_in_metadata


def _age(bank_dir, seconds=60):
    """Moves the bank's mtime into the past, so the bank is old enough to index."""
    mtime_ns = time.time_ns() - seconds * 10**9
    os.utime(bank_dir, ns=(mtime_ns, mtime_ns))


class TestEgocarRigBank:
    def test_from_dir_does_not_list_the_bank(self, test_rig_bank_dir, listed_dirs):
        bank = EgocarRigBank.from_dir(str(test_rig_bank_dir["base_dir"]))

        assert listed_dirs == []
        assert repr(bank) == f"EgocarRigBank(path='{test_rig_bank_dir['base_dir']}', cache_size=32)"

    def test_get_rig_lists_only_the_requested_rig_once(self, test_rig_bank_dir, listed_dirs):
        bank_dir = test_rig_bank_dir["base_dir"]
        bank = EgocarRigBank.from_dir(str(bank_dir))

        rig = bank.get_rig("rig1")
        assert rig is not None
        assert rig.get("front") == EgocarHood("front", "rig1", str(bank_dir / "rig1" / "front.png"))
        assert bank.get_rig("rig1") is rig
        assert listed_dirs == [str(bank_dir / "rig1")]

    def test_get_rig_remembers_a_missing_rig(self, test_rig_bank_dir, listed_dirs):
        bank = EgocarRigBank.from_dir(str(test_rig_bank_dir["base_dir"]))

        assert bank.get_rig("nonexistent") is None
        assert bank.get_rig("nonexistent") is None
        assert len(listed_dirs) == 1

    def test_get_rig_does_not_remember_a_read_error(self, test_rig_bank_dir, monkeypatch):
        bank = EgocarRigBank.from_dir(str(test_rig_bank_dir["base_dir"]))
        scandir = ego_hood.os.scandir

        def failing_scandir(path):
            raise OSError(5, "Input/output error", path)

        monkeypatch.setattr(ego_hood.os, "scandir", failing_scandir)
        with pytest.raises(OSError, match="Input/output error"):
            bank.get_rig("rig1")
        monkeypatch.setattr(ego_hood.os, "scandir", scandir)
        assert bank.get_rig("rig1") is not None

    def test_from_dir_rejects_a_missing_bank(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="is not a directory"):
            EgocarRigBank.from_dir(str(tmp_path / "missing"))
        assert not (tmp_path / "missing").exists()

    @pytest.mark.parametrize("rig_id", ["", ".", "..", "../rig1", "rig1/front.png", "README.txt", ".egocar_hood_index"])
    def test_get_rig_accepts_only_directories_below_the_bank(self, test_rig_bank_dir, rig_id):
        (test_rig_bank_dir["base_dir"] / "README.txt").write_text("not a rig")
        (test_rig_bank_dir["base_dir"] / ".egocar_hood_index").mkdir()
        bank = EgocarRigBank.from_dir(str(test_rig_bank_dir["base_dir"]))

        assert bank.get_rig(rig_id) is None

    def test_available_metadata_ignores_root_files(self, test_rig_bank_dir):
        bank_dir = test_rig_bank_dir["base_dir"]
        (bank_dir / ".nvcf_manifest.json").write_text("{}")
        (bank_dir / "README.txt").write_text("ignore me")

        bank = EgocarRigBank.from_dir(str(bank_dir))

        rig_ids = {m.ego_mask_id.rig_config_id for m in bank.available_metadata()}
        assert rig_ids == set(test_rig_bank_dir["rig_ids"])

    def test_available_metadata_writes_the_index_and_the_next_bank_reuses_it(self, test_rig_bank_dir, listed_dirs):
        bank_dir = test_rig_bank_dir["base_dir"]
        (bank_dir / ".egocar_hood_index").mkdir()
        _age(bank_dir)
        first = EgocarRigBank.from_dir(str(bank_dir)).available_metadata()

        assert sorted(listed_dirs) == [str(bank_dir), str(bank_dir / "rig1"), str(bank_dir / "rig2")]
        index = json.loads((bank_dir / ".egocar_hood_index" / "index.json").read_text())
        assert index == {
            "bank_mtime_ns": bank_dir.stat().st_mtime_ns,
            "rigs": {"rig1": ["front", "left", "right"], "rig2": ["front", "left", "right"]},
        }
        assert (bank_dir / ".egocar_hood_index" / "index.json").stat().st_mode & 0o777 == 0o644

        listed_dirs.clear()
        bank = EgocarRigBank.from_dir(str(bank_dir))
        assert bank.available_metadata() == first
        assert bank.available_metadata() is bank.available_metadata()
        assert listed_dirs == []
        # Renders read the rig directory, not the index, as in a process that never read the index.
        assert bank.get_rig("rig1").get("front") == EgocarHood("front", "rig1", str(bank_dir / "rig1" / "front.png"))
        assert listed_dirs == [str(bank_dir / "rig1")]

    def test_available_metadata_writes_the_index_of_a_bank_without_an_index_directory(
        self, test_rig_bank_dir, listed_dirs, sleeps
    ):
        bank_dir = test_rig_bank_dir["base_dir"]
        bank_dir.chmod(0o2775)  # A shared bank: group-writable and setgid.
        _age(bank_dir)
        first = EgocarRigBank.from_dir(str(bank_dir)).available_metadata()

        # Creating the index directory is not a change that blocks the index.
        index = json.loads((bank_dir / ".egocar_hood_index" / "index.json").read_text())
        assert index["bank_mtime_ns"] == bank_dir.stat().st_mtime_ns
        # The index directory has the bank's mode, and the listing waited past the mtime tick of its mkdir.
        assert stat.S_IMODE((bank_dir / ".egocar_hood_index").stat().st_mode) == 0o2775
        assert sleeps == [ego_hood.INDEX_MKDIR_WAIT_S]
        listed_dirs.clear()
        assert EgocarRigBank.from_dir(str(bank_dir)).available_metadata() == first
        assert listed_dirs == []
        assert sleeps == [ego_hood.INDEX_MKDIR_WAIT_S]  # An existing index directory needs no wait.

    def test_available_metadata_takes_the_bank_age_before_the_listing(self, test_rig_bank_dir, monkeypatch):
        bank_dir = test_rig_bank_dir["base_dir"]
        (bank_dir / ".egocar_hood_index").mkdir()  # The bank changed just now.
        clock_ns = [time.time_ns()]
        list_hood_cameras = ego_hood._list_hood_cameras

        def slow_list_hood_cameras(rig_path):
            clock_ns[0] += 60 * 10**9  # Each rig takes a minute to list.
            return list_hood_cameras(rig_path)

        monkeypatch.setattr(
            ego_hood, "time", types.SimpleNamespace(time_ns=lambda: clock_ns[0], perf_counter=time.perf_counter)
        )
        monkeypatch.setattr(ego_hood, "_list_hood_cameras", slow_list_hood_cameras)

        assert len(EgocarRigBank.from_dir(str(bank_dir)).available_metadata()) == 6
        assert not (bank_dir / ".egocar_hood_index" / "index.json").exists()

    def test_start_listing_lists_the_bank_in_the_background(self, test_rig_bank_dir, listed_dirs):
        bank_dir = test_rig_bank_dir["base_dir"]
        bank = EgocarRigBank.from_dir(str(bank_dir))

        bank.start_listing()
        for thread in threading.enumerate():
            if thread.name == "egocar-hood-listing":
                thread.join()

        assert str(bank_dir) in listed_dirs
        listed_dirs.clear()
        assert len(bank.available_metadata()) == 6
        assert listed_dirs == []

    def test_available_metadata_waits_for_a_running_background_listing(self, test_rig_bank_dir, monkeypatch):
        started, release, listings = threading.Event(), threading.Event(), []
        read_rig_cameras = EgocarRigBank._read_rig_cameras

        def blocked_read_rig_cameras(path):
            listings.append(path)
            started.set()
            assert release.wait(timeout=10)
            return read_rig_cameras(path)

        monkeypatch.setattr(EgocarRigBank, "_read_rig_cameras", staticmethod(blocked_read_rig_cameras))
        bank = EgocarRigBank.from_dir(str(test_rig_bank_dir["base_dir"]))
        bank.start_listing()
        assert started.wait(timeout=10)

        results = []
        caller = threading.Thread(target=lambda: results.append(bank.available_metadata()))
        caller.start()
        caller.join(timeout=0.2)
        assert caller.is_alive() and results == []  # The call waits for the background listing.
        release.set()
        caller.join(timeout=10)
        assert len(results[0]) == 6
        assert len(listings) == 1  # The call reused the background listing.

    def test_start_listing_logs_a_failure_and_the_next_call_raises(self, tmp_path, caplog):
        bank_dir = tmp_path / "bank"
        bank_dir.mkdir()
        bank = EgocarRigBank.from_dir(str(bank_dir))
        bank_dir.rmdir()

        with caplog.at_level("ERROR", logger="nurec.grpc.serve"):
            bank.start_listing()
            for thread in threading.enumerate():
                if thread.name == "egocar-hood-listing":
                    thread.join()
        assert "listing" in caplog.text and "failed" in caplog.text
        with pytest.raises(FileNotFoundError):
            bank.available_metadata()

    def test_start_listing_of_an_empty_bank_starts_no_thread(self):
        EgocarRigBank.empty().start_listing()

        assert not any(thread.name == "egocar-hood-listing" for thread in threading.enumerate())

    def test_available_metadata_ignores_and_rewrites_a_stale_index(self, test_rig_bank_dir, test_image_rgba):
        bank_dir = test_rig_bank_dir["base_dir"]
        index_path = bank_dir / ".egocar_hood_index" / "index.json"
        (bank_dir / ".egocar_hood_index").mkdir()
        _age(bank_dir, seconds=120)
        EgocarRigBank.from_dir(str(bank_dir)).available_metadata()
        (bank_dir / "rig3").mkdir()
        iio.imwrite(bank_dir / "rig3" / "rear.png", test_image_rgba)

        def rigs_and_cameras():
            metadata = EgocarRigBank.from_dir(str(bank_dir)).available_metadata()
            return {(m.ego_mask_id.rig_config_id, m.ego_mask_id.camera_logical_id) for m in metadata}

        # The bank just changed: it is listed, but the index is not rewritten yet.
        assert ("rig3", "rear") in rigs_and_cameras()
        assert "rig3" not in json.loads(index_path.read_text())["rigs"]

        _age(bank_dir)
        assert ("rig3", "rear") in rigs_and_cameras()
        index = json.loads(index_path.read_text())
        assert index["bank_mtime_ns"] == bank_dir.stat().st_mtime_ns
        assert index["rigs"]["rig3"] == ["rear"]

    def test_available_metadata_lists_a_read_only_bank(self, test_rig_bank_dir, monkeypatch, caplog):
        def read_only(*args, **kwargs):
            raise PermissionError("read-only bank")

        monkeypatch.setattr(ego_hood.os, "mkdir", read_only)
        monkeypatch.setattr(ego_hood.tempfile, "mkstemp", read_only)
        bank_dir = test_rig_bank_dir["base_dir"]
        _age(bank_dir)

        with caplog.at_level("WARNING", logger="nurec.grpc.serve"):
            assert len(EgocarRigBank.from_dir(str(bank_dir)).available_metadata()) == 6
        assert not (bank_dir / ".egocar_hood_index").exists()
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        assert "cannot write the hood index" in caplog.records[0].getMessage()

    @pytest.mark.parametrize("rigs", [[], {"rig1": "front"}, {"rig1": [1]}])
    def test_available_metadata_relists_a_malformed_index(self, test_rig_bank_dir, rigs):
        bank_dir = test_rig_bank_dir["base_dir"]
        index_path = bank_dir / ".egocar_hood_index" / "index.json"
        (bank_dir / ".egocar_hood_index").mkdir()
        _age(bank_dir)
        index_path.write_text(json.dumps({"bank_mtime_ns": bank_dir.stat().st_mtime_ns, "rigs": rigs}))

        assert len(EgocarRigBank.from_dir(str(bank_dir)).available_metadata()) == 6
        assert json.loads(index_path.read_text())["rigs"]["rig1"] == ["front", "left", "right"]

    def test_from_dir_does_not_decode(self, test_rig_bank_dir, decoded_paths):
        bank = EgocarRigBank.from_dir(test_rig_bank_dir["base_dir"])

        assert len(bank.available_metadata()) == 6
        assert decoded_paths == []

    def test_cache_reuses_resized_hood_per_size(self, test_rig_bank_dir, decoded_paths):
        hood = EgocarHood("front", "rig1", str(test_rig_bank_dir["hood_image_path"]))
        bank = EgocarRigBank.empty()

        bank.overlay_on_image(hood, torch.zeros(50, 50, 3, dtype=torch.float32))
        bank.overlay_on_image(hood, torch.zeros(50, 50, 3, dtype=torch.float32))
        assert len(decoded_paths) == 1

        # A new render size is a separate cache entry
        bank.overlay_on_image(hood, torch.zeros(20, 20, 3, dtype=torch.float32))
        assert len(decoded_paths) == 2

    def test_center_crop_crops_the_hood_instead_of_stretching_it(self, test_rig_bank_dir):
        hood = EgocarHood("front", "rig1", str(test_rig_bank_dir["hood_image_path"]))
        render = torch.zeros(100, 50, 3, dtype=torch.float32)

        stretched = EgocarRigBank.empty().overlay_on_image(hood, render)
        cropped = EgocarRigBank.empty().overlay_on_image(hood, render, crop_anchor="center")

        # The 100x100 hood's red square spans columns 25:75; the center 50 columns are 25:75.
        assert cropped[50, :, 0].min() > 0.9
        assert stretched[50, 0, 0] < 0.1 and stretched[50, 25, 0] > 0.9

    def test_start_and_end_anchors_crop_expected_hood_rows(self, test_rig_bank_dir):
        hood = EgocarHood("front", "rig1", str(test_rig_bank_dir["hood_image_path"]))
        render = torch.zeros(50, 100, 3, dtype=torch.float32)
        bank = EgocarRigBank.empty()

        start = bank.overlay_on_image(hood, render, crop_anchor="start")
        end = bank.overlay_on_image(hood, render, crop_anchor="end")

        assert start[10, 50, 0] < 0.1
        assert start[30, 50, 0] > 0.9
        assert end[10, 50, 0] > 0.9
        assert end[30, 50, 0] < 0.1

    def test_cache_size_evicts_least_recently_used(self, test_rig_bank_dir, decoded_paths):
        rig_ids = test_rig_bank_dir["rig_ids"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        bank = EgocarRigBank.from_dir(test_rig_bank_dir["base_dir"], cache_size=2)
        render = torch.zeros(20, 20, 3, dtype=torch.float32)

        first = bank.get_rig(rig_ids[0]).get(camera_ids[0])
        second = bank.get_rig(rig_ids[0]).get(camera_ids[1])
        third = bank.get_rig(rig_ids[1]).get(camera_ids[0])

        bank.overlay_on_image(first, render)
        bank.overlay_on_image(second, render)
        # Re-using the first hood makes the second one the least recently used
        bank.overlay_on_image(first, render)
        bank.overlay_on_image(third, render)
        assert decoded_paths == [first.path, second.path, third.path]

        # The evicted hood is decoded again on its next use; the third one is still cached
        bank.overlay_on_image(second, render)
        bank.overlay_on_image(third, render)
        assert decoded_paths == [first.path, second.path, third.path, second.path]

    def test_cache_size_must_be_positive(self):
        with pytest.raises(AssertionError):
            EgocarRigBank(None, cache_size=0)

    def test_empty(self):
        # Test creating an empty EgocarRigBank
        bank = EgocarRigBank.empty()

        assert bank.available_metadata() == []
        assert bank.get_rig("rig1") is None

    def test_available_metadata(self, test_rig_bank_dir):
        # Test that available_metadata returns the correct list
        bank_dir = test_rig_bank_dir["base_dir"]
        rig_ids = test_rig_bank_dir["rig_ids"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)

        metadata_list = bank.available_metadata()
        assert len(metadata_list) == len(rig_ids) * len(camera_ids)

    def test_select_from_request_specific(self, test_rig_bank_dir):
        # Test selecting a specific hood by ID
        bank_dir = test_rig_bank_dir["base_dir"]
        rig_ids = test_rig_bank_dir["rig_ids"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)

        # Create a request with specific camera_logical_id and rig_config_id
        request = RGBRenderRequest()
        request.insert_ego_mask = True
        request.ego_mask_id.camera_logical_id = camera_ids[1]
        request.ego_mask_id.rig_config_id = rig_ids[1]

        hood = bank.select_from_request(request)
        assert hood is not None
        assert hood.camera_logical_id == camera_ids[1]
        assert hood.rig_id == rig_ids[1]

    def test_select_from_request_nonexistent_config(self, test_rig_bank_dir):
        # Test selecting a hood with nonexistent config_id
        bank_dir = test_rig_bank_dir["base_dir"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)

        # Create a request with nonexistent config_id
        request = RGBRenderRequest()
        request.insert_ego_mask = True
        request.ego_mask_id.camera_logical_id = camera_ids[0]
        request.ego_mask_id.rig_config_id = "nonexistent"

        with pytest.raises(KeyError, match="No egocar rig found"):
            bank.select_from_request(request)

    def test_select_from_request_nonexistent_camera(self, test_rig_bank_dir):
        # Test selecting a hood with nonexistent camera_id
        bank_dir = test_rig_bank_dir["base_dir"]
        rig_ids = test_rig_bank_dir["rig_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)

        # Create a request with nonexistent camera_id
        request = RGBRenderRequest()
        request.ego_mask_id.camera_logical_id = "nonexistent"
        request.ego_mask_id.rig_config_id = rig_ids[0]

        hood = bank.select_from_request(request)
        assert hood is None

    def test_select_from_request_no_use_ego_mask(self, test_rig_bank_dir):
        bank_dir = test_rig_bank_dir["base_dir"]
        bank = EgocarRigBank.from_dir(bank_dir)

        # Create a request with empty camera_id
        request = RGBRenderRequest()
        request.camera_intrinsics.logical_id = "front"  # This should be ignored

        hood = bank.select_from_request(request)
        assert hood is None

    def test_per_camera_mask_selection_returns_correct_mask_per_camera(self, test_rig_bank_dir):
        """Verify that different cameras within the same rig return distinct hood objects."""
        bank_dir = test_rig_bank_dir["base_dir"]
        rig_ids = test_rig_bank_dir["rig_ids"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)

        for camera_id in camera_ids:
            request = RGBRenderRequest()
            request.insert_ego_mask = True
            request.ego_mask_id.camera_logical_id = camera_id
            request.ego_mask_id.rig_config_id = rig_ids[0]

            hood = bank.select_from_request(request)
            assert hood is not None
            assert hood.camera_logical_id == camera_id
            assert hood.rig_id == rig_ids[0]

    def test_per_camera_mask_selection_across_rigs(self, test_rig_bank_dir):
        """Verify correct mask is returned when same camera exists in different rigs."""
        bank_dir = test_rig_bank_dir["base_dir"]
        rig_ids = test_rig_bank_dir["rig_ids"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)

        for rig_id in rig_ids:
            request = RGBRenderRequest()
            request.insert_ego_mask = True
            request.ego_mask_id.camera_logical_id = camera_ids[0]
            request.ego_mask_id.rig_config_id = rig_id

            hood = bank.select_from_request(request)
            assert hood is not None
            assert hood.rig_id == rig_id
            assert hood.camera_logical_id == camera_ids[0]

    def test_select_from_request_logs_mask_used_once_for_new_logical_camera_id(self, test_rig_bank_dir, monkeypatch):
        bank_dir = test_rig_bank_dir["base_dir"]
        rig_ids = test_rig_bank_dir["rig_ids"]
        camera_ids = test_rig_bank_dir["camera_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)
        logger_calls = []

        monkeypatch.setattr("nurec.grpc.ego_hood.logger.info", lambda message: logger_calls.append(message))

        request = RGBRenderRequest()
        request.camera_intrinsics.logical_id = "camera_new_front"
        request.insert_ego_mask = True
        request.ego_mask_id.camera_logical_id = camera_ids[0]
        request.ego_mask_id.rig_config_id = rig_ids[0]

        hood = bank.select_from_request(request)
        assert hood is not None
        assert logger_calls == [
            "New logical camera id 'camera_new_front' using ego mask "
            f"rig_config_id='{rig_ids[0]}', camera_logical_id='{camera_ids[0]}' "
            f"(requested rig_config_id='{rig_ids[0]}', camera_logical_id='{camera_ids[0]}')."
        ]

        bank.select_from_request(request)
        assert len(logger_calls) == 1

    def test_select_from_request_logs_missing_mask_for_new_logical_camera_id(self, test_rig_bank_dir, monkeypatch):
        bank_dir = test_rig_bank_dir["base_dir"]
        rig_ids = test_rig_bank_dir["rig_ids"]
        bank = EgocarRigBank.from_dir(bank_dir)
        logger_calls = []

        monkeypatch.setattr("nurec.grpc.ego_hood.logger.info", lambda message: logger_calls.append(message))

        request = RGBRenderRequest()
        request.camera_intrinsics.logical_id = "camera_new_rear"
        request.insert_ego_mask = True
        request.ego_mask_id.camera_logical_id = "camera_missing_mask"
        request.ego_mask_id.rig_config_id = rig_ids[0]

        with pytest.raises(KeyError, match="No egocar hood found"):
            bank.select_from_request(request)
        assert logger_calls == [
            "New logical camera id 'camera_new_rear' requested ego mask "
            f"rig_config_id='{rig_ids[0]}', camera_logical_id='camera_missing_mask'; "
            "no matching mask was found."
        ]


class TestEgoMaskOverlayAccuracy:
    """Tests verifying that mask overlay produces pixel-accurate results via gRPC-style requests."""

    @pytest.fixture
    def distinct_masks_dir(self, tmp_path):
        """Create masks with distinct pixel patterns per camera so we can verify the right mask was applied."""
        rig_id = "test_rig"
        rig_dir = tmp_path / rig_id
        rig_dir.mkdir()

        cameras = {
            "camera_front_wide": (255, 0, 0),  # Red
            "camera_left": (0, 255, 0),  # Green
            "camera_right": (0, 0, 255),  # Blue
        }

        for camera_id, (r, g, b) in cameras.items():
            img = np.zeros((100, 100, 4), dtype=np.uint8)
            # Bottom 20 rows = hood region (fully opaque with distinct color)
            img[80:100, :, 0] = r
            img[80:100, :, 1] = g
            img[80:100, :, 2] = b
            img[80:100, :, 3] = 255
            iio.imwrite(rig_dir / f"{camera_id}.png", img)

        return {"base_dir": tmp_path, "rig_id": rig_id, "cameras": cameras}

    def test_overlay_applies_correct_mask_per_camera(self, distinct_masks_dir):
        """Verify that after overlay, the mask region contains the correct camera-specific color."""
        bank = EgocarRigBank.from_dir(distinct_masks_dir["base_dir"])
        rig_id = distinct_masks_dir["rig_id"]

        for camera_id, (r, g, b) in distinct_masks_dir["cameras"].items():
            # Simulate a white rendered image
            rendered = torch.ones(100, 100, 3, dtype=torch.float32)

            # Select mask via request (same path as gRPC server)
            request = RGBRenderRequest()
            request.insert_ego_mask = True
            request.ego_mask_id.camera_logical_id = camera_id
            request.ego_mask_id.rig_config_id = rig_id

            hood = bank.select_from_request(request)
            assert hood is not None, f"No mask found for {camera_id}"

            result = bank.overlay_on_image(hood, rendered)

            # Check the hood region (row 90, middle column) has the camera-specific color
            pixel = result[90, 50]
            assert pixel[0] == pytest.approx(r / 255.0, abs=0.02), (
                f"Camera {camera_id}: expected R={r / 255:.2f}, got {pixel[0]:.2f}"
            )
            assert pixel[1] == pytest.approx(g / 255.0, abs=0.02), (
                f"Camera {camera_id}: expected G={g / 255:.2f}, got {pixel[1]:.2f}"
            )
            assert pixel[2] == pytest.approx(b / 255.0, abs=0.02), (
                f"Camera {camera_id}: expected B={b / 255:.2f}, got {pixel[2]:.2f}"
            )

            # Check the non-hood region (row 50, middle column) is still white (render untouched)
            pixel_clear = result[50, 50]
            assert pixel_clear[0] == pytest.approx(1.0, abs=0.01), "Non-hood region should be untouched"
            assert pixel_clear[1] == pytest.approx(1.0, abs=0.01), "Non-hood region should be untouched"
            assert pixel_clear[2] == pytest.approx(1.0, abs=0.01), "Non-hood region should be untouched"

    def test_overlay_with_partial_alpha(self, tmp_path):
        """Verify alpha blending accuracy with semi-transparent masks."""
        rig_id = "alpha_rig"
        rig_dir = tmp_path / rig_id
        rig_dir.mkdir()

        # Create a mask with 50% alpha in the bottom region
        img = np.zeros((100, 100, 4), dtype=np.uint8)
        img[80:100, :, 0] = 200  # Red
        img[80:100, :, 3] = 128  # ~50% alpha
        iio.imwrite(rig_dir / "cam_semi.png", img)

        bank = EgocarRigBank.from_dir(tmp_path)

        # White background
        rendered = torch.ones(100, 100, 3, dtype=torch.float32)

        request = RGBRenderRequest()
        request.insert_ego_mask = True
        request.ego_mask_id.camera_logical_id = "cam_semi"
        request.ego_mask_id.rig_config_id = rig_id

        hood = bank.select_from_request(request)
        result = bank.overlay_on_image(hood, rendered)

        # At 50% alpha, the pixel should be a blend of mask (200/255, 0, 0) and white (1, 1, 1)
        alpha = 128 / 255.0
        expected_r = (1.0 - alpha) * 1.0 + alpha * (200 / 255.0)
        pixel = result[90, 50]
        assert pixel[0] == pytest.approx(expected_r, abs=0.02), f"Expected R={expected_r:.3f}, got {pixel[0]:.3f}"

    def test_missing_camera_mask_raises_for_explicit_request(self, distinct_masks_dir):
        """Verify that an explicit mask request fails when the selected rig has no matching camera."""
        bank = EgocarRigBank.from_dir(distinct_masks_dir["base_dir"])

        request = RGBRenderRequest()
        request.insert_ego_mask = True
        request.ego_mask_id.camera_logical_id = "camera_nonexistent"
        request.ego_mask_id.rig_config_id = distinct_masks_dir["rig_id"]

        with pytest.raises(KeyError, match="No egocar hood found"):
            bank.select_from_request(request)
