# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import stat
import tempfile
import threading
import time

from dataclasses import dataclass, field
from typing import Callable, Optional, Self

import imageio.v2 as iio
import torch

from einops import rearrange
from torchvision.transforms.functional import InterpolationMode, resize

from nurec.grpc.protos.sensorsim_pb2 import (
    AvailableEgoMasksReturn,
    CameraRenderProduct,
    CameraRenderRequest,
    EgoMaskId,
    RGBRenderRequest,
)
from nurec.utils.image_resolution import CropAnchor, ImageResolutionTransform


logger = logging.getLogger("nurec.grpc.serve")

# The bank index lives in its own directory: writing it there does not change the bank directory's mtime.
INDEX_DIRNAME = ".egocar_hood_index"
INDEX_FILENAME = "index.json"
# Directory mtimes have a coarse resolution (up to 1 s), so a bank changed this recently may change again
# without a new mtime. Such a bank is listed but not indexed.
INDEX_MIN_BANK_AGE_NS = 10 * 10**9
# Creating the index directory changes the bank's mtime; the listing waits this long before it reads the mtime.
INDEX_MKDIR_WAIT_S = 2


def _list_hood_cameras(rig_path: str) -> list[str]:
    """Returns the sorted camera logical IDs of the hood images <rig_path>/<camera_logical_id>.png."""
    # scandir reports the file type from the directory listing, so it needs no stat call per file.
    with os.scandir(rig_path) as entries:
        return sorted(
            entry.name.removesuffix(".png") for entry in entries if entry.name.endswith(".png") and entry.is_file()
        )


@dataclass(frozen=True)
class EgocarHood:
    """
    Describes an image of the egocar hood (visible in video but not in NuRec renders)
    that is pasted over the rendered view at the end of view generation.

    Only the file location is recorded, so a bank with thousands of hoods costs nothing
    until a hood is used. `EgocarRigBank.overlay_on_image` decodes and caches the image.
    """

    camera_logical_id: str
    rig_id: str
    path: str

    def load(self) -> torch.Tensor:
        """
        Reads the hood as a (4, H, W) float tensor in [0, 1].

        Assumes an RGBA image which is transparent outside of the car hood.
        """
        hood_rgba = iio.imread(self.path)
        if hood_rgba.ndim != 3 or hood_rgba.shape[-1] != 4:
            raise ValueError(f"Egocar hood {self.path} is not an RGBA image (shape {hood_rgba.shape})")
        return rearrange(torch.from_numpy(hood_rgba), "h w c -> c h w").float() / 255.0

    @property
    def metadata(self) -> AvailableEgoMasksReturn.EgoMaskMetadata:
        return AvailableEgoMasksReturn.EgoMaskMetadata(
            ego_mask_id=EgoMaskId(camera_logical_id=self.camera_logical_id, rig_config_id=self.rig_id),
        )


@dataclass
class EgocarRig:
    """
    Holds a collection of EgocarHoods, keyed by camera logical ID.
    """

    rig_id: str
    _hoods: dict[str, EgocarHood]

    def get(self, camera_logical_id: str) -> Optional[EgocarHood]:
        return self._hoods.get(camera_logical_id, None)

    @classmethod
    def from_dir(cls, rig_id: str, path: str) -> Self:
        """Lists all ego hood images at <path>/<camera_logical_id>.png without decoding them."""
        return cls.from_cameras(rig_id, path, _list_hood_cameras(path))

    @classmethod
    def from_cameras(cls, rig_id: str, path: str, camera_logical_ids: list[str]) -> Self:
        """Records the hood images <path>/<camera_logical_id>.png without reading the directory."""
        return cls(
            rig_id,
            {
                camera_logical_id: EgocarHood(camera_logical_id, rig_id, os.path.join(path, f"{camera_logical_id}.png"))
                for camera_logical_id in camera_logical_ids
            },
        )

    def __repr__(self) -> str:
        return f"EgocarRig({', '.join(self._hoods.keys())})"

    def available_metadata(self) -> list[AvailableEgoMasksReturn.EgoMaskMetadata]:
        return [hood.metadata for hood in self._hoods.values()]


@dataclass
class EgocarRigBank:
    """
    Holds EgocarRigs corresponding to different rig configurations.

    The bank is a directory <path>/<rig_id>/<camera_logical_id>.png. Construction does
    not read the directory. `select_from_request` lists a rig directory when the rig is
    first requested and remembers the result, also for a missing rig.

    `available_metadata` needs every hood. On its first call it reads the bank index
    <path>/.egocar_hood_index/index.json. The index is current while its `bank_mtime_ns`
    equals the bank directory's mtime, which changes when a rig directory is added or
    removed. Otherwise it lists the whole bank and writes the index for the next process,
    unless the bank changed in the 10 s before the listing started. A read-only bank without
    an index is listed every time. A change of the files in a rig directory does not change
    the bank's mtime: delete the index directory after such an edit. The servers call it in
    a background thread at startup, so the listing usually ends before the first RPC.

    `overlay_on_image` decodes a hood on first use and keeps it, resized and on the render
    device, in a least-recently-used cache of at most `cache_size` entries keyed by hood,
    render size and device. Memory therefore follows the hoods in active use, not the size
    of the bank. A cached 1920x1080 hood is 33 MB of float32.
    """

    path: Optional[str]
    cache_size: int = 32
    # None records a rig that is not in the bank. Concurrent first requests for one rig only duplicate the listing.
    _rigs: dict[str, Optional[EgocarRig]] = field(default_factory=dict, init=False, repr=False)
    _all_metadata: Optional[list[AvailableEgoMasksReturn.EgoMaskMetadata]] = field(default=None, init=False, repr=False)
    _all_metadata_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _resized_hood: Callable[[EgocarHood, tuple[int, int], torch.device, CropAnchor | None], torch.Tensor] = field(
        init=False,
        repr=False,
    )
    _logged_mask_selection_keys: set[tuple[str, str, str, bool]] = field(
        default_factory=set,
        init=False,
        repr=False,
    )

    def __post_init__(self):
        assert self.cache_size >= 1, f"cache_size must be positive, got {self.cache_size}"
        # A per-bank cache; lru_cache is thread-safe, and concurrent misses on one key only duplicate work.
        self._resized_hood = functools.lru_cache(maxsize=self.cache_size)(self._load_resized_hood)

    @classmethod
    def from_dir(cls, path: str, cache_size: int = 32) -> Self:
        """Opens the bank at <path>/<rig_id>/<camera_logical_id>.png. Rigs are listed when first requested."""
        # One stat keeps a wrong --egocar-hood-dir a startup error, not a bank without hoods.
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Egocar hood bank {path} is not a directory")
        return cls(path, cache_size=cache_size)

    @classmethod
    def empty(cls) -> Self:
        return cls(None)

    def get_rig(self, rig_id: str) -> Optional[EgocarRig]:
        """Returns the rig at <path>/<rig_id>, or None if the bank has no such rig directory."""
        if rig_id not in self._rigs:
            self._rigs[rig_id] = self._list_rig(rig_id)
        return self._rigs[rig_id]

    def _list_rig(self, rig_id: str) -> Optional[EgocarRig]:
        # A rig ID names one directory directly below the bank; anything else is not a rig of this bank.
        if self.path is None or rig_id in ("", ".", "..", INDEX_DIRNAME) or os.sep in rig_id:
            return None
        try:
            return EgocarRig.from_dir(rig_id, os.path.join(self.path, rig_id))
        except (FileNotFoundError, NotADirectoryError):
            # Any other OSError (an I/O error, a timeout) propagates, so get_rig does not remember it.
            return None

    def start_listing(self) -> None:
        """Runs `available_metadata` in a background thread, so a later call finds the result or waits for it."""

        def list_bank() -> None:
            try:
                self.available_metadata()
            except Exception:  # The next available_metadata call lists again and raises to its caller.
                logger.exception(f"EgocarRigBank: listing {self.path} in the background failed.")

        if self.path is not None:
            threading.Thread(target=list_bank, name="egocar-hood-listing", daemon=True).start()

    def available_metadata(self) -> list[AvailableEgoMasksReturn.EgoMaskMetadata]:
        """Returns every hood of the bank, from the bank index when it is current. The result is remembered."""
        with self._all_metadata_lock:
            if self._all_metadata is None:
                path = self.path
                rigs = (
                    {
                        rig_id: EgocarRig.from_cameras(rig_id, os.path.join(path, rig_id), camera_logical_ids)
                        for rig_id, camera_logical_ids in sorted(self._read_rig_cameras(path).items())
                    }
                    if path is not None
                    else {}
                )
                # get_rig does not reuse these rigs: renders read the rig directory itself in every process.
                self._all_metadata = [metadata for rig in rigs.values() for metadata in rig.available_metadata()]
            return self._all_metadata

    @staticmethod
    def _read_rig_cameras(path: str) -> dict[str, list[str]]:
        """Returns {rig_id: camera logical IDs} from the bank index if it is current, else lists the bank."""
        index_dir = os.path.join(path, INDEX_DIRNAME)
        index_path = os.path.join(index_dir, INDEX_FILENAME)
        # Take the bank's age before the listing and before the index directory exists: a long listing must
        # not make a bank that changed just before it look old, and creating the directory is not a rig change.
        bank_stat = os.stat(path)
        bank_age_ns = time.time_ns() - bank_stat.st_mtime_ns
        try:
            os.mkdir(index_dir)  # mkdir, not makedirs: a missing bank must not be created.
        except OSError:
            pass  # It exists, or a read-only bank; writing the index logs the failure.
        else:
            # The bank's mode, so whoever can change the bank can also replace or delete the index.
            os.chmod(index_dir, stat.S_IMODE(bank_stat.st_mode))
            # mkdir set the bank's mtime to the current tick. Wait until that tick has passed, so a rig added in
            # the same tick, after the listing passed its position, still makes the index stale.
            time.sleep(INDEX_MKDIR_WAIT_S)
        # The index records the mtime after the index directory exists. Read it before the listing, so a rig
        # added during the listing makes the index stale.
        bank_mtime_ns = os.stat(path).st_mtime_ns
        try:
            with open(index_path) as index_file:
                index = json.load(index_file)
            rigs = index["rigs"]
            if not isinstance(rigs, dict) or not all(
                isinstance(cameras, list) and all(isinstance(camera, str) for camera in cameras)
                for cameras in rigs.values()
            ):
                raise ValueError("'rigs' is not a mapping of rig IDs to camera ID lists")
            if index["bank_mtime_ns"] == bank_mtime_ns:
                return rigs
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning(f"EgocarRigBank: ignoring the unreadable hood index {index_path}: {error}")

        start = time.perf_counter()
        with os.scandir(path) as entries:
            rig_entries = [entry for entry in entries if entry.name != INDEX_DIRNAME and entry.is_dir()]
        rig_cameras = {entry.name: _list_hood_cameras(entry.path) for entry in rig_entries}
        logger.info(
            f"EgocarRigBank: listed {len(rig_cameras)} rigs with {sum(map(len, rig_cameras.values()))} hoods in "
            f"{path} in {time.perf_counter() - start:.1f} s."
        )

        if bank_age_ns < INDEX_MIN_BANK_AGE_NS:
            logger.info(f"EgocarRigBank: {path} changed just before the listing; not writing the hood index.")
            return rig_cameras
        temp_path = None
        try:
            # Write and rename, so a reader never sees a partial index; concurrent writers replace whole files.
            fd, temp_path = tempfile.mkstemp(dir=index_dir, prefix=f".{INDEX_FILENAME}.", suffix=".tmp")
            with os.fdopen(fd, "w") as index_file:
                json.dump({"bank_mtime_ns": bank_mtime_ns, "rigs": rig_cameras}, index_file)
            os.chmod(temp_path, 0o644)
            os.replace(temp_path, index_path)
        except OSError as error:
            logger.warning(
                f"EgocarRigBank: cannot write the hood index {index_path}; the next process lists again: {error}"
            )
            if temp_path is not None:
                with contextlib.suppress(OSError):
                    os.remove(temp_path)
        return rig_cameras

    @staticmethod
    def _load_resized_hood(
        hood: EgocarHood, size: tuple[int, int], device: torch.device, crop_anchor: CropAnchor | None = None
    ) -> torch.Tensor:
        logger.info(f"EgocarHood: decoding {hood.path} at {size} on {device}.")
        hood_rgba = hood.load()
        if crop_anchor is not None:
            height, width = size
            transform = ImageResolutionTransform.cover_and_crop(
                (hood_rgba.shape[2], hood_rgba.shape[1]), (width, height), crop_anchor
            )
            cover_width, cover_height = transform.resized_pre_crop_resolution
            offset_x, offset_y = transform.image_domain_offset
            if hood_rgba.shape[1:3] != (cover_height, cover_width):
                hood_rgba = resize(hood_rgba, [cover_height, cover_width], interpolation=InterpolationMode.BILINEAR)
            hood_rgba = hood_rgba[:, offset_y : offset_y + height, offset_x : offset_x + width]
        elif hood_rgba.shape[1:3] != size:
            hood_rgba = resize(hood_rgba, list(size), interpolation=InterpolationMode.BILINEAR)
        return hood_rgba.to(device)

    def overlay_on_image(
        self, hood: EgocarHood, rendered_image: torch.Tensor, crop_anchor: CropAnchor | None = None
    ) -> torch.Tensor:
        """
        Overlay the egocar hood on a rendered image.

        Args:
            hood: A hood from this bank, usually from `select_from_request`.
            rendered_image: (H, W, C), RGB, floating point in [0, 1]
            crop_anchor: Crop the hood with the render's anchor instead of stretching it.

        Returns:
            (H, W, C), RGB, floating point in [0, 1]
        """
        height, width = rendered_image.shape[0:2]
        hood_rgba = self._resized_hood(hood, (height, width), rendered_image.device, crop_anchor)
        hood_rgb = rearrange(hood_rgba[:3], "c h w -> h w c")
        mask = hood_rgba[3].unsqueeze(-1)  # (h, w, 1)

        return rendered_image * (1 - mask) + hood_rgb * mask

    def _log_mask_selection_once(self, request: RGBRenderRequest, hood: Optional[EgocarHood]) -> None:
        render_camera_logical_id = request.camera_intrinsics.logical_id or request.ego_mask_id.camera_logical_id
        if not render_camera_logical_id:
            render_camera_logical_id = "<unspecified>"

        requested_rig_id = request.ego_mask_id.rig_config_id
        requested_camera_logical_id = request.ego_mask_id.camera_logical_id
        log_key = (
            render_camera_logical_id,
            requested_rig_id,
            requested_camera_logical_id,
            request.insert_ego_mask,
        )
        if log_key in self._logged_mask_selection_keys:
            return
        self._logged_mask_selection_keys.add(log_key)

        if not request.insert_ego_mask:
            logger.info(
                f"New logical camera id '{render_camera_logical_id}' requested no ego mask; rendering without ego mask."
            )
            return

        requested_mask = f"rig_config_id='{requested_rig_id}', camera_logical_id='{requested_camera_logical_id}'"
        if hood is None:
            logger.info(
                f"New logical camera id '{render_camera_logical_id}' requested ego mask {requested_mask}; "
                "no matching mask was found."
            )
            return

        logger.info(
            f"New logical camera id '{render_camera_logical_id}' using ego mask "
            f"rig_config_id='{hood.rig_id}', camera_logical_id='{hood.camera_logical_id}' "
            f"(requested {requested_mask})."
        )

    def select_from_request(self, request: RGBRenderRequest | CameraRenderRequest) -> Optional[EgocarHood]:
        if not request.insert_ego_mask:
            self._log_mask_selection_once(request, None)
            return None

        if isinstance(request, CameraRenderRequest):
            products = list(request.render_products) or [CameraRenderProduct.CAMERA_RENDER_PRODUCT_COLOR]
            if CameraRenderProduct.CAMERA_RENDER_PRODUCT_COLOR not in products:
                return None

        rig = self.get_rig(request.ego_mask_id.rig_config_id)
        if rig is None:
            self._log_mask_selection_once(request, None)
            raise KeyError(f"No egocar rig found for config ID {request.ego_mask_id.rig_config_id=}")

        hood = rig.get(request.ego_mask_id.camera_logical_id)
        self._log_mask_selection_once(request, hood)
        if hood is None:
            raise KeyError(
                "No egocar hood found for "
                f"{request.ego_mask_id.rig_config_id=} and {request.ego_mask_id.camera_logical_id=}"
            )
        return hood
