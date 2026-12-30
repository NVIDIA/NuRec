# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify native streaming type interoperability and mapped archive selection."""

import os

import numpy as np
import pytest
import tensorrt as trt

from nurec.libs.ray_utils.interface import ray_utils
from nurec.libs.trt_engine_pack._trt_engine_pack import MappedView, TensorRTReader
from nurec.libs.trt_engine_pack.pack_engines import pack


@pytest.mark.parametrize("supplemental", [False, True])
def test_native_reader_interoperates_with_tensorrt(tmp_path, supplemental):
    original = bytes(range(256)) * 256
    source = tmp_path / "sample.engine"
    source.write_bytes(original)
    native = tmp_path / "native.trtpack"
    pack(native, [source])
    bases = []
    if supplemental:
        bases = [str(native)]
        native = tmp_path / "supplement.trtpack"
        pack(native, [source], bases=bases)
    if os.name != "nt" and os.sysconf("SC_PAGE_SIZE") not in (4096, 65536):
        with pytest.raises(RuntimeError, match="4 KiB"):
            TensorRTReader(str(native), source.name, bases)
        return
    reader = TensorRTReader(str(native), source.name, bases)
    assert bytes(memoryview(MappedView(str(native), source.name, bases))) == original
    if supplemental:
        with pytest.raises(RuntimeError, match="dependency"):
            TensorRTReader(str(native), source.name)
    # Exercise the default-ABI numpyeigen binding alongside the ABI-v4 TRT reader.
    rays = ray_utils._initCamRays(
        np.array([[0.5, 0.5, 1, 1]], dtype=np.float32), np.zeros((1, 7), dtype=np.float32), 1, 1, "Pinhole"
    )
    np.testing.assert_array_equal(rays, np.array([0.5, 0.5, 0, 0, 1], dtype=np.float32), strict=True)
    assert trt.IStreamReaderV2.seek(reader, 0, trt.SeekPosition.SET)
    assert not trt.IStreamReaderV2.seek(reader, -1, trt.SeekPosition.SET)
    assert trt.IStreamReaderV2.seek(reader, 0, trt.SeekPosition.END)
    assert not trt.IStreamReaderV2.seek(reader, 1, trt.SeekPosition.END)
    assert reader.read_calls == reader.device_reads == 0
    with pytest.raises(RuntimeError, match="missing"):
        TensorRTReader(str(native), "missing.engine", bases)
