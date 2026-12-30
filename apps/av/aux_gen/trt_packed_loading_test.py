# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real native-stream initialization and inference must match the original plan."""

import hashlib
import platform

from pathlib import Path

import numpy as np
import pytest
import tensorrt as trt  # type: ignore[import-not-found, import-untyped]
import torch

from mmseg.trt import Mask2formerInferencer  # type: ignore[import-not-found]
from mmseg.trt.trt_inferencer import TRTInferencer  # type: ignore[import-not-found]
from python.runfiles import runfiles

from apps.av.aux_gen.trt_engine_selection import TRT_ENGINE_SHA256, select_trt_pack
from nurec.libs.trt_engine_pack import PackedEngine
from nurec.libs.trt_engine_pack._trt_engine_pack import MappedView
from nurec.libs.trt_engine_pack.pack_engines import pack


class Inferencer(TRTInferencer):
    def infer(self, imgs=None, scales=None):
        tensors, outputs = {}, []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                assert self.context.set_input_shape(name, (1, 3, 256, 256))
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
            tensors[name] = torch.zeros(tuple(self.context.get_tensor_shape(name)), dtype=dtype, device="cuda")
            assert self.context.set_tensor_address(name, tensors[name].data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs.append(tensors[name])
        assert self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    __del__ = Mask2formerInferencer.__del__


def test_packed_initialization_and_outputs_match_original(tmp_path):
    cpu = platform.machine()
    sm = ".".join(map(str, torch.cuda.get_device_capability()))
    selected = select_trt_pack(sm, cpu, gpu_name=torch.cuda.get_device_name())
    if selected is None:
        pytest.skip("GPU has no TensorRT path")
    name, runfile, _ = selected
    resolver = runfiles.Create()
    packed = resolver.Rlocation(runfile)
    assert packed
    expected_sha = TRT_ENGINE_SHA256[name]
    original = tmp_path / name
    # The recorded source digest independently establishes exact original bytes.
    with memoryview(MappedView(packed, name)) as view:
        assert view.readonly and hashlib.sha256(view).hexdigest() == expected_sha
        with original.open("xb") as destination:
            destination.write(view)
        buffered = Inferencer(view)
        buffered_outputs = [tensor.cpu() for tensor in buffered.infer()]
        del buffered
    ordinary = Inferencer(str(original))
    expected = [tensor.cpu() for tensor in ordinary.infer()]
    del ordinary
    assert all(torch.equal(a, b) for a, b in zip(buffered_outputs, expected, strict=True))
    supplement = tmp_path / "supplement.trtpack"
    stats = pack(supplement, [original], bases=[Path(packed)])
    assert stats["stored_chunk_bytes"] == 0 and stats["external_chunk_bytes"] > 0
    for source in (PackedEngine(Path(packed), name), PackedEngine(supplement, name, (Path(packed),))):
        native = Inferencer(source.open_reader())
        actual = native.infer()
        assert len(actual) == len(expected) == 2
        assert {
            native.engine.get_tensor_name(i)
            for i in range(native.engine.num_io_tensors)
            if native.engine.get_tensor_mode(native.engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        } == {"seg_logits_lowres", "backbone_feats"}
        assert all(torch.equal(a.cpu(), b) for a, b in zip(actual, expected, strict=True))
        assert native._engine_source.read_calls > 0 and native._engine_source.device_reads > 0
        del native
