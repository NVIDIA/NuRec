# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one inventory check compares both shipped archives with the shared manifest."""

import hashlib

from pathlib import Path

from python.runfiles import runfiles

from apps.av.aux_gen.trt_engine_selection import (
    SAME_SM_VALIDATED_GPUS,
    TRT_PACK_MANIFEST,
    TRT_PACK_MANIFEST_PATH,
    TRT_PACKS,
    TRT_PRIMARY_ENGINES,
    engine_filename,
    select_trt_pack,
)
from nurec.libs.trt_engine_pack.pack_engines import read_index, restore


def test_current_packs_match_manifest():
    text = TRT_PACK_MANIFEST_PATH.read_text()
    assert "https://" not in text and "registry_url" not in TRT_PACK_MANIFEST
    resolver = runfiles.Create()
    for arch, spec in TRT_PACK_MANIFEST["packs"].items():
        location = resolver.Rlocation(f"trt_engine_pack_{arch}/file/{TRT_PACKS[arch]}")
        assert location, arch
        with Path(location).open("rb") as source:
            engines, _, _ = read_index(source)
            expected = {engine_filename(entry, arch): entry["sha256"] for entry in spec["engines"]}
            assert len(expected) == len(spec["engines"]) == len(engines)
            assert {engine.name: engine.sha256.hex() for engine in engines} == expected
            assert sum(entry.get("primary", False) for entry in spec["engines"]) == 1
            assert engines[0].name == TRT_PRIMARY_ENGINES[arch]
            for entry in spec["engines"]:
                assert text.count("--engine " + engine_filename(entry, arch)) == 1
                sm = entry.get("sm", "99.0")
                validated = next(iter(SAME_SM_VALIDATED_GPUS.get(sm, ())), None)
                gpu = "NVIDIA " + entry["gpu"] if "gpu" in entry else validated
                selected = select_trt_pack(sm, arch, gpu, backend_available=lambda: True)
                assert selected and selected[0] == engine_filename(entry, arch)

            source.seek(0)
            digest = hashlib.sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
            assert digest.hexdigest() == spec["sha256"], arch
        # Reconstruct every logical plan and verify its complete pinned SHA, without writing files.
        restore(location)
