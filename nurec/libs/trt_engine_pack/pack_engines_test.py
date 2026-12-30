# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact reconstruction, shifted-region reuse, and archive failure contracts."""

import contextlib
import hashlib
import io
import os
import random
import struct
import subprocess
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from nurec.libs.trt_engine_pack.pack_engines import pack, pack_by_arch, read_index, restore


class EnginePackTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "engines.trtpack"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def make_pack(self):
        shared = random.Random(7).randbytes(256 * 1024)
        self.originals = {"a.engine": shared, "b.engine": b"shifted header" + shared + b"tail", "empty.engine": b""}
        for name, data in self.originals.items():
            (self.root / name).write_bytes(data)
        return pack(self.archive, [self.root], average=16384)

    def test_shifted_shared_regions_and_exact_roundtrip(self):
        result = self.make_pack()
        # The shifted copy must reuse at least three quarters of the shared payload.
        self.assertGreater(result["deduplicated_bytes"], 3 * len(self.originals["a.engine"]) // 4)
        restore(self.archive)  # Verification needs no output directory.
        output = self.root / "all"
        restore(self.archive, output)
        self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, self.originals)
        restore(self.archive, self.root / "selected", ["b.engine"])
        self.assertEqual([p.name for p in (self.root / "selected").iterdir()], ["b.engine"])
        self.assertEqual((self.root / "selected/b.engine").read_bytes(), self.originals["b.engine"])

    def test_incremental_add_remove_and_rechunk_match_scratch(self):
        self.make_pack()  # A previous archive with a different average chunk size.
        extra = self.root / "extra.engine"
        extra.write_bytes(b"shift" + self.originals["a.engine"])
        inputs = [self.root / name for name in self.originals]
        scratch, incremental = self.root / "scratch.trtpack", self.root / "incremental.trtpack"
        pack(scratch, [*inputs, extra], primary_engine="b.engine")
        pack(incremental, [extra, self.archive], primary_engine="b.engine")
        self.assertEqual(scratch.read_bytes(), incremental.read_bytes())
        removed, original = self.root / "removed.trtpack", self.root / "original.trtpack"
        pack(removed, [incremental], primary_engine="b.engine", exclude_engines=[extra.name])
        pack(original, inputs, primary_engine="b.engine")
        self.assertEqual(removed.read_bytes(), original.read_bytes())
        restore(removed, self.root / "restored")
        self.assertEqual({p.name: p.read_bytes() for p in (self.root / "restored").iterdir()}, self.originals)
        for selection in (
            {"engines": ["unknown.engine"]},
            {"exclude_engines": ["unknown.engine"]},
            {"exclude_engines": list(self.originals)},
        ):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                pack(self.root / "invalid.trtpack", [original], **selection)
            self.assertFalse((self.root / "invalid.trtpack").exists())

    def test_supplement_reuses_multiple_bases_and_merges_to_standalone(self):
        self.make_pack()
        second = self.root / "second.engine"
        second.write_bytes(random.Random(8).randbytes(128 * 1024))
        base2 = self.root / "second.trtpack"
        pack(base2, [second], average=16384)
        plan = self.root / "extra.engine"
        plan.write_bytes(b"header" + self.originals["a.engine"] + second.read_bytes() + b"tail")
        supplement = self.root / "supplement.trtpack"
        bases = [self.archive, base2]
        result = pack(supplement, [plan], average=16384, bases=bases)
        self.assertGreater(result["external_chunk_bytes"], plan.stat().st_size * 3 // 4)
        checker = os.environ["PACKED_ENGINE_READER_CHECK"]
        for dependencies in (bases, bases[::-1]):
            restore(supplement, bases=dependencies)
            subprocess.run([checker, str(supplement), plan.name, str(plan), *map(str, dependencies)], check=True)
        for dependencies in ([], bases[:1]):
            with self.assertRaisesRegex(ValueError, "dependency"):
                restore(supplement, bases=dependencies)
            result = subprocess.run(
                [checker, str(supplement), plan.name, str(plan), *map(str, dependencies)], capture_output=True
            )
            self.assertNotEqual(result.returncode, 0)
        merged, raw = self.root / "merged.trtpack", self.root / "raw.trtpack"
        pack(merged, [supplement, *bases])
        pack(raw, [self.root / name for name in self.originals] + [plan, second])
        self.assertEqual(merged.read_bytes(), raw.read_bytes())
        with base2.open("rb") as source:
            _, chunks, _ = read_index(source)
        with supplement.open("rb") as source:
            _, referenced, _ = read_index(source)
        shared = next(sha for sha in chunks if sha in referenced and not referenced[sha].offset)
        with base2.open("r+b") as source:
            source.seek(chunks[shared].offset)
            source.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            restore(supplement, bases=bases)
        with self.assertRaisesRegex(ValueError, "Corrupt dependency"):
            pack(self.root / "bad.trtpack", [plan], average=16384, bases=bases)

    def test_existing_files_and_archives_survive(self):
        self.make_pack()
        before = self.archive.read_bytes()
        with self.assertRaises(FileExistsError):
            pack(self.archive, [self.root])
        self.assertEqual(self.archive.read_bytes(), before)
        output = self.root / "existing"
        output.mkdir()
        existing = output / "b.engine"
        existing.write_bytes(b"user work")
        with self.assertRaises(FileExistsError):
            restore(self.archive, output)
        self.assertEqual(list(output.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"user work")

    def test_invalid_requests_create_no_archive(self):
        for inputs, average in [([], 4096), ([self.root / "missing.engine"], 4096), ([self.root], 4096), ([], 12345)]:
            with self.subTest(inputs=inputs, average=average), self.assertRaises(ValueError):
                pack(self.archive, inputs, average)
            self.assertFalse(self.archive.exists())
        self.make_pack()
        other = self.root / "other"
        other.mkdir()
        (other / "a.engine").write_bytes(b"different")
        with self.assertRaises(ValueError):
            pack(self.root / "duplicates.pack", [self.root / "a.engine", other / "a.engine"])
        self.assertFalse((self.root / "duplicates.pack").exists())
        with self.assertRaises(ValueError):
            restore(self.archive, self.root / "unknown", ["unknown.engine"])
        self.assertFalse((self.root / "unknown").exists())

    def test_corrupt_chunks_and_manifests_are_rejected(self):
        self.make_pack()
        original = self.archive.read_bytes()
        # Independent wire offsets: magic/counts header, name length/name, then
        # engine size/digest/phase/references. Keep the fixture a.engine first.
        name_start = 32 + 8
        file_size = name_start + len("a.engine")
        digest = file_size + 8
        phase = digest + 32
        references = phase + 16
        chunk_count = struct.unpack_from("<Q", original, 16)[0]
        first_chunk = references + 8 * struct.unpack_from("<Q", original, phase + 8)[0]
        for _ in range(2):
            offset = first_chunk
            name_size = struct.unpack_from("<Q", original, offset)[0]
            count_offset = offset + 8 + name_size + 8 + 32 + 8
            first_chunk = count_offset + 8 + 8 * struct.unpack_from("<Q", original, count_offset)[0]
        payload = struct.unpack_from("<Q", original, first_chunk)[0]
        mutations = [
            (0, b"NOTPACK!"),  # Unsupported / incomplete archive.
            (24, struct.pack("<Q", len(original) + 1)),
            (payload, bytes([original[payload] ^ 1])),
            (first_chunk + 8, struct.pack("<Q", 1)),
            (digest, bytes(32)),
            (file_size, struct.pack("<Q", len(self.originals["a.engine"]) + 1)),
            (phase, struct.pack("<Q", 65536)),
            (references, struct.pack("<Q", chunk_count)),
        ]
        for offset, replacement in mutations:
            with self.subTest(offset=offset, replacement=replacement[:8]):
                damaged = self.root / "damaged.trtpack"
                data = bytearray(original)
                data[offset : offset + len(replacement)] = replacement
                damaged.write_bytes(data)
                with self.assertRaises(ValueError):
                    restore(damaged)
        damaged.write_bytes(original[:-1])
        with self.assertRaises(ValueError):
            restore(damaged)

    def test_archive_paths_cannot_escape_output(self):
        self.make_pack()
        original = self.archive.read_bytes()
        output = self.root / "invalid-name"
        for name in (b"../x.eng", b"\0.engine"):
            data = bytearray(original)
            data[40:48] = name  # First filename follows the header and its eight-byte length.
            damaged = self.root / "bad-name.trtpack"
            damaged.write_bytes(data)
            with self.assertRaises(ValueError):
                restore(damaged, output)
            self.assertFalse(output.exists())
        self.assertFalse((self.root / "x.eng").exists())

    def test_native_primary_selection_and_reader(self):
        self.make_pack()
        native = self.root / "primary.trtpack"
        with self.assertRaises(ValueError):
            pack(native, [self.root / name for name in self.originals], primary_engine="missing.engine")
        self.assertFalse(native.exists())
        result = pack(native, [self.root / name for name in self.originals], average=16384, primary_engine="b.engine")
        self.assertEqual((result["format"], result["engines"]), ("TRTPACK", 3))
        with native.open("rb") as source:
            self.assertEqual(source.read(8), b"TRTPACK\0")
        # Golden output from the previous writer; pins the existing wire layout.
        self.assertEqual(
            hashlib.sha256(native.read_bytes()).hexdigest(),
            "816f72ea038cfb4b6ec79818f9cd4663c998efea0f49b4a5046ed950e1e5c004",
        )
        restore(native)
        checker = os.environ.get("PACKED_ENGINE_READER_CHECK")
        self.assertTrue(checker, "The independent C++ reader must be a test dependency")
        for name, data in self.originals.items():
            if data:
                result = subprocess.run(
                    [checker, str(native), name, str(self.root / name)], check=True, capture_output=True, text=True
                )
                if name == "b.engine":
                    self.assertRegex(result.stdout, r"VIEW mapped=[1-9][0-9]* ")

    def test_changed_source_keeps_output_incomplete(self):
        from fastcdc import fastcdc

        source = self.root / "mutable.engine"
        source.write_bytes(b"pinned" * 800)

        def change_after_indexing(*args, **kwargs):
            yield from fastcdc(*args, **kwargs)
            with source.open("r+b") as destination:
                destination.write(b"x")

        with patch("fastcdc.fastcdc", change_after_indexing), self.assertRaisesRegex(ValueError, "Source changed"):
            pack(self.archive, [source])
        self.assertNotEqual(self.archive.read_bytes()[:8], b"TRTPACK\0")
        with self.assertRaises(ValueError):
            restore(self.archive)


class ArchitecturePackTest(unittest.TestCase):
    def test_two_native_archives_and_rejected_ambiguous_inputs(self):
        with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
            root = Path(scratch)
            names = ["sm86.samecc.x86_64.engine", "sm86.A40.x86_64.engine", "sm103.samecc.aarch64.engine"]
            for name in names:
                (root / name).write_bytes(random.Random(7).randbytes(32768))
            output = root / "split"
            for invalid in ["unknown.engine", "x86_64.aarch64.engine"]:
                path = root / invalid
                path.write_bytes(b"invalid")
                with self.assertRaises(ValueError):
                    pack_by_arch(output, [root / n for n in names] + [path])
                self.assertFalse(output.exists())
            for inputs, primary in [
                ([root / names[0]], []),
                ([root / n for n in names], ["missing.engine"]),
                ([root / n for n in names], names[:2]),
            ]:
                with self.assertRaises(ValueError):
                    pack_by_arch(output, inputs, primary_engines=primary)
                self.assertFalse(output.exists())
            result = pack_by_arch(output, [root / n for n in names], primary_engines=[names[1]])
            self.assertEqual({p.name for p in output.iterdir()}, {f"nre-aux-{arch}.trtpack" for arch in result})
            self.assertEqual(result["x86_64"]["engine_names"], sorted(names[:2]))
            self.assertEqual(result["aarch64"]["engine_names"], names[2:])
            checker = os.environ["PACKED_ENGINE_READER_CHECK"]
            for arch, stats in result.items():
                for name in stats["engine_names"]:
                    subprocess.run(
                        [checker, str(output / f"nre-aux-{arch}.trtpack"), name, str(root / name)], check=True
                    )
            with self.assertRaises(FileExistsError):
                pack_by_arch(output, [root / n for n in names])


if __name__ == "__main__":
    unittest.main()
