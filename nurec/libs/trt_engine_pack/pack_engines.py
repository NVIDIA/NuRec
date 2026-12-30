# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.10"
# dependencies = ["fastcdc==1.7.0"]
# ///
"""Write and verify uncompressed TRTPACK archives with shared content-defined chunks.

Only chunk metadata is kept in memory. Source plans must remain unchanged while
packing; each unique chunk is checked again when copied into the final archive.
"""

import argparse
import collections
import hashlib
import json
import os
import struct

from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path


MAGIC = b"TRTPACK\0"
SHA256_BYTES = hashlib.sha256().digest_size
WORD = struct.Struct("<Q")
HEADER = struct.Struct("<8sQQQ")
ENGINE_RECORD = struct.Struct(f"<Q{SHA256_BYTES}sQQ")  # Size, digest, page phase, reference count.
CHUNK_RECORD = struct.Struct(f"<QQ{SHA256_BYTES}s")  # Payload offset, size, digest.
INDEX_ALIGNMENT_BYTES = 64
PAGE_ALIGNMENT_BYTES = 64 * 1024  # Compatible with Linux pages and Windows allocation granularity.
DEFAULT_AVERAGE_CHUNK_BYTES = 64 * 1024
MIN_AVERAGE_CHUNK_BYTES = 4 * 1024
MAX_AVERAGE_CHUNK_BYTES = 1024 * 1024
FASTCDC_MAX_CHUNK_FACTOR = 8
FASTCDC_LOOKAHEAD_BYTES = 64 * 1024  # FastCDC 1.7.0 reads at least this many bytes.
MAX_CHUNK_BYTES = FASTCDC_MAX_CHUNK_FACTOR * MAX_AVERAGE_CHUNK_BYTES
CPU_ARCHITECTURES = ("x86_64", "aarch64")


@dataclass(frozen=True)
class Engine:
    name: str
    size: int
    sha256: bytes
    chunks: tuple[bytes, ...]
    phase: int = 0


@dataclass(frozen=True)
class Chunk:
    offset: int  # Zero in an archive denotes content supplied by a base pack.
    size: int
    path: Path | None = None


def safe_name(name):
    """Return a basename-only ``name`` or reject paths and unsafe engine names."""
    if not isinstance(name, str) or name in ("", ".", "..") or any(c in name for c in ("/", "\\", ":", "\0")):
        raise ValueError(f"Invalid engine filename: {name!r}")
    return name


def input_paths(inputs):
    """Expand file/directory ``inputs`` into sorted plan/shard paths, nonrecursively.

    Raises ValueError for missing files or an empty input inventory.
    """
    paths = sorted(
        path
        for arg in inputs
        for path in (
            [p for pattern in ("*.engine", "*.trtpack") for p in Path(arg).glob(pattern)]
            if Path(arg).is_dir()
            else [Path(arg)]
        )
    )
    if not paths:
        raise ValueError("No engine files or native shards supplied")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Not a file: {path}")
    return paths


def validate_average_chunk_size(average):
    """Reject ``average`` unless it is a supported power-of-two chunk size in bytes."""
    if not MIN_AVERAGE_CHUNK_BYTES <= average <= MAX_AVERAGE_CHUNK_BYTES or average & (average - 1):
        raise ValueError("Average chunk size must be a power of two from 4096 to 1048576")


def stats(engines, chunks, archive_bytes):
    """Summarize logical ``engines``, unique ``chunks`` and stored ``archive_bytes``."""
    logical = sum(engine.size for engine in engines)
    unique = sum(chunk.size for chunk in chunks.values())
    return dict(
        format="TRTPACK",
        engines=len(engines),
        original_bytes=logical,
        unique_bytes=unique,
        deduplicated_bytes=logical - unique,
        compression="none",
        stored_chunk_bytes=sum(chunk.size for chunk in chunks.values() if chunk.offset),
        external_chunk_bytes=sum(chunk.size for chunk in chunks.values() if not chunk.offset),
        archive_bytes=archive_bytes,
        unique_chunks=len(chunks),
    )


def _canonical_chunks(parts, average):
    """Yield canonical chunks from ``parts`` at the requested ``average`` byte size.

    Each input is (bytes, source Chunk); each output preserves its source ranges.
    Exhausting parts also completes the source engine integrity check.
    """
    from fastcdc import fastcdc  # type: ignore[import-not-found]

    window = max(FASTCDC_LOOKAHEAD_BYTES, FASTCDC_MAX_CHUNK_FACTOR * average)
    buffered, ranges, exhausted = bytearray(), collections.deque(), False
    while True:
        while len(buffered) < window and not exhausted:
            try:
                data, location = next(parts)
            except StopIteration:
                exhausted = True
            else:
                buffered.extend(data)
                ranges.append(location)
        if not buffered:
            return
        chunk = next(iter(fastcdc(bytes(buffered[:window]), avg_size=average, fat=True)))
        remaining, locations = len(chunk.data), []
        while remaining:
            location = ranges.popleft()
            size = min(remaining, location.size)
            locations.append(Chunk(location.offset, size, location.path))
            if size < location.size:
                ranges.appendleft(Chunk(location.offset + size, location.size - size, location.path))
            remaining -= size
        yield chunk.data, tuple(locations)
        del buffered[: len(chunk.data)]


def pack(
    archive, inputs, average=DEFAULT_AVERAGE_CHUNK_BYTES, primary_engine=None, engines=(), exclude_engines=(), bases=()
):
    """Write canonical native bytes from raw plans or any previous native layout.

    Sources must remain unchanged while packing. Input order and prior chunk
    boundaries do not affect the output for the same final settings.

    Args:
        archive: New output path; existing files are never replaced.
        inputs: Raw plan files, existing packs, or nonrecursive directories.
        average: Average content-defined chunk size in bytes, a supported power of two.
        primary_engine: Entry placed first for page layout; None uses name order.
        engines: Complete entry names to keep; empty selects every input entry.
        exclude_engines: Complete entry names to discard after selection.
        bases: Explicit packs whose shared chunks are referenced instead of stored.
            Their bytes must remain immutable while the supplemental pack is used.

    Returns:
        Archive size and deduplication statistics, with byte counts.

    Raises:
        FileExistsError: The output path already exists.
        ValueError: Inputs, selection, metadata or content integrity are invalid.
            A failed write can retain an incomplete archive without finalized magic.
    """
    from fastcdc import fastcdc  # type: ignore[import-not-found]

    validate_average_chunk_size(average)
    paths = input_paths(inputs)
    base_paths = input_paths(bases) if bases else []
    base_chunks = available_chunks(base_paths)
    available = available_chunks([path for path in paths if path.suffix == ".trtpack"])
    available.update(base_chunks)
    if Path(archive).exists():
        raise FileExistsError(archive)
    wanted, excluded = set(engines), set(exclude_engines)
    entries, sources, available_names = [], {}, set()
    for path in paths:
        if path.suffix == ".trtpack":
            with path.open("rb") as source:
                packed_engines, packed_chunks, _ = read_index(source)
                available_names.update(engine.name for engine in packed_engines)
                for engine in packed_engines:
                    if engine.name in excluded or wanted and engine.name not in wanted:
                        continue
                    locations = [resolve_chunk(sha, packed_chunks[sha], available) for sha in engine.chunks]
                    parts = (
                        (data, replace(location, path=location.path or path))
                        for location, data in zip(
                            locations, _verified_chunks(source, engine, packed_chunks, available), strict=True
                        )
                    )
                    references = []
                    for data, locations in _canonical_chunks(parts, average):
                        sha = hashlib.sha256(data).digest()
                        references.append(sha)
                        sources.setdefault(sha, locations)
                    entries.append(replace(engine, chunks=tuple(references)))
            continue
        safe_name(path.name)
        available_names.add(path.name)
        if path.name in excluded or wanted and path.name not in wanted:
            continue
        digest, references, size = hashlib.sha256(), [], 0
        for chunk in fastcdc(str(path), avg_size=average, fat=True) if path.stat().st_size else ():
            data = chunk.data
            if not 0 < len(data) <= MAX_CHUNK_BYTES:
                raise ValueError("FastCDC returned an invalid chunk size")
            sha = hashlib.sha256(data).digest()
            digest.update(data)
            size += len(data)
            references.append(sha)
            sources.setdefault(sha, (Chunk(chunk.offset, len(data), path),))
        entries.append(Engine(path.name, size, digest.digest(), tuple(references)))
        print(f"Indexed {path.name}: {size:,} bytes", flush=True)
    if wanted - available_names or excluded - available_names:
        raise ValueError(f"Unknown engines: {sorted((wanted | excluded) - available_names)}")
    if not entries:
        raise ValueError("No engines selected")
    engines = entries
    names = [engine.name for engine in engines]
    if len(set(names)) != len(names):
        raise ValueError("Engine basenames must be unique")
    if primary_engine is not None and primary_engine not in names:
        raise ValueError("Unknown primary engine")
    engines.sort(key=lambda engine: (engine.name != primary_engine, engine.name))
    phases = {sha: chunk.offset % PAGE_ALIGNMENT_BYTES for sha, chunk in base_chunks.items() if sha in sources}
    order, ordered = [], set()
    for index, engine in enumerate(engines):
        position, votes = 0, collections.Counter()
        for sha in engine.chunks:
            if sha in phases:
                votes[(phases[sha] - position) % PAGE_ALIGNMENT_BYTES] += sum(part.size for part in sources[sha])
            position += sum(part.size for part in sources[sha])
        phase = votes.most_common(1)[0][0] if votes else 0
        engines[index] = replace(engine, phase=phase)
        position = 0
        for sha in engine.chunks:
            if sha not in phases:
                phases[sha] = (position + phase) % PAGE_ALIGNMENT_BYTES
            if sha not in ordered:
                order.append(sha)
                ordered.add(sha)
            position += sum(part.size for part in sources[sha])
    ids = {sha: index for index, sha in enumerate(order)}
    manifest = bytearray()
    for engine in engines:
        name = engine.name.encode("utf-8")
        manifest += WORD.pack(len(name)) + name
        manifest += ENGINE_RECORD.pack(engine.size, engine.sha256, engine.phase, len(engine.chunks))
        manifest += b"".join(WORD.pack(ids[sha]) for sha in engine.chunks)
    index_end = HEADER.size + len(manifest) + CHUNK_RECORD.size * len(order)
    payload = (index_end + INDEX_ALIGNMENT_BYTES - 1) // INDEX_ALIGNMENT_BYTES * INDEX_ALIGNMENT_BYTES
    cursor, chunks = payload, {}
    for sha in order:
        if sha in base_chunks:
            size = sum(part.size for part in sources[sha])
            if size != base_chunks[sha].size:
                raise ValueError("Conflicting base chunk size")
            chunks[sha] = Chunk(0, size)
            continue
        cursor += (phases[sha] - cursor) % PAGE_ALIGNMENT_BYTES
        chunks[sha] = Chunk(cursor, sum(part.size for part in sources[sha]))
        cursor += chunks[sha].size
    with Path(archive).open("xb") as destination, ExitStack() as stack:
        handles = {path: stack.enter_context(path.open("rb")) for path in set(paths + base_paths)}
        destination.write(bytes(HEADER.size))  # Incomplete until every source chunk has been verified and written.
        destination.write(manifest)
        for sha, chunk in chunks.items():
            destination.write(CHUNK_RECORD.pack(chunk.offset, chunk.size, sha))
        destination.write(bytes(payload - destination.tell()))
        for sha, chunk in chunks.items():
            pieces = []
            for location in sources[sha]:
                source = handles[location.path]
                source.seek(location.offset)
                pieces.append(source.read(location.size))
            data = b"".join(pieces)
            if len(data) != chunk.size or hashlib.sha256(data).digest() != sha:
                raise ValueError("Source changed while packing")
            if chunk.offset:
                destination.write(bytes(chunk.offset - destination.tell()))
                destination.write(data)
            else:
                base_chunk = base_chunks[sha]
                dependency = handles[base_chunk.path]
                dependency.seek(base_chunk.offset)
                shared = dependency.read(base_chunk.size)
                if len(shared) != chunk.size or hashlib.sha256(shared).digest() != sha:
                    raise ValueError("Corrupt dependency chunk while packing")
        destination.seek(0)
        destination.write(HEADER.pack(MAGIC, len(engines), len(chunks), payload))
    return stats(engines, chunks, cursor)


def read_index(source):
    """Read native metadata from open binary ``source`` positioned at byte zero.

    Returns (engine entries, digest-to-chunk mapping, archive byte size). Raises
    ValueError for invalid bounds/names/references. Payload integrity is checked
    by restore; this function only reads the index. Offset-zero chunks are external
    references whose digest and size must be resolved against supplied base packs.
    """
    file_size = os.fstat(source.fileno()).st_size

    def read(size, end):
        if size > end - source.tell():
            raise ValueError("Truncated native archive")
        data = source.read(size)
        if len(data) != size:
            raise ValueError("Truncated native archive")
        return data

    magic, engine_count, chunk_count, payload = HEADER.unpack(read(HEADER.size, file_size))
    if magic != MAGIC or not HEADER.size <= payload <= file_size:
        raise ValueError("Invalid native archive header")
    records = []
    for _ in range(engine_count):
        name_size = WORD.unpack(read(WORD.size, payload))[0]
        name = safe_name(read(name_size, payload).decode("utf-8"))
        size, sha, phase, count = ENGINE_RECORD.unpack(read(ENGINE_RECORD.size, payload))
        if phase >= PAGE_ALIGNMENT_BYTES or count > (payload - source.tell()) // WORD.size:
            raise ValueError("Invalid native engine manifest")
        refs = tuple(WORD.unpack(read(WORD.size, payload))[0] for _ in range(count))
        records.append((Engine(name, size, sha, (), phase), refs))
    chunks = {}
    for _ in range(chunk_count):
        offset, size, sha = CHUNK_RECORD.unpack(read(CHUNK_RECORD.size, payload))
        if (
            not 0 < size <= MAX_CHUNK_BYTES
            or offset
            and (not payload <= offset <= file_size or size > file_size - offset)
            or sha in chunks
        ):
            raise ValueError("Invalid native chunk bounds or digest")
        chunks[sha] = Chunk(offset, size)
    hashes, engines = list(chunks), []
    for engine, refs in records:
        if any(index >= len(hashes) for index in refs):
            raise ValueError("Invalid native chunk reference")
        engine = replace(engine, chunks=tuple(hashes[index] for index in refs))
        if sum(chunks[sha].size for sha in engine.chunks) != engine.size:
            raise ValueError("Invalid native engine size")
        engines.append(engine)
    if len({engine.name for engine in engines}) != len(engines):
        raise ValueError("Duplicate engine names")
    return engines, chunks, file_size


def available_chunks(paths):
    """Index local chunks of explicitly supplied archives by content identity."""
    chunks = {}
    for path in sorted(set(map(Path, paths))):
        with path.open("rb") as source:
            _, indexed, _ = read_index(source)
        for sha, chunk in indexed.items():
            if chunk.offset:
                if sha in chunks and chunks[sha].size != chunk.size:
                    raise ValueError("Conflicting dependency chunk size")
                chunks.setdefault(sha, replace(chunk, path=path))
    return chunks


def resolve_chunk(sha, chunk, available):
    """Resolve an external reference against explicitly supplied content."""
    if chunk.offset:
        return chunk
    resolved = available.get(sha)
    if resolved is None or resolved.size != chunk.size:
        raise ValueError("Missing or mismatched dependency chunk")
    return resolved


def _verified_chunks(source, engine, chunks, available=None):
    """Yield verified engine bytes from the archive and its explicit dependencies."""
    digest = hashlib.sha256()
    with ExitStack() as stack:
        handles = {None: source}
        for sha in engine.chunks:
            chunk = resolve_chunk(sha, chunks[sha], available or {})
            if chunk.path not in handles:
                handles[chunk.path] = stack.enter_context(chunk.path.open("rb"))
            handle = handles[chunk.path]
            handle.seek(chunk.offset)
            data = handle.read(chunk.size)
            if len(data) != chunk.size or hashlib.sha256(data).digest() != sha:
                raise ValueError(f"Corrupt chunk in {engine.name}")
            digest.update(data)
            yield data
    if digest.digest() != engine.sha256:
        raise ValueError(f"Engine integrity check failed: {engine.name}")


def restore(archive, output=None, engines=(), bases=()):
    """Verify selected plans and optionally extract them without replacing files.

    Args:
        archive: Immutable pack path to verify and optionally extract.
        output: Destination directory, or None for verification without writing.
        engines: Complete entry names to select; empty verifies every entry.
        bases: Explicit packs supplying external chunks by SHA-256 and size.

    Returns:
        Size and deduplication statistics for the complete archive.

    Raises:
        FileExistsError: A selected output filename already exists.
        ValueError: Selection, metadata or content integrity is invalid. Failed
            extraction may retain partial outputs; retry in a new directory.
    """
    available = available_chunks(input_paths(bases)) if bases else {}
    with Path(archive).open("rb") as source:
        files, chunks, file_size = read_index(source)
        wanted = set(engines)
        if wanted - {engine.name for engine in files}:
            raise ValueError(f"Unknown engines: {sorted(wanted - {engine.name for engine in files})}")
        selected = [engine for engine in files if not wanted or engine.name in wanted]
        for engine in selected:
            if output is not None and os.path.lexists(Path(output) / engine.name):
                raise FileExistsError(Path(output) / engine.name)
        if output is not None:
            Path(output).mkdir(parents=True, exist_ok=True)
        for engine in selected:
            with ExitStack() as stack:
                destination = (
                    stack.enter_context((Path(output) / engine.name).open("xb")) if output is not None else None
                )
                for data in _verified_chunks(source, engine, chunks, available):
                    if destination is not None:
                        destination.write(data)
            print(f"Verified {engine.name}: {engine.size:,} bytes", flush=True)
        return stats(files, chunks, file_size)


def pack_by_arch(
    output, inputs, average=DEFAULT_AVERAGE_CHUNK_BYTES, primary_engines=(), engines=(), exclude_engines=()
):
    """Create one archive per supported CPU in a new directory and verify all plans.

    Args:
        output: New directory for the two CPU archives; never replaced.
        inputs: Plan files, packed shards, or nonrecursive directories of either.
        average: Final average chunk size in bytes, as accepted by pack.
        primary_engines: At most one first-layout engine name per CPU.
        engines: Complete entry names to retain; empty keeps all inputs.
        exclude_engines: Complete entry names to remove after selection.

    Returns:
        Per-CPU statistics with generated engine names and archive sizes.

    Raises:
        FileExistsError: The output directory exists.
        ValueError: Either CPU is missing, a shard spans CPUs, or pack rejects an input.
    """
    validate_average_chunk_size(average)
    groups = {arch: [] for arch in CPU_ARCHITECTURES}
    names = {arch: set() for arch in CPU_ARCHITECTURES}
    wanted, excluded, available = set(engines), set(exclude_engines), set()
    for path in input_paths(inputs):
        if path.suffix == ".trtpack":
            with path.open("rb") as source:
                entries, _, _ = read_index(source)
            engine_names = {engine.name for engine in entries}
        else:
            engine_names = {safe_name(path.name)}
        available.update(engine_names)
        engine_names = (engine_names & wanted if wanted else engine_names) - excluded
        if not engine_names:
            continue
        architectures = set()
        for name in engine_names:
            matches = groups.keys() & set(name.split("."))
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one CPU architecture marker: {name}")
            architectures.update(matches)
        if len(architectures) != 1:
            raise ValueError("Each native shard must contain exactly one CPU architecture")
        arch = architectures.pop()
        if names[arch] & engine_names:
            raise ValueError("Engine basenames must be unique")
        names[arch].update(engine_names)
        groups[arch].append(path)
    if wanted - available or excluded - available:
        raise ValueError(f"Unknown engines: {sorted((wanted | excluded) - available)}")
    if any(not paths for paths in groups.values()):
        raise ValueError("Both x86_64 and aarch64 engine inputs are required")
    primaries = {}
    for name in primary_engines:
        matches = [arch for arch in groups if name in names[arch]]
        if len(matches) != 1 or matches[0] in primaries:
            raise ValueError("Select at most one existing primary engine per CPU architecture")
        primaries[matches[0]] = name
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for arch, paths in groups.items():
        native = output / f"nre-aux-{arch}.trtpack"
        result = pack(native, paths, average, primaries.get(arch), engines=names[arch])
        restore(native)
        result["native"] = {key: result[key] for key in ("format", "engines", "archive_bytes")}
        result["engine_names"] = sorted(names[arch])
        results[arch] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("pack")
    create.add_argument("archive", type=Path)
    create.add_argument("inputs", nargs="+", help="Engine files, native shards, or directories containing them")
    create.add_argument("--average-chunk-size", type=int, default=DEFAULT_AVERAGE_CHUNK_BYTES)
    create.add_argument("--primary-engine")
    create.add_argument("--base", type=Path, action="append", default=[], help="Existing pack supplying shared chunks")
    split = commands.add_parser("pack-by-arch", help="Write one uncompressed archive per CPU architecture")
    split.add_argument("output", type=Path)
    split.add_argument("inputs", nargs="+")
    split.add_argument("--average-chunk-size", type=int, default=DEFAULT_AVERAGE_CHUNK_BYTES)
    split.add_argument("--primary-engine", action="append", default=[])
    for sub in (create, split):
        sub.add_argument("--engine", action="append", default=[], help="Keep only these engine entries")
        sub.add_argument("--exclude-engine", action="append", default=[], help="Remove these engine entries")
    for command in ("unpack", "verify", "list"):
        sub = commands.add_parser(command)
        sub.add_argument("archive", type=Path)
        if command == "unpack":
            sub.add_argument("output", type=Path)
        if command != "list":
            sub.add_argument("--engine", action="append", default=[])
        sub.add_argument("--base", type=Path, action="append", default=[], help="Pack supplying external chunks")
    args = parser.parse_args()
    try:
        if args.command == "pack":
            result = pack(
                args.archive,
                args.inputs,
                args.average_chunk_size,
                args.primary_engine,
                args.engine,
                args.exclude_engine,
                bases=args.base,
            )
        elif args.command == "pack-by-arch":
            result = pack_by_arch(
                args.output, args.inputs, args.average_chunk_size, args.primary_engine, args.engine, args.exclude_engine
            )
        elif args.command == "list":
            with args.archive.open("rb") as source:
                engines, chunks, size = read_index(source)
                for engine in sorted(engines, key=lambda engine: engine.name):
                    print(f"{engine.size:>14,}  {engine.sha256.hex()}  {engine.name}")
                result = stats(engines, chunks, size)
        else:
            result = restore(args.archive, getattr(args, "output", None), args.engine, bases=args.base)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
