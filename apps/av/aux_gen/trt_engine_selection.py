# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mask2Former TensorRT packs and engine entries, shared by builds and runtime.

Kept torch-free so the (SM/CPU architecture -> engine) mapping can be unit-tested
in the pre-merge ``build+test`` job. The full TRT-vs-torch accuracy comparison
(``trt_torch_comparison_test.py``) needs a GPU + inference and stays a manual,
on-demand test.
"""

import ctypes
import json
import os
import re

from pathlib import Path
from typing import Callable, Optional

from python.runfiles import runfiles


# Only this manifest declares the required engines and pinned bytes. All runtime
# dispatch tables, filenames and offline source URLs are derived from it.
# Standalone // comments keep layout intent beside the manifest entries.
TRT_PACK_MANIFEST_PATH = Path(__file__).with_name("trt_pack_manifest.jsonc")
TRT_PACK_MANIFEST = json.loads(
    "\n".join(line for line in TRT_PACK_MANIFEST_PATH.read_text().splitlines() if not line.lstrip().startswith("//"))
)


def gpu_identifier(name: str) -> str:
    """Normalize a CUDA GPU ``name`` to its filename-safe manifest identifier."""
    return re.sub(r"[^A-Za-z0-9_-]", "", name.removeprefix("NVIDIA "))


def engine_filename(entry: dict, arch: str) -> str:
    """Derive the serialized-plan filename for manifest ``entry`` and CPU ``arch``."""
    if entry.get("compatibility") == "ampere+":
        selector = "ampereplus"
    else:
        target = gpu_identifier(entry["gpu"]) if "gpu" in entry else "samecc"
        selector = f"sm{entry['sm']}.{target}"
    variant = ".external-attention" if entry.get("attn") == "external" else ""
    return f"{TRT_PACK_MANIFEST['model_prefix']}.{selector}.{arch}.fp16.dynamic{variant}.engine"


def pack_filename(arch: str, engines: list[dict]) -> str:
    """Name the CPU ``arch`` pack from the GPU/SM coverage declared by ``engines``."""
    native = sorted({gpu_identifier(entry["gpu"]) for entry in engines if "gpu" in entry})
    same_sm = sorted(
        {entry["sm"] for entry in engines if "sm" in entry and "gpu" not in entry},
        key=lambda sm: tuple(map(int, sm.split("."))),
    )
    coverage = native + (["samecc-" + "-".join("sm" + sm.replace(".", "") for sm in same_sm)] if same_sm else [])
    if any(entry.get("compatibility") == "ampere+" for entry in engines):
        coverage.append("ampereplus")
    variant = ".external-attention" if any(entry.get("attn") == "external" for entry in engines) else ""
    return f"{TRT_PACK_MANIFEST['model_prefix']}.{arch}.{'.'.join(coverage)}.fp16.dynamic{variant}.trtpack"


for _arch, _spec in TRT_PACK_MANIFEST["packs"].items():
    if sum(entry.get("primary", False) for entry in _spec["engines"]) != 1:
        raise ValueError(f"Exactly one primary engine is required for {_arch}")

TRT_PACKS = {arch: pack_filename(arch, spec["engines"]) for arch, spec in TRT_PACK_MANIFEST["packs"].items()}
TRT_PRIMARY_ENGINES = {
    arch: engine_filename(entry, arch)
    for arch, spec in TRT_PACK_MANIFEST["packs"].items()
    for entry in spec["engines"]
    if entry.get("primary")
}
TRT_ENGINE_SHA256 = {
    engine_filename(entry, arch): entry["sha256"]
    for arch, spec in TRT_PACK_MANIFEST["packs"].items()
    for entry in spec["engines"]
}
TRT_SAME_SM_ENGINES = {
    (entry["sm"], arch): engine_filename(entry, arch)
    for arch, spec in TRT_PACK_MANIFEST["packs"].items()
    for entry in spec["engines"]
    if "sm" in entry and "gpu" not in entry and entry.get("attn") != "external"
}
TRT_FALLBACK_ENGINES = {
    arch: engine_filename(entry, arch)
    for arch, spec in TRT_PACK_MANIFEST["packs"].items()
    for entry in spec["engines"]
    if entry.get("compatibility") == "ampere+"
}
# SAME_COMPUTE_CAPABILITY plans that require GPU-specific validation. Equal SM
# does not guarantee enqueue compatibility (e.g. H20); unvalidated GPUs use Ampere+.
SAME_SM_VALIDATED_GPUS = {"9.0": {"H100PCIe", "H10080GBHBM3"}, "10.3": {"GB300"}}
TRT_GPU_ENGINES = {
    (entry["sm"], arch, gpu_identifier(entry["gpu"])): engine_filename(entry, arch)
    for arch, spec in TRT_PACK_MANIFEST["packs"].items()
    for entry in spec["engines"]
    if "gpu" in entry and entry.get("attn") != "external"
}


def select_trt_engine(
    sm_version: Optional[str],
    machine: str,
    same_sm_engines: dict = TRT_SAME_SM_ENGINES,
    fallback_engines: dict = TRT_FALLBACK_ENGINES,
    gpu_name: Optional[str] = None,
    native_engines: Optional[dict] = None,
) -> Optional[str]:
    """Return the engine entry name inside the CPU pack, or ``None`` to fall back to PyTorch.

    Prefer a native plan only when GPU name, SM and CPU architecture match.
    Otherwise prefer a SAME_COMPUTE_CAPABILITY plan for the exact SM and CPU architecture,
    on SMs listed in ``SAME_SM_VALIDATED_GPUS`` only for the GPUs listed there.
    Otherwise use the CPU architecture's Ampere+ fallback for sm >= 8.0,
    or return ``None`` for the PyTorch path. SM103 does not match SM100.

    Args:
        sm_version: compute capability as ``"<major>.<minor>"`` (or ``None``).
        machine: ``platform.machine()`` (CPU arch, e.g. "x86_64" / "aarch64").
        same_sm_engines: Portable engine entries keyed by ``(SM, CPU arch)``.
        fallback_engines: Ampere+ engine entries keyed by CPU arch.
        gpu_name: CUDA device name; native plans require an exact normalized name.
        native_engines: Optional native inventory keyed by (SM, CPU, GPU).

    Returns:
        The compatible engine entry name, or ``None`` to use PyTorch.

    Raises:
        ValueError: Fallback selection cannot parse the SM version.
    """
    gpu = gpu_identifier(gpu_name or "")
    native_engines = TRT_GPU_ENGINES if native_engines is None else native_engines
    native = native_engines.get((sm_version, machine, gpu)) if sm_version is not None else None
    if native is not None:
        return native
    compatible = same_sm_engines.get((sm_version, machine))
    if compatible is not None and gpu in SAME_SM_VALIDATED_GPUS.get(sm_version or "", {gpu}):
        return compatible
    if sm_version and tuple(int(x) for x in sm_version.split(".")) >= (8, 0):  # Ampere or newer
        return fallback_engines.get(machine)
    return None


def base_pack_keys(manifest: dict, key: str) -> tuple[str, ...]:
    """Return dependency packs in load order, rejecting cycles and cross-CPU bases."""
    result: list[str] = []
    active: set[str] = set()

    def visit(current: str) -> None:
        if current in active:
            raise ValueError("Cyclic TensorRT pack dependencies")
        active.add(current)
        for base in manifest["packs"][current].get("bases", []):
            base_spec = manifest["packs"].get(base)
            current_spec = manifest["packs"][current]
            if base_spec is None or base_spec.get("arch", base) != current_spec.get("arch", current):
                raise ValueError("Missing or cross-CPU TensorRT base pack")
            visit(base)
            if base not in result:
                result.append(base)
        active.remove(current)

    visit(key)
    return tuple(result)


def load_pack_manifest(extra_manifests: tuple[str, ...] = ()) -> dict:
    """Combine the public inventory with explicitly supplied supplemental manifests.

    Supplemental files cannot replace public packs or duplicate engine targets.
    Paths are passed by the extending entrypoint and remain valid in spawned workers.
    """
    manifest = {**TRT_PACK_MANIFEST, "packs": dict(TRT_PACK_MANIFEST["packs"])}
    for path in extra_manifests:
        extra = json.loads(
            "\n".join(line for line in Path(path).read_text().splitlines() if not line.lstrip().startswith("//"))
        )
        if extra["model_prefix"] != manifest["model_prefix"] or manifest["packs"].keys() & extra["packs"].keys():
            raise ValueError("Conflicting TensorRT pack manifest")
        manifest["packs"].update(extra["packs"])
    engines: set[str] = set()
    for key, spec in manifest["packs"].items():
        arch = spec.get("arch", key)
        if arch not in ("x86_64", "aarch64") or sum(entry.get("primary", False) for entry in spec["engines"]) != 1:
            raise ValueError(f"Invalid CPU or primary engine for {key}")
        for entry in spec["engines"]:
            if (
                entry.get("attn") not in (None, "native", "external")
                or entry.get("attn") == "external"
                and (entry.get("sm") not in ("8.0", "8.6", "8.7", "8.9", "9.0") or "compatibility" in entry)
            ):
                raise ValueError("Invalid TensorRT attention backend target")
            name = engine_filename(entry, arch)
            if name in engines:
                raise ValueError(f"Duplicate TensorRT engine target: {name}")
            engines.add(name)
        base_pack_keys(manifest, key)
    return manifest


def fa3_backend_available(sm_version: Optional[str], library_runfile: Optional[str] = None) -> bool:
    """Probe the external FA3 ABI for the frozen model without launching GPU work.

    Missing libraries, wrong host ABI, unsupported SM and invalid workspace
    contracts return False. The caller must still select a qualified same-SM
    fused plan; an execution error after selection propagates.

    Args:
        sm_version: GPU compute capability, or None when unknown.
        library_runfile: Backend runfile; omission tries the default packaged provider,
            then the system library when the provider is not packaged.
            An explicit NUREC_ATTENTION_LIBRARY location overrides either source.
    """
    if sm_version not in ("8.0", "8.6", "8.7", "8.9", "9.0"):
        return False

    class Backend(ctypes.Structure):
        _fields_ = [("size", ctypes.c_size_t)] + [
            (name, ctypes.c_void_p) for name in ("supports", "workspace", "enqueue")
        ]

    try:
        path = os.environ.get("NUREC_ATTENTION_LIBRARY")
        if path is None:
            resolver = runfiles.Create()
            runfile = library_runfile or "nurec_repo/apps/av/aux_gen/mask2former/libm2f_fa3.so"
            packaged = resolver.Rlocation(runfile) if resolver else None
            if packaged is not None and Path(packaged).is_file():
                # Preload its SONAME, then probe the object the embedded wrapper will resolve,
                # including any earlier loader entry with the same SONAME.
                ctypes.CDLL(packaged)
            elif library_runfile is not None:
                return False  # An explicitly requested packaged provider must exist.
        library = ctypes.CDLL("libm2f_fa3.so" if path is None else path)
        getter = library.nurec_m2f_attention_backend_v1
        getter.argtypes, getter.restype = [], ctypes.POINTER(Backend)
        pointer = getter()
        if not pointer:
            return False
        backend = pointer.contents
        if backend.size != ctypes.sizeof(Backend) or not all((backend.supports, backend.workspace, backend.enqueue)):
            return False
        supports = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_int)(backend.supports)
        workspace = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_int, ctypes.c_int)(backend.workspace)
        # ABI v1 reserves FP32 LSE for16 heads. Check the maximum contract and
        # the frozen model's actual B5,S2739 shape before selecting its plan.
        return bool(
            supports(int(sm_version.replace(".", "")))
            and all(
                workspace(batch, sequence) <= batch * sequence * 16 * 4 for batch, sequence in ((5, 4096), (5, 2739))
            )
        )
    except (OSError, AttributeError):
        return False


def select_trt_pack(
    sm_version: Optional[str],
    machine: str,
    gpu_name: Optional[str] = None,
    extra_manifests: tuple[str, ...] = (),
    pack_available: Optional[Callable[[str], bool]] = None,
    attention_backend: str = "auto",
    backend_available: Optional[Callable[[], bool]] = None,
) -> Optional[tuple[str, str, tuple[str, ...]]]:
    """Select a packed engine before inference, preserving native TensorRT fallback.

    Returns (engine name, archive runfile, base runfiles), or None for PyTorch.
    Auto selects a qualified FA3 entry when its pack and external backend
    are available, then tries the native inventory. Native selects a native
    same-GPU, same-SM or portable plan. Explicit fa3 raises when unavailable.
    Missing optional packs are skipped, but selected invalid archives fail.
    The lazy backend probe is never called for a native-only inventory.
    """
    if attention_backend not in ("auto", "native", "fa3"):
        raise ValueError("attention_backend must be auto, native, or fa3")
    manifest = load_pack_manifest(extra_manifests)

    def runfile(pack_key: str) -> str:
        spec = manifest["packs"][pack_key]
        filename = pack_filename(spec.get("arch", pack_key), spec["engines"])
        return f"trt_engine_pack_{pack_key}/file/{filename}"

    inventories: dict[str, tuple[dict, dict, dict, dict]] = {backend: ({}, {}, {}, {}) for backend in ("native", "fa3")}
    for key, spec in manifest["packs"].items():
        arch = spec.get("arch", key)
        if (
            arch != machine
            or spec.get("optional", False)
            and pack_available is not None
            and not pack_available(runfile(key))
        ):
            continue
        for entry in spec["engines"]:
            same, fallback, native, owners = inventories["fa3" if entry.get("attn") == "external" else "native"]
            name = engine_filename(entry, arch)
            owners[name] = key
            if "gpu" in entry:
                native[(entry["sm"], arch, gpu_identifier(entry["gpu"]))] = name
            elif entry.get("compatibility") == "ampere+":
                fallback[arch] = name
            else:
                same[(entry["sm"], arch)] = name
    order = (
        ("native",) if attention_backend == "native" else ("fa3",) if attention_backend == "fa3" else ("fa3", "native")
    )
    for backend in order:
        same, fallback, native, owners = inventories[backend]
        engine = select_trt_engine(sm_version, machine, same, fallback, gpu_name, native)
        if engine is None:
            continue
        key = owners[engine]
        if backend == "fa3" and not (
            backend_available()
            if backend_available is not None
            else fa3_backend_available(sm_version, manifest["packs"][key].get("attention_library"))
        ):
            continue
        return engine, runfile(key), tuple(runfile(base) for base in base_pack_keys(manifest, key))
    if attention_backend == "fa3":
        raise RuntimeError("FA3 requested but no compatible packed engine and backend are available")
    return None
