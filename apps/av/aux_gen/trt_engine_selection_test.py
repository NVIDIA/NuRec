# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fast unit tests for Mask2Former TensorRT engine selection.

Pure logic — no GPU, no engine/model download, no built image — so it runs in the
pre-merge ``build+test`` job. The full TRT-vs-torch accuracy comparison
(``trt_torch_comparison_test.py``) needs a GPU + inference and stays a manual,
on-demand (SQA) test.
"""

import pytest

from apps.av.aux_gen import trt_engine_selection
from apps.av.aux_gen.trt_engine_selection import select_trt_engine


@pytest.mark.parametrize(
    "sm_version, machine, expected",
    [
        ("8.6", "x86_64", "same.engine"),
        ("10.3", "aarch64", "arm-fallback.engine"),
        # Full SM and CPU architecture must match; otherwise use Ampere+.
        ("10.0", "aarch64", "arm-fallback.engine"),
        ("10.3", "x86_64", "x86-fallback.engine"),
        ("8.6", "aarch64", "arm-fallback.engine"),
        ("8.0", "aarch64", "arm-fallback.engine"),
        ("7.0", "x86_64", None),
        (None, "x86_64", None),
        ("8.6", "riscv64", None),
    ],
)
def test_select_trt_engine(sm_version, machine, expected):
    # Synthetic policy keeps logic coverage independent of the release inventory.
    assert (
        select_trt_engine(
            sm_version,
            machine,
            same_sm_engines={("8.6", "x86_64"): "same.engine", ("10.3", "aarch64"): "arm.engine"},
            fallback_engines={"x86_64": "x86-fallback.engine", "aarch64": "arm-fallback.engine"},
        )
        == expected
    )


@pytest.mark.parametrize(
    "gpu,sm,arch,native",
    [
        ("NVIDIA A40", "8.6", "x86_64", True),
        ("A40", "8.6", "x86_64", True),
        ("NVIDIA RTX A6000", "8.6", "x86_64", False),
        ("NVIDIA A40", "8.6", "aarch64", False),
        ("NVIDIA A40", "8.9", "x86_64", False),
        (None, "8.6", "x86_64", False),
    ],
)
def test_native_a40_requires_gpu_sm_and_cpu(monkeypatch, gpu, sm, arch, native):
    monkeypatch.setattr(trt_engine_selection, "TRT_GPU_ENGINES", {("8.6", "x86_64", "A40"): "native.engine"})
    selected = select_trt_engine(sm, arch, gpu_name=gpu)
    assert (selected == "native.engine") == native


@pytest.mark.parametrize(
    "sm,arch,gpu,same_sm",
    [
        ("9.0", "x86_64", "NVIDIA H100 PCIe", True),
        ("9.0", "x86_64", "NVIDIA H100 80GB HBM3", True),
        ("9.0", "x86_64", "NVIDIA H20", False),
        ("9.0", "x86_64", None, False),
        ("10.3", "aarch64", "NVIDIA GB300", True),
        ("10.3", "aarch64", "GB300", True),
        ("10.3", "aarch64", "NVIDIA B300", False),
        ("10.3", "aarch64", None, False),
    ],
)
def test_same_sm_plan_only_on_validated_gpu(sm, arch, gpu, same_sm):
    selected = trt_engine_selection.select_trt_pack(sm, arch, gpu, backend_available=lambda: True)
    assert selected is not None
    assert (f".sm{sm}.samecc." in selected[0]) == same_sm
    assert same_sm or ".ampereplus." in selected[0]


@pytest.fixture
def native_inventory(monkeypatch):
    """Provide an independent native-only baseline for optional-pack policy tests."""
    import copy

    manifest = copy.deepcopy(trt_engine_selection.TRT_PACK_MANIFEST)
    for pack in manifest["packs"].values():
        for entry in pack["engines"]:
            entry.pop("attn", None)
    monkeypatch.setattr(trt_engine_selection, "TRT_PACK_MANIFEST", manifest)


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "cycle",
        "missing",
        "cross_cpu",
        "duplicate_pack",
        "duplicate_engine",
        "legacy_attention",
        "model",
        "attn",
        "external_ampere",
        "external_unsupported",
    ],
)
@pytest.mark.usefixtures("native_inventory")
def test_supplemental_inventory_is_explicit_and_validated(tmp_path, failure):
    import copy
    import json

    selection = trt_engine_selection
    public = selection.select_trt_pack("8.6", "x86_64", "NVIDIA A40")
    assert public and ".samecc." in public[0] and not public[2]
    spec = {
        "arch": "x86_64",
        "optional": True,
        "bases": ["x86_64"],
        "engines": [{"sm": "8.6", "gpu": "A40", "primary": True}],
    }
    extra = {"model_prefix": selection.TRT_PACK_MANIFEST["model_prefix"], "packs": {"native": spec}}
    if failure in ("cycle", "missing", "cross_cpu"):
        spec["bases"] = [{"cycle": "native", "missing": "absent", "cross_cpu": "aarch64"}[failure]]
    elif failure == "duplicate_pack":
        extra["packs"] = {"x86_64": spec}
    elif failure == "duplicate_engine":
        spec["engines"] = copy.deepcopy(selection.TRT_PACK_MANIFEST["packs"]["x86_64"]["engines"])
    elif failure == "legacy_attention":
        spec["engines"][0]["attn"] = "fa3"
    elif failure == "model":
        extra["model_prefix"] = "other"
    elif failure == "attn":
        spec["engines"][0]["attn"] = "unknown"
    elif failure and failure.endswith("_ampere"):
        spec["engines"][0].update(attn=failure.split("_")[0], compatibility="ampere+")
    elif failure and failure.endswith("_unsupported"):
        spec["engines"][0].update(attn=failure.split("_")[0], sm="10.3")
    path = tmp_path / "extra.jsonc"
    path.write_text(json.dumps(extra))
    if failure:
        with pytest.raises(ValueError):
            selection.select_trt_pack("8.6", "x86_64", "NVIDIA A40", (str(path),))
    else:
        selected = selection.select_trt_pack("8.6", "x86_64", "NVIDIA A40", (str(path),))
        assert selected and ".A40." in selected[0] and selected[2] == (public[1],)
        assert selection.select_trt_pack("8.6", "x86_64", "A40", (str(path),), lambda _: False) == public
        assert selection.select_trt_pack("8.6", "x86_64", "A40", (str(path),), lambda _: True) == selected
        assert selection.select_trt_pack("8.6", "x86_64", "NVIDIA RTX A6000", (str(path),)) == public
        assert selection.select_trt_pack("7.0", "x86_64", extra_manifests=(str(path),)) is None


@pytest.mark.parametrize(
    "mode,available,present,sm,gpu,expected,native_attention",
    [
        ("auto", True, True, "8.6", "A40", "fa3", False),
        ("auto", False, True, "8.6", "A40", "native", False),
        ("auto", True, False, "8.6", "A40", "native", False),
        ("native", True, True, "8.6", "A40", "native", False),
        ("auto", True, True, "9.0", "H20", "native", False),
        ("auto", True, True, "9.0", "H100 PCIe", "fa3", False),
        ("fa3", False, True, "8.6", "A40", "error", False),
        ("fa3", True, False, "8.6", "A40", "error", False),
        ("fa3", True, True, "9.0", "H20", "error", False),
        ("auto", True, True, "8.6", "A40", "fa3", True),
        ("auto", False, True, "8.6", "A40", "native", True),
        ("auto", True, True, "8.6", "RTX A6000", "fa3", True),
    ],
)
@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
@pytest.mark.usefixtures("native_inventory")
def test_fa3_availability_preserves_native_fallback(
    tmp_path, mode, available, present, sm, gpu, expected, native_attention, arch
):
    import json

    from unittest.mock import Mock

    selection = trt_engine_selection
    native = {
        "arch": arch,
        "optional": True,
        "bases": [arch],
        "engines": [{"sm": "8.6", "gpu": "A40", "primary": True}],
    }
    extra = {"model_prefix": selection.TRT_PACK_MANIFEST["model_prefix"], "packs": {"native": native}}
    path = tmp_path / "extra.jsonc"
    path.write_text(json.dumps(extra))
    original = selection.select_trt_pack(sm, arch, gpu, (str(path),))
    extra["packs"]["fa3"] = {
        "arch": arch,
        "optional": True,
        "bases": [arch],
        "engines": [{"sm": sm, "attn": "external", "primary": sm == "8.6"} for sm in ("8.6", "9.0")],
    }
    if native_attention:
        extra["packs"]["fa3"]["engines"].append({"sm": "8.6", "gpu": "A40", "attn": "external"})
    path.write_text(json.dumps(extra))
    probe = Mock(return_value=available)
    args = (sm, arch, gpu, (str(path),), lambda name: present or ".external-attention." not in name, mode, probe)
    if expected == "error":
        with pytest.raises(RuntimeError, match="FA3 requested"):
            selection.select_trt_pack(*args)
    else:
        selected = selection.select_trt_pack(*args)
        if expected == "native":
            assert selected == original  # Same plan, archive and bases: the compute path is unchanged.
        else:
            assert (
                selected
                and selected[0].endswith(".external-attention.engine")
                and selected[2] == (selection.select_trt_pack(sm, arch, gpu)[1],)
            )
            assert (".A40." in selected[0]) == (native_attention and gpu == "A40")
    if mode == "native" or not present or gpu == "H20":
        probe.assert_not_called()


@pytest.mark.usefixtures("native_inventory")
def test_native_inventory_does_not_probe_optional_backend():
    def forbidden_probe():
        raise AssertionError("No optional backend should load for the existing native inventory")

    selection = trt_engine_selection
    assert selection.select_trt_pack("8.6", "x86_64", backend_available=forbidden_probe) == selection.select_trt_pack(
        "8.6", "x86_64"
    )
    with pytest.raises(ValueError, match="attention_backend"):
        selection.select_trt_pack("8.6", "x86_64", attention_backend="unknown")
