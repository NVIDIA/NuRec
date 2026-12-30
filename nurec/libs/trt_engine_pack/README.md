<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TensorRT engine packs

The generic packer, native reader, TensorRT streaming bindings and format tests
live in this directory. Runtime loading uses the native reader; FastCDC is used only
by the offline packer. It writes the native format directly.

The reader maps shared file-page interiors into a contiguous engine view and copies
unaligned boundaries. The native `IStreamReaderV2` transfers device reads directly
by default. When CUDA reports that the device uses host page tables for pageable
memory, the reader copies through a reusable 32 MiB pinned host buffer. Runtime
checks structural bounds against trusted, SHA-pinned artifacts without rehashing
payloads at startup.

The serialized plan bytes are preserved exactly. Full and incremental packing
produce identical archive bytes for the same engine set, final chunk size and
primary engine and base-pack bytes, even when previous packs used different
chunk boundaries.
Use `pack --engine NAME` to select entries or `--exclude-engine NAME` to remove
entries while merging packs and raw plans. `NAME` is a complete engine entry name;
repeat either option for multiple entries. `--primary-engine NAME` selects the
engine stored first. The default average chunk size is 64 KiB. Deployment archives are
uncompressed and use the eight-byte `TRTPACK\0` header. Keep an archive immutable
while any reader is mapped.

A supplemental archive can reuse chunks from immutable bases supplied explicitly
with `pack --base BASE.trtpack` (repeat for multiple bases). Its zero-offset chunk
records identify external SHA-256/size pairs. Each archive's binary index contains
engine names and hashes, engine-to-chunk references, and chunk hashes, sizes and
offsets. It contains no base filenames or search paths; the application's JSON
manifest supplies dependencies separately. `verify` and `unpack` accept the
same `--base` arguments. Native readers accept a list of base paths and retain
all mappings. Supply every transitive base; missing content raises an error.
Passing supplements and their bases as regular inputs to `pack` creates a
standalone archive. Existing standalone pack bytes and layout are unchanged.

The native reader supports POSIX mappings with 4 KiB or 64 KiB pages and Windows
10 version 1803 or later (64 KiB allocation granularity). Windows reserves
placeholders and replaces aligned interiors with read-only file views; boundary
regions remain private copies. Mapping APIs, reservation or protection failures
raise an error; there is no full-engine copy fallback. Paths use UTF-8 on Windows.
The TensorRT Python extension's Bazel packaging remains Linux-specific.

```bash
bazel run //nurec/libs/trt_engine_pack:pack_engines -- --help
bazel test //nurec/libs/trt_engine_pack:pack_engines_test \
  //nurec/libs/trt_engine_pack:native_reader_test
```

The reader owns the mapped view. Its consumer must retain the reader until
the TensorRT context, engine and runtime have been released; mmseg's inferencer
handles that order, including cleanup after initialization fails. The pybind11
ABI must match the pinned TensorRT wheel; the interoperability test checks native
type conversion. The runtime library has no FastCDC dependency.

## Add your own GPU engine to nre-aux

The packer and supplemental-manifest API are public; adding a GPU requires no
internal manifest or artifact registry. This is a source-build extension, not an
option to drop an arbitrary engine into an installed image. The public CLI does
not scan for manifests or expose a manifest command-line option. The model-specific
ONNX compiler and release assembler are not included in public source releases;
the steps below start with your own compiled Mask2Former engine.

Compile on the target CPU architecture using the runtime's pinned TensorRT version
(currently 10.13.0.35), the matching Mask2Former ONNX and required plugins. Export
the FP32 input of the LINEAR / HALF_PIXEL resize that produces `seg_logits` as
`seg_logits_lowres`, with the layer producing it constrained to FP32 (nre-aux
reproduces that resize), or preserve `seg_logits`; keep
`backbone_feats` when present; unmark `pred_sem_seg` before
compilation, since nre-aux computes labels from logits. Use FP16 and an NCHW profile
of min `1x3x256x256`, opt `1x3x2160x3840`, max `1x3x4096x4096`.
An arbitrary model or differently shaped output is not interchangeable.

Choose the engine's dispatch contract before compiling:

| Engine type | TensorRT hardware compatibility         | Manifest fields          | Selection                  |
| ----------- | --------------------------------------- | ------------------------ | -------------------------- |
| Native      | Default, no hardware compatibility flag | `gpu`, `sm`              | Exact GPU name, SM and CPU |
| Same-SM     | `SAME_COMPUTE_CAPABILITY`               | `sm`                     | Matching SM and CPU        |
| Ampere+     | `AMPERE_PLUS`                           | `compatibility: ampere+` | CPU fallback for SM >= 8.0 |

Within the native TensorRT inventory, native entries take priority over same-SM
entries, then Ampere+. Do not register a
native plan as same-SM by renaming it. The public inventory routes pre-Ampere GPUs
to PyTorch; TensorRT 10.13 cannot compile Volta (SM7.0) engines. GPU identifiers
remove the leading `NVIDIA ` and characters other than letters, digits, `_` and `-`.

For example, a native NVIDIA L4 engine on x86_64 is named
`mask2former_dinov2_b1_0428.trt10.13.sm8.9.L4.x86_64.fp16.dynamic.engine`.
Create a pack containing just that engine, optionally reusing the unchanged public
x86 pack. Run from the repository root with absolute input/output paths:

```bash
CUSTOM_ENGINE=/absolute/path/mask2former_dinov2_b1_0428.trt10.13.sm8.9.L4.x86_64.fp16.dynamic.engine
BASE_PACK=/absolute/path/to/the/public-x86-pack.trtpack
CUSTOM_PACK="$PWD/.tmp/custom-gpu/mask2former_dinov2_b1_0428.trt10.13.x86_64.L4.fp16.dynamic.trtpack"
mkdir -p "$PWD/.tmp/custom-gpu"
bazel run //nurec/libs/trt_engine_pack:pack_engines -- \
  pack "$CUSTOM_PACK" "$CUSTOM_ENGINE" --base "$BASE_PACK"
bazel run //nurec/libs/trt_engine_pack:pack_engines -- \
  verify "$CUSTOM_PACK" --base "$BASE_PACK"
sha256sum "$CUSTOM_ENGINE" "$CUSTOM_PACK"
```

To restore serialized engines or combine the supplement and base into one
standalone archive:

```bash
bazel run //nurec/libs/trt_engine_pack:pack_engines -- \
  unpack "$CUSTOM_PACK" "$PWD/.tmp/custom-gpu/restored" --base "$BASE_PACK"
bazel run //nurec/libs/trt_engine_pack:pack_engines -- \
  pack "$PWD/.tmp/custom-gpu/combined.trtpack" "$BASE_PACK" "$CUSTOM_PACK"
```

`unpack` checks chunk and complete-engine hashes; add `--engine NAME` to restore
one engine. The combined archive includes the engines from both inputs.

Use a fresh output filename for each rebuild. For a self-contained supplement,
omit `--base` when packing, verifying or unpacking. Packing verifies byte reconstruction, not TensorRT
compatibility or inference quality; validate inference on the target GPU too.

Save a supplemental `custom_trt_manifest.jsonc` next to your application entrypoint
(for example, `apps/custom_nre_aux.py`), replacing both hash placeholders:

```json
{
  "model_prefix": "mask2former_dinov2_b1_0428.trt10.13",
  "packs": {
    "custom_l4_x86_64": {
      "arch": "x86_64",
      "optional": true,
      "bases": ["x86_64"],
      "sha256": "<pack-sha256>",
      "engines": [
        {
          "gpu": "L4",
          "sm": "8.9",
          "primary": true,
          "sha256": "<engine-sha256>"
        }
      ]
    }
  }
}
```

Remove `bases` for a self-contained supplement. Keep one `primary` per pack;
it controls layout, not selection. Pack keys and engine targets must be unique
across all supplied manifests, including the attention backend in each target's
identity. Optional same-SM entries with `"attn": "external"` can coexist with native
entries: they use distinct `.external-attention.engine` and `.external-attention.trtpack` filenames. In `auto`
mode, `select_trt_pack` chooses a compatible external-attention entry only when its pack and
external backend are available; otherwise it preserves the native selection.
`native` mode always selects native TensorRT. To replace an existing target
within the same backend, edit its public
[manifest](../../../apps/av/aux_gen/trt_pack_manifest.jsonc) and rebuild that pack
instead of duplicating it in a supplement. Filenames are derived from targets by
`engine_filename` and `pack_filename` in `trt_engine_selection.py`.

In `MODULE.bazel`, declare an `http_file` named
`trt_engine_pack_custom_l4_x86_64`, using your own artifact URL, the pack's SHA-256,
and `downloaded_file_path` equal to the complete custom pack filename above.
The required naming convention is `trt_engine_pack_<manifest-pack-key>`.
Your `py_binary` in `apps/BUILD.bazel` needs
`deps = ["//apps/av/aux_gen:pylib"]` and
`data = ["custom_trt_manifest.jsonc", "@trt_engine_pack_custom_l4_x86_64//file"]`.
The public library already includes the matching public base pack. For a
multi-CPU binary, include your x86 supplement through a CPU `select`.

The custom entrypoint supplies the manifest explicitly:

```python
from pathlib import Path

from apps.av.aux_gen.ncore_aux_data import build_ncore_aux_data_cli

if __name__ == "__main__":
    build_ncore_aux_data_cli(
        trt_pack_manifests=(str(Path(__file__).with_name("custom_trt_manifest.jsonc")),),
    )()
```

These paths propagate into spawned workers. A missing optional pack leaves public
selection in place; an invalid present pack or missing required base fails.
Keep each pack and every referenced base immutable and deploy them together.
