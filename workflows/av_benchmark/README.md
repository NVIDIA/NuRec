<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NuRec AV Benchmark workflow

`specs/av_benchmark_7cam.yaml` is the definition: an ordered task list, each naming a binary and
its full argument list. Measurement runs through the reusable [benchmark application](../../apps/av/benchmark/README.md),
which accepts explicit reconstruction inputs. `run.py` resolves `$VAR` placeholders, runs the tasks in order, and writes
`manifest.json` with per-task timings and a per-phase roll-up. It has no DAG, retries, parallelism
or scheduling -- an external orchestrator owns those.

## Input clip

For a source build, complete [Software Setup](https://docs.nvidia.com/nurec/basics/software.html)
first and run the commands below from your host shell. Keep the clip and work
directories under `$NUREC_SRC` so the container can access them.

The chain needs a raw PhysicalAI-AV clip, which this repository does not ship. Download one yourself
from the [PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
dataset, under the dataset's license (which does not allow redistributing it), then point the runner
at it:

```bash
nurec_dev bazelisk run //workflows/av_benchmark:run -- \
  --spec "$NUREC_SRC/workflows/av_benchmark/specs/av_benchmark_7cam.yaml" \
  --clip-root "$NUREC_SRC/data/clip" \
  --work-dir "$NUREC_SRC/outputs/av_benchmark"
```

`--clip-root` is required when using a clip you already downloaded. Set `CLIP_ID` to that clip.

Alternatively, enable the spec's `download` task to acquire the clip under the same dataset license.
Authenticate with `HF_TOKEN` and omit `--clip-root`; the download task supplies the clip root to
later tasks:

```bash
nurec_dev bazelisk run //workflows/av_benchmark:run -- \
  --spec "$NUREC_SRC/workflows/av_benchmark/specs/av_benchmark_7cam.yaml" \
  --with download \
  --set CLIP_ID=your-clip-id \
  --work-dir "$NUREC_SRC/outputs/av_benchmark"
```

The spec's defaults are the **benchmark's**: a full clip, the preset's own training budget, and
every metric the chain can produce. CI narrows the two expensive variables with `--set`. There is
one definition, so CI cannot drift from what the benchmark publishes.

`CAMERAS` is the trained and validated camera set, as a Hydra list defaulting to the preset's seven.
The six cameras of the published NuRec dataset leave out the rear tele camera; quote the value, since
an unquoted `[` is a shell glob:

```bash
--set 'CAMERAS=[camera_front_wide_120fov,camera_front_tele_30fov,camera_cross_right_120fov,camera_cross_left_120fov,camera_rear_left_70fov,camera_rear_right_70fov]'
```

`convert` and `aux` prepare all seven cameras either way. The set must include `RENDER_CAMERA`, or
`render` finds no such camera in the trained model.

`GROUND_MESH=true` adds the ground mesh to the exported USDZ, as the published NuRec dataset ships it.

`inject_reference_map` (optional; `--with inject_reference_map`) writes `release/<clip>.usdz`: the
exported USDZ plus `map.xodr`, `pose_record.json` and the `clipgt/` layers of `REFERENCE_USDZ`, any
USDZ of the same clip that carries them (a local path, or an `hf://` path read with `HF_TOKEN`), and
an ECEF `T_world_base`. A reconstruction from a raw clip has no map and an identity `T_world_base`,
and consumers place the map through that pose. The scene keeps its own timestamps.

`T_world_base` is solved from the reference's `pose_record.json`, the map-localised ego trajectory:
the scene's poses are paired with the record's in time and `T_world_base` is the rigid transform that
fits them best. The task fails when the fit leaves more than 1 m median or 3 m 95th-percentile
position residual or 3° median rotation residual, or under 90% of the poses match in time, and skips
with a warning when the reference is missing or cannot place the map. A placed USDZ is re-placed by
passing it as both scene and reference, with the output written to another path. `release/<clip>.reference_map.json` records the outcome.

## Reconstruction and evaluation

The default invocation acquires, reconstructs, benchmarks and prepares publication outputs.
`--reconstruct-only` stops after conversion, auxiliary data, training and export. To evaluate
those saved outputs separately, use the [benchmark application](../../apps/av/benchmark/README.md)
with the NCore sequence, checkpoint, resolved training config and USDZ paths. It can write to a
new output directory and consume the original `manifest.json` for reconstruction timings.

The PAI workflow resolves its paths and forwards its `--binary` launchers to the application.
Metric commands and reductions are defined in the application, so other workflows can reuse them
without invoking PAI acquisition or training.

### Optional render quality scoring

The NuRec Quality Classifier estimates how severe the artifacts are in each frame. It scores the
existing renders for `RENDER_CAMERA`; it does not render a second set of frames or need ground truth.

With a clip you've already downloaded and a trusted TorchScript classifier checkpoint, run:

```bash
nurec_dev bazelisk run //workflows/av_benchmark:run -- \
  --spec "$NUREC_SRC/workflows/av_benchmark/specs/av_benchmark_7cam.yaml" \
  --clip-root "$NUREC_SRC/data/clip" \
  --set CLIP_ID=your-clip-id \
  --with render_quality_classifier \
  --set QUALITY_CLASSIFIER_CHECKPOINT=/absolute/path/to/classifier.pt \
  --work-dir "$NUREC_SRC/outputs/av_benchmark"
```

Replace the clip ID and checkpoint path with your own, and use a fresh work directory. The checkpoint
is the classifier's model file, not the checkpoint produced during reconstruction. If you're using
Docker, the path must be visible inside the container. This workflow does not supply a classifier checkpoint.

#### Use a checkpoint from Hugging Face

Replace the local checkpoint setting above with these three settings. Set `COMMIT_SHA` to the full
40-character commit hash for the model version you want to use.

```bash
--set QUALITY_CLASSIFIER_MODEL=org/model \
--set QUALITY_CLASSIFIER_MODEL_REVISION="$COMMIT_SHA" \
--set QUALITY_CLASSIFIER_CHECKPOINT=weights/classifier.pt
```

Use the filename within the model repository, not a Hugging Face URL. For a private or gated model,
make `HF_TOKEN` available to the evaluator. If you run the evaluator in Docker, mount the Hugging Face
cache (`HF_HUB_CACHE`) to reuse the downloaded weights. An absolute local checkpoint path takes
precedence over any hosted model settings.

#### Read the results

- `metrics/rgb/render_quality/frames.csv` gives each frame a severity score from 0 (best) to 1 (worst).
- `metrics/rgb/render_quality/summary.json` identifies the five consecutive frames with the highest
  average severity and records the checkpoint's SHA-256.
- `metrics/benchmark_row.json` reports that window's average quality as
  `render_quality_worst_5_frame_mean`. Quality is `1 - severity`, so higher is better.

The row also records the checkpoint SHA-256, the window length, and the number of frames scored in
`render_quality_metadata`. For Hugging Face weights it includes the model ID and revision, too.
Compare scores from the same classifier version.

If the classifier cannot score the clip (for example, the checkpoint is unreadable or there are no
five consecutive frames), the row reports `render_quality_worst_5_frame_mean_absent_reason` instead
of a score. The other metrics still run. A low score is a result, not an error.

## What it produces

`manifest.json` carries workflow task timing; `benchmark_manifest.json` carries measurement task timing.
The workflow manifest also carries the reconstruction-time roll-up. Tasks that measure the
result rather than produce it carry no `phase` and are excluded from that total.

Metric files are written by the stages themselves:

| file                                    | written by              | covers                                                |
| --------------------------------------- | ----------------------- | ----------------------------------------------------- |
| `validation/benchmark/val/metrics.yaml` | `validate`              | LiDAR fidelity, whole-frame PSNR, per-class `cpsnr`   |
| `metrics/rgb/`                          | `render_metrics`        | whole-frame PSNR, SSIM, LPIPS                         |
| `metrics/objects/`                      | `render_metrics`        | per-instance crops of tracked actors                  |
| `metrics/gaussian_statistics.yaml`      | `gaussian_stats`        | gaussian counts and distributions per layer           |
| `metrics/detection_consistency.json`    | `detection_consistency` | detector agreement between render and recorded frames |
| `metrics/benchmark_row.json`            | `benchmark_row`         | the published row for the clip                        |

`render_video` writes the published video, `release_video/color/<camera>/video.mp4`, at 3840x2160.

`benchmark_row` reads reconstruction-time fields from `manifest.json` automatically.
Pass `--manifest=$WORK/manifest.json` when running `benchmark-row` separately.

## Optional Tier 3 open-loop policy metrics

Enable `policy_openloop` to compute these metrics in the same workflow invocation:

```bash
nurec_dev bazelisk run //workflows/av_benchmark:run -- \
  --spec "$NUREC_SRC/workflows/av_benchmark/specs/av_benchmark_7cam.yaml" \
  --clip-root "$NUREC_SRC/data/clip" \
  --set CLIP_ID=your-clip-id \
  --work-dir "$NUREC_SRC/outputs/av_benchmark" \
  --with policy_openloop \
  --binary "policy_openloop=/path/to/policy-env/bin/python -I $NUREC_SRC/workflows/av_benchmark/policy_openloop.py"
```

This also enables `ego_hood` and `render_policy`, then waits for `policy_openloop.py` to finish
before passing `metrics/policy_trajectories.json` to `benchmark-row` in the benchmark application. A failed policy process
stops the workflow before the row is written. Each successful policy run overwrites its output;
disabled policy runs do not read an old file left in the work directory. A missing policy
launcher is rejected before reconstruction starts.

The launcher must be executable in the runner's environment (inside the container when using
`nurec_dev`), with access to the script and work directory at the supplied paths. It supplies a
separate [Alpamayo2-Super environment](https://github.com/NVlabs/alpamayo2); policy dependencies
and weights are not bundled in NuRec. This requires a full clip with all six policy cameras,
access to the PhysicalAI-AV dataset and the pinned
[Alpamayo2-Super weights](https://huggingface.co/nvidia/Alpamayo2-Super), their licence prerequisites
and Hugging Face authentication. The current runner splits the model across two CUDA GPUs
(validated upstream on 2×L40). Rendering and inference run sequentially.

Keep the model and dataset revisions, seeds, sampling parameters, timestamps and GPU types fixed between
compared runs. Existing policy arguments can be appended to the launcher command; for a small
smoke test, use `--seeds=0,1 --num-samples=2 --t0-s=3.1`. One timestamp yields means but no
standard errors.

`--with ego_hood --with render_policy` still prepares inputs without running inference. To
reduce an existing `nurec-t3-trajectories/1` file separately, pass
`--policy-trajectories=/path/to/policy_trajectories.json` to `benchmark-row` alongside its usual
metric arguments. The reducer itself uses NumPy and needs neither a GPU nor the policy environment.

To measure whether the policy responds to image degradation at all, run the producer alone with
`--degrade`, for example `--degrade blur:2,4,8 --degrade jpeg:40,15,5`. It needs no renders, only
the clip and the policy environment, and writes `metrics/policy_probe.json` with the model,
revision, GPUs, seeds, timestamps and levels it was measured under.

Metric definitions and standalone evaluation are documented in the [benchmark application](../../apps/av/benchmark/README.md).

## What it does not produce

Cohort-level results. One invocation is one clip; the cohort loop, its retries and its aggregation
belong to the orchestrator.

## Failure

The runner stops at the first task that exits non-zero and returns that code, so the CI job fails
when a stage fails. It asserts nothing about metric values: this chain establishes that metrics are
produced, and thresholds belong to whatever consumes them.
