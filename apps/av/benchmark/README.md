<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reconstruction benchmark application

This application measures an existing reconstruction. It accepts explicit inputs, independently
of the workflow that acquired the data or trained the model. It does not download clips or train.

```bash
bazel run //apps/av/benchmark:run -- \
  --dataset-path=/inputs/sequence.json \
  --artifact-path=/inputs/scene.usdz \
  --checkpoint=/inputs/last.ckpt \
  --config=/inputs/parsed.yaml \
  --clip-id=your-clip-id \
  --cameras='[camera_front_wide_120fov,camera_front_tele_30fov]' \
  --render-camera=camera_front_wide_120fov \
  --output-dir=/outputs/benchmark
```

The dataset is NCore sensor data, the configuration is the resolved training config, and the
checkpoint and USDZ must describe that reconstruction. The camera selection must match the model.
Workflows resolve these inputs; the application owns the metric commands in `spec.yaml`.
The Python entry point is `run_benchmark` in `run.py` with the same inputs.

It exports ground truth, renders, computes whole-frame and object image metrics and Gaussian
statistics, validates RGB/LiDAR fidelity, and writes `metrics/benchmark_row.json`. Execution timings
go to `benchmark_manifest.json`. An optional `--reconstruction-manifest=/inputs/manifest.json`
supplies the original reconstruction timings without rewriting them. Validation output goes under
`validation/benchmark/val` in the output directory, leaving the training directory untouched.

For an external NuRec environment, use the lightweight `//apps/av/benchmark:run_launcher` target
and `--binary 'nurec=COMMAND' --binary 'nurec_tools=COMMAND'`. Commands may include container
launchers; each must see the input and output paths supplied above. Metric settings can be
overridden with `--set`, for example `--set OBJ_MIN_BBOX=50`.

Calling workflows resolve reconstruction artifacts, select clips and aggregate benchmark rows.

## Optional open-loop policy metrics

`--with policy_openloop` enables the ego hood and six-camera policy renders, runs an external
policy producer synchronously, then reduces its trajectories into the final row. Supply the
producer with `--binary 'policy_openloop=/path/to/python -I /path/to/producer.py'`.
The application passes `--work-dir`, `--clip-id` and `--output`; the producer must write
`nurec-t3-trajectories/1` JSON before returning success. It can receive source-specific inputs
through extra arguments in its launcher command. Policy dependencies are outside the NuRec build.

A missing launcher fails before measurement starts; a nonzero producer exit stops before the row.
Default and preparation-only runs (`--with ego_hood --with render_policy`) ignore an old trajectory
file in the output directory. Each successful policy run replaces its output. A standalone
`benchmark-row --policy-trajectories=/path/to/file.json` only reads and reduces that file.

The [PAI workflow](../../../workflows/av_benchmark/README.md) supplies the existing PhysicalAI-AV
producer. Other data sources need a producer for their original sensor histories.

Policy metrics use ego-frame XY coordinates in metres, with equal weight for each prediction step.

| Row field                           | Definition at each `t0`                                                                                                                                                                                                       |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `policy_trajectory_gap_m`           | Average candidates into a mean trajectory per seed and condition, then average the Euclidean distance between seed-matched real and NuRec means over prediction steps and seeds.                                              |
| `policy_trajectory_gap_floor_m`     | The same distance between every unordered pair of distinct **real** seeds, averaged over pairs. This reports sampling variability separately; it is not subtracted from the gap.                                              |
| `policy_trajectory_spread_change_m` | Per condition, compute the RMS Euclidean distance of candidates from their seed's mean at each prediction step, then average over steps and seeds. Report NuRec spread minus real spread; negative means narrower candidates. |

The row averages each quantity over `t0`. Corresponding `policy_trajectory_*_se_m` fields are
the sample standard deviation of the per-`t0` values divided by `sqrt(policy_t0_count)`.
Seeds, candidates and prediction steps are not counted as independent observations. Nearby
timestamps may share history, so these descriptive standard errors are not confidence bounds
that account for temporal correlation. With one `t0`, means are still reported but each standard
error has an `_absent_reason`. `policy_metadata` preserves the runner's model, revision, seed set,
sampling parameters and runtime provenance when present.

The input must contain at least two distinct seeds, two candidates per seed, unique timestamps,
matching nonempty `[seed, sample, prediction_step, 2]` arrays and finite coordinates. A supplied
missing or invalid file, including one for a different clip, adds `policy_absent_reason` and no
policy values. Omitting `--policy-trajectories` or passing an empty value leaves the row unchanged. The application runs the policy only when explicitly enabled. These open-loop measurements do not
produce closed-loop AlpaSim results.

### Policy sensitivity probe

`policy_openloop.py --degrade blur:2,4,8 --degrade jpeg:40,15,5` compares the real camera history
with the same history Gaussian-blurred (radius in pixels) or JPEG-compressed (quality) instead of
with NuRec renders, so it needs no reconstruction. `blur:0` is an identity control whose gap is
exactly zero. Pass a stored output with `--set POLICY_PROBE=/path/to/policy_probe.json`, or
`--policy-probe` to `benchmark-row`; each level is reduced like the NuRec condition above.

| Row field                           | Definition                                                                                     |
| ----------------------------------- | ---------------------------------------------------------------------------------------------- |
| `policy_probe_<kind>_<level>_gap_m` | `policy_trajectory_gap_m` with the degraded history as the second condition, with its `_se_m`. |
| `policy_probe_gap_floor_m`          | The real cross-seed floor of the probe run.                                                    |
| `policy_probe_gap_ratio`            | The largest strongest-level gap over the floor, across kinds.                                  |

The ratio is a measurement, not a pass/fail decision. `policy_probe_metadata` records the model,
revision, GPUs, seeds, sampling parameters, cameras, timestamps and levels, so a consumer can check
them against `policy_metadata` and the trajectories file. A missing or invalid probe file adds
`policy_probe_absent_reason` and no probe values.

## Optional render quality scoring

The NuRec Quality Classifier scores the RGB frames the benchmark already renders for the selected
camera. It gives each frame an artifact severity score without needing a ground-truth image.

To enable scoring with a local classifier checkpoint, add these options to the benchmark command:

```bash
--with render_quality_classifier --set QUALITY_CLASSIFIER_CHECKPOINT=/absolute/path/to/classifier.pt
```

`QUALITY_CLASSIFIER_CHECKPOINT` is the classifier's model file, not the reconstruction checkpoint
passed to `--checkpoint`. Use a trusted TorchScript file. For hosted weights, see the
[Hugging Face example](../../../workflows/av_benchmark/README.md#use-a-checkpoint-from-hugging-face).

The benchmark writes `frames.csv` and `summary.json` under `metrics/rgb/render_quality/`.
The CSV gives each frame a severity score from 0 (best) to 1 (worst). The summary identifies
which five consecutive frames had the worst average score and records the checkpoint's SHA-256.
`metrics/benchmark_row.json` reports the window's average **quality** as
`render_quality_worst_5_frame_mean` (higher is better). On success, `render_quality_metadata` identifies the classifier and frame counts.
If the classifier fails, the row records `render_quality_worst_5_frame_mean_absent_reason` instead.
With scoring disabled, none of these fields are added.

## Detection consistency

`eval-detection-consistency` measures front-camera vehicle and VRU detection consistency. It runs a
COCO object detector on the render camera's NuRec frames and the recorded frames with the same timestamp.

No detector ships with the benchmark: bring your own. Set `DET_MODEL` to a transformers
object-detection checkpoint, a local directory or a Hugging Face id (with `DET_MODEL_REVISION` for the
commit), or pass `--model`/`--model-revision` to the command. Without one the stage writes an absent
reason. The reference detector is D-FINE-L ([D-FINE](https://github.com/Peterande/D-FINE), Apache-2.0),
`ustc-community/dfine-large-coco` at revision `aa8f8211545e4cff5adf52ea512f9ac74a9824ec` on Hugging Face;
check its licence terms for your use before downloading. Hub ids download into `HF_HOME`; set
`HF_HUB_OFFLINE=1` with a pre-filled cache where there is no network. `detection_metadata.detector`
records the checkpoint, the hub commit it resolved to (or the SHA-256 of a local directory's weights;
a checkpoint with neither is refused), the processor configuration and library versions.

Every `DET_SAMPLE_EVERY`-th frame pair (default 10) is used; the selected frame names and the SHA-256 of
their list are recorded, so two runs can be checked for the same frames. Render and recorded frame must
have the same resolution. The camera's ego mask is set to black in both images before detection and its SHA-256
is recorded; detections are kept wherever they fall, including boxes that overlap the masked region. Detections above `DET_CONFIDENCE`
(default 0.5) of the same COCO label match one-to-one at IoU of at least `DET_IOU` (default 0.5),
maximising the number of matches first and their total IoU second. Counts are summed over frames and
pooled into the object-metric groups: vehicle (car, truck, bus, train) and VRU (person, bicycle,
motorcycle). Other labels are not reported. Compare releases only on the same clips, timestamps and
settings, and re-run a baseline produced at another sampling rate.

| field                                | meaning                                                         |
| ------------------------------------ | --------------------------------------------------------------- |
| `detection_recall_{vehicle,vru}`     | TP / (TP + FN): recorded-frame detections present in the render |
| `detection_precision_{vehicle,vru}`  | TP / (TP + FP): render detections present in the recorded frame |
| `detection_{tp,fp,fn}_{vehicle,vru}` | pooled counts                                                   |
| `detection_frame_count`              | frame pairs evaluated                                           |
| `detection_metadata`                 | detector, thresholds, sampling, frame selection, camera, groups |

Recorded-frame detections are pseudo-ground-truth, not annotations; objects the detector misses in
both images do not count, and the values are not detector accuracy or 3D presence. Box matching
measures localization agreement as well as presence. A group with no recorded-frame detections in a
clip has no recall (an `_absent_reason`), not a pass; likewise for precision without render detections. Any failure of the stage, including a missing download, is
written as `detection_absent_reason` and does not stop the chain. The row reports values only; the
agreed reading is that recall and precision may each drop by at most 0.10 (absolute) per group against
the baseline release, with the same detector and settings. Omitting `--detection-consistency`
leaves the row unchanged.

## Release comparison

`bazel run //apps/av/benchmark:compare -- --candidate=DIR --baseline=DIR --output=compare.json`
compares a candidate build's rows with a baseline release's rows on the same clips; each directory
is searched for `benchmark_row.json` files. Each field is checked in one direction only: Tier 3
`policy_trajectory_gap_m` and `policy_trajectory_spread_change_m` may not rise, and Tier 2.5
`detection_recall_*` and `detection_precision_*` may not fall, by more than the larger of the
field's tolerance (0 and 0.10) and `K` = 2 times the uncertainty of the change. The uncertainty is
the rows' standard errors (binomial for detection counts), or the spread between the baseline and
`--repeat=DIR`, a second run of the baseline build; a repeat with another build, other clips or
other settings gives no verdict. Each field is reported per clip and pooled
(mean of clip changes for Tier 3, summed counts for Tier 2.5); the pooled result decides. The
tolerances and `K` are reported as unconfirmed parameters.

Rows whose policy settings (model, revision, dataset revision, GPUs, seeds, samples, `t0` count)
or detector, detection settings or evaluated frames (`frames_sha256`) differ give no verdict, as does a value missing on one side,
which is reported with its absent reason. The candidate's rows must come from one build
(`nre_version`) newer than the baseline's; an older build, the baseline's own build or one with
uncommitted changes gives no verdict, and rows without `nre_version` cannot pass. Exit status: 0 pass,
2 no verdict, 3 regressed.

## Cohort roll-up

`bazel run //apps/av/benchmark:rollup -- --clips=clips.txt --output=rows.csv ROW.json...` writes one CSV
line per clip in `clips.txt` (one clip ID per line), each metric followed by its `_absent_reason`: the
row's own reason, else the reason of the stage that produced it. A stage with no values in the cohort
keeps its reason column, filled with "not run for this cohort" when no row mentions it; the Tier 2.5
recall, precision, TP/FP/FN and frame-count columns are always present, with that reason before the
detector runs. Dictionaries and lists are written as JSON. Nothing is written, and the command exits
1, when a clip is missing, extra, duplicated or listed twice in `clips.txt`, a metric has both a value and a reason or neither, a row has a field the table
below does not list, or a reason looks transient (timeouts, connection errors, out of memory, 5xx,
rate limits), which calls for a rerun.

Clips scored by the quality classifier add a quality column and JSON metadata. If the classifier
cannot score a clip, its reason goes in `render_quality_worst_5_frame_mean_absent_reason`.
A cohort that never requested scoring keeps its existing CSV columns.

| column                              | reason column                          | content                                               |
| ----------------------------------- | -------------------------------------- | ----------------------------------------------------- |
| `clip_id`                           | -                                      | clip ID                                               |
| `expected_camera_count`             | -                                      | cameras of the reconstruction                         |
| `warnings`                          | -                                      | JSON list, such as `camera_dropout:N/M`               |
| `gpu_driver_version`                | `gpu_driver_version_absent_reason`     | GPU kernel driver version                             |
| `nre_version`                       | `fidelity_absent_reason`               | NuRec version recorded by validation                  |
| `hardware`                          | `fidelity_absent_reason`               | hardware recorded by validation                       |
| `metrics_schema_version`            | `fidelity_absent_reason`               | validation metrics schema                             |
| `camera_count`                      | `fidelity_absent_reason`               | cameras with validation results                       |
| `camera_psnr_*cam`                  | `fidelity_absent_reason`               | validation PSNR over all cameras                      |
| `lidar_*`                           | `fidelity_absent_reason`               | LiDAR distance MAE, return agreement, raydrop IoU     |
| `camera_psnr`                       | `rgb_absent_reason`                    | render-camera PSNR, static mask                       |
| `camera_ssim`                       | `rgb_absent_reason`                    | render-camera SSIM, static mask                       |
| `camera_lpips`                      | `rgb_absent_reason`                    | render-camera LPIPS, static mask                      |
| `rgb_frame_count`                   | `rgb_absent_reason`                    | frames behind the image metrics                       |
| `render_camera_count`               | `rgb_absent_reason`                    | cameras behind the image metrics                      |
| `render_quality_worst_5_frame_mean` | `rgb_absent_reason`                    | worst five-frame average quality (higher is better)   |
| `render_quality_metadata`           | -                                      | JSON: classifier version, window size and frame count |
| `single_camera_render_rate_fps`     | `render_rate_absent_reason`            | render rate                                           |
| `render_rate_timing_method`         | `render_rate_absent_reason`            | `cuda_event` or `wall_clock`                          |
| `render_ms_mean`                    | `render_rate_absent_reason`            | mean render time per frame                            |
| `object_*`                          | `object_level_absent_reason`           | object-level scores and counts, overall and per group |
| `reconstruction_seconds`            | `reconstruction_seconds_absent_reason` | reconstruction time                                   |
| `phase_seconds_*`                   | `reconstruction_seconds_absent_reason` | reconstruction time per phase                         |
| `detection_metadata`                | -                                      | JSON, see detection consistency                       |
| `detection_*`                       | `detection_absent_reason`              | detection consistency per group                       |
| `policy_metadata`                   | -                                      | JSON, see open-loop policy metrics                    |
| `policy_trajectory_*`               | `policy_absent_reason`                 | open-loop policy metrics                              |
| `policy_t0_count`                   | `policy_absent_reason`                 | `t0` behind the policy metrics                        |
| `policy_probe_metadata`             | -                                      | JSON, see the policy probe                            |
| `policy_probe_*`                    | `policy_probe_absent_reason`           | policy probe gaps, floor and ratio                    |
