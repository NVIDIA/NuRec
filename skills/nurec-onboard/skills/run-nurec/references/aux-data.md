<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Auxiliary Data Options

`ncore-aux-data` options beyond the ones the
[Generate auxiliary data](../SKILL.md#generate-auxiliary-data) command sets, and
background on ego-mask estimation.

## Flags

Options with their defaults:

| Data                   | Flag                                           | Default       |
| ---------------------- | ---------------------------------------------- | ------------- |
| Semantic segmentation  | `--segmentation-backend`                       | `mask2former` |
| LiDAR seg + visibility | `--lidar-seg-camvis` / `--no-lidar-seg-camvis` | enabled       |
| DINOv2 features        | `--dinov2-backend`                             | `none`        |
| Ego mask estimation    | `--ego-mask` / `--no-ego-mask`                 | enabled       |
| Ego mask sampling rate | `--ego-mask-samples-per-second`                | 0.2           |
| Ego mask cameras       | `--ego-mask-camera-id` (repeatable)            | every camera  |
| Execution mode         | `--serial-mode` / `--parallel-mode`            | serial        |
| GPU workers per device | `--workers-per-gpu` (parallel mode only)       | 1             |

`//apps:nurec_tools` has no depth-estimation option; depth aux data is not part of this workflow.

**Execution mode.** Serial mode processes the sequence's camera and LiDAR tasks one after another. `--parallel-mode` runs them concurrently, with CPU workers sharing GPU workers (`--workers-per-gpu` per visible CUDA device). It requires `--zarr-store-type=itar` (the default) and `--segmentation-backend=mask2former`. A `--workers-per-gpu` value other than 1 without `--parallel-mode`, or passing both mode flags, is a usage error.

## Ego mask estimation

The estimator (promptless SAM2) returns its highest-scoring segment for every sampled frame; only an all-dark frame yields an empty mask. Mask quality depends on how well the segmentation works from that camera's perspective.

## Ego mask sampling rate

Use at least `1.0` regardless of duration. At the default `0.2` samples/sec a 5-second sequence yields only 1 sample — no aggregation occurs, just a single-frame estimate sensitive to that one frame's content. Setting the rate via the formula in [SKILL.md](../SKILL.md#generate-auxiliary-data) ensures robust majority voting while keeping compute proportional to sequence length.
