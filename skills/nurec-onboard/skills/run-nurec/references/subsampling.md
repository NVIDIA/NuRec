<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Image Subsampling

How to trade training resolution for wall-clock time. The authored config trains
at full resolution by default; see
[Author the app config](../SKILL.md#author-the-app-config) for the
three settings that control it and the pre-launch check every run applies.

## Opting in

Subsampling is the dominant wall-clock lever -- factor 4 is roughly a 3-4× per-step speedup -- so a long sequence or a wide camera set can be worth trading down. Opt in by changing all three `/image_resolution/camera` overrides in the authored config to `relative_2` (or `relative_4`). The `/apps/prod/options/subsampling/3dgut: batch_sampler_N` blocks select a resolution for the training sampler only, and the authored config's later override takes precedence.

## Image-dimension constraint

Factor `N` requires every camera image's H and W to be divisible by `N`; the pixel sampler tiles the image into NxN super-pixels and assumes a whole-tile partition. With non-divisible dimensions training fails at startup before the first optimizer step. Factor 1 divides every dimension, so this binds only on a run that opted into 2 or 4; the lowest-friction fix there is to step the factor down until it divides H and W cleanly across every camera in the shard, since padding or cropping at converter time costs a converter re-run.

## Step down before launch

Before launching a run that opted into 2 or 4, select the largest value in `[4, 2, 1]` that is no greater than the requested factor and divides every selected camera width and height. For example, keep a request for `2` even when all dimensions are divisible by `4`. Set all three overrides to the corresponding `relative_<N>` option. If the recipe cannot express it, fail before launch and report the exact config patch needed.
