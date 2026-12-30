<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nighttime Car2Sim presets

`car2sim_night` increases temporal appearance capacity for nighttime reconstruction:

| Layer                | Fourier dimension |
| -------------------- | ----------------: |
| Background           |                20 |
| Road                 |                 3 |
| Dynamic vehicle body |                20 |

Keep the existing production config and input arguments, and add
`--night-config=car2sim_night` to the training command. Automatic selection supports
these entrypoints under `configs/apps/prod/Hyperion-8.1/`:

- `car2sim` and `car2sim_6cam`: the six-camera LiDAR recipe.
- `car2sim_lidarfree`, `car2sim_lidarfree_rwd` and `car2sim_lidarfree_ssr`:
  the LiDAR-free family.

Other entrypoints, including four/eight/ten-camera, 15k, LiDAR-evaluation, SQA,
Hyperion-10 and experimental descendants, are outside this preset's automatic
selection scope. A fresh training run requesting automatic night selection with an
unsupported config raises a descriptive error before reading clip metadata or
starting training, including for daytime clips. Omit `--night-config` to keep
using that recipe unchanged. Registry-relative, repository-relative and absolute
paths to supported configs are accepted, with or without `.yaml`.

The NCore GPS/UTC classifier selects this preset for nighttime clips. Daytime clips and
clips with missing metadata keep their base settings. Omitting `--night-config`
also keeps the base settings. Validation and resumed runs use their saved
configuration without reselecting the night preset. With `resume=auto`, selection
still runs when no checkpoint exists; a found checkpoint keeps resume behavior.
For a known nighttime clip
without metadata, the explicit Hydra override `nighttime=car2sim_night` selects it.

Only the three dimensions above change. Initialization, optimizer schedules,
vehicle-light layers, camera settings, training budget and ordinary SAM
preprocessing stay with the selected production recipe. This preset does not
require expanded light-source masks. Higher capacity can increase training cost;
it is an optional quality setting, not a new default.

Existing configs and commands need no new fields: omitting `--night-config`
bypasses automatic selection and metadata reads. The supported-config restriction
applies only to automatic `car2sim_night` selection, not to other night presets.
To adopt a custom night preset in an older YAML, add `- /nighttime: null` after
`_self_` in its defaults list. Explicit Hydra selections, including `~nighttime`
to disable the overlay, take precedence over automatic selection. Manually
composing an overlay does not establish quality validation for another recipe.
