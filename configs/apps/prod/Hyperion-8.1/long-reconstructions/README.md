<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Long-reconstruction presets

`car2sim_1mile.yaml` (one mile): GEM-X bodies via `gemx_body_lidar` plus
motion-basis pedestrians, an elevation-aware unicycle prior on rigids, 20 Fourier
bands frozen until step 33,333, SelectiveAdam on all layers including density
and scale, and visible-only MCMC noise plus opacity-only relocation on
`dynamic_rigids`.

`car2sim_2mile.yaml`: every route-length-dependent value is 2x. For other
lengths, scale those keys by miles.

Dataset layout: see the header of `car2sim_1mile.yaml`.

```sh
bazel test //nurec/config:car2sim_long_reconstruction_config_test
```
