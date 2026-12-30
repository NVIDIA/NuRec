<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Config Inheritance

[Author the app config](../SKILL.md#author-the-app-config) fills the shared 3DGUT template and its
mixins from [`assets/`](../assets/) for the shard. NuRec composes the resulting files in
`<nurec_output_dir>` with its bundled base configs and option blocks:

```mermaid
flowchart TD
    subgraph bases["Bundled base configs"]
        dynbase["Dynamic<br/>_base_3dgut_dynamic"]
        statbase["Static<br/>_base_3dgut_static"]
    end
    opts["Option blocks<br/>apps/prod/options/, apps/prod/Hyperion-8.1/options/<br/>(and the MCMC mixin)"]

    baseSw{{"Base: Dynamic or Static"}}
    dynbase --> baseSw
    statbase --> baseSw

    dyn["Dynamic layers<br/>_dynamic_layers_mixin.yaml<br/>(pedestrian model, MCMC policy, label_classes)"]
    opts --> dyn

    lidar["LiDAR workflow<br/>_workflow_lidar.yaml<br/>(LiDAR IDs)"]
    template["Shared 3DGUT template<br/>3dgut_template.yaml<br/>(cameras, video FPS, MCMC, resolution, checkpoints, metrics)"]
    baseSw --> template
    opts --> template
    dyn -. Dynamic only .-> template
    lidar --> template

    template --> final["Launched config<br/>e.g., waymo_3dgut_lidar.yaml<br/>(--config-name)"]
```

The hexagon selects one base, and the dashed arrow marks the mixin used only with the dynamic base.
The template lists the selected base and mixins; the LiDAR workflow mixin sets the LiDAR IDs.
The `defaults` list is in `3dgut_template.yaml`, and the selected IDs are under `dataset.lidar_ids` in `_workflow_lidar.yaml`.
run-nurec keeps the mixin filenames and saves the filled template as `<data.name>_3dgut_lidar.yaml`
(for example, `waymo_3dgut_lidar.yaml`). Standalone inputs without `data.name` use `3dgut_lidar.yaml`.
