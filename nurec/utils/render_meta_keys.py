# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keys of the camera renderer's kept rendering meta that other modules read, in a module with no imports so the
renderer and its reader (the convergence tracker) share one spelling without importing each other."""

# The camera renderer's per-row radii (gsplat's radii reduced by amax over the trailing per-axis extent and flattened),
# kept in the meta while the renderer's keep_radii_per_row is on (the convergence tracker turns it on).
RADII_PER_ROW_KEY = "radii_per_row"
