# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Partition native CUTLASS launches without changing the full tensor or loss.

The packaged TCNN FullLayer uses 128 columns per tile and identity swizzling.
CUDA grid Y permits 65535 blocks. Native padding must also fit this extent.
Every input row remains in order; autograd receives one concatenated output.
No chunk loss, averaging, optimizer step, sampling, or numerical masking occurs.
"""

CUDA_GRID_Y_BLOCKS = 65535
CUTLASS_BATCH_TILE = 128


def padded_launch_bound(granularity):
    extent = CUDA_GRID_Y_BLOCKS * CUTLASS_BATCH_TILE
    if granularity <= 0 or granularity > extent:
        raise ValueError("invalid native TCNN batch granularity")
    return extent // granularity * granularity


def partitioned_forward(original, module, x, row_bound, torch):
    if x.ndim != 2 or x.shape[0] <= row_bound:
        return original(module, x)
    # Each native call owns its usual autograd context. Cat passes the original
    # global loss gradients to all rows and accumulates the shared parameters.
    outputs = [original(module, x[start : start + row_bound]) for start in range(0, x.shape[0], row_bound)]
    return torch.cat(outputs, dim=0)


def install_tcnn_launch_partition():
    import torch

    from tinycudann import modules

    cls = modules.Module
    if getattr(cls, "_nre_grid_y_partition", False):
        return
    original = cls.forward
    bound = padded_launch_bound(int(modules._C.batch_size_granularity()))

    def forward(self, x):
        # Encoding-only kernels are unchanged. Only network GEMMs need this
        # launch geometry correction; scientific network settings are retained.
        if not isinstance(self, (modules.Network, modules.NetworkWithInputEncoding)):
            return original(self, x)
        if x.ndim == 2 and x.shape[0] > bound and not getattr(self, "_nre_partition_reported", False):
            print(
                f"NRE_TCNN_LAUNCH_PARTITION rows={x.shape[0]} native_row_bound={bound} "
                f"chunks={(x.shape[0] + bound - 1) // bound} retained_rows={x.shape[0]}",
                flush=True,
            )
            self._nre_partition_reported = True
        return partitioned_forward(original, self, x, bound, torch)

    cls._nre_original_forward = original
    cls.forward = forward
    cls._nre_grid_y_partition = True
