# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from lightning_fabric.strategies import SingleDeviceStrategy

from nurec.utils.checkpoint_transfer import stage_checkpoint_module, use_pinned_checkpoint_staging


class _CheckpointStagingStrategy(SingleDeviceStrategy):
    def module_to_device(self, module: torch.nn.Module) -> None:
        """Move inference weights after Fabric applies its precision policy."""
        stage_checkpoint_module(module, self.root_device)


def checkpoint_load_strategy(device: torch.device) -> SingleDeviceStrategy | str:
    """Use Fabric's auto strategy unless the single-device upload can use pinned staging."""
    if use_pinned_checkpoint_staging(device):
        return _CheckpointStagingStrategy(device)
    return "auto"
