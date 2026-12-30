# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nurec.run.main import _require_final_checkpoint_path


@pytest.mark.parametrize("steps,interval", [(72154, 2776), (288614, 11101)])
def test_nondivisible_endpoint_requires_epoch_end_save(steps, interval):
    with pytest.raises(ValueError, match="save_on_train_epoch_end"):
        _require_final_checkpoint_path(steps, interval, False)
    _require_final_checkpoint_path(steps, interval, True)


def test_periodic_checkpoint_at_endpoint_is_sufficient():
    _require_final_checkpoint_path(100, 25, False)
