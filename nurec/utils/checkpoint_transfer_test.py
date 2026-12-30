# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch

from nurec.utils import checkpoint_transfer as transfer


@pytest.mark.parametrize(
    ("ordinal", "allow_staging", "staging"),
    [(1, True, True), (1, False, False), (0, True, False)],
)
def test_load_checkpoint_module_respects_loader_eligibility(monkeypatch, ordinal, allow_staging, staging):
    device = torch.device("cuda", ordinal)
    model = SimpleNamespace(model=torch.nn.Linear(1, 1))
    load = Mock(return_value=model)
    context = MagicMock()
    order = Mock(load=load, upload=Mock(), context=context)
    monkeypatch.setattr(transfer, "use_pinned_checkpoint_staging", lambda target: target.index == 1)
    monkeypatch.setattr(transfer, "_apply_pinned_upload", order.upload)

    assert (
        transfer.load_checkpoint_module(
            order.load,
            "checkpoint",
            device=device,
            allow_staging=allow_staging,
            module_attr="model",
            load_context=context,
            batch_size=2,
        )
        is model
    )
    assert order.mock_calls == [
        call.context.__enter__(),
        call.load("checkpoint", device="cpu" if staging else device, batch_size=2),
        call.context.__exit__(None, None, None),
        *([call.upload(model.model, device)] if staging else []),
    ]


@pytest.mark.parametrize(("staging", "map_location"), [(False, None), (True, "cpu")])
def test_load_checkpoint_module_applies_raw_state_dict_before_staging(monkeypatch, staging, map_location):
    device = torch.device("cuda:0")
    model = torch.nn.Linear(1, 1, bias=False)
    weights = {"weight": torch.ones_like(model.weight)}
    load_state = Mock(return_value=weights)
    upload = Mock(side_effect=lambda module, target: torch.testing.assert_close(module.weight, weights["weight"]))
    monkeypatch.setattr(torch, "load", load_state)
    monkeypatch.setattr(transfer, "use_pinned_checkpoint_staging", lambda target: staging)
    monkeypatch.setattr(transfer, "_apply_pinned_upload", upload)

    assert transfer.load_checkpoint_module(Mock(return_value=model), device=device, state_dict_path="weights") is model
    load_state.assert_called_once_with("weights", weights_only=True, map_location=map_location)
    assert upload.call_count == int(staging)
    torch.testing.assert_close(model.weight, weights["weight"])


def test_checkpoint_restore_location_honors_cpu_and_preserves_saved_devices(monkeypatch):
    monkeypatch.setattr(transfer, "use_pinned_checkpoint_staging", lambda device: False)

    assert transfer.checkpoint_restore_location("cpu") == "cpu"
    assert transfer.checkpoint_restore_location("cuda:0") is None


def test_stage_checkpoint_module_without_class_to(monkeypatch):
    monkeypatch.setattr(transfer, "use_pinned_checkpoint_staging", lambda device: True)
    model = MagicMock()

    assert transfer.stage_checkpoint_module(model, "cuda:0") is model
    model._apply.assert_called_once()
    model.to.assert_not_called()


@pytest.fixture
def stage_on_cuda(monkeypatch):
    """Exercise staging in GPU CI, including GPUs where deployment is disabled."""
    if not torch.cuda.is_available():
        pytest.skip("The transfer test needs CUDA")
    monkeypatch.setattr(transfer, "use_pinned_checkpoint_staging", lambda device: True)
    monkeypatch.setattr(transfer, "_MIN_STAGED_BYTES", 1)
    monkeypatch.setattr(transfer, "_STAGING_BYTES", 7)
    return torch.device("cuda", torch.cuda.current_device())


def test_stage_checkpoint_module(stage_on_cuda):
    model = torch.nn.Linear(3, 2)
    model.register_buffer("strided", torch.arange(6).reshape(2, 3).T)
    expected = {name: value.clone() for name, value in model.state_dict().items()}

    assert transfer.stage_checkpoint_module(model, stage_on_cuda) is model
    for name, actual in model.state_dict().items():
        assert actual.device == stage_on_cuda and actual.stride() == expected[name].stride()
        torch.testing.assert_close(actual.cpu(), expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("status, error_expected", [(2, False), (1, True)])
def test_staging_falls_back_only_on_allocation_failure(stage_on_cuda, monkeypatch, status, error_expected):
    tensor = torch.arange(3)
    error = torch.AcceleratorError("pinned allocation failed")
    error.error_code = status  # type: ignore[attr-defined]

    def fail_pinned_allocation(*args, **kwargs):
        assert kwargs["pin_memory"]
        raise error

    monkeypatch.setattr(torch, "empty", fail_pinned_allocation)
    with pytest.raises(torch.AcceleratorError) if error_expected else nullcontext():
        result = transfer.checkpoint_tensor_transfer(stage_on_cuda)(tensor)
        torch.testing.assert_close(result.cpu(), tensor, rtol=0, atol=0)


def test_restore_shared_cuda_checkpoint_storage(stage_on_cuda):
    matrix = torch.arange(6, device=stage_on_cuda).reshape(2, 3)
    with io.BytesIO() as checkpoint:
        torch.save({"matrix": matrix, "view": matrix.T}, checkpoint)
        checkpoint.seek(0)
        restored = torch.load(
            checkpoint,
            weights_only=True,
            map_location=transfer.checkpoint_restore_location(stage_on_cuda),  # type: ignore[arg-type]
        )

    torch.testing.assert_close(restored["matrix"], matrix, rtol=0, atol=0)
    torch.testing.assert_close(restored["view"], matrix.T, rtol=0, atol=0, check_stride=True)
    assert restored["matrix"].untyped_storage().data_ptr() == restored["view"].untyped_storage().data_ptr()
