# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib

from unittest.mock import Mock

import pytest


# nurec.run re-exports each command under its module's name, so fetch the modules through importlib.
main_module = importlib.import_module("nurec.run.main")
profile_dataloader_module = importlib.import_module("nurec.run.profile_dataloader")


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    "module, command, next_step, kwargs",
    [
        (main_module, main_module.main, "assert_no_out_dir_override_in_resume", {}),
        (
            profile_dataloader_module,
            profile_dataloader_module.profile_dataloader,
            "parse_typed_config",
            {"cprofiler_output": None},
        ),
    ],
)
def test_entrypoint_tunes_malloc_before_anything_else(monkeypatch, module, command, next_step, kwargs):
    calls = Mock()
    calls.next_step.side_effect = _Stop
    monkeypatch.setattr(module, "tune_glibc_malloc", calls.tune)
    monkeypatch.setattr(module, next_step, calls.next_step)

    with pytest.raises(_Stop):
        command.callback(config_name="x", hydra_args=[], **kwargs)

    assert [name for name, _, _ in calls.mock_calls] == ["tune", "next_step"]


@pytest.mark.parametrize("option", ["--max-batches", "--sample-n-iterations"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_profile_dataloader_rejects_nonpositive_batch_counts_before_setup(monkeypatch, option, value):
    from click.testing import CliRunner

    parse_typed_config = Mock()
    monkeypatch.setattr(profile_dataloader_module, "parse_typed_config", parse_typed_config)

    result = CliRunner().invoke(profile_dataloader_module.profile_dataloader, ["--config-name=x", f"{option}={value}"])

    assert result.exit_code == 2, result.output
    assert option in result.output
    parse_typed_config.assert_not_called()


@pytest.mark.parametrize(
    "args, n_batches, expected_line",
    [
        # fewer batches than one sample window: no median of an empty sample list
        (["--max-batches=3"], 3, "no complete 100 iter sample (3 batches)"),
        (["--sample-n-iterations=2", "--max-batches=5"], 5, "median 2 iter average "),
    ],
)
def test_profile_dataloader_reports_throughput(monkeypatch, args, n_batches, expected_line):
    import warnings

    from types import SimpleNamespace

    from click.testing import CliRunner

    fetched: list[int] = []

    def train_dataloader():
        for index in range(100):
            fetched.append(index)
            yield index

    config = SimpleNamespace(in_process_instant_nurec=None, run_id="run", system=SimpleNamespace(name="system"))
    system = SimpleNamespace(setup=Mock(), datamodule=SimpleNamespace(train_dataloader=train_dataloader))
    monkeypatch.setattr(profile_dataloader_module, "tune_glibc_malloc", Mock())
    monkeypatch.setattr(profile_dataloader_module, "parse_typed_config", Mock(return_value=config))
    monkeypatch.setattr(profile_dataloader_module, "setup_environment_and_logger", Mock())
    monkeypatch.setattr(profile_dataloader_module.nurec.systems, "make", Mock(return_value=system))

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # e.g. numpy's "Mean of empty slice"
        result = CliRunner().invoke(profile_dataloader_module.profile_dataloader, ["--config-name=x", *args])

    assert result.exit_code == 0, result.output
    assert len(fetched) == n_batches
    assert expected_line in result.output
    assert "nan" not in result.output
    assert f"{n_batches} batches in " in result.output
