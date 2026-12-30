# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cProfile
import logging
import time

from typing import Optional

import click
import numpy as np

import nurec.systems

from nurec.config.parse import parse_typed_config
from nurec.run.main import setup_environment_and_logger
from nurec.systems.gaussians import InProcessInstantNuRecInitializer
from nurec.utils.glibc_malloc import tune_glibc_malloc
from nurec.utils.profiling import ScopedTimer


@click.command("profile-dataloader")
@click.option(
    "--config-name",
    type=str,
    help="Hydra config to load - has to contain a dataset specification",
    required=True,
)
@click.option(
    "--cprofiler-output",
    type=str,
    help="If set, cProfile output will be written to the specified file",
    required=False,
    default=None,
)
@click.option(
    "--max-batches",
    type=click.IntRange(min=1),
    help="If set, stop after this many training batches (default: one epoch of the training dataloader)",
    required=False,
    default=None,
)
@click.option(
    "--sample-n-iterations",
    type=click.IntRange(min=1),
    help="Number of batches per reported throughput sample",
    required=False,
    default=100,
)
@click.argument("hydra-args", nargs=-1)
def profile_dataloader(
    config_name: str,
    cprofiler_output: Optional[str],
    hydra_args: list[str],
    max_batches: Optional[int] = None,
    sample_n_iterations: int = 100,
) -> None:
    """Entry point to profile dataloader - pulls training batches in isolation and reports associated timings

    Reports the time of the system setup (incl. the dataset setup) and the throughput of the training dataloader. With
    `scopedtimer.enabled=true scopedtimer.verbosity=SUMMARY`, the summary also contains the per-phase dataset setup
    timings (`NCOREDataSource.setup/*`) and the per-sample read / decode timings of the dataloader (with
    `datamodule.train_num_workers=0` all of them are measured in the main process, otherwise in the workers).
    """

    # Match the training entrypoint's allocator settings so host timings are comparable.
    tune_glibc_malloc()
    config = parse_typed_config(config_name=config_name, hydra_args=hydra_args)

    in_process_instant_nurec_initializer: InProcessInstantNuRecInitializer | None = None
    if config.in_process_instant_nurec is not None:
        # Match the training entrypoint's lazy dependency boundary. Setup runs
        # before the measured dataloader loop, so profiling an in-process instant_nurec training
        # config observes the same initialized system without timing the producer.
        from nurec.run.in_process_instant_nurec import initialize_from_instant_nurec_in_memory

        in_process_instant_nurec_initializer = initialize_from_instant_nurec_in_memory

    setup_environment_and_logger(config)
    logging.getLogger(__name__).info("RUN 🆔: %s", config.run_id)

    # Make the system
    system = nurec.systems.make(
        config.system.name,
        config,
        in_process_instant_nurec_initializer=in_process_instant_nurec_initializer,
    )
    setup_start_sec = time.perf_counter()
    system.setup("train")  # setup is needed to initialize model parameters from datasource
    setup_sec = time.perf_counter() - setup_start_sec
    print(f"system setup: {setup_sec:.2f} s")

    # Pull batches to estimate performance of dataloader and print timings
    loop_start_sec = start_time_sec = time.time()
    samples: list[float] = []
    n_batches = 0

    # Init cProfile conditionally
    profiler = cProfile.Profile()
    if cprofiler_output is None:
        profiler.disable()
    else:
        profiler.enable()

    for batch_idx, _ in enumerate(system.datamodule.train_dataloader()):
        n_batches = batch_idx + 1
        if (batch_idx + 1) % sample_n_iterations == 0:
            samples.append(1 / ((time.time() - start_time_sec) / sample_n_iterations))

            print(f"{sample_n_iterations} iter average: {samples[-1]} it/s")

            start_time_sec = time.time()
        if max_batches is not None and n_batches >= max_batches:
            break
    loop_sec = time.time() - loop_start_sec

    if cprofiler_output is not None:
        profiler.dump_stats(cprofiler_output)
        print(f"cProfile output written to {cprofiler_output}")

    if samples:
        print(f"median {sample_n_iterations} iter average {np.median(samples)} it/s")
    else:
        print(f"no complete {sample_n_iterations} iter sample ({n_batches} batches), see the overall throughput below")
    print(
        f"{n_batches} batches in {loop_sec:.2f} s ({n_batches / loop_sec if loop_sec > 0 else float('nan'):.2f} it/s"
        " incl. dataloader worker startup)"
    )

    # Print the timer summary (incl. the dataloader workers' timings) before exiting
    ScopedTimer.print_summary()
