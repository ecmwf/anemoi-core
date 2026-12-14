# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import contextlib
import gc
import logging
import time

import psutil
import pytest
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.cuda import empty_cache
from torch.cuda import reset_peak_memory_stats

from anemoi.training.diagnostics.benchmark_server import (
    benchmark,
    track_dataloader_benchmark_results,
)
from anemoi.training.train.profiler import AnemoiProfiler
from anemoi.training.utils import seeding
from anemoi.training.utils.seeding import choose_base_seed

LOGGER = logging.getLogger(__name__)


# Record total process tree RSS before the benchmark
def get_tree_rss_mib() -> float:
    """Sum RSS of current process and all children (in MiB)."""
    proc = psutil.Process()
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            total += child.memory_info().rss
    return total / (1024 * 1024)


@pytest.mark.multigpu
@pytest.mark.mlflow
@pytest.mark.slow
def test_benchmark_training_dataloader(
    benchmark_config: tuple[DictConfig, str],  # cfg, benchmarkTestCase,
    monkeypatch: pytest.MonkeyPatch,
    pytestconfig: pytest.Config,
) -> None:
    """Runs a benchmark for dataloader performance, testing MultiDataset batch sampling speed."""
    from anemoi.training.data.datamodule import AnemoiDatasetsDataModule

    cfg, test_case = benchmark_config

    # The datamodule is used without a trainer, so the base seed is picked here; with
    # no seed in the config every benchmark run draws a new one. It is reset after the test.
    base_seed = choose_base_seed(cfg.training.seed, checkpoint_seed=None)
    monkeypatch.setattr(seeding, "_base_seed", base_seed)
    LOGGER.info("Benchmarking dataloader for configuration: %s (seed=%s)", test_case, base_seed)

    # Initialize task
    task = instantiate(cfg.task)

    # Initialize datamodule
    datamodule = AnemoiDatasetsDataModule(config=cfg, task=task)

    # Get training dataloader
    train_dataloader = datamodule.train_dataloader()

    rss_before = get_tree_rss_mib()
    LOGGER.info("Process tree RSS before benchmark: %.2f MiB", rss_before)

    # Benchmark batch sampling speed
    num_batches_to_test = 100
    LOGGER.info("Testing %d batches from MultiDataset", num_batches_to_test)

    start_time = time.perf_counter()
    batch_count = 0

    for batch_idx, batch in enumerate(train_dataloader):
        if batch_idx >= num_batches_to_test:
            break
        batch_count += 1

        # Log first batch structure
        if batch_idx == 0:
            LOGGER.info("First batch structure:")
            for dataset_name, source in batch.items():
                data = source.data
                size_mb = data.nelement() * data.element_size() / (1024 * 1024)
                LOGGER.info(
                    "  Dataset '%s': shape %s, dtype %s, size %.2f MB",
                    dataset_name,
                    data.shape,
                    data.dtype,
                    size_mb,
                )

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    # Calculate performance metrics
    batches_per_second = batch_count / elapsed_time
    time_per_batch_ms = (elapsed_time / batch_count) * 1000

    # Record total process tree RSS after the benchmark
    rss_after = get_tree_rss_mib()

    LOGGER.info("Dataloader Performance Results:")
    LOGGER.info("  Total batches: %d", batch_count)
    LOGGER.info("  Total time: %.2f seconds", elapsed_time)
    LOGGER.info("  Throughput: %.2f it/s", batches_per_second)
    LOGGER.info("  Time per batch: %.2f ms", time_per_batch_ms)
    LOGGER.info("  Process tree RSS before: %.2f MiB", rss_before)
    LOGGER.info("  Process tree RSS after:  %.2f MiB", rss_after)
    LOGGER.info("  Process tree RSS delta:  %.2f MiB", rss_after - rss_before)
    mlflow_cfg = cfg.diagnostics.log.mlflow
    track_dataloader_benchmark_results(
        test_case,
        batches_per_second,
        tracking_uri=mlflow_cfg.tracking_uri,
        authentication=mlflow_cfg.authentication,
        experiment_name=mlflow_cfg.experiment_name,
        update_reference=pytestconfig.getoption("update_reference"),
    )


@pytest.mark.multigpu
@pytest.mark.mlflow
@pytest.mark.slow
def test_benchmark_training_cycle(
    benchmark_config: tuple[DictConfig, str],  # cfg, benchmarkTestCase, task
    pytestconfig: pytest.Config,
) -> None:
    """Runs a benchmark and then compares the results against a reference run in MLflow."""
    cfg, test_case = benchmark_config
    LOGGER.info("Benchmarking the configuration: %s", test_case)

    # Reset memory logging and free all possible memory between runs
    # this ensures we report the peak memory used during each run,
    # and not the peak memory used by the run with the highest memory usage
    reset_peak_memory_stats()
    empty_cache()
    gc.collect()
    # Run model with profiler. The run, its profiler reports and the memory snapshot
    # are logged to MLflow.
    profiler = AnemoiProfiler(cfg)
    profiler.profile()

    benchmark(cfg, test_case, run_id=profiler.run_id, update_reference=pytestconfig.getoption("update_reference"))
