# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Benchmark model training with uncached and local SSD cache dataset reads."""

import logging
import os
import shutil
import tempfile
import time
from copy import deepcopy
from functools import cached_property
from pathlib import Path
from statistics import median

import pytest
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from omegaconf import DictConfig
from pytorch_lightning.profilers import SimpleProfiler

from anemoi.training.train.train import AnemoiTrainer

LOGGER = logging.getLogger(__name__)


class _EpochTimer(pl.Callback):
    def __init__(self) -> None:
        self.durations = []
        self.cache_stats = []
        self.dataloader_wait_seconds = 0.0
        self._started_at = None
        self._cache_before = None

    @staticmethod
    def _sync() -> None:
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

    @staticmethod
    def _cache_counts(trainer: pl.Trainer) -> tuple[int, int] | None:
        cache = trainer.datamodule.cache
        if cache is None:
            return None
        return tuple(counter.value for counter in (cache.cache_hits_local, cache.cache_misses))

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        self._sync()
        self._cache_before = self._cache_counts(trainer)
        self._started_at = time.perf_counter()

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        self._sync()
        self.durations.append(time.perf_counter() - self._started_at)
        counts = self._cache_counts(trainer)
        if counts is not None:
            self.cache_stats.append(
                tuple(after - before for after, before in zip(counts, self._cache_before, strict=True)),
            )


class _BenchmarkTrainer(AnemoiTrainer):
    def __init__(self, config: DictConfig, timer: _EpochTimer, profiler: SimpleProfiler) -> None:
        self._timer = timer
        self._profiler = profiler
        super().__init__(config)

    @cached_property
    def profiler(self) -> SimpleProfiler:
        return self._profiler

    @cached_property
    def callbacks(self) -> list[pl.Callback]:
        return [*super().callbacks, self._timer]


def _run_training(config: DictConfig, cache_root: Path | None = None) -> _EpochTimer:
    config = deepcopy(config)
    config.training.max_epochs = 3
    config.dataloader.limit_batches.validation = 0
    config.diagnostics.print_memory_summary = False
    config.diagnostics.log.mlflow.enabled = False
    config.system.hardware.cache_dir = None if cache_root is None else str(cache_root)

    timer = _EpochTimer()
    profiler = SimpleProfiler()
    trainer = _BenchmarkTrainer(config, timer, profiler)
    trainer.datamodule.ds_train.shuffle = False
    trainer.train()
    timer.dataloader_wait_seconds = sum(
        profiler.recorded_durations.get("[_TrainingEpochLoop].train_dataloader_next", ()),
    )
    return timer


@pytest.mark.multigpu
@pytest.mark.slow
def test_ssd_cache_training_runtime(
    benchmark_config: tuple[DictConfig, str],
) -> None:
    """Compare uncached and local SSD cache training."""
    config, test_case = benchmark_config
    required_gpus = int(config.system.hardware.num_gpus_per_node)
    if torch.cuda.device_count() < required_gpus:
        pytest.skip(f"benchmark requires {required_gpus} GPUs, found {torch.cuda.device_count()}")
    cache_root = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    run_id = os.environ.get("SLURM_JOB_ID", "local")
    local_cache_root = cache_root / f"anemoi-cache-benchmark-local-{run_id}"
    local_cache_root.mkdir(parents=True, exist_ok=True)

    uncached = _run_training(config)
    cached = _run_training(config, local_cache_root)

    assert len(uncached.durations) == len(cached.durations) == 3
    assert cached.cache_stats[0][1] > 0, "cold epoch did not populate the cache"

    no_cache_seconds = median(uncached.durations)
    cold_cache_seconds = cached.durations[0]
    warm_cache_seconds = median(cached.durations[1:])
    rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("LOCAL_RANK", 0))
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        LOGGER.info(
            "%s SSD cache benchmark: no_cache=%.3fs cold=%.3fs warm=%.3fs "
            "cold_speedup=%.3fx warm_speedup=%.3fx cache_stats=%s "
            "dataloader_wait(no_cache,cached)=%s",
            test_case,
            no_cache_seconds,
            cold_cache_seconds,
            warm_cache_seconds,
            no_cache_seconds / cold_cache_seconds,
            no_cache_seconds / warm_cache_seconds,
            cached.cache_stats,
            (uncached.dataloader_wait_seconds, cached.dataloader_wait_seconds),
        )
        shutil.rmtree(local_cache_root)
    if dist.is_initialized():
        dist.barrier()
