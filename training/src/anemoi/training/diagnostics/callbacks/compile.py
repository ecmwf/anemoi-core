# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Callbacks for torch.compile: keep the compile artifacts between runs, and mark the steps for CUDA graphs."""

import logging
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback

from anemoi.training.distributed.groups import get_my_model_comm_group
from anemoi.training.utils.compile import compile_cache_file
from anemoi.training.utils.compile import configure_compile_cache_environment
from anemoi.training.utils.compile import load_compile_cache
from anemoi.training.utils.compile import save_compile_cache

LOGGER = logging.getLogger(__name__)


class CompileCache(Callback):
    """Load the torch.compile artifacts before training starts, and save them during training.

    The artifacts are loaded one time in `setup`, before the sanity validation compiles the model.
    The artifacts are saved one time after `save_after_steps` training steps, and one time after
    `save_after_steps` validation batches. Thus, the file also contains the graphs of the
    validation step. The default of 10 steps lets the cache also contain other shapes and code paths
    (for example, the code path which uses the cached halo).

    `compile_cache_dir` contains one file for each rank of the model communication group, see
    `compile_cache_file`. Each rank loads the file for its position in its model communication group.
    Only the ranks of the first model communication group write the files. Thus, each file has
    one writer only.
    """

    def __init__(self, compile_cache_dir: Path | str, save_after_steps: int = 10) -> None:
        super().__init__()
        self.compile_cache_dir = Path(compile_cache_dir)
        self.save_after_steps = save_after_steps
        self._file: Path | None = None
        self._writes_file = False
        self._saved_after_training = False
        self._saved_after_validation = False

    def setup(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        """Find the cache file of this rank, and load the compile artifacts before the first compilation."""
        del pl_module, stage
        # Do this before the model compiles: inductor writes this setting into the code that it generates.
        configure_compile_cache_environment()

        model_comm_group_size = getattr(trainer.strategy, "model_comm_group_size", 1)
        model_comm_group_id, model_comm_group_rank, _ = get_my_model_comm_group(
            model_comm_group_size,
            trainer.global_rank,
            trainer.world_size,
        )
        self._file = compile_cache_file(self.compile_cache_dir, model_comm_group_rank, model_comm_group_size)
        self._writes_file = model_comm_group_id == 0
        load_compile_cache(self._file)

    def _save(self) -> None:
        if self._writes_file:
            save_compile_cache(self._file)

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Save the artifacts one time, after `save_after_steps` training steps."""
        del pl_module, batch, batch_idx
        if not self._saved_after_training and trainer.global_step >= self.save_after_steps:
            self._save()
            self._saved_after_training = True

    def on_validation_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: object,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Save the artifacts one time, after `save_after_steps` validation batches."""
        del pl_module, batch, dataloader_idx
        if trainer.sanity_checking or self._saved_after_validation:
            return
        if batch_idx == self.save_after_steps:
            self._save()
            self._saved_after_validation = True


class CompileCUDAGraphSteps(Callback):
    """Mark the start of each step for CUDA graphs, and remove the CUDA graph trees at the end of training.

    Compiled modules with mode="reduce-overhead" use CUDA graphs. `cudagraph_mark_step_begin()` tells
    them that a new step starts, thus they can reuse the memory of the previous step. Without CUDA graphs,
    this call has no effect.
    """

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Mark the start of a training step."""
        del trainer, pl_module, batch, batch_idx
        torch.compiler.cudagraph_mark_step_begin()

    def on_validation_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: object,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Mark the start of a validation step."""
        del trainer, pl_module, batch, batch_idx, dataloader_idx
        torch.compiler.cudagraph_mark_step_begin()

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Remove the CUDA graph trees at the end of training, to prevent a hang on exit.

        With compiled mappers that use CUDA graphs and model sharding, anemoi can hang on exit.
        A call to reset_cudagraph_trees() at the end of training prevents this.
        This function is an internal PyTorch API, thus it can be removed in a future PyTorch version.
        """
        del trainer, pl_module
        cudagraph_trees = getattr(torch._inductor, "cudagraph_trees", None)
        if cudagraph_trees is not None and hasattr(cudagraph_trees, "reset_cudagraph_trees"):
            cudagraph_trees.reset_cudagraph_trees()
