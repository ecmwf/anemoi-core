# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Callbacks that keep torch.compile artifacts between runs."""

import logging

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback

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
    """

    def __init__(self, compile_cache_file: str, save_after_steps: int = 10) -> None:
        super().__init__()
        self.compile_cache_file = compile_cache_file
        self.save_after_steps = save_after_steps
        self._saved_after_training = False
        self._saved_after_validation = False

    def setup(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        """Load the compile artifacts before the first compilation."""
        del trainer, pl_module, stage
        load_compile_cache(self.compile_cache_file)

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Mark the start of a training step for CUDA graphs, and save the artifacts one time."""
        del pl_module, batch, batch_idx
        torch.compiler.cudagraph_mark_step_begin()

        if not self._saved_after_training and trainer.global_step >= self.save_after_steps:
            save_compile_cache(self.compile_cache_file)
            self._saved_after_training = True

    def on_validation_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: object,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Mark the start of a validation step for CUDA graphs, and save the artifacts one time."""
        del pl_module, batch, dataloader_idx
        torch.compiler.cudagraph_mark_step_begin()

        if trainer.sanity_checking or self._saved_after_validation:
            return
        if batch_idx == self.save_after_steps:
            save_compile_cache(self.compile_cache_file)
            self._saved_after_validation = True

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
