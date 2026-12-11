# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Callbacks for torch.compile: mark the steps for CUDA graphs."""

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback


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
