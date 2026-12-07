# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Loss and gradient norm of the first training steps, to compare runs that should compute the same thing.

    diagnostics.callbacks=[...,{_target_:anemoi.training.diagnostics.callbacks.grad_norm.GradientNormLogger}]

Rank 0 prints one line per step for the first ``max_steps`` steps:

    [gradnorm] step=<i> loss=<loss> grad_norm=<L2 norm of all gradients> grad_abs_sum=<L1 norm>

The gradients are read before the optimizer step, i.e. after their reduction over the model group and the replicas, so
every rank holds the same values. With the same seed, runs that differ only in the size of the model group, the
partition or the sharding strategy should agree up to the rounding of the floating-point sums. The norms need a device
synchronisation, hence the limit to the first steps: keep ``max_steps`` below the start of the timed window.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from typing import Any

import torch
from pytorch_lightning.callbacks import Callback

if TYPE_CHECKING:
    import pytorch_lightning as pl


class GradientNormLogger(Callback):
    """Print the loss and the norm of the reduced gradient on rank 0 for the first ``max_steps`` steps."""

    def __init__(self, max_steps: int = 40) -> None:
        super().__init__()
        self.max_steps = int(max_steps)
        self._loss = float("nan")

    def on_before_backward(self, trainer: pl.Trainer, pl_module: pl.LightningModule, loss: torch.Tensor) -> None:
        del pl_module
        if trainer.global_rank == 0 and trainer.global_step < self.max_steps:
            self._loss = float(loss.detach().double())

    def on_before_optimizer_step(self, trainer: pl.Trainer, pl_module: pl.LightningModule, optimizer: Any) -> None:
        del optimizer
        if trainer.global_rank != 0 or trainer.global_step >= self.max_steps:
            return
        sq = torch.zeros((), dtype=torch.float64, device=pl_module.device)
        ab = torch.zeros((), dtype=torch.float64, device=pl_module.device)
        for p in pl_module.parameters():
            if p.grad is not None:
                g = p.grad.detach().double()
                sq += g.square().sum()
                ab += g.abs().sum()
        sys.stdout.write(
            f"[gradnorm] step={trainer.global_step} loss={self._loss:.10e} "
            f"grad_norm={float(sq.sqrt()):.10e} grad_abs_sum={float(ab):.10e}\n",
        )
        sys.stdout.flush()
