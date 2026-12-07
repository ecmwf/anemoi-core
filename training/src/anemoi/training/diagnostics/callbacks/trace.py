# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""A torch profiler trace of a few training steps on chosen ranks.

    diagnostics.callbacks=[{_target_:anemoi.training.diagnostics.callbacks.trace.TraceCallback,
                            start_step:270,num_steps:2,out_dir:/path}]

Ranks: ``ANEMOI_TRACE_RANKS`` (comma-separated global ranks, default "0"). Each traced rank writes
``<out_dir>/trace-rank<r>.json``. Steps before ``start_step`` run without the profiler, so a timed window that ends
before ``start_step`` is not affected.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import torch
from pytorch_lightning.callbacks import Callback

if TYPE_CHECKING:
    import pytorch_lightning as pl


class TraceCallback(Callback):
    """Record CPU and CUDA activity of ``num_steps`` steps from ``start_step`` on the ranks in ANEMOI_TRACE_RANKS."""

    def __init__(self, start_step: int = 40, num_steps: int = 3, out_dir: str = ".") -> None:
        super().__init__()
        self.start, self.num, self.out_dir = int(start_step), int(num_steps), out_dir
        self.prof = None
        self.ranks = {int(r) for r in os.environ.get("ANEMOI_TRACE_RANKS", "0").split(",") if r}

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del pl_module, batch, batch_idx
        if trainer.global_rank in self.ranks and trainer.global_step == self.start and self.prof is None:
            self.prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            )
            self.prof.start()

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del pl_module, outputs, batch, batch_idx
        if self.prof is not None and trainer.global_step >= self.start + self.num:
            torch.cuda.synchronize()
            self.prof.stop()
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
            self.prof.export_chrome_trace(str(Path(self.out_dir, f"trace-rank{trainer.global_rank}.json")))
            self.prof = None
            self.ranks.discard(trainer.global_rank)
