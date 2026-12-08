# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""GPU-side timeline of every DDP gradient bucket on every rank, from CUDA events (no profiler, no extra syncs).

Enabled by ``ANEMOI_DDP_PROBE_DIR``. The DDP strategy then wraps its communication hook with ``wrap(hook)``; add the
callback with

    diagnostics.callbacks=[...,{_target_:anemoi.training.diagnostics.callbacks.ddp_probe.DDPProbe}]

Each rank writes ``<dir>/rank<r>.jsonl``, one line per step, times in ms relative to the start of the step on that GPU:

    {"step", "rank", "fwd": model forward done, "bwd": backward start (after the loss and its reductions),
     "opt": optimizer step start, "end": batch end,
     "b": [[call order, bucket index, bytes, ready, done], ...]}

``ready`` is when all gradients of the bucket exist (event on the compute stream when DDP calls the hook), ``done`` when
its all-reduce has finished (event recorded in the future's callback, i.e. on the communication stream). All-reduce
completion is near-simultaneous across ranks, so the ``done`` times align the clocks of the ranks.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import torch
from pytorch_lightning.callbacks import Callback

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytorch_lightning as pl

_DIR = os.environ.get("ANEMOI_DDP_PROBE_DIR", "")
_buckets: list[list] = []  # [order, index, bytes, ready event, done event] of the current step


def _event() -> torch.cuda.Event:
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def wrap(hook: Callable) -> Callable:
    """Wrap a DDP comm hook ``(state, bucket) -> Future`` so that each call records ready/done CUDA events."""
    if not _DIR:
        return hook

    # No annotations on purpose: DistributedDataParallel.register_comm_hook rejects a hook whose `bucket` or return
    # annotation is not the class itself, and the annotations of this module are strings.
    def probed(state, bucket):  # noqa: ANN001, ANN202
        ready = _event()
        buf = bucket.buffer()
        rec = [len(_buckets), bucket.index(), buf.numel() * buf.element_size(), ready, None]
        _buckets.append(rec)

        def done(fut: torch.futures.Future) -> torch.Tensor:
            rec[4] = _event()
            return fut.value()[0] if isinstance(fut.value(), list) else fut.value()

        return hook(state, bucket).then(done)

    probed.__name__ = f"probed_{getattr(hook, '__name__', 'hook')}"
    return probed


class DDPProbe(Callback):
    """Write the bucket timeline of every training step; inactive unless ``ANEMOI_DDP_PROBE_DIR`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self._ev: dict[str, torch.cuda.Event] = {}
        self._step = None
        self._fh = None
        self._hooked = False

    def _flush(self, rank: int) -> None:
        if self._step is None or "start" not in self._ev:
            return
        for rec in _buckets:
            if rec[4] is not None:
                rec[4].synchronize()
        t0 = self._ev["start"]
        t0.synchronize()
        out = {"step": self._step, "rank": rank}
        for k, ev in self._ev.items():
            if k != "start":
                ev.synchronize()
                out[k] = round(t0.elapsed_time(ev), 3)
        out["b"] = [
            [o, i, n, round(t0.elapsed_time(r), 3), round(t0.elapsed_time(d), 3) if d is not None else None]
            for o, i, n, r, d in _buckets
        ]
        if self._fh is None:
            Path(_DIR).mkdir(parents=True, exist_ok=True)
            self._fh = Path(_DIR, f"rank{rank}.jsonl").open("a")
        self._fh.write(json.dumps(out) + "\n")
        self._fh.flush()

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del batch, batch_idx
        if not _DIR:
            return
        self._flush(trainer.global_rank)
        _buckets.clear()
        self._ev = {"start": _event()}
        self._step = trainer.global_step
        if not self._hooked:
            pl_module.model.register_forward_hook(lambda *_: self._ev.__setitem__("fwd", _event()))
            self._hooked = True

    def on_before_backward(self, trainer: pl.Trainer, pl_module: pl.LightningModule, loss: torch.Tensor) -> None:
        del trainer, pl_module, loss
        if _DIR:
            self._ev["bwd"] = _event()

    def on_before_optimizer_step(self, trainer: pl.Trainer, pl_module: pl.LightningModule, optimizer: Any) -> None:
        del trainer, pl_module, optimizer
        if _DIR:
            self._ev["opt"] = _event()

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del trainer, pl_module, outputs, batch, batch_idx
        if _DIR:
            self._ev["end"] = _event()

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if _DIR:
            self._flush(trainer.global_rank)
            if self._fh is not None:
                self._fh.close()
