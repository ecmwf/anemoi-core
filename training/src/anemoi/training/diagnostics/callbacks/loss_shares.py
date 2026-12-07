# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Callback recording every variable's share of the training loss during training."""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from pytorch_lightning.callbacks import Callback

LOGGER = logging.getLogger(__name__)

_PL_PARAMS = ("z", "t", "u", "v", "q", "w")
_SURFACE = ("2t", "2d", "10u", "10v", "msl", "sp", "sst", "skt", "tcw")
_SMOOTHNESS_LEAF = "GraphLaplacianSmoothnessLoss"


def variable_group(name: str) -> str:
    """Return the loss-share group of an output variable.

    Pressure-level variables group by parameter (``t_850 -> t``), the listed surface
    variables form ``surface``, and instrument channels group by instrument
    (``iasi_921 -> iasi``, ``georing_vis064 -> georing``).

    Parameters
    ----------
    name : str
        Output variable name.

    Returns
    -------
    str
        Group name.
    """
    head, _, tail = name.rpartition("_")
    if head in _PL_PARAMS and tail.isdigit():
        return head
    if name in _SURFACE:
        return "surface"
    if name in ("cf", "tp", "cris_cf"):
        return name
    return name.split("_", 1)[0]


def gather_rows(rows: torch.Tensor, keep: bool, device: torch.device) -> torch.Tensor:
    """Gather the rows of every rank with ``keep`` set onto all ranks.

    Ranks may hold different numbers of rows; they are padded to the largest count
    for the collective and the padding is dropped again.

    Parameters
    ----------
    rows : torch.Tensor
        Local rows, shape ``(n_rows, n_cols)``.
    keep : bool
        Whether this rank's rows are kept (one rank per model group).
    device : torch.device
        Device for the collectives (the rank's CUDA device under NCCL).

    Returns
    -------
    torch.Tensor
        The kept rows of all ranks, in rank order, on the CPU.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return rows.cpu() if keep else rows[:0].cpu()
    n_local = torch.tensor([rows.shape[0] if keep else 0], device=device, dtype=torch.long)
    counts = [torch.zeros_like(n_local) for _ in range(dist.get_world_size())]
    dist.all_gather(counts, n_local)
    counts = [int(c) for c in counts]
    n_max = max(counts)
    if n_max == 0:
        return rows[:0].cpu()
    padded = torch.zeros((n_max, rows.shape[1]), dtype=rows.dtype, device=device)
    if keep and rows.shape[0]:
        padded[: rows.shape[0]] = rows.to(device)
    gathered = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(gathered, padded)
    return torch.cat([g[:c] for g, c in zip(gathered, counts, strict=True)]).cpu()


class LossShareMonitor(Callback):
    """Record each variable's contribution to the training loss, on every step.

    The main leaf of ``dataset_name``'s training loss (the first leaf that is not a smoothness
    penalty) is wrapped so that every call made during the forward pass also evaluates the
    per-variable loss vector (``squash=False``) three ways:

    - ``full``     : all scalers, i.e. what the optimiser sees. The mean over variables is
                     the leaf's loss.
    - ``no_gv``    : without ``general_variable``. Re-weighting is exact on this basis:
                     the loss with weights ``w`` is ``w * no_gv``.
    - ``no_gv_st`` : also without ``stdev_tendency`` (area-weighted error in normalised
                     units; availability-diluted for sparse observations).

    The other leaves (smoothness penalties, or a second score such as the edge CRPS) are
    recorded as scalars only, in ``smooth``.

    The vectors are already reduced over the model-parallel group, so one rank per model
    group contributes rows. Recomputation of the loss inside activation checkpointing
    (during backward) is not recorded twice. Validation calls are recorded too, sanity
    checking is not.

    Every ``every_n_steps`` optimiser steps, at the end of every training epoch (rollout
    changes there) and at the end of every validation epoch, rank 0 writes the rows of all
    model groups to ``<output_dir>/<split>_s<first>-<last>/loss_shares_raw.npz`` plus
    ``meta.json``, in the format of ``plans/tools/probe_loss_shares.py``, and logs each
    group's share of the window-mean loss as ``loss_share/<split>/<group>``.

    Parameters
    ----------
    output_dir : str
        Directory for the window files.
    dataset_name : str
        Dataset whose loss is monitored.
    every_n_steps : int
        Training window length in optimiser steps.
    record_validation : bool
        Also record the validation loss calls.
    """

    def __init__(
        self,
        output_dir: str,
        dataset_name: str = "data",
        every_n_steps: int = 250,
        record_validation: bool = True,
    ) -> None:
        super().__init__()
        self.output_dir = Path(output_dir)
        self.dataset_name = dataset_name
        self.every_n_steps = every_n_steps
        self.record_validation = record_validation

        self._installed = False
        self._split: str | None = None
        self._rows: dict[str, list[torch.Tensor]] = defaultdict(list)
        self._smooth: dict[str, list[torch.Tensor]] = defaultdict(list)
        self._first_step: int | None = None
        self._names: list[str] = []
        self._loss_weights: list[float] | None = None
        self._step = 0
        self._rollout_step: int = -1

    # ------------------------------------------------------------------ setup

    def setup(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        """Wrap the loss leaves of ``dataset_name``.

        Parameters
        ----------
        trainer : pl.Trainer
            Pytorch Lightning trainer.
        pl_module : pl.LightningModule
            The training method holding ``loss``.
        stage : str
            Lightning stage.
        """
        del trainer, stage
        if self._installed:
            return
        loss = pl_module.loss[self.dataset_name]
        main, smooth = [], []
        for leaf in loss.iter_leaf_losses():
            (smooth if type(leaf).__name__ == _SMOOTHNESS_LEAF else main).append(leaf)
        if not main:
            msg = f"LossShareMonitor found no loss leaf other than {_SMOOTHNESS_LEAF}"
            raise ValueError(msg)
        # The first score gets per-variable vectors; further scores are recorded as scalars like the smoothness.
        smooth += main[1:]
        self._loss_weights = [float(w) for w in loss.loss_weights] if hasattr(loss, "loss_weights") else None
        output = pl_module.data_indices[self.dataset_name].model.output.name_to_index
        self._names = sorted(output, key=output.get)

        self._wrap_main(main[0])
        for leaf in smooth:
            self._wrap_smooth(leaf)
        self._wrap_compute_loss_metrics(pl_module)
        self._installed = True
        LOGGER.info(
            "LossShareMonitor: %s on '%s' (%d variables), windows of %d steps -> %s",
            type(main[0]).__name__,
            self.dataset_name,
            len(self._names),
            self.every_n_steps,
            self.output_dir,
        )

    def _recording(self) -> bool:
        # The graph task id is -1 outside backward; inside it, the checkpointed loss is a recompute.
        return self._split is not None and torch._C._current_graph_task_id() == -1

    def _wrap_main(self, leaf: torch.nn.Module) -> None:
        orig = leaf.forward

        def forward(pred: torch.Tensor, target: torch.Tensor, squash: bool = True, **kwargs) -> torch.Tensor:
            ret = orig(pred, target, squash, **kwargs)
            if not self._recording():
                return ret
            kw = {k: v for k, v in kwargs.items() if k not in ("without_scalers", "squash_mode")}
            with torch.no_grad():
                vectors = [
                    orig(pred, target, False, **kw),
                    orig(pred, target, False, without_scalers=["general_variable"], **kw),
                    orig(pred, target, False, without_scalers=["general_variable", "stdev_tendency"], **kw),
                ]
                # Kept on the device until the window is written, so recording never syncs the host.
                head = torch.tensor([self._step, self._rollout_step], dtype=torch.float32).to(ret.device)
                parts = [head, ret.detach().float().mean().reshape(1), *(v.detach().float().reshape(-1) for v in vectors)]
                self._rows[self._split].append(torch.cat(parts))
            return ret

        leaf.forward = forward

    def _wrap_smooth(self, leaf: torch.nn.Module) -> None:
        orig = leaf.forward

        def forward(*args, **kwargs) -> torch.Tensor:
            ret = orig(*args, **kwargs)
            if self._recording():
                self._smooth[self._split].append(ret.detach().float().reshape(1))
            return ret

        leaf.forward = forward

    def _wrap_compute_loss_metrics(self, pl_module: pl.LightningModule) -> None:
        orig = pl_module.compute_loss_metrics

        def compute_loss_metrics(*args, rollout_step: int | None = None, **kwargs) -> Any:
            self._rollout_step = -1 if rollout_step is None else int(rollout_step)
            return orig(*args, rollout_step=rollout_step, **kwargs)

        pl_module.compute_loss_metrics = compute_loss_metrics

    # ------------------------------------------------------------------ training

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Record the coming training step.

        Parameters
        ----------
        trainer : pl.Trainer
            Pytorch Lightning trainer.
        pl_module : pl.LightningModule
            The training method.
        batch : Any
            The batch.
        batch_idx : int
            Batch index.
        """
        del pl_module, batch, batch_idx
        self._split = "train"
        self._step = trainer.global_step
        if self._first_step is None:
            self._first_step = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Write the training window when it is complete.

        Parameters
        ----------
        trainer : pl.Trainer
            Pytorch Lightning trainer.
        pl_module : pl.LightningModule
            The training method.
        outputs : Any
            Step outputs.
        batch : Any
            The batch.
        batch_idx : int
            Batch index.
        """
        del outputs, batch, batch_idx
        self._split = None
        if trainer.global_step % self.every_n_steps == 0:
            self._flush(trainer, pl_module, "train")

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Write the partial training window, so no window spans a rollout change.

        Parameters
        ----------
        trainer : pl.Trainer
            Pytorch Lightning trainer.
        pl_module : pl.LightningModule
            The training method.
        """
        self._flush(trainer, pl_module, "train")

    # ------------------------------------------------------------------ validation

    def on_validation_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Record the coming validation step, outside sanity checking.

        Parameters
        ----------
        trainer : pl.Trainer
            Pytorch Lightning trainer.
        pl_module : pl.LightningModule
            The training method.
        batch : Any
            The batch.
        batch_idx : int
            Batch index.
        dataloader_idx : int
            Dataloader index.
        """
        del pl_module, batch, batch_idx, dataloader_idx
        if self.record_validation and not trainer.sanity_checking:
            self._split = "valid"
            self._step = trainer.global_step

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Stop recording until the next step.

        Parameters
        ----------
        trainer : pl.Trainer
            Pytorch Lightning trainer.
        pl_module : pl.LightningModule
            The training method.
        outputs : Any
            Step outputs.
        batch : Any
            The batch.
        batch_idx : int
            Batch index.
        dataloader_idx : int
            Dataloader index.
        """
        del trainer, pl_module, outputs, batch, batch_idx, dataloader_idx
        self._split = None

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Write the validation window.

        Parameters
        ----------
        trainer : pl.Trainer
            Pytorch Lightning trainer.
        pl_module : pl.LightningModule
            The training method.
        """
        if self.record_validation and not trainer.sanity_checking:
            self._flush(trainer, pl_module, "valid")

    # ------------------------------------------------------------------ output

    def _flush(self, trainer: pl.Trainer, pl_module: pl.LightningModule, split: str) -> None:
        """Gather the window's rows from one rank per model group and write them on rank 0."""
        n_vars = len(self._names)
        device = pl_module.device
        rows = self._rows.pop(split, [])
        smooth = self._smooth.pop(split, [])
        local = torch.stack(rows) if rows else torch.zeros((0, 3 + 3 * n_vars), device=device)
        keep = getattr(pl_module, "model_comm_group_rank", 0) == 0
        table = gather_rows(local, keep, device).numpy()
        smooth_local = torch.cat(smooth).reshape(-1, 1) if smooth else torch.zeros((0, 1), device=device)
        smooth_all = gather_rows(smooth_local, keep, device).numpy().reshape(-1)
        first = self._first_step if split == "train" else trainer.global_step
        if split == "train":
            self._first_step = None
        if trainer.global_rank != 0 or table.shape[0] == 0:
            return

        step, rollout_step, ret = table[:, 0], table[:, 1], table[:, 2]
        full, no_gv, no_gv_st = (table[:, 3 + k * n_vars : 3 + (k + 1) * n_vars] for k in range(3))
        last = int(step.max())
        out = self.output_dir / f"{split}_s{first:06d}-{last:06d}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / "loss_shares_raw.npz",
            names=np.array(self._names),
            full=full,
            no_gv=no_gv,
            no_gv_st=no_gv_st,
            ret=ret,
            step=rollout_step,
            global_step=step,
            smooth=smooth_all,
        )
        w_smooth = self._loss_weights[1] if self._loss_weights and len(self._loss_weights) > 1 else 0.0
        meta = {
            "split": split,
            "ckpt_global_step": last,
            "first_step": int(first),
            "last_step": last,
            "epoch": trainer.current_epoch,
            "rollout_steps": sorted({int(r) for r in rollout_step}),
            "n_rows": int(table.shape[0]),
            "n_samples": int(table.shape[0]),
            "n_vars": n_vars,
            "model_groups": getattr(pl_module, "model_comm_num_groups", 1),
            "mean_step_loss": float(ret.mean() + w_smooth * (smooth_all.mean() if smooth_all.size else 0.0)),
            "loss_weights": self._loss_weights,
            "lr": [float(g["lr"]) for opt in trainer.optimizers for g in opt.param_groups][:1],
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        self._log_shares(trainer, split, last, full)

    def _log_shares(self, trainer: pl.Trainer, split: str, step: int, full: np.ndarray) -> None:
        mean = full.astype(np.float64).mean(0)
        total = mean.sum()
        shares: dict[str, float] = defaultdict(float)
        for name, value in zip(self._names, mean, strict=True):
            shares[variable_group(name)] += value / total
        metrics = {f"loss_share/{split}/{g}": s for g, s in shares.items()}
        for logger in trainer.loggers:
            logger.log_metrics(metrics, step=step)
        top = " ".join(f"{g}={s * 100:.1f}%" for g, s in sorted(shares.items(), key=lambda x: -x[1])[:10])
        LOGGER.info("LossShareMonitor %s step %d (%d rows): %s", split, step, full.shape[0], top)
