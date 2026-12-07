# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""What the observations do to the forecast they are blended with during DA cycling.

In each DA cycle of :class:`~anemoi.training.tasks.da_forecaster.DAForecaster` the model forecast valid at the
cycle's observation time (the background) is blended with the observations by hard insertion: every grid cell and
variable with an observation takes the observed value, every other one keeps the raw (uncorrected) background.
:class:`DAIncrementPlot` shows, per DA cycle, the assimilated observations, the background and their difference:

- ``obs - forecast``: the innovation against the corrected background (the forecast mapped to what the instrument
  would see, as in the loss), i.e. what the observations know that the forecast does not.
- ``obs - raw forecast``: the jump the blend actually writes into the state. For instrument channels with a
  corrector this includes the viewing-angle / instrument bias the corrector would remove.

Statistics (count, mean and RMS of both differences, mean ensemble spread at the observed cells) accumulate over
every validation batch and are written at the end of the validation epoch; the full fields of the plotted batches
are saved as ``.npz`` next to the figures.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from pytorch_lightning.utilities import rank_zero_only

from anemoi.training.diagnostics.callbacks.plot import BasePlotAdditionalMetrics
from anemoi.training.diagnostics.callbacks.plot import correct_predictions

if TYPE_CHECKING:
    import pytorch_lightning as pl
    import torch

    from anemoi.training.diagnostics.callbacks.plot import PlottingSettings
    from anemoi.training.schemas.base_schema import TrainingStepOutput

LOGGER = logging.getLogger(__name__)

PANELS = ("assimilated obs", "forecast (ens mean)", "obs - forecast", "obs - raw forecast", "ens spread")


def da_increment_fields(obs: np.ndarray, fc_raw: np.ndarray, fc_cor: np.ndarray) -> dict[str, np.ndarray]:
    """Fields of one variable at one DA cycle.

    Parameters
    ----------
    obs : np.ndarray
        Assimilated observations, shape (grid,), NaN where unobserved.
    fc_raw : np.ndarray
        Raw model forecast (the background the blend uses), shape (members, grid).
    fc_cor : np.ndarray
        Corrected forecast (equal to ``fc_raw`` without a corrector), shape (members, grid).

    Returns
    -------
    dict[str, np.ndarray]
        ``obs``, ``fc_mean`` (corrected), ``fc_raw_mean``, ``omf`` (obs - corrected mean), ``omf_raw``
        (obs - raw mean, the blend's jump), ``spread`` (corrected, unbiased; zeros for one member) and
        ``member0`` (corrected member 0), each of shape (grid,).
    """
    fc_mean = fc_cor.mean(0)
    fc_raw_mean = fc_raw.mean(0)
    n = fc_cor.shape[0]
    spread = fc_cor.std(0, ddof=1) if n > 1 else np.zeros_like(fc_mean)
    return {
        "obs": obs,
        "fc_mean": fc_mean,
        "fc_raw_mean": fc_raw_mean,
        "omf": obs - fc_mean,
        "omf_raw": obs - fc_raw_mean,
        "spread": spread,
        "member0": fc_cor[0],
    }


def da_increment_stats(fields: dict[str, np.ndarray]) -> np.ndarray:
    """Sums over the observed cells: [count, sum omf, sum omf^2, sum omf_raw, sum omf_raw^2, sum spread^2]."""
    ok = np.isfinite(fields["obs"]) & np.isfinite(fields["fc_mean"])
    omf, omf_raw, spread = fields["omf"][ok], fields["omf_raw"][ok], fields["spread"][ok]
    return np.array(
        [ok.sum(), omf.sum(), (omf**2).sum(), omf_raw.sum(), (omf_raw**2).sum(), (spread**2).sum()],
        dtype=np.float64,
    )


def summarise_stats(sums: np.ndarray) -> dict[str, float]:
    """Mean / RMS of the differences and RMS spread from the sums of :func:`da_increment_stats`."""
    n = sums[0]
    if n == 0:
        return {"nobs": 0}
    return {
        "nobs": int(n),
        "omf_mean": sums[1] / n,
        "omf_rms": float(np.sqrt(sums[2] / n)),
        "omf_raw_mean": sums[3] / n,
        "omf_raw_rms": float(np.sqrt(sums[4] / n)),
        "spread_rms": float(np.sqrt(sums[5] / n)),
    }


class DAIncrementPlot(BasePlotAdditionalMetrics):
    """Assimilated observations, the forecast they are blended with, and the difference, at every DA cycle.

    Works with a :class:`~anemoi.training.tasks.da_forecaster.DAForecaster` task (steps flagged ``is_da``);
    the forecast steps that follow the DA cycles are included in the statistics (labelled by their metric name)
    but not plotted.

    Example
    -------
    .. code-block:: yaml

        - _target_: anemoi.training.diagnostics.callbacks.da_increments.DAIncrementPlot
          parameters: [z_500, t_850, 2t, msl, amsua_8, atms_10]
          every_n_batches: 10
    """

    tag_prefix = "da_increment"

    def __init__(
        self,
        parameters: list[str],
        sample_idx: int = 0,
        every_n_batches: int | None = None,
        dataset_names: list[str] | None = None,
        plotting_settings: PlottingSettings | None = None,
        output_dir: str | None = None,
        save_fields: bool = True,
    ) -> None:
        """Initialise the DAIncrementPlot callback.

        Parameters
        ----------
        parameters : list[str]
            Model output variables to plot and score.
        sample_idx : int, optional
            Sample of the batch to plot, by default 0.
        every_n_batches, dataset_names, plotting_settings
            See :class:`BasePlotAdditionalMetrics`.
        output_dir : str, optional
            Where the field dumps (``.npz``) and statistics (``.json``) go; defaults to
            ``<plots save_basedir>/da_increments``. Nothing is written when neither is set.
        save_fields : bool, optional
            Save the fields of every plotted batch as ``.npz``, by default True.
        """
        super().__init__(
            sample_idx=sample_idx,
            every_n_batches=every_n_batches,
            dataset_names=dataset_names,
            plotting_settings=plotting_settings,
        )
        self.parameters = parameters
        if output_dir is None and self.save_basedir is not None:
            output_dir = str(Path(self.save_basedir, "da_increments"))
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.save_fields = save_fields
        self._sums: dict[tuple[str, str, str], np.ndarray] = {}

    # ------------------------------------------------------------------ fields
    def _step_fields(
        self,
        pl_module: pl.LightningModule,
        dataset_name: str,
        predictions: list[dict[str, torch.Tensor]],
        corrected: list[dict[str, torch.Tensor]],
        batch: dict[str, torch.Tensor],
    ) -> list[tuple[str, bool, int, dict[str, dict[str, np.ndarray]]]]:
        """Denormalised fields per task step: [(label, is_da, batch time index, {param: fields})]."""
        indices = pl_module.data_indices[dataset_name]
        name_to_index = indices.model.output.name_to_index
        params = [p for p in self.parameters if p in name_to_index]
        cols = [name_to_index[p] for p in params]

        # The batch on the data-output layout lines up with the model output (as in BasePlotAdditionalMetrics).
        obs_all = batch[dataset_name].detach().cpu()[..., indices.data.output.full]
        obs_all = self.post_processors[dataset_name](obs_all)[self.sample_idx]  # (time, ens, grid, var)

        def denorm(pred: torch.Tensor) -> np.ndarray:
            x = self.post_processors[dataset_name](pred.detach().cpu(), in_place=False)[self.sample_idx]
            return x.numpy()  # (time_out, members, grid, var)

        out = []
        for i, task_kwargs in enumerate(pl_module.task.steps("validation")):
            if i >= len(predictions) or dataset_name not in predictions[i]:
                continue
            label = pl_module.task.get_metric_name(**task_kwargs).lstrip("_")
            raw = denorm(predictions[i][dataset_name])
            cor = denorm(corrected[i][dataset_name]) if corrected is not None else raw
            out_idx = pl_module.task.get_batch_output_indices(rollout_step=task_kwargs["rollout_step"])
            for t, bi in enumerate(out_idx):
                obs = obs_all[bi, 0].numpy()
                fields = {
                    p: da_increment_fields(obs[:, c], raw[t][..., c], cor[t][..., c])
                    for p, c in zip(params, cols, strict=True)
                }
                step_label = label if len(out_idx) == 1 else f"{label}_t{t}"
                out.append((step_label, bool(task_kwargs.get("is_da", False)), int(bi), fields))
        return out

    def _corrected(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, torch.Tensor]],
        batch: dict[str, torch.Tensor],
    ) -> list[dict[str, torch.Tensor]]:
        return correct_predictions(pl_module, predictions, batch, self.dataset_names)

    # ------------------------------------------------------------------ hooks
    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        output: TrainingStepOutput,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
        **kwargs,
    ) -> None:
        """Accumulate statistics on every batch; plot every ``every_n_batches``.

        Fields and statistics are computed on the training thread (``_plot_kwargs_from_batch`` for plotted
        batches), so the epoch-end summary never races an asynchronous plot.
        """
        if batch_idx % self.every_n_batches == 0:
            super().on_validation_batch_end(trainer, pl_module, output, batch, batch_idx, **kwargs)
            return
        gathered = {
            name: pl_module.allgather_batch(tensor, pl_module.grid_shard_sizes[name]) for name, tensor in batch.items()
        }
        preds = [
            {name: pl_module.allgather_batch(p, pl_module.grid_shard_sizes[name]) for name, p in pred.items()}
            for pred in output.predictions
        ]
        if rank_zero_only.rank != 0 or self.post_processors is None:
            return
        self._compute_and_accumulate(pl_module, preds, gathered)

    def _compute_and_accumulate(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, torch.Tensor]],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, list]:
        corrected = self._corrected(pl_module, predictions, batch)
        steps = {}
        for dataset_name in self.dataset_names:
            if dataset_name in batch:
                steps[dataset_name] = self._step_fields(pl_module, dataset_name, predictions, corrected, batch)
                self._accumulate(dataset_name, steps[dataset_name])
        return steps

    def _plot_kwargs_from_batch(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, torch.Tensor]],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        """Corrector forward, denormalisation and statistics on the training thread (rank 0)."""
        if rank_zero_only.rank != 0:
            return {}
        return {"steps": self._compute_and_accumulate(pl_module, predictions, batch)}

    def _accumulate(self, dataset_name: str, steps: list) -> None:
        for label, _is_da, _bi, fields in steps:
            for param, f in fields.items():
                key = (dataset_name, label, param)
                self._sums[key] = self._sums.get(key, 0) + da_increment_stats(f)

    @rank_zero_only
    def _plot(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        dataset_names: list[str],
        outputs: TrainingStepOutput,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
        epoch: int,
        steps: dict[str, list] | None = None,
    ) -> None:
        del outputs, batch
        for dataset_name in dataset_names:
            if steps is None or dataset_name not in steps:
                continue
            if self.latlons is None:
                self.latlons = {}
            if dataset_name not in self.latlons:
                xy = pl_module.model.model._graph_data[dataset_name].x.detach().cpu().numpy()
                self.latlons[dataset_name] = np.rad2deg(xy)
            ds_steps = steps[dataset_name]
            latlons = self.latlons[dataset_name]
            if self.output_dir is not None and self.save_fields:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                arrays = {"lat": latlons[:, 0], "lon": latlons[:, 1], "params": np.array(self.parameters)}
                for label, is_da, bi, fields in ds_steps:
                    arrays[f"{label}_is_da"] = np.array(is_da)
                    arrays[f"{label}_batch_time"] = np.array(bi)
                    for param, f in fields.items():
                        for key, value in f.items():
                            arrays[f"{label}/{param}/{key}"] = value.astype(np.float32)
                np.savez(self.output_dir / f"{dataset_name}_batch{batch_idx:04d}_epoch{epoch:03d}.npz", **arrays)
            for cycle, (label, _is_da, bi, fields) in enumerate(s for s in ds_steps if s[1]):
                fig = self._figure(latlons, fields, title=f"DA cycle {cycle + 1} ({label}, batch time {bi})")
                self._output_figure(
                    trainer.logger,
                    fig,
                    epoch=epoch,
                    tag=f"{self.tag_prefix}_{dataset_name}_{label}_batch{batch_idx:04d}_rank0",
                    exp_log_tag=f"{self.tag_prefix}_{dataset_name}_{label}_rank0",
                )

    @staticmethod
    def _figure(latlons: np.ndarray, fields: dict[str, dict[str, np.ndarray]], title: str) -> Any:
        import matplotlib.pyplot as plt

        lat, lon = latlons[:, 0], np.mod(latlons[:, 1] + 180.0, 360.0) - 180.0
        fig, axes = plt.subplots(
            len(fields),
            len(PANELS),
            figsize=(4.2 * len(PANELS), 2.4 * len(fields)),
            squeeze=False,
            constrained_layout=True,
        )
        for row, (param, f) in enumerate(fields.items()):
            obs = f["obs"]
            ok = np.isfinite(obs)
            ref = obs[ok] if ok.any() else f["fc_mean"]
            lo, hi = np.nanpercentile(ref, [1, 99]) if ref.size else (0.0, 1.0)
            diffs = np.concatenate([f["omf"][ok], f["omf_raw"][ok]])
            dev = float(np.nanpercentile(np.abs(diffs), 99)) if diffs.size else 1.0
            dev = dev if dev > 0 else 1.0
            size = 3.0 if ok.sum() < 5000 else 0.8
            panels = [
                (obs, "viridis", lo, hi, size, ok),
                (f["fc_mean"], "viridis", lo, hi, 0.8, None),
                (f["omf"], "RdBu_r", -dev, dev, size, ok),
                (f["omf_raw"], "RdBu_r", -dev, dev, size, ok),
                (f["spread"], "magma", 0.0, float(np.nanpercentile(f["spread"], 99)) or 1.0, 0.8, None),
            ]
            for col, (values, cmap, vmin, vmax, s, mask) in enumerate(panels):
                ax = axes[row, col]
                sel = mask if mask is not None else np.isfinite(values)
                sc = ax.scatter(
                    lon[sel],
                    lat[sel],
                    c=values[sel],
                    s=s,
                    marker="s",
                    linewidths=0,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    rasterized=True,
                )
                ax.set_xlim(-180, 180)
                ax.set_ylim(-90, 90)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{param} {PANELS[col]}", fontsize=8)
                fig.colorbar(sc, ax=ax, shrink=0.8)
        fig.suptitle(title)
        return fig

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Write the accumulated statistics (rank 0) and reset them."""
        del pl_module
        if rank_zero_only.rank != 0 or not self._sums:
            self._sums = {}
            return
        summary = {}
        for (dataset_name, label, param), sums in sorted(self._sums.items()):
            summary.setdefault(dataset_name, {}).setdefault(label, {})[param] = summarise_stats(sums)
        for dataset_name, steps in summary.items():
            for label, params in steps.items():
                LOGGER.info(
                    "DAIncrementPlot %s %s: %s",
                    dataset_name,
                    label,
                    ", ".join(f"{p} rms(o-f) {s.get('omf_rms', float('nan')):.3g}" for p, s in params.items()),
                )
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"stats_epoch{trainer.current_epoch:03d}.json"
            path.write_text(json.dumps(summary, indent=1, default=float))
        self._sums = {}
