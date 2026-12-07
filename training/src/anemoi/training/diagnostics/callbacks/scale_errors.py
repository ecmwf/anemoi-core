# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Prediction errors in the wavelength bands of the multiscale loss, during validation.

The multiscale loss (:class:`~anemoi.training.losses.multiscale.MultiscaleLossWrapper`) scores the
prediction in bands: the coarsest smoothed field, then the differences between successive smoothing
levels, down to full resolution minus the finest smoothed field. Missing targets, and the predictions
there, are set to 0 before smoothing, and only observed cells are scored. This callback repeats that
decomposition with the loss's own smoothing matrices and maps, per band, the observed target, the
ensemble-mean prediction, their difference and the ensemble spread, at the observed cells. With
``log_scores`` it also logs the per-band ensemble-mean RMSE, spread and spread-skill ratio.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from pytorch_lightning.utilities import rank_zero_only

from anemoi.training.diagnostics.callbacks.plot import BasePerBatchPlotCallback
from anemoi.training.diagnostics.callbacks.plot import correct_predictions
from anemoi.training.diagnostics.evaluation.geospatial.projections import MapProjection
from anemoi.training.diagnostics.evaluation.plotting.sample import single_plot
from anemoi.training.diagnostics.evaluation.plotting.settings import LAYOUT
from anemoi.training.losses.multiscale import MultiscaleLossWrapper
from anemoi.training.losses.obs_source_weighted import ObsSourceWeightedLoss
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

if TYPE_CHECKING:
    import pytorch_lightning as pl

    from anemoi.training.diagnostics.callbacks.plot import PlottingSettings
    from anemoi.training.train.step_output import TrainingStepOutput

LOGGER = logging.getLogger(__name__)


def find_multiscale_loss(loss: torch.nn.Module) -> MultiscaleLossWrapper | None:
    """First :class:`MultiscaleLossWrapper` inside a (possibly nested) loss, or None."""
    for module in loss.modules():
        if isinstance(module, MultiscaleLossWrapper):
            return module
    return None


def mask_zero_weight_sources(loss: torch.nn.Module, target: torch.Tensor) -> torch.Tensor:
    """Set the target elements an :class:`ObsSourceWeightedLoss` gives weight 0 (e.g. AMVs) to NaN, as the loss does."""
    for module in loss.modules():
        if not isinstance(module, ObsSourceWeightedLoss):
            continue
        classifier = module.classifier
        layout = IndexSpace.DATA_FULL
        weights = classifier.element_weights(target, group=None, layout=layout)
        columns = classifier._pos(layout, "target")[classifier.weighted_pos]
        values = target.index_select(-1, columns)
        drop = (weights == 0) & torch.isfinite(values)
        if drop.any():
            target = target.index_copy(-1, columns, values.masked_fill(drop, torch.nan))
    return target


def band_decompose(
    wrapper: MultiscaleLossWrapper,
    pred: torch.Tensor,
    target: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Split prediction and target into the loss bands, coarsest first, as ``MultiscaleLossWrapper.forward``.

    Parameters
    ----------
    wrapper : MultiscaleLossWrapper
        Supplies the smoothing matrices.
    pred : torch.Tensor
        ``(..., ens, grid, var)`` predictions, full grid.
    target : torch.Tensor
        ``(..., 1, grid, var)`` targets on the same variables, NaN where unobserved.

    Returns
    -------
    list[tuple[torch.Tensor, torch.Tensor]]
        Per band, the band-passed prediction and target; the target is NaN where unobserved.
    """
    missing = torch.isnan(target)
    target = target.masked_fill(missing, 0.0)
    pred = pred.masked_fill(missing, 0.0)
    bands = []
    prev = None
    for i in range(wrapper.num_scales):
        smooth_pred, smooth_target = wrapper._smooth_for_loss(pred, target, i)
        if prev is None:
            band_pred, band_target = smooth_pred, smooth_target
        else:
            band_pred, band_target = smooth_pred - prev[0], smooth_target - prev[1]
        prev = (smooth_pred, smooth_target)
        bands.append((band_pred, band_target.masked_fill(missing, torch.nan)))
    return bands


def _normalizer_scale(pl_module: pl.LightningModule, dataset_name: str) -> torch.Tensor | None:
    """Per data variable factor from normalised to physical differences (the normaliser's stdev), or None."""
    from anemoi.models.preprocessing.normalizer import InputNormalizer

    pre = pl_module.model.pre_processors[dataset_name]
    for processor in getattr(pre, "processors", {}).values():
        if isinstance(processor, InputNormalizer):
            return 1.0 / processor._norm_mul
    return None


class MultiscaleErrorPlot(BasePerBatchPlotCallback):
    """Map the prediction errors in each band of the multiscale loss, for a few variables.

    For every ``every_n_batches``-th validation batch, every selected forecast step and every
    ``parameters`` entry, one figure ``scale_err_{dataset}_{var}{step}`` has a row per loss band
    (coarsest first, then the finer band-passes, the last being full resolution minus the finest
    smoothing) and four columns at the observed cells: target band, ensemble-mean band, ensemble
    mean - target, ensemble spread (member standard deviation of the band). Bands are computed as
    the loss computes them (zero fill of unobserved cells before smoothing, zero-weight sources of
    an ``ObsSourceWeightedLoss`` dropped), in physical units: band values are anomalies about the
    normaliser mean.

    With ``log_scores`` (default on), every ``scores_every_n_batches``-th batch of rank 0 adds to
    per-band sums over the observed cells, logged at the end of validation as
    ``val_scale_rmse/{band}/{var}/{step}`` (ensemble mean), ``val_scale_spread/...`` and
    ``val_scale_ssr/...`` (``sqrt((M + 1) / M) * spread / rmse``). Only rank 0's batches enter.

    Example
    -------
    .. code-block:: yaml

        - _target_: anemoi.training.diagnostics.callbacks.scale_errors.MultiscaleErrorPlot
          parameters: [z_500, t_850, u_250, v_250, 10u, 10v, 2t]
          band_names: [gt400km, 200-400km, 100-200km, lt100km]   # coarsest first
          every_n_batches: 750
          steps: [rstep0]
    """

    def __init__(
        self,
        parameters: list[str],
        every_n_batches: int | None = None,
        dataset_names: list[str] | None = None,
        steps: list[str] | None = None,
        band_names: list[str] | None = None,
        sample_idx: int = 0,
        log_scores: bool = True,
        scores_every_n_batches: int = 1,
        plotting_settings: PlottingSettings | None = None,
    ) -> None:
        """Initialise the callback.

        Parameters
        ----------
        parameters : list[str]
            Model output variables to plot and score; those not in a dataset's outputs are skipped.
        every_n_batches : int, optional
            Plot every n-th validation batch (default 750).
        dataset_names : list[str], optional
            Datasets (default ``["data"]``).
        steps : list[str], optional
            Forecast step labels (``task.get_metric_name`` without the leading underscore). Default: every
            forecast step; DA cycles are never used.
        band_names : list[str], optional
            One name per loss band, coarsest first (default ``band0`` ... ``band{n-1}``).
        sample_idx : int, optional
            Batch sample to plot. Default 0.
        log_scores : bool, optional
            Log the per-band scores at the end of validation. Default True.
        scores_every_n_batches : int, optional
            Score every n-th validation batch. Default 1.
        plotting_settings : PlottingSettings, optional
            Plot settings.
        """
        super().__init__(
            every_n_batches=every_n_batches,
            dataset_names=dataset_names,
            plotting_settings=plotting_settings,
        )
        self.parameters = list(parameters)
        self.steps = [s.lstrip("_") for s in steps] if steps is not None else None
        self.band_names = list(band_names) if band_names is not None else None
        self.sample_idx = sample_idx
        self.log_scores = log_scores
        self.scores_every_n_batches = max(1, int(scores_every_n_batches))
        self._sums: dict[tuple[str, str, str], np.ndarray] = {}
        self._n_members: int | None = None
        self._warned: set[str] = set()
        self._failed = False

    # -- helpers -------------------------------------------------------------------------------------------

    def _band_labels(self, n_bands: int) -> list[str]:
        if self.band_names is None:
            return [f"band{i}" for i in range(n_bands)]
        if len(self.band_names) != n_bands:
            msg = f"MultiscaleErrorPlot: {len(self.band_names)} band_names for a loss with {n_bands} bands."
            raise ValueError(msg)
        return self.band_names

    def _selected_steps(self, pl_module: pl.LightningModule) -> list[tuple[int, dict, str]]:
        out = []
        for i, task_kwargs in enumerate(pl_module.task.steps("validation")):
            if task_kwargs.get("is_da", False):
                continue
            label = pl_module.task.get_metric_name(**task_kwargs).lstrip("_")
            if self.steps is None or label in self.steps:
                out.append((i, task_kwargs, label))
        return out

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            LOGGER.warning(msg)

    def _needs_corrector(self, pl_module: pl.LightningModule, dataset_name: str, variables: list[str]) -> bool:
        correctors = getattr(pl_module, "corrector", {})
        if dataset_name not in correctors:
            return False
        groups = getattr(correctors[dataset_name], "correctors", {})
        return any(var.startswith(f"{group}_") for group in groups for var in variables)

    @torch.no_grad()
    def compute_bands(
        self,
        pl_module: pl.LightningModule,
        dataset_name: str,
        predictions: list[dict[str, torch.Tensor]],
        batch: dict[str, torch.Tensor],
    ) -> dict | None:
        """Band decomposition of the selected variables for every selected step (rank 0, gathered tensors).

        Returns ``{"variables", "bands", "steps": {label: {"target", "mean", "spread"}}}`` with arrays
        ``(band, grid, var)`` of ``sample_idx`` in physical units, or None when the dataset has no
        multiscale loss or none of the variables. Also adds to the score sums.
        """
        loss = pl_module.loss[dataset_name]
        wrapper = find_multiscale_loss(loss)
        if wrapper is None:
            self._warn_once(dataset_name, f"MultiscaleErrorPlot: no MultiscaleLossWrapper in the {dataset_name} loss.")
            return None
        indices = pl_module.data_indices[dataset_name]
        out_index = indices.model.output.name_to_index
        data_index = indices.name_to_index
        variables = [v for v in self.parameters if v in out_index and v in data_index]
        missing = sorted(set(self.parameters) - set(variables))
        if missing:
            self._warn_once(f"{dataset_name}-vars", f"MultiscaleErrorPlot: {missing} not outputs of {dataset_name}.")
        if not variables:
            return None
        pred_idx = torch.tensor([out_index[v] for v in variables])
        data_idx = torch.tensor([data_index[v] for v in variables])
        scale = _normalizer_scale(pl_module, dataset_name)
        scale = scale[data_idx].double().cpu().numpy() if scale is not None else np.ones(len(variables))
        labels = self._band_labels(wrapper.num_scales)

        result = {"variables": variables, "bands": labels, "steps": {}}
        for i, task_kwargs, label in self._selected_steps(pl_module):
            if i >= len(predictions) or dataset_name not in predictions[i]:
                continue
            y_true = pl_module.task.get_targets(
                batch={dataset_name: batch[dataset_name]},
                data_indices=pl_module.data_indices,
                **task_kwargs,
            )[dataset_name]
            y_true = mask_zero_weight_sources(loss, y_true)
            y_pred = predictions[i][dataset_name]
            pred = y_pred.index_select(-1, pred_idx.to(y_pred.device)).float()
            target = y_true.index_select(-1, data_idx.to(y_true.device)).float()
            n_members = pred.shape[TensorDim.ENSEMBLE_DIM]
            bands = band_decompose(wrapper, pred, target)
            # (band, batch, time, ens, grid, var) -> last output time: (band, batch, ens, grid, var)
            band_pred = torch.stack([b[0] for b in bands])[:, :, -1].double()
            band_target = torch.stack([b[1] for b in bands])[:, :, -1, 0].double()  # (band, batch, grid, var)
            mean = band_pred.mean(dim=2)
            spread_var = band_pred.var(dim=2, unbiased=True) if n_members > 1 else torch.zeros_like(mean)
            err = mean - band_target
            observed = torch.isfinite(band_target)
            self._accumulate(label, labels, variables, err, spread_var, observed, n_members, scale)

            s = self.sample_idx
            result["steps"][label] = {
                "target": band_target[:, s].cpu().numpy() * scale,
                "mean": mean[:, s].cpu().numpy() * scale,
                "spread": np.sqrt(spread_var[:, s].cpu().numpy()) * scale,
                "n_members": n_members,
            }
        return result

    def _accumulate(
        self,
        step: str,
        labels: list[str],
        variables: list[str],
        err: torch.Tensor,
        spread_var: torch.Tensor,
        observed: torch.Tensor,
        n_members: int,
        scale: np.ndarray,
    ) -> None:
        """Add squared errors, spread variances and counts per (band, var) over the observed cells of all samples."""
        if not self.log_scores:
            return
        self._n_members = n_members
        obs = observed.double()
        # sum over batch and grid: (band, var)
        sq_err = (torch.nan_to_num(err) ** 2 * obs).sum(dim=(1, 2)).cpu().numpy() * scale**2
        var_sum = (spread_var * obs).sum(dim=(1, 2)).cpu().numpy() * scale**2
        count = obs.sum(dim=(1, 2)).cpu().numpy()
        for b, band in enumerate(labels):
            for v, var in enumerate(variables):
                key = (step, band, var)
                total = self._sums.setdefault(key, np.zeros(3))
                total += (sq_err[b, v], var_sum[b, v], count[b, v])

    def scores(self) -> dict[str, float]:
        """Per-band RMSE, spread and spread-skill ratio from the accumulated sums."""
        out = {}
        m = self._n_members or 1
        for (step, band, var), (sq_err, var_sum, count) in self._sums.items():
            if count == 0:
                continue
            rmse = float(np.sqrt(sq_err / count))
            out[f"val_scale_rmse/{band}/{var}/{step}"] = rmse
            if m > 1:
                spread = float(np.sqrt(var_sum / count))
                out[f"val_scale_spread/{band}/{var}/{step}"] = spread
                out[f"val_scale_ssr/{band}/{var}/{step}"] = (
                    float(np.sqrt((m + 1) / m) * spread / rmse) if rmse > 0 else float("nan")
                )
        return out

    # -- hooks ---------------------------------------------------------------------------------------------

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del trainer, pl_module
        self._sums = {}

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        output: TrainingStepOutput,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
        **kwargs,
    ) -> None:
        del kwargs
        plot_now = batch_idx % self.every_n_batches == 0
        score_now = self.log_scores and batch_idx % self.scores_every_n_batches == 0
        if trainer.sanity_checking or not (plot_now or score_now):
            return
        # Every rank of a model group takes part in the gathers (collectives); only rank 0 computes.
        batch = {
            name: pl_module.allgather_batch(tensor, pl_module.grid_shard_sizes[name]) for name, tensor in batch.items()
        }
        predictions = [
            {name: pl_module.allgather_batch(pred, pl_module.grid_shard_sizes[name]) for name, pred in step.items()}
            for step in output.predictions
        ]
        if rank_zero_only.rank != 0 or self._failed:
            return
        results = {}
        try:
            for dataset_name in self.dataset_names:
                if dataset_name not in batch:
                    continue
                preds = predictions
                if self._needs_corrector(pl_module, dataset_name, self.parameters):
                    preds = correct_predictions(pl_module, predictions, batch, [dataset_name])
                result = self.compute_bands(pl_module, dataset_name, preds, batch)
                if result is not None and result["steps"]:
                    results[dataset_name] = result
        except Exception:  # rank 0 only, after the gathers: a diagnostic must not end a run
            LOGGER.exception("MultiscaleErrorPlot failed; switched off for the rest of the run.")
            self._failed = True
            return
        if plot_now and results:
            latlons = {
                name: np.rad2deg(pl_module.model.model._graph_data[name].x.detach().cpu().numpy()) for name in results
            }
            self.plot(trainer, pl_module, list(results), results=results, latlons=latlons, epoch=trainer.current_epoch)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        if rank_zero_only.rank != 0 or trainer.sanity_checking or not self._sums:
            return
        if trainer.logger is not None and not self._failed:
            trainer.logger.log_metrics(self.scores(), step=trainer.global_step)

    # -- plotting (plot thread: drawing only) --------------------------------------------------------------

    def _plot(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        dataset_names: list[str],
        results: dict,
        latlons: dict[str, np.ndarray],
        epoch: int,
    ) -> None:
        local_rank = getattr(pl_module, "local_rank", 0)
        for dataset_name in dataset_names:
            result = results[dataset_name]
            x, y = MapProjection.equirectangular().project(latlons[dataset_name])
            for step, arrays in result["steps"].items():
                for v, var in enumerate(result["variables"]):
                    fig = self._figure(var, step, result["bands"], arrays, v, x, y)
                    self._output_figure(
                        trainer.logger,
                        fig,
                        epoch=epoch,
                        tag=f"scale_err_{dataset_name}_{var}_{step}_rank{local_rank:01d}",
                        exp_log_tag=f"scale_err_{dataset_name}_{var}_{step}",
                    )

    def _figure(
        self,
        var: str,
        step: str,
        bands: list[str],
        arrays: dict,
        v: int,
        x: np.ndarray,
        y: np.ndarray,
    ) -> plt.Figure:
        datashader = self.plotting_settings.datashader
        fig, axes = plt.subplots(len(bands), 4, figsize=(22, 3.2 * len(bands)), layout=LAYOUT, squeeze=False)
        for b, band in enumerate(bands):
            target = arrays["target"][b, :, v]
            obs = np.isfinite(target)
            if not obs.any():
                for ax in axes[b]:
                    ax.axis("off")
                axes[b, 0].set_title(f"{var} {band}: no observations")
                continue
            mean = arrays["mean"][b, obs, v]
            spread = arrays["spread"][b, obs, v]
            err = mean - target[obs]
            vmax = float(np.nanmax(np.abs(np.concatenate([target[obs], mean])))) or 1.0
            emax = float(np.nanmax(np.abs(err))) or 1.0
            rmse = float(np.sqrt(np.mean(err**2)))
            xo, yo = x[obs], y[obs]
            single_plot(
                fig,
                axes[b, 0],
                xo,
                yo,
                target[obs],
                cmap="RdBu_r",
                norm=Normalize(-vmax, vmax),
                title=f"target {var} {band} ({obs.sum()} cells)",
                datashader=datashader,
            )
            single_plot(
                fig,
                axes[b, 1],
                xo,
                yo,
                mean,
                cmap="RdBu_r",
                norm=Normalize(-vmax, vmax),
                title=f"ens mean {band}",
                datashader=datashader,
            )
            single_plot(
                fig,
                axes[b, 2],
                xo,
                yo,
                err,
                cmap="bwr",
                norm=Normalize(-emax, emax),
                title=f"ens mean - target {band} (rmse {rmse:.3g})",
                datashader=datashader,
            )
            single_plot(
                fig,
                axes[b, 3],
                xo,
                yo,
                spread,
                cmap="viridis",
                norm=Normalize(0.0, float(np.nanmax(spread)) or 1.0),
                title=f"spread {band} (mean {np.sqrt(np.mean(spread**2)):.3g})",
                datashader=datashader,
            )
        fig.suptitle(
            f"{var} {step}: loss bands (coarsest first) at the observed cells, {arrays['n_members']} members",
        )
        return fig
