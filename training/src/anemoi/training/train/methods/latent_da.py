# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Deterministic training of the latent DA cycle (:class:`~anemoi.models.models.latent_da.AnemoiLatentDAModel`).

Pairs with :class:`anemoi.training.tasks.da_forecaster.DAForecaster`, which supplies the
time layout: the input window, then ``da_cycles`` assimilation times, then the forecast
rollout. Per sample::

    z = init_state()
    for t in input window:      z = step(z, x(t)) [except first];  z = assimilate(z, x(t))   -> analysis loss
    for each DA cycle time t:   z = step(z, x(t));  decode -> background loss (da_loss_weight)
                                z = assimilate(z, x(t))                                       -> analysis loss
    for each forecast time t:   z = step(z, x(t));  decode -> forecast loss (weight 1)

``x(t)`` is the batch at time ``t``; ``step`` reads only its forcings and ``decode`` only each
head's declared destination features, so observations reach ``z`` only via ``assimilate``.

Analysis loss: during training the batch pre-processors include a
:class:`StructuredObsDropout`. This method keeps the normalised targets from just before the
dropout and the cells it removed, then scores the analysis decode at each assimilated
time on the withheld cells only (``training.latent_da.analysis_loss_weight``; 0 disables it).
The assimilated times are the input window plus the DA cycles (``multistep_input + da_cycles``).
``training.latent_da.analysis_times`` selects where the analysis is decoded each step:
``all`` (every assimilated time, averaged), ``random`` (one time drawn uniformly among those
with withheld cells: the same loss in expectation at a fraction of the decode cost) or
``last`` (the final assimilated time only).
``training.latent_da.analysis_skip_cold_start`` (default true) drops the first input time from
the candidates: its analysis is the learned ``init_state`` plus one local update, with no
background, so withheld cells away from observations are unconstrained there and only add noise.
The loss is averaged over the forecast steps, as in the data-space DA methods.
``training.latent_da.analysis_cells`` (default ``withheld``) set to ``all`` scores the analysis on
every observed cell instead: the pre-dropout targets when a dropout is configured, else the
normalised batch itself (complete inputs such as ERA5, where nothing is withheld). It ties the
analysis latent to the decoder's state space, so the decode of an analysis is a trained map.
``training.latent_da.analysis_score_diagnostics`` (default false) adds, with ``withheld``, every
observed cell of the diagnostic variables: they are never inputs, so the dropout cannot withhold
them and they would otherwise be trained by the forecast loss alone.

``training.corrector`` must be unset: the model's satellite decoder heads replace it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from anemoi.models.preprocessing.imputer import BaseImputer
from anemoi.models.preprocessing.imputer import InputOnlyImputer
from anemoi.models.preprocessing.structured_dropout import StructuredObsDropout
from anemoi.training.train.methods.single import SingleTraining
from anemoi.training.train.step_output import TrainingStepOutput
from anemoi.training.utils.index_space import IndexSpace

if TYPE_CHECKING:
    from anemoi.models.models.latent_da import AnemoiLatentDAModel

LOGGER = logging.getLogger(__name__)


class LatentDATraining(SingleTraining):
    """Latent DA cycling with analysis, background and forecast losses."""

    # No __init__: Lightning's save_hyperparameters walks __init__ frames (see DATrainingMixin).

    # ------------------------------------------------------------------ config

    @property
    def _latent_training_config(self) -> dict:
        return self.config.training.get("latent_da") or {}

    @property
    def analysis_loss_weight(self) -> float:
        return float(self._latent_training_config.get("analysis_loss_weight", 0.0))

    @property
    def analysis_times(self) -> str:
        mode = str(self._latent_training_config.get("analysis_times", "all"))
        if mode not in {"all", "random", "last"}:
            msg = f"training.latent_da.analysis_times must be 'all', 'random' or 'last', got '{mode}'."
            raise ValueError(msg)
        return mode

    @property
    def analysis_skip_cold_start(self) -> bool:
        return bool(self._latent_training_config.get("analysis_skip_cold_start", True))

    @property
    def analysis_cells(self) -> str:
        mode = str(self._latent_training_config.get("analysis_cells", "withheld"))
        if mode not in {"withheld", "all"}:
            msg = f"training.latent_da.analysis_cells must be 'withheld' or 'all', got '{mode}'."
            raise ValueError(msg)
        return mode

    @property
    def analysis_score_diagnostics(self) -> bool:
        return bool(self._latent_training_config.get("analysis_score_diagnostics", False))

    def _diagnostic_output_columns(self, dataset_name: str, device: torch.device) -> torch.Tensor:
        """Boolean over the DATA_OUTPUT columns: True for the diagnostic variables."""
        indices = self.data_indices[dataset_name]
        full = self._loss_target_idx(dataset_name, device)
        diagnostic = torch.as_tensor(indices.data.output.diagnostic, dtype=torch.long, device=device)
        return torch.isin(full, diagnostic)

    def _select_analysis_times(self, assimilated: list[int]) -> set[int]:
        """Assimilated batch times whose analysis is decoded and scored this step."""
        names = list(getattr(self, "_withheld", {}))
        candidates = [t for t in assimilated if any(self._analysis_target(n, t) is not None for n in names)]
        if not candidates:
            return set()
        mode = self.analysis_times
        if mode == "all":
            return set(candidates)
        if mode == "last":
            return {assimilated[-1]} & set(candidates)
        return {candidates[int(torch.randint(len(candidates), (1,)))]}

    @property
    def _latent_model(self) -> AnemoiLatentDAModel:
        model = self.model.model
        for name in ("init_state", "assimilate", "step", "decode"):
            if not hasattr(model, name):
                msg = f"LatentDATraining needs an AnemoiLatentDAModel; {type(model).__name__} lacks '{name}'."
                raise TypeError(msg)
        corrector = getattr(self.config.training, "corrector", None)
        if corrector is not None and getattr(corrector, "instrument_groups", None):
            msg = "LatentDATraining: training.corrector must be unset (satellite decoder heads replace it)."
            raise ValueError(msg)
        return model

    def _loss_target_idx(self, dataset_name: str, device: torch.device) -> torch.Tensor:
        """DATA_FULL columns of the data-output variables (model outputs + ``target`` variables)."""
        cache = self.__dict__.setdefault("_latent_loss_target_idx", {})
        idx = cache.get(dataset_name)
        if idx is None or idx.device != device:
            positions = self.data_indices[dataset_name].data_output_positions_in_data_full
            idx = torch.as_tensor(positions, dtype=torch.long, device=device)
            cache[dataset_name] = idx
        return idx

    # ------------------------------------------------------------------ batch

    def _normalize_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run the pre-processors, keeping the pre-dropout targets and the dropout mask (training only).

        Stores ``self._withheld[name] = (clean, scored)`` for the first ``multi_step`` times
        in DATA_OUTPUT columns: ``clean`` is the normalised value before dropout (NaN where no
        observation exists), ``scored`` marks the cells the dropout removed (``analysis_cells:
        withheld``, plus every observed diagnostic cell with ``analysis_score_diagnostics``) or
        every observed cell (``all``). With ``all`` and no dropout it stores ``(x, None)``: the
        normalised batch in DATA_FULL columns, scored on every cell.
        """
        withheld = {}
        active = self.training and self.analysis_loss_weight > 0
        all_cells = self.analysis_cells == "all"
        for dataset_name in batch:
            x = batch[dataset_name]
            clean = None
            self._check_variable_mask_inputs(dataset_name)
            for processor in self.model.pre_processors[dataset_name].processors.values():
                is_dropout = isinstance(processor, StructuredObsDropout)
                if is_dropout and active:
                    n_times = min(processor.multi_step, x.shape[1])
                    idx = self._loss_target_idx(dataset_name, x.device)
                    clean = x[:, :n_times].index_select(-1, idx).clone()
                x = processor(x, in_place=True, inverse=False)
                if clean is not None and is_dropout:
                    observed = ~torch.isnan(clean)
                    if not all_cells:
                        dropped = torch.isnan(x[:, : clean.shape[1]].index_select(-1, idx))
                        if self.analysis_score_diagnostics:
                            dropped |= self._diagnostic_output_columns(dataset_name, x.device)
                        observed &= dropped
                    withheld[dataset_name] = (clean, observed)
            if active and all_cells and dataset_name not in withheld:
                withheld[dataset_name] = (x, None)
            batch[dataset_name] = x
        self._withheld = withheld
        return batch

    def _check_variable_mask_inputs(self, dataset_name: str) -> None:
        """Refuse an imputer in front of an input group embedding with ``variable_mask`` (checked once).

        The model reads validity from the NaNs of its inputs; an imputer fills them first, so every
        value would look observed.
        """
        checked = self.__dict__.setdefault("_variable_mask_checked", set())
        if dataset_name in checked:
            return
        checked.add(dataset_name)
        uses_mask = getattr(self.model.model, "_uses_variable_mask", None)
        if uses_mask is None or not uses_mask(dataset_name):
            return
        processors = self.model.pre_processors[dataset_name].processors
        imputers = [name for name, p in processors.items() if isinstance(p, (BaseImputer, InputOnlyImputer))]
        if imputers:
            msg = (
                f"model.input_groups.{dataset_name}.variable_mask reads missing inputs from their NaNs, but the "
                f"pre-processors {imputers} fill them first. Remove the imputer: the latent DA model fills NaNs itself."
            )
            raise ValueError(msg)

    def _analysis_target(self, dataset_name: str, t: int) -> torch.Tensor | None:
        """DATA_OUTPUT target at batch time ``t`` with only the scored cells kept, or None."""
        entry = getattr(self, "_withheld", {}).get(dataset_name)
        if entry is None:
            return None
        clean, dropped = entry
        if dropped is None:  # full batch (analysis_cells: all, no dropout)
            return clean[:, t : t + 1].index_select(-1, self._loss_target_idx(dataset_name, clean.device))
        if t >= clean.shape[1]:
            return None
        mask = dropped[:, t : t + 1]
        if not bool(mask.any()):
            return None
        return torch.where(mask, clean[:, t : t + 1], torch.full_like(clean[:, t : t + 1], float("nan")))

    # ------------------------------------------------------------------ step

    def _x_at(self, batch: dict[str, torch.Tensor], t: int) -> dict[str, torch.Tensor]:
        return {
            name: b[:, t : t + 1].index_select(-1, self.data_indices[name].data.input.full.to(b.device))
            for name, b in batch.items()
        }

    def _score(
        self,
        y_pred: dict[str, torch.Tensor],
        y_target: dict[str, torch.Tensor],
        rollout_step: int,
        validation_mode: bool,
    ) -> tuple[torch.Tensor | None, dict]:
        loss, metrics, _ = self.compute_loss_metrics(
            y_pred,
            y_target,
            rollout_step=rollout_step,
            validation_mode=validation_mode,
            pred_layout=IndexSpace.MODEL_OUTPUT,
            target_layout=IndexSpace.DATA_OUTPUT,
        )
        return loss, metrics

    def _score_step(
        self,
        y_pred: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        rollout_step: int,
        validation_mode: bool,
        metrics: dict,
    ) -> torch.Tensor | None:
        """Score a decoded step against its DATA_OUTPUT targets; adds the step's metrics to ``metrics``."""
        y = self.task.get_targets(batch, rollout_step=rollout_step)
        y_target = {name: v.index_select(-1, self._loss_target_idx(name, v.device)) for name, v in y.items()}
        loss, metrics_next = self._score(y_pred, y_target, rollout_step, validation_mode)
        metrics.update(metrics_next)
        return loss

    def _analysis_loss(
        self,
        model: AnemoiLatentDAModel,
        z: torch.Tensor,
        x_t: dict[str, torch.Tensor],
        t: int,
        kw: dict,
    ) -> torch.Tensor | None:
        targets = {name: self._analysis_target(name, t) for name in x_t}
        if all(v is None for v in targets.values()):
            return None
        y_pred = model.decode(z, x_t, **kw)
        loss = None
        for name, target in targets.items():
            if target is None:
                continue
            loss_ds, _ = self._score({name: y_pred[name]}, {name: target}, rollout_step=0, validation_mode=False)
            if loss_ds is not None:
                loss = loss_ds if loss is None else loss + loss_ds
        return loss

    def _step(
        self,
        batch: dict[str, torch.Tensor],
        validation_mode: bool = False,
    ) -> TrainingStepOutput:
        model = self._latent_model
        kw = {"model_comm_group": self.model_comm_group, "grid_shard_sizes": self.grid_shard_sizes}
        first = next(iter(batch.values()))
        loss = torch.zeros(1, dtype=first.dtype, device=self.device, requires_grad=False)
        metrics: dict = {}
        y_preds = []
        analysis_losses = []
        use_analysis = not validation_mode and self.analysis_loss_weight > 0

        input_times = list(self.task.get_batch_input_indices())
        task_steps = self.task.steps("validation" if validation_mode else "training")
        # Validation may score only the final step: every step is still decoded (the plot
        # callbacks index predictions by step), but earlier steps add no loss or metrics.
        last_step_only = validation_mode and getattr(self.task, "validation_last_step_only", False)
        n_forecast = 1 if last_step_only else max(1, sum(1 for s in task_steps if not s.get("is_da", False)))
        analysis_at = self._analysis_times_this_step(input_times, task_steps) if use_analysis else set()

        # Spin-up over the input window: assimilate each input time in turn.
        z = model.init_state(first.shape[0], first.shape[2])
        for k, t in enumerate(input_times):
            x_t = self._x_at(batch, t)
            if k > 0:
                z = model.step(z, x_t, **kw)
            z = model.assimilate(z, x_t, **kw)
            if t in analysis_at:
                analysis_losses.append(self._analysis_loss(model, z, x_t, t, kw))

        for i, task_kwargs in enumerate(task_steps):
            is_da = task_kwargs.get("is_da", False)
            rollout_step = task_kwargs["rollout_step"]
            (t,) = self.task.get_batch_output_indices(rollout_step=rollout_step)
            x_t = self._x_at(batch, t)
            z = model.step(z, x_t, **kw)
            score = not (last_step_only and i < len(task_steps) - 1)
            weight = (self.task.da_loss_weight if is_da else 1.0) if score else 0.0
            if weight > 0 or validation_mode:
                # Training discards predictions, so a zero-weight background is never decoded.
                y_pred = model.decode(z, x_t, **kw)
                y_preds.append(y_pred)
                if score:
                    loss_next = self._score_step(y_pred, batch, rollout_step, validation_mode, metrics)
                    if loss_next is not None and weight > 0:
                        loss = loss + weight * loss_next
            if is_da:
                z = model.assimilate(z, x_t, **kw)
                if t in analysis_at:
                    analysis_losses.append(self._analysis_loss(model, z, x_t, t, kw))

        loss = loss / n_forecast + self._reduce_analysis_losses(analysis_losses, batch_size=first.shape[0])
        return TrainingStepOutput(loss=loss, metrics=metrics, predictions=y_preds)

    def _analysis_times_this_step(self, input_times: list[int], task_steps: tuple[dict, ...]) -> set[int]:
        """Batch times whose analysis is scored: chosen among the input window and the DA cycles.

        The cold-start time (first input time) is left out when ``analysis_skip_cold_start``.
        """
        da_times = [
            self.task.get_batch_output_indices(rollout_step=s["rollout_step"])[0]
            for s in task_steps
            if s.get("is_da", False)
        ]
        if self.analysis_skip_cold_start:
            input_times = input_times[1:]
        return self._select_analysis_times(input_times + da_times)

    def _reduce_analysis_losses(self, losses: list[torch.Tensor | None], batch_size: int) -> torch.Tensor | float:
        """Weighted mean of the analysis losses (0 when there are none); logs the unweighted mean."""
        losses = [a for a in losses if a is not None]
        if not losses:
            return 0.0
        analysis = torch.stack([a.reshape(()) for a in losses]).mean()
        self.log(
            "train_latent_analysis_loss",
            analysis.detach(),
            on_epoch=True,
            on_step=True,
            prog_bar=False,
            logger=self.logger_enabled,
            batch_size=batch_size,
            sync_dist=True,
        )
        return self.analysis_loss_weight * analysis
