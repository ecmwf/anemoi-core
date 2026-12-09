# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from anemoi.models.layers.utils import maybe_checkpoint
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportTendModelEncProcDec
from anemoi.models.transport.objectives import EDMDiffusionModelObjective
from anemoi.models.transport.objectives import FlowMatchingModelObjective
from anemoi.training.data.tendency_statistics import check_tendency_reference
from anemoi.training.diagnostics.callbacks.plot_adapter import EnsemblePlotAdapterWrapper
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.train.methods.edm_diffusion import EDMDiffusionTransportObjective
from anemoi.training.train.methods.flow_matching import FlowMatchingTransportObjective
from anemoi.training.train.methods.transport_base import PreparedPredictionTarget
from anemoi.training.train.methods.transport_base import TransportObjective
from anemoi.training.train.step_output import TrainingStepOutput
from anemoi.training.utils.index_space import IndexSpace
from anemoi.training.utils.inference_support import check_inference_support

if TYPE_CHECKING:
    from collections.abc import Mapping

    from anemoi.models.data import Batch
    from anemoi.models.data.sources import Source

LOGGER = logging.getLogger(__name__)


class PredictionMode:
    """Prepare either state targets or tendency targets for transport training."""

    def __init__(self, module: TransportTraining) -> None:
        self.module = module

    def prepare_target(
        self,
        batch: Batch,
        x: Batch,
    ) -> PreparedPredictionTarget:
        raise NotImplementedError

    def reconstruct_prediction(
        self,
        prediction: Batch,
        prepared: PreparedPredictionTarget,
    ) -> Batch:
        raise NotImplementedError

    def prepare_metric_target(self, prepared: PreparedPredictionTarget) -> Batch:
        return prepared.metric_target


class StatePredictionMode(PredictionMode):
    """Prediction mode where the model learns the future state directly."""

    def prepare_target(
        self,
        batch: Batch,
        x: Batch,
    ) -> PreparedPredictionTarget:
        del x
        raw_target, target_forcings = self.module.predicted_targets(batch)
        # Loss and metric targets keep their NaNs so missing observations are
        # masked in the loss (imputation skipped).
        target_full = self.module.preprocess_targets(raw_target)
        # The model target is made noisy and fed through the network, so it must
        # be imputed like the model inputs: NaNs would spread through message
        # passing and poison the whole prediction.
        model_state = self.module.preprocess_inputs(raw_target)
        model_target = self.module.reduce_data_output_target_to_model_output(
            self.module.get_data_output_target(model_state),
        )
        # NaN-preserving counterpart of model_target, used by objectives that
        # derive their loss target from model_target (e.g. the flow-matching
        # velocity) to re-mask missing observations.
        model_target_missing = self.module.reduce_data_output_target_to_model_output(
            self.module.get_data_output_target(target_full),
        )
        return PreparedPredictionTarget(
            model_target=model_target,
            loss_target=target_full,
            loss_target_layout=IndexSpace.DATA_FULL,
            metric_target=target_full,
            model_target_missing=model_target_missing,
            target_forcings=self.module.preprocess_inputs(target_forcings),
        )

    def reconstruct_prediction(
        self,
        prediction: Batch,
        prepared: PreparedPredictionTarget,
    ) -> Batch:
        del prepared
        return prediction


class TendencyPredictionMode(PredictionMode):
    """Prediction mode where the model learns changes against a reference state.

    The reference is the latest input of the dataset itself or of another dataset, see
    ``AnemoiTransportTendModelEncProcDec.reference_state``.

    A tendency is normalised like any other source, by the state processors, as a source
    carrying the tendency statistics of its lead time; see
    ``AnemoiTransportTendModelEncProcDec.compute_tendency``.
    """

    def __init__(self, module: TransportTraining) -> None:
        super().__init__(module)
        self._tendency_statistics = self._resolve_tendency_statistics()

    @property
    def _tendency_model(self) -> AnemoiTransportTendModelEncProcDec:
        return self.module.model.model

    def _resolve_tendency_statistics(self) -> dict[str, list[Mapping]]:
        """Return the tendency statistics of each output step, per dataset."""
        if not isinstance(self._tendency_model, AnemoiTransportTendModelEncProcDec):
            msg = (
                "The tendency prediction mode needs a tendency transport model "
                f"(AnemoiTransportTendModelEncProcDec), got {type(self._tendency_model).__name__}."
            )
            raise TypeError(msg)
        self._check_tendency_references()
        statistics = self.module.statistics_tendencies
        if statistics is None:
            msg = "Tendency statistics are required for tendency-based transport models."
            raise ValueError(msg)
        resolved = {}
        for dataset_name in self._tendency_model.target_datasets:
            try:
                resolved[dataset_name] = self._tendency_model.tendency_statistics(
                    dataset_name,
                    statistics.get(dataset_name),
                )
            except ValueError as error:
                path = self._tendency_statistics_file(dataset_name)
                if path is None:
                    raise
                msg = (
                    f"{error} They come from dataloader.training.datasets.{dataset_name}.tendency_statistics_file "
                    f"({path}): add the variables learned as tendencies to it."
                )
                raise ValueError(msg) from error
        return resolved

    def _check_tendency_references(self) -> None:
        """Check that a dataset with a tendency reference from another dataset has a statistics file.

        Such a dataset needs ``dataloader.training.datasets.<name>.tendency_statistics_file``: its reader's tendency
        statistics describe changes over time, not differences to the other dataset.
        """
        check_tendency_reference(
            self._tendency_model.tendency_reference,
            {name: self._tendency_statistics_file(name) for name in self._tendency_model.data_indices},
        )

    def _tendency_statistics_file(self, dataset_name: str) -> str | None:
        """The file the tendency statistics of ``dataset_name`` come from, if any (recorded by its reader)."""
        statistics = (self.module.statistics_tendencies or {}).get(dataset_name) or {}
        return statistics.get("file")

    def prepare_target(
        self,
        batch: Batch,
        x: Batch,
    ) -> PreparedPredictionTarget:
        """Build tendency targets for training and state targets for validation metrics.

        Only the predicted datasets get targets; the datasets the model only reads stay inputs.
        """
        raw_state_target, target_forcings = self.module.predicted_targets(batch)
        if any(source.is_tabular for source in raw_state_target.values()):
            msg = "Tendency prediction mode is not implemented for predicting sparse observation datasets."
            raise NotImplementedError(msg)

        # The reference state in physical units, which turns states into tendencies and back.
        reference = self._tendency_model.reference_state(
            x,
            {name: self.module._grid_shard_sizes(view) for name, view in x.items()},
            self.module.model_comm_group,
            self.module.model.post_processors,
        )
        for dataset_name, state in raw_state_target.items():
            self._tendency_model.check_reference_alignment(
                dataset_name,
                state,
                reference[dataset_name],
            )

        def tendencies(states: Batch) -> Batch:
            data_output = self.module.get_data_output_target(states)
            return data_output.with_sources(
                {
                    dataset_name: self._tendency_model.compute_tendency(
                        dataset_name,
                        state,
                        reference[dataset_name],
                        self._tendency_statistics[dataset_name],
                        self.module.model.pre_processors[dataset_name],
                        self.module.model.post_processors[dataset_name],
                    )
                    for dataset_name, state in data_output.items()
                },
            )

        # The tendency fed through the network (as the noisy target) is built from states
        # imputed like the model inputs, since NaNs would spread through message passing. The
        # loss and metric targets keep their NaNs, so the loss (with ignore_nans) and the
        # validation metrics skip missing values instead of fitting imputed ones.
        state_target_full = self.module.preprocess_targets(raw_state_target)
        tendency_target = self.module.reduce_data_output_target_to_model_output(
            tendencies(self.module.preprocess_inputs(raw_state_target)),
        )
        tendency_target_full = tendencies(state_target_full)
        return PreparedPredictionTarget(
            model_target=tendency_target,
            loss_target=tendency_target_full,
            loss_target_layout=IndexSpace.DATA_OUTPUT,
            metric_target=state_target_full,
            model_target_missing=self.module.reduce_data_output_target_to_model_output(tendency_target_full),
            target_forcings=self.module.preprocess_inputs(target_forcings),
            reference=reference,
        )

    def reconstruct_prediction(
        self,
        prediction: Batch,
        prepared: PreparedPredictionTarget,
    ) -> Batch:
        """Convert predicted (normalised) tendencies into normalised states."""
        return prediction.with_sources(
            {
                dataset_name: self._tendency_model.add_tendency_to_state(
                    dataset_name,
                    prepared.reference[dataset_name],
                    tendency,
                    self._tendency_statistics[dataset_name],
                    self.module.model.post_processors[dataset_name],
                    pre_processors=self.module.model.pre_processors[dataset_name],
                )
                for dataset_name, tendency in prediction.items()
            },
        )


PREDICTION_MODE_CLASSES = {
    "state": StatePredictionMode,
    "tendency": TendencyPredictionMode,
}


# The training-side objective that goes with each model-side objective.
TRANSPORT_OBJECTIVE_CLASSES = {
    EDMDiffusionModelObjective: EDMDiffusionTransportObjective,
    FlowMatchingModelObjective: FlowMatchingTransportObjective,
}


class TransportTraining(BaseTrainingModule):
    """Training module for EDM diffusion and flow-matching transport models.

    The prediction mode turns the batch into state or tendency targets; the transport objective corrupts
    them and says what the model learns from the noisy target.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._validate_single_step_task()
        self._check_inference_support()
        # The model decides both: its class says whether it predicts states or tendencies, and its
        # objective says how the target is made noisy.
        self._prediction_mode = self._get_prediction_mode_cls()(self)
        self._transport_objective = self._get_transport_objective_cls()(self)
        self._transport_objective.check_losses(self.loss)

    def _check_inference_support(self) -> None:
        """Reject configurations that train but that anemoi-inference cannot run, also without config validation."""
        check_inference_support(
            getattr(self.model.model, "tendency_reference", None) or {},
            {name: list(indices.model.input.name_to_index) for name, indices in self.data_indices.items()},
        )

    def _validate_single_step_task(self) -> None:
        """Reject rollout configs: transport steps train and validate on the first rollout step only."""
        rollout = getattr(self.task, "rollout", None)
        if rollout is None:
            return
        max_rollout = max(rollout.step, rollout.maximum, getattr(self.task, "validation_rollout", None) or 1)
        if max_rollout > 1:
            msg = (
                f"Transport training does not implement rollout, but the task unrolls up to {max_rollout} steps. "
                "Set task.rollout.start and task.rollout.maximum to 1 and task.validation_rollout to null."
            )
            raise ValueError(msg)

    def _get_prediction_mode_cls(self) -> type[PredictionMode]:
        model = self.model.model
        prediction_mode = getattr(model, "prediction_mode", None)
        try:
            return PREDICTION_MODE_CLASSES[prediction_mode]
        except KeyError as exc:
            msg = (
                f"{type(model).__name__} declares the prediction mode {prediction_mode!r}; transport training "
                f"supports {', '.join(PREDICTION_MODE_CLASSES)}."
            )
            raise ValueError(msg) from exc

    @property
    def prediction_mode(self) -> PredictionMode:
        """Return the state/tendency target handler for this module."""
        return self._prediction_mode

    @property
    def plot_adapter(self) -> EnsemblePlotAdapterWrapper:
        """Wrap the task plot adapter with ensemble-dimension handling."""
        if not hasattr(self, "_ensemble_plot_adapter"):
            self._ensemble_plot_adapter = EnsemblePlotAdapterWrapper(self.task._plot_adapter)
        return self._ensemble_plot_adapter

    def predicted_datasets(self, batch: Batch) -> Batch:
        """Keep only the datasets the model predicts, i.e. those with a decoder."""
        predicted = self.model.model.target_datasets
        return batch.with_sources({name: source for name, source in batch.items() if name in predicted})

    def predicted_targets(self, batch: Batch) -> tuple[Batch, Batch]:
        """Return the raw target states and the output-time forcings of the predicted datasets.

        Datasets the model only reads need no output-time window, so the task never sees them here.
        """
        target, _, target_forcings = self.task.get_targets(
            self.predicted_datasets(batch),
            data_indices=self.data_indices,
        )
        return target, target_forcings

    def get_data_output_target(self, target_full: Batch) -> Batch:
        """Select the target variables that are present in the dataset output."""
        y = target_full
        for dataset_name, target_dataset in target_full.items():
            var_idx = self.data_indices[dataset_name].data.output.full.tolist()
            # select() narrows the spec (variables, statistics) along with the data.
            selected = target_dataset.select(variables=var_idx)
            y = y.replace(dataset_name, selected)
            LOGGER.debug(
                "SHAPE: y_data_output[%s].shape = %s",
                dataset_name,
                selected.values.shape if hasattr(selected.values, "shape") else [t.shape for t in selected.values],
            )
        return y

    def reduce_data_output_target_to_model_output(
        self,
        y_data_output: Batch,
    ) -> Batch:
        """Select only the variables that the model predicts."""
        y_reduced = y_data_output
        for dataset_name, y_dataset in y_data_output.items():
            # select() only copies when the kept variables are not a run of neighbours, such as 3, 4, 5.
            selected = y_dataset.select(
                variables=self.data_indices[dataset_name].model_output_positions_in_data_output,
            )
            y_reduced = y_reduced.replace(dataset_name, selected)
            LOGGER.debug(
                "SHAPE: y_model_output[%s].shape = %s",
                dataset_name,
                (
                    selected.values.shape
                    if isinstance(selected.values, torch.Tensor)
                    else [t.shape for t in selected.values]
                ),
            )
        return y_reduced

    def compute_dataset_loss_metrics(
        self,
        y_pred: Source,
        y: Source,
        dataset_name: str,
        validation_mode: bool = False,
        metric_prediction: Batch | None = None,
        metric_target: Batch | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor], Source]:
        """Compute loss according to the objective and validation metrics in clean-state space."""
        y_pred_full, y_full, grid_shard_slice = self._prepare_tensors_for_loss(
            y_pred,
            y,
            validation_mode=validation_mode,
            dataset_name=dataset_name,
        )

        loss = self._compute_loss(
            y_pred_full,
            y_full,
            grid_shard_slice=grid_shard_slice,
            dataset_name=dataset_name,
            **kwargs,
        )

        metrics_next = {}
        if validation_mode:
            assert metric_prediction is not None, "metric_prediction must be provided for validation metrics."
            assert metric_target is not None, "metric_target must be provided for validation metrics."
            assert dataset_name in metric_prediction, f"{dataset_name} must be a key in metric_prediction."
            assert dataset_name in metric_target, f"{dataset_name} must be a key in metric_target."
            assert metric_prediction[dataset_name] is not None, "metric_prediction must be provided."
            assert metric_target[dataset_name] is not None, "metric_target must be provided."

            metric_prediction_full, metric_target_full, grid_shard_slice = self._prepare_tensors_for_loss(
                metric_prediction[dataset_name],
                metric_target[dataset_name],
                validation_mode=validation_mode,
                dataset_name=dataset_name,
            )

            metric_kwargs = {k: v for k, v in kwargs.items() if k not in {"pred_layout", "target_layout"}}
            metrics_next = self._compute_metrics(
                metric_prediction_full,
                metric_target_full,
                grid_shard_slice=grid_shard_slice,
                dataset_name=dataset_name,
                pred_layout=IndexSpace.MODEL_OUTPUT,
                target_layout=IndexSpace.DATA_FULL,
                **metric_kwargs,
            )
            return loss, metrics_next, metric_prediction_full

        return loss, metrics_next, y_pred

    def _get_transport_objective_cls(self) -> type[TransportObjective]:
        model_objective = self.model.model.transport_model_objective
        try:
            return TRANSPORT_OBJECTIVE_CLASSES[type(model_objective)]
        except KeyError as exc:
            msg = f"No transport training objective for the model objective {type(model_objective).__name__}."
            raise ValueError(msg) from exc

    @property
    def transport_objective(self) -> TransportObjective:
        """Return the selected transport objective for this module."""
        return self._transport_objective

    def forward(
        self,
        x: Batch,
        noisy_target: Batch,
        condition: dict[str, torch.Tensor],
        target_forcings: Batch | None = None,
    ) -> Batch:
        return self.model.model(
            x,
            noisy_target,
            condition,
            model_comm_group=self.model_comm_group,
            target_forcings=target_forcings,
        )

    def _compute_loss(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        grid_shard_slice: slice | None = None,
        dataset_name: str | None = None,
        pred_layout: IndexSpace | str | None = None,
        target_layout: IndexSpace | str | None = None,
        weights: dict[str, torch.Tensor | list[torch.Tensor]] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Compute the training loss, with any further arguments the transport objective adds (EDM: weights)."""
        return super()._compute_loss(
            y_pred,
            y,
            grid_shard_slice=grid_shard_slice,
            dataset_name=dataset_name,
            pred_layout=pred_layout,
            target_layout=target_layout,
            extra_loss_kwargs=self.transport_objective.loss_kwargs(y_pred, dataset_name, weights),
            **kwargs,
        )

    def _check_nan_network_target(self, model_target: Batch) -> None:
        """Fail loudly when the target passed through the network still contains NaNs.

        The noisy target goes through the network together with the inputs, diagnostics
        included, so it is imputed like the inputs. A variable the imputer does not cover keeps
        its NaNs, and one NaN spreads through the graph and makes the whole prediction NaN.
        """
        nan_targets = self._nan_variables_per_dataset(
            model_target,
            {name: self.data_indices[name].model.output.name_to_index for name, _ in model_target.items()},
        )
        if not nan_targets:
            return
        msg = (
            f"The target passed through the transport network contains NaNs after imputation: {nan_targets}. "
            "One NaN makes the whole prediction NaN. Add an imputer "
            "(e.g. anemoi.models.preprocessing.imputer.InputImputer) for these variables to the dataset's processors."
        )
        raise ValueError(msg)

    def _step(
        self,
        batch: Batch,
        validation_mode: bool = False,
    ) -> TrainingStepOutput:
        """Run one training or validation step for the selected transport objective."""
        x = self.preprocess_inputs(self.task.get_inputs(batch, data_indices=self.data_indices))
        prepared_target = self.prediction_mode.prepare_target(batch, x)
        self._check_nan_network_target(prepared_target.model_target)
        prepared_objective = self.transport_objective.prepare(prepared_target)

        prediction = self(
            x,
            prepared_objective.noisy_target,
            prepared_objective.condition,
            target_forcings=prepared_target.target_forcings,
        )
        loss_prediction = self.transport_objective.prepare_loss_prediction(prediction, prepared_objective)

        metric_prediction = None
        metric_target = None
        plot_kwargs: dict[str, dict[str, Source]] = {}
        if validation_mode:
            conditioned_endpoint = self.prediction_mode.reconstruct_prediction(
                prepared_objective.noisy_target,
                prepared_target,
            )
            plot_kwargs["auxiliary_output"] = {
                dataset_name: target.map_data(torch.Tensor.detach)
                for dataset_name, target in conditioned_endpoint.items()
            }
            if prepared_target.reference is not None:
                # The state the tendencies are added to, shown as the input of the predicted datasets.
                plot_kwargs["plot_input"] = {
                    dataset_name: reference.map_data(torch.Tensor.detach)
                    for dataset_name, reference in prepared_target.reference.items()
                }
            endpoint_prediction = self.transport_objective.reconstruct_endpoint(prediction, prepared_objective)
            metric_prediction = self.prediction_mode.reconstruct_prediction(endpoint_prediction, prepared_target)
            metric_target = self.prediction_mode.prepare_metric_target(prepared_target)

        loss, metrics, y_pred = maybe_checkpoint(
            self.compute_loss_metrics,
            self.loss_gradient_checkpointing,
            loss_prediction,
            prepared_objective.loss_target,
            metric_prediction=metric_prediction,
            metric_target=metric_target,
            weights=prepared_objective.weights,
            validation_mode=validation_mode,
            pred_layout=prepared_objective.pred_layout,
            target_layout=prepared_objective.loss_target_layout,
        )

        return TrainingStepOutput(loss=loss, metrics=metrics, predictions=[y_pred], plot_kwargs=plot_kwargs)
