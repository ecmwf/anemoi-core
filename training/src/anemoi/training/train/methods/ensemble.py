# (C) Copyright 2024-2026 Anemoi contributors.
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
from torch.utils.checkpoint import checkpoint

from anemoi.models.data import Batch
from anemoi.models.distributed.graph import gather_tensor
from anemoi.training.diagnostics.callbacks.plot_adapter import EnsemblePlotAdapterWrapper
from anemoi.training.train.methods.base import _NO_REFERENCE
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from torch.distributed.distributed_c10d import ProcessGroup

    from anemoi.models.data.layout import TensorLayout
    from anemoi.models.data.sources import BaseTemplate
    from anemoi.models.data.sources import Source
    from anemoi.training.train.step_output import TrainingStepOutput
    from anemoi.training.train.training_task.base import BaseTask

LOGGER = logging.getLogger(__name__)


class EnsembleTraining(BaseTrainingModule):
    """Graph neural network forecaster for ensembles for PyTorch Lightning."""

    def __init__(
        self,
        *,
        config: DictConfig,
        task: BaseTask,
        statistics: dict,
        statistics_tendencies: dict,
        data_indices: dict,
        data_types: dict[str, str],
        metadata: dict,
        supporting_arrays: dict,
    ) -> None:
        """Initialize graph neural network forecaster.

        Parameters
        ----------
        config : DictConfig
            Job configuration
        task : BaseTask
            Training task
        statistics : dict
            Statistics of the training data
        data_indices : dict
            Indices of the training data,
        data_types : dict[str, str]
            Kind of data of each dataset (``"gridded"``, ``"tabular"``).
        metadata : dict
            Provenance information
        """
        super().__init__(
            config=config,
            task=task,
            statistics=statistics,
            statistics_tendencies=statistics_tendencies,
            data_indices=data_indices,
            data_types=data_types,
            metadata=metadata,
            supporting_arrays=supporting_arrays,
        )

        # num_gpus_per_ensemble >= 1 and num_gpus_per_ensemble >= num_gpus_per_model (as per the DDP strategy)
        self.model_comm_group_size = config.system.hardware.num_gpus_per_model
        num_gpus_per_model = config.system.hardware.num_gpus_per_model
        num_gpus_per_ensemble = config.system.hardware.num_gpus_per_ensemble

        assert num_gpus_per_ensemble % num_gpus_per_model == 0, (
            "Invalid ensemble vs. model size GPU group configuration: "
            f"{num_gpus_per_ensemble} mod {num_gpus_per_model} != 0.\
            If you would like to run in deterministic mode, please use aifs-train"
        )

        self.effective_lr = (
            config.system.hardware.num_nodes
            * config.system.hardware.num_gpus_per_node
            * config.training.optimization.lr
            / num_gpus_per_ensemble
        )
        LOGGER.info(
            "Base (config) learning rate: %e -- Effective learning rate: %e",
            config.training.optimization.lr,
            self.effective_lr,
        )

        self.nens_per_device = config.training.ensemble_size_per_device
        self.nens_per_group = self.nens_per_device * num_gpus_per_ensemble // num_gpus_per_model
        LOGGER.info("Ensemble size: per device = %d, per ens-group = %d", self.nens_per_device, self.nens_per_group)

        # lazy init ensemble group info, will be set by the DDPEnsGroupStrategy.
        # Defaults are the single-device values used by SingleDeviceStrategy,
        # which does not set up communication groups. A ``None`` process group
        # makes the ensemble gather a no-op (see gather_tensor).
        self.ens_comm_group = None
        self.ens_comm_group_id = 0
        self.ens_comm_group_rank = 0
        self.ens_comm_num_groups = 1
        self.ens_comm_group_size = 1

        self.ens_comm_subgroup = None
        self.ens_comm_subgroup_id = 0
        self.ens_comm_subgroup_rank = 0
        self.ens_comm_subgroup_num_groups = 1
        self.ens_comm_subgroup_size = 1

    def set_ens_comm_group(
        self,
        ens_comm_group: ProcessGroup,
        ens_comm_group_id: int,
        ens_comm_group_rank: int,
        ens_comm_num_groups: int,
        ens_comm_group_size: int,
    ) -> None:
        self.ens_comm_group = ens_comm_group
        self.ens_comm_group_id = ens_comm_group_id
        self.ens_comm_group_rank = ens_comm_group_rank
        self.ens_comm_num_groups = ens_comm_num_groups
        self.ens_comm_group_size = ens_comm_group_size

    def set_ens_comm_subgroup(
        self,
        ens_comm_subgroup: ProcessGroup,
        ens_comm_subgroup_id: int,
        ens_comm_subgroup_rank: int,
        ens_comm_subgroup_num_groups: int,
        ens_comm_subgroup_size: int,
    ) -> None:
        self.ens_comm_subgroup = ens_comm_subgroup
        self.ens_comm_subgroup_id = ens_comm_subgroup_id
        self.ens_comm_subgroup_rank = ens_comm_subgroup_rank
        self.ens_comm_subgroup_num_groups = ens_comm_subgroup_num_groups
        self.ens_comm_subgroup_size = ens_comm_subgroup_size

    @property
    def plot_adapter(self) -> EnsemblePlotAdapterWrapper:
        """Wrap the task's plot adapter with ensemble handling."""
        if not hasattr(self, "_ensemble_plot_adapter"):
            self._ensemble_plot_adapter = EnsemblePlotAdapterWrapper(self.task._plot_adapter)
        return self._ensemble_plot_adapter

    def _expand_ens_dim(self, batch: Batch) -> Batch:
        """Expand the per-device ensemble dimension by tiling the data nens_per_device times.

        The tiling is driven by each dataset's own layout rather than a fixed dimension.
        """
        new_data = {}
        for dataset_name, source in batch.items():
            dataset_batch = source.values
            layout = source.layout
            if layout is None or layout.ensemble is None:
                msg = f"Dataset {dataset_name!r} has no ensemble axis in its layout ({layout!r})"
                raise ValueError(msg)

            if isinstance(dataset_batch, list):
                # unstructured obs: the batch is the outer list, so each sample is tiled on its own.
                new_data[dataset_name] = [self._tile_members(sample, layout) for sample in dataset_batch]
                shapes = [list(sample.shape) for sample in new_data[dataset_name]]
            else:
                new_data[dataset_name] = self._tile_members(dataset_batch, layout)
                shapes = list(new_data[dataset_name].shape)
            LOGGER.debug("SHAPE: x[%s].shape = %s", dataset_name, shapes)
        return batch.with_data(new_data)

    def _member_template(self, templates: dict[str, BaseTemplate]) -> dict[str, BaseTemplate]:
        """What the model predicts for the tiled members, given the task's target ``templates``.

        The decoder reads its target node count from the template, so it must describe as many
        members as the tiled input. Only the member count changes: the targets themselves keep
        their single member for the loss, and nothing is copied.
        """
        return {
            name: template.with_ensemble_size(template.ensemble_size * self.nens_per_device)
            for name, template in templates.items()
        }

    def _tile_members(self, data: torch.Tensor, layout: TensorLayout) -> torch.Tensor:
        """Repeat the data nens_per_device times along its ensemble axis (identified from the layout)."""
        repeats = [1] * data.ndim
        repeats[layout.axis("ensemble", ndim=data.ndim)] = self.nens_per_device
        return data.repeat(*repeats)

    def compute_dataset_loss_metrics(
        self,
        y_pred: Source,
        y: Source,
        dataset_name: str,
        rollout_step: int | None = None,
        validation_mode: bool = False,
        pred_layout: IndexSpace | str | None = None,
        target_layout: IndexSpace | str | None = None,
        **_kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor], Source]:
        reference = _kwargs.pop("reference", _NO_REFERENCE)
        if reference is not _NO_REFERENCE and reference is not None:
            reference = self._gather_source_members(reference)
        y_pred_ens = self._gather_source_members(y_pred)

        y_pred_ens_full, y_full, grid_shard_slice = self._prepare_tensors_for_loss(
            y_pred_ens,
            y,
            validation_mode=validation_mode,
            dataset_name=dataset_name,
        )

        # torch.compile performance change
        # mark pred_filtered and target_filtered as dynamic shapes
        # (they change based on *_indices)
        # Marking them as dynamic prevents torch from recompiling
        # everytime the *_indices change
        # Tensors must be marked as dynamic before being passed to the compiled function
        dynamic_indices = True  # TODO(cathal): set as true only for validation
        if dynamic_indices:
            full_payload = y_pred_ens_full.values
            for tensor in full_payload if isinstance(full_payload, list) else [full_payload]:
                torch._dynamo.mark_dynamic(tensor, y_pred_ens_full.layout.axis(TensorDim.VARIABLE, ndim=tensor.ndim))

        loss = self._compute_loss(
            y_pred_ens_full,
            y_full,
            grid_shard_slice=grid_shard_slice,
            dataset_name=dataset_name,
            pred_layout=pred_layout,
            target_layout=target_layout,
            extra_loss_kwargs=self._reference_loss_kwargs(reference, gathered=y_pred_ens_full is not y_pred_ens),
        )

        # Compute metrics if in validation mode
        metrics_next = {}
        if validation_mode:
            metrics_next = self._compute_metrics(
                y_pred_ens_full,
                y_full,
                rollout_step=rollout_step,
                dataset_name=dataset_name,
                grid_shard_slice=grid_shard_slice,
                pred_layout=pred_layout,
                target_layout=target_layout,
                **_kwargs,
            )

        return loss, metrics_next, y_pred_ens

    def _gather_source_members(self, source: Source) -> Source:
        """Return ``source`` with the members held by every device of the ensemble subgroup."""
        # a Source has no ndim; the layout's rank is the per-tensor rank (per sample for tabular sources)
        ensemble_axis = source.layout.axis(TensorDim.ENSEMBLE_DIM, ndim=source.layout.ndim)

        def gather_members(tensor: torch.Tensor) -> torch.Tensor:
            return gather_tensor(
                tensor.clone(),  # for bwd because we checkpoint this region
                dim=ensemble_axis,
                sizes=[tensor.shape[ensemble_axis]] * self.ens_comm_subgroup_size,
                mgroup=self.ens_comm_subgroup,
            )

        payload = source.values
        return source.clone(
            values=(
                [gather_members(sample) for sample in payload] if isinstance(payload, list) else gather_members(payload)
            ),
        )

    def _raw_predictions(self, y_pred: Batch, validation_mode: bool) -> Batch:
        """The raw prediction of the target datasets, as ``compute_loss_metrics`` returns it.

        In validation it holds the members gathered from the ensemble subgroup (the plot and metric
        callbacks score the full ensemble); a training step skips the collective.
        """
        if validation_mode:
            return self._gather_members(y_pred)
        return Batch({name: y_pred[name] for name in self.target_dataset_names if name in y_pred})

    def _gather_members(self, y_pred: Batch) -> Batch:
        """Return the predictions of the target datasets with the members of the whole ensemble subgroup."""
        return Batch(
            {name: self._gather_source_members(y_pred[name]) for name in self.target_dataset_names if name in y_pred},
        )

    def forward(
        self,
        x: Batch,
        rollout_step: int | None = None,
        **kwargs,
    ) -> Batch:
        """Forward method.

        This method calls the model's forward method with the appropriate
        communication group and sharding information.
        """
        assert isinstance(x, Batch), f"EnsembleTraining.forward expects a Batch, got {type(x).__name__}"
        if rollout_step is not None:
            kwargs["fcstep"] = rollout_step
        else:
            kwargs["fcstep"] = 0  # TODO(Mario,Simon): set the conditioning on the step optional

        return self.model(
            x,
            model_comm_group=self.model_comm_group,
            **kwargs,
        )

    def _step(
        self,
        batch: Batch,
        validation_mode: bool = False,
    ) -> TrainingStepOutput:
        """Training / validation step."""
        step_losses, step_metrics, y_preds, step_weights = [], [], [], []

        x = self.preprocess_inputs(self.task.get_inputs(batch, data_indices=self.data_indices))
        x = self._expand_ens_dim(x)
        # The task may replace the input as the residual base (e.g. a DA forecaster's background).
        skip_input = self.task.build_skip_input(x, data_indices=self.data_indices)

        task_steps = self.task.steps("training" if not validation_mode else "validation")
        for step_index, task_step_kwargs in enumerate(task_steps):
            # get_targets returns (targets, target_template, target_forcings): the full target slice
            # used for the loss, what the model predicts at the target nodes, and the output-time
            # forcing variables that condition the decoder.
            raw_targets, target_template, target_forcings = self.task.get_targets(
                batch,
                data_indices=self.data_indices,
                **task_step_kwargs,
            )
            y = self.preprocess_targets(raw_targets)
            # the target forcings are consumed by the decoder, so they are model inputs and
            # must be preprocessed accordingly (e.g., with NaN masking) and tiled like x
            target_forcings = self._expand_ens_dim(self.preprocess_inputs(target_forcings))

            y_pred = self._forward_step(
                x,
                use_checkpoint=not validation_mode and self.task.step_uses_checkpoint(**task_step_kwargs),
                target_forcings=target_forcings,
                target_template=self._member_template(target_template),
                **task_step_kwargs,
                **({} if skip_input is None else {"skip_input": skip_input}),
            )

            weight = self.task.step_loss_weight(validation=validation_mode, **task_step_kwargs)
            if weight > 0:
                # The correctors run on the members held locally, before the loss gathers them.
                y_pred_loss = self._loss_prediction(y_pred, y)
                reference = self.loss_reference(
                    skip_input if skip_input is not None else x,
                    y_pred_loss,
                    # Step 0 with a skip_input is the all-zero DA cold start (no background yet).
                    cold_start=step_index == 0 and skip_input is not None,
                )
                loss_next, metrics_next, y_preds_next = checkpoint(
                    self.compute_loss_metrics,
                    y_pred_loss,
                    y,
                    **task_step_kwargs,
                    **({} if reference is None else {"reference": reference}),
                    validation_mode=validation_mode,
                    pred_layout=IndexSpace.MODEL_OUTPUT,
                    target_layout=IndexSpace.DATA_FULL,
                    use_reentrant=False,
                )
                if y_pred_loss is not y_pred:
                    y_preds_next = self._raw_predictions(y_pred, validation_mode)
            else:
                # A step without loss (e.g. a DA cycle): only its prediction is kept.
                loss_next, metrics_next = None, {}
                y_preds_next = self._raw_predictions(y_pred, validation_mode)

            # Advance input state for each dataset, except at the final step
            if step_index < len(task_steps) - 1:
                observed = (
                    {"observed": self.preprocess_observations(raw_targets)}
                    if self.task.advance_needs_observations(**task_step_kwargs)
                    else {}
                )
                x = self.task.advance_input(
                    x,
                    y_pred,
                    self.preprocess_inputs(raw_targets),
                    **task_step_kwargs,
                    data_indices=self.data_indices,
                    output_mask=self.output_mask,
                    # The LAM boundary refill indexes the local grid shard.
                    grid_shard_slice={name: self._grid_shard_slice(view) for name, view in x.items()},
                    **observed,
                )
                skip_input = self.task.build_skip_input(x, y_pred, data_indices=self.data_indices, **task_step_kwargs)

            step_losses.append(loss_next)
            step_metrics.append(metrics_next)
            y_preds.append(y_preds_next)
            step_weights.append(weight)

        return self._combine_loss_and_metrics(
            step_losses,
            step_metrics,
            y_preds,
            step_weights,
            validation_mode=validation_mode,
        )
