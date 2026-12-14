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

from anemoi.models.distributed.graph import gather_tensor
from anemoi.training.diagnostics.callbacks.plot_adapter import EnsemblePlotAdapterWrapper
from anemoi.training.tasks.base import INIT_TIME_KEY
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.train.step_output import TrainingStepOutput
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from torch.distributed.distributed_c10d import ProcessGroup
    from torch_geometric.data import HeteroData

    from anemoi.training.train.training_task.base import BaseTask

LOGGER = logging.getLogger(__name__)


class EnsembleTraining(BaseTrainingModule):
    """Graph neural network forecaster for ensembles for PyTorch Lightning."""

    def __init__(
        self,
        *,
        config: DictConfig,
        task: BaseTask,
        graph_data: HeteroData,
        statistics: dict,
        statistics_tendencies: dict,
        data_indices: dict,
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
        metadata : dict
            Provenance information
        """
        super().__init__(
            config=config,
            task=task,
            graph_data=graph_data,
            statistics=statistics,
            statistics_tendencies=statistics_tendencies,
            data_indices=data_indices,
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

    def _expand_ens_dim(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Expand the ensemble dimension in the input batch by stacking the data nens_per_device times."""
        x = {}
        for dataset_name, dataset_batch in batch.items():
            x[dataset_name] = dataset_batch.tile(1, 1, self.nens_per_device, 1, 1)
            LOGGER.debug("SHAPE: x[%s].shape = %s", dataset_name, list(x[dataset_name].shape))

        return x

    def compute_dataset_loss_metrics(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        dataset_name: str,
        rollout_step: int | None = None,
        validation_mode: bool = False,
        pred_layout: IndexSpace | str | None = None,
        target_layout: IndexSpace | str | None = None,
        **_kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor], torch.Tensor]:

        y_pred_ens = gather_tensor(
            y_pred.clone(),  # for bwd because we checkpoint this region
            dim=TensorDim.ENSEMBLE_DIM,
            sizes=[y_pred.size(TensorDim.ENSEMBLE_DIM)] * self.ens_comm_subgroup_size,
            mgroup=self.ens_comm_subgroup,
        )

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
            torch._dynamo.mark_dynamic(y_pred_ens_full, -1)

        loss = self._compute_loss(
            y_pred_ens_full,
            y_full,
            grid_shard_slice=grid_shard_slice,
            dataset_name=dataset_name,
            pred_layout=pred_layout,
            target_layout=target_layout,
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
            )

        return loss, metrics_next, y_pred_ens

    def forward(self, x: dict[str, torch.Tensor], rollout_step: int | None = None, **kwargs) -> dict[str, torch.Tensor]:
        """Forward method.

        This method calls the model's forward method with the appropriate
        communication group and sharding information.
        """
        if rollout_step is not None:
            kwargs["fcstep"] = rollout_step
        else:
            kwargs["fcstep"] = 0  # TODO(Mario,Simon): set the conditioning on the step optional

        return self.model(
            x,
            model_comm_group=self.model_comm_group,
            grid_shard_sizes=self.grid_shard_sizes,
            **kwargs,
        )

    def _step(
        self,
        batch: dict[str, torch.Tensor],
        validation_mode: bool = False,
    ) -> TrainingStepOutput:
        """Training / validation step.

        The task's steps carry three flags (see ``BaseForecaster.steps``): ``grad`` runs the step
        with gradients, ``loss`` computes the loss and metrics at the step, ``window_start``
        detaches the input state. The loss is the mean over the loss steps. Without push-forward
        every step has ``grad`` and ``loss``, which is the full-backprop rollout.

        Push-forward windows are graph-disjoint. Each window but the last is backpropagated as
        soon as its loss is known (``torch.autograd.grad``, so its graph is freed and DDP does not
        sync), and its parameter gradient is added to a buffer G. The returned loss carries the
        last window's graph plus a term with value 0 and gradient G, so Lightning's single
        backward gives the gradient of the mean over all windows and DDP all-reduces once.
        """
        init_time = batch.pop(INIT_TIME_KEY, None)
        mode = "validation" if validation_mode else "training"
        loss = torch.zeros(1, dtype=next(iter(batch.values())).dtype, device=self.device, requires_grad=False)
        metrics = {}
        y_preds = []

        x = self.task.get_inputs(batch, data_indices=self.data_indices, mode=mode)
        x = self._expand_ens_dim(x)

        task_steps = self.task.steps(mode)
        loss_steps = [i for i, step in enumerate(task_steps) if step.get("loss", True)]
        per_window_backward = torch.is_grad_enabled() and any(step.get("window_start") for step in task_steps)
        params = [p for p in self.parameters() if p.requires_grad] if per_window_backward else []
        grad_buffer = None

        for i, task_step_kwargs in enumerate(task_steps):
            task_step_kwargs = dict(task_step_kwargs)
            grad = task_step_kwargs.pop("grad", True)
            compute_loss = task_step_kwargs.pop("loss", True)
            if task_step_kwargs.pop("window_start", False):
                x = {dataset_name: x_ds.detach() for dataset_name, x_ds in x.items()}

            with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
                y_pred = self(x, **task_step_kwargs)

                if compute_loss:
                    y = self.task.get_targets(batch, mode=mode, **task_step_kwargs)

                    loss_next, metrics_next, y_preds_next = checkpoint(
                        self.compute_loss_metrics,
                        y_pred,
                        y,
                        **task_step_kwargs,
                        validation_mode=validation_mode,
                        pred_layout=IndexSpace.MODEL_OUTPUT,
                        target_layout=IndexSpace.DATA_FULL,
                        use_reentrant=False,
                    )

                # Advance input state for each dataset if another step follows
                if i < len(task_steps) - 1:
                    x = self.task.advance_input(
                        x,
                        y_pred,
                        batch,
                        **task_step_kwargs,
                        data_indices=self.data_indices,
                        output_mask=self.output_mask,
                        grid_shard_slice=self.grid_shard_slice,
                        mode=mode,
                        init_time=init_time,
                    )

            if not compute_loss:
                continue

            if per_window_backward and i != loss_steps[-1]:
                grad_buffer = self._accumulate_window_gradient(loss_next / len(loss_steps), params, grad_buffer)
                loss_next = loss_next.detach()

            if validation_mode and len(loss_steps) < len(task_steps):
                # Sparse validation leads: keep the loss of every lead, not only the last one. Not "{k}/{lead}":
                # the MLflow file store writes "{k}" as a file, so "{k}/{lead}" cannot be created under it.
                lead = task_step_kwargs["rollout_step"] + 1
                metrics_next.update({f"{k}_lead/{lead}": v for k, v in metrics_next.items() if k.endswith("_loss")})

            loss = loss + loss_next
            metrics.update(metrics_next)
            y_preds.append(y_preds_next)

        loss *= 1.0 / len(loss_steps)
        if grad_buffer is not None:
            loss = loss + self._gradient_surrogate(params, grad_buffer)
        return TrainingStepOutput(loss=loss, metrics=metrics, predictions=y_preds)

    @staticmethod
    def _accumulate_window_gradient(
        window_loss: torch.Tensor,
        params: list[torch.nn.Parameter],
        grad_buffer: list[torch.Tensor] | None,
    ) -> list[torch.Tensor]:
        """Add the parameter gradient of ``window_loss`` to ``grad_buffer`` and free the window's graph.

        ``torch.autograd.grad`` does not run the parameters' gradient accumulators, so the DDP
        reducer hooks do not fire and ``p.grad`` is untouched.
        """
        grads = torch.autograd.grad(window_loss, params, allow_unused=True)
        if grad_buffer is None:
            grad_buffer = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        for buffer, g in zip(grad_buffer, grads):
            if g is not None:
                buffer.add_(g)
        return grad_buffer

    @staticmethod
    def _gradient_surrogate(params: list[torch.nn.Parameter], grad_buffer: list[torch.Tensor]) -> torch.Tensor:
        """Return a term with value 0 and gradient ``grad_buffer`` with respect to ``params``."""
        surrogate = sum((p * g).sum() for p, g in zip(params, grad_buffer))
        return surrogate - surrogate.detach()
