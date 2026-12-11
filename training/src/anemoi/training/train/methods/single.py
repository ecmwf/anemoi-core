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

from anemoi.models.layers.utils import maybe_checkpoint
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.utils.index_space import IndexSpace

if TYPE_CHECKING:
    from anemoi.models.data import Batch
    from anemoi.training.train.step_output import TrainingStepOutput

LOGGER = logging.getLogger(__name__)


class SingleTraining(BaseTrainingModule):
    """Base class for deterministic prediction tasks."""

    def _step(
        self,
        batch: Batch,
        validation_mode: bool = False,
    ) -> TrainingStepOutput:
        """Training / validation step."""
        step_losses, step_metrics, y_preds = [], [], []

        x = self.task.get_inputs(batch, data_indices=self.data_indices)
        x = self.preprocess_inputs(x)

        task_steps = self.task.steps("training" if not validation_mode else "validation")
        for step_index, task_kwargs in enumerate(task_steps):
            # the full target slice used for the loss, what the model predicts at the target nodes, and the
            # output-time forcing variables that condition the decoder.
            raw_targets, target_template, target_forcings = self.task.get_targets(
                batch,
                data_indices=self.data_indices,
                **task_kwargs,
            )
            y = self.preprocess_targets(raw_targets)

            # the target forcings are consumed by the decoder, so they are model *inputs* and go through
            # the input processors (so NaNs get imputed, etc.)
            target_forcings = self.preprocess_inputs(target_forcings)

            y_pred = self(x, target_forcings=target_forcings, target_template=target_template)

            loss_next, metrics_next, y_preds_next = maybe_checkpoint(
                self.compute_loss_metrics,
                self.loss_gradient_checkpointing,
                y_pred,
                y,
                **task_kwargs,
                validation_mode=validation_mode,
                pred_layout=IndexSpace.MODEL_OUTPUT,
                target_layout=IndexSpace.DATA_FULL,
            )

            # advance input state for each dataset, except on the final step
            if step_index < len(task_steps) - 1:
                advance_values = raw_targets
                if getattr(self.task, "dataset_time_maps", None):
                    advance_values = self.task.get_input_times(batch, rollout_step=step_index + 1)
                x = self.task.advance_input(
                    x,
                    y_preds_next,
                    self.preprocess_inputs(advance_values),
                    **task_kwargs,
                    data_indices=self.data_indices,
                    output_mask=self.output_mask,
                    # The LAM boundary refill indexes the local grid shard.
                    grid_shard_slice={name: self._grid_shard_slice(view) for name, view in x.items()},
                )

            step_losses.append(loss_next)
            step_metrics.append(metrics_next)
            y_preds.append(y_preds_next)

        return self._combine_loss_and_metrics(step_losses, step_metrics, y_preds)
