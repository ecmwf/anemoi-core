# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import logging
from abc import ABC
from collections.abc import Iterable
from typing import TYPE_CHECKING

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.utils.time_indices import normalize_time_indices

if TYPE_CHECKING:
    from anemoi.models.data import BaseTemplate
    from anemoi.models.data import Batch

LOGGER = logging.getLogger(__name__)


class BaseTask(ABC):
    """Base class for all tasks.

    Tasks define the temporal structure of a training sample by specifying
    input and output time offsets as ``timedelta`` objects. The base class
    provides:

    * An ``_offsets`` property that is the union of input and output offsets,
      used by the datamodule to determine which time steps to load.
    * ``get_inputs`` / ``get_targets`` to split a loaded batch into model
      inputs and targets based on position within ``_offsets``.

    Attributes
    ----------
    name : str
        Name of the task.
    num_inputs : int
        Number of input time steps for the task.
    num_outputs : int
        Number of output time steps for the task.

    """

    name: str

    def __init__(
        self,
        input_offsets: list[datetime.timedelta],
        output_offsets: list[datetime.timedelta],
    ) -> None:
        self._input_offsets = sorted(input_offsets)
        self._output_offsets = sorted(output_offsets)
        self._offsets = sorted(set(self._input_offsets + self._output_offsets))

    def steps(self, mode: str = "training") -> Iterable[dict]:  # noqa: ARG002
        """Get the steps for the task."""
        return ({},)  # default is a single step with no kwargs

    @property
    def num_input_timesteps(self) -> int:
        """Number of input time steps."""
        return len(self._input_offsets)

    @property
    def num_output_timesteps(self) -> int:
        """Number of output time steps."""
        return len(self._output_offsets)

    @property
    def num_steps(self) -> int:
        """Number of training steps (rollout length)."""
        return len(self.steps("training"))

    def get_metric_name(self, **_step_kwargs) -> str:
        """Get the metric name for the current step (if any)."""
        return ""

    # Per-step training policy. The training methods consult these for every step dict returned
    # by ``steps``; the defaults give every step the same weight, no checkpointing and no residual
    # override, so a task only overrides what it changes (see ``DAForecaster``).

    #: Whether ``build_skip_input`` can return a residual base, which the model must then honour.
    requires_skip_input: bool = False

    def step_loss_weight(self, validation: bool = False, **_step_kwargs) -> float:  # noqa: ARG002
        """Weight of a step's loss in the total loss. A step weighted 0 computes no loss nor metrics.

        ``validation`` is set for the steps of a validation batch.
        """
        return 1.0

    #: Whether the validation loss is the loss of the one scored validation step (see
    #: ``validation_last_step_only``), instead of the average over the training rollout.
    validation_loss_is_last_step: bool = False

    def step_uses_checkpoint(self, **_step_kwargs) -> bool:
        """Whether a training step's model call is activation-checkpointed (recomputed in backward)."""
        return False

    def advance_needs_observations(self, **_step_kwargs) -> bool:
        """Whether ``advance_input`` needs the step's observations with their missing values (``observed=``)."""
        return False

    @property
    def num_loss_steps(self) -> int:
        """Denominator of the step-averaged training loss."""
        return self.num_steps

    def get_metric_step(self, rollout_step: int | None = None, **_step_kwargs) -> int | str | None:
        """Step label of the validation metrics: an int ``i`` is reported as ``/{i + 1}``, a str as is."""
        return rollout_step

    def build_skip_input(
        self,
        x: "Batch",
        y_pred: "Batch | None" = None,
        data_indices: dict[str, IndexCollection] | None = None,
        **_step_kwargs,
    ) -> "Batch | None":
        """Residual base for the next model call, in place of its input; ``None`` keeps the input.

        Called once before the first step with ``y_pred=None``, then after each input advance with
        the step's raw prediction and step kwargs.
        """
        del x, y_pred, data_indices
        return None

    def get_input_offsets(self, **_kwargs) -> list[datetime.timedelta]:
        """Get the list of input time offsets."""
        return self._input_offsets

    def get_output_offsets(self, **_kwargs) -> list[datetime.timedelta]:
        """Return the output offsets for a given step.

        The default implementation returns ``self._output_offsets``.
        Subclasses may override this to shift outputs per rollout step.
        """
        return self._output_offsets

    def get_offsets(self, **_kwargs) -> list[datetime.timedelta]:
        """Get the list of offsets for a given mode (e.g. "training", "validation", "test").

        By default, this returns ``self._offsets``, but can be overridden by subclasses to return
        different offsets per mode for example (e.g different rollout in training vs validation).
        """
        return self._offsets

    def _offsets_to_batch_indices(self, offsets: list[datetime.timedelta], **kwargs) -> list[int]:
        """Map a list of offsets to their positions in ``self._offsets``."""
        full = self.get_offsets(**kwargs)
        return [full.index(o) for o in offsets]

    def get_batch_input_indices(self, **kwargs) -> list[int]:
        """Positions of the input offsets within the full batch ``_offsets``."""
        return self._offsets_to_batch_indices(self.get_input_offsets(**kwargs))

    def get_batch_output_indices(self, **kwargs) -> list[int]:
        """Positions of the output offsets within the full batch ``_offsets``.

        Parameters are forwarded to ``get_output_offset`` so that
        subclasses can parametrise the output selection (e.g. per
        rollout step).
        """
        return self._offsets_to_batch_indices(self.get_output_offsets(**kwargs))

    def get_inputs(
        self,
        batch: "Batch",
        data_indices: dict[str, IndexCollection],
        **_kwargs,
    ) -> "Batch":
        """Extract model inputs from a Batch, preserving coords and metadata.

        Parameters
        ----------
        batch : Batch
            Full batch object (data, coords, metadata) keyed by dataset name.
        data_indices : dict[str, IndexCollection]
            Data indices per dataset.

        Returns
        -------
        Batch
            New Batch with input tensors per dataset (shape ``(bs, num_inputs, grid, nvar)``),
            sharing coords and metadata by reference.
        """
        time_indices = self.get_batch_input_indices()
        LOGGER.debug("Input time indices before normalization: %s -- type %s", time_indices, type(time_indices))
        time_indices = normalize_time_indices(time_indices)
        LOGGER.debug("Normalized time indices: %s -- type %s", time_indices, type(time_indices))

        var_indices = {dataset_name: data_indices[dataset_name].data.input.full for dataset_name in batch.dataset_names}
        new_batch = batch.select(time=time_indices, variables=var_indices)
        for dataset_name, selected_source in new_batch.items():
            LOGGER.debug("Selected inputs: x[%s] = %s", dataset_name, selected_source)
        return new_batch

    def get_targets(
        self,
        batch: "Batch",
        data_indices: dict[str, IndexCollection],
        **kwargs,
    ) -> tuple["Batch", dict[str, "BaseTemplate"], "Batch"]:
        """Extract model targets from a Batch, preserving coords and metadata.

        Parameters
        ----------
        batch : Batch
            Full batch object (data, coords, metadata) keyed by dataset name.
        data_indices : dict[str, IndexCollection]
            Data indices per dataset.
        **kwargs
            Forwarded to ``get_batch_output_indices`` (e.g. ``rollout_step``).

        Returns
        -------
        tuple[Batch, dict[str, BaseTemplate], Batch]: (target, target_template, target_forcing)
            target holds the target tensors per dataset, shape (bs, num_outputs, ensemble, grid, full_nvar)).
            target_template describes what the model predicts at the target nodes: the model's output
            variables, in the model's output order, with their statistics, and no data.
            target_forcing contains the output-time forcing variables used to
            condition the decoder, preserving coordinates, timedeltas,
            metadata and layouts.
        """
        time_indices = self.get_batch_output_indices(**kwargs)
        for dataset_name, view in batch.items():
            if time_indices and max(time_indices) >= view.time_size:
                msg = (
                    f"Batch for dataset '{dataset_name}' contains {view.time_size} time steps, "
                    f"but requires index {max(time_indices)} (indices {time_indices}). "
                    "The dataloader's time window does not match the task rollout."
                )
                raise ValueError(msg)

        time_indices = normalize_time_indices(time_indices)

        target_tensors = self.measure_targets_from_step(batch.select(time=time_indices), **kwargs)
        for dataset_name, selected_source in target_tensors.items():
            LOGGER.debug("Selected targets: x[%s] = %s", dataset_name, selected_source)

        # The decoder is conditioned on the forcings and the decoder forcings at the output times.
        var_indices = {
            dataset_name: data_indices[dataset_name].data.input.target_forcing for dataset_name in batch.dataset_names
        }
        target_forcing = target_tensors.select(variables=var_indices)

        return target_tensors, self.get_target_template(target_tensors, data_indices), target_forcing

    def measure_targets_from_step(self, targets: "Batch", **_kwargs) -> "Batch":
        """Return ``targets`` with their point times measured from the step's own reference time.

        Batches measure point times from the sample's reference time. Tasks whose steps move
        that reference (e.g. rollout) shift the targets' times here.
        """
        return targets

    @staticmethod
    def get_target_template(
        targets: "Batch",
        data_indices: dict[str, IndexCollection],
    ) -> dict[str, "BaseTemplate"]:
        """Return what the model predicts at the nodes of ``targets``, one template per dataset.

        The targets carry every variable of a dataset; each template keeps the model's output
        variables, in the model's output order, together with their statistics.
        """
        templates = {}
        for dataset_name, source in targets.items():
            output_names = data_indices[dataset_name].model.output.ordered_names
            positions = [source.name_to_index[name] for name in output_names]
            templates[dataset_name] = source.template().select_variables(positions)
        return templates

    def log_extra(self, *_args, **_kwargs) -> None:  # noqa: B027
        """Hook to log any task-specific information."""

    def log_training_state(self) -> None:  # noqa: B027
        """Log the effective task state at the start of training."""

    def training_runtime_state_dict(self) -> dict:
        """Return training runtime state to be persisted in the training checkpoint.

        Override in subclasses to include any mutable state that accumulates
        during training and must survive a job resume (e.g. curriculum counters).
        This state is stored at the training checkpoint level, not in the model
        state_dict, so that it is invisible to inference code.
        """
        return {}

    def load_training_runtime_state_dict(self, state: dict) -> None:  # noqa: B027
        """Restore training runtime state from a training checkpoint."""

    def on_train_epoch_end(self, current_epoch: int) -> None:  # noqa: B027
        """Hook to update task state at the end of each training epoch (e.g. for curriculum learning)."""

    def fill_metadata(self, md_dict: dict) -> None:
        """Fill the metadata dictionary with task-specific information."""
        md_dict["metadata_inference"]["task"] = self.name

        input_relative_date_indices = self.get_batch_input_indices()
        output_relative_date_indices = self.get_batch_output_indices()
        timestep = self._get_timestep_for_metadata()
        relative_date_indices = sorted(input_relative_date_indices + output_relative_date_indices)
        timesteps = {
            "relative_date_indices_training": relative_date_indices,  # backwards compatibility with inference
            "input_relative_date_indices": input_relative_date_indices,  # backwards compatibility with inference
            "output_relative_date_indices": output_relative_date_indices,  # backwards compatibility with inference
            "timestep": timestep,  # backwards compatibility with inference
        }

        dataset_names = md_dict["metadata_inference"]["dataset_names"]
        for dataset_name in dataset_names:
            md_dict["metadata_inference"][dataset_name]["timesteps"] = timesteps


class BaseSingleStepTask(BaseTask):
    """Base class for single-step tasks."""

    def advance_input(self, batch: "Batch", *_args, **_kwargs) -> "Batch":
        """Advance the input state for each dataset based on the task's requirements.

        This method can be overridden by specific tasks to implement custom logic for advancing the input state.

        Parameters
        ----------
        batch : Batch
            The input state for each dataset.
        *_args
            Additional positional arguments, which are ignored by the default implementation.
        **_kwargs
            Additional keyword arguments, which are ignored by the default implementation.

        Returns
        -------
        Batch
            The advanced input state for each dataset (default: passthrough).
        """
        return batch
