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
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from anemoi.models.data.time import format_offsets
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.utils.time_indices import normalize_time_indices

if TYPE_CHECKING:
    from anemoi.models.data import BaseTemplate, Batch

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

    Offsets may differ per dataset: ``_input_offsets`` and ``_output_offsets`` are the default
    offsets, which apply to every dataset without its own in ``_dataset_input_offsets`` /
    ``_dataset_output_offsets``. The offset getters take a ``dataset_name``. Without one they
    return the default offsets, which is only allowed while no dataset has its own.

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
        dataset_input_offsets: Mapping[str, list[datetime.timedelta]] | None = None,
        dataset_output_offsets: Mapping[str, list[datetime.timedelta]] | None = None,
    ) -> None:
        self._input_offsets = sorted(input_offsets)
        self._output_offsets = sorted(output_offsets)
        self._offsets = sorted(set(self._input_offsets + self._output_offsets))
        self._dataset_input_offsets = {name: sorted(o) for name, o in (dataset_input_offsets or {}).items()}
        self._dataset_output_offsets = {name: sorted(o) for name, o in (dataset_output_offsets or {}).items()}

    @property
    def has_dataset_offsets(self) -> bool:
        """Whether some dataset has offsets of its own, rather than the default ones."""
        return bool(self._dataset_input_offsets or self._dataset_output_offsets)

    def _check_dataset_name(self, dataset_name: str | None) -> None:
        """Raise when the offsets differ per dataset but no dataset is named."""
        if dataset_name is None and self.has_dataset_offsets:
            msg = (
                f"{self.__class__.__name__} has offsets per dataset "
                f"({sorted(set(self._dataset_input_offsets) | set(self._dataset_output_offsets))}); "
                "name the dataset to get its offsets."
            )
            raise ValueError(msg)

    def _base_input_offsets(self, dataset_name: str | None = None) -> list[datetime.timedelta]:
        """The input offsets of ``dataset_name`` (the default ones for ``None``), unchecked."""
        return self._dataset_input_offsets.get(dataset_name, self._input_offsets)

    def _base_output_offsets(self, dataset_name: str | None = None) -> list[datetime.timedelta]:
        """The output offsets of ``dataset_name`` at the first step (the default ones for ``None``), unchecked."""
        return self._dataset_output_offsets.get(dataset_name, self._output_offsets)

    def _base_offsets(self, dataset_name: str | None = None) -> list[datetime.timedelta]:
        """The union of the input and first-step output offsets of ``dataset_name``."""
        return sorted(set(self._base_input_offsets(dataset_name) + self._base_output_offsets(dataset_name)))

    def check_datasets(self, dataset_names: Iterable[str]) -> None:
        """Raise unless the task's offsets fit the datasets the dataloader reads.

        Every dataset with offsets of its own must be one of ``dataset_names``. Every dataset
        must end up with input offsets (its own or the default ones); one without output offsets
        is input-only (forcing). At least one dataset must be predicted.
        """
        dataset_names = list(dataset_names)
        unknown = sorted((set(self._dataset_input_offsets) | set(self._dataset_output_offsets)) - set(dataset_names))
        if unknown:
            msg = (
                f"The task has offsets for the datasets {unknown}, which the dataloader does not read "
                f"(it reads {sorted(dataset_names)})."
            )
            raise ValueError(msg)
        for name in dataset_names:
            if not self._base_input_offsets(name):
                msg = (
                    f"Dataset {name!r} has no input offsets: give it its own under "
                    "`input_offsets.datasets` or set `input_offsets.default`."
                )
                raise ValueError(msg)
        if not any(self._base_output_offsets(name) for name in dataset_names):
            msg = (
                f"No dataset the dataloader reads is predicted: none of {sorted(dataset_names)} has output "
                "offsets. Give some dataset its own under `output_offsets.datasets` or set "
                "`output_offsets.default`."
            )
            raise ValueError(msg)
        for name in dataset_names:
            if not self._base_output_offsets(name):
                LOGGER.info(
                    "Dataset %r has no output offsets: it is input-only (forcing), read anew at each rollout step.",
                    name,
                )

    def is_input_only(self, dataset_name: str) -> bool:
        """Whether ``dataset_name`` has inputs but no outputs: forcing, which the model does not predict."""
        return bool(self._base_input_offsets(dataset_name)) and not self._base_output_offsets(dataset_name)

    def steps(self, mode: str = "training") -> Iterable[dict]:  # noqa: ARG002
        """Get the steps for the task."""
        return ({},)  # default is a single step with no kwargs

    def get_num_input_timesteps(self, *, dataset_name: str | None = None) -> int:
        """Number of input time steps of ``dataset_name``."""
        self._check_dataset_name(dataset_name)
        return len(self._base_input_offsets(dataset_name))

    def get_num_output_timesteps(self, *, dataset_name: str | None = None) -> int:
        """Number of output time steps of ``dataset_name`` per step."""
        self._check_dataset_name(dataset_name)
        return len(self._base_output_offsets(dataset_name))

    @property
    def num_input_timesteps(self) -> int:
        """Number of input time steps (when every dataset has the same offsets)."""
        return self.get_num_input_timesteps()

    @property
    def num_output_timesteps(self) -> int:
        """Number of output time steps (when every dataset has the same offsets)."""
        return self.get_num_output_timesteps()

    @property
    def num_steps(self) -> int:
        """Number of training steps (rollout length)."""
        return len(self.steps("training"))

    def get_metric_name(self, **_step_kwargs) -> str:
        """Get the metric name for the current step (if any)."""
        return ""

    def get_input_offsets(self, *, dataset_name: str | None = None, **_kwargs) -> list[datetime.timedelta]:
        """Get the list of input time offsets of ``dataset_name``."""
        self._check_dataset_name(dataset_name)
        return self._base_input_offsets(dataset_name)

    def get_output_offsets(self, *, dataset_name: str | None = None, **_kwargs) -> list[datetime.timedelta]:
        """Return the output offsets of ``dataset_name`` for a given step.

        The default implementation returns the first-step output offsets.
        Subclasses may override this to shift outputs per rollout step.
        """
        self._check_dataset_name(dataset_name)
        return self._base_output_offsets(dataset_name)

    def get_target_offsets(self, *, dataset_name: str | None = None, **kwargs) -> list[datetime.timedelta]:
        """Return the offsets ``get_targets`` selects for ``dataset_name`` at a given step.

        The output offsets by default. Forecasters also select an input-only dataset's next
        inputs here, so that it advances to its true state.
        """
        return self.get_output_offsets(dataset_name=dataset_name, **kwargs)

    def get_offsets(self, mode: str | None = None, *, dataset_name: str | None = None) -> list[datetime.timedelta]:
        """Get the offsets of ``dataset_name`` the dataloader loads for a given mode (e.g. "training").

        By default, this is the union of the input and output offsets, but subclasses can override it
        to return different offsets per mode (e.g different rollout in training vs validation).
        """
        del mode
        self._check_dataset_name(dataset_name)
        return self._base_offsets(dataset_name)

    def _offsets_to_batch_indices(
        self,
        offsets: list[datetime.timedelta],
        *,
        dataset_name: str | None = None,
    ) -> list[int]:
        """Map a list of offsets to their positions in the offsets ``dataset_name`` loads."""
        full = self.get_offsets(dataset_name=dataset_name)
        return [full.index(o) for o in offsets]

    def _targets_loaded(self, offsets: list[datetime.timedelta], time_size: int, dataset_name: str) -> bool:
        """Whether the dataloader read ``offsets`` of ``dataset_name``, of which it read ``time_size`` steps."""
        full = self.get_offsets(dataset_name=dataset_name)
        return all(o in full for o in offsets) and max(full.index(o) for o in offsets) < time_size

    def get_batch_input_indices(self, *, dataset_name: str | None = None, **kwargs) -> list[int]:
        """Positions of the input offsets of ``dataset_name`` within the offsets it loads."""
        return self._offsets_to_batch_indices(
            self.get_input_offsets(dataset_name=dataset_name, **kwargs),
            dataset_name=dataset_name,
        )

    def get_batch_output_indices(self, *, dataset_name: str | None = None, **kwargs) -> list[int]:
        """Positions of the output offsets of ``dataset_name`` within the offsets it loads.

        Parameters are forwarded to ``get_output_offset`` so that
        subclasses can parametrise the output selection (e.g. per
        rollout step).
        """
        return self._offsets_to_batch_indices(
            self.get_output_offsets(dataset_name=dataset_name, **kwargs),
            dataset_name=dataset_name,
        )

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
        time_indices = {name: self.get_batch_input_indices(dataset_name=name) for name in batch.dataset_names}
        LOGGER.debug("Input time indices: %s", time_indices)

        var_indices = {dataset_name: data_indices[dataset_name].data.input.full for dataset_name in batch.dataset_names}
        new_batch = batch.select(
            time={name: normalize_time_indices(indices) for name, indices in time_indices.items()},
            variables=var_indices,
        )
        check_time_offsets(
            new_batch,
            {name: self.get_input_offsets(dataset_name=name) for name in batch.dataset_names},
            "input",
        )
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
        target_offsets = {}
        time_indices = {}
        for dataset_name, view in batch.items():
            offsets = self.get_target_offsets(dataset_name=dataset_name, **kwargs)
            if not offsets:
                continue
            if self.is_input_only(dataset_name) and not self._targets_loaded(offsets, view.time_size, dataset_name):
                # An input-only dataset's next inputs are read only for the steps after which the
                # input advances, so there are none at the last step.
                continue
            indices = self._offsets_to_batch_indices(offsets, dataset_name=dataset_name)
            if max(indices) >= view.time_size:
                msg = (
                    f"Batch for dataset '{dataset_name}' contains {view.time_size} time steps, "
                    f"but requires index {max(indices)} (indices {indices}). "
                    "The dataloader's time window does not match the task rollout."
                )
                raise ValueError(msg)
            target_offsets[dataset_name] = offsets
            time_indices[dataset_name] = indices

        targets = batch.with_sources({name: batch[name] for name in time_indices})
        targets = targets.select(time={name: normalize_time_indices(indices) for name, indices in time_indices.items()})
        check_time_offsets(targets, target_offsets, "target")
        target_tensors = self.measure_targets_from_step(targets, **kwargs)
        for dataset_name, selected_source in target_tensors.items():
            LOGGER.debug("Selected targets: x[%s] = %s", dataset_name, selected_source)

        var_indices = {
            dataset_name: data_indices[dataset_name].data.input.forcing for dataset_name in target_tensors.dataset_names
        }
        target_forcing = target_tensors.select(variables=var_indices)

        return target_tensors, self.get_target_template(target_tensors, data_indices), target_forcing

    def measure_targets_from_step(self, targets: "Batch", **_kwargs) -> "Batch":
        """Return ``targets`` with their times measured from the step's own reference time.

        Batches measure their times from the sample's reference time. Tasks whose steps move
        that reference (e.g. rollout) rebase the targets' times here.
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

        for dataset_name in md_dict["metadata_inference"]["dataset_names"]:
            md_dict["metadata_inference"][dataset_name]["timesteps"] = self._timesteps_metadata(dataset_name)

    def _timesteps_metadata(self, dataset_name: str) -> dict:
        """Return the ``timesteps`` entry of the inference metadata of ``dataset_name``."""
        input_relative_date_indices = self.get_batch_input_indices(dataset_name=dataset_name)
        output_relative_date_indices = self.get_batch_output_indices(dataset_name=dataset_name)
        relative_date_indices = sorted(input_relative_date_indices + output_relative_date_indices)
        return {
            "relative_date_indices_training": relative_date_indices,  # backwards compatibility with inference
            "input_relative_date_indices": input_relative_date_indices,  # backwards compatibility with inference
            "output_relative_date_indices": output_relative_date_indices,  # backwards compatibility with inference
            "timestep": self._get_timestep_for_metadata(dataset_name),  # backwards compatibility with inference
        }


def check_time_offsets(
    batch: "Batch",
    expected: Mapping[str, Iterable[datetime.timedelta]] | Iterable[datetime.timedelta],
    role: str,
) -> None:
    """Raise unless every dataset of ``batch`` that knows its times has them at the ``expected`` offsets.

    ``expected`` holds the offsets per dataset name, or one list for every dataset. The offsets a
    source carries come from the dates the reader loaded; the expected ones from the task. A
    mismatch means the dataloader's time window does not match the task.
    """
    if not isinstance(expected, Mapping):
        expected = dict.fromkeys(batch.dataset_names, tuple(expected))
    for name, source in batch.items():
        dataset_expected = tuple(expected[name])
        if source.time is not None and source.time.offsets != dataset_expected:
            msg = (
                f"Dataset {name!r}: the {role} steps were read at the time offsets "
                f"{format_offsets(source.time.offsets)}, but the task takes its {role}s at "
                f"{format_offsets(dataset_expected)}."
            )
            raise ValueError(msg)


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
