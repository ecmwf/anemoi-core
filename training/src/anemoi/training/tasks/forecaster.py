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
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from anemoi.models.data.time import format_offsets
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.diagnostics.callbacks.plot_adapter import ForecasterPlotAdapter
from anemoi.training.tasks.base import BaseTask
from anemoi.utils.dates import frequency_to_string, frequency_to_timedelta

LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from anemoi.models.data.batch import Batch
    from anemoi.models.data.sources import Source, TabularSource


class RolloutConfig:
    """Rollout configuration for autoregressive training."""

    def __init__(self, start: int = 1, epoch_increment: int = 0, maximum: int = 1) -> None:
        """Initialize rollout configuration."""
        self.start = start
        self.epoch_increment = epoch_increment
        self.maximum = maximum
        self.step = self.start
        # Remember which epoch last increased the rollout so that running the
        # hook again for the same epoch does not increase it twice.
        self._last_increased_epoch: int = -1

    def should_increase(self, current_epoch: int) -> bool:
        """Check if rollout should be increased at the end of the current epoch."""
        return (
            self.epoch_increment > 0
            and (current_epoch + 1) % self.epoch_increment == 0
            and self.step < self.maximum
            and current_epoch != self._last_increased_epoch
        )

    def increase(self, current_epoch: int) -> None:
        """Increase the rollout window by one step."""
        if self.step < self.maximum:
            self.step += 1
            self._last_increased_epoch = current_epoch
            LOGGER.info("Rollout window length has been increased to %d.", self.step)

    def state_dict(self) -> dict:
        """Return serialisable state."""
        return {"step": self.step, "last_increased_epoch": self._last_increased_epoch}

    def load_state_dict(self, state: dict) -> None:
        """Restore state from a dict produced by :meth:`state_dict`."""
        self.step = state["step"]
        self._last_increased_epoch = state["last_increased_epoch"]


class BaseForecaster(BaseTask):
    """Abstract forecasting task implementation.

    For rollout training, training offsets extend up to the current
    ``rollout.step`` so the dataloader only loads the required time
    steps. ``rollout.step`` grows via ``on_train_epoch_end``.
    """

    name: str

    def __init__(
        self,
        input_offsets: list[datetime.timedelta],
        output_offsets: list[datetime.timedelta],
        rollout_shift: datetime.timedelta,
        rollout: dict | None = None,
        validation_rollout: int | None = None,
        dataset_input_offsets: dict[str, list[datetime.timedelta]] | None = None,
        dataset_output_offsets: dict[str, list[datetime.timedelta]] | None = None,
        **kwargs,
    ) -> None:

        if len(kwargs) > 0:
            LOGGER.warning(
                "The following extra parameters were provided to %s but will be ignored: %s",
                self.__class__.__name__,
                kwargs,
            )

        super().__init__(
            input_offsets=input_offsets,
            output_offsets=output_offsets,
            dataset_input_offsets=dataset_input_offsets,
            dataset_output_offsets=dataset_output_offsets,
        )

        self._rollout_shift = rollout_shift
        self.rollout = RolloutConfig(**(rollout or {}))
        self.validation_rollout = validation_rollout
        # The advance map of the datasets with the default offsets, and of each dataset with its own.
        self._advance_map = self._compute_advance_map()
        self._dataset_advance_maps = {
            name: self._compute_advance_map(dataset_name=name)
            for name in sorted(set(self._dataset_input_offsets) | set(self._dataset_output_offsets))
        }
        self._plot_adapter = ForecasterPlotAdapter(self)

    def steps(self, mode: str = "training") -> tuple[dict[str, int], ...]:
        """Return the current steps configuration based on the rollout step."""
        max_rollout = self.rollout.step
        if mode == "validation" and self.validation_rollout is not None:
            max_rollout = max(max_rollout, self.validation_rollout)
        return tuple({"rollout_step": i} for i in range(max_rollout))

    def get_metric_name(self, rollout_step: int = 0, **_kwargs) -> str:
        """Get the metric name for the current step."""
        return f"_rstep{rollout_step}"

    def _compute_rollout_offsets(
        self,
        rollout_step: int,
        dataset_name: str | None = None,
    ) -> list[datetime.timedelta]:
        """Compute the offsets ``dataset_name`` needs for ``rollout_step`` rollout steps.

        A predicted dataset needs its outputs at every step. An input-only dataset needs its
        next inputs only for the steps after which the input advances, i.e. all but the last.
        """
        all_offsets = set(self._base_input_offsets(dataset_name))
        num_steps = rollout_step if self._base_output_offsets(dataset_name) else rollout_step - 1
        target_offsets = self._base_target_offsets(dataset_name)
        for step in range(num_steps):
            shift = self._rollout_shift * step
            for o in target_offsets:
                all_offsets.add(o + shift)
        return sorted(all_offsets)

    def _base_target_offsets(self, dataset_name: str | None = None) -> list[datetime.timedelta]:
        """The offsets ``get_targets`` selects for ``dataset_name`` at the first step, unchecked.

        A predicted dataset's targets are its outputs. An input-only (forcing) dataset has no
        outputs; its targets are the inputs of the next step that it does not hold yet, read
        from the data so that the dataset advances to its true state.
        """
        outputs = self._base_output_offsets(dataset_name)
        if outputs:
            return outputs
        return forcing_offsets(self._base_input_offsets(dataset_name), self._rollout_shift)

    def get_offsets(self, mode: str | None = None, *, dataset_name: str | None = None) -> list[datetime.timedelta]:
        if mode in ("training", "validation"):
            rollout_step = len(self.steps(mode))
        else:
            LOGGER.debug(
                "Unknown mode '%s' for %s.get_offsets(); using offsets for the longest configured rollout.",
                mode,
                self.__class__.__name__,
            )
            rollout_step = max(self.rollout.maximum, self.validation_rollout or 0)

        self._check_dataset_name(dataset_name)
        return self._compute_rollout_offsets(rollout_step, dataset_name=dataset_name)

    def get_output_offsets(
        self,
        rollout_step: int = 0,
        *,
        dataset_name: str | None = None,
        **_kwargs,
    ) -> list[datetime.timedelta]:
        """Return the output offsets of ``dataset_name`` shifted by ``rollout_step``."""
        self._check_dataset_name(dataset_name)
        shift = self._rollout_shift * rollout_step
        return sorted(o + shift for o in self._base_output_offsets(dataset_name))

    def get_target_offsets(
        self,
        rollout_step: int = 0,
        *,
        dataset_name: str | None = None,
        **_kwargs,
    ) -> list[datetime.timedelta]:
        """Return the offsets ``get_targets`` selects for ``dataset_name`` at ``rollout_step``.

        The output offsets of a predicted dataset; the next inputs of an input-only dataset
        (see :meth:`_base_target_offsets`).
        """
        self._check_dataset_name(dataset_name)
        shift = self._rollout_shift * rollout_step
        return sorted(o + shift for o in self._base_target_offsets(dataset_name))

    def measure_targets_from_step(self, targets: "Batch", rollout_step: int = 0, **_kwargs) -> "Batch":
        """Measure the targets' times from the forecast time of ``rollout_step``.

        Each rollout step moves the forecast time on by one rollout shift, so the targets' time
        offsets and point timedeltas drop by it and their reference dates advance by it.
        """
        return targets.rebase_time(self._rollout_shift * rollout_step)

    def _advance_gridded_input(
        self,
        x: torch.Tensor,
        y_pred: torch.Tensor | None,
        output_values: torch.Tensor,
        data_indices: IndexCollection | None = None,
        output_mask: object | None = None,
        grid_shard_slice: slice | None = None,
        advance_map: dict[str, list[tuple[int, int]]] | None = None,
    ) -> torch.Tensor:
        """Advance a gridded dataset's input state for the next rollout step.

        Input windows that remain inputs move to their new position (see ``_compute_advance_map``).
        Each new input window is the output window at the same time: the predicted prognostics,
        the true state outside the output mask, and the output-time forcings. A dataset without
        a prediction (it has no decoder) takes its true state there, forcings included.
        Supports model outputs shaped like ``(B, T, E, G, V)``.
        """
        advance_map = self._advance_map if advance_map is None else advance_map
        # Return a fresh tensor: gradient computations need the version of x at each rollout step
        previous = x
        x = x.clone()

        # Shift part of input to be reused.
        for old_idx, new_idx in advance_map["inin"]:
            x[:, new_idx] = previous[:, old_idx]

        for out_idx, new_idx in advance_map["outin"]:
            if y_pred is None:
                # No prediction (the dataset has no decoder): its next input is its true state,
                # forcings included.
                x[:, new_idx] = output_values[:, out_idx, ..., data_indices.data.input.full]
                continue

            # Get prognostic variables
            x[:, new_idx, ..., data_indices.model.input.prognostic] = y_pred[
                :,
                out_idx,
                ...,
                data_indices.model.output.prognostic,
            ]

            true_state = output_values[:, out_idx]

            if output_mask is not None and true_state.shape[1] == 1 and x[:, new_idx].shape[1] != 1:
                true_state = true_state.expand(-1, x[:, new_idx].shape[1], -1, -1)

            x[:, new_idx] = output_mask.rollout_boundary(
                x[:, new_idx],
                true_state,
                data_indices,
                grid_shard_slice=grid_shard_slice,
            )

            # get new "constants" needed for time-varying fields
            x[:, new_idx, ..., data_indices.model.input.forcing] = output_values[
                :,
                out_idx,
                ...,
                data_indices.data.input.forcing,
            ]
        return x

    def _compute_advance_map(self, dataset_name: str | None = None) -> dict[str, list[tuple[int, int]]]:
        """Map each input window of ``dataset_name`` at the next rollout step to where it comes from.

        Returns ``{"inin": [(old_input_index, new_input_index), ...], "outin": [(output_index,
        new_input_index), ...]}``: after a step the input window at ``input_offsets[new]`` is
        either a current input window (shifted by ``rollout_shift``) or an output window.
        """
        input_offsets = self._base_input_offsets(dataset_name)
        out_to_idx = {o: j for j, o in enumerate(self._base_target_offsets(dataset_name))}
        in_to_idx = {i: j for j, i in enumerate(input_offsets)}
        advance_map = {"inin": [], "outin": []}
        for new_idx, in_offset in enumerate(input_offsets):
            shifted_in = in_offset + self._rollout_shift
            if shifted_in in out_to_idx:
                advance_map["outin"].append((out_to_idx[shifted_in], new_idx))
            elif shifted_in in in_to_idx:
                advance_map["inin"].append((in_to_idx[shifted_in], new_idx))
            else:
                dataset = "" if dataset_name is None else f"Dataset {dataset_name!r}: "
                msg = (
                    f"{dataset}Cannot advance the input window at offset {in_offset} by the rollout shift "
                    f"{self._rollout_shift}: {shifted_in} is neither an input nor an output offset."
                )
                raise ValueError(msg)
        return advance_map

    def get_advance_map(self, *, dataset_name: str | None = None) -> dict[str, list[tuple[int, int]]]:
        """Return the advance map of ``dataset_name`` (see :meth:`_compute_advance_map`)."""
        self._check_dataset_name(dataset_name)
        return self._dataset_advance_maps.get(dataset_name, self._advance_map)

    def advance_input(
        self,
        x: "Batch",
        y_pred: "Batch",
        output_values: "Batch",
        rollout_step: int = 0,
        data_indices: dict[str, IndexCollection] | None = None,
        output_mask: dict[str, object] | None = None,
        grid_shard_slice: dict[str, slice | None] | None = None,
    ) -> "Batch":
        """Advance the input state for the next rollout step, preserving coords and metadata.

        A dataset without a prediction (``None``: it has no decoder) takes its true state at the
        next input times. Tabular (observation) datasets advance their time windows the same way
        (see ``_advance_tabular_input``).
        """
        del rollout_step
        missing = sorted(set(x.dataset_names) - set(output_values.dataset_names))
        if missing:
            msg = (
                f"Cannot advance the inputs of {missing}: the targets hold no true state for them at this "
                "rollout step. An input-only dataset's next inputs are read for every step but the last; "
                "the dataloader's time window must cover the task's rollout."
            )
            raise ValueError(msg)
        return x.with_sources(
            {
                dataset_name: self._advance_source(
                    view,
                    y_pred.get(dataset_name),
                    output_values[dataset_name],
                    data_indices=data_indices[dataset_name],
                    output_mask=None if output_mask is None else output_mask[dataset_name],
                    grid_shard_slice=None if grid_shard_slice is None else grid_shard_slice.get(dataset_name),
                )
                for dataset_name, view in x.items()
            },
        )

    def _advance_source(
        self,
        x: "Source",
        prediction: "Source | None",
        truth: "Source",
        data_indices: IndexCollection,
        output_mask: object | None = None,
        grid_shard_slice: slice | None = None,
    ) -> "Source":
        """Advance one dataset's input for the next rollout step.

        Parameters
        ----------
        x : Source
            Current input, in the model input variables.
        prediction : Source | None
            Predicted output, in the model output variables, or ``None`` if the dataset is not decoded.
        truth : Source
            True output, in the full data variables.
        data_indices : IndexCollection
            Data indices of the dataset.
        output_mask : object | None
            Output mask of a gridded dataset, which refills the true state outside it.
        grid_shard_slice : slice | None
            Local grid shard of a gridded dataset, which the output mask indexes.

        Returns
        -------
        Source
            The input for the next rollout step.
        """
        self._check_advance_times(x, truth)
        if x.is_tabular:
            return self._advance_tabular_input(x, prediction, truth, data_indices)

        new_data = self._advance_gridded_input(
            x.values,
            None if prediction is None else prediction.values.to(x.dtype),
            truth.values,
            data_indices=data_indices,
            output_mask=output_mask,
            grid_shard_slice=grid_shard_slice,
            advance_map=self.get_advance_map(dataset_name=x.name),
        )
        # The windows now hold the next step's times: same offsets from a reference one shift later.
        return x.clone(values=new_data).translate_time(self._rollout_shift)

    def _check_advance_times(self, x: "Source", truth: "Source") -> None:
        """Raise unless the advance map moves windows between the times ``x`` and ``truth`` carry.

        The map is built from the task's offsets; the sources carry the offsets their windows
        were read at. Each window of the next input, at ``x.offsets[new]`` from a reference one
        shift later, must come from a current window at that same absolute time.
        """
        if x.time is None or truth.time is None:
            return
        if x.time.reference != truth.time.reference:
            msg = (
                f"Dataset {x.name!r}: the input is measured from {x.time.reference} but its true "
                f"output from {truth.time.reference}; both must share the forecast reference time."
            )
            raise ValueError(msg)
        advance_map = self.get_advance_map(dataset_name=x.name)
        moved = {
            "input": ((x.time.offsets[old], x.time.offsets[new]) for old, new in advance_map["inin"]),
            "output": ((truth.time.offsets[out], x.time.offsets[new]) for out, new in advance_map["outin"]),
        }
        for role, pairs in moved.items():
            for from_offset, to_offset in pairs:
                if from_offset != to_offset + self._rollout_shift:
                    msg = (
                        f"Dataset {x.name!r}: the next input window at {format_offsets([to_offset])} would take "
                        f"the {role} window at {format_offsets([from_offset])}, which is not one rollout shift "
                        f"({format_offsets([self._rollout_shift])}) later. The times the windows were read at "
                        f"(input {format_offsets(x.time.offsets)}, output {format_offsets(truth.time.offsets)}) "
                        "do not match the task's offsets."
                    )
                    raise ValueError(msg)

    def _advance_tabular_input(
        self,
        x: "TabularSource",
        prediction: "TabularSource | None",
        truth: "TabularSource",
        data_indices: IndexCollection,
    ) -> "TabularSource":
        """Advance an observation dataset's input windows for the next rollout step.

        Input windows that remain inputs move to their new position. Each new input window is
        the output window at the same time: a dataset the model decodes takes its predicted
        values there for its prognostic variables, with the observed forcings; a dataset it does
        not decode takes the observations. Times are measured from the current forecast time,
        which moves on by one rollout shift, so every window's time offset and point timedeltas
        drop by that shift and the reference dates advance by it.

        Parameters
        ----------
        x : TabularSource
            Current input windows, in the model input variables.
        prediction : TabularSource | None
            Predicted output windows, in the model output variables, or ``None`` if the dataset
            is not decoded.
        truth : TabularSource
            Observed output windows, in the full data variables.
        data_indices : IndexCollection
            Data indices of the dataset.

        Returns
        -------
        TabularSource
            The input windows for the next rollout step.
        """
        windows: dict[int, TabularSource] = {}
        advance_map = self.get_advance_map(dataset_name=x.name)
        for old_idx, new_idx in advance_map["inin"]:
            windows[new_idx] = x.select_time([old_idx])
        for out_idx, new_idx in advance_map["outin"]:
            window = truth.select_time([out_idx]).select_variables(data_indices.data.input.full)
            window = _match_ensemble_size(window, x.ensemble_size)
            if prediction is not None:
                window = _with_predicted_prognostics(window, prediction.select_time([out_idx]), data_indices)
            windows[new_idx] = window.map_data(lambda t: t.to(x.dtype))

        if sorted(windows) != list(range(x.time_size)):
            msg = (
                f"Source {x.name!r} has {x.time_size} input windows, but the rollout advance map "
                f"{advance_map} fills {sorted(windows)}."
            )
            raise ValueError(msg)
        ordered = [windows[i] for i in range(x.time_size)]
        advanced = ordered[0].concat_time(*ordered[1:])
        return advanced.rebase_time(self._rollout_shift)

    def log_extra(self, logger: Callable, logger_enabled: bool, batch_size: int | None = None) -> None:
        """Log any task-specific information."""
        logger(
            "rollout",
            float(self.rollout.step),
            on_step=False,
            on_epoch=True,
            logger=logger_enabled,
            rank_zero_only=True,
            sync_dist=False,
            batch_size=batch_size,
        )

    def log_training_state(self) -> None:
        """Log the effective rollout state at the start of training."""
        LOGGER.info("Effective task rollout step: %d.", self.rollout.step)

    def training_runtime_state_dict(self) -> dict:
        """Return training runtime state to be persisted in the training checkpoint.

        Captures the current rollout curriculum step so that job resume
        continues the schedule from where it left off rather than restarting
        from ``rollout.start``.
        """
        return {"rollout": self.rollout.state_dict()}

    def load_training_runtime_state_dict(self, state: dict) -> None:
        """Restore training runtime state from a training checkpoint."""
        if "rollout" in state:
            initialized_step = self.rollout.step
            self.rollout.load_state_dict(state["rollout"])
            LOGGER.info(
                "Restored rollout step from checkpoint: %d (task was initialized at step %d).",
                self.rollout.step,
                initialized_step,
            )

    def on_train_epoch_end(self, current_epoch: int) -> None:
        if self.rollout.should_increase(current_epoch):
            self.rollout.increase(current_epoch)

    def _get_timestep_for_metadata(self, dataset_name: str | None = None) -> str:
        """Get the timestep string of ``dataset_name`` for metadata: the smallest gap between its offsets.

        A dataset with a single offset (an input-only dataset with one input) steps by the rollout shift.
        """
        offsets = self._base_offsets(dataset_name)
        if len(offsets) < 2:
            return frequency_to_string(self._rollout_shift)
        timestep = min(offsets[i + 1] - offsets[i] for i in range(len(offsets) - 1))
        return frequency_to_string(timestep)


class Forecaster(BaseForecaster):
    """Basic Forecasting task implementation.

    Builds input and output offsets from ``multistep_input``,
    ``multistep_output`` and a ``timestep`` string (e.g. ``"6H"``).
    """

    name: str = "forecaster"

    def __init__(
        self,
        multistep_input: int,
        multistep_output: int,
        timestep: str,
        rollout: dict | None = None,
        validation_rollout: int | None = None,
        **kwargs,
    ) -> None:

        self.timestep = frequency_to_timedelta(timestep)
        self.num_input_steps = multistep_input
        self.num_output_steps = multistep_output

        # Input: e.g. multistep_input=2, timestep=6H     ->  [-6H, 0H]
        input_offsets = [-1 * i * self.timestep for i in range(multistep_input)]
        # Outputs: e.g. multistep_output=1, timestep=6H  -> [[6H], [12H], [18H], ...] up to rollout.maximum
        output_offsets = [(i + 1) * self.timestep for i in range(multistep_output)]
        rollout_shift = self.timestep * self.num_output_steps

        super().__init__(
            input_offsets=input_offsets,
            output_offsets=output_offsets,
            rollout_shift=rollout_shift,
            rollout=rollout,
            validation_rollout=validation_rollout,
            **kwargs,
        )


class OffsetForecaster(BaseForecaster):
    """Alternative Forecasting task implementation.

    Forecaster directly configured from offsets as lists of strings.
    Offsets are validated for consistency with rollout.
    The default rollout shift is the maximum valid shift.

    The offsets may differ per dataset. ``input_offsets`` and ``output_offsets`` each take either a
    list, which applies to every dataset, or a mapping with an optional ``default`` list (for the
    datasets not listed) and a ``datasets`` mapping from dataset name to its own list::

        input_offsets:
          datasets:
            era6h: ["-6H", "0H"]
            sl1h: ["-5H", "-4H", "-3H", "-2H", "-1H", "0H"]
        output_offsets:
          datasets:
            era6h: ["6H"]
            sl1h: ["1H", "2H", "3H", "4H", "5H", "6H"]

    The rollout shift is shared by every dataset: the default is the largest shift valid for all
    of them.
    """

    name: str = "offset-forecaster"

    def __init__(
        self,
        input_offsets: "OffsetsConfig",
        output_offsets: "OffsetsConfig",
        rollout_shift: str = "default",
        rollout: dict | None = None,
        validation_rollout: int | None = None,
        **kwargs,
    ) -> None:

        default_inputs, default_outputs, dataset_inputs, dataset_outputs, rollout_shift = (
            self._convert_and_validate_offsets(input_offsets, output_offsets, rollout_shift)
        )

        super().__init__(
            input_offsets=default_inputs,
            output_offsets=default_outputs,
            rollout_shift=rollout_shift,
            rollout=rollout,
            validation_rollout=validation_rollout,
            dataset_input_offsets=dataset_inputs,
            dataset_output_offsets=dataset_outputs,
            **kwargs,
        )

    def fill_metadata(self, md_dict: dict) -> None:
        """Fill the metadata dictionary with task-specific information."""
        super().fill_metadata(md_dict)
        for dataset_name in md_dict["metadata_inference"]["dataset_names"]:
            md_dict["metadata_inference"][dataset_name]["timesteps"].update(
                {
                    "input_offsets": [frequency_to_string(o) for o in self._base_input_offsets(dataset_name)],
                    "output_offsets": [frequency_to_string(o) for o in self._base_output_offsets(dataset_name)],
                    "rollout_shift": frequency_to_string(self._rollout_shift),
                    "advance_map": self.get_advance_map(dataset_name=dataset_name),
                },
            )

    @staticmethod
    def _convert_and_validate(
        input_offsets: list[str],
        output_offsets: list[str],
        rollout_shift: str,
    ) -> tuple[list[datetime.timedelta], list[datetime.timedelta], datetime.timedelta]:
        """Convert string config to validated timedeltas."""
        inputs, outputs, _, _, rollout_shift = OffsetForecaster._convert_and_validate_offsets(
            list(input_offsets),
            list(output_offsets),
            rollout_shift,
        )
        return inputs, outputs, rollout_shift

    @staticmethod
    def _convert_and_validate_offsets(
        input_offsets: "OffsetsConfig",
        output_offsets: "OffsetsConfig",
        rollout_shift: str,
    ) -> tuple[
        list[datetime.timedelta],
        list[datetime.timedelta],
        dict[str, list[datetime.timedelta]],
        dict[str, list[datetime.timedelta]],
        datetime.timedelta,
    ]:
        """Convert the offsets config, as lists or per dataset, to validated timedeltas.

        Returns the default input and output offsets, each dataset's own input and output
        offsets, and the rollout shift.
        """
        default_input_config, dataset_input_config = _split_offsets_config(input_offsets, "input_offsets")
        default_output_config, dataset_output_config = _split_offsets_config(output_offsets, "output_offsets")

        default_inputs = _parse_offsets(default_input_config or [], "input_offsets")
        default_outputs = _parse_offsets(default_output_config or [], "output_offsets")
        dataset_inputs = {
            name: _parse_offsets(offsets, f"input_offsets of dataset {name!r}")
            for name, offsets in dataset_input_config.items()
        }
        dataset_outputs = {
            name: _parse_offsets(offsets, f"output_offsets of dataset {name!r}")
            for name, offsets in dataset_output_config.items()
        }

        profiles = _offset_profiles(default_inputs, default_outputs, dataset_inputs, dataset_outputs)
        _check_forecast_order(profiles)
        rollout_shift = _resolve_rollout_shift(profiles, rollout_shift)
        return default_inputs, default_outputs, dataset_inputs, dataset_outputs, rollout_shift


OffsetsConfig = Sequence[str] | Mapping[str, Any]


Profiles = dict[str | None, tuple[list[datetime.timedelta], list[datetime.timedelta]]]


def _offset_profiles(
    default_inputs: list[datetime.timedelta],
    default_outputs: list[datetime.timedelta],
    dataset_inputs: dict[str, list[datetime.timedelta]],
    dataset_outputs: dict[str, list[datetime.timedelta]],
) -> Profiles:
    """Return the input and output offsets each dataset ends up with.

    Keyed by dataset name; ``None`` stands for the datasets not listed, which take the defaults.
    A dataset is predicted (inputs and outputs) or input-only (inputs, no outputs: forcing).
    Leaving a dataset out of a dict without a default gives it no offsets there. Whether the
    defaults fit the datasets that take them is checked against the dataset names later
    (``check_datasets``).
    """
    # Default outputs without default inputs serve only the datasets listed with inputs of their own.
    profiles: Profiles = {}
    if default_inputs or not (dataset_inputs or dataset_outputs):
        profiles[None] = (default_inputs, default_outputs)
    for name in sorted(set(dataset_inputs) | set(dataset_outputs)):
        profiles[name] = (dataset_inputs.get(name, default_inputs), dataset_outputs.get(name, default_outputs))
    for name, (inputs, _outputs) in profiles.items():
        if not inputs:
            msg = f"{_describe(name)} has no input offsets: every dataset needs input offsets."
            raise ValueError(msg)
    if not any(outputs for _, outputs in profiles.values()):
        msg = "No dataset has output offsets: at least one dataset must be predicted."
        raise ValueError(msg)
    return profiles


def _check_forecast_order(profiles: Profiles) -> None:
    """Check the offsets against the forecast initialisation time 0h.

    Some dataset has an input at 0h; no predicted dataset has inputs after it (input-only
    datasets may, e.g. future forcing); and each predicted dataset's outputs follow its inputs.
    """
    all_inputs = sorted({o for inputs, _ in profiles.values() for o in inputs})
    if datetime.timedelta(0) not in all_inputs:
        msg = (
            "The latest input offset must be 0h (the forecast initialisation time): no dataset has an "
            f"input at 0h. input_offsets={_format(all_inputs)}"
        )
        raise ValueError(msg)
    for name, (inputs, outputs) in profiles.items():
        if not outputs:
            continue
        if max(inputs) > datetime.timedelta(0):
            msg = (
                "The latest input offset must be 0h (the forecast initialisation time), but "
                f"{_describe(name)} is predicted and has inputs after it: input_offsets={_format(inputs)}. "
                "Only input-only (forcing) datasets may have inputs after 0h."
            )
            raise ValueError(msg)
        if max(inputs) >= min(outputs):
            msg = (
                "All output offsets must be strictly greater than all input offsets "
                f"for a forecasting task ({_describe(name)}). "
                f"input_offsets={_format(inputs)}, output_offsets={_format(outputs)}"
            )
            raise ValueError(msg)


def _shift_is_valid(
    inputs: list[datetime.timedelta],
    outputs: list[datetime.timedelta],
    shift: datetime.timedelta,
) -> bool:
    """Whether ``shift`` is a valid rollout shift for one dataset's offsets.

    An input-only dataset's next inputs come from its inputs or from the data (see
    ``forcing_offsets``): those read from the data must all come after its inputs and span
    less than the shift, so that each rollout step reads later data than the one before.
    """
    if shift <= datetime.timedelta(0):
        return False
    if not outputs:
        outputs = forcing_offsets(inputs, shift)
    return shift in _valid_rollout_shifts(inputs, outputs)


def _resolve_rollout_shift(profiles: Profiles, rollout_shift: str) -> datetime.timedelta:
    """Check the rollout shift for every dataset, or replace "default" by the largest shift valid for all.

    The predicted datasets propose the candidate shifts; input-only datasets only rule some out.
    """
    if rollout_shift == "default":
        predicted = [(inputs, outputs) for inputs, outputs in profiles.values() if outputs]
        candidates = set.intersection(*(set(_valid_rollout_shifts(i, o)) for i, o in predicted))
        common = sorted(s for s in candidates if all(_shift_is_valid(i, o, s) for i, o in profiles.values()))
        if not common:
            msg = (
                "No valid autoregressive rollout shift exists. "
                "This forecaster cannot be trained with rollout, "
                "nor can it predict autoregressively in inference.\n"
                + "\n".join(_describe_shifts(name, inputs, outputs) for name, (inputs, outputs) in profiles.items())
            )
            raise ValueError(msg)
        LOGGER.info("Inferred rollout_shift=%s (maximum valid shift).", frequency_to_string(common[-1]))
        return common[-1]

    shift = frequency_to_timedelta(rollout_shift)
    for name, (inputs, outputs) in profiles.items():
        if not _shift_is_valid(inputs, outputs, shift):
            msg = (
                f"rollout_shift={frequency_to_string(shift)!r} is not a valid autoregressive "
                f"rollout shift for {_describe(name)}.\n {_describe_shifts(name, inputs, outputs)}"
            )
            raise ValueError(msg)
    return shift


def _describe_shifts(
    name: str | None,
    inputs: list[datetime.timedelta],
    outputs: list[datetime.timedelta],
) -> str:
    """Describe the valid rollout shifts of one dataset's offsets, for messages."""
    if not outputs:
        return (
            f"{_describe(name)} is input-only: input_offsets={_format(inputs)}; a valid shift moves every input "
            "either onto another input or after all of them, and the inputs it reads from the data span less "
            "than the shift."
        )
    return (
        f"{_describe(name)}: (valid shifts are: {_format(_valid_rollout_shifts(inputs, outputs))}). "
        f"input_offsets={_format(inputs)}, output_offsets={_format(outputs)}"
    )


def _split_offsets_config(config: OffsetsConfig, label: str) -> tuple[list[str] | None, dict[str, list[str]]]:
    """Split an offsets config into its default list (``None`` if absent) and the per-dataset lists."""
    if not isinstance(config, Mapping):
        return list(config), {}
    unknown = set(config) - {"default", "datasets"}
    if unknown:
        msg = f"{label} takes a list, or a mapping with the keys 'default' and 'datasets'; got {sorted(unknown)}."
        raise ValueError(msg)
    default = config.get("default")
    datasets = config.get("datasets") or {}
    return (None if default is None else list(default)), {name: list(offsets) for name, offsets in datasets.items()}


def _parse_offsets(offsets: Sequence[str], label: str) -> list[datetime.timedelta]:
    """Return the offsets as sorted timedeltas, refusing duplicates."""
    parsed = sorted(frequency_to_timedelta(v) for v in offsets)
    if len(parsed) != len(set(parsed)):
        msg = f"{label} contains duplicate values: {_format(parsed)}"
        raise ValueError(msg)
    return parsed


def _valid_rollout_shifts(
    inputs: list[datetime.timedelta],
    outputs: list[datetime.timedelta],
) -> list[datetime.timedelta]:
    """Return the valid autoregressive rollout shifts for one dataset's offsets, in ascending order.

    A shift S is valid if the shifted input offsets are contained in the union of input and
    output offsets and every output of one rollout step precedes every output of the next step.
    The latter also prevents the same output time from being forecast more than once across
    rollout steps.
    """
    max_input = max(inputs)
    candidates = [o - max_input for o in outputs]
    known_offsets = set(inputs + outputs)
    output_span = max(outputs) - min(outputs)
    return [s for s in candidates if all(i + s in known_offsets for i in inputs[:-1]) and output_span < s]


def forcing_offsets(inputs: Sequence[datetime.timedelta], shift: datetime.timedelta) -> list[datetime.timedelta]:
    """Return the inputs an input-only dataset needs from the data to advance by ``shift``.

    The next step's inputs are the current ones shifted; those that are current inputs already
    are reused, the others are read from the data.
    """
    return sorted({i + shift for i in inputs} - set(inputs))


def _describe(dataset_name: str | None) -> str:
    """Name the datasets a set of offsets belongs to, for messages."""
    return "the chosen input and output offsets" if dataset_name is None else f"dataset {dataset_name!r}"


def _format(offsets: Sequence[datetime.timedelta]) -> list[str]:
    return [frequency_to_string(v) for v in offsets]


def _match_ensemble_size(source: "TabularSource", ensemble_size: int) -> "TabularSource":
    """Broadcast a single-member tabular source to ``ensemble_size`` members."""
    if source.ensemble_size == ensemble_size:
        return source
    if source.ensemble_size != 1:
        msg = (
            f"Cannot use the {source.ensemble_size} members of source {source.name!r} as input for "
            f"{ensemble_size} ensemble members."
        )
        raise ValueError(msg)

    def expand(t: torch.Tensor) -> torch.Tensor:
        axis = source.layout.axis("ensemble", ndim=t.ndim)
        return t.expand(*[ensemble_size if i == axis else -1 for i in range(t.ndim)])

    return source.map_data(expand)


def _with_predicted_prognostics(
    window: "TabularSource",
    prediction: "TabularSource",
    data_indices: IndexCollection,
) -> "TabularSource":
    """Return ``window`` (model input variables) with its prognostic values taken from ``prediction``."""
    if window.layout.axis("variables", ndim=window.layout.ndim) != window.layout.ndim - 1:
        msg = f"Source {window.name!r} must have its variables last to take predicted values, got {window.layout!r}."
        raise ValueError(msg)

    input_prognostic = data_indices.model.input.prognostic
    output_prognostic = data_indices.model.output.prognostic
    new_data = []
    for sample_idx, (observed, predicted) in enumerate(zip(window.values, prediction.values, strict=True)):
        if observed.shape[:-1] != predicted.shape[:-1]:
            msg = (
                f"Source {window.name!r}, sample {sample_idx}: the prediction has shape {tuple(predicted.shape)} "
                f"but the observed window has {tuple(observed.shape)}; the predicted nodes (and ensemble members) "
                "must match the observations of the window they replace."
            )
            raise ValueError(msg)
        sample = observed.clone()
        sample[..., input_prognostic] = predicted[..., output_prognostic].to(sample.dtype)
        new_data.append(sample)
    return window.clone(values=new_data)
