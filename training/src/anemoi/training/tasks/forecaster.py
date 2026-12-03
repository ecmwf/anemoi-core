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
from collections.abc import Callable
from collections.abc import Iterable

import torch

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.diagnostics.callbacks.plot_adapter import ForecasterPlotAdapter
from anemoi.training.tasks.base import BaseTask
from anemoi.training.tasks.computed_forcings import COMPUTED_FORCINGS
from anemoi.training.tasks.computed_forcings import COMPUTED_FORCING_TOLERANCE
from anemoi.training.tasks.computed_forcings import LATLON_FORCINGS
from anemoi.training.tasks.computed_forcings import compute_forcing
from anemoi.training.tasks.computed_forcings import init_time_to_datetime
from anemoi.training.utils.masks import NoOutputMask
from anemoi.utils.dates import frequency_to_string
from anemoi.utils.dates import frequency_to_timedelta

LOGGER = logging.getLogger(__name__)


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


class PushForwardConfig:
    """Push-forward training: gradients only inside windows of ``backprop_depth`` rollout steps.

    The input state of each window is detached, the steps outside the windows run without
    gradients, and the loss sits on the last step of each window only.
    """

    WINDOW_PLACEMENTS = ("last", "first_last", "all")

    def __init__(self, backprop_depth: int, windows: str = "last") -> None:
        if backprop_depth < 1:
            msg = f"push_forward.backprop_depth must be >= 1, got {backprop_depth}."
            raise ValueError(msg)
        if windows not in self.WINDOW_PLACEMENTS:
            msg = f"push_forward.windows must be one of {self.WINDOW_PLACEMENTS}, got {windows!r}."
            raise ValueError(msg)
        self.backprop_depth = backprop_depth
        self.windows = windows

    def window_ranges(self, n_steps: int) -> list[tuple[int, int]]:
        """Return the windows as ``[start, stop)`` ranges of 0-based rollout steps."""
        k = self.backprop_depth
        if n_steps % k != 0:
            msg = f"The rollout length {n_steps} is not a multiple of push_forward.backprop_depth {k}."
            raise ValueError(msg)
        if self.windows == "last":
            return [(n_steps - k, n_steps)]
        if self.windows == "first_last":
            if n_steps < 2 * k:
                msg = f"push_forward.windows=first_last needs a rollout of at least {2 * k} steps, got {n_steps}."
                raise ValueError(msg)
            return [(0, k), (n_steps - k, n_steps)]
        return [(start, start + k) for start in range(0, n_steps, k)]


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
        push_forward: dict | None = None,
        validation_leads: list[int] | None = None,
        **kwargs,
    ) -> None:

        if len(kwargs) > 0:
            LOGGER.warning(
                "The following extra parameters were provided to %s but will be ignored: %s",
                self.__class__.__name__,
                kwargs,
            )

        super().__init__(input_offsets=input_offsets, output_offsets=output_offsets)

        self._rollout_shift = rollout_shift
        self.rollout = RolloutConfig(**(rollout or {}))
        self.validation_rollout = validation_rollout
        self._plot_adapter = ForecasterPlotAdapter(self)

        # push_forward: null or backprop_depth: null keeps full backprop with the loss on every step.
        push_forward = dict(push_forward or {})
        self.push_forward = (
            PushForwardConfig(**push_forward) if push_forward.get("backprop_depth") is not None else None
        )
        self.validation_leads = None
        if validation_leads is not None:
            if validation_rollout is None or not all(1 <= t <= validation_rollout for t in validation_leads):
                msg = f"validation_leads {validation_leads} must lie in 1..validation_rollout ({validation_rollout})."
                raise ValueError(msg)
            self.validation_leads = sorted(set(validation_leads))

    def _schedule(self, mode: str | None) -> tuple[int, set[int], set[int], set[int]]:
        """Return the rollout length and the 0-based steps with gradients, with a loss and that start a window."""
        n_steps = self.rollout.step
        if mode == "validation" and self.validation_rollout is not None:
            n_steps = self.validation_rollout
        every_step = set(range(n_steps))

        if mode == "training" and self.push_forward is not None:
            windows = self.push_forward.window_ranges(n_steps)
            grad_steps = {i for start, stop in windows for i in range(start, stop)}
            return n_steps, grad_steps, {stop - 1 for _, stop in windows}, {start for start, _ in windows}
        if mode == "validation" and self.validation_leads is not None:
            # validation_step runs under no_grad, so the grad flag has no effect there.
            return n_steps, every_step, {lead - 1 for lead in self.validation_leads}, set()
        return n_steps, every_step, every_step, set()

    def steps(self, mode: str = "training") -> tuple[dict, ...]:
        """Return the rollout steps of ``mode`` with their push-forward flags.

        ``grad``: run the step with gradients. ``loss``: compute the loss (and the metrics)
        at this step. ``window_start``: detach the input state before this step. Without
        ``push_forward`` and ``validation_leads`` every step has ``grad`` and ``loss``; the
        steps then carry no flags (absent flags mean ``grad`` and ``loss``), as before push-forward.
        """
        n_steps, grad_steps, loss_steps, window_starts = self._schedule(mode)
        if len(grad_steps) == len(loss_steps) == n_steps and not window_starts:
            return tuple({"rollout_step": i} for i in range(n_steps))
        return tuple(
            {"rollout_step": i, "grad": i in grad_steps, "loss": i in loss_steps, "window_start": i in window_starts}
            for i in range(n_steps)
        )

    @property
    def needs_init_time(self) -> bool:
        """Sparse batches need the initial date to compute the date-dependent forcings."""
        return self.push_forward is not None or self.validation_leads is not None

    def get_metric_name(self, rollout_step: int = 0, **_kwargs) -> str:
        """Get the metric name for the current step."""
        return f"_rstep{rollout_step}"

    def _compute_rollout_offsets(self, rollout_step: int) -> list[datetime.timedelta]:
        """Compute the full list of offsets needed for the current rollout configuration."""
        return self._compute_step_offsets(range(rollout_step))

    def _compute_step_offsets(self, steps: Iterable[int]) -> list[datetime.timedelta]:
        """Offsets of the inputs and of the outputs of the given rollout steps."""
        all_offsets = set(self._input_offsets)
        for step in steps:
            shift = self._rollout_shift * step
            for o in self._output_offsets:
                all_offsets.add(o + shift)
        return sorted(all_offsets)

    def get_offsets(self, mode: str | None = None) -> list[datetime.timedelta]:
        """Offsets the dataloader reads for ``mode``.

        Training and validation read only the inputs and the outputs of the loss steps
        (sparse loading). ``mode=None`` gives the dense offsets of the longest rollout,
        used for the metadata.
        """
        if mode in ("training", "validation"):
            n_steps, _, loss_steps, _ = self._schedule(mode)
            if len(loss_steps) < n_steps:
                return self._compute_step_offsets(sorted(loss_steps))
            rollout_step = n_steps
        else:
            LOGGER.debug(
                "Unknown mode '%s' for %s.get_offsets(); using offsets for the longest configured rollout.",
                mode,
                self.__class__.__name__,
            )
            validation_rollout = self.rollout.maximum if self.validation_rollout is None else self.validation_rollout
            rollout_step = max(self.rollout.maximum, validation_rollout)

        return self._compute_rollout_offsets(rollout_step)

    def get_output_offsets(
        self,
        rollout_step: int = 0,
        **_kwargs,
    ) -> list[datetime.timedelta]:
        """Return output offsets shifted by ``rollout_step``."""
        shift = self._rollout_shift * rollout_step
        return sorted(o + shift for o in self._output_offsets)

    def _advance_dataset_input(
        self,
        x: torch.Tensor,
        y_pred: torch.Tensor,
        batch: torch.Tensor,
        rollout_step: int = 0,
        data_indices: IndexCollection | None = None,
        output_mask: object | None = None,
        grid_shard_slice: slice | None = None,
        mode: str | None = None,
        init_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance a single dataset's input state for the next rollout step.

        Supports model outputs shaped like ``(B, T, E, G, V)``.
        """
        msg = "Subclasses must implement _advance_dataset_input."
        raise NotImplementedError(msg)

    def advance_input(
        self,
        x: dict[str, torch.Tensor],
        y_pred: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        rollout_step: int = 0,
        data_indices: dict[str, IndexCollection] | None = None,
        output_mask: dict[str, object] | None = None,
        grid_shard_slice: dict[str, slice | None] | None = None,
        mode: str | None = None,
        init_time: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Advance the input state for the next rollout step.

        ``mode`` is the mode the batch was loaded for. ``init_time`` (``INIT_TIME_KEY``, one value
        per sample) is needed when the outputs of this step were not loaded (sparse batch).
        """
        for dataset_name in x:
            x[dataset_name] = self._advance_dataset_input(
                x[dataset_name],
                y_pred.get(dataset_name),
                batch[dataset_name],
                rollout_step=rollout_step,
                data_indices=data_indices[dataset_name],
                output_mask=None if output_mask is None else output_mask[dataset_name],
                grid_shard_slice=None if grid_shard_slice is None else grid_shard_slice[dataset_name],
                mode=mode,
                init_time=init_time,
            )
        return x

    def log_extra(self, logger: Callable, logger_enabled: bool) -> None:
        """Log any task-specific information."""
        logger(
            "rollout",
            float(self.rollout.step),
            on_step=False,
            on_epoch=True,
            logger=logger_enabled,
            rank_zero_only=True,
            sync_dist=False,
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

    def _get_timestep_for_metadata(self) -> str:
        """Get the timestep string for metadata."""
        offsets = self._offsets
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

    def _advance_dataset_input(
        self,
        x: torch.Tensor,
        y_pred: torch.Tensor,
        batch: torch.Tensor,
        rollout_step: int = 0,
        data_indices: IndexCollection | None = None,
        output_mask: object | None = None,
        grid_shard_slice: slice | None = None,
        mode: str | None = None,
        init_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance a single dataset's input state for the next rollout step.

        Supports model outputs shaped like ``(B, T, E, G, V)``.

        If the outputs of this step were not loaded (sparse batch, see ``get_offsets``), the
        forcings in ``COMPUTED_FORCINGS`` are computed for the valid date from ``init_time``,
        and all other forcings keep the values ``x.roll`` carries into the new slot, which
        assumes they are constant in time. The output mask must then be ``NoOutputMask``,
        because ``rollout_boundary`` would need the true state.
        """
        keep_steps = min(self.num_input_steps, self.num_output_steps)
        output_offsets = self.get_output_offsets(rollout_step=rollout_step)
        loaded_offsets = set(self.get_offsets(mode=mode))
        step_was_loaded = all(o in loaded_offsets for o in output_offsets)

        if not step_was_loaded and not isinstance(output_mask, NoOutputMask):
            msg = (
                f"Rollout step {rollout_step} was not loaded (sparse batch), but the output mask "
                f"{type(output_mask).__name__} needs the true state for rollout_boundary."
            )
            raise NotImplementedError(msg)
        if rollout_step == 0 and init_time is not None and y_pred is not None:
            # x[:, -1] is the loaded input at offset 0: computed forcings must reproduce it.
            self._check_computed_forcings(x[:, -1], init_time, data_indices)

        x = x.roll(-keep_steps, dims=1)

        # Compute batch indices for the output offsets of this rollout step
        if step_was_loaded:
            output_batch_indices = self.get_batch_output_indices(rollout_step=rollout_step, mode=mode)

        for i in range(keep_steps):
            if y_pred is None:
                continue

            # Get prognostic variables
            x[:, -(i + 1), ..., data_indices.model.input.prognostic] = y_pred[
                :,
                -(i + 1),
                ...,
                data_indices.model.output.prognostic,
            ]

            if not step_was_loaded:
                self._set_computed_forcings(x, -(i + 1), output_offsets[-(i + 1)], init_time, data_indices)
                continue

            batch_time_index = output_batch_indices[-(i + 1)]
            true_state = batch[:, batch_time_index]

            if output_mask is not None and true_state.shape[1] == 1 and x[:, -(i + 1)].shape[1] != 1:
                true_state = true_state.expand(-1, x[:, -(i + 1)].shape[1], -1, -1)

            x[:, -(i + 1)] = output_mask.rollout_boundary(
                x[:, -(i + 1)],
                true_state,
                data_indices,
                grid_shard_slice=grid_shard_slice,
            )

            # get new "constants" needed for time-varying fields
            x[:, -(i + 1), ..., data_indices.model.input.forcing] = batch[
                :,
                batch_time_index,
                ...,
                data_indices.data.input.forcing,
            ]
        return x

    @staticmethod
    def _computed_forcing_values(
        x_slot: torch.Tensor,
        init_time: torch.Tensor,
        offset: datetime.timedelta,
        data_indices: IndexCollection,
    ) -> dict[int, torch.Tensor]:
        """Computed forcings at ``init_time + offset``, keyed by model input index, shaped like ``x_slot[..., 0]``.

        ``x_slot`` is one time slot of the input state, ``(B, E, G, V)``; its lat/lon forcings give the grid.
        """
        name_to_index = data_indices.model.input.name_to_index
        names = [name for name in COMPUTED_FORCINGS if name in data_indices.forcing]
        if not names:
            return {}
        missing = [name for name in LATLON_FORCINGS if name not in name_to_index]
        if missing:
            msg = f"Computing the forcings {names} needs the input forcings {missing}."
            raise ValueError(msg)
        if init_time is None:
            msg = "Computing forcings for an unloaded rollout step needs the batch's initial date (INIT_TIME_KEY)."
            raise ValueError(msg)

        values = {}
        for name in names:
            per_sample = []
            for b in range(x_slot.shape[0]):
                date = init_time_to_datetime(init_time[b]) + offset
                latlon = {ll: x_slot[b, ..., name_to_index[ll]] for ll in LATLON_FORCINGS}
                per_sample.append(compute_forcing(name, date, latlon))
            values[name_to_index[name]] = torch.stack(per_sample)
        return values

    def _set_computed_forcings(
        self,
        x: torch.Tensor,
        slot: int,
        offset: datetime.timedelta,
        init_time: torch.Tensor,
        data_indices: IndexCollection,
    ) -> None:
        """Write the computed forcings valid at ``init_time + offset`` into time slot ``slot`` of ``x``."""
        for index, value in self._computed_forcing_values(x[:, slot], init_time, offset, data_indices).items():
            x[:, slot, ..., index] = value

    def _check_computed_forcings(
        self,
        x_slot: torch.Tensor,
        init_time: torch.Tensor,
        data_indices: IndexCollection,
    ) -> None:
        """Raise if the computed forcings at the initial date differ from the loaded input (offset 0).

        Catches a wrong date, grid or normalisation of the computed forcings on every sample.
        """
        values = self._computed_forcing_values(x_slot, init_time, datetime.timedelta(0), data_indices)
        for index, value in values.items():
            error = (value - x_slot[..., index]).abs().max().item()
            if error > COMPUTED_FORCING_TOLERANCE:
                name = data_indices.model.input.full_index_to_name[index]
                msg = (
                    f"Computed forcing '{name}' differs from the loaded value at the initial date by {error:.3g} "
                    f"(tolerance {COMPUTED_FORCING_TOLERANCE})."
                )
                raise ValueError(msg)


class OffsetForecaster(BaseForecaster):
    """Alternative Forecasting task implementation.

    Forecaster directly configured from offsets as lists of strings.
    Offsets are validated for consistency with rollout.
    The default rollout shift is the maximum valid shift.
    """

    name: str = "offset-forecaster"

    def __init__(
        self,
        input_offsets: list[str],
        output_offsets: list[str],
        rollout_shift: str = "default",
        rollout: dict | None = None,
        validation_rollout: int | None = None,
        **kwargs,
    ) -> None:

        input_offsets, output_offsets, rollout_shift = self._convert_and_validate(
            input_offsets,
            output_offsets,
            rollout_shift,
        )

        super().__init__(
            input_offsets=input_offsets,
            output_offsets=output_offsets,
            rollout_shift=rollout_shift,
            rollout=rollout,
            validation_rollout=validation_rollout,
            **kwargs,
        )

        if self.needs_init_time:
            msg = "push_forward and validation_leads are implemented for the Forecaster task only."
            raise NotImplementedError(msg)

        self._advance_map = self._compute_advance_map()

    def _compute_advance_map(self) -> dict[str, list[tuple[int, int]]]:
        """Pre-compute index mappings for input advancement during a rollout step."""
        out_to_idx = {o: j for j, o in enumerate(self._output_offsets)}
        in_to_idx = {i: j for j, i in enumerate(self._input_offsets)}
        advance_map = {"inin": [], "outin": []}
        for new_idx, in_offset in enumerate(self._input_offsets):
            shifted_in = in_offset + self._rollout_shift
            if shifted_in in out_to_idx:
                advance_map["outin"].append((out_to_idx[shifted_in], new_idx))
            else:
                advance_map["inin"].append((in_to_idx[shifted_in], new_idx))
        return advance_map

    def fill_metadata(self, md_dict: dict) -> None:
        """Fill the metadata dictionary with task-specific information."""
        super().fill_metadata(md_dict)
        fc_timesteps = {
            "input_offsets": [frequency_to_string(o) for o in self._input_offsets],
            "output_offsets": [frequency_to_string(o) for o in self._output_offsets],
            "rollout_shift": frequency_to_string(self._rollout_shift),
            "advance_map": self._advance_map,
        }
        dataset_names = md_dict["metadata_inference"]["dataset_names"]
        for dataset_name in dataset_names:
            md_dict["metadata_inference"][dataset_name]["timesteps"].update(fc_timesteps)

    def _advance_dataset_input(
        self,
        x: torch.Tensor,
        y_pred: torch.Tensor,
        batch: torch.Tensor,
        rollout_step: int = 0,
        data_indices: IndexCollection | None = None,
        output_mask: object | None = None,
        grid_shard_slice: slice | None = None,
        mode: str | None = None,
        init_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance a single dataset's input state for the next rollout step.

        Based on advance_map, mapping indices from input and output to new input.
        Supports model outputs shaped like ``(B, T, E, G, V)``.
        """
        # Return a fresh tensor: gradient computations need the version of x at each rollout step
        x = x.clone()

        # Shift part of input to be reused.
        for old_idx, new_idx in self._advance_map["inin"]:
            x[:, new_idx] = x[:, old_idx]

        # Compute batch indices for the output offsets of this rollout step
        output_batch_indices = self.get_batch_output_indices(rollout_step=rollout_step)

        for out_idx, new_idx in self._advance_map["outin"]:
            # Get prognostic variables
            x[:, new_idx, ..., data_indices.model.input.prognostic] = y_pred[
                :,
                out_idx,
                ...,
                data_indices.model.output.prognostic,
            ]

            batch_time_index = output_batch_indices[out_idx]
            true_state = batch[:, batch_time_index]

            if output_mask is not None and true_state.shape[1] == 1 and x[:, new_idx].shape[1] != 1:
                true_state = true_state.expand(-1, x[:, new_idx].shape[1], -1, -1)

            x[:, new_idx] = output_mask.rollout_boundary(
                x[:, new_idx],
                true_state,
                data_indices,
                grid_shard_slice=grid_shard_slice,
            )

            # get new "constants" needed for time-varying fields
            x[:, new_idx, ..., data_indices.model.input.forcing] = batch[
                :,
                batch_time_index,
                ...,
                data_indices.data.input.forcing,
            ]
        return x

    @staticmethod
    def _convert_and_validate(
        input_offsets: list[str],
        output_offsets: list[str],
        rollout_shift: str,
    ) -> tuple[list[datetime.timedelta], list[datetime.timedelta], datetime.timedelta]:
        """Convert string config to validated timedeltas."""
        input_offsets = sorted(frequency_to_timedelta(v) for v in input_offsets)
        output_offsets = sorted(frequency_to_timedelta(v) for v in output_offsets)

        # Check that input and output offsets are well-formed for a forecasting task.
        if len(input_offsets) != len(set(input_offsets)):
            msg = f"input_offsets contains duplicate values: {[frequency_to_string(v) for v in input_offsets]}"
            raise ValueError(msg)
        if len(output_offsets) != len(set(output_offsets)):
            msg = f"output_offsets contains duplicate values: {[frequency_to_string(v) for v in output_offsets]}"
            raise ValueError(msg)
        if max(input_offsets) != datetime.timedelta(0):
            msg = (
                "The latest input offset must be 0h (the forecast initialisation time). "
                f"input_offsets={[frequency_to_string(v) for v in input_offsets]}"
            )
            raise ValueError(msg)
        if max(input_offsets) >= min(output_offsets):
            msg = (
                "All output offsets must be strictly greater than all input offsets "
                "for a forecasting task. "
                f"input_offsets={[frequency_to_string(v) for v in input_offsets]}, "
                f"output_offsets={[frequency_to_string(v) for v in output_offsets]}"
            )
            raise ValueError(msg)

        # Check if the rollout shift is valid or replace "default" by the maximum valid shift.

        # A shift S is valid if the shifted input offsets are contained in the
        # union of input and output offsets and every output of one rollout step
        # precedes every output of the next step. The latter also prevents the same
        # output time from being forecast more than once across rollout steps.
        max_input = max(input_offsets)
        candidates = [o - max_input for o in output_offsets]
        known_offsets = set(input_offsets + output_offsets)
        output_span = max(output_offsets) - min(output_offsets)
        valid = [s for s in candidates if all(i + s in known_offsets for i in input_offsets[:-1]) and output_span < s]

        if rollout_shift == "default":
            if not valid:
                msg = (
                    "No valid autoregressive rollout shift exists. "
                    "This forecaster cannot be trained with rollout, "
                    "nor can it predict autoregressively in inference.\n"
                    f"input_offsets={[frequency_to_string(v) for v in input_offsets]}, "
                    f"output_offsets={[frequency_to_string(v) for v in output_offsets]}"
                )
                raise ValueError(msg)
            LOGGER.info("Inferred rollout_shift=%s (maximum valid shift).", frequency_to_string(valid[-1]))
            rollout_shift = valid[-1]

        else:
            rollout_shift = frequency_to_timedelta(rollout_shift)
            if rollout_shift not in valid:
                msg = (
                    f"rollout_shift={frequency_to_string(rollout_shift)!r} is not a valid autoregressive "
                    "rollout shift for the chosen input and output offsets.\n "
                    f"(valid shifts are: {[frequency_to_string(v) for v in valid]}). "
                    f"input_offsets={[frequency_to_string(v) for v in input_offsets]}, "
                    f"output_offsets={[frequency_to_string(v) for v in output_offsets]}"
                )
                raise ValueError(msg)
        return input_offsets, output_offsets, rollout_shift
