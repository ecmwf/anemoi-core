# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Transfer learning across a change of the time offsets of the input / output.

Some linear layers of the model have weights whose size depends on the number of time steps: their input
columns (or output rows) are ``T`` groups of per-step channels, time-major, oldest step first. A checkpoint
trained with other time offsets can start the new model by moving those groups. Which step goes where follows
from the offsets (``input_offsets`` / ``output_offsets`` of the ``OffsetForecaster``; the ``Forecaster`` is
the case of evenly spaced offsets): a step at an offset of both models is kept, a step only in the new model
is added, a step only in the old model is dropped.

How added steps start:

- added columns (new input steps of the encoder and decoder embeddings, target forcings of new lead times)
  start at zero, so on the kept steps the new model gives the output of the old one;
- added rows of the output layer (new lead times) start as set by ``init``: ``zero``, ``nearest`` (copy of
  the old step nearest in time), ``interpolate`` (linear in time between the old steps around it, the
  nearest one beyond the ends) or ``random`` (the fresh initialisation, a control). For the prognostic
  outputs of a dataset with a residual connection the output layer predicts the change since t0, so
  ``nearest`` and ``interpolate`` count t0 as an old step whose rows are zero.

The tensor core knows nothing about the model:

- :func:`plan_from_offsets` compares the old and the new offsets of an axis and gives a :class:`TemporalPlan`;
- :func:`transplant_columns` rebuilds the weight of a layer whose input is a concatenation of blocks, some of
  which are time-dependent (:class:`ColumnBlock`);
- :func:`transplant_rows` rebuilds the weight and bias of a layer whose output is time-dependent.

:class:`TemporalModifier` applies them to a model of the standard encoder-processor-decoder family. The layers
that depend on the number of time steps, and what their columns or rows hold (``V`` is the per-step width):

========================================  ==========================================================
Layer (path from the graph model)         Columns / rows
========================================  ==========================================================
``encoder_src_projection.<enc>.<data>``   ``[T_in x V_in, coordinates, dynamic attrs, trainable]``
(``sequential`` encoders)                 (columns), one layer per source dataset
``encoder.<enc>.emb_nodes_src``           the same, concatenated over the source datasets for
(``none`` / ``concat_channels``)          ``concat_channels``
``decoder.<dec>.emb_nodes_dst``           the blocks of ``decoders_target_input`` in order:
                                          ``forcings`` ``T_in x V_forcing``, ``target_forcings``
                                          ``T_out x V_forcing``, ``prognostics`` ``T_in x V_prog``,
                                          ``coordinates`` and ``trainable_parameters`` fixed,
                                          ``encoded_data`` the encoder input (see above) or fixed
``decoder.<dec>.node_data_extractor.1``   rows ``T_out x V_out``
========================================  ==========================================================

Models with mappers that embed through an MLP (GNN), tabular datasets, and the ensemble, hierarchical and
transport variants are refused.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import torch
from omegaconf.errors import OmegaConfBaseException
from torch import nn

from anemoi.training.checkpoint.exceptions import CheckpointConfigError, CheckpointValidationError
from anemoi.training.checkpoint.modifiers.base import ModelModifier
from anemoi.utils.dates import frequency_to_string, frequency_to_timedelta

if TYPE_CHECKING:
    from torch import Tensor

    from anemoi.training.checkpoint.base import CheckpointContext

LOGGER = logging.getLogger(__name__)

_CONFIG_PATH = "training.checkpoint.modifiers"

INIT_MODES = ("zero", "interpolate", "nearest", "random")
InitMode = Literal["zero", "interpolate", "nearest", "random"]


@dataclass(frozen=True)
class TemporalPlan:
    """How the time slots of a layer move from the old model to the new one.

    Parameters
    ----------
    old_offsets : tuple[timedelta, ...]
        The time offsets of the slots of the old model, oldest first.
    new_offsets : tuple[timedelta, ...]
        The time offsets of the slots of the new model, oldest first.

    A slot at the same offset in both models is kept, a slot only in the new model is added and a slot only in
    the old model is dropped.
    """

    old_offsets: tuple[datetime.timedelta, ...]
    new_offsets: tuple[datetime.timedelta, ...]

    @cached_property
    def new_to_old(self) -> tuple[int | None, ...]:
        """For each new slot, the index of the old slot at the same offset, or ``None`` for an added slot."""
        old_index = {offset: i for i, offset in enumerate(self.old_offsets)}
        return tuple(old_index.get(offset) for offset in self.new_offsets)

    @property
    def n_old(self) -> int:
        """Number of slots of the old model."""
        return len(self.old_offsets)

    @property
    def n_new(self) -> int:
        """Number of slots of the new model."""
        return len(self.new_offsets)

    @property
    def kept(self) -> int:
        """Number of kept slots."""
        return sum(old is not None for old in self.new_to_old)

    @property
    def added(self) -> int:
        """Number of added slots."""
        return self.n_new - self.kept

    @property
    def dropped(self) -> int:
        """Number of dropped slots."""
        return self.n_old - self.kept


@dataclass(frozen=True)
class ColumnBlock:
    """One block of the input columns of a layer.

    Parameters
    ----------
    width : int
        For a time-dependent block, the number of channels of one time step. For a fixed block
        (``plan`` is ``None``), the total width of the block.
    plan : TemporalPlan or None
        The plan of the time axis the block follows, or ``None`` for a block that does not depend on time.
    """

    width: int
    plan: TemporalPlan | None = None


def _as_timedelta(value: Any, name: str) -> datetime.timedelta:
    """A time offset given as a duration string (``"-6H"``) or as a ``timedelta``."""
    try:
        return frequency_to_timedelta(value)
    except (ValueError, TypeError, AssertionError) as error:
        msg = f"'{name}' has an offset {value!r} that is not a duration such as '6H' or '-1D'."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH) from error


def parse_offsets(offsets: Sequence[Any], name: str = "offsets") -> tuple[datetime.timedelta, ...]:
    """Turn a list of time offsets into a sorted tuple of ``timedelta``.

    Parameters
    ----------
    offsets : Sequence[str | timedelta]
        The offsets, for example ``["-6H", "0H"]``.
    name : str, default "offsets"
        Name of the configuration key the offsets come from, used in error messages.

    Returns
    -------
    tuple[timedelta, ...]
        The offsets, oldest first.

    Raises
    ------
    CheckpointConfigError
        If ``offsets`` is not a non-empty list, an offset is not a duration, or an offset is repeated.
    """
    if isinstance(offsets, str) or not isinstance(offsets, Sequence):
        msg = f"'{name}' must be a list of offsets such as ['-6H', '0H'], got {offsets!r}."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)
    if len(offsets) == 0:
        msg = f"'{name}' must not be empty."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)
    parsed = sorted(_as_timedelta(offset, name) for offset in offsets)
    if len(set(parsed)) != len(parsed):
        msg = f"'{name}' {list(offsets)!r} has a repeated offset."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)
    return tuple(parsed)


def plan_from_offsets(old: Sequence[Any], new: Sequence[Any], name: str = "offsets") -> TemporalPlan:
    """Compare the time offsets of a checkpoint with those of the new model and give a :class:`TemporalPlan`.

    A slot that has the same offset in both is kept, a slot only in the new model is added and a slot only in
    the old model is dropped. Offsets are compared exactly.

    Parameters
    ----------
    old : Sequence[str | timedelta]
        The offsets of the model that produced the checkpoint.
    new : Sequence[str | timedelta]
        The offsets of the new model.
    name : str, default "offsets"
        Name of the axis, used in error messages (``input_offsets`` or ``output_offsets``).

    Returns
    -------
    TemporalPlan
        The plan.

    Raises
    ------
    CheckpointConfigError
        If an offset list is empty, not a list of durations, or has a repeated offset.
    """
    return TemporalPlan(parse_offsets(old, f"old {name}"), parse_offsets(new, f"new {name}"))


def _check_init(init: str) -> None:
    if init not in INIT_MODES:
        msg = f"Unknown init mode {init!r}; allowed: {', '.join(INIT_MODES)}."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)


_T0 = datetime.timedelta(0)


def _row_mix(plan: TemporalPlan, init: InitMode, t0: bool = False) -> Tensor:
    """Weights ``(n_new, n_old)``: new slot ``j`` is ``sum_i mix[j, i] * old slot i``.

    A kept slot copies its old slot. An added slot is zero for ``zero`` and ``random``; for ``nearest`` and
    ``interpolate`` it comes from the old slots around its offset in time (kept or dropped), the nearest one
    beyond the ends. With ``t0`` the offset 0 is one of those points, with zero weights.
    """
    mix = torch.zeros(plan.n_new, plan.n_old, dtype=torch.float64)
    points: list[tuple[datetime.timedelta, int | None]] = [(o, i) for i, o in enumerate(plan.old_offsets)]
    if t0 and _T0 not in plan.old_offsets:
        points = sorted([*points, (_T0, None)], key=lambda point: point[0])
    for j, (offset, old) in enumerate(zip(plan.new_offsets, plan.new_to_old, strict=True)):
        if old is not None:
            mix[j, old] = 1.0
            continue
        if init not in ("nearest", "interpolate") or (t0 and offset == _T0):
            continue
        before = [point for point in points if point[0] < offset]
        after = [point for point in points if point[0] > offset]
        if not after:
            sources = [(before[-1][1], 1.0)]
        elif not before:
            sources = [(after[0][1], 1.0)]
        else:
            (time_a, a), (time_b, b) = before[-1], after[0]
            share_b = (offset - time_a) / (time_b - time_a)
            if init == "interpolate":
                sources = [(a, 1.0 - share_b), (b, share_b)]
            else:  # nearest; the older one at a tie
                sources = [(a, 1.0)] if share_b <= 0.5 else [(b, 1.0)]
        for i, weight in sources:
            if i is not None:  # t0 has zero weights
                mix[j, i] += weight
    return mix


def _mix_slots(mix: Tensor, old: Tensor, like: Tensor) -> Tensor:
    """``out[j] = sum_i mix[j, i] * old[i]``, in float64 on the CPU so that copies are exact."""
    out = torch.einsum("no,o...->n...", mix, old.detach().to("cpu", torch.float64))
    return out.to(device=like.device, dtype=like.dtype)


def _as_old(old: Tensor, like: Tensor) -> Tensor:
    return old.detach().to(device=like.device, dtype=like.dtype)


def _column_widths(blocks: Sequence[ColumnBlock]) -> tuple[int, int]:
    """Total input width of the layer in the old and in the new model."""
    old_width = 0
    new_width = 0
    for block in blocks:
        if block.plan is None:
            old_width += block.width
            new_width += block.width
        else:
            old_width += block.width * block.plan.n_old
            new_width += block.width * block.plan.n_new
    return old_width, new_width


def _check_column_shapes(old_weight: Tensor, new_weight: Tensor, old_width: int, new_width: int) -> None:
    """Refuse weights whose shapes do not fit the blocks and plans."""
    errors = []
    if new_weight.ndim != 2 or old_weight.ndim != 2:
        errors.append(f"weights must be 2-dimensional, got {tuple(old_weight.shape)} and {tuple(new_weight.shape)}")
    else:
        if old_weight.shape[0] != new_weight.shape[0]:
            errors.append(
                f"old and new weights differ in output features: {old_weight.shape[0]} vs {new_weight.shape[0]}",
            )
        if old_weight.shape[1] != old_width:
            errors.append(f"old weight has {old_weight.shape[1]} input columns, the plan implies {old_width}")
        if new_weight.shape[1] != new_width:
            errors.append(f"new weight has {new_weight.shape[1]} input columns, the plan implies {new_width}")
    if errors:
        msg = "The weights do not match the temporal plan."
        raise CheckpointValidationError(msg, validation_errors=errors)


def transplant_columns(new_weight: Tensor, old_weight: Tensor, blocks: Sequence[ColumnBlock]) -> Tensor:
    """Rebuild the weight of a linear layer whose input columns depend on the number of time steps.

    The columns of the layer are the concatenation of ``blocks``. A time-dependent block holds ``T`` groups of
    ``width`` columns, time-major; kept groups are moved to their new place, dropped groups are left out and
    added groups are zero, so that on the kept steps the new layer gives what the old one did. A fixed block is
    copied.

    Parameters
    ----------
    new_weight : Tensor
        Weight of the new layer, shape ``(out, in_new)``. It is not modified; only its shape, device and dtype
        are used.
    old_weight : Tensor
        Weight of the checkpoint layer, shape ``(out, in_old)``.
    blocks : Sequence[ColumnBlock]
        The column blocks, in order.

    Returns
    -------
    Tensor
        The rebuilt weight, shape ``(out, in_new)``.

    Raises
    ------
    CheckpointValidationError
        If the shapes of the weights do not match the blocks and plans (for example, when the old model
        was not trained with the number of slots the plan implies).
    """
    old_width, new_width = _column_widths(blocks)
    _check_column_shapes(old_weight, new_weight, old_width, new_width)

    old_weight = _as_old(old_weight, new_weight)
    out = torch.zeros_like(new_weight, requires_grad=False)
    old_at = new_at = 0
    for block in blocks:
        width = block.width
        if block.plan is None:
            out[:, new_at : new_at + width] = old_weight[:, old_at : old_at + width]
            old_at, new_at = old_at + width, new_at + width
            continue
        for new_slot, old_slot in enumerate(block.plan.new_to_old):
            if old_slot is not None:
                out[:, new_at + new_slot * width : new_at + (new_slot + 1) * width] = old_weight[
                    :,
                    old_at + old_slot * width : old_at + (old_slot + 1) * width,
                ]
        old_at += width * block.plan.n_old
        new_at += width * block.plan.n_new
    return out


def _check_row_shapes(
    new_weight: Tensor,
    new_bias: Tensor | None,
    old_weight: Tensor,
    old_bias: Tensor | None,
    plan: TemporalPlan,
    channels: int,
    t0_channels: Sequence[int],
) -> None:
    """Refuse weights, biases and ``t0_channels`` that do not fit the plan and ``channels``."""
    errors = []
    if new_weight.ndim != 2 or old_weight.ndim != 2:
        errors.append(f"weights must be 2-dimensional, got {tuple(old_weight.shape)} and {tuple(new_weight.shape)}")
    else:
        if old_weight.shape[0] != plan.n_old * channels:
            errors.append(f"old weight has {old_weight.shape[0]} output rows, the plan implies {plan.n_old * channels}")
        if new_weight.shape[0] != plan.n_new * channels:
            errors.append(f"new weight has {new_weight.shape[0]} output rows, the plan implies {plan.n_new * channels}")
        if old_weight.shape[1] != new_weight.shape[1]:
            errors.append(
                f"old and new weights differ in input features: {old_weight.shape[1]} vs {new_weight.shape[1]}",
            )
    if (new_bias is None) != (old_bias is None):
        errors.append("only one of the old and new layers has a bias")
    if any(not 0 <= channel < channels for channel in t0_channels):
        errors.append(f"t0_channels {list(t0_channels)} are not all in 0 .. {channels - 1}")
    if errors:
        msg = "The weights do not match the temporal plan."
        raise CheckpointValidationError(msg, validation_errors=errors)


def transplant_rows(
    new_weight: Tensor,
    new_bias: Tensor | None,
    old_weight: Tensor,
    old_bias: Tensor | None,
    plan: TemporalPlan,
    channels: int,
    init: InitMode = "zero",
    t0_channels: Sequence[int] = (),
) -> tuple[Tensor, Tensor | None]:
    """Rebuild the weight and bias of a linear layer whose output depends on the number of time steps.

    The output features of the layer are ``T`` groups of ``channels`` features, time-major, as the decoder
    output is. Kept slots are copied, dropped slots are removed and added slots (new lead times) start as set
    by ``init``.

    Parameters
    ----------
    new_weight : Tensor
        Weight of the new layer, shape ``(n_new * channels, in)``. It is not modified.
    new_bias : Tensor or None
        Bias of the new layer, shape ``(n_new * channels,)``, or ``None``.
    old_weight : Tensor
        Weight of the checkpoint layer, shape ``(n_old * channels, in)``.
    old_bias : Tensor or None
        Bias of the checkpoint layer, or ``None``.
    plan : TemporalPlan
        The plan of the output time axis.
    channels : int
        Number of output channels of one time step.
    init : {"zero", "interpolate", "nearest", "random"}, default "zero"
        Start of the added slots: zero, a linear interpolation in time of the old slots around it (the nearest
        one beyond the ends), a copy of the nearest old slot in time (the older one at a tie), or the fresh
        initialisation of the new layer.
    t0_channels : Sequence[int], default ()
        The channels that predict the change since t0. For these, ``nearest`` and ``interpolate`` count the
        offset 0 as an old slot with zero weights and bias.

    Returns
    -------
    tuple[Tensor, Tensor | None]
        The rebuilt weight and bias.

    Raises
    ------
    CheckpointConfigError
        If ``init`` is unknown.
    CheckpointValidationError
        If the shapes do not match the plan and ``channels``, only one of the two layers has a bias, or a
        ``t0_channels`` entry is not a channel.
    """
    _check_init(init)
    _check_row_shapes(new_weight, new_bias, old_weight, old_bias, plan, channels, t0_channels)

    plain = _row_mix(plan, init)
    with_t0 = _row_mix(plan, init, t0=True)
    anchored = list(t0_channels)
    added = [j for j, old in enumerate(plan.new_to_old) if old is None]

    def rebuild(new: Tensor, old: Tensor) -> Tensor:
        slots_new = new.detach().reshape(plan.n_new, channels, *new.shape[1:])
        slots_old = _as_old(old, new).reshape(plan.n_old, channels, *old.shape[1:])
        out = _mix_slots(plain, slots_old, like=slots_new)
        if anchored:
            out[:, anchored] = _mix_slots(with_t0, slots_old[:, anchored], like=slots_new)
        if init == "random" and added:
            out[added] = slots_new[added]
        return out.reshape(new.shape)

    weight = rebuild(new_weight, old_weight)
    bias = rebuild(new_bias, old_bias) if new_bias is not None else None
    return weight, bias


# --------------------------------------------------------------------------- the layers of a model

_SUPPORTED_MODEL = "AnemoiModelEncProcDec"
_GRAPH_MODEL_PATHS = ("model.model", "model", "")


@dataclass(frozen=True)
class _Layer:
    """A linear layer of the graph model whose weights depend on the number of time steps."""

    path: str
    kind: Literal["columns", "rows"]
    blocks: tuple[ColumnBlock, ...] = ()
    plan: TemporalPlan | None = None
    channels: int = 0
    t0_channels: tuple[int, ...] = ()


def _unsupported(msg: str) -> CheckpointConfigError:
    return CheckpointConfigError(f"TemporalModifier: {msg}", config_path=_CONFIG_PATH)


def _find_graph_model(model: nn.Module) -> tuple[nn.Module, str]:
    """Find the graph model below ``context.model`` and the prefix of its state-dict keys.

    The model is the LightningModule in a training run (the graph model is at ``model.model``), or the
    interface or the graph model itself.
    """
    for path in _GRAPH_MODEL_PATHS:
        try:
            candidate = model.get_submodule(path)
        except AttributeError:
            continue
        if hasattr(candidate, "decoders_target_input"):
            return candidate, f"{path}." if path else ""
    msg = "no graph model found at model.model, model or on the context model itself."
    raise _unsupported(msg)


def _check_supported(graph: nn.Module, datasets: list[str]) -> None:
    """Refuse the model variants and datasets whose layout is not known."""
    name = type(graph).__name__
    if name != _SUPPORTED_MODEL:
        msg = f"model class {name} is not supported, only {_SUPPORTED_MODEL}."
        raise _unsupported(msg)
    static = getattr(graph, "is_dataset_static", {})
    tabular = [d for d in datasets if not static.get(d, True)]
    if tabular:
        msg = f"datasets {tabular} are tabular (a single time step per node); only gridded datasets are supported."
        raise _unsupported(msg)


def _get(node: Any, key: str) -> Any:
    """``node[key]`` for a config node (dict, DictConfig) or ``node.key`` for an object; None when absent."""
    if node is None:
        return None
    if hasattr(node, "get"):
        try:
            return node.get(key)
        except (KeyError, AttributeError, TypeError, OmegaConfBaseException):
            return None
    return getattr(node, key, None)


def offsets_from_task_config(task: Any) -> tuple[list[Any], list[Any]] | None:
    """The input and output offsets that the config of a task defines, or ``None`` if it defines none.

    The ``OffsetForecaster`` lists them (``input_offsets`` / ``output_offsets``). The ``Forecaster`` is the
    special case of evenly spaced ones, that this function writes out as the ``Forecaster`` does: with
    ``timestep`` ``6H``, ``multistep_input`` 2 and ``multistep_output`` 1 the input offsets are ``-6H, 0H`` and
    the output offset is ``6H``.
    """
    input_offsets = _get(task, "input_offsets")
    output_offsets = _get(task, "output_offsets")
    if input_offsets is not None and output_offsets is not None:
        return list(input_offsets), list(output_offsets)
    steps_in = _get(task, "multistep_input")
    steps_out = _get(task, "multistep_output")
    timestep = _get(task, "timestep")
    if steps_in is None or steps_out is None or timestep is None:
        return None
    timestep = _as_timedelta(timestep, "timestep")
    return [-i * timestep for i in range(int(steps_in))], [(i + 1) * timestep for i in range(int(steps_out))]


def checkpoint_offsets(checkpoint_data: Mapping[str, Any]) -> tuple[list[Any], list[Any], str] | None:
    """The input and output offsets of the model that produced a checkpoint, and where they were found.

    Looked up in the task config saved in the checkpoint (``hyper_parameters.config.task``), then in the
    config of older checkpoints (``training.multistep_input`` with ``data.timestep``), then in the explicit
    offsets of the inference metadata. ``None`` when the checkpoint holds none of them.
    """
    hyper_parameters = _get(checkpoint_data, "hyper_parameters")
    config = _get(hyper_parameters, "config")

    found = offsets_from_task_config(_get(config, "task"))
    if found is not None:
        return *found, "hyper_parameters.config.task"

    training = _get(config, "training")
    timestep = _get(_get(config, "data"), "timestep")
    if _get(training, "multistep_input") is not None and timestep is not None:
        legacy = {
            "multistep_input": _get(training, "multistep_input"),
            "multistep_output": _get(training, "multistep_output") or 1,
            "timestep": timestep,
        }
        return *offsets_from_task_config(legacy), "hyper_parameters.config.training"

    inference = _get(_get(hyper_parameters, "metadata"), "metadata_inference")
    candidates = [
        _get(inference, "timesteps"),
        *(_get(_get(inference, name), "timesteps") for name in _datasets(inference)),
    ]
    for node in candidates:
        if _get(node, "input_offsets") is not None and _get(node, "output_offsets") is not None:
            return list(node["input_offsets"]), list(node["output_offsets"]), "metadata_inference timesteps"
    return None


def _datasets(inference: Any) -> list[str]:
    names = _get(inference, "dataset_names")
    return list(names) if names is not None else []


def _task_offsets(model: nn.Module) -> tuple[list[datetime.timedelta], list[datetime.timedelta]]:
    """The input and output offsets of the task of the new model."""
    task = getattr(model, "task", None)
    if task is None or not hasattr(task, "get_input_offsets"):
        msg = (
            "the model has no task, so the offsets of the new model are not known. The modifier runs in a "
            "training run, where the LightningModule has the task."
        )
        raise _unsupported(msg)
    return list(task.get_input_offsets()), list(task.get_output_offsets())


def _axis_plans(
    graph: nn.Module,
    datasets: list[str],
    old: Mapping[str, Sequence[Any]],
    new: Mapping[str, Sequence[Any]],
) -> dict[str, TemporalPlan]:
    """The plan of each time axis, ``input`` and ``output``, checked against the steps of the datasets.

    ``old`` and ``new`` hold the offsets of the checkpoint and of the new model by axis.
    """
    plans = {axis: plan_from_offsets(old[axis], new[axis], name=f"{axis}_offsets") for axis in ("input", "output")}
    for axis, steps in (("input", graph.n_step_input), ("output", graph.n_step_output)):
        plan = plans[axis]
        for dataset in datasets:
            if plan.n_new != steps[dataset]:
                msg = (
                    f"the task has {plan.n_new} {axis} offset(s) but the new model has {steps[dataset]} {axis} "
                    f"step(s) for dataset '{dataset}'. Select the datasets with the same number of steps with the "
                    "'datasets' option."
                )
                raise _unsupported(msg)
    if plans["input"].kept == 0:
        msg = (
            f"the input offsets of the checkpoint {_strings(plans['input'].old_offsets)} and of the new model "
            f"{_strings(plans['input'].new_offsets)} have none in common, so every input-step weight would start "
            "at zero. Check the offsets of the checkpoint, or give them with 'old_input_offsets'."
        )
        raise _unsupported(msg)
    return plans


def _strings(offsets: Sequence[datetime.timedelta]) -> list[str]:
    return [frequency_to_string(offset) for offset in offsets]


def _dataset_input_blocks(graph: nn.Module, dataset: str, plans: Mapping[str, TemporalPlan]) -> list[ColumnBlock]:
    """Blocks of the assembled encoder input of one dataset: the time steps, then the fixed rest."""
    channels = graph.num_input_channels[dataset]
    rest = graph.input_dim[dataset] - graph.n_step_input[dataset] * channels
    blocks = [ColumnBlock(channels, plans["input"])]
    return [*blocks, ColumnBlock(rest)] if rest else blocks


def _encoder_input_blocks(
    graph: nn.Module,
    encoder: str,
    plans: Mapping[str, TemporalPlan],
    dataset: str | None = None,
) -> list[ColumnBlock]:
    """Blocks of the input of the encoder mapper: all the source datasets side by side for ``concat_channels``."""
    sources = graph.encoder2datasets[encoder]
    if str(graph.encoder_fusing_strategy[encoder]) == "concat_channels":
        return [block for source in sources for block in _dataset_input_blocks(graph, source, plans)]
    shapes = {(graph.num_input_channels[d], graph.n_step_input[d], graph.input_dim[d]) for d in sources}
    if len(shapes) > 1:
        msg = f"the source datasets of encoder '{encoder}' share one embedding but differ in input layout."
        raise _unsupported(msg)
    return _dataset_input_blocks(graph, dataset or sources[0], plans)


def _encoder_layers(graph: nn.Module, encoder: str, plans: Mapping[str, TemporalPlan]) -> list[_Layer]:
    if str(graph.encoder_fusing_strategy[encoder]) == "sequential":
        return [
            _Layer(f"encoder_src_projection.{encoder}.{d}", "columns", tuple(_dataset_input_blocks(graph, d, plans)))
            for d in graph.encoder2datasets[encoder]
        ]
    return [_Layer(f"encoder.{encoder}.emb_nodes_src", "columns", tuple(_encoder_input_blocks(graph, encoder, plans)))]


def _target_feature_blocks(
    graph: nn.Module,
    decoder: str,
    dataset: str,
    plans: Mapping[str, TemporalPlan],
) -> list[ColumnBlock]:
    """Blocks of the decoder target input, one per ``decoders_target_input`` feature, in order."""
    forcings = graph.num_input_channels_forcings[dataset]
    prognostics = graph.num_input_channels_prognostic[dataset]
    blocks: list[ColumnBlock] = []
    for feature in graph.decoders_target_input[decoder].features:
        if feature.name == "forcings":
            blocks.append(ColumnBlock(forcings, plans["input"]))
        elif feature.name == "target_forcings":
            blocks.append(ColumnBlock(forcings, plans["output"]))
        elif feature.name == "prognostics":
            blocks.append(ColumnBlock(prognostics, plans["input"]))
        elif feature.name == "encoded_data":
            blocks.extend(_encoded_data_blocks(graph, feature, dataset, plans))
        elif feature.name in ("coordinates", "trainable_parameters"):
            blocks.append(ColumnBlock(feature.dim))
        else:
            msg = f"decoder '{decoder}' has the unknown target feature '{feature.name}'."
            raise _unsupported(msg)
    return blocks


def _encoded_data_blocks(
    graph: nn.Module,
    feature: Any,
    dataset: str,
    plans: Mapping[str, TemporalPlan],
) -> list[ColumnBlock]:
    """Blocks of the ``encoded_data`` target feature: the encoder input, or a fixed latent."""
    encoder = graph.dataset2encoder[dataset]
    latent = getattr(graph, "encoder_src_latent_dim", {}).get(encoder)
    if latent is not None and not graph._encoder_projects_sources(encoder):
        return [ColumnBlock(feature.dim)]
    return _encoder_input_blocks(graph, encoder, plans, dataset)


def _t0_channels(graph: nn.Module, decoder: str) -> tuple[int, ...]:
    """The output channels of ``decoder`` that predict the change since t0.

    Those are the prognostic outputs of a dataset whose residual connection adds the same t0 state to every
    output step: every residual except a ``SkipConnection`` with ``step: matching``.
    """
    residual = getattr(graph, "residual", {})
    found = set()
    for dataset in graph.decoder2datasets[decoder]:
        if dataset in residual and not getattr(residual[dataset], "pairs_output_steps", False):
            found.add(tuple(int(i) for i in graph._internal_output_idx[dataset]))
        else:
            found.add(())
    if len(found) > 1:
        msg = (
            f"the datasets of decoder '{decoder}' share one output layer but differ in their prognostic "
            "outputs or residual connection."
        )
        raise _unsupported(msg)
    return found.pop()


def _decoder_layers(graph: nn.Module, decoder: str, plans: Mapping[str, TemporalPlan]) -> list[_Layer]:
    datasets = graph.decoder2datasets[decoder]
    lead = datasets[0]
    reference = tuple(_target_feature_blocks(graph, decoder, lead, plans))
    for dataset in datasets[1:]:
        if tuple(_target_feature_blocks(graph, decoder, dataset, plans)) != reference:
            msg = f"the datasets of decoder '{decoder}' share one layer but differ in their target layout."
            raise _unsupported(msg)
    return [
        _Layer(f"decoder.{decoder}.emb_nodes_dst", "columns", reference),
        _Layer(
            f"decoder.{decoder}.node_data_extractor.1",
            "rows",
            plan=plans["output"],
            channels=graph.num_output_channels[lead],
            t0_channels=_t0_channels(graph, decoder),
        ),
    ]


def _select_datasets(graph: nn.Module, datasets: Sequence[str] | None) -> list[str]:
    """The datasets to process; an encoder or decoder is processed with all its datasets or not at all."""
    known = list(dict.fromkeys([*graph.dataset2encoder, *graph.dataset2decoder]))
    selected = known if datasets is None else list(datasets)
    unknown = [d for d in selected if d not in known]
    if unknown:
        msg = f"unknown datasets {unknown}; the model has {known}."
        raise _unsupported(msg)
    for routing, groups, label in (
        (graph.dataset2encoder, graph.encoder2datasets, "encoder"),
        (graph.dataset2decoder, graph.decoder2datasets, "decoder"),
    ):
        for dataset in selected:
            name = routing.get(dataset)
            missing = [d for d in groups.get(name, []) if d not in selected]
            if missing:
                msg = f"the {label} '{name}' of '{dataset}' is shared with {missing}; select them as well."
                raise _unsupported(msg)
    return selected


def _collect_layers(graph: nn.Module, datasets: list[str], plans: Mapping[str, TemporalPlan]) -> list[_Layer]:
    """The layers to transplant for ``datasets``, each encoder and decoder once, and check they are linear."""
    encoders = list(dict.fromkeys(graph.dataset2encoder[d] for d in datasets if d in graph.dataset2encoder))
    decoders = list(dict.fromkeys(graph.dataset2decoder[d] for d in datasets if d in graph.dataset2decoder))
    layers = [layer for encoder in encoders for layer in _encoder_layers(graph, encoder, plans)]
    layers += [layer for decoder in decoders for layer in _decoder_layers(graph, decoder, plans)]
    for layer in layers:
        try:
            module = graph.get_submodule(layer.path)
        except AttributeError as err:
            msg = f"the model has no layer '{layer.path}'."
            raise _unsupported(msg) from err
        if not isinstance(module, nn.Linear):
            msg = (
                f"'{layer.path}' is a {type(module).__name__}, not a linear layer. Mappers that embed through "
                "an MLP (GNN) are not supported."
            )
            raise _unsupported(msg)
    return layers


# --------------------------------------------------------------------------- the modifier


@dataclass(frozen=True)
class _Rebuilt:
    """A layer rebuilt from the checkpoint, not yet written to the model."""

    key: str
    module: nn.Linear
    weight: Tensor
    bias: Tensor | None


class TemporalModifier(ModelModifier):
    """Transfer a checkpoint to a model with other time offsets of the input or output.

    Runs after a loading stage such as ``transfer_learning``, which leaves the layers that depend on the number
    of steps at their fresh initialisation. The new offsets are those of the task of the run, the old ones are
    read from the task config of the checkpoint; see the module docstring for what is rebuilt and how.

    Parameters
    ----------
    init : {"zero", "interpolate", "nearest", "random"}, default "zero"
        How new lead times (added rows of the output layer) start. Added input columns always start at zero.
    old_input_offsets : list[str], optional
        The input offsets of the checkpoint (for example ``["-6H", "0H"]``). Overrides what is read from the
        checkpoint, and is needed for a checkpoint that carries none.
    old_output_offsets : list[str], optional
        The output offsets of the checkpoint (for example ``["6H"]``); as ``old_input_offsets``.
    datasets : list[str], optional
        Only process these datasets (all by default). An encoder or decoder shared with another dataset is
        processed with all its datasets, so those must be listed too.
    strict : bool, default True
        Raise when the checkpoint lacks the weights of a layer; if False, warn and leave that layer alone.
        A shape that does not fit the offsets is always an error.
    """

    def __init__(
        self,
        init: InitMode = "zero",
        old_input_offsets: Sequence[str] | None = None,
        old_output_offsets: Sequence[str] | None = None,
        datasets: Sequence[str] | None = None,
        strict: bool = True,
    ) -> None:
        _check_init(init)
        for name, offsets in (("old_input_offsets", old_input_offsets), ("old_output_offsets", old_output_offsets)):
            if offsets is not None:
                parse_offsets(offsets, name=name)
        self.init = init
        self.old_input_offsets = None if old_input_offsets is None else list(old_input_offsets)
        self.old_output_offsets = None if old_output_offsets is None else list(old_output_offsets)
        self.datasets = None if datasets is None else list(datasets)
        self.strict = strict

    def _old_offsets(self, checkpoint_data: Mapping[str, Any]) -> tuple[list[Any], list[Any], str]:
        """The offsets of the checkpoint: the options where given, the rest from the checkpoint."""
        if self.old_input_offsets is not None and self.old_output_offsets is not None:
            return self.old_input_offsets, self.old_output_offsets, "options"
        found = checkpoint_offsets(checkpoint_data)
        if found is None:
            msg = (
                "the checkpoint does not say which time offsets its model had (no task config and no offsets in "
                "its metadata). Give them with the options 'old_input_offsets' and 'old_output_offsets'."
            )
            raise _unsupported(msg)
        found_input, found_output, source = found
        if self.old_input_offsets is not None:
            source += " and old_input_offsets"
        elif self.old_output_offsets is not None:
            source += " and old_output_offsets"
        return (
            self.old_input_offsets if self.old_input_offsets is not None else found_input,
            self.old_output_offsets if self.old_output_offsets is not None else found_output,
            source,
        )

    def process(self, context: CheckpointContext) -> CheckpointContext:
        """Rebuild the time-dependent layers of ``context.model`` from ``context.checkpoint_data``.

        Parameters
        ----------
        context : CheckpointContext
            Pipeline context with the model and the checkpoint data.

        Returns
        -------
        CheckpointContext
            The same context, with the layers rewritten in place and ``modifiers_applied`` updated.
            Layers this modifier recovered are removed from ``skipped_params``.

        Raises
        ------
        CheckpointConfigError
            If there is no model, task or checkpoint data on the context, the model is not supported, or the
            offsets of the checkpoint are unknown or have no input offset in common with the new model.
        CheckpointValidationError
            If the checkpoint shapes do not fit the offsets, or (``strict``) the checkpoint lacks a layer.
        """
        from anemoi.training.checkpoint.formats import extract_state_dict
        from anemoi.training.checkpoint.loading.base import LoadingStrategy

        LoadingStrategy._abort_if_source_deferred(context)
        if context.model is None:
            msg = "TemporalModifier needs a model on the context, but context.model is None."
            raise _unsupported(msg)
        if context.checkpoint_data is None:
            msg = (
                "TemporalModifier moves weights from the checkpoint, but the context has no checkpoint data. "
                "It cannot be used when resuming (the weights come from Lightning and must already fit)."
            )
            raise _unsupported(msg)

        graph, prefix = _find_graph_model(context.model)
        datasets = _select_datasets(graph, self.datasets)
        _check_supported(graph, datasets)

        old_input, old_output, source = self._old_offsets(context.checkpoint_data)
        new_input, new_output = _task_offsets(context.model)
        plans = _axis_plans(
            graph,
            datasets,
            {"input": old_input, "output": old_output},
            {"input": new_input, "output": new_output},
        )
        LOGGER.info(
            "Temporal transfer: input offsets %s -> %s, output offsets %s -> %s (checkpoint offsets from %s, init %s)",
            _strings(plans["input"].old_offsets),
            _strings(plans["input"].new_offsets),
            _strings(plans["output"].old_offsets),
            _strings(plans["output"].new_offsets),
            source,
            self.init,
        )

        layers = _collect_layers(graph, datasets, plans)
        state = extract_state_dict(context.checkpoint_data)

        rebuilt = [item for layer in layers if (item := self._rebuild(layer, graph, prefix, state))]
        if not rebuilt:
            msg = "no layer could be rebuilt from the checkpoint, nothing was transferred."
            raise _unsupported(msg)

        with torch.no_grad():
            for item in rebuilt:
                item.module.weight.copy_(item.weight)
                if item.bias is not None:
                    item.module.bias.copy_(item.bias)
                LOGGER.info("Temporal transfer: rebuilt %s", item.key)

        self._record(context, datasets, rebuilt, plans, source)
        return context

    def _rebuild(self, layer: _Layer, graph: nn.Module, prefix: str, state: Mapping[str, Any]) -> _Rebuilt | None:
        """Rebuild one layer, or return None when ``strict`` is off and the checkpoint lacks it."""
        key = f"{prefix}{layer.path}"
        module = graph.get_submodule(layer.path)
        old_weight = state.get(f"{key}.weight")
        old_bias = state.get(f"{key}.bias") if module.bias is not None else None
        if old_weight is None or (module.bias is not None and old_bias is None):
            msg = f"the checkpoint has no weights for '{key}'."
            if self.strict:
                raise CheckpointValidationError(msg)
            LOGGER.warning("TemporalModifier: %s Leaving the layer as it is (strict=False).", msg)
            return None

        if layer.kind == "columns":
            weight = transplant_columns(module.weight, old_weight, layer.blocks)
            bias = self._copy_bias(module, old_bias)
        else:
            weight, bias = transplant_rows(
                module.weight,
                module.bias,
                old_weight,
                old_bias,
                layer.plan,
                layer.channels,
                self.init,
                layer.t0_channels,
            )
            if layer.t0_channels:
                LOGGER.info(
                    "Temporal transfer: t0 point for %d prognostic output channels of %s",
                    len(layer.t0_channels),
                    key,
                )
        return _Rebuilt(key, module, weight, bias)

    @staticmethod
    def _copy_bias(module: nn.Linear, old_bias: Tensor | None) -> Tensor | None:
        """The bias of a layer whose output does not depend on time is the checkpoint's, as is."""
        if module.bias is None or old_bias is None:
            return None
        if old_bias.shape != module.bias.shape:
            msg = f"the checkpoint bias has shape {tuple(old_bias.shape)}, the model's {tuple(module.bias.shape)}."
            raise CheckpointValidationError(msg)
        return old_bias.detach().to(device=module.bias.device, dtype=module.bias.dtype).clone()

    def _record(
        self,
        context: CheckpointContext,
        datasets: list[str],
        rebuilt: list[_Rebuilt],
        plans: Mapping[str, TemporalPlan],
        source: str,
    ) -> None:
        """Note what was done in the metadata and drop the recovered layers from ``skipped_params``."""
        skipped = context.metadata.get("skipped_params")
        transferred = context.metadata.get("transferred_params")
        for item in rebuilt:
            for name in (f"{item.key}.weight", f"{item.key}.bias"):
                if isinstance(skipped, dict):
                    skipped.pop(name, None)
                if isinstance(transferred, list) and name not in transferred:
                    transferred.append(name)

        context.metadata.setdefault("modifiers_applied", []).append(
            {
                "type": "temporal",
                "init": self.init,
                "offsets_source": source,
                "input_offsets": {
                    "old": _strings(plans["input"].old_offsets),
                    "new": _strings(plans["input"].new_offsets),
                },
                "output_offsets": {
                    "old": _strings(plans["output"].old_offsets),
                    "new": _strings(plans["output"].new_offsets),
                },
                "datasets": datasets,
                "layers": [item.key for item in rebuilt],
            },
        )
