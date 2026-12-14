# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Transfer learning across a change of the multistep input / output.

The weights that depend on the number of time steps are linear layers whose input columns (or output rows)
are laid out time-major: ``T`` consecutive groups of ``V`` per-step channels, the oldest step first
(the input offsets are sorted ascending, so the newest step, offset 0, is last). A checkpoint trained with
``T_old`` steps can start a model with ``T_new`` steps by moving the per-step groups of those layers.

This module holds the pure tensor core of that move; it knows nothing about the model:

- :func:`parse_tokens` turns a list of ``keep`` / ``add`` / ``drop`` tokens (also ``k`` / ``a`` / ``d``)
  into a :class:`TemporalPlan`;
- :func:`transplant_columns` rebuilds the weight of a layer whose input is a concatenation of blocks, some of
  which are time-dependent (:class:`ColumnBlock`);
- :func:`transplant_rows` rebuilds the weight and bias of a layer whose output is time-dependent.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from anemoi.training.checkpoint.exceptions import CheckpointConfigError, CheckpointValidationError

if TYPE_CHECKING:
    from torch import Tensor

LOGGER = logging.getLogger(__name__)

_CONFIG_PATH = "training.checkpoint.modifiers"

KEEP = "keep"
ADD = "add"
DROP = "drop"

_TOKEN_ALIASES: dict[str, str] = {
    "k": KEEP,
    "keep": KEEP,
    "a": ADD,
    "add": ADD,
    "d": DROP,
    "drop": DROP,
}

INIT_MODES = ("zero", "interpolate", "random")
InitMode = Literal["zero", "interpolate", "random"]

TimeAxis = Literal["input", "output"]


@dataclass(frozen=True)
class TemporalPlan:
    """How the time slots of a layer move from the old model to the new one.

    Parameters
    ----------
    tokens : tuple[str, ...]
        The normalised tokens (``keep`` / ``add`` / ``drop``), oldest slot first.
    new_to_old : tuple[int | None, ...]
        For each new slot, the index of the old slot it takes its weights from, or ``None`` for an added slot.
    n_old : int
        Number of slots of the old model (``keep`` plus ``drop`` tokens).
    """

    tokens: tuple[str, ...]
    new_to_old: tuple[int | None, ...]
    n_old: int

    @property
    def n_new(self) -> int:
        """Number of slots of the new model (``keep`` plus ``add`` tokens)."""
        return len(self.new_to_old)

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
        (``axis`` is ``None``), the total width of the block.
    axis : {"input", "output"} or None
        The time axis the block follows (the plan to apply), or ``None`` for a block that does not depend on time.
    """

    width: int
    axis: TimeAxis | None = None


def parse_tokens(tokens: Sequence[str], name: str = "tokens") -> TemporalPlan:
    """Turn a list of ``keep`` / ``add`` / ``drop`` tokens into a :class:`TemporalPlan`.

    The tokens describe the move of the time slots from the old model to the new one, oldest slot first.
    ``keep`` takes the next old slot over as the next new slot, ``drop`` skips the next old slot, and ``add``
    inserts a new slot that has no old counterpart. Each token is a word or its first letter, in any case.

    Parameters
    ----------
    tokens : Sequence[str]
        The tokens, for example ``["add", "keep", "keep"]`` (or ``["a", "k", "k"]``) to go from two to three
        slots by adding an older one.
    name : str, default "tokens"
        Name of the configuration key the tokens come from, used in error messages.

    Returns
    -------
    TemporalPlan
        The plan.

    Raises
    ------
    CheckpointConfigError
        If ``tokens`` is not a non-empty list, a token is unknown, or no token is ``keep``.
    """
    if isinstance(tokens, str) or not isinstance(tokens, Sequence):
        msg = f"'{name}' must be a list of tokens (keep/add/drop or k/a/d), got {tokens!r}."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)
    if len(tokens) == 0:
        msg = f"'{name}' must not be empty."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)

    normalised: list[str] = []
    for token in tokens:
        key = token.strip().lower() if isinstance(token, str) else None
        if key not in _TOKEN_ALIASES:
            msg = f"'{name}' has an unknown token {token!r}; allowed: keep/k, add/a, drop/d."
            raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)
        normalised.append(_TOKEN_ALIASES[key])

    if KEEP not in normalised:
        msg = (
            f"'{name}' {list(tokens)!r} keeps no slot. At least one 'keep' is needed to transfer anything; "
            "replacing every slot is not a transfer."
        )
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)

    new_to_old: list[int | None] = []
    n_old = 0
    for token in normalised:
        if token == KEEP:
            new_to_old.append(n_old)
            n_old += 1
        elif token == DROP:
            n_old += 1
        else:
            new_to_old.append(None)

    return TemporalPlan(tokens=tuple(normalised), new_to_old=tuple(new_to_old), n_old=n_old)


def _check_init(init: str) -> None:
    if init not in INIT_MODES:
        msg = f"Unknown init mode {init!r}; allowed: {', '.join(INIT_MODES)}."
        raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)


def _interpolation_sources(plan: TemporalPlan) -> list[tuple[int, int, float]]:
    """For each new slot, the old slots to interpolate between and the weight of the second one.

    A kept slot uses its own old slot. An added slot between two kept slots mixes their old slots linearly in
    the slot index; an added slot beyond the first or last kept slot copies the nearest kept one.
    """
    kept_new = [i for i, old in enumerate(plan.new_to_old) if old is not None]
    sources: list[tuple[int, int, float]] = []
    for i, old in enumerate(plan.new_to_old):
        if old is not None:
            sources.append((old, old, 0.0))
            continue
        left = max((k for k in kept_new if k < i), default=None)
        right = min((k for k in kept_new if k > i), default=None)
        if left is not None and right is not None:
            t = (i - left) / (right - left)
            sources.append((plan.new_to_old[left], plan.new_to_old[right], t))
        else:
            nearest = left if left is not None else right
            sources.append((plan.new_to_old[nearest], plan.new_to_old[nearest], 0.0))
    return sources


def _fill_slots(new: Tensor, old: Tensor, plan: TemporalPlan, init: InitMode) -> Tensor:
    """Build the new slot-major tensor ``(n_new, ...)`` from the old one ``(n_old, ...)``.

    ``new`` supplies the freshly initialised values that ``init="random"`` leaves in the added slots.
    """
    out = torch.zeros_like(new) if init != "random" else new.clone()
    sources = _interpolation_sources(plan)
    for i, (old_a, old_b, t) in enumerate(sources):
        if plan.new_to_old[i] is not None:
            out[i] = old[old_a]
        elif init == "interpolate":
            out[i] = (1.0 - t) * old[old_a] + t * old[old_b]
    return out


def _as_old(old: Tensor, like: Tensor) -> Tensor:
    return old.detach().to(device=like.device, dtype=like.dtype)


def _column_widths(blocks: Sequence[ColumnBlock], plans: Mapping[str, TemporalPlan]) -> tuple[int, int]:
    """Total input width of the layer in the old and in the new model."""
    old_width = 0
    new_width = 0
    for block in blocks:
        if block.axis is None:
            old_width += block.width
            new_width += block.width
            continue
        if block.axis not in plans:
            msg = f"No plan for the '{block.axis}' time axis, needed by a block of width {block.width}."
            raise CheckpointConfigError(msg, config_path=_CONFIG_PATH)
        old_width += block.width * plans[block.axis].n_old
        new_width += block.width * plans[block.axis].n_new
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


def transplant_columns(
    new_weight: Tensor,
    old_weight: Tensor,
    blocks: Sequence[ColumnBlock],
    plans: Mapping[str, TemporalPlan],
    init: InitMode = "zero",
) -> Tensor:
    """Rebuild the weight of a linear layer whose input columns depend on the number of time steps.

    The columns of the layer are the concatenation of ``blocks``. A time-dependent block holds ``T`` groups of
    ``width`` columns, time-major; it is rebuilt following the plan of its time axis. A fixed block is copied.

    Parameters
    ----------
    new_weight : Tensor
        Weight of the new layer, shape ``(out, in_new)``. It is not modified; its values stay in the added
        slots when ``init`` is ``"random"``.
    old_weight : Tensor
        Weight of the checkpoint layer, shape ``(out, in_old)``.
    blocks : Sequence[ColumnBlock]
        The column blocks, in order.
    plans : Mapping[str, TemporalPlan]
        The plan per time axis (``"input"`` / ``"output"``), at least for the axes the blocks use.
    init : {"zero", "interpolate", "random"}, default "zero"
        Values of the added slots: zeros (the new input then has no effect on the output), a linear
        interpolation of the neighbouring kept slots (the nearest one at the ends) with all the
        time-dependent blocks rescaled by ``T_old / T_new``, or the fresh initialisation of ``new_weight``.

    Returns
    -------
    Tensor
        The rebuilt weight, shape ``(out, in_new)``.

    Raises
    ------
    CheckpointConfigError
        If ``init`` is unknown or a block needs a plan that is missing.
    CheckpointValidationError
        If the shapes of the weights do not match the blocks and plans (for example, when the old model
        was not trained with the number of slots the plan implies).
    """
    _check_init(init)
    rows = new_weight.shape[0]

    old_width, new_width = _column_widths(blocks, plans)
    _check_column_shapes(old_weight, new_weight, old_width, new_width)

    old_weight = _as_old(old_weight, new_weight)
    out = new_weight.detach().clone()
    old_at = 0
    new_at = 0
    for block in blocks:
        if block.axis is None:
            out[:, new_at : new_at + block.width] = old_weight[:, old_at : old_at + block.width]
            old_at += block.width
            new_at += block.width
            continue

        plan = plans[block.axis]
        old_end = old_at + block.width * plan.n_old
        new_end = new_at + block.width * plan.n_new
        # (rows, T * V) -> slot-major (T, rows, V)
        old_slots = old_weight[:, old_at:old_end].reshape(rows, plan.n_old, block.width).transpose(0, 1)
        new_slots = out[:, new_at:new_end].reshape(rows, plan.n_new, block.width).transpose(0, 1)
        filled = _fill_slots(new_slots, old_slots, plan, init)
        if init == "interpolate":
            filled = filled * (plan.n_old / plan.n_new)
        out[:, new_at:new_end] = filled.transpose(0, 1).reshape(rows, plan.n_new * block.width)
        old_at = old_end
        new_at = new_end
    return out


def transplant_rows(
    new_weight: Tensor,
    new_bias: Tensor | None,
    old_weight: Tensor,
    old_bias: Tensor | None,
    plan: TemporalPlan,
    channels: int,
    init: InitMode = "zero",
) -> tuple[Tensor, Tensor | None]:
    """Rebuild the weight and bias of a linear layer whose output depends on the number of time steps.

    The output features of the layer are ``T`` groups of ``channels`` features, time-major, as the decoder
    output is. Kept slots are copied, dropped slots are removed and added slots get ``init``. Unlike the
    input columns, the output is not rescaled for ``interpolate``.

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
    init : {"zero", "interpolate", "random"}, default "zero"
        Values of the added slots: zero weights and bias (the added step starts at zero, before any
        residual), a linear interpolation of the neighbouring kept slots (the nearest one at the ends), or the
        fresh initialisation of the new layer.

    Returns
    -------
    tuple[Tensor, Tensor | None]
        The rebuilt weight and bias.

    Raises
    ------
    CheckpointConfigError
        If ``init`` is unknown.
    CheckpointValidationError
        If the shapes do not match the plan and ``channels``, or only one of the two layers has a bias.
    """
    _check_init(init)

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
    if errors:
        msg = "The weights do not match the temporal plan."
        raise CheckpointValidationError(msg, validation_errors=errors)

    def rebuild(new: Tensor, old: Tensor) -> Tensor:
        old = _as_old(old, new)
        slots_new = new.detach().reshape(plan.n_new, channels, *new.shape[1:])
        slots_old = old.reshape(plan.n_old, channels, *old.shape[1:])
        return _fill_slots(slots_new, slots_old, plan, init).reshape(new.shape)

    weight = rebuild(new_weight, old_weight)
    bias = rebuild(new_bias, old_bias) if new_bias is not None else None
    return weight, bias
