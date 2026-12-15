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

The tensor core of that move knows nothing about the model:

- :func:`parse_tokens` turns a list of ``keep`` / ``add`` / ``drop`` tokens (also ``k`` / ``a`` / ``d``)
  into a :class:`TemporalPlan`;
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

Time is the slower index of each block and the oldest step comes first: the input offsets are sorted ascending.
Everything else in the model is independent of the number of steps. Models with mappers that embed through an
MLP (GNN), tabular datasets, and the ensemble, hierarchical and transport variants are refused.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

from anemoi.training.checkpoint.exceptions import CheckpointConfigError, CheckpointValidationError
from anemoi.training.checkpoint.modifiers.base import ModelModifier

if TYPE_CHECKING:
    from torch import Tensor

    from anemoi.training.checkpoint.base import CheckpointContext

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

INIT_MODES = ("zero", "interpolate", "nearest", "random")
InitMode = Literal["zero", "interpolate", "nearest", "random"]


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
    axis : str or None
        Key of the plan the block follows (for example ``"input:era5"``), or ``None`` for a block that does not
        depend on time.
    """

    width: int
    axis: str | None = None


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
    the slot index; an added slot beyond the first or last kept slot copies the nearest kept one. (``nearest``
    takes the closer of the two, the older one when they are equally close.)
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
        elif init == "nearest":
            out[i] = old[old_a] if t <= 0.5 else old[old_b]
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
            msg = f"No plan '{block.axis}', needed by a block of width {block.width}."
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
        The plans by key, at least those the blocks refer to.
    init : {"zero", "interpolate", "nearest", "random"}, default "zero"
        Values of the added slots: zeros (the new input then has no effect on the output), a linear
        interpolation of the neighbouring kept slots (the nearest one at the ends), a copy of the nearest kept
        slot (the older one at a tie), or the fresh initialisation of ``new_weight``. With ``interpolate`` and
        ``nearest`` all the time-dependent blocks are rescaled by ``T_old / T_new``.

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
        if init in ("interpolate", "nearest"):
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
    input columns, the output is not rescaled for ``interpolate`` and ``nearest``.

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
        Values of the added slots: zero weights and bias (the added step starts at zero, before any
        residual), a linear interpolation of the neighbouring kept slots (the nearest one at the ends), a copy
        of the nearest kept slot (the older one at a tie), or the fresh initialisation of the new layer.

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


# --------------------------------------------------------------------------- the layers of a model

_SUPPORTED_MODEL = "AnemoiModelEncProcDec"
_GRAPH_MODEL_PATHS = ("model.model", "model", "")


@dataclass(frozen=True)
class _Layer:
    """A linear layer of the graph model whose weights depend on the number of time steps."""

    path: str
    kind: Literal["columns", "rows"]
    blocks: tuple[ColumnBlock, ...] = ()
    plan_key: str | None = None
    channels: int = 0
    plans: Mapping[str, TemporalPlan] = field(default_factory=dict)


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


def _axis_plans(
    graph: nn.Module,
    datasets: list[str],
    input_times: Sequence[str] | None,
    output_times: Sequence[str] | None,
) -> dict[str, TemporalPlan]:
    """The plan of each dataset and time axis, keyed ``input:<dataset>`` / ``output:<dataset>``.

    An axis without tokens is unchanged: all its slots are kept.
    """
    plans = {}
    for dataset in datasets:
        for axis, tokens, steps in (
            ("input", input_times, graph.n_step_input[dataset]),
            ("output", output_times, graph.n_step_output[dataset]),
        ):
            plan = parse_tokens(tokens, name=f"{axis}_times") if tokens is not None else parse_tokens([KEEP] * steps)
            if plan.n_new != steps:
                msg = (
                    f"'{axis}_times' leaves {plan.n_new} {axis} step(s) but the new model has {steps} for dataset "
                    f"'{dataset}'. Select the datasets with the same number of steps with the 'datasets' option."
                )
                raise _unsupported(msg)
            plans[f"{axis}:{dataset}"] = plan
    return plans


def _dataset_input_blocks(graph: nn.Module, dataset: str) -> list[ColumnBlock]:
    """Blocks of the assembled encoder input of one dataset: the time steps, then the fixed rest."""
    channels = graph.num_input_channels[dataset]
    rest = graph.input_dim[dataset] - graph.n_step_input[dataset] * channels
    blocks = [ColumnBlock(channels, f"input:{dataset}")]
    return [*blocks, ColumnBlock(rest)] if rest else blocks


def _encoder_input_blocks(graph: nn.Module, encoder: str, dataset: str | None = None) -> list[ColumnBlock]:
    """Blocks of the input of the encoder mapper: all the source datasets side by side for ``concat_channels``."""
    sources = graph.encoder2datasets[encoder]
    if str(graph.encoder_fusing_strategy[encoder]) == "concat_channels":
        return [block for source in sources for block in _dataset_input_blocks(graph, source)]
    shapes = {(graph.num_input_channels[d], graph.n_step_input[d], graph.input_dim[d]) for d in sources}
    if len(shapes) > 1:
        msg = f"the source datasets of encoder '{encoder}' share one embedding but differ in input layout."
        raise _unsupported(msg)
    return _dataset_input_blocks(graph, dataset or sources[0])


def _encoder_layers(graph: nn.Module, encoder: str) -> list[_Layer]:
    if str(graph.encoder_fusing_strategy[encoder]) == "sequential":
        return [
            _Layer(f"encoder_src_projection.{encoder}.{d}", "columns", tuple(_dataset_input_blocks(graph, d)))
            for d in graph.encoder2datasets[encoder]
        ]
    return [_Layer(f"encoder.{encoder}.emb_nodes_src", "columns", tuple(_encoder_input_blocks(graph, encoder)))]


def _target_feature_blocks(graph: nn.Module, decoder: str, dataset: str) -> list[ColumnBlock]:
    """Blocks of the decoder target input, one per ``decoders_target_input`` feature, in order."""
    forcings = graph.num_input_channels_forcings[dataset]
    prognostics = graph.num_input_channels_prognostic[dataset]
    blocks: list[ColumnBlock] = []
    for feature in graph.decoders_target_input[decoder].features:
        if feature.name == "forcings":
            blocks.append(ColumnBlock(forcings, f"input:{dataset}"))
        elif feature.name == "target_forcings":
            blocks.append(ColumnBlock(forcings, f"output:{dataset}"))
        elif feature.name == "prognostics":
            blocks.append(ColumnBlock(prognostics, f"input:{dataset}"))
        elif feature.name == "encoded_data":
            blocks.extend(_encoded_data_blocks(graph, feature, dataset))
        elif feature.name in ("coordinates", "trainable_parameters"):
            blocks.append(ColumnBlock(feature.dim))
        else:
            msg = f"decoder '{decoder}' has the unknown target feature '{feature.name}'."
            raise _unsupported(msg)
    return blocks


def _encoded_data_blocks(graph: nn.Module, feature: Any, dataset: str) -> list[ColumnBlock]:
    """Blocks of the ``encoded_data`` target feature: the encoder input, or a fixed latent."""
    encoder = graph.dataset2encoder[dataset]
    latent = getattr(graph, "encoder_src_latent_dim", {}).get(encoder)
    if latent is not None and not graph._encoder_projects_sources(encoder):
        return [ColumnBlock(feature.dim)]
    return _encoder_input_blocks(graph, encoder, dataset)


def _layout(blocks: Sequence[ColumnBlock]) -> list[tuple[int, bool]]:
    """Widths and time-dependence of the blocks, without the dataset the plan keys name."""
    return [(block.width, block.axis is not None) for block in blocks]


def _decoder_layers(graph: nn.Module, decoder: str) -> list[_Layer]:
    datasets = graph.decoder2datasets[decoder]
    lead = datasets[0]
    reference = tuple(_target_feature_blocks(graph, decoder, lead))
    for dataset in datasets[1:]:
        if _layout(_target_feature_blocks(graph, decoder, dataset)) != _layout(reference):
            msg = f"the datasets of decoder '{decoder}' share one layer but differ in their target layout."
            raise _unsupported(msg)
    return [
        _Layer(f"decoder.{decoder}.emb_nodes_dst", "columns", reference),
        _Layer(
            f"decoder.{decoder}.node_data_extractor.1",
            "rows",
            plan_key=f"output:{lead}",
            channels=graph.num_output_channels[lead],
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


def _collect_layers(graph: nn.Module, datasets: list[str]) -> list[_Layer]:
    """The layers to transplant for ``datasets``, each encoder and decoder once, and check they are linear."""
    encoders = list(dict.fromkeys(graph.dataset2encoder[d] for d in datasets if d in graph.dataset2encoder))
    decoders = list(dict.fromkeys(graph.dataset2decoder[d] for d in datasets if d in graph.dataset2decoder))
    layers = [layer for encoder in encoders for layer in _encoder_layers(graph, encoder)]
    layers += [layer for decoder in decoders for layer in _decoder_layers(graph, decoder)]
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
    slots: dict[str, dict[str, Any]]


class TemporalModifier(ModelModifier):
    """Transfer a checkpoint to a model with another number of input or output time steps.

    The layers that depend on the number of steps (see the module docstring) are rebuilt from the
    checkpoint: the weights of the kept steps are moved to their new place, those of added steps are
    initialised by ``init`` and those of dropped steps are left out. Run it after a loading stage that put the
    other weights in (``transfer_learning``), which leaves these layers at their fresh initialisation
    because their shapes differ. The new numbers of steps are those of the model; the old ones follow from
    the tokens, and the checkpoint shapes are checked against them before any weight is changed.

    ``input_times`` and ``output_times`` list, oldest step first, what happens to each step: ``keep`` takes the
    next old step over, ``drop`` skips it, ``add`` inserts a new step (``k`` / ``a`` / ``d`` for short). For
    example, going from two to three input steps by adding an older one is ``input_times: [a, k, k]``; going
    from one to two output steps by adding a later one is ``output_times: [k, a]``. An axis without tokens is
    unchanged.

    Parameters
    ----------
    input_times : list[str], optional
        Tokens of the input time steps.
    output_times : list[str], optional
        Tokens of the output time steps. With neither axis given the stage does nothing (like an empty
        freezing list); the config schema rejects that.
    init : {"zero", "interpolate", "nearest", "random"}, default "zero"
        How the added steps start. ``zero``: the added input steps have no effect and the added output steps
        start at zero. ``interpolate``: a mix of the neighbouring kept steps, linear in the step index (the
        nearest one at the ends). ``nearest``: a copy of the nearest kept step (the older one at a tie). Both
        rescale the input weights by ``T_old / T_new``. ``random``: the fresh initialisation of the model.
    datasets : list[str], optional
        Only process these datasets (all by default). An encoder or decoder shared with another dataset is
        processed with all its datasets, so those must be listed too.
    strict : bool, default True
        Raise when the checkpoint lacks the weights of a layer; if False, warn and leave that layer alone.
        A shape that does not fit the tokens is always an error.
    """

    def __init__(
        self,
        input_times: Sequence[str] | None = None,
        output_times: Sequence[str] | None = None,
        init: InitMode = "zero",
        datasets: Sequence[str] | None = None,
        strict: bool = True,
    ) -> None:
        _check_init(init)
        if input_times is None and output_times is None:
            LOGGER.warning("TemporalModifier has neither input_times nor output_times: it will change nothing")
        for name, tokens in (("input_times", input_times), ("output_times", output_times)):
            if tokens is not None:
                parse_tokens(tokens, name=name)
        self.input_times = None if input_times is None else list(input_times)
        self.output_times = None if output_times is None else list(output_times)
        self.init = init
        self.datasets = None if datasets is None else list(datasets)
        self.strict = strict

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
            If there is no model or no checkpoint data on the context, or the model is not supported.
        CheckpointValidationError
            If the checkpoint shapes do not fit the tokens, or (``strict``) the checkpoint lacks a layer.
        """
        from anemoi.training.checkpoint.formats import extract_state_dict
        from anemoi.training.checkpoint.loading.base import LoadingStrategy

        if self.input_times is None and self.output_times is None:
            LOGGER.info("No time steps specified for the temporal transfer")
            return context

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
        plans = _axis_plans(graph, datasets, self.input_times, self.output_times)
        layers = _collect_layers(graph, datasets)

        state = extract_state_dict(context.checkpoint_data)

        rebuilt = [item for layer in layers if (item := self._rebuild(layer, graph, prefix, state, plans))]
        if not rebuilt:
            msg = "no layer could be rebuilt from the checkpoint, nothing was transferred."
            raise _unsupported(msg)

        with torch.no_grad():
            for item in rebuilt:
                item.module.weight.copy_(item.weight)
                if item.bias is not None:
                    item.module.bias.copy_(item.bias)
                LOGGER.info("Temporal transfer: rebuilt %s (%s)", item.key, item.slots)

        self._record(context, datasets, rebuilt)
        return context

    def _rebuild(
        self,
        layer: _Layer,
        graph: nn.Module,
        prefix: str,
        state: Mapping[str, Any],
        plans: Mapping[str, TemporalPlan],
    ) -> _Rebuilt | None:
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
            weight = transplant_columns(module.weight, old_weight, layer.blocks, plans, self.init)
            bias = self._copy_bias(module, old_bias)
            axes = sorted({block.axis for block in layer.blocks if block.axis})
        else:
            weight, bias = transplant_rows(
                module.weight,
                module.bias,
                old_weight,
                old_bias,
                plans[layer.plan_key],
                layer.channels,
                self.init,
            )
            axes = [layer.plan_key]
        slots = {
            axis: {
                "tokens": list(plans[axis].tokens),
                "old": plans[axis].n_old,
                "new": plans[axis].n_new,
                "kept": plans[axis].kept,
                "added": plans[axis].added,
                "dropped": plans[axis].dropped,
            }
            for axis in axes
        }
        return _Rebuilt(key, module, weight, bias, slots)

    @staticmethod
    def _copy_bias(module: nn.Linear, old_bias: Tensor | None) -> Tensor | None:
        """The bias of a layer whose output does not depend on time is the checkpoint's, as is."""
        if module.bias is None or old_bias is None:
            return None
        if old_bias.shape != module.bias.shape:
            msg = f"the checkpoint bias has shape {tuple(old_bias.shape)}, the model's {tuple(module.bias.shape)}."
            raise CheckpointValidationError(msg)
        return old_bias.detach().to(device=module.bias.device, dtype=module.bias.dtype).clone()

    def _record(self, context: CheckpointContext, datasets: list[str], rebuilt: list[_Rebuilt]) -> None:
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
                "input_times": self.input_times,
                "output_times": self.output_times,
                "init": self.init,
                "datasets": datasets,
                "layers": {item.key: item.slots for item in rebuilt},
            },
        )
