# (C) Copyright 2025- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from hydra.utils import get_class
from hydra.utils import instantiate
from omegaconf import DictConfig
from omegaconf import OmegaConf

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.data_indices.tensor import OutputTensorIndex
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import LossFactoryContextKey
from anemoi.training.losses.scaler_tensor import TENSOR_SPEC
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.utils.variables_metadata import ExtractVariableGroupAndLevel

METRIC_RANGE_DTYPE = dict[str, list[int]]

NESTED_LOSSES = ["anemoi.training.losses.MultiscaleLossWrapper"]
WRAPPED_LOSSES = ["anemoi.training.losses.aggregate.TimeAggregateLossWrapper"]
# Wrappers that read loss-only target variables: kept outside the inner loss's variable mappers.
TARGET_LAYOUT_WRAPPERS = [
    "anemoi.training.losses.ObsSourceWeightedLoss",
    "anemoi.training.losses.ObsErrorPerturbedLoss",
]
LOGGER = logging.getLogger(__name__)


def _graph_data_kwargs(
    target_cls: type,
    graph_data: object | None,
    data_node_name: str | None,
) -> dict:
    """Return graph runtime context explicitly requested by a loss class."""
    if not getattr(target_cls, "needs_graph_data", False):
        return {}
    result: dict = {}
    if graph_data is not None:
        result["graph_data"] = graph_data
    if data_node_name is not None and getattr(target_cls, "needs_data_node_name", False):
        result["data_node_name"] = data_node_name
    return result


@dataclass(frozen=True)
class LossFactoryContext:
    """Factory-supplied context that only selected loss classes use."""

    available_scalers: dict[str, TENSOR_SPEC] | None = None
    data_indices: IndexCollection | None = None
    normalizer: object | None = None
    """Dataset input normaliser (exposes ``_norm_mul``/``_norm_add`` over the DATA_FULL
    variable axis) for losses that evaluate physical-space operators on predictions."""

    def for_loss_class(self, loss_class: type[BaseLoss]) -> tuple[dict, bool, bool]:
        """Return the context kwargs explicitly declared by a loss class."""
        context_keys = getattr(loss_class, "factory_context_keys", frozenset())

        constructor_kwargs = {}
        takes_scalers = _has_factory_context_key(context_keys, LossFactoryContextKey.AVAILABLE_SCALERS)
        takes_data_indices = self.data_indices is not None and _has_factory_context_key(
            context_keys,
            LossFactoryContextKey.DATA_INDICES,
        )
        takes_normalizer = self.normalizer is not None and _has_factory_context_key(
            context_keys,
            LossFactoryContextKey.NORMALIZER,
        )

        if takes_scalers:
            constructor_kwargs["available_scalers"] = self.available_scalers

        if takes_data_indices:
            constructor_kwargs["data_indices"] = self.data_indices

        if takes_normalizer:
            constructor_kwargs["normalizer"] = self.normalizer

        return constructor_kwargs, takes_scalers, takes_data_indices


def _has_factory_context_key(
    context_keys: frozenset[LossFactoryContextKey | str],
    key: LossFactoryContextKey,
) -> bool:
    """Accept enum keys while remaining compatible with any existing string declarations."""
    return key in context_keys or key.value in context_keys


def _filter_scalers(
    scalers_to_include: list[str],
    scalers: dict[str, TENSOR_SPEC],
) -> dict[str, TENSOR_SPEC]:
    """Return the subset of named scalers requested by the loss config."""
    filtered_scalers = {}
    for name in scalers_to_include:
        if name not in scalers:
            error_msg = f"Scaler {name!r} not found in valid scalers: {list(scalers.keys())}"
            raise ValueError(error_msg)
        filtered_scalers[name] = scalers[name]
    return filtered_scalers


def _extract_constructor_context(
    loss_config: dict,
    *,
    context: LossFactoryContext,
) -> tuple[dict, bool, bool]:
    """Collect optional constructor kwargs declared by the target loss class."""
    target = loss_config.get("_target_")
    if target is None:
        return {}, False, False

    return context.for_loss_class(get_class(target))


def _propagate_combined_scalers(loss_config: dict, scalers_to_include: list) -> None:
    """Propagate parent scalers to CombinedLoss sub-losses that don't specify their own."""
    for sub_loss in loss_config.get("losses", []):
        if (
            isinstance(sub_loss, dict)
            and "scalers" not in sub_loss
            and "MultiscaleLossWrapper" not in sub_loss.get("_target_", "")
        ):
            sub_loss["scalers"] = list(scalers_to_include)


def _wrap_inside_variable_mapper(
    inner_loss: BaseLoss,
    build_wrapper: Callable[[BaseLoss], BaseLoss],
) -> BaseLoss:
    """Build a loss wrapper and keep the variable filter of its inner loss on the outside.

    With data indices, the inner loss comes out of the factory wrapped in a ``LossVariableMapper``.
    The filter is moved outside the new wrapper, so the wrapper only smooths or aggregates the
    selected variables, not the full target (e.g. DATA_FULL with forcings). Done at every wrapper,
    this keeps the filter outermost however the wrappers are nested. The scalers are already
    filtered and attached to the shared inner loss.
    """
    if not isinstance(inner_loss, LossVariableMapper):
        return build_wrapper(inner_loss)

    wrapper = build_wrapper(inner_loss.loss)
    inner_loss.loss = wrapper
    inner_loss.supports_sharding = wrapper.supports_sharding
    return inner_loss


def _build_wrapped_loss(
    loss_config: dict,
    scalers_to_include: list,
    scalers: dict[str, TENSOR_SPEC] | None,
    data_indices: "IndexCollection | None",
    normalizer: object | None = None,
) -> BaseLoss:
    """Instantiate a WRAPPED_LOSSES target (e.g. TimeAggregateLossWrapper)."""
    inner_loss_config = loss_config.pop("loss_fn")
    inner_loss = get_loss_function(OmegaConf.create(inner_loss_config), scalers, data_indices, normalizer=normalizer)
    wrapper = _wrap_inside_variable_mapper(inner_loss, lambda inner: instantiate(loss_config, loss_fn=inner))
    # Apply any scalers specified on the wrapper itself (delegated to the inner loss).
    if scalers_to_include and scalers:
        resolved = (
            [s for s in scalers if f"!{s}" not in scalers_to_include]
            if "*" in scalers_to_include
            else list(scalers_to_include)
        )
        _apply_scalers(wrapper, resolved, scalers, data_indices)
    return wrapper


def _check_subgrid_resolved(loss_config: dict) -> None:
    if isinstance(loss_config.get("subgrid"), str):
        msg = f"'subgrid' must be resolved to a tuple before instantiation, got {loss_config['subgrid']!r}"
        raise TypeError(msg)


# Future import breaks other type hints TODO Harrison Cook
def get_loss_function(
    config: DictConfig,
    scalers: dict[str, TENSOR_SPEC] | None = None,
    data_indices: IndexCollection | None = None,
    graph_data: object | None = None,
    data_node_name: str | None = None,
    normalizer: object | None = None,
    **kwargs,
) -> BaseLoss:
    """Get loss functions from config.

    Can be ModuleList if multiple losses are specified.

    Parameters
    ----------
    config : DictConfig
        Loss function configuration, should include `scalers` if scalers are to be added to the loss function.
    scalers : TENSOR_SPEC, optional,
        Scalers which can be added to the loss function. Defaults to None., by default None
        If a scaler is to be added to the loss, ensure it is in `scalers` in the loss config.
        For instance, if `scalers: ['variable']` is set in the config, and `variable` in `scalers`
        `variable` will be added to the scaler of the loss function.
    data_indices : IndexCollection, optional
        Indices of the training data
    graph_data : object, optional
        Graph data passed to loss classes that declare ``needs_graph_data = True``.
    data_node_name : str, optional
        Dataset node name passed to loss classes that declare ``needs_graph_data = True``.
    normalizer : object, optional
        Dataset input normaliser passed to loss classes that declare
        ``LossFactoryContextKey.NORMALIZER`` in ``factory_context_keys``.
    kwargs : Any
        Additional arguments to pass to the loss function

    Returns
    -------
    BaseLoss | torch.nn.ModuleDict
        The loss function, or dict of metrics, to use for training/validation.

    Raises
    ------
    TypeError
        If not a subclass of `BaseLoss`.
    ValueError
        If scaler is not found in valid scalers
    """
    loss_config = OmegaConf.to_container(config, resolve=True)
    _check_subgrid_resolved(loss_config)
    has_scalers_config = "scalers" in loss_config
    scalers_to_include = loss_config.pop("scalers", [])
    target_cls = get_class(loss_config["_target_"])
    predicted_variables = loss_config.pop("predicted_variables", None)
    target_variables = loss_config.pop("target_variables", None)
    compatibility_options = loss_config.pop("check_variables_compatibility", {})

    target = loss_config.get("_target_")

    # For CombinedLoss, propagate parent scalers to sub-losses that don't specify their own.
    if "CombinedLoss" in (target or "") and scalers_to_include:
        _propagate_combined_scalers(loss_config, scalers_to_include)

    if target in NESTED_LOSSES:
        per_scale_loss_config = loss_config.pop("per_scale_loss")
        per_scale_loss = get_loss_function(
            OmegaConf.create(per_scale_loss_config),
            scalers,
            data_indices,
            graph_data=graph_data,
            data_node_name=data_node_name,
            normalizer=normalizer,
            **kwargs,
        )
        return _wrap_inside_variable_mapper(
            per_scale_loss,
            lambda inner: instantiate(
                loss_config,
                per_scale_loss=inner,
                **kwargs,
                **_graph_data_kwargs(target_cls, graph_data, data_node_name),
            ),
        )

    if target in TARGET_LAYOUT_WRAPPERS:
        inner_loss = get_loss_function(
            OmegaConf.create(loss_config.pop("loss_fn")),
            scalers,
            data_indices,
            graph_data=graph_data,
            data_node_name=data_node_name,
            normalizer=normalizer,
            **kwargs,
        )
        return instantiate(
            loss_config,
            loss_fn=inner_loss,
            data_indices=data_indices,
            normalizer=normalizer,
            _recursive_=False,
        )

    if target in WRAPPED_LOSSES:
        return _build_wrapped_loss(loss_config, scalers_to_include, scalers, data_indices, normalizer=normalizer)

    scalers = scalers or {}

    if "*" in scalers_to_include:
        scalers_to_include = [s for s in list(scalers.keys()) if f"!{s}" not in scalers_to_include]

    available_scalers = _filter_scalers(scalers_to_include, scalers) if has_scalers_config else None
    # If the target class requests AVAILABLE_SCALERS (e.g. CombinedLoss), always
    # pass the full unfiltered scalers so child losses can control their own.
    if (
        hasattr(target_cls, "factory_context_keys")
        and LossFactoryContextKey.AVAILABLE_SCALERS in target_cls.factory_context_keys
    ):
        available_scalers = scalers
    factory_context = LossFactoryContext(
        available_scalers=available_scalers,
        data_indices=data_indices,
        normalizer=normalizer,
    )
    constructor_kwargs, takes_scalers, takes_data_indices = _extract_constructor_context(
        loss_config,
        context=factory_context,
    )

    loss_function = instantiate(
        loss_config,
        **constructor_kwargs,
        **kwargs,
        **_graph_data_kwargs(target_cls, graph_data, data_node_name),
        _recursive_=False,
    )

    if not isinstance(loss_function, BaseLoss):
        error_msg = f"Loss must be a subclass of 'BaseLoss', not {type(loss_function)}"
        raise TypeError(error_msg)

    if takes_scalers:
        scalers_to_include = []
        scalers = {}
    # Losses that take data_indices do their own variable mapping; keep the indices for scaler logging.
    mapper_indices = None if takes_data_indices else data_indices

    if mapper_indices is not None:
        loss_function = LossVariableMapper(
            loss=loss_function,
            predicted_variables=predicted_variables,
            target_variables=target_variables,
            data_indices=mapper_indices,
        )
        loss_function.compatibility_options = dict(compatibility_options)
    _apply_scalers(loss_function, scalers_to_include, scalers, data_indices)
    return loss_function


def _apply_scalers(
    loss_function: BaseLoss,
    scalers_to_include: list,
    scalers: dict[str, TENSOR_SPEC] | None,
    data_indices: IndexCollection | None,
) -> None:
    """Attach scalers to a loss function and set data indices if needed."""
    for key in scalers_to_include:
        if key not in scalers or []:
            error_msg = f"Scaler {key!r} not found in valid scalers: {list(scalers.keys())}"
            raise ValueError(error_msg)
        if key in ["stdev_tendency", "var_tendency"] and data_indices is not None:
            # Tendency scalers are laid out like data.output; log each prognostic by name.
            prognostic_idx = set(data_indices.model.output.prognostic.tolist())
            prognostic_names = {
                name for name, idx in data_indices.model.output.name_to_index.items() if idx in prognostic_idx
            }
            index_to_name = {idx: name for name, idx in data_indices.data.output.name_to_index.items()}
            for position, raw_idx in enumerate(data_indices.data.output.full.tolist()):
                var_key = index_to_name[raw_idx]
                if var_key in prognostic_names:
                    scaling = scalers[key][1][position]
                    LOGGER.info("Parameter %s is being scaled by statistic_tendencies by %.4g", var_key, scaling)
        loss_function.add_scaler(*scalers[key], name=key)


def get_metric_ranges(
    extract_variable_group_and_level: ExtractVariableGroupAndLevel,
    output_data_indices: OutputTensorIndex,
    metrics_to_log: list,
) -> METRIC_RANGE_DTYPE:
    metric_ranges = defaultdict(list)

    for key, idx in output_data_indices.name_to_index.items():
        variable_group, variable_ref, _ = extract_variable_group_and_level.get_group_and_level(key)

        # Add metrics for grouped variables and variables in default group
        metric_ranges[f"{variable_group}_{variable_ref}"].append(idx)

        # Specific metrics from hydra to log in logger
        if key in metrics_to_log:
            metric_ranges[key] = [idx]

    # Add the full list of output indices
    metric_ranges["all"] = output_data_indices.full.tolist()
    return metric_ranges
