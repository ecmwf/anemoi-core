# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging

import numpy as np
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf

from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.balanced_partition import get_partition_range
from anemoi.models.distributed.shapes import ShardSizes

LOGGER = logging.getLogger(__name__)


def _as_dict(value: str | dict | DictConfig) -> str | dict:
    """Convert DictConfig payloads, including nested ones, to plain containers."""
    return OmegaConf.to_container(value, resolve=True) if isinstance(value, DictConfig) else value


def _normalize_dataset_config(dataset_config: str | dict | DictConfig) -> dict:
    """Normalize dataset payload to the open_dataset dictionary contract."""
    dataset_config = _as_dict(dataset_config)
    if isinstance(dataset_config, str):
        return {"dataset": dataset_config}

    if "dataset" not in dataset_config:
        msg = "dataset_config must contain the 'dataset' key."
        raise ValueError(msg)

    if dataset_config["dataset"] is None:
        msg = "dataset_config.dataset cannot be None."
        raise ValueError(msg)

    invalid_inner_keys = {"start", "end"} & set(dataset_config)
    if invalid_inner_keys:
        invalid = ", ".join(sorted(invalid_inner_keys))
        msg = f"dataset_config cannot contain [{invalid}]. Use outer keys 'start' and 'end' instead."
        raise ValueError(msg)

    # Keep only explicitly set options to avoid passing None-valued kwargs
    # (e.g. select=None), which can trigger downstream subset selection issues.
    return {key: value for key, value in dataset_config.items() if value is not None}


_TENDENCY_LOOKUP_ERRORS = (KeyError, AttributeError, NotImplementedError, TypeError)


def _tendency_statistics(dataset: object, timestep: str) -> dict | None:
    """Return the tendency statistics of `dataset`, or None if it has none."""
    try:
        return dataset.statistics_tendencies(timestep)
    except _TENDENCY_LOOKUP_ERRORS:
        return None


class _UnsupportedDatasetError(Exception):
    """The dataset tree has a wrapper whose tendency statistics cannot be rebuilt per variable."""


#: Classes whose ``statistics_tendencies`` leaves the values and the variable names of the
#: wrapped dataset untouched: the pass-through default of ``Forwards`` and the index-only
#: transforms of ``select`` / ``subset``. Any other wrapper (``rescale``, ``statistics``, ...)
#: transforms or replaces the statistics, which the per-variable fallback would skip.
_TRANSPARENT_WRAPPERS = frozenset({"Forwards", "SelectBase", "Subset"})

_WARNED: set[str] = set()


def _warn_once(message: str, *args: object) -> None:
    """Log a warning once per distinct message (the lookup runs for every lead time)."""
    key = message % args
    if key not in _WARNED:
        _WARNED.add(key)
        LOGGER.warning(key)


def _defining_class(dataset: object) -> str | None:
    """Name of the class in the MRO of `dataset` that defines ``statistics_tendencies``."""
    for cls in type(dataset).__mro__:
        if "statistics_tendencies" in vars(cls):
            return cls.__name__
    return None


def _collect_tendency_statistics(dataset: object, timestep: str) -> dict[str, dict]:
    """Collect the tendency statistics of every variable that has some, by name.

    Raises
    ------
    _UnsupportedDatasetError
        If a wrapper on the way down would change the statistics, so that the values
        of the sources below it no longer describe the variables of `dataset`.
    """
    statistics = _tendency_statistics(dataset, timestep)
    variables = list(getattr(dataset, "variables", None) or [])

    if statistics and variables and all(len(values) == len(variables) for values in statistics.values()):
        return {
            name: {key: values[index] for key, values in statistics.items()} for index, name in enumerate(variables)
        }

    definer = _defining_class(dataset)
    sources = getattr(dataset, "datasets", None)
    forward = getattr(dataset, "forward", None)

    if sources:
        # Only a join keeps every source's variables side by side. Other combinations
        # (cutout, grids, concat, ensemble, ...) take their statistics from one source.
        if not any(cls.__name__ == "Join" for cls in type(dataset).__mro__):
            msg = f"{type(dataset).__name__} combines its sources without concatenating their variables"
            raise _UnsupportedDatasetError(msg)
        collected: dict[str, dict] = {}
        for source in sources:
            collected.update(_collect_tendency_statistics(source, timestep))
        return collected

    if forward is None:
        return {}  # a source without tendency statistics

    if definer not in _TRANSPARENT_WRAPPERS:
        msg = f"{type(dataset).__name__} transforms or replaces the statistics"
        raise _UnsupportedDatasetError(msg)
    if definer == "Forwards" and list(getattr(forward, "variables", None) or []) != variables:
        msg = f"{type(dataset).__name__} renames the variables"
        raise _UnsupportedDatasetError(msg)

    return _collect_tendency_statistics(forward, timestep)


def _tendency_statistics_by_variable(dataset: object, timestep: str) -> dict[str, dict]:
    """Map variable name to its tendency statistics, querying each source separately.

    ``Join.statistics_tendencies`` concatenates the statistics of every source, so
    a single source without tendency statistics (typically a static auxiliary
    dataset) makes the whole lookup fail. Descend into the sources so the
    variables that do have tendency statistics can still be used.

    The descent only goes through wrappers that leave the statistics alone. If it meets
    one that transforms or replaces them (e.g. ``rescale``, ``statistics``), nothing is
    collected, so that the caller treats the dataset as having no tendency statistics,
    as it did before the fallback existed.
    """
    try:
        return _collect_tendency_statistics(dataset, timestep)
    except _UnsupportedDatasetError as error:
        _warn_once(
            "Tendency statistics are not available for this dataset and cannot be recovered per source: %s.",
            error,
        )
        return {}


def _merge_tendency_statistics(
    variables: list[str],
    statistics: dict,
    by_variable: dict[str, dict],
) -> dict | None:
    """Assemble full-length tendency statistics aligned with `variables`.

    Variables without tendency statistics fall back to their plain statistics.
    The tendency scalers divide the plain statistic by the tendency one, so the
    fallback leaves those variables unscaled instead of disabling the scaler for
    every variable.
    """
    if not by_variable:
        return None

    keys = {key for entry in by_variable.values() for key in entry} & set(statistics)
    if not keys:
        return None

    missing = [name for name in variables if name not in by_variable]
    if missing:
        shown = ", ".join(missing[:5])
        _warn_once(
            "No tendency statistics for %d of %d variables (%s%s). "
            "Falling back to their plain statistics, leaving them unscaled by the tendency scalers.",
            len(missing),
            len(variables),
            shown,
            ", ..." if len(missing) > 5 else "",
        )

    merged = {}
    for key in sorted(keys):
        reference = statistics[key]
        merged[key] = np.array(
            [
                by_variable[name][key] if key in by_variable.get(name, {}) else reference[index]
                for index, name in enumerate(variables)
            ],
        )
    return merged


def _normalize_reader_config(dataset_config: dict | DictConfig) -> dict:
    """Validate and normalize reader configuration.

    Parameters
    ----------
    dataset_config : dict or DictConfig
        Dataset configuration dictionary.

    Returns
    -------
    dict
        Normalized dataset configuration dictionary with the following contract:
        {
            "dataset_config": {
                "dataset": str,
                "window": str,  # optional, for tabular datasets, e.g. "(-6h,0]"
                "frequency": str,  # optional, for tabular datasets
                ... other open_dataset kwargs ...
            },
            "start": datetime | int | None,  # optional
            "end": datetime | int | None,  # optional
            "trajectory": {  # optional, for 5-D trajectory datasets
                "sampling": {"stride": int | None},  # optional
            }
        }
    """
    normalized = _as_dict(dataset_config)

    if "dataset" in normalized:
        msg = (
            "Invalid dataloader dataset schema: use 'dataset_config' (outer key) "
            "and 'dataset' inside it. The legacy outer 'dataset' key is no longer supported."
        )
        raise ValueError(msg)

    if normalized.get("dataset_config", None) is None:
        msg = "Missing required 'dataset_config' in dataset reader configuration."
        raise ValueError(msg)

    return normalized


def _to_local_window_shard_data(
    data: torch.Tensor,
    latitudes: torch.Tensor,
    longitudes: torch.Tensor,
    timedeltas: torch.Tensor,
    boundaries: list[slice],
    *,
    reader_group_rank: int,
    reader_group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[slice], list[ShardSizes] | None]:
    """Project sparse windowed tensors to the local reader-rank shard.

    Parameters
    ----------
    data : torch.Tensor
        Full sparse payload of shape ``(N, V)``.
    latitudes : torch.Tensor
        Full latitudes of shape ``(N,)``.
    longitudes : torch.Tensor
        Full longitudes of shape ``(N,)``.
    timedeltas : torch.Tensor
        Full per-point timedeltas of shape ``(N,)``.
    boundaries : list[slice]
        One boundary slice per logical time window over the flattened ``N`` axis.
    reader_group_rank : int
        Rank inside the reader group.
    reader_group_size : int
        Size of the reader group.

    Returns
    -------
    tuple
        ``(data_local, latitudes_local, longitudes_local, timedeltas_local, boundaries_local, window_shard_sizes)``
        where ``window_shard_sizes`` stores the per-window balanced partition sizes, or is ``None``
        when a single reader reads everything (the payload is then not sharded).
    """
    if reader_group_size <= 1:
        return data, latitudes, longitudes, timedeltas, boundaries, None

    # Each window is split across the reader group; this rank keeps its part of every window.
    local_slices: list[slice] = []
    boundaries_local: list[slice] = []
    window_shard_sizes: list[ShardSizes] = []
    offset = 0
    for boundary in boundaries:
        shard_sizes = get_balanced_partition_sizes(boundary.stop - boundary.start, reader_group_size)
        start, end = get_partition_range(shard_sizes, reader_group_rank)
        local_slices.append(slice(boundary.start + start, boundary.start + end))
        boundaries_local.append(slice(offset, offset + end - start))
        window_shard_sizes.append(shard_sizes)
        offset += end - start

    def take(tensor: torch.Tensor) -> torch.Tensor:
        return torch.cat([tensor[s] for s in local_slices]) if local_slices else tensor[:0]

    return take(data), take(latitudes), take(longitudes), take(timedeltas), boundaries_local, window_shard_sizes
