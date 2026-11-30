# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

import datetime
import logging
from abc import ABC
from abc import abstractmethod
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Any

import torch
from rich.console import Console
from rich.tree import Tree

from anemoi.models.data.layout import TensorLayout
from anemoi.models.data.time import TimeOffsets
from anemoi.models.data.time import as_reference_dates
from anemoi.models.data.time import as_time_offsets
from anemoi.models.data.time import check_time_offsets
from anemoi.models.data.time import format_time_offsets
from anemoi.models.data.time import shift_reference_dates
from anemoi.models.data.time import shift_time_offsets

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.distributed import ProcessGroup

    from anemoi.models.data.flat import FlatSource
    from anemoi.models.distributed.shapes import ShardSizes

LOGGER = logging.getLogger(__name__)


def resolve_device(device: torch.device | str) -> torch.device:
    """Resolve ``device`` to a concrete device, filling in the current CUDA index.

    ``torch.device("cuda") != torch.device("cuda:0")``, so cache lookups keyed on a
    device need the index pinned down first.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _to_device(value, device, *, non_blocking: bool):
    """Recursively move tensors to ``device``, pass non-tensors through."""
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, list):
        return [_to_device(v, device, non_blocking=non_blocking) for v in value]
    return value


def _pin(value):
    """Recursively pin tensors, pass non-tensors through. See :func:`_to_device`."""
    if isinstance(value, torch.Tensor):
        return value.pin_memory()
    if isinstance(value, list):
        return [_pin(v) for v in value]
    return value


def _cached_static_coords(name, value, device, *, cache: dict, non_blocking: bool):
    """Return the device copy of a static coordinate tensor, transferring on first use.

    Static coordinates are constant for the whole run - the grid of a dataset is fixed
    by the graph nodes it is bound to - so a single H2D copy per dataset serves every
    batch. ``cache`` is owned by the caller (one per process) and populated here.

    Shape, dtype and device are still checked against ``value``, so a cache entry that
    does not describe this batch is refreshed rather than silently returned.
    """
    cached = cache.get(name)
    if (
        isinstance(cached, torch.Tensor)
        and isinstance(value, torch.Tensor)
        and cached.device == device
        and cached.shape == value.shape
        and cached.dtype == value.dtype
    ):
        return cached

    if cached is not None:
        LOGGER.debug(
            "Static coordinates for %r no longer match the cached copy (cached %s on %s, got %s on %s); refreshing.",
            name,
            tuple(cached.shape),
            cached.device,
            tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__,
            value.device if isinstance(value, torch.Tensor) else "n/a",
        )

    moved = _to_device(value, device, non_blocking=non_blocking)
    if isinstance(moved, torch.Tensor):
        cache[name] = moved
    return moved


def _index_list(indices: slice | Sequence[int] | torch.Tensor | int, size: int) -> list[int]:
    """Resolve ``indices`` along an axis of length ``size`` to a list of ints.

    A plain list indexes lists, numpy arrays and tensors alike, and a single int
    becomes a one-element list so the indexed axis is kept.
    """
    if isinstance(indices, slice):
        return list(range(*indices.indices(size)))
    if isinstance(indices, int):
        return [indices]
    if isinstance(indices, torch.Tensor):
        return indices.tolist()
    return [int(i) for i in indices]


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class Source(ABC):
    """Per-dataset view returned by :meth:`Batch.view`.

    Bundles the per-dataset payload with the metadata that describes it (name,
    variables, layout, statistics) so callers can index logical axes (``time``,
    ``variables``) without hard-coded dimension positions. The same API works for
    gridded and tabular (observation) datasets; the subclass decides how each
    operation maps onto the payload.

    This base class only holds the metadata. The payload fields are declared by each
    subclass with its own types: every subclass has ``values``, ``coordinates``,
    ``shard_sizes`` and ``coordinates_are_static``, and may add more (e.g. the
    ``timedeltas`` and ``boundaries`` of :class:`TabularSource`).

    Parameters
    ----------
    name : str
        Dataset name, as keyed in :class:`~anemoi.models.data.batch.Batch`.
    variables : list[str]
        Variable names along the layout's ``variables`` axis, in order. Must be
        unique.
    layout : TensorLayout
        Mapping from logical axes to physical dimension positions.
    statistics : Mapping[str, Any], optional
        Per-statistic arrays over the variable axis (``mean``, ``stdev``, ...), as
        produced by ``anemoi-datasets``. Values are normally :class:`numpy.ndarray`
        but torch tensors are accepted.
    metadata : Mapping[str, Any], optional
        Free-form per-source metadata (e.g. ``dataset.metadata``, per-variable
        metadata). Not interpreted here, and kept unchanged by every transformation,
        including those that change the variables (:meth:`select_variables`,
        :meth:`select`): per-variable entries are the caller's to update.
    time_offsets : tuple[datetime.timedelta, ...], optional
        One offset per time step (gridded) or window (tabular), measured from the samples'
        reference time; shared by every sample. ``None`` when unknown.
    reference_date : list[datetime.datetime], optional
        One absolute reference date per sample, so ``reference_date[b] + time_offsets[t]``
        is the time of step ``t`` of sample ``b``. ``None`` when unknown.
    """

    name: str
    variables: list[str]
    layout: TensorLayout
    statistics: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    time_offsets: TimeOffsets | None = None
    reference_date: list[datetime.datetime] | None = None
    _name_to_index: dict[str, int] = field(init=False, repr=False, compare=False)

    # Tensor fields, besides ``coordinates``, that :meth:`to` moves and :meth:`pin_memory` pins.
    _PAYLOAD_FIELDS = ("values",)

    def __post_init__(self) -> None:
        """Validate the metadata and the payload it describes."""
        if self.variables is None or len(set(self.variables)) != len(self.variables):
            msg = f"Source {self.name!r} requires unique variable names."
            raise ValueError(msg)

        if self.values is None:
            msg = (
                f"{self.__class__.__name__} {self.name!r} requires data; "
                "use a template (see Source.template) to describe a source without data."
            )
            raise ValueError(msg)

        if self.coordinates is None:
            msg = f"{self.__class__.__name__} {self.name!r} requires coordinates."
            raise ValueError(msg)

        object.__setattr__(self, "_name_to_index", {name: idx for idx, name in enumerate(self.variables)})
        self._validate_payload()
        _normalise_time_fields(self)
        _check_time_fields(self)

    @abstractmethod
    def _validate_payload(self) -> None:
        """Raise unless the kind-specific payload (data, coordinates, ...) is consistent with the metadata.

        Runs after the shared metadata checks and before the time information is checked, which
        reads the time size from the payload.
        """
        ...

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Device of the source's data tensor."""
        ...

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype:
        """Data type of the source's data tensor."""
        ...

    @property
    @abstractmethod
    def grid_size(self) -> int | None:
        """Full grid size before sharding."""
        ...

    @property
    @abstractmethod
    def batch_size(self) -> int:
        """Number of samples (batch size) in this source."""
        ...

    @property
    @abstractmethod
    def ensemble_size(self) -> int:
        """Number of ensemble members in this source, or 1 if not applicable."""
        ...

    @property
    @abstractmethod
    def time_size(self) -> int:
        """Number of time windows in this source."""
        ...

    @abstractmethod
    def template(self) -> "BaseTemplate":
        """Return this source without its data: what it holds and where, but not the values.

        ``template.unflatten(x)`` rebuilds a source of the same kind and shape from a flat
        ``(nodes, features)`` tensor, which is how the model builds its predictions.
        """
        ...

    @property
    def name_to_index(self) -> dict[str, int]:
        """Mapping from variable name to index along the variables axis.

        Built once per source, so it survives repeated ``batch[name]`` access.
        """
        return self._name_to_index

    @property
    def n_variables(self) -> int:
        """Number of variables along the variables axis."""
        return len(self.variables)

    def contiguous(self) -> "Source":
        """Return a new view whose underlying data tensors are contiguous."""
        return self.map_data(torch.Tensor.contiguous)

    def clone(self, **kwargs) -> "Source":
        """Return a new view with replacements, sharing fields that are not replaced.

        The result is validated like a new source: replacement ``values`` with another number of
        time steps must come with matching ``time_offsets`` (or ``time_offsets=None`` when the
        steps have no single time, e.g. a time aggregate). To pick time steps, use
        :meth:`select_time`, which keeps the offsets in step.
        """
        return replace(self, **kwargs)

    def _metadata_kwargs(self) -> dict[str, Any]:
        """Return the fields describing this source, independent of its payload."""
        return {
            "name": self.name,
            "variables": self.variables,
            "layout": self.layout,
            "statistics": self.statistics,
            "metadata": self.metadata,
            "time_offsets": self.time_offsets,
            "reference_date": self.reference_date,
        }

    def _select_variable_metadata(self, indices: Sequence[int] | torch.Tensor | slice) -> dict[str, Any]:
        """Return ``variables`` and ``statistics`` restricted to ``indices``, as clone kwargs.

        Both are indexed together, so they stay consistent with the data tensor the
        caller indexes alongside.
        """
        index = _index_list(indices, self.n_variables)
        variables = [self.variables[i] for i in index]
        statistics = {key: value[index] for key, value in self.statistics.items()}
        return {"variables": variables, "statistics": statistics}

    def select(self, **kwargs) -> "Source":
        """Return a new view restricted to the given indices along logical dimensions.

        Example
        -------
        >>> view.select(time=slice(0, 10), variables=[0, 2])
        """
        source = self
        for dim, indices in kwargs.items():
            if dim == "time":
                source = source.select_time(indices)
            elif dim == "variables":
                source = source.select_variables(indices)
            else:
                msg = f"Unsupported dimension for selection: {dim!r}. Supported dimensions are 'time' and 'variables'."
                raise ValueError(msg)
        return source

    def shift_time_reference(self, delta: datetime.timedelta) -> "Source":
        """Return the same data with its times measured from a reference moved on by ``delta``.

        The time offsets drop by ``delta`` and the reference dates advance by it, so the
        absolute time of every step is unchanged. Tabular sources also shift their point
        timedeltas. Used when a task moves its reference time, e.g. on each rollout step.
        """
        if not delta:
            return self
        return self.clone(**_shifted_time_fields(self, delta))

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = True,
        static_coord_cache: dict[str, torch.Tensor] | None = None,
    ) -> "Source":
        """Return a copy of this source with every tensor on ``device``.

        All tensor fields move together; consumers rely on that, since
        :meth:`allgather` gathers coordinates alongside data in one collective and
        does not move them itself.

        When this source's coordinates are static and ``static_coord_cache`` is given,
        the coordinate tensor crosses to the device once per run rather than once per
        batch. The cache is owned by the caller, keyed by dataset name.
        """
        device = resolve_device(device)

        coordinates = self.coordinates
        if coordinates is not None:
            if self.coordinates_are_static and static_coord_cache is not None:
                coordinates = _cached_static_coords(
                    self.name, coordinates, device, cache=static_coord_cache, non_blocking=non_blocking
                )
            else:
                coordinates = _to_device(coordinates, device, non_blocking=non_blocking)

        payload = {
            name: _to_device(getattr(self, name), device, non_blocking=non_blocking) for name in self._PAYLOAD_FIELDS
        }
        return self.clone(coordinates=coordinates, **payload)

    def pin_memory(self) -> "Source":
        """Return a copy with host memory pinned. Static coordinates are left untouched.

        Pinning static coordinates would buy nothing: with a ``static_coord_cache``
        (see :meth:`to`) they cross to the device once per run, not once per batch.
        """
        coordinates = self.coordinates
        if coordinates is not None and not self.coordinates_are_static:
            coordinates = _pin(coordinates)

        payload = {name: _pin(getattr(self, name)) for name in self._PAYLOAD_FIELDS}
        return self.clone(coordinates=coordinates, **payload)

    @abstractmethod
    def flatten(self) -> "FlatSource":
        """Return a flat source (nodes, features).

        The inverse is ``self.template().unflatten(flat.values)``.
        """
        pass

    @abstractmethod
    def select_time(self, indices: slice | Sequence[int] | int) -> "Source":
        """Return a new view restricted to the given time indices."""
        pass

    @abstractmethod
    def select_variables(self, indices: Sequence[int] | torch.Tensor | slice) -> "Source":
        """Return a new view with only the variables at ``indices``.

        The data, ``variables`` and ``statistics`` are indexed together; ``metadata`` is
        kept unchanged (see :class:`Source`).
        """
        pass

    @abstractmethod
    def map_data(self, func: Callable[[torch.Tensor], torch.Tensor], **overrides: Any) -> "Source":
        """Return a new view with ``func`` applied to each data tensor.

        For plain tensor operations (``.to(dtype)``, ``.detach()``, ``.cpu()``, ...): ``func``
        takes only the tensor, and the data is not cloned first. It is applied once to a
        gridded source and once per sample to a tabular one. Use :meth:`apply_func` for
        functions that need the source's statistics or variable indices, such as processors.

        ``func`` must not modify its input in place; return a new tensor instead.
        ``overrides`` replace other fields in the same step (e.g. ``variables`` and
        ``statistics`` when ``func`` changes the variable width).
        """
        pass

    @abstractmethod
    def apply_func(self, func: Callable, in_place: bool = False, **kwargs) -> "Source":
        """Apply a function to this view, returning a new view with the same metadata.

        ``func`` is called as ``func(tensor, statistics=..., name_to_index=..., **kwargs)`` on
        a clone of the data (or the data itself when ``in_place``). For functions of the
        tensor alone, use :meth:`map_data`.
        """
        pass

    # Structure-agnostic payload operations
    @property
    @abstractmethod
    def is_tabular(self) -> bool:
        """Whether time is folded into the grid axis (sparse observation sources)."""
        ...

    @property
    @abstractmethod
    def grid_shard_sizes(self) -> ShardSizes:
        """Grid shard sizes of the payload tensor, or ``None`` when it is not grid-sharded.

        Tabular sources shard per time window, not along one grid axis, so they report ``None``.
        """
        ...

    @property
    @abstractmethod
    def condition_shape(self) -> tuple[int, int, int, int, int]:
        """``(batch, 1, ensemble, 1, 1)`` shape of a per-sample, per-member condition (e.g. a noise level)."""
        ...

    @abstractmethod
    def zip_map_data(self, fn: Callable[..., torch.Tensor], *others: "Source") -> "Source":
        """Return a new view with ``fn(self_payload, *other_payloads)`` applied sample by sample.

        ``others`` must have the same structure as this source.
        """
        ...

    @abstractmethod
    def map_with_condition(
        self,
        fn: Callable[..., torch.Tensor],
        condition: torch.Tensor,
        *others: "Source",
    ) -> "Source":
        """Return a new view with ``fn(self_payload, *other_payloads, condition)`` applied.

        ``condition`` is a 5-D ``(batch, 1, ensemble, 1, 1)`` per-sample, per-member tensor
        (e.g. a noise level); each sample receives the slice that broadcasts against it.
        """
        ...

    @abstractmethod
    def condition_per_sample(self, condition: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """Return ``condition`` (see :meth:`map_with_condition`) laid out like this source's payload."""
        ...

    def randn_like(self, model_comm_group: ProcessGroup | None = None) -> "Source":
        """Return standard Gaussian noise shaped and described like this source, in its dtype.

        See :meth:`BaseTemplate.randn` for how noise is drawn when the nodes are split across ranks.
        """
        return self.template().randn(self.dtype, model_comm_group)

    @abstractmethod
    def pairwise(self, other: "Source", func: Callable[..., torch.Tensor], *args: Any, **kwargs) -> torch.Tensor:
        """Apply the tensor-level ``func(pred, target, layout=..., ...)`` to this view and ``other``.

        Tabular sources call ``func`` once per sample and average over non-empty samples.
        """
        ...

    def _check_same_structure(self, others: Sequence["Source"]) -> None:
        """Raise when ``others`` do not share this source's gridded/tabular structure."""
        for other in others:
            if other.is_tabular != self.is_tabular:
                msg = "Cannot combine gridded and tabular transport data."
                raise TypeError(msg)

    @abstractmethod
    def shard(self, group: ProcessGroup | None) -> "Source":
        """Split this source across ``group`` along its grid axis.

        The inverse of :meth:`allgather`, and deliberately its neighbour: shard
        *descriptors* travel with the data, so the operations that create and
        consume them belong together rather than one being a static method on the
        model.

        Returns self when the source is already sharded, or when the group spans a
        single rank.
        """
        pass

    @abstractmethod
    def allgather(self, group: ProcessGroup | None) -> "Source":
        """Allgather this view across the given process group.

        This is a collective operation that synchronizes all processes in
        the group. The view's data and coordinates are allgathered, while
        metadata like layout and variables are unchanged.

        shard_sizes is None means the view is replicated (not sharded), and
        implementations must then return self unchanged. allgather is therefore
        idempotent and safe to call defensively - callers rely on that, since the batch is
        gathered once in on_after_batch_transfer (when model.keep_batch_sharded is
        false) and again by the validation diagnostics.

        shard_sizes records one entry per rank of the group the view was sharded over,
        so gathering must use that same group; implementations validate this and raise
        ValueError on a mismatch rather than mis-gathering or hanging.

        Parameters
        ----------
        group : ProcessGroup or None
            The process group to allgather across. None means single-rank, i.e. the
            view is already complete.

        Returns
        -------
        Source
            A new view with allgathered data, or self when already full-grid.
        """
        pass

    def _index_vars(self, tensor: torch.Tensor, indices: Sequence[int] | torch.Tensor | slice) -> torch.Tensor:
        """Index ``tensor`` along the variable axis.

        Selecting all variables in order returns ``tensor`` itself and a contiguous block of indices is
        a view, so neither copies; any other selection is an ``index_select`` copy.
        """
        var_dim = self.layout.axis("variables", ndim=tensor.ndim)
        if isinstance(indices, slice):
            slicer: list[Any] = [slice(None)] * tensor.ndim
            slicer[var_dim] = indices
            return tensor[tuple(slicer)]
        if isinstance(indices, torch.Tensor):
            if indices.device.type != "cpu":
                # Inspecting device indices on the host would sync, so always copy.
                return tensor.index_select(var_dim, indices.to(device=tensor.device, dtype=torch.long))
            indices = indices.tolist()
        positions = list(indices)
        if positions and positions == list(range(positions[0], positions[0] + len(positions))):
            if positions[0] == 0 and len(positions) == tensor.shape[var_dim]:
                return tensor
            return tensor.narrow(var_dim, positions[0], len(positions))
        return tensor.index_select(var_dim, torch.as_tensor(positions, dtype=torch.long, device=tensor.device))

    def __repr__(self) -> str:
        console = Console(record=True, width=120)
        with console.capture() as capture:
            console.print(self.tree())
        return capture.get()

    @abstractmethod
    def tree(self, prefix: str = "") -> Tree: ...


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class BaseTemplate(ABC):
    """A source without its data: what it holds (variables) and where (its nodes).

    A template describes a source completely except for the values: the dataset name,
    variables and layout, its nodes (coordinates and, for tabular data, timedeltas and
    time windows), its shard sizes and its batch, ensemble and time sizes. It is what the
    model is asked to predict: the model decodes at the template's nodes and names the
    output channels after the template's variables.

    Get one from an existing source with :meth:`Source.template`, or build one directly
    when there is no data (e.g. for inference). Use :class:`GriddedTemplate` or
    :class:`TabularTemplate`.

    Parameters
    ----------
    name : str
        Dataset name.
    variables : list[str]
        The variables to decode, in order. Must be unique.
    layout : TensorLayout
        Layout of the source that :meth:`unflatten` builds.
    statistics : Mapping[str, Any], optional
        Per-statistic arrays over ``variables``. Not needed to decode; carried along for
        whoever needs them afterwards, e.g. to un-normalise the prediction.
    metadata : Mapping[str, Any], optional
        Free-form per-source metadata, passed on to the built source. Kept unchanged by
        :meth:`select_variables` and :meth:`with_variables`: per-variable entries are the
        caller's to update.
    time_offsets : tuple[datetime.timedelta, ...], optional
        One offset per time step (gridded) or window (tabular), measured from the samples'
        reference time; shared by every sample. ``None`` when unknown.
    reference_date : list[datetime.datetime], optional
        One absolute reference date per sample, so ``reference_date[b] + time_offsets[t]``
        is the time of step ``t`` of sample ``b``. ``None`` when unknown.
    """

    name: str
    variables: list[str]
    layout: TensorLayout
    statistics: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    time_offsets: TimeOffsets | None = None
    reference_date: list[datetime.datetime] | None = None

    def __post_init__(self) -> None:
        if self.variables is None or len(set(self.variables)) != len(self.variables):
            msg = f"{self.__class__.__name__} {self.name!r} requires unique variable names."
            raise ValueError(msg)
        _normalise_time_fields(self)
        _check_time_fields(self)

    def shift_time_reference(self, delta: datetime.timedelta) -> "BaseTemplate":
        """Return the same nodes with their times measured from a reference moved on by ``delta``.

        See :meth:`Source.shift_time_reference`.
        """
        if not delta:
            return self
        return replace(self, **_shifted_time_fields(self, delta))

    @property
    def n_variables(self) -> int:
        """Number of variables to decode."""
        return len(self.variables)

    def _metadata_kwargs(self) -> dict[str, Any]:
        """Return the fields shared with the source that :meth:`unflatten` builds."""
        return {
            "name": self.name,
            "variables": self.variables,
            "layout": self.layout,
            "statistics": self.statistics,
            "metadata": self.metadata,
            "time_offsets": self.time_offsets,
            "reference_date": self.reference_date,
        }

    def select_variables(self, indices: Sequence[int] | torch.Tensor | slice) -> "BaseTemplate":
        """Return the same nodes with only the variables at ``indices``.

        ``variables`` and ``statistics`` are indexed together; ``metadata`` is kept unchanged.
        """
        index = _index_list(indices, self.n_variables)
        variables = [self.variables[i] for i in index]
        statistics = {key: value[index] for key, value in self.statistics.items()}
        return replace(self, variables=variables, statistics=statistics)

    def with_variables(self, variables: list[str], statistics: Mapping[str, Any] | None = None) -> "BaseTemplate":
        """Return the same nodes with other variables to decode.

        ``statistics`` should cover exactly ``variables``; it defaults to none. ``metadata``
        is kept unchanged, so any per-variable entries in it must be replaced by the caller,
        e.g. with :func:`dataclasses.replace`.
        """
        return replace(self, variables=list(variables), statistics={} if statistics is None else statistics)

    def with_ensemble_size(self, ensemble_size: int) -> "BaseTemplate":
        """Return the same template for ``ensemble_size`` members per sample."""
        return replace(self, ensemble_size=ensemble_size)

    # Every subclass also provides ``batch_size``, ``ensemble_size``, ``time_size``,
    # ``coordinates``, ``shard_sizes`` and ``coordinates_are_static``, as fields or properties.
    # They are not declared here: a dataclass field in a subclass cannot override a property.

    @abstractmethod
    def shard(self, group: ProcessGroup | None) -> "BaseTemplate":
        """Return this rank's part of the nodes when split across ``group``, as :meth:`Source.shard` splits a source.

        A template that is already sharded, or a ``group`` that is not distributed, gives back the template itself.
        """
        ...

    @abstractmethod
    def flatten(self) -> "FlatSource":
        """Return the flat nodes (``values=None``): the decoder's target coordinates, timedeltas and sizes."""
        ...

    @abstractmethod
    def randn(self, dtype: torch.dtype, model_comm_group: ProcessGroup | None = None) -> Source:
        """Return a source described by this template, filled with standard Gaussian noise.

        The noise is on the device of the template's nodes. When the nodes are split across
        ``model_comm_group``, each rank draws the noise for all nodes of the group and keeps its own part
        (see :func:`anemoi.models.distributed.noise.draw_noise`).
        """
        ...

    @abstractmethod
    def flat_sizes(self) -> tuple[ShardSizes, tuple[int, ...] | None]:
        """Return the ``shard_sizes`` and ``batch_sizes`` that :meth:`flatten` gives, without building its nodes."""
        ...

    @abstractmethod
    def unflatten(self, data: torch.Tensor) -> Source:
        """Build a source from ``data``, a flat ``(nodes, features)`` tensor laid out like :meth:`flatten`.

        The source's variables, statistics and metadata are the template's.
        """
        ...


def _normalise_time_fields(obj: Source | BaseTemplate) -> None:
    """Convert ``time_offsets`` and ``reference_date`` of a frozen source or template to plain datetimes."""
    object.__setattr__(obj, "time_offsets", as_time_offsets(obj.time_offsets))
    object.__setattr__(obj, "reference_date", as_reference_dates(obj.reference_date))


def _check_time_fields(obj: Source | BaseTemplate) -> None:
    """Raise unless the time offsets match the time size and the reference dates the batch size."""
    owner = f"{obj.__class__.__name__} {obj.name!r}"
    if obj.time_offsets is not None:
        check_time_offsets(owner, obj.time_offsets, obj.time_size)
    if obj.reference_date is not None and len(obj.reference_date) != obj.batch_size:
        msg = f"{owner} has {obj.batch_size} samples but {len(obj.reference_date)} reference dates."
        raise ValueError(msg)


def _shifted_time_fields(obj: Source | BaseTemplate, delta: datetime.timedelta) -> dict[str, Any]:
    """Return the time fields of ``obj`` re-measured from a reference moved on by ``delta``."""
    fields = {
        "time_offsets": shift_time_offsets(obj.time_offsets, delta),
        "reference_date": shift_reference_dates(obj.reference_date, delta),
    }
    timedeltas = getattr(obj, "timedeltas", None)
    if timedeltas is not None:
        seconds = delta.total_seconds()
        fields["timedeltas"] = [t - seconds for t in timedeltas]
    return fields


def time_tree_lines(obj: Source | BaseTemplate) -> list[str]:
    """Return the lines describing the time information of ``obj`` in a :meth:`Source.tree`."""
    lines = []
    if obj.time_offsets is not None:
        lines.append(f"Time offsets: {format_time_offsets(obj.time_offsets)}")
    if obj.reference_date is not None:
        dates = ", ".join(d.isoformat() for d in obj.reference_date)
        lines.append(f"Reference dates: [{dates}]")
    return lines
