# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from typing import ClassVar
from typing import Self

import torch

from anemoi.models.data.layout import TensorLayout
from anemoi.models.data.sample import sample_registry
from anemoi.models.data.sample.base import BaseSample
from anemoi.models.data.sample.base import host_float32
from anemoi.models.data.sources import TabularSource
from anemoi.models.data.sources import TabularTemplate
from anemoi.models.data.time import TimeAxis
from anemoi.models.distributed.shapes import ShardSizes


@sample_registry.register("tabular")
@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class TabularSample(BaseSample):
    """A sample of points that change from sample to sample (e.g. observations).

    ``values`` is ``(ensemble, grid, variables)``. The time windows are stacked along
    the grid axis and described by :attr:`boundaries`.

    Parameters
    ----------
    timedeltas : torch.Tensor
        ``(N,)`` time offset of each point, in seconds.
    boundaries : tuple[slice, ...]
        One slice per time window along the grid axis. The windows' times are given by
        :attr:`time`.
    shard_sizes : list[ShardSizes], optional
        Read-time sharding descriptor, one per time window.
    """

    timedeltas: torch.Tensor
    boundaries: tuple[slice, ...]
    shard_sizes: list[ShardSizes] | None = None

    source_type: ClassVar[type[TabularSource]] = TabularSource
    template_type: ClassVar[type[TabularTemplate]] = TabularTemplate
    REQUIRED_AXES: ClassVar[tuple[str, ...]] = ("grid", "variables")
    OPTIONAL_AXES: ClassVar[tuple[str, ...]] = ("ensemble",)
    _DYNAMIC_ATTRS: ClassVar[tuple[str, ...]] = ("coordinates", "timedeltas", "boundaries", "shard_sizes")
    # Unsharded samples collate to ``shard_sizes=None``: :class:`TabularSource` reads that as
    # replicated, whereas a list of ``None`` entries would wrongly read as sharded.
    _OPTIONAL_DYNAMIC_ATTRS: ClassVar[tuple[str, ...]] = ("shard_sizes",)

    def _validate_layout(self) -> None:
        if self.layout.has_axis("time") or self.layout.has_axis("batch"):
            msg = (
                f"{self.__class__.__name__} requires a layout without time and batch axes; the time windows are "
                f"given by 'boundaries' and the batch is a list. Got {self.layout!r}."
            )
            raise ValueError(msg)

    @property
    def time_size(self) -> int:
        """Number of time windows, taken from :attr:`boundaries`."""
        return len(self.boundaries)

    def with_time_reference(self, reference_date: Any, time_offsets: Sequence[Any]) -> Self:
        """Return the sample with its windows placed at ``reference_date + time_offsets``.

        The point timedeltas the reader gives are measured from each window's own date; they are
        shifted by that window's offset, so they are measured from the reference time too and an
        earlier window has more negative timedeltas than a later one. This happens once: a sample
        that already has a time axis is refused, so the points are never shifted twice (to move the
        reference afterwards, see :meth:`~anemoi.models.data.sources.Source.rebase_time`).
        """
        if self.time is not None:
            msg = (
                f"{self.__class__.__name__}: the windows are already measured from a reference time "
                f"({self.time}); shifting their points again would move them twice."
            )
            raise ValueError(msg)
        time = TimeAxis(time_offsets, None if reference_date is None else (reference_date,))
        time.check(self.__class__.__name__, self.time_size, batch_size=1)
        shift = torch.zeros_like(self.timedeltas)
        for window, offset in zip(self.boundaries, time.offsets, strict=True):
            shift[window] = offset.total_seconds()
        return replace(self, time=time, timedeltas=self.timedeltas + shift)

    @classmethod
    def _collate_layout(cls, layout: TensorLayout) -> TensorLayout:
        """Return the layout of the collated source, given the per-sample ``layout``."""
        return layout

    @classmethod
    def _collate_data(cls, samples: Sequence[Self]) -> list[torch.Tensor]:
        """Collate the per-sample data tensors into a list of tensors."""
        return [s.values for s in samples]

    @classmethod
    def from_validated(
        cls,
        *,
        n_points: int,
        device: torch.device | None,
        timedeltas: Any = None,
        boundaries: Sequence[slice | tuple[int, int]] | None = None,
        **common: Any,
    ) -> Self:
        """Convert the ``timedeltas`` to float32 and the ``(start, stop)`` boundaries to slices."""
        timedeltas, boundaries = cls._validate_time_windows(n_points, device, timedeltas, boundaries)
        return cls(**common, timedeltas=timedeltas, boundaries=boundaries)

    @classmethod
    def template_from_validated(
        cls,
        *,
        n_points: int,
        device: torch.device | None,
        coordinates: torch.Tensor,
        timedeltas: Any = None,
        boundaries: Sequence[slice | tuple[int, int]] | None = None,
        shard_sizes: list[ShardSizes] | None = None,
        batch_size: int = 1,
        time_size: int | None = None,
        time: TimeAxis | None = None,
        **common: Any,
    ) -> TabularTemplate:
        """Build a :class:`TabularTemplate` whose ``batch_size`` samples all share this geometry.

        The geometry describes one sample, as for :meth:`from_validated`. A tabular template
        keeps it per sample and takes its batch and time sizes from those lists, so the
        geometry is repeated ``batch_size`` times. ``time_size`` is not used: the decoded time
        windows are the ``boundaries`` the caller asked for, each point placed by its timedelta.
        """
        del time_size
        timedeltas, boundaries = cls._validate_time_windows(n_points, device, timedeltas, boundaries)
        common["layout"] = cls._collate_layout(common["layout"])
        return cls.template_type(
            **common,
            coordinates=[coordinates] * batch_size,
            timedeltas=[timedeltas] * batch_size,
            boundaries=[boundaries] * batch_size,
            shard_sizes=None if shard_sizes is None else [shard_sizes] * batch_size,
            time=cls._template_time(time, batch_size),
        )

    @staticmethod
    def _validate_time_windows(
        n_points: int,
        device: torch.device | None,
        timedeltas: Any,
        boundaries: Sequence[slice | tuple[int, int]] | None,
    ) -> tuple[torch.Tensor, tuple[slice, ...]]:
        """Return the ``timedeltas`` as float32 and the ``(start, stop)`` boundaries as slices, checked."""
        if timedeltas is None or boundaries is None:
            msg = "tabular samples require timedeltas and boundaries."
            raise ValueError(msg)

        if not (torch.is_tensor(timedeltas) and timedeltas.dtype == torch.float32):
            timedeltas = torch.from_numpy(host_float32(timedeltas))
        timedeltas = timedeltas.reshape(-1).to(device)
        if timedeltas.shape[0] != n_points:
            msg = f"{timedeltas.shape[0]} timedeltas were given for {n_points} points."
            raise ValueError(msg)

        boundaries = tuple(b if isinstance(b, slice) else slice(int(b[0]), int(b[1])) for b in boundaries)
        if any(b.stop is not None and b.stop > n_points for b in boundaries):
            msg = f"boundaries {boundaries} extend past the {n_points} points of the sample."
            raise ValueError(msg)

        return timedeltas, boundaries
