# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The time axis of samples, sources and templates.

Every entry of a time axis (a gridded step or a tabular window) has a time offset, measured from the
sample's reference time (relative offset 0), and every sample may know the absolute date of that reference.
So ``valid_time[b, t] = reference[b] + offsets[t]``. The offsets are shared by every sample of a batch,
because the models fold the time steps into their features; the reference date is one per sample.

:class:`TimeAxis` owns these invariants and the two operations that move a time axis:

- :meth:`TimeAxis.rebase` measures the same absolute times from another reference (the offsets drop by
  the shift, the reference dates advance by it), e.g. targets measured from a later forecast time;
- :meth:`TimeAxis.translate` moves the data along time (the offsets are unchanged, the reference dates
  advance), e.g. the input windows of the next rollout step.
"""

import datetime
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from typing import Self

import numpy as np

from anemoi.utils.dates import frequency_to_string

Offsets = tuple[datetime.timedelta, ...]
References = tuple[datetime.datetime, ...]


def as_timedelta(value: Any) -> datetime.timedelta:
    """Return ``value`` (a :class:`datetime.timedelta` or :class:`numpy.timedelta64`) as a timedelta."""
    if isinstance(value, datetime.timedelta):
        return value
    if isinstance(value, np.timedelta64):
        return datetime.timedelta(seconds=int(value.astype("timedelta64[s]").astype(np.int64)))
    msg = f"Expected a datetime.timedelta or numpy.timedelta64 time offset, got {type(value).__name__}: {value!r}."
    raise TypeError(msg)


def as_datetime(value: Any) -> datetime.datetime:
    """Return ``value`` (a :class:`datetime.datetime` or :class:`numpy.datetime64`) as a datetime."""
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[s]").astype(datetime.datetime)
    msg = f"Expected a datetime.datetime or numpy.datetime64 date, got {type(value).__name__}: {value!r}."
    raise TypeError(msg)


def format_offsets(offsets: Iterable[datetime.timedelta]) -> str:
    """Return the offsets as a short human-readable string, e.g. ``[-6h, 0h, 6h]``."""

    def _fmt(offset: datetime.timedelta) -> str:
        if offset < datetime.timedelta(0):
            return "-" + frequency_to_string(-offset)
        return frequency_to_string(offset)

    return "[" + ", ".join(_fmt(o) for o in offsets) + "]"


@dataclass(frozen=True, slots=True)
class TimeAxis:
    """When the entries of a time axis are: shared offsets from a reference, and the reference date per sample.

    Parameters
    ----------
    offsets : Sequence[datetime.timedelta | numpy.timedelta64]
        One offset per entry of the time axis, measured from the reference time.
    reference : Sequence[datetime.datetime | numpy.datetime64], optional
        The absolute date of the reference time, one per sample: a single date for a sample, one
        per sample for a collated source or a template. ``None`` when the dates are unknown, so
        only the relative offsets are known.
    """

    offsets: Offsets
    reference: References | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "offsets", tuple(as_timedelta(o) for o in self.offsets))
        if self.reference is not None:
            if isinstance(self.reference, datetime.datetime | np.datetime64):
                msg = f"TimeAxis takes one reference date per sample, got the single date {self.reference!r}."
                raise TypeError(msg)
            object.__setattr__(self, "reference", tuple(as_datetime(d) for d in self.reference))

    @property
    def time_size(self) -> int:
        """Number of entries along the time axis."""
        return len(self.offsets)

    @property
    def batch_size(self) -> int | None:
        """Number of samples the reference dates describe, or ``None`` when they are unknown."""
        return None if self.reference is None else len(self.reference)

    def check(self, owner: str, time_size: int, batch_size: int) -> None:
        """Raise unless there is one offset per time step of ``owner`` and one reference date per sample."""
        if self.time_size != time_size:
            msg = (
                f"{owner} has {time_size} time steps but {self.time_size} time offsets {format_offsets(self.offsets)}."
            )
            raise ValueError(msg)
        if self.reference is not None and len(self.reference) != batch_size:
            msg = f"{owner} has {batch_size} samples but {len(self.reference)} reference dates."
            raise ValueError(msg)

    def select(self, indices: Sequence[int]) -> Self:
        """Return the entries at ``indices`` (already resolved to ints), still measured from the same reference."""
        return TimeAxis(tuple(self.offsets[i] for i in indices), self.reference)

    def concat(self, *others: Self) -> Self:
        """Return the entries of ``others`` appended after this axis's; all must share the reference dates."""
        for other in others:
            if other.reference != self.reference:
                msg = (
                    f"Cannot join time axes measured from different reference dates: "
                    f"{self.reference} and {other.reference}."
                )
                raise ValueError(msg)
        return TimeAxis(tuple(o for axis in (self, *others) for o in axis.offsets), self.reference)

    def rebase(self, delta: datetime.timedelta) -> Self:
        """Return the same absolute times measured from a reference moved on by ``delta``."""
        return TimeAxis(tuple(o - delta for o in self.offsets), self._moved_reference(delta))

    def translate(self, delta: datetime.timedelta) -> Self:
        """Return the same offsets from a reference moved on by ``delta``: every entry moves on in time."""
        return TimeAxis(self.offsets, self._moved_reference(delta))

    def with_reference(self, reference: Sequence[Any] | None) -> Self:
        """Return the same offsets from the given reference dates (``None`` to forget them)."""
        return TimeAxis(self.offsets, reference)

    def valid_times(self) -> np.ndarray:
        """Return the absolute time of every entry of every sample, as ``datetime64[s]`` of shape ``(batch, time)``."""
        if self.reference is None:
            msg = "The valid times are unknown: the time axis has no reference date."
            raise ValueError(msg)
        return np.array([[d + o for o in self.offsets] for d in self.reference], dtype="datetime64[s]").reshape(
            len(self.reference), len(self.offsets)
        )

    @classmethod
    def collate(cls, name: str, axes: Sequence[Self | None]) -> Self | None:
        """Return the time axis of the samples' batch: shared offsets, and the samples' reference dates in order.

        The samples all know their time axis or none does, and all know their reference date or
        none does; ``None`` when no sample knows its time axis.
        """
        n_unset = sum(axis is None for axis in axes)
        if n_unset == len(axes):
            return None
        if n_unset:
            msg = f"Dataset {name!r} mixes samples with and without a time axis ({n_unset} of {len(axes)} without)."
            raise ValueError(msg)

        first = axes[0]
        for index, axis in enumerate(axes[1:], start=1):
            if axis.offsets != first.offsets:
                msg = (
                    f"Dataset {name!r}: sample {index} has the time offsets {format_offsets(axis.offsets)} but "
                    f"sample 0 has {format_offsets(first.offsets)}; every sample of a batch must share its offsets."
                )
                raise ValueError(msg)

        n_undated = sum(axis.reference is None for axis in axes)
        if n_undated == len(axes):
            return cls(first.offsets)
        if n_undated:
            msg = (
                f"Dataset {name!r} mixes samples with and without a reference date "
                f"({n_undated} of {len(axes)} without)."
            )
            raise ValueError(msg)
        return cls(first.offsets, tuple(d for axis in axes for d in axis.reference))

    def _moved_reference(self, delta: datetime.timedelta) -> References | None:
        return None if self.reference is None else tuple(d + delta for d in self.reference)

    def __str__(self) -> str:
        offsets = format_offsets(self.offsets)
        if self.reference is None:
            return offsets
        if len(set(self.reference)) == 1:
            return f"{offsets} from {self.reference[0].isoformat()}"
        return f"{offsets} from [{', '.join(d.isoformat() for d in self.reference)}]"
