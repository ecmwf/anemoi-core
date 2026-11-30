# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The base class of the samples, and the helpers shared by its kinds."""

from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from typing import Any
from typing import ClassVar
from typing import Self

import numpy as np
import torch

from anemoi.models.data.layout import TensorLayout
from anemoi.models.data.sources import BaseTemplate
from anemoi.models.data.sources import Source
from anemoi.models.data.time import TimeAxis


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class BaseSample(ABC):
    """One dataset's contribution to one sample, as produced by a data reader.

    Everything needed to build the collated :class:`~anemoi.models.data.sources.Source` travels with the sample, so
    collation needs no side channel. Build samples with :func:`~anemoi.models.data.sample.create_batched_struct`; each
    kind is registered in :data:`~anemoi.models.data.sample.sample_registry`.

    Subclasses must implement :meth:`from_validated`, :meth:`_collate_layout` and
    :meth:`_collate_data`, and set the class variable :attr:`source_type` to the
    :class:`Source` subclass to collate into. Each field is either metadata, listed in
    :attr:`_METADATA_ATTRS`, shared by every sample and checked by :meth:`_collate_metadata`,
    or dynamic, listed in :attr:`_DYNAMIC_ATTRS` and kept per sample by
    :meth:`_collate_dynamic_attrs`.

    Parameters
    ----------
    values : torch.Tensor or None
        The sample's data, laid out per :attr:`layout`. ``None`` for a sample that
        only describes its geometry (e.g. an inference target template); such a sample
        cannot be collated into a :class:`Source`.
    variables : list[str]
        Variable names along the layout's ``variables`` axis, in order.
    layout : TensorLayout
        The **per-sample** layout, without a batch axis.
    coordinates : torch.Tensor
        ``(N, 2)`` ``(latitude, longitude)`` of each point, in **radians**.
    statistics : Mapping[str, Any], optional
        Per-statistic arrays over the variable axis, as produced by ``anemoi-datasets``.
    time : TimeAxis, optional
        When the entries of the time axis (gridded steps or tabular windows) are: one offset per
        entry from the sample's reference time, and the reference date of this one sample (see
        :class:`~anemoi.models.data.time.TimeAxis`). ``None`` when unknown.
    """

    values: torch.Tensor | None
    variables: list[str]
    layout: TensorLayout
    coordinates: torch.Tensor
    statistics: Mapping[str, Any] = field(default_factory=dict)
    time: TimeAxis | None = None

    def __post_init__(self) -> None:
        """Check the kind's layout, then the time axis against it."""
        self._validate_layout()
        if self.time is not None:
            if not isinstance(self.time, TimeAxis):
                msg = f"{self.__class__.__name__}.time must be a TimeAxis or None, got {type(self.time).__name__}."
                raise TypeError(msg)
            if self.time_size is not None:
                self.time.check(self.__class__.__name__, self.time_size, batch_size=1)

    @abstractmethod
    def _validate_layout(self) -> None:
        """Raise unless the per-sample layout has the axes this kind requires and none it forbids."""
        ...

    @property
    @abstractmethod
    def time_size(self) -> int | None:
        """Number of entries along the sample's time axis, or ``None`` when the sample has no data to tell."""
        ...

    def with_time_reference(self, reference_date: Any, time_offsets: Sequence[Any]) -> Self:
        """Return the sample with its time steps placed at ``reference_date + time_offsets``.

        ``reference_date`` may be ``None`` when only the offsets are known.
        """
        return replace(self, time=TimeAxis(time_offsets, None if reference_date is None else (reference_date,)))

    @classmethod
    @abstractmethod
    def from_validated(
        cls,
        *,
        n_points: int,
        device: torch.device | None,
        coordinates: torch.Tensor,
        **kwargs: Any,
    ) -> Self:
        """Build a sample from inputs already checked by :func:`create_batched_struct`.

        ``coordinates`` is an ``(N, 2)`` tensor of ``(latitude, longitude)`` in radians.
        ``kwargs`` holds the other common fields, already converted, plus the arguments
        specific to this kind, which the subclass validates and converts here. ``n_points``
        is the number of points and ``device`` the data's device (``None`` without data).
        """
        ...

    @classmethod
    def template_from_validated(
        cls,
        *,
        n_points: int,
        device: torch.device | None,
        **kwargs: Any,
    ) -> BaseTemplate:
        """Build a :attr:`template_type` from inputs already checked by :func:`create_batched_struct`.

        ``kwargs`` holds the common fields as for :meth:`from_validated`, plus the dataset
        ``name``, the ``batch_size``, ``ensemble_size`` and ``time_size`` of the batch to
        decode, and the arguments specific to this kind. The default passes them on
        unchanged, except for the per-sample ``layout``, which becomes the layout of the
        collated source as in :meth:`collate`, and the ``time``, whose reference date is
        repeated for each of the ``batch_size`` samples; a kind whose template describes its
        geometry differently converts them.
        """
        del n_points, device
        kwargs["layout"] = cls._collate_layout(kwargs["layout"])
        kwargs["time"] = cls._template_time(kwargs.get("time"), kwargs.get("batch_size", 1))
        return cls.template_type(**kwargs)

    @staticmethod
    def _template_time(time: TimeAxis | None, batch_size: int) -> TimeAxis | None:
        """Return the one sample's time axis repeated for the ``batch_size`` samples of a template."""
        if time is None or time.reference is None:
            return time
        return time.with_reference(time.reference * batch_size)

    # The :class:`Source` subclass this kind collates into.
    source_type: ClassVar[type[Source]]

    # The :class:`BaseTemplate` subclass this kind uses for inference target templates.
    template_type: ClassVar[type[BaseTemplate]]

    # Axes a caller's layout must name (see :func:`~anemoi.models.data.sample.create_batched_struct`).
    REQUIRED_AXES: ClassVar[tuple[str, ...]] = ("grid", "variables")

    # Axes a caller may leave out of its tensor and layout: they are inserted with size 1, so every
    # sample of a kind carries them (as the training readers emit them), and a prediction is returned
    # without them when the target template leaves them out.
    OPTIONAL_AXES: ClassVar[tuple[str, ...]] = ()

    # Fields that describe the dataset rather than the sample: identical across the batch.
    _METADATA_ATTRS: ClassVar[tuple[str, ...]] = ("variables", "statistics")

    # Fields that vary between samples, kept as one value per sample by :meth:`_collate_dynamic_attrs`.
    _DYNAMIC_ATTRS: ClassVar[tuple[str, ...]] = ()

    # Dynamic fields that may be ``None``: collated to ``None`` when unset in every sample.
    _OPTIONAL_DYNAMIC_ATTRS: ClassVar[tuple[str, ...]] = ()

    @classmethod
    @abstractmethod
    def _collate_layout(cls, layout: TensorLayout) -> TensorLayout:
        """Return the layout of the collated source, given the per-sample ``layout``."""
        ...

    @classmethod
    @abstractmethod
    def _collate_data(cls, samples: Sequence[Self]) -> torch.Tensor | list[torch.Tensor]:
        """Collate the per-sample data tensors into a single tensor or a list of tensors."""
        ...

    @classmethod
    def _collate_dynamic_attrs(cls, samples: Sequence[Self]) -> dict[str, Any]:
        """Return the fields in :attr:`_DYNAMIC_ATTRS` as lists of one value per sample.

        A field of :attr:`_OPTIONAL_DYNAMIC_ATTRS` that is ``None`` in every sample collates to
        ``None`` rather than a list of ``None``; a mix of set and unset values is rejected.
        """
        attrs = {attr: [getattr(s, attr) for s in samples] for attr in cls._DYNAMIC_ATTRS}
        for attr in cls._OPTIONAL_DYNAMIC_ATTRS:
            values = attrs[attr]
            n_unset = sum(value is None for value in values)
            if n_unset == len(values):
                attrs[attr] = None
            elif n_unset:
                msg = f"The batch mixes samples with and without {attr!r} ({n_unset} of {len(values)} without)."
                raise ValueError(msg)
        return attrs

    @classmethod
    def _collate_metadata(cls, name: str, samples: Sequence[Self]) -> dict[str, Any]:
        """Return the dataset-level fields, checking every sample agrees with the first.

        The layout is metadata too: every sample shares it, and :meth:`_collate_layout`
        turns it into the collated layout. The first sample's values are kept, so a
        tensor such as the static coordinates is passed on by reference.
        """
        first_sample = samples[0]
        for attr in (*cls._METADATA_ATTRS, "layout"):
            expected = getattr(first_sample, attr)
            for index, sample in enumerate(samples[1:], start=1):
                if not _same_metadata(getattr(sample, attr), expected):
                    msg = (
                        f"Dataset {name!r}: sample {index} has a different {attr!r} from sample 0; "
                        f"every sample of a dataset must share its {attr!r}."
                    )
                    raise ValueError(msg)

        metadata = {attr: getattr(first_sample, attr) for attr in cls._METADATA_ATTRS}
        metadata["layout"] = cls._collate_layout(first_sample.layout)
        return metadata

    @classmethod
    def collate(cls, name: str, samples: Sequence[Self]) -> Source:
        """Collate the samples of one dataset into a batched :attr:`source_type`.

        The metadata (variables, statistics, layout) is shared by the samples and taken
        once; the time axis shares its offsets and keeps one reference date per sample (see
        :meth:`TimeAxis.collate`); the data and the per-sample fields are combined by the
        kind's hooks. Samples without data are rejected: a :class:`Source` always holds data.
        """
        n_without_data = sum(s.values is None for s in samples)
        if n_without_data:
            if n_without_data < len(samples):
                msg = (
                    f"Dataset {name!r} mixes samples with and without data "
                    f"({n_without_data} of {len(samples)} without data)."
                )
            else:
                msg = (
                    f"Dataset {name!r} has samples without data, which cannot be collated into a "
                    f"{cls.source_type.__name__}; use a template (see Source.template) to describe a "
                    "source without data."
                )
            raise ValueError(msg)

        metadata = cls._collate_metadata(name, samples)
        attrs = cls._collate_dynamic_attrs(samples)
        data = cls._collate_data(samples)
        validate_layout_against(name, metadata["layout"], data)
        time = TimeAxis.collate(name, [s.time for s in samples])

        return cls.source_type(name=name, values=data, time=time, **metadata, **attrs)


def _same_metadata(value: Any, expected: Any) -> bool:
    """Return whether two metadata values are equal, NaNs included.

    Identity is checked first, so a reader that hands every sample the same object
    (e.g. its cached statistics) pays nothing; otherwise tensors and arrays are compared
    by value, and mappings and sequences element by element.
    """
    if value is expected:
        return True
    if isinstance(value, torch.Tensor) or isinstance(expected, torch.Tensor):
        if not (isinstance(value, torch.Tensor) and isinstance(expected, torch.Tensor)):
            return False
        if value.shape != expected.shape or value.dtype != expected.dtype or value.device != expected.device:
            return False
        if value.is_floating_point() or value.is_complex():
            return bool(((value == expected) | (value.isnan() & expected.isnan())).all())
        return torch.equal(value, expected)
    if isinstance(value, np.ndarray) or isinstance(expected, np.ndarray):
        value, expected = np.asarray(value), np.asarray(expected)
        return value.shape == expected.shape and np.array_equal(
            value, expected, equal_nan=value.dtype.kind in "fc" and expected.dtype.kind in "fc"
        )
    if isinstance(value, Mapping) and isinstance(expected, Mapping):
        return value.keys() == expected.keys() and all(_same_metadata(value[k], expected[k]) for k in value)
    if isinstance(value, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(value) == len(expected) and all(_same_metadata(v, e) for v, e in zip(value, expected, strict=True))
    return bool(value == expected)


def validate_layout_against(name: str, layout: TensorLayout, data: torch.Tensor | list[torch.Tensor]) -> None:
    """Check that ``layout`` describes the collated tensor, or each tensor of a list.

    Every tensor must have exactly as many dimensions as the layout has axes, and every
    non-None axis position must be a valid axis of it. Catches reader-side mistakes
    early instead of letting them surface as cryptic errors deep inside model code.
    """
    tensors = data if isinstance(data, list) else [data]
    for i, tensor in enumerate(tensors):
        if tensor.ndim != layout.ndim:
            where = f"sample {i} of the collated data" if isinstance(data, list) else "the collated data"
            msg = (
                f"TensorLayout for dataset {name!r} describes {layout.ndim} axes but {where} has "
                f"{tensor.ndim} dimensions (shape={tuple(tensor.shape)}). Layout: {layout!r}."
            )
            raise ValueError(msg)

    if not tensors:
        return
    ref = tensors[0]
    ndim = ref.ndim
    for axis_name in TensorLayout.AXES:
        pos = getattr(layout, axis_name)
        if pos is None:
            continue
        if not (-ndim <= pos < ndim):
            msg = (
                f"TensorLayout for dataset {name!r} declares {axis_name}={pos} but the "
                f"collated tensor only has {ndim} dimensions (shape={tuple(ref.shape)}). "
                f"Layout: {layout!r}."
            )
            raise ValueError(msg)


def host_float32(values: Any, op: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """Return ``values`` flat, as float32 on the host, after applying ``op`` in float64.

    One rounding to float32, at the end. Runs in numpy, on the host.
    """
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    host = np.asarray(values, dtype=np.float64).reshape(-1)
    return (host if op is None else op(host)).astype(np.float32)
