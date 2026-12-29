# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Base class of component adapters.

A component adapter reads one structured, versioned part of the checkpoint
metadata (``data`` or ``task``) from the raw dictionary.  It implements its
getters against one layout.  An adapter for a newer or older layout subclasses
the nearest registered adapter (or version reader) and overrides only what
differs; it registers itself with
:meth:`anemoi.metadata.registry.ComponentRegistry.register`.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from functools import wraps
from typing import Any
from typing import ClassVar
from typing import TypeVar
from typing import cast

from anemoi.metadata.exceptions import VersionError
from anemoi.metadata.registry import ComponentRegistry
from anemoi.metadata.registry import check_component_version

_F = TypeVar("_F", bound=Callable[..., Any])
_A = TypeVar("_A", bound="ComponentAdapter")


def _as_dict(value: object) -> dict[str, Any]:
    """Return *value* if it is a dict, otherwise an empty dict."""
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _as_int(value: object) -> int | None:
    """Return *value* if it is an int (not a bool), otherwise ``None``."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def data_frequency(config: Mapping[str, Any], dataset: Mapping[str, Any]) -> str | None:
    """Return the data frequency recorded in a ``config`` and a ``dataset`` dump.

    ``config.task.output_timestep`` takes precedence, then ``dataset.frequency``,
    then ``config.data.frequency``.  A ``null`` value is skipped; the first value
    that is not ``null`` decides, and it is returned only if it is a string
    (anything else reads as not recorded, without falling through).  ``None`` if
    none is recorded.  The data and the task adapters both read it here.

    Parameters
    ----------
    config : Mapping[str, Any]
        The raw ``config`` dump.
    dataset : Mapping[str, Any]
        The raw ``dataset`` dump of the dataset (see :meth:`ComponentAdapter._dataset_dump`).
    """
    candidates = (
        _as_dict(config.get("task")).get("output_timestep"),
        dataset.get("frequency"),
        _as_dict(config.get("data")).get("frequency"),
    )
    for value in candidates:
        if value is not None:
            return value if isinstance(value, str) else None
    return None


def requires(min_version: int | None = None, max_version: int | None = None) -> Callable[[_F], _F]:
    """Gate a component adapter method on the version of its component.

    Use it on a method whose value older component versions do not record and
    that has no fallback for them: on a file whose component is older than
    *min_version* the method raises :class:`~anemoi.metadata.exceptions.VersionError`
    instead of returning ``None`` or an empty value, which would read as *not
    set*.  The version compared is the one of the adapter, that is of the
    component version the checkpoint has (stamped or inferred).  Stack it
    under ``@property`` for a property.

    If *max_version* is given, the method also raises
    :class:`~anemoi.metadata.exceptions.VersionError` on adapters of newer
    versions.

    Parameters
    ----------
    min_version : int | None
        Oldest version of the component the method works with (e.g. ``3``).
    max_version : int | None
        Newest version of the component the method works with (e.g. ``4``).

    Raises
    ------
    ValueError
        When a bound is not an integer (``bool``, ``float`` and strings are
        rejected), neither bound is given, or *min_version* exceeds
        *max_version*.
    VersionError
        When the adapter version is older than *min_version*, newer than
        *max_version*, or missing; the message names the component, the
        required and the actual version.

    Examples
    --------
    >>> class LineageV4(LineageV3):
    ...     @property
    ...     @requires(min_version=4)
    ...     def new_value(self): ...
    """
    minimum = check_component_version(min_version, "min_version") if min_version is not None else None
    maximum = check_component_version(max_version, "max_version") if max_version is not None else None

    if minimum is None and maximum is None:
        message = "At least one of min_version or max_version must be specified."
        raise ValueError(message)
    if minimum is not None and maximum is not None and minimum > maximum:
        message = "min_version cannot be greater than max_version."
        raise ValueError(message)

    def decorator(func: _F) -> _F:
        @wraps(func)
        def wrapper(self: "ComponentAdapter", *args: Any, **kwargs: Any) -> Any:
            actual = getattr(self, "version", None)
            component = getattr(self, "component", type(self).__name__)
            needs = f"{component}.{func.__name__} requires {component} version"
            if minimum is not None:
                needs += f" >= {min_version}"
            if maximum is not None:
                needs += f" <= {max_version}"
            if (
                actual is None
                or (minimum is not None and actual < minimum)
                or (maximum is not None and actual > maximum)
            ):
                message = f"{needs}, but this checkpoint has {component} version {actual}"
                raise VersionError(message)
            return func(self, *args, **kwargs)

        return cast("_F", wrapper)

    return decorator


class ComponentAdapter:
    """Reads one component of the raw metadata dictionary.

    Reading is lenient: unknown keys are ignored and missing optional keys
    give empty values rather than errors.  The adapter never modifies the
    dictionary.

    Parameters
    ----------
    raw : Mapping[str, Any]
        The raw metadata dictionary of the checkpoint.

    Attributes
    ----------
    component : str
        Component name; set by the registration decorator.
    version : int
        Component version this adapter class reads; set by the decorator.
    name : str | None
        Behaviour name: the task name of a task adapter, the ``data_type`` of a
        data adapter; ``None`` for a generic adapter.  Set by the decorator.
    """

    component: ClassVar[str]
    version: ClassVar[int]
    name: ClassVar[str | None] = None

    def __init__(self, raw: Mapping[str, Any]) -> None:
        self._raw = raw

    @property
    def raw(self) -> Mapping[str, Any]:
        """The raw metadata dictionary this adapter reads."""
        return self._raw

    # ------------------------------------------------------------------
    # Helpers shared by the components
    # ------------------------------------------------------------------

    def _section(self, name: str) -> dict[str, Any]:
        """Return the top-level dict *name*, or an empty dict if absent or not a dict."""
        value = self._raw.get(name)
        return value if isinstance(value, dict) else {}

    @property
    def _inference(self) -> dict[str, Any]:
        """The ``metadata_inference`` block, or an empty dict."""
        return self._section("metadata_inference")

    def dataset_names(self) -> list[str]:
        """Return the ordered dataset names from ``metadata_inference.dataset_names``."""
        names = self._inference.get("dataset_names")
        return list(names) if isinstance(names, list) else []

    def resolve_dataset(self, dataset_name: str | None = None) -> str:
        """Return *dataset_name*, or the first dataset when it is ``None``.

        Raises
        ------
        IndexError
            If *dataset_name* is ``None`` and there are no datasets.
        KeyError
            If *dataset_name* is not one of the dataset names.
        """
        names = self.dataset_names()
        if dataset_name is None:
            if not names:
                msg = "Cannot get default dataset: dataset_names is empty"
                raise IndexError(msg)
            return names[0]
        if dataset_name not in names:
            msg = f"Dataset {dataset_name!r} not found. Available datasets: {names!r}"
            raise KeyError(msg)
        return dataset_name

    def _dataset_block(self, dataset_name: str | None = None) -> dict[str, Any]:
        """Return the ``metadata_inference.<dataset>`` block, or an empty dict if absent."""
        block = self._inference.get(self.resolve_dataset(dataset_name))
        return block if isinstance(block, dict) else {}

    def _dataset_dump(self, dataset_name: str | None) -> dict[str, Any]:
        """Return the raw ``dataset`` dump of one dataset (not a copy: for internal reading).

        The dump is keyed by dataset name from format 2.0; the dump itself is
        returned when it has no entry for *dataset_name* (or for ``None``), as
        in the flat layout of the oldest files.  A tabular dataset has an empty
        entry under its name, which is returned as it is.
        """
        section = self._section("dataset")
        nested = section.get(dataset_name) if dataset_name is not None else None
        return nested if isinstance(nested, dict) else section


def register_component_version(
    component: str,
    version: int,
    reader: type[_A],
    base: type[_A],
    behaviours: Mapping[Any, type[_A] | None],
    names: Iterable[Any] | None = None,
    *,
    module: str,
) -> dict[Any, type[_A]]:
    """Register the adapters of one component version: *reader* combined with each behaviour.

    For every name (``None`` is the generic adapter, which has no behaviour) a
    class ``<Name>V<version>`` is built from the name's behaviour, *reader* and
    *base*, and registered under ``(component, version, name)``.  A change made
    in *reader* therefore reaches every name.  ``register_data_version`` and
    ``register_task_version`` call this.

    Parameters
    ----------
    component : str
        Component name (``"data"`` or ``"task"``).
    version : int
        Component version the reader reads.
    reader : type[ComponentAdapter]
        Version reader, usually a subclass of the nearest older reader.
    base : type[ComponentAdapter]
        The component's base adapter class.
    behaviours : Mapping[str | None, type[ComponentAdapter] | None]
        The behaviour of each name; ``None`` for a name without a behaviour of its own.
    names : Iterable[str | None] | None, optional
        Names to register; every key of *behaviours* when omitted.
    module : str
        ``__module__`` of the generated classes.

    Returns
    -------
    dict[str | None, type[ComponentAdapter]]
        The registered classes by name.
    """
    registered: dict[Any, type[_A]] = {}
    for name in behaviours if names is None else names:
        behaviour = behaviours[name]
        label = "".join(part.title() for part in name.split("-")) if name else component.title()
        bases = (reader, base) if behaviour is None else (behaviour, reader, base)
        adapter_cls = cast(
            "type[_A]",
            type(
                f"{label}V{version}",
                bases,
                {
                    "__module__": module,
                    "__doc__": f"{component.title()} adapter for {name or 'the generic case'}, version {version}.",
                },
            ),
        )
        registered[name] = ComponentRegistry.register(component, version, name=name)(adapter_cls)
    return registered
