# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Detection of the metadata format and of the version of each component.

Metadata is versioned on the top-level ``version`` key (absent in the oldest
checkpoints).  The structured components (``data``, ``task`` and ``lineage``)
additionally carry their own version, so that a change to one does not affect
the others.  The versions are stamped in the top-level ``component_versions``
map (format ``3.1`` and later)::

    {"version": "3.1", "component_versions": {"data": 3, "task": 3, "lineage": 3}, ...}

A component version is a plain integer.  A stamp that is not an integer (a
string, a boolean or a float such as ``3.0``) is ignored with a warning and the
version is inferred instead.

When a component has no valid stamp, its version is inferred.  The lineage
version follows what the file records, whatever its ``version``:
``checkpoint_lineage`` present gives ``3``, else ``uuid`` or ``parent_uuid``
present ``2``, else ``1`` (nothing recorded).  The ``data`` and ``task``
versions are inferred from ``version`` and the content, through
:data:`INFERENCE_TABLE` (the lineage rule lives in
:func:`anemoi.metadata.components.lineage.inferred_lineage_version`):

* no ``metadata_inference`` block (legacy F0 and F1; ``version`` absent or
  ``"1.0"``): component version ``1``;
* ``version`` absent, ``"1.x"`` or ``"2.x"`` with ``metadata_inference``:
  component version ``2``;
* ``version`` ``"3.x"`` (richer-batch layout with ``data_type`` and
  ``grid_size``): component version ``3``;
* ``version`` ``"4"`` or later: unknown future format, read with the newest
  known adapter and a warning; without a ``metadata_inference`` block there is
  nothing newer to read it with, so it is read as legacy, also with a warning.

An absent ``version`` with ``data_type`` or ``grid_size`` in a dataset block
is read as ``3.0`` content.  The adapters registered for these component
versions live in :mod:`anemoi.metadata.components`.
"""

import warnings
from collections.abc import Mapping
from typing import Any

from packaging.version import InvalidVersion
from packaging.version import Version

DATA = "data"
TASK = "task"
LINEAGE = "lineage"
COMPONENTS = (DATA, TASK, LINEAGE)

# Component versions, named once.  ``data`` and ``task`` share the layouts of
# the top-level formats; ``lineage`` is named by what the file records.
LEGACY = 1  #: no ``metadata_inference`` block
LAYOUT_2 = 2  #: ``metadata_inference`` without ``data_type`` and ``grid_size``
LAYOUT_3 = 3  #: richer-batch layout

LINEAGE_NOT_RECORDED = 1  #: nothing recorded
LINEAGE_UUID = 2  #: ``uuid`` and, for a warm start, ``parent_uuid``
LINEAGE_ENTRIES = 3  #: ``checkpoint_lineage`` recorded

#: Component version to read, per component, by top-level major version (a
#: file that has a ``metadata_inference`` block).  The newest key of a
#: component is its newest known major: a newer one is read with the newest
#: entry and a warning.  A new format is one entry per component here, plus
#: the adapters.  A major absent from the table reads as the newest listed
#: major below it (or the oldest one when there is none).  ``lineage`` is not
#: in the table: its version follows the content
#: (:func:`anemoi.metadata.components.lineage.inferred_lineage_version`).
INFERENCE_TABLE: dict[str, dict[int, int]] = {
    DATA: {1: LAYOUT_2, 2: LAYOUT_2, 3: LAYOUT_3},
    TASK: {1: LAYOUT_2, 2: LAYOUT_2, 3: LAYOUT_3},
}

#: Major read for a file without ``version``: that of the oldest layout with a
#: ``metadata_inference`` block, or the one of the richer-batch content.
_UNVERSIONED_MAJOR = 1
_LAYOUT_3_CONTENT_MAJOR = 3


def parse_version(value: Any) -> Version | None:
    """Parse a version string, returning ``None`` if absent or invalid."""
    if not isinstance(value, str):
        return None
    try:
        return Version(value)
    except InvalidVersion:
        return None


def is_legacy(raw: Mapping[str, Any]) -> bool:
    """Whether *raw* is a legacy checkpoint: it has no ``metadata_inference`` block."""
    return not isinstance(raw.get("metadata_inference"), dict)


def stamped_versions(raw: Mapping[str, Any]) -> dict[str, int]:
    """Return the component versions stamped in ``component_versions``.

    Entries for components that are not structured components of this
    package are ignored.  A stamp must be a plain integer of at least 1
    (``type(v) is int``): strings, booleans, floats such as ``3.0``, zero and
    negative integers are ignored with a warning, so that the version is
    inferred.
    """
    stamps = raw.get("component_versions")
    if not isinstance(stamps, dict):
        return {}
    valid = {}
    for name, value in stamps.items():
        if name not in COMPONENTS:
            continue
        if type(value) is int and value >= 1:
            valid[name] = value
        else:
            warnings.warn(
                f"Ignoring the {name} component version stamp {value!r}: it must be an integer of at least 1; "
                f"the version is inferred instead.",
                UserWarning,
                stacklevel=3,
            )
    return valid


def _has_layout_3_content(raw: Mapping[str, Any]) -> bool:
    inference = raw.get("metadata_inference")
    if not isinstance(inference, dict):
        return False
    names = inference.get("dataset_names")
    for name in names if isinstance(names, list) else []:
        block = inference.get(name)
        if isinstance(block, dict) and ("data_type" in block or "grid_size" in block):
            return True
    return False


def inferred_version(raw: Mapping[str, Any], component: str) -> int:
    """Infer the version of *component* from ``version`` and the content of *raw*.

    ``data`` and ``task`` read :data:`INFERENCE_TABLE` by top-level major; a
    ``version`` newer than the newest major of the component's table warns and
    returns the newest entry.  The lineage version follows what the file
    records, whatever its ``version``.
    """
    if component == LINEAGE:
        # Imported here: the components package imports this module for the version names.
        from .components.lineage import inferred_lineage_version

        return inferred_lineage_version(raw)

    table = INFERENCE_TABLE[component]
    newest_major = max(table)
    version = parse_version(raw.get("version"))

    if is_legacy(raw):
        if version is not None and version.major > newest_major:
            # Without metadata_inference the newer layout cannot be read: legacy adapters are all there is.
            warnings.warn(
                f"Unknown metadata version {raw.get('version')!r} without metadata_inference; "
                f"reading the {component} component with the legacy adapter ({LEGACY}).",
                UserWarning,
                stacklevel=3,
            )
        return LEGACY

    if version is not None:
        major = version.major
    else:
        major = _LAYOUT_3_CONTENT_MAJOR if _has_layout_3_content(raw) else _UNVERSIONED_MAJOR

    if major > newest_major:
        newest = table[newest_major]
        warnings.warn(
            f"Unknown metadata version {raw.get('version')!r}; reading the {component} component "
            f"with the newest known adapter ({newest}).",
            UserWarning,
            stacklevel=3,
        )
        return newest
    return table[max((known for known in table if known <= major), default=min(table))]


def component_versions(raw: Mapping[str, Any]) -> dict[str, int]:
    """Return the version of each structured component of *raw*.

    Valid ``component_versions`` stamps are used when present; every other
    component is inferred from ``version`` and the content.
    """
    stamps = stamped_versions(raw)
    versions = {}
    for component in COMPONENTS:
        stamp = stamps.get(component)
        versions[component] = inferred_version(raw, component) if stamp is None else stamp
    return versions
