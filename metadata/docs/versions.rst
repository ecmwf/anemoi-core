.. (C) Copyright 2026- Anemoi contributors.
..
.. This software is licensed under the terms of the Apache Licence Version 2.0
.. which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
..
.. In applying this licence, ECMWF does not waive the privileges and immunities
.. granted to it by virtue of its status as an intergovernmental organisation
.. nor does it submit to any jurisdiction.

Formats, components and versions
================================

This page explains where the metadata lives in a checkpoint, which formats
exist, how a format and the version of each component are detected, how
reading and writing differ, and how to change the metadata (a new key, a new
behaviour, a renamed key or a redefined key).


Where the metadata is stored
----------------------------

A checkpoint is a zip file with one top-level directory.  The metadata is a
JSON file inside it, with the supporting arrays next to it:

.. code-block:: text

   <top-dir>/anemoi-metadata/anemoi.json
   <top-dir>/anemoi-metadata/<dataset>/latitudes.numpy
   <top-dir>/anemoi-metadata/<dataset>/longitudes.numpy
   ...

Older checkpoints name the file ``ai-models.json``.  The package finds the
file by name, so the name of the top-level directory does not matter.  The
list of array files is stored in the JSON under ``supporting_arrays_paths``.
Arrays are grouped by dataset name in the newer formats.  Older
single-dataset checkpoints store them flat, and the package assigns them to
the only dataset.

Reading and writing the file itself is done with ``anemoi-utils``.  Use
:func:`~anemoi.metadata.checkpoint.load_metadata`,
:func:`~anemoi.metadata.checkpoint.save_metadata` and the other functions of
:mod:`anemoi.metadata.checkpoint`, or the :doc:`command line tool <cli>`.

:func:`~anemoi.metadata.checkpoint.replace_metadata` and
:func:`~anemoi.metadata.checkpoint.remove_metadata` rebuild the zip file (the
entries are streamed, not read into memory) without the old metadata entry,
under its canonical or its legacy name (``ai-models.json``), and without the
arrays the old metadata references.  Other entries are kept.  Replacing legacy
metadata writes the new one under the canonical name
(``anemoi-metadata/anemoi.json``).  Both raise
:class:`~anemoi.metadata.exceptions.CheckpointError` when the checkpoint has no
metadata.


Formats
-------

The top-level ``version`` key names the format.  Policy: a **minor** change is
additive (new optional keys).  A **major** change alters the layout.  The
oldest checkpoints have no ``version``.

.. list-table::
   :header-rows: 1
   :widths: 12 12 76

   * - Name
     - ``version``
     - What it is
   * - F0
     - absent
     - The ai-models era.  No ``metadata_inference`` block.  May lack
       ``variables_metadata``, ``data_request`` or ``dataset.shape``.
   * - F1
     - ``"1.0"``
     - Single-dataset anemoi-training.  No ``metadata_inference`` block.
   * - F2 to F6
     - ``"2.0"``
     - Multi-dataset layout with a ``metadata_inference`` block (dataset
       names and one block per dataset).  The variants share the number and
       are told apart by content: F2 is the first multi-dataset form; F3 adds
       the input and output relative date indices; F4 has ``task`` at the top
       level; F5 adds flexible timestepping (forecaster offsets); F6 is what
       training wrote before the richer batch (``metadata_inference.task``,
       ``base_seed``, ``uuid``, ``checkpoint_lineage``, ``tracker`` and more;
       ``parent_uuid`` after a warm start).
   * - F7
     - ``"3.0"``
     - Richer batch, what training writes today.  F6 plus a ``data_type``
       (``"gridded"`` or ``"tabular"``) and a ``grid_size`` per dataset, and no
       ``shapes``.  Tabular datasets have an empty ``dataset`` entry and no
       supporting arrays.
   * - F8
     - ``"3.1"``
     - Written by this package.  The 3.0 layout plus ``component_versions``
       (``data``, ``task`` and ``lineage``).

The names F0 to F8 are only labels.  The golden test fixtures in
``tests/data`` are named after them (``f6_main.json``, ``f7_richer_batch.json``
and so on).

Training does not write 3.1 yet.  Checkpoints from training are read leniently
(see :ref:`lenient-and-strict`) in whatever format they have.


Components
----------

Some parts of the metadata have a known structure.  Each of these is a
*component* with a version of its own, so that a change in one does not affect
the others.

.. list-table::
   :header-rows: 1
   :widths: 14 20 66

   * - Component
     - Level
     - Covers
   * - ``data``
     - per dataset
     - Dataset names, ``data_indices``, ``variable_types``, ``data_type`` and
       ``grid_size`` (3.0 and later).  It also reads the unversioned
       ``dataset`` and ``config`` dumps for the data request, sources,
       variable metadata and frequency.
   * - ``task``
     - checkpoint
     - ``metadata_inference.task`` and the per-dataset ``timesteps``.  The
       adapter is chosen by task name too (``forecaster``,
       ``offset-forecaster``, ``temporal-downscaler``, ``timeless``,
       ``autoencoder``).  ``time-interpolator`` is an alias of
       ``temporal-downscaler``: older checkpoints record temporal downscalers
       under that name and are read with the same adapter.  An unknown task
       name uses the generic task adapter and warns.
   * - ``lineage``
     - checkpoint
     - ``uuid``, ``parent_uuid`` and ``checkpoint_lineage``: where the
       checkpoint comes from.  Exposed as ``metadata.lineage``.

All other top-level keys are **raw sections** and carry no version:
``config``, ``dataset``, ``provenance_training``, ``training``, ``tracker``,
``model``, ``seed``, ``base_seed``, ``run_id`` and ``timestamp``.  They are
read as stored through the sections reader (``metadata.sections``).

A component version is a single integer that only ever goes up.  It is not the
same number as the format version:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Component version
     - Layout
     - Used for
   * - ``1``
     - legacy
     - F0 and F1 (no ``metadata_inference`` block).
   * - ``2``
     - 2.0
     - F2 to F6.
   * - ``3``
     - 3.x
     - F7 and F8.

The ``data`` and ``task`` numbers follow the layout above.  The ``lineage``
numbers follow what the file records, not the format:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``lineage`` version
     - What the file records
   * - ``1``
     - Nothing: no ``uuid``, ``parent_uuid`` or ``checkpoint_lineage`` (F0,
       some F1).
   * - ``2``
     - A ``uuid``, and a ``parent_uuid`` after a warm start; no
       ``checkpoint_lineage`` (F1 to F5).
   * - ``3``
     - ``checkpoint_lineage``, a list that is empty for a fresh run (F6 and
       later).

``component_versions``
^^^^^^^^^^^^^^^^^^^^^^

Format 3.1 stamps the version of each component in a top-level map of JSON
integers:

.. code-block:: json

   {
     "version": "3.1",
     "component_versions": {"data": 3, "task": 3, "lineage": 3}
   }

Stamps are used when present.  Entries for unknown components are ignored.  A
stamp must be an ``int`` of at least 1; a string (``"1.0"``), a boolean or a
float (``3.0``) is not accepted.  On read such a stamp is ignored with a
warning and the version is inferred instead; on write it is rejected.  There
is no compatibility for string stamps.


How versions are detected
-------------------------

1. The stamp in ``component_versions`` wins, one component at a time.
2. Without a stamp, the version is inferred from ``version`` and the content.
   ``data`` and ``task`` read one table, ``INFERENCE_TABLE`` in
   :mod:`anemoi.metadata.formats`: for each component, the component version
   to read for each top-level major.  The newest major in a component's table
   is its newest known one, so a newer ``version`` is found without any other
   constant:

   - no ``metadata_inference`` block: ``1`` (``LEGACY``);
   - ``version`` absent, ``"1.x"`` or ``"2.x"``: ``2`` (``LAYOUT_2``);
   - ``version`` ``"3.x"``: ``3`` (``LAYOUT_3``);
   - ``version`` absent but a dataset block has ``data_type`` or
     ``grid_size``: read as ``"3.x"``, so ``3``;
   - ``lineage`` is not in the table.  It ignores ``version`` and follows the
     content, in ``inferred_lineage_version`` (``components/lineage.py``):
     ``checkpoint_lineage`` present (a list) is ``3``
     (``LINEAGE_ENTRIES``), else ``uuid`` or ``parent_uuid`` present is ``2``
     (``LINEAGE_UUID``), else ``1`` (``LINEAGE_NOT_RECORDED``).

3. The task name comes from ``metadata_inference.task``, else the top-level
   ``task`` (F4), else ``"forecaster"`` (what inference assumes).
4. The registry then picks the adapter.  An exact integer match is used.
   Otherwise the nearest older registered version is used.  A version newer than any
   known one (a checkpoint from a newer package) is read with the newest
   known adapter and a warning.  A newer ``version`` without a
   ``metadata_inference`` block also warns; there is nothing newer to read it
   with, so it is read as legacy.

.. code-block:: python

   import json
   from anemoi.metadata import Metadata

   with open("tests/data/f7_richer_batch.json") as f:
       metadata = Metadata.from_dict(json.load(f))

   print(metadata.version)             # '3.0'
   print(metadata.component_versions)  # {'data': 3, 'task': 3, 'lineage': 3}

The adapter classes are in :mod:`anemoi.metadata.components`; the detection
code is in :mod:`anemoi.metadata.formats`.


How the adapters are layered
----------------------------

A :class:`~anemoi.metadata.base.CheckpointAdapter` holds a copy of the raw
dictionary.  It composes one task adapter, one lineage adapter, one data adapter
**per dataset** and the sections reader, and exposes them as ``.task``,
``.lineage``, ``.data(name)`` (with ``.dataset_names``) and ``.sections``.
Each component module owns how its adapters are chosen and built, through a
``build_*`` function that takes the raw dictionary and the component version:
:func:`~anemoi.metadata.components.task.build_task_adapter`,
:func:`~anemoi.metadata.components.data.build_data_adapters` (also the
dataset names) and
:func:`~anemoi.metadata.components.lineage.build_lineage_adapter`.  The
checkpoint adapter only calls them, with the versions from
:mod:`anemoi.metadata.formats`.
:class:`~anemoi.metadata.interface.Metadata` is the user-facing layer on top of it.

Each adapter implements its getters against one layout.  An adapter for a
newer or older layout **subclasses the nearest one and overrides only what
differs**.  Adapters register themselves with
:class:`~anemoi.metadata.registry.ComponentRegistry`.

Data and task adapters vary on two axes: the component version and a name.
Each is built from a *version reader*, which knows where the values are
stored, and a *behaviour*, which knows what the kind of thing derives or stores.
Where both define the same method, the behaviour wins.

* Task: the name is the task (``forecaster``, ``temporal-downscaler``, ...).
  Readers are ``TaskReaderV1`` (legacy), ``TaskReaderV2``, ``TaskReaderV3``,
  ... and behaviours are ``ForecasterBehaviour``, ...;
  :func:`~anemoi.metadata.components.task.register_task_version` combines one
  reader with every behaviour and registers the results under
  ``("task", version, name)``.  There is one task adapter per checkpoint.
* Data: the name is the dataset's ``data_type`` (``gridded`` or ``tabular``).
  Readers are ``DataReaderV1`` (legacy), ``DataReaderV2`` and
  ``DataReaderV3``; behaviours are ``GriddedBehaviour`` and
  ``TabularBehaviour`` (a tabular dataset has no grid, data request, area or
  grid size).
  :func:`~anemoi.metadata.components.data.register_data_version` registers the
  combinations under ``("data", version, data_type)``.  Versions 1 and 2 read
  every dataset as gridded (they ignore ``data_type``), so they are registered
  for ``gridded`` only: there is no tabular adapter of version 1 or 2, and
  tabular datasets start at version 3.  A data adapter is built
  for one dataset, because a checkpoint can mix gridded and tabular datasets
  (``f7_richer_batch`` does), so its methods take no dataset name.  The
  behaviour is chosen from the ``data_type`` the version reader reports.

A change for a new version is therefore one reader that reaches every task name
or data type.  Both functions call one helper,
:func:`~anemoi.metadata.components.base.register_component_version`.  It
generates a class per name, called ``<Name>V<version>`` (``GriddedV3``,
``OffsetForecasterV2``, ...); these are generated names, not module
attributes.  Get a class with the registry:
``ComponentRegistry.get("data", 3, "gridded")``.  The lineage component has no
second axis: one adapter per version (``LineageV1``, ``LineageV2``,
``LineageV3``), each subclassing the previous one and registered with
``ComponentRegistry.register``.


.. _version-gate:

The version gate
----------------

A value that older component versions do not record, and that has no fallback
for them, is **gated**.  On a checkpoint whose component is too old, a gated
accessor raises :class:`~anemoi.metadata.exceptions.VersionError` instead of
returning ``None`` or an empty value, because that would read as *not set*
when the truth is *not recorded*.  The error names the component, the version
required and the version the checkpoint has.

The gate is the decorator :func:`~anemoi.metadata.components.base.requires`
on a component adapter method; the version compared is that of the adapter
(stamped or inferred).  Put it under ``@property`` for a property:

.. code-block:: python

   from anemoi.metadata import requires

   class LineageAdapter(ComponentAdapter):
       @property
       @requires(min_version=2)
       def uuid(self): ...

The lineage component uses it.  ``uuid`` and ``parent_uuid`` need version
``2`` and ``entries`` needs ``3``, so on an F0 file all three raise and on an
F3 file ``entries`` raises:

.. code-block:: python

   from anemoi.metadata import Metadata, VersionError

   metadata = Metadata.from_checkpoint("f3.ckpt")   # lineage 2
   metadata.lineage.uuid                            # the uuid
   try:
       metadata.lineage.entries
   except VersionError as error:
       print(error)   # lineage.entries requires lineage version >= 3, but ...

``requires`` also takes ``max_version``, for a method that stops being valid
from some version on (see the recipe for a redefined key below).  Both bounds
are plain integers; a string, a ``bool`` or a ``float`` raises ``ValueError``
when the module is imported.

``parent_uuid`` reads ``None`` from ``2`` on when the file has no parent: a
fresh run records ``checkpoint_lineage == []`` and no ``parent_uuid``, and that
means *no parent*, not *unknown*.  Only ``1``, which records nothing, raises.
From ``3`` on, when ``parent_uuid`` is missing but the last
``checkpoint_lineage`` entry records a parent, that parent is returned; the
strict write rejects such a file.

Values with a fallback are not gated: the data and task adapters derive or
look up what older layouts lack (for example the grid size from
``dataset.shape``, or the offsets of a forecaster from its timestep), and a
value that is genuinely absent reads as ``None`` or empty, documented as *not
recorded*.


.. _lenient-and-strict:

Lenient read, strict write
--------------------------

**Reading is lenient.**  Opening a checkpoint never fails on unknown keys or on
missing optional keys.  Unknown keys are kept, and
:meth:`~anemoi.metadata.interface.Metadata.to_dict` returns the content unchanged.
Values that cannot be known come back as ``None`` or as an empty value.

**Writing is strict.**  :func:`~anemoi.metadata.checkpoint.save_metadata` and
:func:`~anemoi.metadata.checkpoint.replace_metadata` call
:func:`~anemoi.metadata.write_schema.validate_for_write` by default.  It:

- requires ``component_versions`` and checks each component against the
  strict schema of its stamped version (``lineage`` ``3`` requires ``uuid``
  and ``checkpoint_lineage``, and a ``parent_uuid`` that matches the last
  entry, an omitted one counting as ``None``);
- checks that ``config`` and a ``dataset`` entry for each dataset exist (the
  inner structure of raw sections is never checked);
- rejects unknown keys in dataset blocks, and datasets with different
  ``timesteps`` (the task is per checkpoint);
- rejects inconsistent task timing: input and output relative date indices
  that are not among the training indices (which may repeat an index, so they
  are compared as a set), and, for the offset forecaster, offset lists whose
  length differs from their indices;
- sets ``version`` to ``CURRENT_VERSION`` (``"3.1"``).  A missing ``version``
  or ``"3.0"`` is relabelled, but only once ``component_versions`` is present:
  an F7 file as training writes it has no stamps and is rejected until they
  are added (it is then written as F8).  Any other version, such as ``"2.0"``,
  and any unknown stamp is rejected.  Versions are never changed silently.

All problems are collected and raised together as
:class:`~anemoi.metadata.write_schema.WriteValidationError`.

.. code-block:: python

   import copy
   import json
   from anemoi.metadata import (
       COMPONENT_VERSIONS, CURRENT_VERSION, WriteValidationError, validate_for_write,
   )

   with open("tests/data/f7_richer_batch.json") as f:
       raw = json.load(f)

   try:
       validate_for_write(raw)                 # no stamps yet
   except WriteValidationError as error:
       print(error.errors)                     # ['component_versions: required ...']

   stamped = copy.deepcopy(raw)
   stamped["component_versions"] = dict(COMPONENT_VERSIONS)   # {'data': 3, 'task': 3, 'lineage': 3}
   ready = validate_for_write(stamped)
   print(ready["version"])                      # '3.1'

An older format such as F6 cannot go through the strict path.  To write
metadata as it is, for example to repair an old checkpoint, pass
``validate=False``:

.. code-block:: python

   from anemoi.metadata import replace_metadata

   replace_metadata("old.ckpt", edited_dict, validate=False)

The ``load`` and ``edit`` commands of the :doc:`command line tool <cli>` write
with ``validate=False``, because they must handle every format.


How to change the metadata
--------------------------

Training changes what it writes from time to time.  This section says what to
change in this package for four kinds of change.  Pick the recipe first:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - The change
     - Recipe
   * - A new key that older files do not have
     - :ref:`recipe-new-key`
   * - A new task name or a new ``data_type``
     - :ref:`recipe-new-behaviour`
   * - A key with a new name and the same meaning
     - :ref:`recipe-renamed-key`
   * - A key with the same name and a new meaning, unit or shape
     - :ref:`recipe-redefined-key`

Three kinds of version are involved, and a change touches some of them:

- the **component version** (``data``, ``task`` or ``lineage``), an integer
  that goes up by one when the reading code for that component must differ.
  Only the stamp ``component_versions`` tells two versions of the same layout
  apart;
- the **top-level format version** (``CURRENT_VERSION``, a string such as
  ``"3.1"``): a minor step for an additive change, a major step for a layout
  change;
- the **format label** (F0 to F8), a name for the golden fixtures and the
  tables on this page; a new top-level version gets the next label (F9).

Two rules hold for every recipe.  A version is never reused: old files keep
being read by the code of their version, and new code goes into a new version.
And a version that is not registered yet is not selected by anything: nothing
changes for existing files until a stamp or the detection picks it.

.. note::

   The ``data`` version covers only the ``metadata_inference.<dataset>``
   fields (``data_type``, ``grid_size``, ``data_indices``, ``variable_types``
   and so on).  The values the ``data`` component reads from the ``config`` and
   ``dataset`` sections (the data request, sources, variable metadata,
   frequency) come from unversioned raw sections: a change in the content of
   ``config`` or ``dataset`` is **not** protected by a version.  The reader
   cannot tell an old file from a new one there, so such a change must be
   handled with fallbacks in the reading code, or by moving the value into
   ``metadata_inference`` where a version covers it.

**Where the versions are defined.**  Each recipe touches some of these places
and no others.  Everything else (the tests that mean "the current version",
the checks) is derived from them.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - What
     - Where
     - What it holds
   * - Named constants
     - ``formats.py``
     - ``LEGACY``, ``LAYOUT_2``, ``LAYOUT_3`` (``data`` and ``task``) and
       ``LINEAGE_NOT_RECORDED``, ``LINEAGE_UUID``, ``LINEAGE_ENTRIES``.  A new
       component version gets a constant here, used by the registration, the
       write schema, the inference table and ``@requires``.
   * - The inference table
     - ``formats.py``, ``INFERENCE_TABLE``
     - Component version to read for an unstamped file, per component and
       top-level major.  Only for a new top-level major.
   * - The written-version block
     - ``write_schema.py``: ``CURRENT_VERSION``, ``COMPONENT_VERSIONS``,
       ``_RELABELLED_VERSIONS``, together under one comment
     - What this package writes.  ``check_component_versions`` runs at import
       and raises when a ``COMPONENT_VERSIONS`` entry has no write schema or
       no read adapter, so a bad bump fails every test at once.
   * - Read adapters
     - ``components/*.py``
     - A reader class and one ``register_task_version`` or
       ``register_data_version`` call (``ComponentRegistry.register`` for
       lineage).
   * - Write schemas
     - ``write_schema.py``, bottom of the module
     - A plain call ``register_write_schema(component, version, **models)``
       with pydantic models.  There is no decorator and no validator function
       to copy: a new version passes a subclass of the previous model.  The
       models are ``timesteps=`` (and ``offset_timesteps=`` for the offset
       forecaster) for ``task``, ``block=`` for ``data`` and ``top_level=``
       for ``lineage``.

Every recipe ends with the same tests: a golden fixture, a read test, a write
test and a round trip.  The common parts are described once here.

**Fixture.**  Put a trimmed real metadata file in ``tests/data/`` (see
``tests/data/README.md`` and ``build_fixtures.py``), named after its label
(``f9_<what>.json``), and add it to the expectation table in
``tests/unit/test_golden.py``.  Real metadata, not hand-written, keeps the
tests in step with what training writes.

**Tests.**  Run the golden tests.  Tests that mean "the current version" read
``COMPONENT_VERSIONS`` and the registry, so a bump does not edit them; only a
test that pins the version of a fixture holds a literal number.  A test that
registers a read adapter uses the ``registry_state`` fixture from
``tests/conftest.py``, and a test that registers a write schema uses the
``schemas_state`` fixture; each restores its registry afterwards.  Get the
registered classes with ``ComponentRegistry.get(component, version, name)``:
the generated names such as ``TaskV2`` or ``ForecasterV3`` are not module
attributes.  Outside the tests there is no isolation helper: registrations
last for the process.  Adapters you add to the package itself are registered at
import and need no fixture.

.. _recipe-new-key:

(a) A new key in a task
^^^^^^^^^^^^^^^^^^^^^^^

*When it applies.*  A new release stores something older files do not, and
existing keys keep their name and meaning.  Say training starts to store
``timestep_hours``, the timestep as an integer number of hours, in the
``timesteps`` block of each dataset.  The task component is used here; a new
data key works the same way with ``components/data.py`` and a data reader.

*Places to touch* (in order):

1. ``formats.py``: a constant for the new version, ``TASK_HOURS = 4``.
2. ``components/task.py``: the reader class and one registration line.
3. ``write_schema.py``: a model subclass, one ``register_write_schema`` call
   and the written-version block.
4. If the key becomes a public timing value, ``TaskTiming`` and its accessors:
   four edits (see below).
5. The fixture, its entry in the golden table, and the new tests.
6. The tables of this page and of :doc:`structure`.

No other source or test file needs a version edit: the inference table is
untouched for a minor step, and the tests that mean "current" are derived.

*Version bumps.*

- Task component ``3`` to ``4``.  The ``data`` and ``lineage`` versions do not
  change.
- Top-level ``CURRENT_VERSION`` ``"3.1"`` to ``"3.2"``: a minor step, the
  change is additive.  If files written as ``"3.1"`` must stay writable, add
  ``"3.1"`` to ``_RELABELLED_VERSIONS``.
- New format label F9 for ``"3.2"``.

*Reader work.*  Subclass the newest reader and override only the hook that
reads the key, then register it.  ``register_task_version(TASK_HOURS, ...)``
registers the reader for **every** behaviour (forecaster, offset forecaster,
...), so a key every task reads belongs in the reader:

.. code-block:: python

   # formats.py, with the other named versions
   TASK_HOURS = 4  #: ``timesteps`` may hold ``timestep_hours``

   # components/task.py, next to the existing registrations
   class TaskReaderV4(TaskReaderV3):
       """Version reader for the component version ``4``: ``timesteps`` may hold ``timestep_hours``."""

       def _timesteps(self, dataset_name):
           timesteps = dict(super()._timesteps(dataset_name))
           if "timestep_hours" in timesteps:
               timesteps["timestep"] = f"{timesteps['timestep_hours']}h"
           return timesteps


   register_task_version(TASK_HOURS, TaskReaderV4)

The registered classes are named ``ForecasterV4``, ``OffsetForecasterV4`` and
so on, and are reached with ``ComponentRegistry.get("task", 4, "forecaster")``;
there is no alias to add.

If only one behaviour uses the key, the reader still **reads** it (it is the
reader that knows where values are stored), and that behaviour interprets it in
its ``_extend``, for example ``TemporalDownscalerBehaviour._extend``.  Where
both define a method, the behaviour wins.

*``@requires``.*  Decide per value what an older file does:

- A value older files can derive gets a **fallback** and is not gated.  Above,
  ``timestep`` of a version ``3`` file is still read from ``timestep`` itself.
- A value older files cannot give is gated with
  ``@requires(min_version=4)``, so a version ``3`` file raises
  :class:`~anemoi.metadata.exceptions.VersionError` instead of returning
  ``None``, which would read as *not set* when the truth is *not recorded*:

.. code-block:: python

   class TaskReaderV4(TaskReaderV3):
       @requires(TASK_HOURS)
       def timestep_hours(self, dataset_name):
           """The timestep in hours; version ``4`` records it, older files do not."""
           return self._timesteps(dataset_name).get("timestep_hours")

*A new public timing value.*  A value of the per-dataset timing (it is read
with the others by ``_build_timing``, or by a behaviour's ``_extend``) is one
more field of ``TaskTiming``.  Four edits:

1. the annotated field on ``TaskTiming`` in ``components/task.py``; declare a
   list or dict field with ``field(..., metadata=_COPIED)`` so it is copied in
   and out (a test fails if the marker is missing), and give it a default of
   ``None`` if not every task sets it;
2. its line in the ``TaskTiming`` docstring;
3. the accessor on ``TaskAdapter`` (``components/task.py``);
4. the accessor on ``TaskView`` (``interface.py``), which delegates to it.

Equality, ``repr`` and the copy rules need no change.  The code that computes
the value returns it under the field's name; that is part of the reader or
behaviour work above, not a fifth place.

*Write schema.*  The strict schema forbids unknown keys in dataset blocks, so
files with the new key only pass a new schema.  The schema is built from
pydantic models: add a subclass of each ``timesteps`` model, register it for
version ``4`` with a plain call, and make ``4`` the version that is written in
the version block:

.. code-block:: python

   # write_schema.py, with the other models
   class _TimestepsV4(_TimestepsV3):
       """``timesteps`` of version 4: adds ``timestep_hours``."""

       timestep_hours: StrictInt


   class _OffsetTimestepsV4(_OffsetTimestepsV3):
       timestep_hours: StrictInt


   # write_schema.py, with the other registrations at the bottom
   register_write_schema(TASK, TASK_HOURS, timesteps=_TimestepsV4, offset_timesteps=_OffsetTimestepsV4)

   # write_schema.py, the written-version block at the top
   COMPONENT_VERSIONS = {DATA: LAYOUT_3, TASK: TASK_HOURS, LINEAGE: LINEAGE_ENTRIES}
   CURRENT_VERSION = "3.2"
   _RELABELLED_VERSIONS = (None, "3.0", "3.1")

The schema of version ``3`` stays registered, so a version ``3`` file still
reads, and can still be written when it keeps the ``3`` stamp.  If the models
are not registered, importing the package fails: ``check_component_versions``
finds ``COMPONENT_VERSIONS`` naming a version without a write schema.

*Detection.*  A stamped file (``"component_versions": {"task": 4}``) selects
``TaskReaderV4`` directly.  ``INFERENCE_TABLE`` is keyed by top-level major,
so it cannot tell a ``"3.2"`` file from a ``"3.1"`` one; a minor step needs no
table edit.  Add a content rule to
:func:`~anemoi.metadata.formats.inferred_version` only if **unstamped** files
with the new key exist.  Training must write the key **and** the stamp,
otherwise the file reads as an older version.

*Fixture and tests.*  Add ``f9_<what>.json``.  Test that the new adapter reads
the key, that a version ``3`` file still reads as before, that the gated value
raises ``VersionError`` on version ``3``, that the strict write accepts the new
file and rejects the key under a ``3`` stamp, and that it round trips.

.. code-block:: python

   raw["component_versions"] = {"data": 3, "task": 4, "lineage": 3}
   metadata = Metadata.from_dict(raw)
   print(metadata.task.timestep())   # '12h' when timestep_hours is 12

.. _recipe-new-behaviour:

(b) A new behaviour: a task name or a data type
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*When it applies.*  Training adds a task (say ``"nowcaster"``) or a dataset
``data_type`` (say ``"radar"``), and the keys stay as they are.  The new name
needs its own derived values or its own rules.

*Places to touch* (in order):

1. ``components/task.py`` for a task, ``components/data.py`` for a data type:
   the behaviour class and one table entry.  The registrations already in the
   module pick it up.
2. ``write_schema.py``, only where it lists names: ``_OFFSET_TASKS`` for a task
   that stores offsets, the ``data_type`` ``Literal`` for a data type.
3. The tests.

No version constant, no version block and no inference table are involved.

*Version bumps.*  None.  The component version, ``CURRENT_VERSION`` and the
format label stay: the layout does not change.

*Behaviour work.*

- Task: write a behaviour class that overrides ``_extend`` (the values the task
  derives or stores), add it to ``TASK_BEHAVIOURS`` under the task name.
- Data: write a behaviour class (like ``GriddedBehaviour`` or
  ``TabularBehaviour``) and add it to ``DATA_BEHAVIOURS`` under the
  ``data_type``.

.. code-block:: python

   class NowcasterBehaviour(TaskAdapter):
       def _extend(self, fields, timesteps, dataset_name):
           return {...}   # what this task derives or stores


   TASK_BEHAVIOURS["nowcaster"] = NowcasterBehaviour

The existing ``register_task_version(LAYOUT_2, ...)``,
``register_task_version(LAYOUT_3, ...)`` and
``register_data_version(LAYOUT_3, ...)`` calls at the bottom of the module run
over the whole table, so the new name is registered for every one of those
versions at import.  Data versions 1 and 2 are registered for ``gridded`` only,
so a new data type starts at version 3.  Put the class and the table entry
above those calls: an entry added after them registers nothing.  An alias for
an old spelling goes in ``TASK_NAME_ALIASES`` instead.  A task name without a
behaviour is read by the generic adapter with a warning.  The new classes are
reached with ``ComponentRegistry.get("task", 3, "nowcaster")``.

*``@requires``.*  Not needed: no version is added.  If the behaviour has a
value that only exists from some version, gate that method as in recipe (a).

*Write schema.*  The task name is any non-empty string, so nothing changes for
a task, but the offset rules are keyed by name: add the name to
``_OFFSET_TASKS`` if it stores offsets.  A new ``data_type`` is a ``Literal``
in the data schema (``_DatasetDataV3``): add it there, with the rules for its
``grid_size`` (the schema requires a size for ``"gridded"`` and ``null`` for
``"tabular"``).  Without it the strict write rejects the new type.

*Detection.*  The task name comes from ``metadata_inference.task`` and the data
type from the dataset block, so nothing needs teaching.

*Fixture and tests.*  A fixture with the new name if training already writes
one; a test that the right behaviour is chosen and that its values are the
derived ones; a test of the strict write.

.. _recipe-renamed-key:

(c) A renamed key
^^^^^^^^^^^^^^^^^

*When it applies.*  Training writes the same information under a new name, say
``timestep`` becomes ``step_length`` in ``timesteps``.  The meaning does not
change, only where the value is found.

*Places to touch* (in order):

1. ``formats.py``: a constant for the new version, ``TASK_STEP_LENGTH = 4``,
   and the ``4`` entries of ``INFERENCE_TABLE``.
2. ``components/task.py`` (or ``data.py``): the reader class and one
   registration line.
3. ``write_schema.py``: model subclasses, one ``register_write_schema`` call
   and the written-version block.
4. The fixture, its entry in the golden table, and the new tests.
5. The tables of this page and of :doc:`structure`.

The inference is one table, so there is no function to split per component and
no "newest major" constant to raise.

*Version bumps.*

- A new component version, ``task`` ``4``.  Older files keep their old name and
  must still read, so the old reader stays.
- It is a **layout change**, so the top-level step is major, ``"3.x"`` to
  ``"4.0"``: add a major ``4`` entry to ``INFERENCE_TABLE`` (see
  *Detection*).  The newest major is the largest key of a component's table,
  so nothing else knows about it.
- New format label F9.

*Reader work.*  The new reader reads the **new** name; the older readers keep
reading the old one.  The public method and its answer do not change:

.. code-block:: python

   class TaskReaderV4(TaskReaderV3):
       """Version reader for the component version ``4``: ``timesteps`` has ``step_length``."""

       def _timesteps(self, dataset_name):
           timesteps = dict(super()._timesteps(dataset_name))
           if "step_length" in timesteps:
               timesteps["timestep"] = timesteps.pop("step_length")
           return timesteps


   register_task_version(TASK_STEP_LENGTH, TaskReaderV4)

``Metadata.task.timestep()`` returns the same value on a ``3`` and on a ``4``
file.

*``@requires``.*  Not needed: the answer is the same for every version.  Use
it only if the rename comes with a new value (then it is recipe (a) as well).

*Write schema.*  Register the version ``4`` schema with a plain
``register_write_schema(TASK, TASK_STEP_LENGTH, timesteps=..., offset_timesteps=...)``
call and set ``COMPONENT_VERSIONS[TASK]`` to ``TASK_STEP_LENGTH`` in the
version block.  The new schema must **reject the old name**: dataset blocks
forbid extra keys, so a ``_TimestepsV4`` model that declares ``step_length``
and not ``timestep`` does it.  Derive it from the base ``_Block`` and repeat the
other fields (not from ``_TimestepsV3``: a subclass keeps the old field).  Set
``CURRENT_VERSION = "4.0"``.  ``validate_for_write`` accepts only a missing
version, ``"3.0"`` and ``CURRENT_VERSION`` as input; keep the earlier ones in
``_RELABELLED_VERSIONS`` only if they should still be writable, and note that
a ``"3.x"`` file with the old name then needs the ``3`` stamps, not ``4``.

*Detection.*  A stamped file selects its reader at once.  For unstamped files,
add the major ``4`` to the table of **each** component in
``INFERENCE_TABLE`` (``formats.py``):

.. code-block:: python

   INFERENCE_TABLE: dict[str, dict[int, int]] = {
       DATA: {1: LAYOUT_2, 2: LAYOUT_2, 3: LAYOUT_3, 4: LAYOUT_3},
       TASK: {1: LAYOUT_2, 2: LAYOUT_2, 3: LAYOUT_3, 4: TASK_STEP_LENGTH},
   }

A component that did not change (``data``) maps ``4`` to its old version.  A
component without an entry for ``4`` would warn on an unstamped ``"4.0"`` file,
as an unknown future format.  ``lineage`` is not in the table: it follows the
content and keeps inferring what the file records.

*Fixture and tests.*  An ``f9`` fixture with the new name.  Test that old
fixtures still give the same answers, that the new one gives the same answer
from the new name, that the strict write rejects the old name under the ``4``
stamp, and that an unstamped ``"4.0"`` file selects version ``4`` without a
warning.

.. _recipe-redefined-key:

(d) A redefined key: same name, new meaning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*When it applies.*  A key keeps its name but its meaning, unit or shape
changes, say ``timestep`` goes from a string such as ``"6h"`` to a number of
seconds.  This is the riskiest change: old and new files look alike and only
the stamp tells them apart.  A reader that guesses will return a wrong answer
silently.

**Prefer a new key name.**  Then the change is recipe (a) (a new key, the old
one stays for older files) or recipe (c) (a rename).  Use this recipe only when
the name must stay.

*Places to touch* (in order).  As in recipe (c): a constant in ``formats.py``,
the reader class and its registration line in ``components/task.py`` (or
``data.py``), the model, the ``register_write_schema`` call and the version
block in ``write_schema.py``, the fixtures and tests, and the tables of the
docs.  Add the ``INFERENCE_TABLE`` entry for the new major only when the
top-level step is major, and the ``TaskTiming``/``TaskView`` accessors
(``interface.py``) only when a public method is added.

*Version bumps.*  A new component version ``N`` (for ``task`` currently
``4``).  The top-level step follows the usual policy: minor if the layout is
the same, major if the shape of the blocks changes.  New format label F9 either
way.

*Reader work.*  Choose how the public answer behaves:

- **The public meaning does not change** (the common case): the new reader
  converts the stored value back to the old meaning, so the answer is stable
  for every version.

  .. code-block:: python

     class TaskReaderV4(TaskReaderV3):
         """Version reader for the component version ``4``: ``timestep`` is a number of seconds."""

         def _timesteps(self, dataset_name):
             timesteps = dict(super()._timesteps(dataset_name))
             seconds = timesteps.get("timestep")
             if isinstance(seconds, int):
                 timesteps["timestep"] = f"{seconds // 3600}h"   # back to the old meaning
             return timesteps


     register_task_version(TASK_SECONDS, TaskReaderV4)   # TASK_SECONDS = 4, in formats.py

- **The public meaning changes**: keep the old answer where it is meaningful
  and add a **new method** for the new meaning, gated from version ``N`` with
  ``@requires(min_version=N)``.  Gate the old method with
  ``@requires(max_version=N-1)`` so that it raises ``VersionError`` on a file
  where it would be wrong, instead of returning a value in the wrong unit:

  .. code-block:: python

     class TaskReaderV4(TaskReaderV3):
         @requires(min_version=4)
         def timestep_seconds(self, dataset_name=None): ...

     # on the base adapter, the old method
     @requires(max_version=3)
     def timestep(self, dataset_name=None): ...

*Write schema.*  Register the version ``N`` schema with the new meaning
(validated type, range or unit), as a model passed to ``register_write_schema``,
and set ``COMPONENT_VERSIONS`` to ``N``.  The older schema stays, so a ``N-1``
file still validates with the old meaning.

*Detection.*  Unstamped files infer the **older** meaning, because
:func:`~anemoi.metadata.formats.inferred_version` has nothing in the content
that tells the two apart (and must not guess from the values).  Training must
therefore write the stamp together with the new meaning.  Edit
``INFERENCE_TABLE`` only when a top-level major separates the two for sure, or
add a content rule to the function when another key does.

*Fixture and tests.*  Fixtures for both meanings, stamped.  Test that a ``N-1``
file gives the old answer, that a ``N`` file gives the answer in the stable (or
new) form, that the gated methods raise ``VersionError`` on the wrong side, and
that a ``N``-meaning file **without** the stamp reads with the old reader (the
failure to avoid, so it is documented by a test).
