.. (C) Copyright 2026- Anemoi contributors.
..
.. This software is licensed under the terms of the Apache Licence Version 2.0
.. which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
..
.. In applying this licence, ECMWF does not waive the privileges and immunities
.. granted to it by virtue of its status as an intergovernmental organisation
.. nor does it submit to any jurisdiction.

Structure and versioning at a glance
====================================

This page shows how the metadata of a checkpoint is structured and which
version of the code reads which part of it.  It gives tables of the formats,
the layout of the file, the keys each version reads, and diagrams of the code.
:doc:`versions` explains the rules (detection, the version gate, lenient read
and strict write) and how to change the metadata.  This page does not repeat
them.

Class names in the diagrams are those of
:mod:`anemoi.metadata.components`.  Paths in the source maps are JSON paths in
the metadata.  ``mi`` stands for ``metadata_inference`` and ``<ds>`` for a
dataset name.


Four version numbers
--------------------

Four numbers look alike and mean different things:

.. list-table::
   :header-rows: 1
   :widths: 18 26 56

   * - Axis
     - Values
     - Meaning
   * - Format ``version``
     - absent, ``"1.0"``, ``"2.0"``, ``"3.0"``, ``"3.1"``
     - Top-level key of the JSON.  It describes the layout of the whole file.
       A minor step is additive, a major step changes the layout.  The
       version written by this package is ``CURRENT_VERSION`` in
       :mod:`anemoi.metadata.write_schema`.
   * - Component versions
     - ``1``, ``2``, ``3``
     - One whole number per component (``data``, ``task``, ``lineage``), only
       ever going up.  Stamped as integers in ``component_versions`` from
       format 3.1, inferred for older files
       (:mod:`anemoi.metadata.formats`).
   * - Write schemas
     - ``3``
     - The strict schemas of :mod:`anemoi.metadata.write_schema`, one per
       component version.  Only version ``3`` exists for each component, so
       only 3.x files pass the strict write.
   * - Package version
     - generated from git
     - The version of the Python package ``anemoi-metadata``.  It is not
       linked to any of the others.


Where each version is defined in the code
-----------------------------------------

Each number has one place.  The recipes in :doc:`versions` say which of them a
change touches.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - What
     - Where
     - Note
   * - Named component versions
     - ``formats.py``: ``LEGACY``, ``LAYOUT_2``, ``LAYOUT_3``,
       ``LINEAGE_NOT_RECORDED``, ``LINEAGE_UUID``, ``LINEAGE_ENTRIES``
     - Used by the registrations, the write schemas, the inference table and
       ``@requires``.
   * - Version of an unstamped file
     - ``formats.py``: ``INFERENCE_TABLE`` (``data`` and ``task``, by
       top-level major); ``components/lineage.py``: ``inferred_lineage_version``
     - The newest known major is the largest key of the table.
   * - Read adapters
     - the ``register_*_version`` calls at the bottom of
       ``components/data.py``, ``task.py`` and ``legacy.py``; the decorators of
       ``components/lineage.py``
     - Looked up with ``ComponentRegistry.get(component, version, name)``.
   * - Written format
     - ``write_schema.py``: one block with ``CURRENT_VERSION``,
       ``COMPONENT_VERSIONS`` and ``_RELABELLED_VERSIONS``
     - Checked at import against the registered write schemas and read
       adapters.
   * - Write schemas
     - ``write_schema.py``: ``register_write_schema(component, version, **models)``
     - Built from pydantic models, one call per component version.


Formats and the component versions they map to
----------------------------------------------

The names F0 to F8 are labels for the formats.  The format ``version`` does not
tell F2 to F6 apart, so the detection looks at the content (see
:ref:`version-gate` and :doc:`versions`).

.. list-table::
   :header-rows: 1
   :widths: 5 8 27 6 6 8 15 25

   * - Label
     - Format ``version``
     - What changed
     - data
     - task
     - lineage
     - Write schema
     - Fixtures in ``tests/data/``
   * - F0
     - absent
     - The ai-models era.  No ``metadata_inference`` block.
     - ``1``
     - ``1``
     - ``1``
     - rejected
     - ``f0_ai_models``, ``f0_no_variables_metadata``
   * - F1
     - ``"1.0"``
     - Single-dataset anemoi-training.  No ``metadata_inference`` block.
     - ``1``
     - ``1``
     - ``1`` or ``2``
     - rejected
     - ``f1_single_dataset``, ``f1_ensemble``, ``f1_null_diagnostic``
   * - F2
     - ``"2.0"``
     - Multi-dataset layout with a ``metadata_inference`` block (dataset
       names, one block per dataset).
     - ``2``
     - ``2``
     - ``2``
     - rejected
     - ``f2_early``, ``f2_dev_scalar_index``
   * - F3
     - ``"2.0"``
     - F2 plus the input and output relative date indices.
     - ``2``
     - ``2``
     - ``2``
     - rejected
     - ``f3_single_dataset``, ``f3_multi_dataset``,
       ``f3_temporal_downscaler``
   * - F4
     - ``"2.0"``
     - ``task`` at the top level.
     - ``2``
     - ``2``
     - ``2``
     - rejected
     - ``f4_task_top_level``
   * - F5
     - ``"2.0"``
     - Flexible time steps: offsets, ``rollout_shift`` and ``advance_map``.
     - ``2``
     - ``2``
     - ``2``
     - rejected
     - ``f5_offsets``
   * - F6
     - ``"2.0"``
     - ``metadata_inference.task``, ``uuid``, ``checkpoint_lineage``,
       ``base_seed`` and more; ``parent_uuid`` after a warm start.
     - ``2``
     - ``2``
     - ``3``
     - rejected
     - ``f6_main``, ``f6_warm_start``
   * - F7
     - ``"3.0"``
     - Richer batch: a ``data_type`` and a ``grid_size`` per dataset, no
       ``shapes``.  What training writes today.
     - ``3``
     - ``3``
     - ``3``
     - rejected until ``component_versions`` stamps are added; then
       accepted and written as F8 (``"3.1"``)
     - ``f7_richer_batch``
   * - F8
     - ``"3.1"``
     - F7 plus ``component_versions``.  What this package writes.
     - ``3``
     - ``3``
     - ``3``
     - written
     - none: the tests build it from ``f7_richer_batch``

The write schema column is the result of
:func:`~anemoi.metadata.write_schema.validate_for_write`.  A rejected file can
still be written with ``validate=False`` (see :ref:`lenient-and-strict`).

The lineage version follows what the file records, not the format: ``1`` is
nothing, ``2`` is ``uuid`` (and ``parent_uuid``), ``3`` is
``checkpoint_lineage``.  This is why F1 has two possible values.  The task
version ``3`` has the same layout as ``2``; it only exists so that the stamp
versions the task component on its own.


What is inside a checkpoint
---------------------------

A checkpoint is a zip file.  The metadata is one JSON file and the supporting
arrays sit next to it (see :doc:`versions` for how the file is found):

.. code-block:: text

   <top-dir>/
     anemoi-metadata/
       anemoi.json                    the metadata (older files: ai-models.json)
       <dataset>/latitudes.numpy      supporting arrays, grouped per dataset
       <dataset>/longitudes.numpy
       <dataset>/...                  grid_indices, output_mask, other masks
     ...                              model weights and other entries

Older single-dataset files store the arrays flat.  A tabular dataset has no
arrays.  The paths are listed in ``supporting_arrays_paths`` in the JSON.

The keys of format 3.0 and 3.1 (F7 and F8) are shown below.  The tag in square
brackets says which part of the code reads a key.  ``timesteps`` sits in the
block of each dataset but belongs to the ``task`` component.

.. code-block:: text

   version                      [format]   "3.1" ("3.0" from training)
   component_versions           [format]   3.1 only: {"data": 3, "task": 3, "lineage": 3}

   uuid                         [lineage]
   parent_uuid                  [lineage]  only after a warm start
   checkpoint_lineage           [lineage]  [{"loading_strategy": ..., "parent_uuid": ...}, ...]

   metadata_inference
     dataset_names              [task]     ["era5", "obs", ...]; the data adapters are built for them
     task                       [task]     "forecaster", "offset-forecaster", ...
     run_id, seed, base_seed    [raw]      also read from the top level
     <dataset>                             one block per dataset
       data_type                [data]     "gridded" or "tabular" (new in 3.0)
       grid_size                [data]     int or null (new in 3.0)
       data_indices             [data]     {"input": {name: index}, "output": {name: index}}
       variable_types           [data]     {"forcing", "target", "prognostic", "diagnostic"}
       timesteps                [task]     timestep, relative date indices, and for
                                           the offset forecaster offsets, rollout_shift, advance_map

   config                       [raw]      also read by data and task for fallbacks
   dataset                      [raw]      also read by data (variables metadata, data request, ...)
   training, tracker, model     [raw]
   provenance_training          [raw]
   seed, base_seed, run_id      [raw]
   timestamp                    [raw]
   data_indices                 [data 1]   top level, F0 and F1 layout only
   supporting_arrays_paths      [arrays]   {<dataset>: {"latitudes": {"path": ..., "shape": ..., "dtype": ...}, ...}}

Format 2.0 files also have ``metadata_inference.<ds>.shapes`` (read by data
version ``2``), and F0 and F1 files have no ``metadata_inference`` at all.
The source maps below give the paths per version.


Source maps: where each version reads its information
-----------------------------------------------------

Each table lists the JSON paths that feed a value.  An arrow (``->``) means a
fallback: the next path is tried when the earlier one gives nothing.
**derived** means the value is computed and not read.  **raw** means it is
read from an unversioned section (``config`` or ``dataset``), so a version
does not protect it.  "as 2" means the same as the column before.

.. note::

   The ``data`` version covers only the ``metadata_inference.<ds>`` fields
   (``data_type``, ``grid_size``, ``data_indices``, ``variable_types`` and the
   ``shapes`` it falls back on).  Much of what the data adapter returns comes
   from the unversioned ``config`` and ``dataset`` dumps (the rows marked
   **raw**), so a change there is not caught by a data version.  See the note in
   :doc:`versions`.

data (per dataset)
^^^^^^^^^^^^^^^^^^

``dataset.<ds>`` below means the ``dataset`` dump of the dataset: the entry
named after the dataset when it is a dictionary, else the whole ``dataset``
dump (a legacy checkpoint has one dataset called ``data``).

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Information
     - ``1`` (F0, F1)
     - ``2`` (F2 to F6)
     - ``3`` (F7, F8)
   * - Dataset names
     - always ``["data"]``
     - ``mi.dataset_names``
     - as 2
   * - ``data_type`` (chooses the behaviour)
     - always ``"gridded"`` (only a gridded adapter is registered)
     - always ``"gridded"``; a stored key is ignored (only a gridded adapter
       is registered)
     - ``mi.<ds>.data_type`` -> ``"gridded"``.  Gridded and tabular adapters
       are registered.
   * - Input indices
     - ``data_indices.data.input.full`` and ``dataset.variables`` (**raw**).
       The value is the position in the ``full`` list.
     - ``mi.<ds>.data_indices.input``
     - as 2
   * - Output indices
     - ``data_indices.data.output.full`` and ``dataset.variables`` (**raw**)
     - ``mi.<ds>.data_indices.output``
     - as 2
   * - Variable types
     - forcing, diagnostic: ``config.data.forcing``, ``config.data.diagnostic``
       (**raw**; ``null`` is empty).
       prognostic (**derived**): the positions in
       ``data_indices.model.output.prognostic``, mapped through
       ``data_indices.model.output.full`` and ``data_indices.data.output.full``
       to ``dataset.variables``.
       target (**derived**): every output name.
     - ``mi.<ds>.variable_types.{forcing,prognostic,diagnostic,target}``
     - as 2
   * - ``grid_size``
     - the chain of 2, then the point count of ``data_request.grid``
       (``O96``: 40320, ``N320``: 542080) (**derived**)
     - ``mi.<ds>.shapes.grid`` -> last item of ``dataset.<ds>.shape`` (**raw**)
     - ``mi.<ds>.grid_size`` -> the chain of 2.  Tabular: always ``None``, no
       read.
   * - ``variables_metadata``
     - the source of 2, then repaired: ``mars`` backfilled, computed
       forcings flagged, ``accumulated: true`` read as an accumulation.
       Built from the variable names when empty (**derived**, with a warning).
     - ``dataset.<ds>.variables_metadata``, with
       ``dataset.<ds>.constant_fields`` marking ``constant_in_time`` (**raw**)
     - as 2
   * - Data request, ``grid``, ``area``
     - same in every version (gridded behaviour; tabular: ``None``):
       ``dataset.<ds>.data_request``, else the first ``data_request`` found
       nested in ``dataset.<ds>``, preferring one with a ``grid``
       (**raw**).  ``grid`` and ``area`` are keys of the request.
     - as 1
     - as 1
   * - Sources, open arguments
     - same in every version: ``dataset.<ds>.sources`` and
       ``dataset.<ds>.arguments`` (**raw**)
     - as 1
     - as 1
   * - Data frequency
     - same in every version: ``config.task.output_timestep`` ->
       ``dataset.<ds>.frequency`` -> ``config.data.frequency`` (**raw**)
     - as 1
     - as 1
   * - Dataloader config
     - same in every version: ``config.dataloader.<partition>``, with the
       ``datasets.<ds>`` entry when there is one (**raw**)
     - as 1
     - as 1
   * - Supporting arrays
     - not in the adapter: the zip entries listed in
       ``supporting_arrays_paths``, held by ``DatasetArrays``
     - as 1
     - as 1

No data accessor uses ``@requires``.  ``DatasetArrays`` carries the data
version, but no array member is gated yet.

task (per checkpoint, timing stored per dataset)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The reader of version ``3`` is an empty subclass of the reader of ``2``, so
they share a column.  The task is one per checkpoint but its timing lives in
each dataset block.  The adapter builds one timing per dataset and raises
``TaskTimingError`` on the checkpoint-level accessors when they differ.

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - Information
     - ``1`` (F0, F1)
     - ``2`` and ``3`` (F2 to F8)
   * - Task name
     - ``mi.task`` -> top-level ``task`` (F4) -> ``"forecaster"``, in every
       version.  The alias ``time-interpolator`` becomes
       ``temporal-downscaler`` only when the class is chosen.  Version ``1``
       has the generic and the ``forecaster`` adapters only.
     - as 1, with every task name
   * - Dataset names
     - always ``["data"]``
     - ``mi.dataset_names``
   * - ``timestep``
     - ``config.task.timestep`` -> ``config.task.input_timestep`` ->
       ``config.data.timestep`` (**raw**) -> ``"6h"``
     - ``mi.<ds>.timesteps.timestep`` -> the same ``config`` chain (**raw**) ->
       ``None``.  Timeless and autoencoder: ``"0H"``.
   * - Relative date indices
     - input: ``range(n_in)``; output: ``range(n_in, n_in + n_out)``
       (**derived**)
     - ``mi.<ds>.timesteps.{input,output}_relative_date_indices`` -> derived
       as in 1.  Training indices: ``relative_date_indices_training`` ->
       sorted input and output (**derived**).
   * - ``n_step_input``
     - length of the input indices -> ``config.task.multistep_input`` ->
       ``config.training.multistep_input`` (**raw**) -> ``1``
     - same chain, ending in ``None``
   * - ``n_step_output``
     - length of the output indices -> ``config.task.multistep_output`` ->
       ``config.training.multistep_output`` (**raw**) -> ``1`` once the
       input side is known
     - as 1
   * - Explicit times
     - the choice depends on the content, not the version: without
       ``mi.dataset_names``, ``config.training.explicit_times`` ->
       ``config.task.explicit_times`` (**raw**) -> the date indices
     - with ``mi.dataset_names``: the date indices
   * - ``lagged``
     - ``-s * timestep`` for ``s < n_step_input`` (**derived**); the
       behaviours below replace it
     - as 1
   * - Offsets, ``rollout_shift``, ``advance_map`` (set by the behaviour)
     - ``forecaster``: **derived** from the timestep and the step counts.
       ``offset-forecaster``: ``mi.<ds>.timesteps.{input_offsets,
       output_offsets, rollout_shift, advance_map}``, a missing one derived as
       for the forecaster.
       ``temporal-downscaler``: ``config.task.{input_timestep,
       output_timestep, output_left_boundary, output_right_boundary}``
       (**raw**), else the timestep and the data frequency.
       ``timeless``, ``autoencoder``: ``[0]``.
       Generic adapter: ``None``.
     - as 1

The ``task`` version covers only ``mi.task`` and ``mi.<ds>.timesteps``.  The
``config`` fallbacks above are unversioned, like those of the data component.
No task accessor uses ``@requires``.

lineage (per checkpoint)
^^^^^^^^^^^^^^^^^^^^^^^^

The three lineage adapters have empty bodies; all the logic is in
``LineageAdapter``, whose accessors carry ``@requires``.  A gated value on an
older version raises ``VersionError`` (see :ref:`version-gate`).  The version
is picked by content: a list ``checkpoint_lineage`` gives ``3``, else ``uuid``
or ``parent_uuid`` gives ``2``, else ``1``.

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Information
     - ``1``
     - ``2``
     - ``3``
   * - ``uuid``
     - ``@requires(2)``: ``VersionError``
     - ``uuid``
     - as 2
   * - ``parent_uuid``
     - ``@requires(2)``: ``VersionError``
     - ``parent_uuid`` -> ``None``
     - ``parent_uuid`` -> ``parent_uuid`` of the last ``checkpoint_lineage``
       entry -> ``None``
   * - ``entries``
     - ``@requires(3)``: ``VersionError``
     - ``@requires(3)``: ``VersionError``
     - ``checkpoint_lineage`` (``[]`` when it is not a list)

Unversioned sections
^^^^^^^^^^^^^^^^^^^^

These are read by ``SectionsReader`` (``metadata.sections``) and never
versioned.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Item
     - JSON path, with fallbacks
   * - ``provenance``
     - ``provenance_training`` (when not empty) -> ``provenance`` -> ``{}``
   * - ``timestamp``
     - ``timestamp`` -> ``created_at`` (a datetime or an ISO string)
   * - ``run_id``
     - top-level ``run_id`` -> ``mi.run_id``
   * - ``seed``, ``base_seed``
     - each: top level -> ``mi.<key>``; a key recorded nowhere is left out
   * - ``precision``
     - ``config.training.precision``
   * - ``config``, ``dataset``, ``training``, ``tracker``, ...
     - the top-level key as stored, ``{}`` when it is not a dictionary


Diagrams
--------

Layers
^^^^^^

``Metadata`` is the user-facing object.  It hands out views, which delegate
to a ``CheckpointAdapter``.  The adapter finds the version of each component
(:mod:`anemoi.metadata.formats`), asks the ``ComponentRegistry`` for the
adapter classes and holds the unversioned ``SectionsReader``.  Nothing writes
to the raw dictionary: ``to_dict()`` returns it as read.

.. graphviz::
   :caption: The layers, from the user down to the raw dictionary.
   :align: center

   digraph layers {
       rankdir=TB;
       nodesep=0.3;
       ranksep=0.4;
       node [shape=box, style="rounded,filled", fillcolor="#ffffff", fontname="Helvetica", fontsize=10];
       edge [fontname="Helvetica", fontsize=9];

       user [label="user code", shape=plaintext, style=""];
       metadata [label="Metadata\n(anemoi.metadata.interface)", fillcolor="#f1e7f7"];
       views [label="views\nDatasetView, DatasetData, DatasetArrays\nTaskView, LineageView, SectionsView", fillcolor="#f1e7f7"];
       adapter [label="CheckpointAdapter (anemoi.metadata.base)\n.task  .lineage  .data(name)  .sections\n.component_versions  .is_legacy"];
       formats [label="formats\ncomponent_versions(raw):\nstamp, else inferred"];
       registry [label="ComponentRegistry\nresolve(component, version, name)"];
       data [label="data adapters\none per dataset", fillcolor="#e6f0fa"];
       task [label="task adapter\none per checkpoint", fillcolor="#fbeedf"];
       lineage [label="lineage adapter\none per checkpoint", fillcolor="#e3f3ea"];
       sections [label="SectionsReader\nunversioned raw keys", fillcolor="#efefef"];
       raw [label="raw JSON dict\nnever changed", fillcolor="#efefef"];

       user -> metadata;
       metadata -> views [label="creates"];
       views -> adapter [label="delegate"];
       adapter -> formats [label="versions"];
       adapter -> registry [label="build_task_adapter\nbuild_lineage_adapter\nbuild_data_adapters"];
       registry -> data;
       registry -> task;
       registry -> lineage;
       adapter -> sections [label="holds"];
       data -> raw;
       task -> raw;
       lineage -> raw;
       sections -> raw;
   }

Adapter composition
^^^^^^^^^^^^^^^^^^^

The data and task adapters vary on two axes: the component version and a name
(the ``data_type``, or the task name).  Each concrete class is built as
``type(name, (Behaviour, VersionReader, BaseAdapter))`` by
``register_data_version`` and ``register_task_version``, which share one helper,
``register_component_version``.  The three parts have separate jobs:

.. graphviz::
   :caption: What each layer provides, and how they become one class.
   :align: center

   digraph composition {
       rankdir=TB;
       nodesep=0.4;
       ranksep=0.5;
       node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];
       edge [fontname="Helvetica", fontsize=9];

       behaviour [fillcolor="#f7ecfa", label="Behaviour: what it means\n\ndata (GriddedBehaviour, TabularBehaviour):\ndata_type, grid_size, data_request\n\ntask (ForecasterBehaviour, ...):\n_extend (offsets, rollout_shift, advance_map)\nTimelessBehaviour also overrides\n_default_n_step_input, _default_n_step_output,\n_config_timestep"];
       reader [fillcolor="#e6f0fa", label="Version reader: where it is stored\n\ndata (DataReaderV2, V3, V1):\nrecorded_data_type, variable_indices,\noutput_variable_indices, variable_types,\nvariables_metadata, _dataset_section,\n_recorded_grid_size\n\ntask (TaskReaderV2, V3, V1):\n_timesteps, _config_timestep, _explicit_times,\n_data_frequency, _default_n_step_input,\n_default_n_step_output"];
       base [fillcolor="#efefef", label="Base adapter: shared logic\n\nDataAdapter: variables, masks, categories,\ngrid and area, sources, frequency,\nselect_variables, dataloader_config\n\nTaskAdapter: timing, for_dataset, n_step_*,\noffsets, _build_timing\n\nboth declare the reader hooks and raise\nNotImplementedError until a reader provides them"];
       component [fillcolor="#ffffff", label="ComponentAdapter\nthe raw dict, _section, _inference,\ndataset_names, _dataset_block;\ncomponent, version and name\nset by the registry"];
       concrete [fillcolor="#f3f3f3", label="concrete class, for example GriddedV3\nor OffsetForecasterV2\n\nregistered by register_component_version with\nComponentRegistry.register(component, version, name=...)"];

       behaviour -> concrete [label="1st base"];
       reader -> concrete [label="2nd base"];
       base -> concrete [label="3rd base"];
       base -> component [label="subclass of"];
   }

The registered classes are listed below.  Their names are generated
(``<Name>V<version>``); they are not attributes of any module.  Get one from
the registry, for example ``ComponentRegistry.get("data", 3, "gridded")`` or
``ComponentRegistry.get("task", 2, "offset-forecaster")``.

.. list-table::
   :header-rows: 1
   :widths: 20 26 26 28

   * - Component
     - Version ``1``
     - Version ``2``
     - Version ``3``
   * - ``data``, gridded
     - ``GriddedV1``
     - ``GriddedV2``
     - ``GriddedV3``
   * - ``data``, tabular
     - none
     - none
     - ``TabularV3``
   * - ``task``, one per task name (``forecaster``, ``offset-forecaster``,
       ``temporal-downscaler``, ``timeless``, ``autoencoder``) and a
       generic one
     - ``ForecasterV1`` and the generic ``TaskV1``
     - ``ForecasterV2``, ``OffsetForecasterV2``, ...
     - ``ForecasterV3``, ``OffsetForecasterV3``, ...
   * - ``lineage``
     - ``LineageV1``
     - ``LineageV2``
     - ``LineageV3``

Tabular datasets only exist from data version ``3``.  Older layouts record no
``data_type``, so their datasets are all gridded.

Python looks up a method from left to right in the bases, so a behaviour can
override a reader, and a reader can override the base.  The two orders below
were printed from the registry with ``__mro__``.

.. graphviz::
   :caption: Method lookup order of ``GriddedV3``, registered as data, ``3``, ``gridded``.
   :align: center

   digraph gridded_v3 {
       rankdir=TB;
       nodesep=0.3;
       ranksep=0.3;
       node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];
       edge [fontname="Helvetica", fontsize=9];

       c1 [fillcolor="#f3f3f3", label="1  GriddedV3\nbuilt by register_data_version"];
       c2 [fillcolor="#f7ecfa", label="2  GriddedBehaviour\ndata_type, grid_size, data_request"];
       c3 [fillcolor="#e6f0fa", label="3  DataReaderV3\nrecorded_data_type, _recorded_grid_size"];
       c4 [fillcolor="#e6f0fa", label="4  DataReaderV2\nthe other readers, all 7 hooks"];
       c5 [fillcolor="#efefef", label="5  DataAdapter\nshared logic"];
       c6 [fillcolor="#ffffff", label="6  ComponentAdapter, object"];

       c1 -> c2 -> c3 -> c4 -> c5 -> c6;
   }

.. graphviz::
   :caption: Method lookup order of ``OffsetForecasterV2``, registered as task, ``2``, ``offset-forecaster``.
   :align: center

   digraph offset_forecaster_v2 {
       rankdir=TB;
       nodesep=0.3;
       ranksep=0.3;
       node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];
       edge [fontname="Helvetica", fontsize=9];

       c1 [fillcolor="#f3f3f3", label="1  OffsetForecasterV2\nbuilt by register_task_version"];
       c2 [fillcolor="#f7ecfa", label="2  OffsetForecasterBehaviour\n_extend: stored values replace the derived ones"];
       c3 [fillcolor="#f7ecfa", label="3  ForecasterBehaviour\n_extend: derived offsets"];
       c4 [fillcolor="#fbeedf", label="4  TaskReaderV2\nall 6 hooks"];
       c5 [fillcolor="#efefef", label="5  TaskAdapter\n_build_timing, _extend (empty)"];
       c6 [fillcolor="#ffffff", label="6  ComponentAdapter, object"];

       c1 -> c2 -> c3 -> c4 -> c5 -> c6;
   }

``OffsetForecasterBehaviour._extend`` calls ``super()`` first, which reaches
the forecaster derivation, and then lays the stored values over it.  For
version ``3`` the reader ``TaskReaderV3`` sits in front of ``TaskReaderV2``.
The legacy classes add readers in front of the version ``2`` reader:

.. code-block:: text

   GriddedV1     -> GriddedBehaviour -> DataReaderV1 -> DataReaderV2 -> DataAdapter -> ComponentAdapter
   ForecasterV1  -> ForecasterBehaviour -> TaskReaderV1 -> _LegacyMixin -> TaskReaderV2 -> TaskAdapter -> ComponentAdapter

Lineage chain
^^^^^^^^^^^^^

The lineage component has no second axis.  There is one class per version,
each a subclass of the previous one with an empty body; the logic and the
``@requires`` gates are in ``LineageAdapter``.

.. graphviz::
   :caption: The lineage adapters, registered as lineage, ``1``, ``2`` and ``3``.
   :align: center

   digraph lineage {
       rankdir=TB;
       nodesep=0.3;
       ranksep=0.35;
       node [shape=box, style="rounded,filled", fillcolor="#e3f3ea", fontname="Helvetica", fontsize=10];
       edge [fontname="Helvetica", fontsize=9];

       v3 [label="LineageV3\nrecords checkpoint_lineage"];
       v2 [label="LineageV2\nrecords uuid, parent_uuid"];
       v1 [label="LineageV1\nrecords nothing"];
       base [label="LineageAdapter\nuuid @requires(2)\nparent_uuid @requires(2)\nentries @requires(3)", fillcolor="#efefef"];
       component [label="ComponentAdapter", fillcolor="#ffffff"];

       v3 -> v2 [label="subclass of"];
       v2 -> v1 [label="subclass of"];
       v1 -> base [label="subclass of"];
       base -> component [label="subclass of"];
   }

Read flow and write flow
^^^^^^^^^^^^^^^^^^^^^^^^

Reading never migrates the metadata.  It finds a version for each component,
asks the registry for the matching adapter and wraps the adapters in views.
See :ref:`version-gate` for ``@requires`` and :doc:`versions` for the
detection rules.

.. graphviz::
   :caption: Reading a checkpoint (lenient).
   :align: center

   digraph read_flow {
       rankdir=TB;
       nodesep=0.35;
       ranksep=0.35;
       node [shape=box, style="rounded,filled", fillcolor="#ffffff", fontname="Helvetica", fontsize=10];
       edge [fontname="Helvetica", fontsize=9];

       start [label="Metadata.from_checkpoint(path)\nMetadata.from_dict(raw)"];
       adapter [label="CheckpointAdapter(raw)\nholds a deep copy of raw"];
       versions [fillcolor="#f1e7f7", label="component_versions(raw)\nper component: a valid stamp (int >= 1) wins,\nelse the version is inferred from\nversion and the content"];
       task [fillcolor="#fbeedf", label="build_task_adapter(raw, v_task)\nname: mi.task, top-level task, \"forecaster\"; then the alias"];
       lineage [fillcolor="#e3f3ea", label="build_lineage_adapter(raw, v_lineage)"];
       names [label="dataset_names = task.dataset_names()"];
       data [fillcolor="#e6f0fa", label="build_data_adapters(raw, v_data, names)\nprobe with the gridded class,\nrecorded_data_type() per dataset,\nthen resolve with that data_type"];
       registry [fillcolor="#efefef", label="ComponentRegistry.resolve()\nexact version, else the nearest older;\nwarns if newer than known,\nolder than all, or the name is unknown"];
       views [label="Metadata wraps the adapters in views"];
       gate [fillcolor="#fde8e8", label="an accessor with @requires(min_version, max_version)\nraises VersionError outside its range"];

       start -> adapter -> versions -> task -> lineage -> names -> data -> views -> gate;
       task -> registry [style=dashed, arrowhead=none];
       lineage -> registry [style=dashed, arrowhead=none];
       data -> registry [style=dashed, arrowhead=none];
   }

Writing is strict.  The validation takes the stamps from the metadata and does
not infer them.

.. graphviz::
   :caption: Writing a checkpoint (strict).
   :align: center

   digraph write_flow {
       rankdir=TB;
       nodesep=0.35;
       ranksep=0.35;
       node [shape=box, style="rounded,filled", fillcolor="#ffffff", fontname="Helvetica", fontsize=10];
       edge [fontname="Helvetica", fontsize=9];

       save [label="save_metadata(path, metadata)\nreplace_metadata(path, metadata)"];
       choice [shape=diamond, label="validate?"];
       skip [fillcolor="#efefef", label="validate=False\nthe dict is written as it is\n(the CLI load and edit commands)"];
       validate [fillcolor="#f1e7f7", label="validate_for_write(raw)\n1  version: absent, \"3.0\" or \"3.1\"\n2  component_versions: an int >= 1 with a write schema\n3  write schema of each component (data 3, task 3, lineage 3)\n4  config and a dataset entry per dataset exist\nall problems are collected"];
       error [fillcolor="#fde8e8", label="WriteValidationError\nlists every problem"];
       output [fillcolor="#e3f3ea", label="output\nversion \"3.1\"\ncomponent_versions {data: 3, task: 3, lineage: 3}"];

       save -> choice;
       choice -> skip [label="no"];
       choice -> validate [label="yes"];
       validate -> error [label="invalid"];
       validate -> output [label="valid"];
   }

Call paths
----------

Two examples show how the layers meet.  Each line calls the one below it.  The
tag says which layer defines the method.

``metadata.task.n_step_input``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   TaskView.n_step_input                        view: delegates
     TaskAdapter.n_step_input                   base: self.timing.n_step_input
       TaskAdapter.timing                       base: timings of all datasets, same or TaskTimingError
         TaskAdapter.timings()                  base: one timing per dataset name
           TaskAdapter.for_dataset(ds)          base
             TaskAdapter._build_timing(self._timesteps(ds), ds)    base
               _timesteps(ds)                   reader: mi.<ds>.timesteps
               _default_n_step_input()          reader: config fallbacks (no input indices)
               _default_n_step_output(n_in)     reader: config fallbacks (no output indices)
               _config_timestep()               reader: config fallbacks (no stored timestep)
               _explicit_times("input", ...)    reader
               _explicit_times("target", ...)   reader
               _extend(fields, timesteps, ds)   behaviour: offsets, rollout_shift, advance_map
               TaskTiming(...)                  holds n_step_input

``dataset.data.grid_size()``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a gridded dataset in a data version ``3`` checkpoint:

.. code-block:: text

   DatasetData.grid_size()                      view: delegates
     GriddedBehaviour.grid_size()               behaviour: self._recorded_grid_size()
       DataReaderV3._recorded_grid_size()       reader: mi.<ds>.grid_size, if an int
         DataReaderV2._recorded_grid_size()     reader, through super(): mi.<ds>.shapes.grid,
                                                then dataset.<ds>.shape[-1]

   TabularBehaviour.grid_size()                 behaviour: None, nothing is read
   DataReaderV1._recorded_grid_size()           legacy reader: the chain of 2, then the
                                                point count of the grid in data_request

``DatasetView.number_of_grid_points`` is not the same call: it prefers the
length of ``arrays.grid_indices``, then of ``arrays.latitudes``, and uses
``data.grid_size()`` last.
