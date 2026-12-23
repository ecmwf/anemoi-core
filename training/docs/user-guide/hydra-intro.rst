.. _hydra-intro:

######################
 Configuration Basics
######################

Anemoi training is set up in a way that you should be able to modify key
components of both the models and training without changing the code.

This configuration is achieved by using the `Hydra
<https://hydra.cc/>`__ config system.

Hydra allows for the creation of a structured configuration that can be
overridden from the command line. This allows for the creation of
configurable models and training pipelines. All while keeping the code
clean and easy to read.

Additionally, Hydra allows us to keep track of config changes and
command line overrides. This is useful for debugging and reproducing
results.

Without even generating a config file, you can try and run the training
script with the default settings:

.. code:: bash

   anemoi-training train

This will run the training script with the default settings. These
settings contain some missing values, which will intentionally crash, as
we don't know where your data is stored. This is where the config file
comes in.

******************************
 Generating User Config Files
******************************

Anemoi training provides a command line interface to generate a user
config file. This can be done by running:

.. code:: bash

   anemoi-training config generate

This will create a new config file in the current directory. The user
can then modify this file to suit their needs.

These config files are YAML files, which can be easily read and
modified.

They are split across files based on topic. For example, the system
config includes the sections related to hardware specification, inputs
(such as datasets used for training) and outputs (where to store logs,
plots, checkpoints, etc.). The model config is in the model folder.

A top-level config such as ``config.yaml`` holds a ``defaults`` list
that picks one file from each *config group* (the sub-folders ``data/``,
``model/``, ``training/``, ...). Hydra merges those files, then the
values set in the top-level file itself (``_self_``), then any
command-line overrides. The result is validated and handed to the
trainer:

.. graphviz::
   :align: center
   :caption: How Hydra composes ``config.yaml`` and its groups into one configuration.

   digraph compose {
     rankdir=LR;
     node [width=1.5];

     top [label="config.yaml\n(defaults list)", shape=note, style=filled, fillcolor="#fff8e1", color="#c9a227"];
     groups [shape=plain, style=solid, color=white, fillcolor=white, label=<
       <table border="0" cellborder="1" cellspacing="0" cellpadding="4" color="#4a78a8">
         <tr><td bgcolor="#d6e6f7"><b>group</b></td><td bgcolor="#d6e6f7"><b>default file</b></td></tr>
         <tr><td align="left">data</td><td align="left">data/zarr.yaml</td></tr>
         <tr><td align="left">dataloader</td><td align="left">dataloader/native_grid.yaml</td></tr>
         <tr><td align="left">diagnostics</td><td align="left">diagnostics/evaluation.yaml</td></tr>
         <tr><td align="left">system</td><td align="left">system/example.yaml</td></tr>
         <tr><td align="left">graph</td><td align="left">graph/multi_scale.yaml</td></tr>
         <tr><td align="left">model</td><td align="left">model/gnn.yaml</td></tr>
         <tr><td align="left">task</td><td align="left">task/forecaster.yaml</td></tr>
         <tr><td align="left">training</td><td align="left">training/single.yaml</td></tr>
       </table>
     >];

     self [label="_self_\nvalues set in config.yaml"];
     cli  [label="command-line overrides\nmodel=graphtransformer\ntraining.max_epochs=10", shape=note, style=filled, fillcolor="#fff8e1", color="#c9a227"];
     merged [label="composed config\n(DictConfig)", fillcolor="#d6e6f7", penwidth=1.6];
     schema [label="Pydantic validation\n(BaseSchema)"];
     trainer [label="AnemoiTrainer", fillcolor="#e8f3e8", color="#4f8a4f"];

     top -> groups [label="1. pick one\nfile per group"];
     groups -> merged;
     self -> merged [label="2. merge"];
     cli -> merged [label="3. override"];
     merged -> schema [label="config_validation:\nTrue"];
     schema -> trainer;
   }

To use a different file from a group, override the group on the command
line, for example ``anemoi-training train model=graphtransformer``. To change
one value, give its full path, for example
``anemoi-training train training.max_epochs=10``.

You will need to specify the location of your anemoi dataset in the
system input section. These contain ``???`` as placeholders.

Top-Level Configs
=================

``config.yaml`` is the default top-level config. Anemoi training ships
several other top-level configs, each of which selects a different
combination of config groups for a common use case:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   -  -  Config
      -  Use case
   -  -  ``config.yaml``
      -  Global forecaster on a single dataset with a GNN (default).
   -  -  ``lam.yaml``
      -  Limited-area forecaster (``graph: limited_area``,
         ``training: lam``).
   -  -  ``stretched.yaml``
      -  Forecaster on a stretched grid (``graph: stretched_grid``).
   -  -  ``multidomain.yaml``
      -  One model trained on several domains (``graph: multidomain``).
   -  -  ``multi.yaml``
      -  Forecaster with several input/output datasets (``data: multi``).
   -  -  ``hierarchical.yaml``
      -  Forecaster on a three-level hierarchical graph.
   -  -  ``point_wise.yaml``
      -  Point-wise model: an MLP processor on the data nodes, without
         graph edges.
   -  -  ``ensemble_crps.yaml``
      -  Ensemble forecaster trained with a CRPS loss
         (``training: ensemble``).
   -  -  ``transport.yaml``
      -  Forecaster trained as a transport (diffusion) model with EDM.
   -  -  ``transport_flow_matching.yaml``
      -  Transport training with flow matching.
   -  -  ``multi_transport.yaml``
      -  The two-dataset setup of ``multi.yaml`` with a transport model.
   -  -  ``autoencoder.yaml``, ``hierarchical_autoencoder.yaml``
      -  Autoencoder task (``task: autoencoder``).
   -  -  ``temporal_downscaler.yaml``,
         ``temporal_downscaler_ensemble.yaml``
      -  Temporal downscaling (interpolation between input times),
         deterministic or ensemble.
   -  -  ``spatial_downscaler.yaml``
      -  Spatial downscaling from a low- to a high-resolution dataset.
   -  -  ``benchmark_anemobs_era5.yaml``
      -  Benchmark set-up with a graph transformer on ERA5.

Select one with ``--config-name``, for example:

.. code:: bash

   anemoi-training train --config-name=lam

Generating Only the Top-Level Configs
=====================================

If you would prefer to keep all of your changes in a single file, you can
generate only the top-level configs using the ``--top-level-only`` flag:

.. code:: bash

   anemoi-training config generate --top-level-only

This writes the top-level YAML files, such as ``config.yaml`` and
``lam.yaml``, but none of the config group directories (``data/``,
``model/``, ``training/``, ...).

When composing a config, Hydra looks for each file first in the
directory you run from (or the directory given with ``--config-path``),
and then in the configs shipped with the installed ``anemoi-training``
package. As the group directories are not present locally, every group
listed in the ``defaults`` of your top-level config is loaded from the
package. You can customise them from the top-level file, either by
selecting a different option in the ``defaults`` list or by overriding
individual values in the body of the file, e.g.:

.. code:: yaml

   defaults:
   - data: zarr
   - dataloader: native_grid
   - diagnostics: evaluation
   - system: example
   - graph: multi_scale
   - model: transformer   # select a different model config (current default is gnn)
   - task: forecaster
   - training: single
   - _self_

   training:
      max_epochs: 10  # override a single value from training/single.yaml

The available options for each group can be browsed in the
``anemoi/training/config`` directory of the installed package, or in the
`anemoi-core repository
<https://github.com/ecmwf/anemoi-core/tree/main/training/src/anemoi/training/config>`__.

Because the group configs always come from the installed package,
migrating to a new version of ``anemoi-training`` only requires updating
the overrides and ``defaults`` in your top-level file. This also means
that defaults you have not overridden **can change** when you upgrade to
a new version of ``anemoi-training``.

To keep a record of the composed config, write it to a separate file
with ``anemoi-training config dump``:

.. code:: bash

   anemoi-training config dump --config-name config --output config_dump.yaml

Do not dump to ``config.yaml`` in the same directory since it is the default
output path and is overwritten without confirmation. Note that interpolations
such as ``${...}`` are written unresolved.

Some users may prefer to use the normal ``generate`` command alongside the
``--top-level-only`` flag as a reference, to see the full set of default
configs without having to search through where the code is installed.
In this case, you can use the normal ``generate`` command with the
``--output`` (``-o``) flag to write all configs into a separate directory,
e.g.:

.. code:: bash

   cd <directory>
   anemoi-training config generate --top-level-only
   anemoi-training config generate --output=reference_configs

Hydra does not search inside ``reference_configs/``, so its files are
not used for training. Do not name this directory ``config``: if a
``config`` directory exists, Hydra searches it instead of the directory
you run from. Your top-level files are ignored, and the group files
inside ``config/`` are used instead of the packaged ones. Also avoid config
group names (``data``, ``model``, ``training``, ...), as the reference
files would then show up as extra options for that group. Note that the
copy is not updated when you upgrade ``anemoi-training``. To refresh it,
delete the directory and generate it again.

.. note::

   Local config group directories take precedence over the package. If
   group directories already exist where you run from, for example from
   an earlier full ``anemoi-training config generate``, their files are
   used instead of the packaged ones. ``--top-level-only`` does not
   remove existing directories.

   This is decided file by file: with a local ``model/gnn.yaml``,
   ``model: gnn`` uses the local file, while ``model: transformer`` is
   still loaded from the package. A local file replaces the packaged file
   completely; the two are not merged. Remove any leftover group
   directories if you want the packaged configs to be used.

****************************
 Important Config Overrides
****************************

The following config options have no default value and must be set by users:

-  ``system.output.root``: Location of output directory

-  ``system.input.dataset``: Filename(s) of datasets used for training

-  ``system.input.graph``: If you have pre-computed a specific graph,
   specify its filename here. Otherwise, a new graph will be constructed
   on the fly and written to the filename given.

-  ``diagnostics.log.mlflow.tracking_uri``: URI of the MLflow server,
   used once MLflow is enabled with ``diagnostics.log.mlflow.enabled:
   True``. The MLflow logger is disabled by default, but the key has no
   default value, so set it to ``null`` if you do not use MLflow.

For datasets you can either pass an absolute path or a relative path
(excluding the file format (ex: .zarr)). This functionality requires to
have the settings.toml correctly configured `see anemoi-datasets docs
for more information on how to do so
<https://anemoi.readthedocs.io/projects/datasets/en/latest/using/configuration.html#configuration>`__

Root can be left empty (if set to Null or "") then the current working
directory will be used. Output paths for checkpoints, logs, profiler
outputs and plots are built using the root path as base.

*********************************
 Validation of the Configuration
*********************************

The configuration is validated using Pydantic before a training run
starts. To turn this off, set ``config_validation: False`` in your
top-level config (or pass ``config_validation=False`` on the command
line). For more information on validation, see :ref:`config-validation`.

To export the JSON schema the configuration is validated against, run:

.. code:: bash

   anemoi-training config schema > schema.json
