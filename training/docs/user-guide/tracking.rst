##########
 Tracking
##########

MLflow is the default experiment tracker for Anemoi: the default
diagnostics config selects the ``mlflow`` logger
(``diagnostics/log: mlflow``), but it is disabled until you set
``config.diagnostics.log.mlflow.enabled: True``. Weights & Biases is also
supported (``config.diagnostics.log.wandb``), as is logging to the MLflow
server of Azure ML (Azure MLflow) through
``anemoi.training.diagnostics.mlflow.azureml.AnemoiAzureMLflowLogger``.

*******************
 MLflow quickstart
*******************

MLflow is enabled using the config option
``config.diagnostics.log.mlflow.enabled`` and can be run offline
(necessary if the compute nodes do not have access to the internet)
using ``config.diagnostics.log.mlflow.offline``.

The main MLflow interface looks like this:

.. figure:: ../images/mlflow/mlflow_server.png
   :width: 500
   :align: center

   Example of MLflow server

Here you can see all tracked experiments and runs. A run typically
consists of one completed training session, although it is possible to
extend runs by resuming them.

It is possible to compare metrics of runs between experiments and within
the same experiment.

**NameSpaces**

Within the MLflow experiments tab, it is possible to define different
namespaces. To create a new namespace, the user just needs to pass an
'experiment_name'
(``config.diagnostics.log.mlflow.experiment_name``) to the
mlflow logger.

**Parent-Child Runs**

In the experiment tracking UI, the runs appear based on their
'run_name'. When we click on one of them, we can see a few more
parameters:

.. figure:: ../images/mlflow/mlflow_run.png
   :width: 500
   :align: center

   Example of MLflow Run

The Mlflow Run_name can be modified from the UI directly, but the MLflow
Run ID is a unique identifier for each run within the MLflow tracking
system.

When resuming a run (see :ref:`training <restart target>`), mlflow will
show the resumed run(s) as child runs. The child runs will have a
different 'mlflow run id' BUT in the logged params the metadata.run_id
will point to the parent run. For example in the screenshot below our
parent run_id is '35f50496f0494d79a2800857ad9a4f46' which is the
metadata.run_id in all child run. Runs synced from offline to online
(``anemoi-training mlflow sync``) also carry the params
``config.training.run_id``, ``config.training.<run_type>_run_id`` and, for
a fork, ``config.training.fork_run_id``: the sync writes them
(``MlFlowSync.update_run_id``), although the training config no longer has
these keys. To be able to still
identify that the run has been resumed those will include the tag
'resumedRun: True' and will display a parent run pointing to the parent
run.

.. figure:: ../images/mlflow/mlflow_resumed_run.png
   :width: 500
   :align: center

When forking a run (a ``RunIdSource`` with ``fork: true``; see
:ref:`training <restart target>`), the forked run will appear as a new entry on
the UI table. It is possible to see it is a forked run because it will have a
tag called ``forkedRun:True`` and its lineage will match the 'mlflow run_id' of
the original run.

.. note::

   **Removed:** forking into an already-prepared run id. Setting the old
   ``training.run_id`` and ``training.fork_run_id`` together used to mean "take
   the weights from run A, but log into prepared run B", tagging the new run with
   both ``resumedRun`` and ``forkedRun``. Run lineage now comes from a single
   ``training.checkpoint.source``, which names either a run to resume or a run to
   fork, never both, so that combination is no longer expressible.

   The two halves are still available separately: attach a job to a run id minted
   by ``anemoi-training mlflow prepare`` with ``fork: false`` (the prepared run has
   no checkpoint, so training starts from scratch under that id), or fork an
   existing run's weights into a fresh id with ``fork: true``. If you relied on
   combining them, please open an issue describing the workflow.

**Comparing Runs**

To compare runs, the user just needs to select the runs they would like
to compare and click on the `compare` button.

.. figure:: ../images/mlflow/mlflow_compare.png
   :width: 500
   :align: center

**Why do my model metrics look constant?**

When looking at the model metrics tab, MLFlow might seem to display
constant values or bar plots. This is a plotting artifact and if instead
you view the metrics through comparing runs then they should appear
correctly.

.. figure:: ../images/mlflow/mlflow_constant.png
   :width: 500
   :align: center

***************************************************
 Logging offline and syncing with an online server
***************************************************

When internet access is not available, as is sometimes the case on HPC
compute nodes, MLflow can be configured to run in offline mode. Logs
will be saved to a local directory. After training is done, the user can
synchronise the logs with an online MLflow server from a machine with
internet access.

.. graphviz::
   :align: center
   :caption: Online and offline MLflow tracking.

   digraph mlflow {
     rankdir=LR;
     node [width=1.6];

     train [label="training run\n(compute node)", fillcolor="#d6e6f7", penwidth=1.6];
     server [label="MLflow server", fillcolor="#e8f3e8", color="#4f8a4f"];
     local [label="local MLflow files\nsystem.output.logs.mlflow", shape=folder, style=filled, fillcolor="#fff8e1", color="#c9a227"];
     sync [label="anemoi-training\nmlflow sync"];

     train -> server [label="online:\ntracking_uri"];
     train -> local [label="offline: true"];
     local -> sync [label="later, from a node\nwith access to the server"];
     sync -> server;
   }

To enable this functionality, the `mlflow-export-import
<https://github.com/mlflow/mlflow-export-import>`_ package needs to be
manually installed:

.. code:: bash

   pip install git+https://github.com/mlflow/mlflow-export-import/#egg=mlflow-export-import

To enable offline logging, set
``config.diagnostics.log.mlflow.offline`` to ``True`` and run the
training as usual. Logs will be saved to the directory specified in
``config.system.output.logs.mlflow`` (the logger's ``save_dir``).

When training is done, use the ``mlflow sync`` command to sync the
offline logs to a server:

.. code:: bash

   $ anemoi-training mlflow sync --help

   usage: anemoi-training mlflow sync [-h] --source DIR --destination URI --run-id ID
                                      [--experiment-name NAME] [--authentication]
                                      [--export-deleted-runs] [--verbose]
                                      [--incremental]
                                      [--status {FINISHED,FAILED,KILLED}]

   Synchronise an offline run with an MLflow server.

   options:
     -h, --help            show this help message and exit
     --source DIR, -s DIR  The MLflow logs source directory.
     --destination URI, -d URI
                           The destination MLflow tracking URI.
     --run-id ID, -r ID    The run ID to sync.
     --experiment-name NAME, -e NAME
                           The experiment name to sync to. (default: anemoi-debug)
     --authentication, -a  The destination server requires authentication.
                           (default: False)
     --export-deleted-runs, -x
     --verbose, -v
     --incremental         Update the same server run on every call, sending only
                           what is new. Safe to run while the training is still
                           running. The source must be an offline store. A run
                           must be synced either with or without --incremental,
                           not both. (default: False)
     --status {FINISHED,FAILED,KILLED}
                           With --incremental: the final status of the server
                           run. By default the server run takes the offline
                           status once the offline run has ended, and stays
                           RUNNING until then. (default: None)

For example:

.. code:: bash

   anemoi-training mlflow sync -s /log/path -d http://server.com -r 123-run-id -e my-experiment

Syncing while the training runs
===============================

The sync above copies a run into a new server run on every call, so it
is meant to be run once, after the training. With ``--incremental``,
every call updates the same server run and only sends what is new, so
the command can be run at any time, also while the training is still
running, for example to follow a long training on a machine without
internet access:

.. code:: bash

   anemoi-training mlflow sync -s /log/path -d http://server.com -r 123-run-id -e my-experiment --incremental

-  The server run is created by the first call and found again by the
   tag ``sync.offline_run_id``, which holds the offline run id. Later
   calls add the new params, tags, metric points and artifacts.

-  The server run stays ``RUNNING`` until the offline run ends, then
   takes its status. ``--status FINISHED|FAILED|KILLED`` sets the final
   status instead, for example when a job was killed by the scheduler
   and the offline run was left ``RUNNING``.

-  If the parent of a resumed run, or the source of a forked run, is not
   on the server yet, it is synced first. It may also have been synced
   without ``--incremental``.

-  The command fails if the sync fails, so it can be retried.

-  ``--incremental`` does not need the ``mlflow-export-import`` package.
   The source must be an offline log directory, not a tracking server.

.. warning::

   Sync each run either with or without ``--incremental``, not both:
   the two modes would create one server run each.

For example, to sync every 15 minutes during a training:

.. code:: bash

   while true; do
      anemoi-training mlflow sync -s /log/path -d http://server.com -r 123-run-id -e my-experiment --incremental
      sleep 900
   done

Other MLflow commands
=====================

``anemoi-training mlflow`` has two more subcommands:

-  ``anemoi-training mlflow login [--url URL | --all | --list]
   [--force-credentials]`` logs in to an authenticated MLflow server and
   stores a token (needed when ``config.diagnostics.log.mlflow.authentication``
   is ``True``, or for ``mlflow sync --authentication``). Without ``--url``
   the last used server is tried.

-  ``anemoi-training mlflow prepare [--config-name NAME] [--owner OWNER]
   [--run-name NAME] [--output FILE]`` creates an MLflow run id for a
   training configuration before the training starts, and writes its
   metadata to ``./mlflow_metadata.json`` by default.
