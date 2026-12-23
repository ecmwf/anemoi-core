##########
 Overview
##########

*Anemoi Training* trains machine-learning models for weather and climate
applications. It takes a dataset prepared with :ref:`anemoi-datasets
<anemoi-datasets:index-page>`, a model architecture from
:ref:`anemoi-models <anemoi-models:index-page>` and a graph from
:ref:`anemoi-graphs <anemoi-graphs:index-page>`, and produces a
checkpoint that :ref:`anemoi-inference <anemoi-inference:index-page>` can
run. Every part of a run is described by a YAML configuration, so most
experiments need no code changes.

*************************
 Place in the ecosystem
*************************

.. graphviz::
   :align: center
   :caption: Where anemoi-training sits in the Anemoi workflow.

   digraph ecosystem {
     rankdir=LR;
     node [width=1.6];

     datasets [label="anemoi-datasets\n(Zarr dataset)"];
     graphs   [label="anemoi-graphs\n(graph .pt, or built\non the fly)"];
     models   [label="anemoi-models\n(architectures,\npre/post-processors)"];
     training [label="anemoi-training", fillcolor="#d6e6f7", penwidth=1.6];
     tracking [label="MLflow / W&B\n(experiment tracking)", fillcolor="#f4f4f4", color="#999999"];
     ckpt     [label="checkpoint\n(inference-ready)", shape=note, style=filled, fillcolor="#fff8e1", color="#c9a227"];
     inference [label="anemoi-inference"];

     datasets -> training [label="system.input.dataset"];
     graphs   -> training [label="system.input.graph"];
     models   -> training [label="model: config"];
     training -> ckpt;
     ckpt     -> inference;
     training -> tracking [style=dashed, label="metrics,\nplots"];
   }

*****************
 How a run works
*****************

``anemoi-training train`` composes the configuration with Hydra,
validates it with Pydantic and hands it to the ``AnemoiTrainer``. The
trainer builds the components below from the config and passes them to a
PyTorch Lightning ``Trainer``.

.. graphviz::
   :align: center
   :caption: Components built by ``AnemoiTrainer`` and the config section each one comes from.

   digraph run {
     rankdir=LR;
     node [width=1.7];
     compound=true;

     cfg     [label="YAML config\n(Hydra + Pydantic)", shape=note, style=filled, fillcolor="#fff8e1", color="#c9a227"];
     trainer [label="AnemoiTrainer", fillcolor="#d6e6f7", penwidth=1.6];

     task  [label="Task\ntask:"];
     data  [label="DataModule\ndata:, dataloader:"];
     strat [label="Strategy\ntraining.strategy"];
     cbs   [label="Callbacks, loggers\ndiagnostics:"];
     ckpt  [label="Checkpoint pipeline\ntraining.checkpoint\n(optional)", fillcolor="#f4f4f4", color="#999999"];

     subgraph cluster_method {
       label="Training method (LightningModule)\ntraining.method"; fontsize=10;
       color="#4a78a8"; style="rounded"; margin=10;
       model [label="AnemoiModelInterface\nmodel:, graph:"];
       loss  [label="Losses, metrics, scalers\ntraining.training_loss, ..."];
     }

     fit [label="Lightning\nTrainer.fit()", fillcolor="#e8f3e8", color="#4f8a4f"];

     cfg -> trainer;
     trainer -> task; trainer -> data; trainer -> strat; trainer -> cbs;
     trainer -> model [lhead=cluster_method];
     task -> data [style=dashed, label="time offsets"];
     task -> model [lhead=cluster_method, style=dashed, label="inputs/targets,\nrollout"];
     ckpt -> model [lhead=cluster_method, style=dashed, label="weights"];
     model -> fit [ltail=cluster_method];
     data -> fit; strat -> fit; cbs -> fit;
   }

An experiment is defined by four independent choices, each controlled by its own config group. Each one is a
separate config group, so you can change one without touching the others:

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   -  -  Concept
      -  Config
      -  Decides
   -  -  **Task**
      -  ``task:`` (``config/task/``)
      -  *What* is learned: which time steps are inputs and which are
         targets, and whether the model is rolled out. Examples are
         ``Forecaster``, ``OffsetForecaster``, ``TemporalDownscaler``,
         ``SpatialDownscaler`` and ``Autoencoder``. See
         :doc:`../user-guide/tasks`.
   -  -  **Training method**
      -  ``training.method``
      -  *How* the model is trained: ``SingleTraining``
         (deterministic), ``EnsembleTraining`` (CRPS-type losses over
         ensemble members) or ``TransportTraining`` (diffusion and flow
         matching). See :doc:`../user-guide/training-methods`.
   -  -  **Model**
      -  ``model:``, ``graph:``
      -  The architecture: GNN, graph transformer, transformer,
         hierarchical or point-wise models, and the graph they operate
         on. See :doc:`../user-guide/models`.
   -  -  **Data**
      -  ``data:``, ``dataloader:``
      -  One or more datasets, how variables are routed (prognostic,
         forcing, diagnostic), normalisation and the sample periods. See
         :doc:`../user-guide/training` and
         :doc:`../user-guide/multi-datasets`.

**************
 Key features
**************

-  **Configurable training pipeline**: Hydra config groups, validated
   with Pydantic before a run starts (:doc:`../user-guide/configuring`).

-  **Several tasks and training methods**: deterministic and ensemble
   forecasting, diffusion and flow matching, temporal and spatial
   downscaling, and autoencoders.

-  **Multiple datasets and domains**: train on several datasets at once,
   for example a global and a limited-area dataset, or observations and
   gridded data (:doc:`../user-guide/multi-datasets`,
   :doc:`../user-guide/multi-domain-training`).

-  **Common API for gridded and tabular data**: gridded fields (regular
   and reduced Gaussian grids, unstructured meshes, limited-area
   cutouts) and tabular data (such as point observations) are handled
   through the same interface. Models operate on graphs, so the same
   configuration and training pipeline apply to both
   (:doc:`../user-guide/models`).

-  **Flexible losses**: a library of losses including multiscale and spectral losses, that can be combined with per-variable, per-node and per-timestep scalers (:doc:`../modules/losses`).

-  **Distributed training**: data parallelism, model sharding across GPUs
   (``system.hardware.num_gpus_per_model``) and ensemble parallelism
   (:doc:`../user-guide/distributed`).

-  **Checkpoint pipeline**: resume, fork, warm start, transfer learning
   and freezing, all configured under ``training.checkpoint``
   (:ref:`checkpoint_pipeline_configuration`).

-  **Experiment tracking and diagnostics**: Plotting callbacks to monitor an experiment's progress; built-in support for experiment tracking in existing tools including MlFlow and Weights & Biases; and a profiler for benchmarking performance (:doc:`../user-guide/tracking`,
   :doc:`../user-guide/benchmarking`).

*******************
 Package structure
*******************

The main sub-packages of ``anemoi.training``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   -  -  Sub-package
      -  Contents
   -  -  ``commands``
      -  The ``anemoi-training`` command line (``train``, ``config``,
         ``checkpoint``, ``mlflow``, ``profile``, ``evaluate``).
   -  -  ``config``
      -  The default YAML configuration groups.
   -  -  ``schemas``
      -  Pydantic schemas that validate the configuration.
   -  -  ``train``
      -  ``AnemoiTrainer`` and the training methods (Lightning modules).
   -  -  ``tasks``
      -  Task definitions (input/target time steps, rollout).
   -  -  ``data``
      -  Data module, dataset readers, samplers and loading policies.
   -  -  ``losses``
      -  Loss functions, scalers and loss utilities.
   -  -  ``optimizers``
      -  Optimisers that are not part of PyTorch, for example AdEMAMix.
   -  -  ``distributed``
      -  Lightning strategies and process groups for model, reader and
         ensemble parallelism.
   -  -  ``checkpoint``
      -  The checkpoint pipeline: sources, loading strategies, modifiers.
   -  -  ``diagnostics``
      -  Callbacks (plots, checkpoints, provenance), loggers and
         profilers.
