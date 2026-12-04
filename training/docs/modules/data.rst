######
 Data
######

This module is used to initialise datasets (constructed using
anemoi-datasets) and load data into the model. It performs
validation checks, such as ensuring that the training dataset end date is
before the start date of the validation dataset.

Each training, validation, and test dataset is a map-style dataset:
an index selects one sample, which ``__getitem__`` reads from all data
readers. The datamodule pairs each dataset with a sampler that decides
which samples a rank loads and in which order, and with a dataloader
that records its position so that training can resume in the middle of
an epoch.

Dataset Architecture
====================

The data module provides three types of dataset readers that wrap
anemoi-datasets data:

Gridded Data Reader
-------------------

The ``GriddedDataReader`` class is used for standard atmospheric data
on a native grid. It provides a simple interface for reading data samples
at specified time indices.

Tabular Data Reader
-------------------

The ``TabularDataReader`` class reads tabular (observation) datasets,
selected when the dataset configuration has a ``window`` and a
``frequency``. Each sample holds the observations of its time windows,
with per-observation coordinates and timedeltas. The timedeltas are in
seconds from the sample's reference time, so observations in earlier
windows have more negative values; during rollout they are measured from
the forecast time of the current step.

Trajectory Data Reader
----------------------

The ``TrajectoryDataReader`` class extends ``GriddedDataReader`` to read
5-D ``trajectories``-layout datasets (forecast initialisations x steps),
selected when the dataset configuration has a ``trajectory`` section.
Each forecast initialisation is an independent sequence and the forecast
step is the position within it, so a training sample never crosses
initialisation boundaries.

The optional ``trajectory.sampling.stride`` sets the spacing between
sample anchors within a sequence: ``null`` (the default) gives
non-overlapping windows and ``1`` keeps every valid position.

Multi-Dataset
-------------

The ``MultiDataset`` class provides a higher-level wrapper that can
synchronize and combine multiple datasets (``GriddedDataReader``,
``TabularDataReader`` or ``TrajectoryDataReader`` instances). This is the primary interface used
for training and supports:

* Synchronizing samples across multiple datasets with different grids
* Handling grid sharding for distributed training

Shuffling and the split of samples between groups of ranks are done by the
sampler that the datamodule builds, not by the dataset.

.. note::

   Users wishing to change the format of the batch input into the model
   should sub-class ``MultiDataset`` and override the ``get_sample``
   method.

Time information
----------------

Every sample, source and template carries a time axis
(:class:`anemoi.models.data.time.TimeAxis`): one time offset per
gridded step or tabular window, measured from the sample's reference
time, and the absolute date of that reference, one per sample. The
offsets are shared by every sample of a batch; the reference dates are
not. So the valid time of step ``t`` of sample ``b`` is
``source.time.reference[b] + source.time.offsets[t]``
(``source.time.valid_times()``).

The readers set it: the reference date is the anchor time of the sample,
which is the same for every dataset, and the offsets come from the dates
each step was read at. Selecting and joining time steps keep it in step,
and the task checks it against its own offsets when it takes the inputs
and the targets, so a dataloader window that does not match the task
fails at the first batch rather than silently.

A rollout moves the forecast time on by one rollout shift at each step.
The targets of a step are *rebased* (``rebase_time``: same absolute
times, measured from the later reference), while the advanced inputs are
*translated* (``translate_time``: same offsets, the data now holds the
later times). The forecaster checks that the windows it reuses or takes
from the outputs are one shift apart. Predictions are built from the
targets' template, so they carry the targets' times, and the loss rejects
a prediction and a target at different times.

At inference, :meth:`AnemoiModelInterface.predict_step` fills in the
model's input offsets for payloads that do not give ``time_offsets``,
rejects payloads that give other ones, and places the outputs at the
model's output offsets from the input's ``reference_date``, so the
returned payloads carry ``time_offsets`` and, when the input is dated,
``reference_date``.

Data Loading Policy
--------------------

The ``DataLoadingPolicy`` pairs the dataset construction above with the
batch sampler that orders, shards and batches its samples, so the two always
stay consistent with each other. It is selected via the
``dataloader.loading_policy`` config entry. The default,
``SynchronizedLoadingPolicy``, builds one synchronized ``MultiDataset`` and
splits the samples of a distributed sampler into batches with torchdata's
``BatchSampler``, which remembers its position so that training can resume
in the middle of an epoch.

Multi-Domain
------------

``MultiDomainLoadingPolicy`` builds one independently indexed
``MultiDataset`` per domain. A domain is the spatial structure of a dataset
(grid, resolution, geographical extent); all domains share the same variables,
and a typical case is a set of stretched-grid domains that share a global
dataset and add different regional ones. Its batch sampler visits domains in a
random (seeded) order and keeps every batch domain-homogeneous, including when
the configured batch size is greater than one. The readers may use different
grids and date ranges.

Select it in the dataloader configuration::

   dataloader:
     loading_policy:
       _target_: anemoi.training.data.loading.MultiDomainLoadingPolicy

Common variables are checked for metadata compatibility when training starts.
Flat encoder-processor-decoder models can route each domain through its own
hidden mesh while sharing the encoder, processor, and decoder weights. Each
mapped hidden node set must have corresponding domain-to-hidden,
hidden-to-hidden, and hidden-to-domain edges in the graph. Hidden node and edge
feature dimensions must match because the model weights remain shared.

The model routing names the hidden mesh for each domain and assigns the same
encoder and decoder group to both domains::

   model:
     model:
       hidden_nodes_name:
         data: hidden
         data_2: hidden_2
     encoders:
       shared:
         source_datasets: [data, data_2]
         dataset_fusing_strategy: none   # one domain per batch, pass-through node embedder
         node_embedder:
           _target_: anemoi.models.layers.node_embedder.NoOpNodeEmbedder
         mapper:
           _target_: anemoi.models.layers.mapper.GraphTransformerForwardMapper
           # ... mapper configuration
     decoders:
       shared:
         target_datasets: [data, data_2]
         target_node_features: [encoded_data]
         mapper:
           _target_: anemoi.models.layers.mapper.GraphTransformerBackwardMapper
           # ... mapper configuration

The ``shared`` key is user-defined; datasets listed in the same group use the
same mapper weights. Because each batch holds a single domain, the encoder uses
the ``none`` fusing strategy: the domains must have the same number of input channels, and
they may never share a batch. Before building the model, training asks the
loading policy which datasets can share a batch
(``DataLoadingPolicy.co_loaded_datasets``) and raises if a ``none`` encoder could
receive two of its source datasets together, so the same encoder under
``SynchronizedLoadingPolicy`` fails at start-up. Domains with different variables need the
``sequential`` strategy with a projecting ``node_embedder`` such as ``LinearNodeEmbedder`` (see the anemoi-models documentation on
multi-dataset models). ``hidden`` and ``hidden_2`` must be nodes in the
graph configuration, with ``data -> hidden -> data`` and
``data_2 -> hidden_2 -> data_2`` edges. The complete example is the top-level
``multidomain`` configuration, which builds on the single-domain stretched-grid
configurations (first domain ``data``) and adds the second domain ``data_2``; its
graph is defined in the ``graph=multidomain`` group.

With the current distributed strategy, domain-specific trainable node and edge
features must be disabled because the active domain, and therefore the active
graph-specific parameters, changes between batches.

API Reference
=============

Dataset Readers
---------------

.. automodule:: anemoi.training.data.readers
   :members:
   :no-undoc-members:
   :show-inheritance:

Multi-Dataset API
-----------------

.. automodule:: anemoi.training.data.multidataset
   :members:
   :no-undoc-members:
   :show-inheritance:

Data Loading Policy API
------------------------

.. automodule:: anemoi.training.data.loading
   :members:
   :no-undoc-members:
   :show-inheritance:
