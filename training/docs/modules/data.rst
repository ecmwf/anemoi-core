######
 Data
######

This module is used to initialise datasets (constructed using
anemoi-datasets) and load data into the model. It builds the data
readers, computes the dataset statistics and the time indices each task
needs, and checks that the configured loading policy is compatible with
the datasets and with the model's encoders.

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

.. graphviz::
   :align: center
   :caption: What one sample holds for a gridded and a tabular dataset at the same task offsets. The number of observations differs per window.

   digraph obswindows {
     grid [shape=plain, style=solid, color=white, fillcolor=white, label=<
       <table border="0" cellborder="1" cellspacing="3" cellpadding="6" color="#bbbbbb">
         <tr><td border="0"></td>
           <td border="0"><b>t-6h</b></td><td border="0"><b>t</b></td><td border="0"><b>t+6h</b></td></tr>
         <tr><td border="0" align="right">task offsets</td>
           <td width="110" bgcolor="#fff8e1">input</td><td width="110" bgcolor="#fff8e1">input</td><td width="110" bgcolor="#fbe9e7">target</td></tr>
         <tr><td border="0" align="right">gridded dataset<br/><font point-size="9">(e.g. ERA5)</font></td>
           <td>field at t-6h<br/><font point-size="9">fixed grid</font></td><td>field at t<br/><font point-size="9">fixed grid</font></td><td>field at t+6h<br/><font point-size="9">fixed grid</font></td></tr>
         <tr><td border="0" align="right">tabular dataset<br/><font point-size="9">window: "(-6h,+0]"</font></td>
           <td>obs in (t-12h, t-6h]<br/><font point-size="9">N₁ points</font></td><td>obs in (t-6h, t]<br/><font point-size="9">N₂ points</font></td><td>obs in (t, t+6h]<br/><font point-size="9">N₃ points</font></td></tr>
       </table>
     >];
   }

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

Grouped Multi-Domain
----------------------------------------

More configurability may be needed for more complex multi-domain scenarios.
The ``GroupedMultiDomainLoadingPolicy`` builds one ``MultiDataset`` per
combination of datasets, so each ``MultiDataset`` can contain multiple datasets.
This policy takes as input ``dataset_groups``, a list of lists grouping datasets
from which samples are drawn combining one dataset from every group. Passing a
single dataset group or a single dataset is also supported, in which case the
policy behaves like ``MultiDomainLoadingPolicy``.

Select it in the dataloader configuration::

   dataloader:
     loading_policy:
       _target_: anemoi.training.data.loading.GroupedMultiDomainLoadingPolicy
       dataset_groups:
         - [data, data_2]
         - [data_3]
       combination: product

Using the default (``combination: product``), a ``MultiDataset`` is created for
each combination of datasets ``((data, data_3), (data_2, data_3))``, based on the
cartesian product of the ``dataset_groups``.

Set ``combination: zip`` to pair the groups by position instead: the ``i``-th
dataset of each group forms one combination. All groups must then have the same
number of datasets. For example, with::

   dataloader:
     loading_policy:
       _target_: anemoi.training.data.loading.GroupedMultiDomainLoadingPolicy
       dataset_groups:
         - [data, data_2]
         - [data_3, data_4]
       combination: zip

The combinations are ``(data, data_3)`` and ``(data_2, data_4)``, giving two
``MultiDataset`` datasets instead of the four that ``product`` would build.

Each ``MultiDataset`` has its own valid date indices,
which are the intersection of the valid dates of the datasets in the combination.
Datasets within a group share variables and variable order, while datasets in
different groups may have different variables and variable orders. The epoch length
is the sum of the lengths of all combinations, and the batch sampler visits each
combination in a random (seeded) order.

A dataset must not appear in more than one group as this would create combinations
with itself. With ``combination: product``, a dataset must also not be listed more
than once within the same group, since this would create duplicate combinations.

Just like with ``MultiDomainLoadingPolicy``, the model routing must be
configured to handle the multiple domains and their corresponding datasets::

   model:
     encoders:
       shared:
         source_datasets: [data, data_2]
         dataset_fusing_strategy: none
         node_embedder:
           _target_: anemoi.models.layers.node_embedder.NoOpNodeEmbedder
         mapper:
           _target_: anemoi.models.layers.mapper.GraphTransformerForwardMapper
           # ... mapper configuration
       separate:
         source_datasets: [data_3, data_4]
         dataset_fusing_strategy: none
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
       separate:
         target_datasets: [data_3, data_4]
         target_node_features: [encoded_data]
         mapper:
           _target_: anemoi.models.layers.mapper.GraphTransformerBackwardMapper
           # ... mapper configuration

In this example configuration, the first group of datasets ``data`` and
``data_2`` is treated as a multi-domain with shared encoder and decoder weights,
while the second group (``data_3``, ``data_4``) is treated as a separate multi-domain
with its own encoder and decoder weights.

When using combination: zip, different groups can have different hidden node names, as long as
they are consistent with the combinations. For example, for the configuration above::

   model:
     model:
       hidden_nodes_name:
         data: hidden
         data_2: hidden_2
         data_3: hidden
         data_4: hidden_2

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

Data Module API
---------------

.. automodule:: anemoi.training.data.datamodule
   :members:
   :no-undoc-members:
   :show-inheritance:
