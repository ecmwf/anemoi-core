##########################
 Multiple Dataset Support
##########################

Since `anemoi-training=0.4`, The framework supports training with multiple datasets
simultaneously. This enables use cases such as downscaling, or leveraging diverse
data sources to improve model generalisation.

**********
 Overview
**********

When multiple datasets are configured:

#. Encoders and decoders are defined by name under ``model.encoders`` and
   ``model.decoders``. Each one lists the datasets it reads
   (``source_datasets``) or predicts (``target_datasets``), so a dataset can
   have its own encoder and decoder, or several datasets can share one
   (for example the ``joint`` encoder of ``spatial_downscaler.yaml``).

#. Encoded representations from all datasets are combined in a shared latent space.

#. A single shared processor operates on the combined latent representation.

#. Each dataset has its own loss; the total loss is the sum of the
   per-dataset losses.

.. warning::
    All datasets share the time offsets of the task (inputs and targets).
    Every offset must be a multiple of the frequency of every dataset, so a
    dataset with a coarser frequency than the task's timestep cannot be
    used.

By default every training sample contains all datasets
(``SynchronizedLoadingPolicy``). To train on datasets that cover different
regions or periods, with one dataset per batch, see
:doc:`multi-domain-training`.


.. graphviz::
   :align: center
   :caption: The two loading policies (``dataloader.loading_policy``) and what the model receives. See :doc:`multi-domain-training` for the multi-domain policy.

   digraph loading {
     rankdir=TB;
     node [width=1.3];

     subgraph cluster_sync {
       label="SynchronizedLoadingPolicy (default)\nevery sample holds every dataset"; fontsize=10; color="#4a78a8"; style=rounded;
       sa [label="era5 reader"]; sb [label="obs reader"];
       sbatch [label="batch\n{era5, obs}", fillcolor="#d6e6f7"];
       sa -> sbatch; sb -> sbatch;
     }

     subgraph cluster_dom {
       label="MultiDomainLoadingPolicy\neach batch comes from one dataset (domain)"; fontsize=10; color="#4a78a8"; style=rounded;
       da [label="domain A reader"]; db [label="domain B reader"];
       b1 [label="batch 1\n{domain A}", fillcolor="#d6e6f7"];
       b2 [label="batch 2\n{domain B}", fillcolor="#d6e6f7"];
       da -> b1; db -> b2;
     }

     model [label="model: named encoders / decoders mapped to datasets\n(source_datasets / target_datasets, can be shared)\nand one shared processor", width=4];
     loss  [label="per-dataset losses, summed", fillcolor="#fbe9e7", color="#c0504d", width=3];

     sbatch -> model; b1 -> model; b2 -> model;
     model -> loss;
   }

Dataset-Specific Configuration
------------------------------

Any training component that must be configured per dataset (e.g. normalisation, dataset-specific options) is now defined under a dataset-specific configuration block. This makes it possible to mix datasets with different preprocessing requirements while still benefiting from shared representation learning.
Similarly, encoders and decoders can be specific to a dataset to handle differing input/output variable sets.

.. image:: ../images/multi-dataset/prog-forc-diag.png
    :scale: 50%


Example Use Cases
-----------------

The multi-dataset setup can be used for various use cases, by combining different combinations of forcing and diagnostic variables across datasets.

For example, downscaling can be achieved by using a high-resolution dataset where all variables to be downscaled are set to be diagnostics, and a lower-resolution dataset where all variables are set to be forcings.

.. image:: ../images/multi-dataset/downscaling-multi.png


Similarly, a multi-dataset variant of a limited area model can be created as follows:

.. image:: ../images/multi-dataset/lam-multi.png


*********************************
 Configuration Structure Changes
*********************************

To support per-dataset configuration, the YAML structure has changed for several config entries. The configuration now supports a dictionary-based approach ("dict-ification") for datasets and related components. The entry point is a `datasets:` field, which is a dictionary where each key is a dataset name and the value is its configuration.

For example, a configuration that previously looked like this:

.. code:: yaml

    processors:
        normalizer:
            _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
            config:
                default: mean-std


now becomes:

.. code:: yaml

    datasets:
        your_dataset_name:
            processors:
                normalizer:
                    _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
                    config:
                        default: mean-std


Each dataset is identified by a unique name, and all configuration that applies specifically to that dataset is defined within its block.


.. _multi-dataset-reader-configuration:

*********************************************
 Dataloader Dataset Reader Configuration
*********************************************

The dataloader dataset reader structure has been updated to use a dedicated
``dataset_config`` key. This is a breaking change intended to remove ambiguous
nesting and make the mapping to ``open_dataset`` explicit.

The required structure is:

.. code:: yaml

    dataloader:
        training:
            datasets:
                era5:
                    dataset_config:
                        dataset: ${system.input.dataset}
                        frequency: ${data.frequency}
                        drop: []
                        select: []
                        statistics: /path/to/statistics.zarr
                    start: 1985
                    end: 2020
                    trajectory: null

where ``dataset_config`` is passed to ``open_dataset`` as a dictionary, i.e.:

.. code:: python

    open_dataset({"dataset": ..., "frequency": ..., "drop": ..., "select": ..., "statistics": ...})


Previous format (no longer supported; rejected by config validation):

.. code:: yaml

    dataloader:
        training:
            datasets:
                era5:
                    dataset:
                        name: ${system.input.dataset}
                        frequency: ${data.frequency}
                        drop: []
                    start: 1985
                    end: 2020
                    trajectory: null


*****************
 Graph Creation
*****************

The graph must define a set of nodes for each dataset. The dataset name has to be used as the nodes name in the graph
recipe.


***************************************
 Dataset Name Conventions in Templates
***************************************

In the configuration templates provided with the framework, we use "data" as a generic placeholder for the dataset name. For example:

.. code:: yaml

    datasets:
        data:
            processors:
                normalizer:
                    _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
                    config:
                        default: mean-std


The key under datasets can be any user-defined name and serves only as an identifier for that dataset within the configuration. When adapting a template, you may rename "data" to something more descriptive (e.g. `era5`, or `cerra`), or define multiple dataset entries as needed.

All dataset-specific configuration must be nested under the corresponding dataset name.

*************************************
 Example Multi-Dataset Configuration
*************************************

Here is an example configuration snippet for two datasets, ``era5`` and ``cerra``:

.. code:: yaml

    data:
        datasets:
            era5:
                forcing:
                - "cos_latitude"
                - "cos_longitude"
                - "sin_latitude"
                - "sin_longitude"
                - "cos_julian_day"
                - "cos_local_time"
                - "sin_julian_day"
                - "sin_local_time"
                - "insolation"
                - "lsm"
                - "sdor"
                - "slor"
                - "z"
                diagnostic: [tp, cp]
                processors:
                    normalizer:
                        _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
                        config:
                            default: "mean-std"
                            std:
                            - "tp"
                            min-max:
                            max:
                            - "sdor"
                            - "slor"
                            - "z"
                            none:
                            - "cos_latitude"
                            - "cos_longitude"
                            - "sin_latitude"
                            - "sin_longitude"
                            - "cos_julian_day"
                            - "cos_local_time"
                            - "sin_julian_day"
                            - "sin_local_time"
                            - "insolation"
                            - "lsm"

            cerra:
                forcing:
                - "cos_latitude"
                - "cos_longitude"
                - "sin_latitude"
                - "sin_longitude"
                - "cos_julian_day"
                - "cos_local_time"
                - "sin_julian_day"
                - "sin_local_time"
                diagnostic: [tp]
                processors:
                    normalizer:
                        _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
                        config:
                            default: "mean-std"
                            std:
                            - "tp"
                            min-max:
                            max:
                            none:
                            - "cos_latitude"
                            - "cos_longitude"
                            - "sin_latitude"
                            - "sin_longitude"
                            - "cos_julian_day"
                            - "cos_local_time"
                            - "sin_julian_day"
                            - "sin_local_time"

Since they have different variables, each dataset has its own lists of forcing and diagnostic variables, as well as its own normaliser configuration.

*****************
 Migration Notes
*****************

#. If you are using a single dataset, you still need to define it under the datasets key when using the new layout.

#. Existing configuration values generally remain the same, but their location in the YAML file has changed.

#. All configuration snippets throughout the documentation have been updated to reflect the new structure.

#. For dataloader dataset readers, use ``dataset_config`` (outer key) and ``dataset`` (inner key). The old ``dataset``/``name`` shape is no longer supported and must be migrated.

#. We strongly recommend updating configurations to the new datasets-based layout, as this is the forward-compatible and fully supported format.
