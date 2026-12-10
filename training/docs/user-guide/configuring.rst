##############################
 Basic Training Configuration
##############################

Anemoi training is designed so you can adjust key parts of the models
and training process without needing to modify the underlying code.

A basic introduction to the configuration system is provided in
:ref:`hydra-intro`. This section will go into more detail on how to
configure the training pipeline.

***********************
 Default Config Groups
***********************

A typical config file will start with specifying the default config
settings at the top as follows:

.. code:: yaml

   defaults:
   - data: zarr
   - dataloader: native_grid
   - diagnostics: evaluation
   - system: example
   - graph: multi_scale
   - model: gnn
   - task: forecaster
   - training: single
   - _self_

These are group configs for each section. The options after the defaults
are then used to override the configs, by assigning new features and
keywords.

You can also find these defaults in other configs, like the ``system``,
which implements:

.. code:: yaml

   defaults:
   - hardware: example
   - input: example
   - output: example

Config files are resolved in decreasing priority order: a path supplied via
``--config-path`` always takes precedence, followed by the current working
directory, and finally the packaged defaults shipped with ``anemoi-training``.
A file or group override found in a higher-priority location shadows any
matching file in a lower-priority location. If the current working
directory contains a ``config/`` directory, that directory is searched
instead of the working directory itself.

*****************************
 YAML-based config overrides
*****************************

The config files are written in YAML format. This allows for easy
overrides of the default settings. For example, to change the model from
the default GNN to a transformer, select a different option in the
``defaults`` list:

.. code:: yaml

   defaults:
   - model: transformer

This will override the default model config with the transformer model.

You can also override individual settings. For example, to change the
learning rate from the default value of 0.625e-4 to 1e-3, you can add
the following to the config you're using:

.. code:: yaml

   training:
      optimization:
         lr: 1e-3

You can also change the GPU count to whatever you have available:

.. code:: yaml

   system:
      hardware:
         num_gpus_per_node: 1

This matches the interface of the underlying defaults in Anemoi
training.

***************************
 Dataloader dataset layout
***************************

.. note::

   The dataset reader settings of each dataset are given under
   ``dataset_config``. The dataset name (``your_dataset_name`` below) must
   match the name used under ``data.datasets`` (``data`` in the default
   configs):

   .. code:: yaml

      dataloader:
         training:
            datasets:
               your_dataset_name:
                  dataset_config:
                     dataset: ${system.input.dataset}
                     frequency: ${data.frequency}
                     drop: []
                  start: 1985
                  end: 2020

   The older layout without ``dataset_config`` is rejected by config
   validation.

*********************
 Example Config File
*********************

Here is an example of a config file that changes the model to a
transformer, the learning rate to 1e-3, and the number of GPUs to 1. We
also need to specify the paths to the data, output, and graph data and
give the names of the files to use. You can get a dataset from the
`Anemoi Datasets catalogue <https://anemoi.ecmwf.int/>`_ or create one
using the `Anemoi Datasets
<https://anemoi-datasets.readthedocs.io/en/latest/>`_ package.

You can create a graph using `Anemoi Graphs
<https://anemoi-graphs.readthedocs.io/en/latest/>`_ or one will be
created for you at runtime. Note that you must specify a filename for
the graph, here we use ``first_graph_n320.pt``.

The MLflow logger is disabled by default, but its ``tracking_uri`` has no
default value and must still be set (``null`` is fine while MLflow is
disabled).

.. code:: yaml

   defaults:
   - data: zarr
   - dataloader: native_grid
   - diagnostics: evaluation
   - system: example
   - graph: multi_scale
   - model: transformer # Change from default group
   - task: forecaster
   - training: single
   - _self_

   config_validation: True

   diagnostics:
      log:
         mlflow:
            tracking_uri: null

   training:
      optimization:
         lr: 1e-3

   system:
      hardware:
         num_gpus_per_node: 1
      output:
         root: /home/username/anemoi/training/output
      input:
         dataset: dataset-n320-2019-2021-6h.zarr
         graph: first_graph_n320.pt

When we save this `example.yaml` file, we can run the training with this
config using:

.. code:: bash

   anemoi-training train --config-name=example.yaml

*******************************
 Command-line config overrides
*******************************

It is also possible to use command line config overrides. We can switch
out group configs using

.. code:: bash

   anemoi-training train model=transformer

or override individual config entries such as

.. code:: bash

   anemoi-training train system.hardware.num_gpus_per_node=1

or combine everything together

.. code:: bash

   anemoi-training train --config-name=example.yaml model=transformer system.hardware.num_gpus_per_node=1

.. _config-validation:

*******************
 Config validation
*******************

It is possible to validate your configuration before starting a training
run using the following command:

.. code:: bash

   anemoi-training config validate --config-name example.yaml

By default the config is looked up on the search path described above (the
current working directory and the packaged defaults). To validate a config
that lives somewhere else without changing directory, point ``--config-path``
at its directory, exactly as for ``anemoi-training train``:

.. code:: bash

   anemoi-training config validate --config-path /path/to/configs --config-name example.yaml

This will check that the configuration is valid and that all the
required fields are present. If your config is correctly defined then
the command will show an output similar to:

.. code:: text

   INFO Validating configs.
   INFO Appending current working directory (/path/to/configs) to the search path.
   INFO Search path is now: [...]
   INFO Config files validated.

Otherwise if there is an issue with some of your configuration fields,
Pydantic will report an error message. If your config is missing the
definition of a required field, then the validation will also fail. This
can be the case if you pull the defaults anemoi configs and do not
replace the empty fields (represented by ``???``) with the actual
values. Similarly if you have a field that is expected to use an
environment variable and you do not have it set, the validation will
fail. To overcome this issue and still be able to validate the config,
you can use the ``--mask_env_vars`` (``-m``) flag. When using this
flag, the validation is still performed, but environment variables that
are not set are masked with placeholder values. For example, with the
``system/hardware/slurm.yaml`` hardware config outside a SLURM job:

.. code:: bash

   $ anemoi-training config validate --config-name=example --mask_env_vars
   INFO Validating configs.
   WARNING Environment variable SLURM_GPUS_PER_NODE not found, masking with 0
   WARNING Environment variable SLURM_NNODES not found, masking with 0
   INFO Config files validated.

Note that ``config validate`` always validates, even if the config sets
``config_validation: False``.

Below is an example config with a field that is not correctly indented
(in this case ``log`` should be nested under ``diagnostics``):

.. code:: yaml

   defaults:
   - data: zarr
   - dataloader: native_grid
   - diagnostics: evaluation
   - system: example
   - graph: multi_scale
   - model: transformer # Change from default group
   - task: forecaster
   - training: single
   - _self_


   diagnostics:
   log:
     mlflow:
       tracking_uri: null

Validating it reports the following error:

.. code:: text

   ERROR
   💣 2 validation errors for BaseSchema
   diagnostics
     Input should be a valid dictionary or instance of DiagnosticsSchema [type=model_type, input_value=None, input_type=NoneType]
   log
     Extra inputs are not permitted [type=extra_forbidden, input_value={'mlflow': {'tracking_uri': None}}, input_type=DictConfig]
   ERROR 💣 Exiting

``diagnostics`` is empty (``None``) because ``log`` is not indented, and
``log`` is reported as an unknown top-level entry.

Most sections forbid unknown entries, so a typo in a key name is
reported as an error. For example, misspelling ``offline`` as
``ofline``:

.. code:: yaml

   diagnostics:
     log:
       mlflow:
         tracking_uri: null
         ofline: True # typo, should be offline

is reported as:

.. code:: text

   💣 1 validation error for BaseSchema
   diagnostics.log.mlflow.`anemoi.training.diagnostics.mlflow.logger.AnemoiMLflowLogger`.ofline
     Extra inputs are not permitted [type=extra_forbidden, input_value=True, input_type=bool]

Please note there might still be cases not captured by the current
schemas. For example, the ``data`` section accepts unknown entries, so a
misspelled key there is silently ignored. It is always good to double
check the configuration file before running the training. If you
identify any issues with the schemas or missing functionality, please
raise an issue on the `Anemoi Core repository
<https://github.com/ecmwf/anemoi-core/issues>`_.

Another type of error that we can see when working with Pydantic, is
when we have a union of schemas, and then we try to validate using on
those schemas config. For information about Unions, please refer to the
`Pydantic documentation
<https://docs.pydantic.dev/latest/concepts/unions/>`_. For example,
let's say we have a config with a union of schemas like the following:

.. code:: yaml

   defaults:
   - data: zarr
   - dataloader: native_grid
   - diagnostics: evaluation
   - system: example
   - graph: multi_scale
   - model: transformer # Change from default group
   - task: forecaster
   - training: single
   - _self_


   graph:
      nodes:
         hidden:
            attributes:
               area_weight:
                  _target_: anemoi.graphs.nodes.attributes.SphericalAreaWeights
                  norm: unit-max

In the example above, Pydantic will try to validate the
``area_weight`` entry against the union ``NodeAttributeSchemas``, which
contains all the possible schemas for graph node attributes:

.. code:: python

   SingleAttributeSchema = (
       PlanarAreaWeightSchema
       | MaskedPlanarAreaWeightsSchema
       | SphericalAreaWeightSchema
       | CutOutMaskSchema
       | GridsMaskSchema
       | NonmissingAnemoiDatasetVariableSchema
       | TimedeltasSchema
   )

   NodeAttributeSchemas = SingleAttributeSchema | BooleanOperationSchema

If the entry does not match any schema, the validation fails with one
error per schema in the union (abbreviated):

.. code:: text

   💣 17 validation errors for BaseSchema
   graph.nodes.hidden.attributes.area_weight.PlanarAreaWeightSchema._target_
     Input should be 'anemoi.graphs.nodes.attributes.PlanarAreaWeights', ... [type=literal_error, ...]
   graph.nodes.hidden.attributes.area_weight.MaskedPlanarAreaWeightsSchema._target_
     Input should be 'anemoi.graphs.nodes.attributes.MaskedPlanarAreaWeights' [type=literal_error, ...]
   graph.nodes.hidden.attributes.area_weight.SphericalAreaWeightSchema.fill_value
     Field required [type=missing, input_value={'_target_': 'anemoi.grap...ts', 'norm': 'unit-max'}, input_type=DictConfig]
   graph.nodes.hidden.attributes.area_weight.CutOutMaskSchema._target_
     Input should be 'anemoi.graphs.nodes.attributes.CutOutMask' or 'anemoi.graphs.nodes.attributes.LimitedAreaMask' [type=literal_error, ...]
   ...
   ERROR 💣 Exiting

Pydantic cannot match the entry with ``SphericalAreaWeightSchema``
(it is missing ``fill_value``), so it tries every other schema in the
union and reports an error for each. To find the real issue, look for
the error of the schema whose ``_target_`` you intended to use, here
``SphericalAreaWeightSchema.fill_value``.
