##########
 Training
##########

The Anemoi Training module is the heart of the framework where machine
learning models for weather forecasting are trained. This section will
guide you through the entire training process, from setting up your data
to configuring your model and executing the training pipeline.

*************
 Setup Steps
*************

Anemoi Training requires two primary components to get started:

Step 1 and 2:
=============

#. **Graph Definition from Anemoi Graphs:** This defines the structure
   of your machine learning model, including the layers, connections,
   and operations that will be used during training.

#. **Dataset from Anemoi Datasets:** This provides the training data
   that will be fed into the model. The dataset should be pre-processed
   and formatted according to the specifications of the Anemoi Datasets
   module.

These 2 steps are outlined in :ref:`prep-training-components`.

Step 3: Configure the Training Process
======================================

Once your graph definition and dataset are ready, you can configure the
training process. Anemoi Training allows you to adjust various
parameters such as learning rate, batch size, number of epochs, and
other hyperparameters that control the training behavior.

To configure the training:

-  Specify the training parameters in your configuration file or through
   the command line interface.
-  Replace all "missing" values in config `???` with the appropriate
   values for your training setup.
-  Choose the task (see :doc:`tasks`), training method
   (see :doc:`training-methods`), and model type from :ref:`Models <Models>`.
-  Optionally, customize additional components like the normaliser or
   optimization strategies to enhance model performance.

*****************
 Parallelization
*****************

Anemoi Training supports different parallelization strategies based on
the training task (see :ref:`Strategy <strategy target>`):

-  **DDPGroupStrategy**: Used for deterministic training tasks
-  **DDPEnsGroupStrategy**: Used for ensemble training tasks

These strategies have to be set depending on the model task specified in
the configuration.

Step 4: Set Up Experiment Tracking (Optional)
=============================================

Experiment tracking is an essential aspect of machine learning
development, allowing you to keep track of various runs, compare model
performances, and reproduce results. Anemoi Training can be easily
integrated with popular experiment tracking tools like **TensorBoard**,
**MLflow** or **Weights & Biases (W&B)**.

These different tools provide various features such as visualizing
training metrics, logging hyperparameters, and storing model
checkpoints. You can choose the tool that best fits your workflow and
set it up to track your training experiments.

To set up experiment tracking:

#. Install the desired experiment tracking tool (e.g., TensorBoard,
   MLflow, or W&B).
#. Configure the tool in your training configuration file or through the
   command line interface.
#. Start the experiment tracking server and monitor your training runs
   in real-time.

****************************
 Reproducibility and Seeding
****************************

Anemoi Training seeds the random number generators used during training
to control stochastic parts of a run. This helps repeat experiments, but
it does not guarantee exact reproducibility across hardware, software
versions, or distributed executions because floating-point numerics and
parallel reductions can still differ slightly.

-  Set ``training.seed`` if you want a fixed base seed for a run, for
   example with ``anemoi-training train training.seed=42``.
-  If ``training.seed`` is ``null`` (the default), a run that continues
   from a checkpoint takes the base seed stored in the checkpoint, and a
   new run draws a random base seed. In distributed training all ranks
   use the seed drawn on rank 0.

Anemoi Training derives unsigned 32-bit runtime seeds from the selected base seed
for the trainer, model communication groups, the data shuffle, and every training
batch. Both the base seed and the derived trainer seed are stored in the checkpoint
metadata (as ``base_seed`` and ``seed``); the derived trainer seed is also logged
during training.

Resuming a run
==============

A run resumed from a checkpoint loads the same batches and draws the same random
numbers as a run that was never interrupted. This holds for checkpoints saved at the
end of an epoch and in the middle of one, provided the resumed job uses the same base
seed, data, dataloader configuration, and distributed configuration. A checkpoint
saved on exactly the last training batch of an epoch is the exception: PyTorch
Lightning resumes it into an empty epoch.

-  **Base seed.** With ``training.seed: null`` a resumed or forked run takes the
   ``base_seed`` stored in the checkpoint. A seed set in ``training.seed`` is used
   as given; if it differs from the checkpoint's, Anemoi Training logs a warning and
   the run does not continue exactly: the rest of the interrupted epoch repeats some
   samples and skips others, and every step draws different random numbers. This is
   useful, for example, to try different randomness after a loss spike while keeping
   the optimiser state. A run that loads only the weights (a
   ``training.checkpoint.loading`` strategy such as ``WeightsOnlyLoader``) is a new
   run and does not use the checkpoint's seed. Checkpoints from
   versions that did not store a base seed resume with the run's own seed, and
   Anemoi Training logs a warning that the run does not continue exactly.
-  **Data order.** The training shuffle depends only on the base seed and the
   epoch. The dataloader counts the samples it has handed out, and this count is
   stored in the checkpoint, so a resumed run continues with the next batch. This
   works with and without ``dataloader.persistent_workers``. The resumed run must
   use the same ``dataloader.num_workers.training``: the stored dataloader position
   depends on the number of workers, and a resumed run with a different number
   stops with an error when it starts loading data.
-  **Model randomness.** The random number generators are seeded at the start of
   every training batch from the base seed, the model communication group, the
   epoch, and the batch number. Random numbers used by stochastic parts of the model,
   such as noise injection or diffusion noise, therefore do not depend on what was
   drawn before the batch, and no generator state needs to be stored.

When the rollout changes between epochs (``rollout.epoch_increment > 0``), the
number of samples changes with it, and the dataloaders are rebuilt every epoch.

The same data and random numbers do not guarantee bitwise identical results. Two
things can prevent this:

-  Some GPU kernels add up results, such as gradients, in an order that can change
   between runs.
-  With several GPUs, the gradients of all GPUs are summed in an order that can
   change between runs, for example when a run is resumed. The default settings
   ``training.strategy.static_graph: false`` and
   ``training.strategy.find_unused_parameters: true`` keep this order fixed, so a
   resumed run continues bitwise identically if the GPU kernels are reproducible.
   Setting them to ``true`` and ``false`` can make training of large models
   faster, but gives up this guarantee.

Metrics that PyTorch Lightning averages over an epoch, such as the epoch value of
the training loss, can differ for the epoch in which a run was resumed: Lightning
does not store their running means in the checkpoint, so these values only cover
the steps after the resume. Validation metrics logged for every batch are logged at
Lightning's count of validation batches in the current job, which starts again at
zero after a resume, so their values appear shifted.

Step 5: Execute Training
========================

With everything set up, you can now execute the training process. Anemoi
Training will use the graph definition and dataset to train your model
according to the specified configuration.

To execute training:

-  Run the training command given below, ensuring that all paths to the
   graph definition and dataset are correctly specified.
-  Monitor the training process, adjusting parameters as needed to
   optimize model performance.
-  Upon completion, the trained model will be registered and stored for
   further use.

Make sure you have a GPU available and simply call:

.. code:: bash

   anemoi-training train

**************
 Data Routing
**************

Anemoi Training uses the Anemoi Datasets module to load the data.

Anemoi training implements data routing, in which you can specify which
variables are used as ``forcings``; used as input only, and which
variables are as ``diagnostics``; appear as output only and to be
predicted by the model. All remaining variables will be treated as
``prognostic``, i.e. they appear as both inputs and outputs.

``Forcings`` are variables such as solar insolation or land-sea-mask.
These would make little sense to predict as they are external to the
model. These can be static (like the land-sea-mask) or dynamic (like
solar insolation). Note within anemoi, forcing does not have the
classical NWP meaning of external variables which impact the model, such
as wind forcing applied to an ocean model. Instead, forcing here refers
to any variable which is an input only. In some cases this includes
'traditional forcing', alongside other variables.

``Diagnostics`` includes the variables like precipitation that we want
to predict, but which may not be available in forecast step zero due to
technical limitations. These can aso include derived quantities which we
wish to train the model to predict directly, but do not want to use as
inputs.

``Prognostic`` variables are the variables like temperature or humidity
that we want to predict and appear as both inputs and outputs.

The user can specify the routing of the data for each dataset separately
by setting the ``config.data.datasets.your_dataset_name.forcing`` and
``config.data.datasets.your_dataset_name.diagnostic``. These are
named strings, as Anemoi datasets enables us to address variables by
name. Any variable in the dataset which is not listed as either forcing
or diagnostic (or dropped, see :ref:`Dataloader <Dataloader>` below),
will be classed as a prognostic variable.

.. code:: yaml

   data:
      datasets:
         your_dataset_name:
            forcing:
               - solar_insolation
               - land_sea_mask
            diagnostic:
               - total_precipitation

************
 Dataloader
************

Anemoi uses the Dataloader class from `PyTorch`_ to load the input batches for the upcoming training steps. The data is asynchronously prefetched from a filesystem and stored in CPU memory until a batch is required by the GPU.

.. _PyTorch: https://docs.pytorch.org/docs/stable/data.html#single-and-multi-process-data-loading

The dataloader config exposes configuration options of the underlying pytorch dataloaders. By default, ``num_workers`` dataloading processes are created for every GPU. Each worker will prefetch a maximum of ``prefetch_factor`` batches.


.. code:: yaml

   num_workers:
      training: 8
      validation: 8
      test: 8
   batch_size:
      training: 2
      validation: 4
      test: 4

   limit_batches:
      training: null
      validation: null
      test: 20

   prefetch_factor:
      training: 2
      validation: 2
      test: 2

   persistent_workers: false
   multiprocessing_context: None


``persistent_workers`` keeps the dataloader workers alive between epochs
instead of starting new ones every epoch, which saves the worker startup time.
It defaults to ``false``. The setting does not change the data or the random
numbers of a run, and a resumed run continues the data order of the
interrupted run either way, see `Resuming a run`_. When the rollout changes
between epochs, the dataloaders are rebuilt every epoch and start new workers
regardless of this setting.

Determining the optimal number of workers depends on your system and training setup. More dataloader processes can increase your filesystem bandwidth, at the cost of higher CPU memory usage. Higher source resolutions and larger batch sizes increase the memory required per worker. When the available CPU memory is not sufficient for the requested number of workers, your training run will crash. One can use the `anemoi dataloader benchmark`_ to quickly test different setups and determine the optimal configuration for your training setup.

.. _anemoi dataloader benchmark: https://github.com/ecmwf/anemoi-core/pull/818

The config entry ``limit_batches`` is an option to limit the number of batches loaded by the dataloader. This can be useful for testing and debugging purposes, allowing you to run a shorter training loop without processing the entire dataset.

The config entry ``multiprocessing_context`` allows you to specify the multiprocessing context for the dataloader workers.
The default is ``None``, which uses the default context for your system. Typically, there is no need to change this, but in some cases, such as when using certain libraries or running on specific platforms, you may need to set it to ``fork`` or ``spawn`` to avoid issues with multiprocessing.

.. note::

   When training directly from S3, it is required to use the ``spawn`` multiprocessing context to avoid issues with the underlying library used to access S3.


The dataloader file also describes the files used for training,
validation and testing, and the datasplit For machine learning, we
separate our data into: training data, used to train the model;
validation data, used to assess various version of the model throughout
the model development process; and test data, used to assess a final
version of the model. Best practice is to separate the data in time,
ensuring the validation and test data are suitably independent from the
training data.

For each dataset `your_dataset_name`, we define the start and end
time of each section of the data.
This can be given as a full date, or just the year, or year and month,
in these cases the first of the month/first of the year is used.

We also define the dataset reader options under ``dataset_config``.
This includes the dataset source (``dataset``) and optional keys such as
``frequency``, ``drop``, ``select`` and ``statistics``. These can be set
separately for the different training/validation/test parts of the
dataset `your_dataset_name`, for example, if test data is stored in a
different file.

By default, every variable within the dataset is used. If this is not
desired, variables can be listed within ``drop`` and they won't be used.
Conversely, if only a few variables from the file are needed ``select``
can be used in place of drop, and only the listed variables are used.
The same overall set of variables must be used throughout training,
validation and test. If using different files, which contain different
variables, the items listed in drop/select may vary.

.. literalinclude:: yaml/dataloader.yaml
   :language: yaml





***************
 Normalisation
***************

Machine learning models are sensitive to the scale of the input data. To
ensure that the model can learn effectively, it is important to
normalise the input data, so all variables exhibit a similar range. This
ensures variables have comparable contributions to the loss function,
and enables the model to learn effectively.

The nornmaliser is one of many 'preprocessors' within anemoi, it
implements multiple strategies that can be applied to the data using the
config. Currently, the normaliser supports the following strategies:

-  ``none``: No normalisation is applied.
-  ``mean-std``: Data is normalised by subtracting the mean and dividing
   by the standard deviation
-  ``std``: Data is normalised by dividing by the standard deviation.
-  ``min-max``: Data is normalised by substracting the min value and
   dividing by the range.
-  ``max``: Data is normalised by dividing by the max value.

Values like the land-sea-mask do not require additional normalisation as
they already span a range between 0 and 1. Variables like temperature or
humidity are usually normalised using ``mean-std``. Some variables like
the geopotential height should be max normalised, so the 'zero' point
and the proportional distance from this point is retained,

The user can specify the normalisation strategy by choosing a default
method, and additionally specifying specific cases for certain variables
under ``config.data.datasets.your_dataset_name.processors.normalizer.config``:

.. code:: yaml

   data:
      datasets:
         your_dataset_name:
            processors:
               normalizer:
                  _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
                  config:
                     default: mean-std
                     none:
                        - land_sea_mask
                     max:
                        - geopotential_height

An additional option in the normaliser overwrites statistics of specific
variables onto others. This is primarily used for convective
precipitation (cp), which is a fraction of total precipitation (tp), by
overwriting the cp statistics with the tp statistics, we ensure the
fractional relationship remains intact in the normalised space. Note
that this is a design choice.

.. code:: yaml

   data:
      datasets:
         your_dataset_name:
            processors:
               normalizer:
                  config:
                     remap:
                        cp: tp

*********
 Imputer
*********

It is important to have no missing values (e.g. NaNs) in the data when
training a model as this will break the backpropagation of gradients and
cause the model to predict only NaNs. For fields which contain missing
values, we provide options to replace these values via an "imputer".
During training NaN values are replaced with the specified value for the
field. The default imputer is "none", which means no imputation is
performed. The user can specify the imputer for each dataset by setting
``datasets.your_dataset_name.processors.imputer`` under the
``data/zarr.yaml`` file. It is common to impute with the mean value,
ensuring that the variable value over NaNs becomes zero after mean-std
normalisation. Another option is to impute with a given constant.


.. code:: yaml

   datasets:
      your_dataset_name:
         imputer:
            default: "none"
            mean:
               - 2t

         processors:
            imputer:
               _target_: anemoi.models.preprocessing.imputer.InputImputer
               config: ${data.datasets.your_dataset_name.imputer}

.. _usage-target_smoothing:

******************
 Target Smoothing
******************

Target smoothing replaces selected variables of the training batch by a
spatially smoothed version, for example to train against a Gaussian blob
instead of a single grid point per event (a "mask" of cyclone centres).
It is applied once per batch, in ``on_after_batch_transfer``, on the raw
values, after the batch is gathered and spatially pre-processed and
before any normalisation, so the smoothing and ``clamp_max`` work in
physical units. Training and validation targets are both smoothed.

Only variables that are not model inputs (``diagnostic`` or ``target``
variables) can be selected, so the model inputs are never altered. The
smoother belongs to the training module and is not part of the model: it
is not stored in the checkpoint and inference is unchanged. The model
output is not mapped back, it predicts the smoothed field.

The matrix (rows are the output grid points, columns the input grid
points) is given either as a file or as an edge set of the training
graph, exactly one of the two:

.. code:: yaml

   data:
      datasets:
         your_dataset_name:
            diagnostic: [tc_mask]
            target_smoothing:
               variables: [tc_mask]
               # either a sparse matrix file ...
               matrix_path: /path/to/gauss_weight-data_to_data.npz
               # ... or a weighted edge set of the training graph:
               # edges_name: [data, to, data]
               # edge_weight_attribute: gauss_weight
               # src_node_weight_attribute: null # optional, multiplied into the weights
               normalisation: none # or row
               clamp_max: 1.0 # optional upper bound, e.g. for overlapping blobs

``normalisation``
   ``none`` (default) uses the matrix as given. If its diagonal is 1 on
   every grid point, a single grid point with value 1 becomes a blob
   with maximum exactly 1 at that point, so the matrix must have weight
   1 on the diagonal for a peak of 1 (for example built with
   ``GaussianDistanceWeights`` and ``norm: null``, see below). A warning
   naming the minimum and maximum diagonal value is logged at start-up
   when the diagonal is not 1 (tolerance 1e-6). ``row`` rescales rows to
   sum to 1, which gives a local weighted mean (constant fields are
   preserved, a single point keeps its mass but its peak is much lower
   than 1).

``clamp_max``
   Optional upper bound applied after smoothing, useful in ``none`` mode
   where blobs of nearby events add up.

Missing values: a NaN point (including a field that is entirely NaN) is
treated as 0 while smoothing and is restored to NaN afterwards, so NaNs
never spread into finite values and ``allow_nans`` / ``ignore_nans``
behave as without smoothing.

The matrix must be square and have the dataset grid size (checked at
start-up and per batch). With ``edges_name`` the edge set and its
attributes must exist in the training graph, and its source and target
nodes must have the same size. The matrix is held in float32 on the batch
device, the smoothing is computed in float32 and the result is cast back
to the batch dtype. When the batch is sharded over the model-parallel
group, the selected variables are gathered, smoothed and sharded again.

**Building the matrix with anemoi-graphs**

Use a recipe with a ``data -> data`` edge set within a cut-off radius and
Gaussian distance weights. The example below uses a Gaussian with sigma
= 100 km cut at 250 km on N320. The ``sigma`` of
``GaussianDistanceWeights`` is in radians on the unit sphere (100 km /
6371 km = 0.015696). ``norm: null`` keeps the raw weights
``exp(-d^2 / (2 sigma^2))``, which have weight 1 on the diagonal; the
default ``norm: l1`` would give row-normalised weights whose diagonal is
not 1 (use ``normalisation: row`` with those).

.. code:: yaml

   nodes:
     data:
       node_builder:
         _target_: anemoi.graphs.nodes.ReducedGaussianGridNodes
         grid: n320 # N320 reduced Gaussian grid, 542080 points

   edges:
     - source_name: data
       target_name: data
       edge_builders:
         - _target_: anemoi.graphs.edges.CutOffEdges
           cutoff_distance_km: 250
           max_num_neighbours: 512 # must exceed the largest neighbourhood (317 at 250 km)
       attributes:
         gauss_weight:
           _target_: anemoi.graphs.edges.attributes.GaussianDistanceWeights
           sigma: 0.015696 # 100 km / 6371 km
           norm: null

With ``edges_name: [data, to, data]`` and ``edge_weight_attribute:
gauss_weight`` the training graph built from this recipe is used
directly. Alternatively export the matrix to a file with
:ref:`export_to_sparse <anemoi-graphs:usage-create_sparse_matrices>` and
use ``matrix_path``:

.. code:: bash

   anemoi-graphs export_to_sparse tc_smoothing.yaml smoothing_matrices/ \
       --edge-attribute-name gauss_weight --edges-name data data
   # writes smoothing_matrices/gauss_weight-data_to_data.npz

The ``max_num_neighbours`` default (64) would drop neighbours (randomly
with pyg-lib, possibly including the point itself), so always set it
above the largest neighbourhood. Self-loops are included by
``CutOffEdges`` (checked on a small grid: diagonal 1, symmetric matrix).

**Size on N320 (542080 points)**, counted with a KD-tree on the n320
grid. The matrix is held with ``float32`` values and ``int32`` indices,
replicated on every rank and moved to the GPU on first use. With
``edges_name`` the edge set also stays in the training graph (about 112 M
edges at 250 km, i.e. roughly 2 GB of int64 indices and float32 weights)
on top of the CSR copy held by the smoother; with ``matrix_path`` only
the matrix is held:

-  200 km (weight 0.135 at the cut-off): 136 neighbours per point on
   average (225 max), 74 M non-zeros, 0.6 GB.
-  250 km (weight 0.044 at the cut-off): 208 on average (317 max), 112 M
   non-zeros, 0.9 GB.
-  300 km (weight 0.011 at the cut-off): 300 on average (441 max), 163 M
   non-zeros, 1.3 GB.

Exporting needs several GB of CPU memory at these sizes (the COO indices
are int64 during export).

****************
 Loss Functions
****************

Anemoi Training supports various loss functions for different training
tasks and easily allows for custom loss functions to be added.

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.mse.MSELoss
            # class kwargs

The choice of loss function depends on the model task and the desired
properties of the forecast and is configured for each dataset separately.

For ensemble training, use :class:`anemoi.training.losses.CRPS`. See
:ref:`ensemble-crps-training` for the complete setup and :ref:`Losses`
for the available loss options.

.. _loss-function-scaling:

***********************
 Loss function scaling
***********************

It is possible to change the weighting given to each of the variables in
the loss function by changing the default `pressure_level` and
`general_variable` scalers. They are by default applied to the fields
before applying the training loss function and defined in the
configuration `training.scalers`.

While in the `general_variable` scaler each variable is given a
weighting, the `pressure_level` scaler is applied to the pressure levels
variables with respect to the pressure level. For almost all
applications, upper atmosphere pressure levels should be given lower
weighting than the lower atmosphere pressure levels (i.e. pressure
levels nearer to the surface). By default anemoi-training uses a ReLU
Pressure Level scaler with a minimum weighting of 0.2 (i.e. no pressure
level has a weighting less than 0.2), defined in class
`anemoi.training.losses.scalers.ReluVariableLevelScaler`.

.. code:: yaml

   datasets:
      your_dataset_name:
         general_variable:
            _target_: anemoi.training.losses.scalers.GeneralVariableLossScaler
            weights:
               default: 1
               t: 6
               z: 12
               10u: 0.1
               10v: 0.1
               2d: 0.5
               tp: 0.025
               cp: 0.0025

.. code:: yaml

   datasets:
      your_dataset_name:
         pressure_level:
            # Variable level scaler to be used
            _target_: anemoi.training.losses.scalers.ReluVariableLevelScaler
            group: pl
            y_intercept: 0.2
            slope: 0.001

The loss is also scaled by assigning a weight to each node on the output
grid. These weights are calculated during graph-creation and stored as
an attribute in the graph object. Node weighting is applied via the
``node_weights`` scaler defined under
``config.training.scalers.datasets.<dataset_name>.node_weights``; set
``nodes_attribute_name`` to the graph attribute to use as weights, and
reference the scaler from a loss by including ``node_weights`` in its
``scalers:`` list. By default anemoi-training uses area weighting
(``nodes_attribute_name: area_weight``), where each node is weighted
according to the size of the geographical area it represents.

It is also possible to rescale the weight of a subset of nodes after
they are loaded from the graph using the class
`anemoi.training.losses.scalers.ReweightedGraphNodeAttributeScaler`.


***************
 Learning rate
***************

Anemoi training uses the ``CosineLRScheduler`` from ``timm`` as its
default learning rate scheduler. Docs for this scheduler can be found here
https://github.com/huggingface/pytorch-image-models/blob/main/timm/scheduler/cosine_lr.py
The user can configure the maximum learning rate by setting
``config.training.optimization.lr``. Note that this learning rate is
the local (per-GPU) rate; it is scaled by the number of GPUs at
runtime with:

.. code:: yaml

   global_learning_rate = config.training.optimization.lr * num_gpus_per_node * num_nodes / gpus_per_model

The user can also control the rate at which the learning rate decreases
by setting the total number of scheduler steps -
``config.training.optimization.lr_scheduler.t_initial`` and the minimum
learning rate reached -
``config.training.optimization.lr_scheduler.lr_min``. Note that the
minimum learning rate is not scaled by the number of GPUs. The user can
also control the warmup period by setting
``config.training.optimization.lr_scheduler.warmup_t``. If the warmup
period is set to 0, the learning rate will start at the maximum
learning rate. The default (see
``config/training/optimization/lr_scheduler/cosine_scheduler.yaml``)
uses a warmup period of 1000 steps.

.. _restart target:

**************************
 Restarting a training run
**************************

It may be necessary at certain points to restart the model training,
i.e. because the training has exceeded the time limit on an HPC system
or because the user wants to fine-tune the model from a specific point
in the training.

This is done by setting ``training.checkpoint.source`` to a ``RunIdSource``
with the *run_id* of the run to restart. ``RunIdSource`` resolves that id to
``<system.output.checkpoints.root>/<run_id>/last.ckpt`` on the filesystem —
it reads the run's checkpoint directory directly and does not fetch anything
from MLflow. ``fork`` defaults to ``false`` (resume), so it can be omitted; a
resume keeps the new checkpoints in the same folder as the old ones:

.. code:: yaml

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.run.RunIdSource
         run_id: <run_id>
         # fork: false   # optional; false is the default (resume), set true to fork

With no ``loading`` block the run *resumes*: PyTorch Lightning loads the
checkpoint — weights, optimizer and training progress — at ``trainer.fit()``.
Add ``training/checkpoint/loading=weights_only`` (or another strategy) to start
fresh training state from those weights instead.

With ``fork: true`` the old run is unaffected and the new checkpoints go to a
new folder with a fresh run_id — useful for starting multiple new runs from a
single old run. The same can be selected on the command line with the Hydra
group ``training/checkpoint/source=run +training.checkpoint.source.run_id=<run_id>``.

To restart from a specific checkpoint *file* instead of a run's ``last.ckpt`` —
e.g. a checkpoint from a different run, or one used for transfer learning — use
a ``LocalSource`` with an explicit ``path``:

.. code:: yaml

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/checkpoint.ckpt

A run that restarts from a checkpoint with its full training state, that is
without ``training.checkpoint.loading`` or with ``WarmStartLoader``, continues
where the checkpoint was saved, also in the middle of an epoch. It trains on the
same batches and draws the same random numbers as a run that was never
interrupted; `Resuming a run`_ lists the conditions.

**************************************
 Training checkpoint hyperparameters
**************************************

A training checkpoint stores the arguments used to build the training
module (the Lightning *hyperparameters*), so that it can be restored
without re-creating them: the config, the data indices, the data types
of the datasets, the metadata, the dataset statistics and the supporting
arrays. The graph is not among them: the model builds it from the
training config when it is created, either from the nodes and edges in
``config.graph`` or, if the graph config defines no nodes, by loading the
pre-built graph in ``config.system.input.graph``.

``config.diagnostics.checkpoint.exclude_hyperparameters`` lists
hyperparameters to leave out of the training checkpoints. The default is
an empty list, which stores everything, and at present no hyperparameter
can be excluded: all of them are needed to resume training or to convert
the checkpoint.

Converting a training checkpoint into an inference checkpoint with
``anemoi-training checkpoint inference`` rebuilds the model from the
stored hyperparameters, and so builds the graph from the stored config.
If the datasets the graph is built from are not available, a pre-built
graph can be supplied with the ``--graph`` argument instead. The model
then loads that graph (only for gridded datasets):

.. code:: bash

   anemoi-training checkpoint inference \
       --input last.ckpt \
       --output inference-last.ckpt \
       --graph graph.pt

*********
 Rollout
*********

Rollout training is when the model is iterated within the training
process, producing forecasts for many future time steps from its own
predictions. The loss is calculated on every step in the rollout period
and averaged, and gradients flow through the whole forecast chain when
backward is called.

For example, with ``rollout=3`` and a 6-hour model timestep, the model
autoregressively predicts t+6 h, then uses that prediction as input to
predict t+12 h, and again to predict t+18 h. The loss is averaged across
all three steps: ``(loss(t+6h) + loss(t+12h) + loss(t+18h)) / 3``.
Training with rollout has been shown to improve stability in long
autoregressive inference runs, because the training objective more closely
resembles the multi-step forecasting use case.

In most cases, in the first stage of training, the model is trained for
many epochs to predict only one step (i.e. ``rollout.maximum = 1``). Once this
is completed, there is a second stage of training, which uses *rollout*
to fine-tune the model error at longer leadtimes. The model begins with
a rollout loss defined by ``rollout.start``, usually 1, and then every n
epochs (defined by ``rollout.epoch_increment``) the rollout value increases
up until ``rollout.maximum``.

.. code:: yaml

   rollout:
      start: 1
      # increase rollout every n epochs
      epoch_increment: 1
      # maximum rollout to use
      maximum: 12

This two stage approach requires the model training to be restarted
after stage one, see :ref:`restart target` below. The user should
configure ``training.checkpoint.source`` as a ``RunIdSource`` with the
``run_id`` of the first stage of training (and ``fork: false`` to resume it).

Note, for many purposes, it may make sense for the rollout stage (stage
two) to be performed at the minimum learning rate throughout and for the
number of batches to be reduced (using
``config.dataloader.limit_batches.training``) to prevent overfitting to
specific timesteps.

Restarting rollout training
===========================

Every Forecaster checkpoint stores the task rollout state: the current
``rollout.step`` and the last epoch that triggered an increment. This also
applies when the rollout step is 1 or the rollout is fixed. The dataloader epoch
is also stored.

A run restarted from a checkpoint, saved at the end of an epoch or within one,
continues with the rollout and data order of the uninterrupted run, provided
that you:

1. Keep ``rollout.start``, ``epoch_increment``, and ``maximum``
   **unchanged** in your configuration.
2. Leave ``training.seed`` at ``null`` or at the original seed, and reuse the
   dataloader configuration and distributed configuration.
3. Configure ``training.checkpoint.source`` as a ``RunIdSource`` with the
   ``run_id`` of the interrupted job (and ``fork: false`` to resume it).

The rollout and the dataloader epoch advance only after an epoch has trained on
all of its batches. A checkpoint saved within an epoch, for example when training
stops at ``training.max_steps`` or a time limit, therefore resumes with the
rollout and data order of that epoch.

By default, Anemoi saves each epoch checkpoint after validation. At that point,
the rollout and dataloader epoch have not yet advanced. When training resumes,
Lightning first runs the ``on_train_epoch_end`` hook. This advances both values
before new workers start.

Anemoi can also save a final checkpoint when training ends, after this hook has
run. That checkpoint stores the advanced dataloader epoch and records which
epoch last increased the rollout. Lightning may run the hook again on resume.
The saved record prevents the rollout from increasing twice.

.. note::

   Fully resuming a training run restores the optimiser and scheduler state,
   current rollout step, and dataloader epoch from the checkpoint. The saved
   ``rollout.step`` overrides ``rollout.start`` from the current configuration.
   Resetting the rollout step while restoring optimiser and scheduler state is
   not currently supported. To start from ``rollout.start`` in the current
   configuration, load the checkpoint with the ``WeightsOnlyLoader`` instead
   (``training/checkpoint/loading=weights_only``); this restores the model
   weights but initialises new optimiser and scheduler state from the current
   configuration. The legacy ``training.load_weights_only`` key is rejected
   at config validation.

*******************
 Transfer Learning
*******************

Transfer learning allows the model to reuse knowledge from a previously
trained checkpoint. This is particularly useful when the new task is
related to the old one, enabling faster convergence and often improving
model performance.

To configure transfer learning through the config, use the
``training.checkpoint`` pipeline. Select the ``transfer_learning`` loading
strategy via its Hydra group:

.. code:: bash

   anemoi-training train training/checkpoint/loading=transfer_learning

or configure it inline under ``training.checkpoint.loading``:

.. code:: yaml

   training:
      checkpoint:
        # the checkpoint to transfer-learn from (a run, or a LocalSource path)
        source:
          _target_: anemoi.training.checkpoint.sources.run.RunIdSource
          run_id: <run_id>
          fork: true
        loading:
          _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
          skip_mismatched: true

The ``TransferLearningLoader`` filters key and shape mismatches so that only
compatible weights are loaded and mismatched layers are handled
appropriately. Set ``skip_mismatched: false`` to raise
``CheckpointIncompatibleError`` instead of skipping mismatched weights.

.. note::

   The legacy keys ``training.transfer_learning`` and
   ``training.load_weights_only`` have been **removed**. They are rejected at
   config validation with an error naming the replacement: set
   ``training.checkpoint.source`` to the run or file to load and
   ``training.checkpoint.loading`` to a ``WeightsOnlyLoader`` (or a
   ``TransferLearningLoader`` with ``skip_mismatched: true``), as shown above.
   The removed run-lineage keys ``training.run_id`` / ``training.fork_run_id``
   are likewise expressed as a ``RunIdSource`` under ``training.checkpoint.source``.

For example, transfer learning might be used to adapt a weather
forecasting model trained on one geographic region to another region
with similar characteristics.

.. _variable-compatibility-checks:

*******************************
 Variable Compatibility Checks
*******************************

When loading a checkpoint (for transfer learning, fine-tuning, or
resuming a run), Anemoi checks that the variable metadata in the
checkpoint matches the current dataset — for example that units have
not changed. The same check is applied at training start between any
predicted variable and its paired target variable in the loss function.

Both checks respect a ``check_variables_compatibility`` configuration
block. Each field can be set to ``true`` to suppress the check for all
variables, or to a list of variable names to suppress it only for those
variables.

**Checkpoint vs. current dataset** (resuming / fine-tuning)

Configure this at ``training.check_variables_compatibility``:

.. code:: yaml

   training:
      check_variables_compatibility:
        ignore_units: false           # true, or [var1, var2, ...]
        ignore_period: false          # true, or [var1, var2, ...]
        ignore_time_processing: false # true, or [var1, var2, ...]
        ignore_type_of_level: false   # true, or [var1, var2, ...]

**Predicted vs. target variables in the loss** (e.g. ``tp`` → ``imerg``)

This check runs on every training run, not only when resuming from a
checkpoint. Configure it directly on the loss entry that defines the
pairing:

.. code:: yaml

   training:
      training_loss:
        datasets:
          data:
            _target_: anemoi.training.losses.MAELoss
            scalers: [node_weights]
            predicted_variables: [tp]
            target_variables: [imerg]
            check_variables_compatibility:
              ignore_units: false   # true, or [tp]
              ignore_period: false  # true, or [tp]


****************
 Model Freezing
****************

Model freezing is a technique where specific parts (submodules) of a
model are excluded from training. This is useful when certain parts of
the model have been sufficiently trained or should remain unchanged for
the current task.

To freeze submodules through the config, use the ``training.checkpoint``
pipeline, which applies freezing as a modifier stage after the model weights
have been loaded. Select the ``freezing`` modifier group via Hydra:

.. code:: bash

   anemoi-training train training/checkpoint/modifiers=freezing

or configure it inline as a list under ``training.checkpoint.modifiers``,
listing the dot-paths of the submodules to freeze.

For example, if you have a pre-trained model on a 'global' dataset and
want to train a new decoder with the previous model's parameters frozen,
you would specify the following configuration to freeze the trainable
parameters of the processor, as well as those of the 'global' encoder and
decoder.

.. code:: yaml

   training:
      checkpoint:
        # the checkpoint to start from (a run, or a LocalSource path)
        source:
          _target_: anemoi.training.checkpoint.sources.run.RunIdSource
          run_id: <run_id>
          fork: true
        loading:
          _target_: anemoi.training.checkpoint.loading.strategies.WeightsOnlyLoader
        modifiers:
          - _target_: anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage
            submodules_to_freeze:
               - model.model.encoder.global
               - model.model.processor
               - model.model.decoder.global
            strict: false

.. important::

   The ``model.model.`` prefix is required to reach these modules. Paths are
   resolved with ``torch.nn.Module.get_submodule`` from the LightningModule the
   pipeline passes around, and ``model.model`` is the graph model that owns
   ``encoder`` / ``processor`` / ``decoder``, two attribute hops below it.
   Without the prefix nothing resolves.

   ``encoder`` and ``decoder`` are ``ModuleDict`` s keyed by the **names you
   give them** under ``model.encoders`` and ``model.decoders`` in the model
   config, so ``model.model.encoder.global`` above assumes an encoder named
   ``global``. The shipped ``graphtransformer.yaml`` names its single encoder
   and decoder ``"0"``, giving ``model.model.encoder.0`` and
   ``model.model.decoder.0``; the multi-dataset presets
   use ``global`` and ``regional``. Use the keys of your own model config.

.. note::

   The legacy key ``training.submodules_to_freeze`` has been **removed**. It is
   rejected at config validation with an error naming the replacement: set
   ``training.checkpoint.modifiers`` to a list with a ``FreezingModifierStage``,
   as shown above.

Freezing can be particularly beneficial in scenarios such as fine-tuning
when only specific components (e.g., the encoder, the decoder) need to
adapt to a new task while keeping others (e.g., the processor) fixed.

****************************
 Precision and BLAS Backend
****************************

Anemoi supports Lightning's native mixed precision training as well as the option to select a preferred BLAS backend
to be used by PyTorch. For example:

.. code:: yaml

   training:
      precision: bf16-mixed
      preferred_blas_backend: "cublas"
      float32_matmul_precision: high

Note that all entries are optional and can be left unspecified. The default precision is ``f16-mixed`` while the BLAS backend will fall back to the
default selection of PyTorch.

``float32_matmul_precision`` is passed to ``torch.set_float32_matmul_precision`` and applies to the matrix products
that run in float32, for example in losses that switch autocast off. It is one of ``highest``, ``high``, the
default, or ``medium``. With ``high``, the products use TF32 where the GPU supports it, which is faster but less
exact, and ``highest`` keeps them in full float32.

******************
 Weight Averaging
******************

Weight averaging is a technique to improve model generalization by
averaging model weights during training. Anemoi Training provides its own
weight-averaging callbacks that wrap PyTorch Lightning's
``WeightAveraging`` infrastructure with pair parameters and buffers
*by name* rather than positionally.

Using the stock ``pytorch_lightning.callbacks.*WeightAveraging`` classes
directly will crash or silently mis-pair tensors when used with:

-  **Imputers** (e.g. ``ConstantImputer``), which register scratch
   buffers whose shapes change on the first forward pass.
-  **Custom updating loss scalers**, which can re-register scaler buffers
   via ``ScaleTensor.update_scaler`` —
   shuffling the buffer order in the live model relative to the averaged
   model's snapshot.

A warning will be logged if the stock PyTorch Lightning weight-averaging
callbacks are used, recommending the anemoi variants instead.

The supported methods are:

-  **Exponential Moving Average (EMA)**: Maintains an exponential moving
      average of model weights, which can lead to smoother convergence
      and better generalization.

      .. code:: yaml

         weight_averaging:
            _target_: anemoi.training.diagnostics.callbacks.weight_averaging.EMAWeightAveraging
            decay: 0.999
            update_every_n_steps: 1
            update_starting_at_step: null
            update_starting_at_epoch: null


-  **Stochastic Weight Averaging (SWA)**: Averages weights from multiple
      points along the training trajectory, typically resulting in wider
      optima and improved generalization.

      .. code:: yaml

         weight_averaging:
            _target_: anemoi.training.diagnostics.callbacks.weight_averaging.SWAWeightAveraging
            update_every_n_steps: 1
            update_starting_at_step: null
            update_starting_at_epoch: null


By default, weight averaging is disabled. To explicitly disable it or to
override a parent configuration, set ``weight_averaging`` to null.

.. note::

   Weight averaging is only supported in PyTorch Lightning 2.6 and later
   versions.
