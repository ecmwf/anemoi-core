################
 Model Training
################

Anemoi provides a modular and extensible training framework for
forecasting, downscaling, autoencoding and ensemble learning. The
training setup is structured around three key components:

-  ``BaseTrainingModule``: The abstract base class of all training
   methods (PyTorch Lightning modules), encapsulating shared logic for
   training, evaluation, and distributed execution.

-  **Tasks**: Plain classes (not Lightning modules) that define the
   temporal structure of a sample: which time steps are inputs and
   targets, and how inputs advance during a rollout. See :doc:`tasks`.

-  ``AnemoiTrainer``: The training orchestrator responsible for building
   the components from the configuration and running the training and
   validation loops.

A training method is combined with a task through the configuration
(``training.method`` and ``task``). To add a new way of training, extend
``BaseTrainingModule``; to add a new temporal structure, add a task.

*******************
 BaseTrainingModule
*******************

All training methods subclass :class:`~anemoi.training.train.methods.base.BaseTrainingModule`,
which itself inherits from PyTorch Lightning's
:class:`~pytorch_lightning.LightningModule`. This base class defines the
standard interface for all models in Anemoi and implements the core
logic required for training, validation, and distributed inference.

Key responsibilities include:

-  Support for sharded and distributed training
-  Node-based weighting and custom loss scaling
-  Normalization and inverse-scaling of output variables
-  Validation metric computation with customizable subsets
-  Input/output masking to support variable or region-specific
   processing

``BaseTrainingModule`` is not intended to be instantiated directly.
Instead, use one of the concrete training methods or subclass it to
implement a new one by overriding the ``_step`` method.

**Core Parameters:**

-  ``config``: The validated run configuration
   (:class:`~anemoi.training.schemas.base_schema.BaseSchema`) defining
   model architecture and training settings.
-  ``task``: The :class:`~anemoi.training.tasks.base.BaseTask` instance
   that defines the inputs, targets and steps of a sample.
-  ``data_types``: The kind of data of each dataset (``"gridded"`` or
   ``"tabular"``). The model builds its graph from the config.
-  ``statistics`` / ``statistics_tendencies``: Mean and std dev for
   normalization of variables.
-  ``data_indices``: Index mappings between variable names and tensor
   positions.
-  ``metadata``: Provenance information stored in the checkpoint.
-  ``supporting_arrays``: Optional maps like topography or land-sea
   masks.

**Subclasses must implement:**

-  ``_step``: Defines how a batch is processed and losses are
   computed. It returns a
   :class:`~anemoi.training.train.step_output.TrainingStepOutput` (see
   :ref:`modules/train:Training step output` below).

Additional features include optional sharding of input batches across
devices (to reduce communication overhead), dynamic creation of scalers
from statistics.

.. automodule:: anemoi.training.train.methods.base
   :members:
   :no-undoc-members:
   :show-inheritance:

*********************
 Training Methods
*********************

The training method is the PyTorch Lightning module that implements the
forward pass, loss computation, and metric calculation for a given task.
All methods inherit from
:class:`~anemoi.training.train.methods.base.BaseTrainingModule`.

:class:`~anemoi.training.train.methods.single.SingleTraining`
   Deterministic single-member training. Compatible with all tasks:
   :class:`~anemoi.training.tasks.forecaster.Forecaster`,
   :class:`~anemoi.training.tasks.forecaster.OffsetForecaster`,
   :class:`~anemoi.training.tasks.temporal_downscaler.TemporalDownscaler`,
   :class:`~anemoi.training.tasks.spatial_downscaler.SpatialDownscaler`
   and :class:`~anemoi.training.tasks.timeless.Autoencoder`.

:class:`~anemoi.training.train.methods.ensemble.EnsembleTraining`
   Ensemble (multi-member) training. Generates multiple perturbed
   members per device and uses ``DDPEnsGroupStrategy`` for distributed
   execution.

:class:`~anemoi.training.train.methods.transport.TransportTraining`
   Configurable transport training for EDM diffusion and flow-matching
   objectives. Takes the objective from the model config and state or
   tendency targets from the model class. Transport training does not
   implement rollout: the task must use a single step
   (``task.rollout.start`` and ``task.rollout.maximum`` set to 1).

.. automodule:: anemoi.training.train.methods.single
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.training.train.methods.ensemble
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.training.train.methods.transport
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.training.train.methods.transport_base
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.training.train.methods.edm_diffusion
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.training.train.methods.flow_matching
   :members:
   :no-undoc-members:
   :show-inheritance:

**********************
 Training step output
**********************

The ``_step`` method of every training method returns a
:class:`~anemoi.training.train.step_output.TrainingStepOutput` with the
same fields for all methods and tasks:

-  ``loss``: a scalar tensor used for optimisation.
-  ``metrics``: a mapping of metric names to tensors.
-  ``predictions``: a list of per-step dictionaries keyed by dataset
   name.
-  ``plot_kwargs``: extra keyword arguments for the plotting callbacks.

For single-step tasks (for example the autoencoder), ``predictions`` is a
one-element list. For rollout-based tasks, the list contains one entry
per rollout step. This shared contract keeps plotting callbacks
independent of the task. Tasks themselves are described in
:doc:`tasks`.

.. automodule:: anemoi.training.train.step_output
   :members:
   :no-undoc-members:

*********************
 Training Controller
*********************

The training process is orchestrated by
:class:`~anemoi.training.train.train.AnemoiTrainer`, which wraps a
PyTorch Lightning Trainer and provides additional logic for:

-  Distributed training and inference
-  Dynamic loss scheduling and learning rate adjustment
-  Logging and profiling via ``profiler.py``
-  Dataset loading
-  Graph loading and creation

.. automodule:: anemoi.training.train.train
   :members:
   :no-undoc-members:
   :show-inheritance:
