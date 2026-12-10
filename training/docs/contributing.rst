####################
 General guidelines
####################

Thank you for your interest in Anemoi Training! Please follow the
:ref:`general Anemoi contributing guidelines
<anemoi-docs:contributing>`.

These include general guidelines for contributions to Anemoi,
instructions on setting up a development environment, and guidelines on
collaboration on GitHub, writing documentation, testing, and code style.

The following sections provide additional information for contributing
to Anemoi Training.

*******************
 Weekly PR Bulletin
*******************

A weekly bulletin summarising PR activity across ``anemoi-training``,
``anemoi-models``, and ``anemoi-graphs`` -- including any breaking or
config-schema changes -- is automatically posted to `issue #1262
<https://github.com/ecmwf/anemoi-core/issues/1262>`_. You can receive
notifications for this issue by clicking the "Subscribe" button on GitHub.

##########################
 Configuration guidelines
##########################

Anemoi Training uses Hydra and Pydantic for configuration management,
allowing for flexible and modular configuration of the training pipeline
while providing robustness through validation. This guide explains how to
use Hydra and Pydantic effectively in the project.

***************************************
 Pydantic and Configuration Validation
***************************************

Pydantic is a package designed for data validation and settings
management. It provides a simple way to define schemas which can be used
to validate configuration files. For example, the following schema can
be used to validate a training configuration:

.. code:: python

   from typing import Literal

   from pydantic import BaseModel, Field, PositiveFloat

   class TrainingSchema(BaseModel):
       model: Literal["AlexNet", "ResNet", "VGG"] = Field(default="AlexNet")
       """Model architecture to use for training."""
       learning_rate: PositiveFloat = Field(default=0.01)
       """Learning rate."""
       loss: str = Field(default="mse")
       """Loss function."""

To allow more complex configurations, Pydantic also supports nested
schemas. For example, the following schema can be used to validate a
configuration with a configurable model:

.. code:: python

   from enum import StrEnum

   from pydantic import BaseModel, Field, PositiveFloat, PositiveInt

   class ActivationFunctions(StrEnum):
       relu = "relu"
       sigmoid = "sigmoid"
       tanh = "tanh"

   class ModelSchema(BaseModel):
       num_layers: PositiveInt = Field(default=3)
       """Number of layers in the model."""
       activation: ActivationFunctions = Field(default="relu")
       """Activation function to use."""

   class TrainingSchema(BaseModel):
       model: ModelSchema
       """Model configuration."""
       learning_rate: PositiveFloat = Field(default=0.01)
       """Learning rate."""
       loss: str = Field(default="mse")
       """Loss function."""

If your new feature requires a new configuration parameter, you should
add it to the appropriate schemas and update the configuration files
accordingly.

**************
 Hydra Basics
**************

Hydra is a framework for elegantly configuring complex applications. It
allows for:

#. Hierarchical configuration
#. Configuration composition
#. Dynamic object instantiation

*********************************
 Object Instantiation with Hydra
*********************************

Hydra provides powerful tools for instantiating objects directly from
configuration files:

-  ``hydra.utils.instantiate()``: Creates object instances
-  ``hydra.utils.call()``: Calls functions with configured parameters

Example: Instantiating an Optimizer
===================================

Consider the following Python class:

.. code:: python

   class Optimizer:
       def __init__(self, algorithm: str, learning_rate: float) -> None:
           self.opt_algorithm = algorithm
           self.lr = learning_rate

Configuration in YAML:

.. code:: yaml

   optimizer:
     _target_: my_code.Optimizer
     algorithm: SGD
     learning_rate: 0.01

Pydantic schema:

.. code:: python

   from pydantic import BaseModel, Field

   class OptimizerSchema(BaseModel):
       target_: str = Field(alias="_target_")
       algorithm: str
       learning_rate: float

Pydantic does not allow field names with a leading underscore, so the
``_target_`` key is stored in a ``target_`` field with the ``_target_``
alias.

Instantiating in code:

.. code:: python

   from hydra.utils import instantiate

   # by_alias=True writes the field back as ``_target_``, which Hydra needs
   optimizer = instantiate(config.optimizer.model_dump(by_alias=True))

********************************************
 Configurable Components in Anemoi Training
********************************************

Anemoi Training uses Hydra's instantiation feature for most of its
components, including:

#. Tasks and training methods
#. Model architectures and graph definitions
#. Loss functions and loss scalers
#. Optimizers and learning rate schedulers
#. Callbacks and loggers
#. The dataloader loading policy

Example: Configuring a Pressure Level Scaler
============================================

Loss scalers are defined per dataset under ``training.scalers``. For
example, the default ``training/scalers/global.yaml`` scales the loss of
pressure-level variables with a ReLU of the pressure level:

.. code:: yaml

   training:
     scalers:
       datasets:
         data:
           pressure_level:
             _target_: anemoi.training.losses.scalers.ReluVariableLevelScaler
             group: pl
             y_intercept: 0.2
             slope: 0.001

****************************************
 Best Practices for Hydra Configuration
****************************************

#. Use configuration groups for logically related settings.
#. Leverage Hydra's composition feature to combine configurations.
#. Use interpolation to reduce redundancy in configurations.
#. Provide default values for all configurable parameters.
#. Use type hints in your classes to ensure correct instantiation.

*************************
 Advanced Hydra Features
*************************

1. Config Groups
================

Organize related configurations into groups for easier management and
overriding.

2. Multi-run
============

Hydra supports running multiple configurations in a single execution:

.. code:: bash

   anemoi-training train --multirun training.optimization.lr=0.0001,0.001

3. Sweeps
=========

Define parameter sweeps for hyperparameter tuning, a powerful feature,
but usually only required when the model development is relatively
mature:

.. code:: yaml

   # config.yaml
   defaults:
     - override hydra/sweeper: optuna

   hydra:
     sweeper:
       sampler:
         _target_: optuna.samplers.TPESampler
       direction: minimize
       n_trials: 20
       params:
         training.optimization.lr: range(0.0001, 0.1, log=true)

This requires the ``hydra-optuna-sweeper`` plugin, which is not a
dependency of anemoi-training. Run the sweep:

.. code:: bash

   anemoi-training train --multirun

By leveraging these Hydra features, you can create flexible,
maintainable, and powerful configurations for Anemoi Training.

#################################
 Integration tests and use cases
#################################

Integration tests in anemoi-training include both general integration
tests and those for specific use cases.

For more information on testing, please refer to the :ref:`general
Anemoi testing guidelines <anemoi-docs:testing-guidelines>`.

***************
 Running tests
***************

The integration tests of anemoi-training are split into three
subfolders of `training/tests/integration/`, one per job of the
``nightly-integration-tests-hpc-gpu`` workflow. Each subfolder contains
its own tests, fixtures (``conftest.py``) and configuration files
(``config/``). Fixtures shared by all three live in
`training/tests/integration/conftest.py`.

-  `training_workflows/`: training cycles and config validation for the
   different model types and use cases (smoke tests), including the
   AICON use case in `training_workflows/aicon/`.
-  `accuracy/`: the accuracy test, see :ref:`accuracy-testing` below.
-  `benchmark/`: performance benchmarks, see the benchmarking section of
   the user guide.

To run integration tests in anemoi-training, ensure that you have GPU
available, then from the top-level directory of anemoi-core run, e.g.:

.. code:: bash

   pytest training/tests/integration/training_workflows --slow

The accuracy test additionally requires ``--mlflow
--mlflow-server=<url>`` and the benchmarks require ``--multigpu``.

*********************************************
 Configuration handling in integration tests
*********************************************

Configuration management is essential to ensure that integration tests
remain reliable and maintainable. Our approach includes:

#. Using Configuration Templates: Always start with a configuration
   template from the repository to minimize redundancy and ensure
   consistency. We expect the templates to be consistent with the code
   base and have integration tests that check for this consistency.

#. Test-specific Modifications: Apply only the necessary
   use-case-specific (e.g. dataset) and testing-specific (e.g.
   batch_size) modifications to the template. Use a config modification
   yaml, or hydra overrides for parametrization of a small number of
   config values.

#. Reducing Compute Load: Where possible, reduce the number of batches,
   epochs, and batch sizes.

#. Downloading Test Data Early: To reduce test time, download the
   required dataset at the beginning of the test. Use the utilities
   provided in anemoi-utils to fetch the data, and update the relevant
   configuration entries accordingly.

#. Debugging and Failures: When integration tests fail, check the config
   files in `training/src/anemoi/training/config` for inconsistencies
   with the code and update the config files if necessary. Also check if
   test-time modifications have introduced unintended changes.

***********************************
 Example of configuration handling
***********************************

For an example, see
`training/tests/integration/training_workflows/test_training_cycle.py`.
The test uses a configuration based on the template
`training/src/anemoi/training/config/config.yaml`, i.e. the basic global
model. It applies testing-specific modifications to reduce batch_size
etc. as detailed in
`training/tests/integration/training_workflows/config/testing_modifications.yaml`.
It furthermore applies use-case-specific modifications as detailed in
`training/tests/integration/training_workflows/config/test_global.yaml`
to provide the location of our testing dataset compatible with the
global model.

Note that we also parametrize the fixture `global_config` to override
the default model configuration in order to test different model
architectures.

************************
 Adding a use case test
************************

To add a new use case, follow these steps:

#. Configuration Handling: To ensure maintainability, we recommend
   following the configuration handling guidelines detailed above, in so
   far as this makes sense for your use case.

#. Best practices: Follow best practices, such as reducing compute load
   and managing configurations via configuration files.

#. Prepare the Data: Ensure the required dataset is uploaded to the EWC
   S3 before adding the test. Please get in touch about access.

#. Subfolder Organization: Place your test and config files in a new
   subfolder within `training/tests/integration/training_workflows/` for
   clarity and ease of maintenance.

#. Handling Test Failures: Complex use cases will likely require more
   test-time modifications. Check if these have overwritten expected
   configurations or are out-of-date with configuration changes in the
   templates.

.. _accuracy-testing:

******************
 Accuracy testing
******************

The accuracy test (`training/tests/integration/accuracy/test_accuracy.py`) trains a
small global model for a fixed number of steps and compares its training
loss curve against a reference run stored in MLflow. It runs nightly as
part of the integration test matrix. Its configuration lives in
`training/tests/integration/accuracy/config/test_global.yaml`.

When the test fails the loss curve no longer matches the reference. There
are two cases:

#. Unintended regression: a code or config change altered the loss curve by
   accident. Investigate and fix the change (see the config-consistency
   checks above).

#. Genuine algorithm improvement: the loss curve changed for a legitimate
   reason. Take the run ID logged by the test (``Run ID from trainer: ...``)
   as the candidate reference. Check it first by dispatching the
   ``nightly-integration-tests-hpc-gpu`` workflow with ``tests`` set to
   ``test_accuracy`` and ``accuracy_reference_id`` set to the candidate run
   ID (locally: ``pytest --accuracy-reference-id=<run ID> ...``). If it
   passes, promote it by copying the run ID into the ``reference_id``
   constant in `test_accuracy.py`. Update the changelog
   ``training/tests/integration/CHANGELOG.md`` with a short note
   explaining the rationale behind your change.

In addition to the MLflow-based comparison, the accuracy test pushes a scalar
summary of each run (currently the final training loss, under the metric name
``accuracyFinalLoss``) to the anemoi integration-test data server -- the same
server used by the performance benchmarks in ``benchmark/test_benchmark.py``. The push
happens only when the test is run from the ``main`` branch and is guarded by
``track_accuracy_final_loss`` (a ``track_accuracy_result`` helper) in
``src/anemoi/training/diagnostics/benchmark_server.py``.

Accuracy results are written under a separate ``accuracy`` tree on the
server, so they do not mix with the performance benchmarks. The remote
location is resolved by ``get_benchmark_store(kind)`` which reads
``~/.config/anemoi/anemoi-benchmark.yaml``:

.. code:: yaml

   user: ...
   hostname: ...
   path: /home/data/public/anemoi-integration-tests/training   # base directory

By default, results for a given kind land under ``<path>/<kind>/<test_case>/``
-- so the current global accuracy test writes to
``.../training/accuracy/global/`` while the performance benchmarks write to
``.../training/benchmarks/<test_case>/``. If you need to override the location
for a specific kind, add a ``paths`` mapping which takes precedence:

.. code:: yaml

   paths:
     benchmarks: /home/data/public/anemoi-integration-tests/training/benchmarks
     accuracy:   /home/data/public/anemoi-integration-tests/training/accuracy

Additional accuracy test cases (for example a limited-area variant) should
reuse the same helper and pass their own ``test_case`` string so their
results land in a sibling directory (e.g. ``.../training/accuracy/lam/``).
See the "Local Benchmarking" section of the benchmarking user guide for
more details on the config file layout.
