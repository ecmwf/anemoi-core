.. _tasks target:

#######
 Tasks
#######

A **task** defines the temporal I/O structure of a training sample: which
time steps are loaded as model inputs and which are used as prediction
targets. Tasks are defined in ``anemoi.training.tasks`` and are
configured under the ``task`` key. The task is independent of
the model architecture and the training method.

All tasks inherit from ``BaseTask``, which defines the interface that
the training loop relies on:

* ``get_inputs()`` / ``get_targets()`` — slice the loaded batch into
  model inputs and targets.
* ``steps()`` — an iterable of per-step keyword dicts consumed by the
  training loop (one dict = one forward pass).
* ``advance_input()`` — update model inputs between rollout steps
  (only relevant for multi-step tasks).


************
 Our tasks
************

The five built-in tasks are:

``Forecaster``
   Autoregressive rollout training. Inputs are ``multistep_input``
   consecutive frames ending at ``t=0``; outputs are
   ``multistep_output`` frames per rollout step. The rollout window
   grows progressively from ``rollout.start`` up to ``rollout.maximum``
   every ``rollout.epoch_increment`` epochs.

   .. code:: yaml

      task:
        _target_: anemoi.training.tasks.Forecaster
        multistep_input: 2
        multistep_output: 1
        timestep: "6H"
        rollout:
          start: 1
          epoch_increment: 1
          maximum: 12

``OffsetForecaster``
   An experimental generalization of ``Forecaster`` where inputs and
   outputs are specified directly as time offsets relative to the start
   of the forecast, allowing irregular time intervals. The latest input
   offset must be ``0H``. The offsets can also differ per dataset, see
   :ref:`multi-frequency-datasets`.

   .. code:: yaml

      task:
        _target_: anemoi.training.tasks.OffsetForecaster
        input_offsets: ["-6H", "0H"]
        output_offsets: ["1H", "2H", "3H", "4H", "5H", "6H"]
        rollout:
          start: 1
          epoch_increment: 1
          maximum: 12

``TemporalDownscaler``
   Generates a dense sequence of intermediate time steps between two
   coarse input frames. The output resolution must evenly divide the
   input resolution.

   .. code:: yaml

      task:
        _target_: anemoi.training.tasks.TemporalDownscaler
        input_timestep: "6H"
        output_timestep: "3H"
        output_left_boundary: true   # include t=0 in targets

``SpatialDownscaler``
   Predicts a dataset at the times of its inputs, for example a
   high-resolution dataset from a low-resolution one. Inputs and outputs
   share the ``offsets``; output step i is valid at the time of input
   step i.

   .. code:: yaml

      task:
        _target_: anemoi.training.tasks.SpatialDownscaler
        offsets: ["0H", "6H"]

``Autoencoder``
   Single-snapshot reconstruction: both input and output are at
   ``t=0``. No temporal structure required.

   .. code:: yaml

      task:
        _target_: anemoi.training.tasks.Autoencoder

For the full API reference, see :doc:`../modules/tasks`.

.. _multi-frequency-datasets:

**********************************
 Datasets at different frequencies
**********************************

``OffsetForecaster`` can give each dataset its own input and output
offsets, so datasets with different time steps train together without
being resampled. Each dataset is read at its own frequency, set in the
dataloader; its offsets must be multiples of that frequency.

.. code:: yaml

   dataloader:
     training:
       datasets:
         era6h:
           dataset_config: {dataset: ..., frequency: 6h}
         sl1h:
           dataset_config: {dataset: ..., frequency: 1h}

   task:
     _target_: anemoi.training.tasks.OffsetForecaster
     input_offsets:
       default: ["-6H", "0H"]       # optional: for the datasets not listed
       datasets:
         sl1h: ["-5H", "-4H", "-3H", "-2H", "-1H", "0H"]
     output_offsets:
       datasets:
         era6h: ["6H"]
         sl1h: ["1H", "2H", "3H", "4H", "5H", "6H"]
     rollout_shift: default         # the largest shift valid for every dataset: 6H here

The list form (``input_offsets: ["-6H", "0H"]``) still applies the same
offsets to every dataset. With a mapping, a dataset that is listed
nowhere takes the ``default`` lists; without a ``default``, it has no
offsets there. The task refuses offsets for a dataset the dataloader
does not read.

All offsets are measured from the same reference time t0, the forecast
initialisation time. Samples are drawn only at times when every dataset
has data, so a fine dataset is sampled at the coarse dataset's times.

Rules
=====

-  Some dataset has an input at ``0H``. A predicted dataset has no
   inputs after ``0H``, and its outputs come after all of its inputs.
-  ``rollout_shift`` is shared by all datasets. It must be valid for
   each of them. For a predicted dataset, every input must land on an
   input or an output of the same dataset after one shift, and the
   outputs of consecutive rollout steps must not overlap. An input-only
   dataset reads the inputs it lacks from the data, so they must all
   come after its current inputs.

Dataset roles
=============

**Predicted** (inputs and outputs)
   The model encodes the inputs and predicts the outputs, which are
   scored by the loss. During rollout the next inputs are taken from
   the predictions.

**Input-only, or forcing** (inputs, no outputs)
   Leave the dataset out of ``output_offsets`` (or give it ``[]``). It
   may have inputs after ``0H``, for example future forcing. During
   rollout its next inputs are read from the data: windows the dataset
   already holds are reused, the others are loaded. With rollout 1 no
   extra data is loaded. The model must not decode it (training stops
   with an error if a decoder lists it), and it gets no loss. For example,
   an ocean model forced by the atmosphere:

   .. code:: yaml

      task:
        _target_: anemoi.training.tasks.OffsetForecaster
        input_offsets:
          datasets:
            atmo: ["0H", "+6H", "+12H"]
            ocean: ["-12H", "0H"]
        output_offsets:
          datasets:
            ocean: ["+12H"]

   The shift is 12 h. After a step, ``atmo`` needs ``[12H, 18H, 24H]``:
   ``12H`` is reused and ``18H`` and ``24H`` are read from the data.

**Target-only** (outputs used only in the loss)
   Every dataset the model decodes needs at least one input step, even
   if the model never reads it. Give the dataset one input step and no
   encoder:

   -  Put the input step at ``max(outputs) - rollout_shift``, which must
      not be after ``0H``. This keeps the shift valid. For hourly
      precipitation at ``["1H", ..., "6H"]`` with a 6 h shift, use
      ``["0H"]``.
   -  Leave the dataset out of every encoder's ``source_datasets``.
   -  Give its decoder target node features that do not read the input,
      such as ``coordinates``, ``target_forcings`` or
      ``trainable_parameters``. ``encoded_data`` is refused for a
      dataset without an encoder. ``forcings`` and ``prognostics`` would
      read the input step, so it would not be unused any more.
   -  Do not configure a residual connection for it: there is no
      encoded input to take the skip from, so it would not be applied
      (training logs a warning).

   The input step is loaded and carried through the rollout. The
   inference metadata lists it as an input.

   .. code:: yaml

      task:
        input_offsets:
          datasets:
            era6h: ["-6H", "0H"]
            precip1h: ["0H"]           # unused by the model
        output_offsets:
          datasets:
            era6h: ["6H"]
            precip1h: ["1H", "2H", "3H", "4H", "5H", "6H"]
      model:                           # excerpt
        encoders:
          global:
            source_datasets: ["era6h"]
        decoders:
          global:
            target_datasets: ["era6h"]
          precip:
            target_datasets: ["precip1h"]
            target_node_features: ["coordinates", "target_forcings"]

Observations (tabular datasets)
===============================

Tabular datasets take the same offsets. The dataloader's ``frequency``
and ``window`` (for example ``1h`` and ``(-1h,0]``) set what one step
holds: offset ``o`` reads the window ending at ``t0 + o``, and each
observation keeps its time measured from t0. Windows may be longer than
the frequency, so an input window may overlap an output window, for
example ``window: (-6h,+3h]`` with input ``0H`` and output ``6H``. This
is allowed, and logged at INFO with the size of the overlap.

************************
 Writing a custom task
************************

This section walks through adding a new task to Anemoi Training, using
a **backward forecaster** as a concrete example. A backward forecaster
predicts the *previous* time step given one or two consecutive input weather states.
This can be useful for predictability studies where one wants to
understand how well a model can reconstruct the past from a given state.

The temporal layout is:

* **Inputs:** :math:`t = 0` and :math:`t = +\Delta t` (two consecutive states).
* **Output:** :math:`t = -\Delta t` (the step immediately before the input states).


**Step 1** — Implement the task class
=====================================

Create a new file
``src/anemoi/training/tasks/backward_forecaster.py``:

.. code:: python

   # (C) Copyright 2026- Anemoi contributors.
   #
   # This software is licensed under the terms of the Apache Licence Version 2.0
   # which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

   from datetime import timedelta

   from anemoi.training.tasks.base import BaseSingleStepTask
   from anemoi.utils.dates import frequency_to_timedelta


   class BackwardForecaster(BaseSingleStepTask):
       """Backward forecasting task.

       Predicts the previous time step from two consecutive input frames.
       Useful for predictability studies.

       Temporal layout (example with timestep = 6 H):

       * Inputs:  t = 0, t = +6 H
       * Output:  t = −6 H
       """

       name: str = "backward-forecaster"

       def __init__(self, timestep: str, **kwargs) -> None:
           self.timestep = frequency_to_timedelta(timestep)

           input_offsets = [timedelta(0), self.timestep]
           output_offsets = [-self.timestep]

           super().__init__(input_offsets=input_offsets, output_offsets=output_offsets)


Key points:

* The class extends ``BaseSingleStepTask``, so ``steps()`` returns a
  single empty dict and ``advance_input()`` is a no-op. These methods should
  be overridden if you want to support backward rollout training.
* ``input_offsets`` and ``output_offsets`` are plain lists of
  ``timedelta`` objects. The base class sorts them and builds the
  combined offset list that the datamodule uses to decide how many
  time steps to load per sample.


**Step 2** — Add a Hydra configuration file
===========================================

Create ``src/anemoi/training/config/task/backward_forecaster.yaml``:

.. code:: yaml

   _target_: anemoi.training.tasks.BackwardForecaster
   timestep: "6H"

This file becomes a Hydra **config group option**. Users can select it
on the command line or in a recipe YAML with ``task: backward_forecaster``
(Hydra resolves the file name without the ``.yaml`` extension).


**Step 3** — Add a Pydantic validation schema
=============================================

Open ``src/anemoi/training/schemas/tasks.py`` and add:

.. code:: python

   class BackwardForecasterSchema(BaseModel):
       """Configuration for the backward forecasting task."""

       target_: Literal["anemoi.training.tasks.BackwardForecaster"] = Field(
           ..., alias="_target_"
       )
       "Task class path."
       timestep: str = Field(example="6H")
       "Timestep string (e.g. '6H')."

Then include the new schema in the ``TaskSchema`` discriminated union at
the bottom of the same file:

.. code:: python

   TaskSchema = Annotated[
       ForecasterSchema
       | AutoencoderTaskSchema
       | TemporalDownscalerSchema
       | **BackwardForecasterSchema**,
       Discriminator("target_"),
   ]

For more details on how Pydantic schemas and Hydra instantiation work
together in Anemoi Training, see :doc:`../contributing`.


**Step 4** — Register the task in the package
=============================================

Open ``src/anemoi/training/tasks/__init__.py`` and add the new task:

.. code:: python

   from .backward_forecaster import BackwardForecaster
   from .forecaster import Forecaster
   from .temporal_downscaler import TemporalDownscaler
   from .timeless import Autoencoder

   __all__ = [
       "Autoencoder",
       "BackwardForecaster",
       "Forecaster",
       "TemporalDownscaler",
   ]

This is only needed to import it directly from ``anemoi.training.tasks``.


**Step 5** — Use the new task
=============================

Override the task in your training command:

.. code:: bash

   anemoi-training train task=backward_forecaster

Or set it directly in a recipe YAML:

.. code:: yaml

   defaults:
     - task: backward_forecaster

   task:
     timestep: "6H"

The training loop will:

#. Load three time steps per sample (``t = −6 H``, ``t = 0``,
   ``t = +6 H``).
#. Feed ``t = 0`` and ``t = +6 H`` as model inputs.
#. Compare the model output against ``t = −6 H``.
#. Compute the loss.
#. Backpropagate the gradients.
#. Update the model parameters.
