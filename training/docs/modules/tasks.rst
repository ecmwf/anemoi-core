#######
 Tasks
#######

The ``anemoi.training.tasks`` module defines the temporal structure of a
training sample independently of the Lightning module. Each task
specifies which time steps are loaded as inputs and which are used as
targets, referred as offsets as they are defined as relative positions in time compared to a reference point, and provides helpers for mapping those offsets to batch
positions.

This separation lets plotting callbacks, dataloaders, and the trainer
remain task-agnostic — they call ``task.get_batch_input_indices`` and
``task.get_batch_output_indices`` without knowing anything about the
specific workflow.

*********
 BaseTask
*********

:class:`~anemoi.training.tasks.base.BaseTask` is the abstract root of
the hierarchy. It is constructed from two lists of
:class:`~datetime.timedelta` objects:

- ``input_offsets`` — time offsets of the model inputs relative to the
  analysis time, e.g. ``[-6H, 0H]`` for a two-step input.
- ``output_offsets`` — time offsets of the model targets, e.g. ``[6H]``
  for a single-step forecast.

The union of these two lists (``task._offsets``) tells the datamodule
which time steps to load for each sample.

Key properties and methods:

- ``num_input_timesteps`` / ``num_output_timesteps`` — lengths of the
  offset lists.
- ``steps`` — iterable of per-step dicts (e.g. ``{"rollout_step": 0}``);
  the training loop iterates over these.
- ``get_batch_input_indices(**kwargs)`` — positions of input offsets
  within the full batch tensor's time dimension.
- ``get_batch_output_indices(**kwargs)`` — positions of output offsets
  within the full batch tensor's time dimension.
- ``get_inputs`` / ``get_targets`` — extract and index-select the
  appropriate slices from a batch dict.
- ``get_input_offsets()`` / ``get_output_offsets()`` / ``get_offsets()``
  — return the input, output, and full list of time offsets,
  respectively. Used by the datamodule.

.. automodule:: anemoi.training.tasks.base
   :members: BaseTask, BaseSingleStepTask
   :no-undoc-members:
   :show-inheritance:

********************
 BaseSingleStepTask
********************

:class:`~anemoi.training.tasks.base.BaseSingleStepTask` is a convenience
subclass for tasks with a single training step (no rollout).
:class:`~anemoi.training.tasks.temporal_downscaler.TemporalDownscaler`,
:class:`~anemoi.training.tasks.spatial_downscaler.SpatialDownscaler` and
:class:`~anemoi.training.tasks.timeless.BaseTimelessTask` inherit from
it. Its ``advance_input`` is a no-op.

****************
 BaseForecaster
****************

:class:`~anemoi.training.tasks.forecaster.BaseForecaster` holds the
rollout logic shared by
:class:`~anemoi.training.tasks.forecaster.Forecaster` and
:class:`~anemoi.training.tasks.forecaster.OffsetForecaster`: the
rollout ``steps``, the ``rollout_shift`` between steps, the rollout
offsets loaded by the datamodule and ``advance_input``, which feeds the
predictions of one rollout step back as inputs of the next.

************
 Forecaster
************

:class:`~anemoi.training.tasks.forecaster.Forecaster` implements
autoregressive rollout training. It is constructed with:

- ``multistep_input`` — number of input time steps (e.g. ``2`` for
  ``[-6H, 0H]``).
- ``multistep_output`` — number of output time steps per rollout step
  (e.g. ``1``).
- ``timestep`` — the model timestep as a frequency string (e.g.
  ``"6H"``).
- ``rollout`` — optional dict configuring the rollout schedule (see
  :class:`~anemoi.training.tasks.forecaster.RolloutConfig`).
- ``validation_rollout`` — minimum number of rollout steps unrolled
  during validation (default ``null``, i.e. follow the training
  rollout). Validation always unrolls at least the current training
  rollout. The validation losses ``val_<loss>_loss`` and
  ``val_<dataset>_<loss>_loss`` are averaged over the current training
  rollout (``rollout.step``) only, so that they are directly comparable
  to ``train_<loss>_loss``. The validation metrics are logged for every
  unrolled step (``val_.../1`` … ``val_.../N``).

RolloutConfig
=============

:class:`~anemoi.training.tasks.forecaster.RolloutConfig` encapsulates
the progressive rollout schedule:

- ``start`` — initial number of rollout steps at epoch 0.
- ``epoch_increment`` — increase the rollout window by one every this
  many epochs (``0`` disables progression).
- ``maximum`` — the rollout window is never increased beyond this value.

The current step count is stored in ``rollout.step`` and is increased
by calling ``rollout.increase()``, which is triggered by the trainer at
the end of each epoch via ``on_train_epoch_end``.

.. automodule:: anemoi.training.tasks.forecaster
   :members: RolloutConfig, BaseForecaster, Forecaster, OffsetForecaster
   :no-undoc-members:
   :show-inheritance:


Multistep Input and Output
==========================

The forecaster task uses ``multistep_input`` and ``multistep_output`` to control how many time
steps the model ingests as input and predicts in a single forward pass.

-  ``multistep_input``: number of past timesteps provided as model input. When set to 1, only `t_{0}` is used.
-  ``multistep_output``: number of future timesteps predicted per forward pass.

Set ``multistep_output`` greater than 1 to enable multi-output prediction. This
reduces the number of forward passes needed to cover a rollout horizon.

Example:

.. code:: yaml

  task:
    _target_: anemoi.training.tasks.Forecaster
    multistep_input: 3
    multistep_output: 2
    timestep: "6H"
    rollout:
      start: 1
      epoch_increment: 1
      maximum: 6


Rollout behavior:

-  When time indices are inferred, the dataloader uses
   ``multistep_input + rollout * multistep_output`` to determine how many timesteps
   to load.
-  If ``multistep_output`` is greater than ``multistep_input``, only the most recent
   ``multistep_input`` outputs are fed into the next rollout step.


******************
 OffsetForecaster
******************

:class:`~anemoi.training.tasks.forecaster.OffsetForecaster` is an
experimental generalisation of
:class:`~anemoi.training.tasks.forecaster.Forecaster` that declares the
sample directly through time offsets, i.e. times relative to the forecast initialisation time:

- ``input_offsets`` — input time offsets as frequency strings, e.g.
  ``["-1H", "-30m", "0m"]``. The latest input must be equivalent to ``0H``.
- ``output_offsets`` — target time offsets as frequency strings, e.g. ``["30M",  "1h"]``.

- ``rollout`` / ``validation_rollout`` — as for
  :class:`~anemoi.training.tasks.forecaster.Forecaster`.

Examples
========

Basic forecaster
----------------

The standard forecaster (two input steps, one output step, ``6H``
timestep) written with offsets:

.. code:: yaml

  task:
    _target_: anemoi.training.tasks.OffsetForecaster
    input_offsets: ["-6H", "0H"]
    output_offsets: ["6H"]
    rollout:
      start: 1
      epoch_increment: 0
      maximum: 1

Mixed input/output frequencies
------------------------------

Read two 6-hourly steps and predict the next six hours at 1-hourly
resolution:

.. code:: yaml

  task:
    _target_: anemoi.training.tasks.OffsetForecaster
    input_offsets: ["-6H", "0H"]
    output_offsets: ["1H", "2H", "3H", "4H", "5H", "6H"]
    rollout:
      start: 1
      epoch_increment: 1
      maximum: 6

The rollout shift
=================

The model can forecast arbitrarily far into the future by rollout: it is
applied repeatedly, each step feeding its own outputs (and inputs) back as the inputs of
the next. The ``rollout_shift`` is the time interval between two consecutive
rollout steps — the amount by which every input and output offset is advanced
at each step.

By default ``rollout_shift`` is set to the largest possible value. In some
configurations several shifts are possible, so ``OffsetForecaster`` exposes it as
an optional argument that lets the user override the default.
For a shift to be valid, all outputs from one rollout step must precede all outputs
from the next step; output windows cannot overlap or interleave.
For example, with a single input and outputs ``["2H", "3H"]`` both ``2H`` and
``3H`` are possible. ``3H`` is the largest, and therefore the default, but the user can select ``2H`` as follows:

.. code:: yaml

  task:
    _target_: anemoi.training.tasks.OffsetForecaster
    input_offsets: ["0H"]
    output_offsets: ["2H", "3H"]
    rollout_shift: "2H"   # overwrites the default, 3H


*********************
 TemporalDownscaler
*********************

:class:`~anemoi.training.tasks.temporal_downscaler.TemporalDownscaler`
downscales to higher temporal resolution by generating intermediate time steps between two input
times. It is constructed with:

- ``input_timestep`` — coarse time resolution (e.g. ``"6H"``).
- ``output_timestep`` — target fine resolution (e.g. ``"3H"``).
  Must evenly divide ``input_timestep``.
- ``output_left_boundary`` — if ``True``, include the ``t=0`` frame in
  the output targets (default ``False``).
- ``output_right_boundary`` — if ``True``, include the final
  ``t=input_timestep`` frame in the output targets (default ``False``).

Example: ``input_timestep="6H"``, ``output_timestep="3H"``,
``output_left_boundary=True`` produces output offsets
``[0H, 3H]`` and input offsets ``[0H, 6H]``.

The default is to use the time aggregate loss when training any
temporal downscaler.

.. automodule:: anemoi.training.tasks.temporal_downscaler
   :members: TemporalDownscaler
   :no-undoc-members:
   :show-inheritance:

*******************
 SpatialDownscaler
*******************

:class:`~anemoi.training.tasks.spatial_downscaler.SpatialDownscaler`
predicts the fields of a dataset at the times its inputs are valid, for
example a high-resolution dataset from a low-resolution one projected
onto its grid. It is constructed with:

- ``offsets`` — the times of the snapshots (default ``["0H"]``). Inputs
  and outputs share them, so output step i is valid at the time of input
  step i. Several snapshots must be evenly spaced, e.g. ``["0H", "6H"]``.

No output is fed back into the inputs. The metadata records the offsets
and an empty advance map for inference. See ``spatial_downscaler.yaml``
for a complete configuration, and :ref:`the tendency model
<tendencies-against-another-dataset>` for the tendencies against the
low-resolution dataset.

.. automodule:: anemoi.training.tasks.spatial_downscaler
   :members: SpatialDownscaler
   :no-undoc-members:
   :show-inheritance:

*************
 Autoencoder
*************

:class:`~anemoi.training.tasks.timeless.Autoencoder` is a timeless task:
both input and output are a single snapshot at ``t=0``. It inherits from
:class:`~anemoi.training.tasks.timeless.BaseTimelessTask` which itself
inherits from :class:`~anemoi.training.tasks.base.BaseSingleStepTask`.

.. automodule:: anemoi.training.tasks.timeless
   :members: BaseTimelessTask, Autoencoder
   :no-undoc-members:
   :show-inheritance:
