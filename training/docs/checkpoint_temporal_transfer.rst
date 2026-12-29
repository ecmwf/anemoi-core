.. _checkpoint_temporal_transfer:

##################################################
 Transfer learning across a change of time steps
##################################################

A model is trained on input and output time steps at given **offsets** (the
``input_offsets`` and ``output_offsets`` of the ``OffsetForecaster``; the
``Forecaster`` is the special case of evenly spaced offsets, see below). If you
start a new run from a checkpoint whose model had **other** offsets, a plain
``TransferLearningLoader`` skips the layers whose shapes changed and leaves
them at random initialisation: for the encoder-processor-decoder model these
are the embedding of the input, the embedding of the decoder target and the
output layer. Most of what the model learned is then thrown away, although
most of those layers still contain the weights of the steps the two models
have in common.

The ``temporal`` modifier recovers them. It compares the offsets of the
checkpoint with those of the new model, moves the weights of the steps they
have in common to their new place, and tells the added steps how to start.

.. contents:: On this page
   :local:
   :depth: 2

.. figure:: images/temporal-modifier/temporal-pipeline.png
   :alt: The temporal modifier sits after the transfer learning loader in the checkpoint pipeline.
   :width: 100%

   The modifier is a **Station 3** stage (see :ref:`checkpoint_pipeline_configuration`). It runs after a loader,
   which has loaded everything that fits, and rebuilds the layers that the loader had to skip.

*************
 Quick start
*************

A model that predicted the outputs at ``+3h`` and ``+6h`` becomes an hourly
model (the example of issue #783). The modifier has nothing to be told: the new
offsets are those of the task, and the old ones are read from the checkpoint.

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.OffsetForecaster
     input_offsets: ["-6H", "0H"]
     output_offsets: ["1H", "2H", "3H", "4H", "5H", "6H"]    # the new model
     rollout:
       start: 1
       epoch_increment: 0
       maximum: 1

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/model-3h-6h.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier
           init: interpolate

Or, with the shipped template, from the command line:

.. code:: bash

   anemoi-training train \
     training/checkpoint/source=local training/checkpoint/loading=transfer_learning \
     training/checkpoint/modifiers=temporal \
     training.checkpoint.modifiers.0.init=interpolate

*********************************
 How the steps are matched
*********************************

The modifier compares the **time offsets** of each axis (input and output):

.. list-table::
   :header-rows: 1
   :widths: 18 82

   -  -  Step
      -  Meaning

   -  -  kept
      -  The offset exists in the checkpoint and in the new model: its weights are taken over.

   -  -  added
      -  The offset only exists in the new model: a new input step starts at zero, a new lead time as set by
         ``init`` (below).

   -  -  dropped
      -  The offset only exists in the old model: its weights are left out of the layer
         (but they can still be the source of an added step).

Offsets are compared **exactly**, by time and not by position: going from
outputs at ``+3h, +6h`` to ``+1h ... +6h`` keeps the first and the last old step
at the positions 3 and 6 of the new layer.

The offsets of the **new** model are those of the task of the run. The offsets
of the **checkpoint** are read from the task config that the checkpoint carries
(``hyper_parameters.config.task``), and for older checkpoints from their
training config (``training.multistep_input`` with ``data.timestep``). If a
checkpoint holds neither, give them with ``old_input_offsets`` and
``old_output_offsets``.

The number of steps that follows for the checkpoint is also **checked against
the shapes of the checkpoint weights** before any weight is changed, so wrong
offsets are refused instead of giving a model that silently trains from the
wrong start.

An axis whose offsets did not change is copied as it is.

Evenly spaced steps: the ``Forecaster``
=======================================

The ``Forecaster`` (``multistep_input``, ``multistep_output``, ``timestep``) is
the special case of evenly spaced offsets, and is translated that way, for the
new model and for the checkpoint. With ``timestep: 6H`` and
``multistep_input: 2``, ``multistep_output: 1`` the offsets are inputs
``-6H, 0H`` and output ``6H``. So going from ``multistep_input: 2`` to ``3``
adds the older step ``-12H``, and a checkpoint of a ``Forecaster`` can start an
``OffsetForecaster`` and the other way round.

The rollout shift does not enter: the layers depend only on the offsets of one
model step.

*********************
 What is rebuilt
*********************

Only three linear layers of the model have weights whose size depends on the
number of steps. Everything else is moved by the loader.

.. figure:: images/temporal-modifier/temporal-layers.png
   :alt: Encoder embedding, decoder embedding and output layer are the layers that depend on the number of steps.
   :width: 100%

.. list-table::
   :header-rows: 1
   :widths: 40 60

   -  -  Layer (path from the graph model)
      -  Depends on the steps through

   -  -  ``encoder_src_projection.<encoder>.<dataset>`` (``sequential`` encoders), or
         ``encoder.<encoder>.emb_nodes_src`` (``none`` and ``concat_channels`` encoders)
      -  **Columns**: the input steps, then the fixed inputs (coordinates, trainable parameters)

   -  -  ``decoder.<decoder>.emb_nodes_dst``
      -  **Columns**: one block per target feature, in order. ``forcings`` and ``prognostics`` follow the input
         steps, ``target_forcings`` the output steps, ``encoded_data`` the encoder input. ``coordinates`` and
         ``trainable_parameters`` are fixed.

   -  -  ``decoder.<decoder>.node_data_extractor.1``
      -  **Rows**: one group of output variables per output step

The new weights are built from the old ones by moving groups of columns (or
rows), one group per step. Kept steps are copied, dropped steps are left out,
added steps start as described below. The biases of the embeddings do not depend
on the steps and are copied.

.. figure:: images/temporal-modifier/temporal-offsets.png
   :alt: How steps matched by time offset move the column and row groups of a weight matrix.
   :width: 100%

   The same colour is the same weights. Produced with the real functions of the modifier.

The decoder embedding is a concatenation of several blocks, and the steps are
inside the blocks: a new step is not appended at the end of the layer but
inserted in every block that depends on it.

.. figure:: images/temporal-modifier/temporal-decoder-blocks.png
   :alt: The columns of the decoder embedding as blocks, before and after adding an input and an output step.
   :width: 100%

*****************************
 How the added steps start
*****************************

**Added columns start at zero.** A new input step (in the encoder and decoder
embeddings) and the target forcings of a new lead time get zero weights. On the
kept steps the new model then gives exactly the output of the old one, whatever
the added inputs hold; the zero weights still get gradients.

**New lead times start as set by** ``init`` (the added rows of the output
layer). The sources are the old lead times around the new one **in time**, kept
or dropped:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   -  -  ``init``
      -  A new lead time starts as

   -  -  ``zero`` (default)
      -  Zero rows: the forecast is the residual connection alone (persistence of the state at t0 for prognostic
         variables with the default skip connection), and zero for diagnostic variables.

   -  -  ``nearest``
      -  A copy of the old lead time nearest in time (the older one at a tie).

   -  -  ``interpolate``
      -  Linear in time between the two old lead times around it; the nearest one before the first or after the last.

   -  -  ``random``
      -  The fresh initialisation of the new model, meant as a control in experiments.

**The t0 point.** For a prognostic variable of a dataset with a residual
connection, the output layer predicts the change since t0, and that change is
zero at t0. So ``nearest`` and ``interpolate`` count t0 as an old lead time with
zero rows. Diagnostic variables, and datasets without a residual connection (or
with a ``SkipConnection`` of ``step: matching``), have no t0 point.

.. figure:: images/temporal-modifier/temporal-init-modes.png
   :alt: The four init modes for going from 3 h and 6 h outputs to hourly outputs, for a prognostic variable.
   :width: 90%

   Going from outputs at ``+3h, +6h`` to ``+1h ... +6h``, for a prognostic variable.

For example, with ``interpolate`` the new ``+1h`` and ``+2h`` of a prognostic
variable start at one and two thirds of the ``+3h`` change, and ``+4h`` is two
thirds ``+3h`` and one third ``+6h``. For a diagnostic variable ``+1h`` and
``+2h`` copy ``+3h``.

Which mode works best still has to be shown by training runs; modes that do not
help may be removed.

**************
 Examples
**************

A new older input step
======================

A ``Forecaster`` with two input steps becomes one with three. The new offsets
are the ones of the task, and the checkpoint carries its own:

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.Forecaster
     multistep_input: 3              # the new model (-12H, -6H, 0H); the checkpoint has -6H, 0H
     multistep_output: 1
     timestep: "6H"

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/model-with-2-input-steps.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier

Another timestep
================

A model with a timestep of 6 hours becomes one with a timestep of 3 hours. The
two share the input ``0H`` and the output ``6H``. The new input ``-3H`` starts
at zero; the new lead time ``+3H`` starts halfway between t0 and ``+6H`` for
prognostic variables.

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.OffsetForecaster
     input_offsets: ["-3H", "0H"]
     output_offsets: ["3H", "6H"]

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/model-6h-steps.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier
           init: interpolate

Dropping the oldest input step
==============================

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.Forecaster
     multistep_input: 2
     multistep_output: 1
     timestep: "6H"

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/model-with-3-input-steps.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier

A checkpoint that does not carry its offsets
============================================

Say what the model of the checkpoint had:

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.OffsetForecaster
     input_offsets: ["-12H", "-6H", "0H"]
     output_offsets: ["6H", "12H"]

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/old-model.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier
           old_input_offsets: ["-6H", "0H"]
           old_output_offsets: ["6H"]

Transfer, then freeze everything but the layers that changed
============================================================

A common fine-tuning recipe: start with the transferred weights fixed, and
train only what was added. Stages run in the order of the list.

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.Forecaster
     multistep_input: 3
     multistep_output: 1
     timestep: "6H"

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/model-with-2-input-steps.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier
         - _target_: anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage
           submodules_to_freeze: ["model.model.processor"]

*********************
 Supported models
*********************

The modifier handles the standard ``AnemoiModelEncProcDec`` with:

-  gridded datasets (one or several, sharing an encoder or a decoder or not),
-  ``sequential``, ``none`` and ``concat_channels`` encoders,
-  mappers that embed through a plain linear layer (tested with the graph
   transformer mappers).

It refuses, with an error that says why and before it changes anything:

-  mappers that embed through an MLP (GNN mappers),
-  tabular datasets,
-  the hierarchical, ensemble and transport model variants,
-  a resume (``WarmStartLoader``): the weights then come from Lightning, not
   from the pipeline, so there is nothing to rebuild from.

The variables of a step must not change (see ``training.allow_variable_subset``
for variable subsets).

*****************
 Troubleshooting
*****************

.. list-table::
   :header-rows: 1
   :widths: 40 60

   -  -  Message
      -  Meaning and fix

   -  -  ``the task has N input offset(s) but the new model has M input step(s)``
      -  The offsets of the task and the model disagree (for example because of the ``datasets`` option, when
         datasets have different numbers of steps).

   -  -  ``the checkpoint does not say which time offsets its model had``
      -  Give them with ``old_input_offsets`` and ``old_output_offsets``.

   -  -  ``the input offsets of the checkpoint ... and of the new model ... have none in common``
      -  Every input-step weight would start at zero. Check the offsets of the checkpoint, or give them with
         ``old_input_offsets``.

   -  -  ``the checkpoint has no weights for '...'``
      -  The checkpoint lacks a layer of the new model, for example a dataset it was not trained on. Restrict the
         transfer with ``datasets``.

   -  -  ``the datasets of decoder '...' share one output layer but differ in their prognostic outputs or residual connection``
      -  The t0 point would differ inside one layer; not supported.

   -  -  ``The weights do not match the temporal plan`` (``... the plan implies ...``)
      -  The offsets of the checkpoint (read or given) describe another number of steps than the weights have.
         Check them, or give the right ones with ``old_input_offsets`` / ``old_output_offsets``.

   -  -  ``the model has no task``
      -  The modifier reads the new offsets from the task of the training module. Use it in a training run.

   -  -  ``'...' is a MLP, not a linear layer``
      -  The model uses a mapper that embeds through an MLP. Not supported (see above).

   -  -  ``... no checkpoint data``
      -  The run resumes through Lightning. Use a loader that loads in the pipeline, such as
         ``TransferLearningLoader``.

The loader still logs a warning for the layers it skipped. With the modifier
behind it, the layers that the modifier rebuilt are removed from the list of
skipped parameters in the run metadata, and ``modifiers_applied`` records the old and new
offsets, where the old ones were read from, ``init``, the datasets and the
rebuilt layers.
