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
           init: nearest

Or, with the shipped template, from the command line:

.. code:: bash

   anemoi-training train \
     training/checkpoint/source=local training/checkpoint/loading=transfer_learning \
     training/checkpoint/modifiers=temporal \
     training.checkpoint.modifiers.0.init=nearest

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
      -  The offset only exists in the new model: it starts as set by ``init`` (below).

   -  -  dropped
      -  The offset only exists in the old model: its weights are left out of the layer
         (but they can still be the source of an added step).

Offsets are compared **exactly**, by time and not by position: going from
outputs at ``+3h, +6h`` to ``+1h ... +6h`` keeps the first and the last old step
at the positions 3 and 6 of the new layer.

The offsets of the **new** model are those of the task of the run. The offsets
of the **checkpoint** are read from the task config that the checkpoint carries
(``hyper_parameters.config.task``), and for older checkpoints from their
training config (``training.multistep_input`` with ``data.timestep``) or from
the explicit offsets in their inference metadata. If a checkpoint holds none of
these, give them with ``old_input_offsets`` and ``old_output_offsets``.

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

The modifier works on the offsets of a single step of the model: the shift
between rollout steps does not change which weights belong to which step.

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
added steps get ``init``. The biases of the embeddings do not depend on the
steps and are copied.

.. figure:: images/temporal-modifier/temporal-tokens.png
   :alt: How kept, added and dropped steps move the column and row groups of a weight matrix.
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

An added step starts from the steps of the **old** model, found **by time**: a
dropped step can be the source of an added one, and a model with no offset in
common with the old one can still start from the nearest steps.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   -  -  ``init``
      -  Added steps start as

   -  -  ``zero`` (default)
      -  Zero. An added **input** step then has no effect, and the new model gives the output of the old one for
         the kept steps. An added **output** step starts at zero (before any residual connection). The two models
         must have at least one offset in common, else every weight of the axis would be zero.

   -  -  ``nearest``
      -  A copy of the old step that is nearest in time (the older one at a tie). The input weights are rescaled by
         ``T_old / T_new``.

   -  -  ``interpolate``
      -  A linear mix of the two old steps around it, **in time** (the nearest one before the first or after the
         last old step). The input weights are rescaled by ``T_old / T_new``.

   -  -  ``random``
      -  The fresh initialisation of the new model.

.. figure:: images/temporal-modifier/temporal-init-modes.png
   :alt: The four init modes for going from 3 h and 6 h outputs to hourly outputs.
   :width: 90%

   Going from outputs at ``+3h, +6h`` to ``+1h ... +6h``.

For example, with ``interpolate`` the added ``+4h`` is a mix of ``+3h`` (two
thirds) and ``+6h`` (one third), proportional to the time distance, and the
added ``+1h`` and ``+2h`` copy ``+3h``.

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
two share the input ``0H`` and the output ``6H``; the others are added, and
start as a copy of the nearest old step.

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
           init: nearest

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

   -  -  ``... have none in common, so with init 'zero' every ... weight would be zero``
      -  The two models share no offset on that axis. Use ``init: nearest`` or ``interpolate``.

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
skipped parameters in the run metadata, and each rebuilt layer is recorded in
``modifiers_applied``.
