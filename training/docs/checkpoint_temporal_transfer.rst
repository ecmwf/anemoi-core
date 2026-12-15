.. _checkpoint_temporal_transfer:

##################################################
 Transfer learning across a change of time steps
##################################################

A model is trained to take ``multistep_input`` time steps and to predict
``multistep_output`` time steps. If you start a new run from a checkpoint
whose model had **other** numbers of steps, a plain
``TransferLearningLoader`` skips the layers whose shapes changed and leaves
them at random initialisation: for the encoder-processor-decoder model these
are the embedding of the input, the embedding of the decoder target and the
output layer. Most of what the model learned is then thrown away, although
most of those layers still contain the weights of the steps the two models
have in common.

The ``temporal`` modifier recovers them. It moves the weights of the kept
steps to their new place, and tells the added steps how to start.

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

Going from two to three input steps, adding an older one, and keeping the
output as it is:

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.Forecaster
     multistep_input: 3              # the new model
     multistep_output: 1
     timestep: "6H"                  # the other task options as usual

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/model-with-2-input-steps.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier
           input_times: [add, keep, keep]

Or, with the shipped template, from the command line:

.. code:: bash

   anemoi-training train \
     training/checkpoint/source=local training/checkpoint/loading=transfer_learning \
     training/checkpoint/modifiers=temporal \
     training.checkpoint.modifiers.0.input_times=[a,k,k]

The numbers of steps of the **new** model are always those of the ``task``.
You only describe what happens to each step.

*******************
 Describing steps
*******************

``input_times`` and ``output_times`` are lists with **one token per step**,
**oldest step first**:

.. list-table::
   :header-rows: 1
   :widths: 18 12 70

   -  -  Token
      -  Short
      -  Meaning

   -  -  ``keep``
      -  ``k``
      -  The step exists in the checkpoint and in the new model: its weights are taken over.

   -  -  ``add``
      -  ``a``
      -  The step only exists in the new model: it starts as set by ``init`` (below).

   -  -  ``drop``
      -  ``d``
      -  The step only exists in the checkpoint: its weights are left out.

The tokens that ``keep`` or ``add`` give the steps of the new model, and must
equal the steps of the task (a mismatch is an error when the config is
validated). The tokens that ``keep`` or ``drop`` give the steps of the
checkpoint. That number is **checked against the shapes of the checkpoint**
before any weight is changed, so a wrong list is refused instead of giving a
model that silently trains from the wrong start.

An axis with no list is left as it is. At least one of the two lists is
needed.

The modifier works on **positions**, not on times: it does not look at the
offsets of the steps. Make sure the steps you ``keep`` are at the same times in
the old and the new model.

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
   :alt: How tokens move the column and row groups of a weight matrix.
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

.. list-table::
   :header-rows: 1
   :widths: 18 82

   -  -  ``init``
      -  Added steps start as

   -  -  ``zero`` (default)
      -  Zero. An added **input** step then has no effect, and the new model gives the output of the old one for
         the kept steps. An added **output** step starts at zero (before any residual connection).

   -  -  ``nearest``
      -  A copy of the closest kept step (the older one at a tie). The input weights are rescaled by
         ``T_old / T_new``.

   -  -  ``interpolate``
      -  A linear mix of the two neighbouring kept steps, in the step index (the nearest one beyond the first or the
         last). The input weights are rescaled by ``T_old / T_new``.

   -  -  ``random``
      -  The fresh initialisation of the new model.

.. figure:: images/temporal-modifier/temporal-init-modes.png
   :alt: The four init modes for going from 3 h and 6 h outputs to hourly outputs.
   :width: 90%

   Going from outputs at ``+3h, +6h`` to ``+1h ... +6h`` (``output_times: [a, a, k, a, a, k]``).

``interpolate`` works in the **step index**, not in hours: with unevenly
spaced steps the mix is not proportional to the time distance.

**************
 Examples
**************

Single-step checkpoint to a two-step output
===========================================

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.Forecaster
     multistep_input: 2
     multistep_output: 2
     timestep: "6H"

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/single-step-model.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier
           input_times: [add, keep]      # 1 -> 2 input steps, a new older one
           output_times: [keep, add]     # 1 -> 2 output steps, a new later one
           init: zero

Outputs every three hours to hourly outputs
===========================================

The example of issue #783: the model predicted ``+3h`` and ``+6h``, the new one
predicts every hour up to ``+6h``. The inputs are the same.

.. code:: yaml

   task:
     _target_: anemoi.training.tasks.OffsetForecaster
     input_offsets: ["-6H", "0H"]
     output_offsets: ["1H", "2H", "3H", "4H", "5H", "6H"]

   training:
     checkpoint:
       source:
         _target_: anemoi.training.checkpoint.sources.local.LocalSource
         path: /path/to/model-3h-6h.ckpt
       loading:
         _target_: anemoi.training.checkpoint.loading.strategies.TransferLearningLoader
       modifiers:
         - _target_: anemoi.training.checkpoint.modifiers.temporal.TemporalModifier
           output_times: [add, add, keep, add, add, keep]    # +1h +2h [+3h] +4h +5h [+6h]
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
           input_times: [drop, keep, keep]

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
           input_times: [a, k, k]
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

   -  -  ``'input_times' leaves N input step(s) but the new model has M``
      -  The tokens that keep or add must equal the steps of the model (the task). Fix the list, or the task.

   -  -  ``The weights do not match the temporal plan`` (``... the plan implies ...``)
      -  The tokens that keep or drop describe another number of steps than the checkpoint has. Count the steps of
         the model that produced the checkpoint, oldest first.

   -  -  ``'...' is a MLP, not a linear layer``
      -  The model uses a mapper that embeds through an MLP. Not supported (see above).

   -  -  ``... no checkpoint data``
      -  The run resumes through Lightning. Use a loader that loads in the pipeline, such as
         ``TransferLearningLoader``.

The loader still logs a warning for the layers it skipped. With the modifier
behind it, the layers that the modifier rebuilt are removed from the list of
skipped parameters in the run metadata, and each rebuilt layer is recorded in
``modifiers_applied``.
