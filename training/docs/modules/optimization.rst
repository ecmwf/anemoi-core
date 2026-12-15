#############
 Optimization
#############

Optimization in ``anemoi-training`` covers the optimizer, learning rate,
and LR scheduler. All three are configured together under the
``config.training.optimization`` config group.

**************************
 Configuration Structure
**************************

The optimization config group lives at
``training/config/training/optimization/`` and is composed of three
parts:

.. code:: text

   optimization/
   ├── default.yaml          # top-level defaults list + lr + pl_lr_scheduler
   ├── optimizer/
   │   ├── adamw.yaml        # default optimizer
   │   ├── ademamix.yaml     # AdEMAMix preset
   │   └── zero.yaml         # ZeroRedundancyOptimizer preset
   ├── lr_scheduler/
   │   └── cosine_scheduler.yaml  # default scheduler (timm CosineLRScheduler)
   └── lr_scaling/
       ├── linear.yaml       # default: lr * num_replicas
       ├── sqrt.yaml         # lr * sqrt(num_replicas)
       ├── none.yaml         # no rescaling
       └── auto.yaml         # pick a rule based on the optimizer

The top-level ``default.yaml`` selects sub-configs through Hydra's
defaults list and sets the learning rate and Lightning scheduler
integration options:

.. code:: yaml

   defaults:
     - optimizer: adamw
     - lr_scheduler: cosine_scheduler
     - lr_scaling: linear
     - _self_

   lr: 0.625e-4  # local_lr — scaled by hardware config at runtime

   # Lightning scheduler integration settings.
   # See https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.core.LightningModule.html#lightning.pytorch.core.LightningModule.configure_optimizers
   pl_lr_scheduler:
     interval: step

All preset configs are activated by adding ``- optimization: default``
to the defaults list of a training config, which is the case for all
built-in training configs (``default``, ``autoencoder``, ``ensemble``,
etc.).

**************************
 Configuring an Optimizer
**************************

The active optimizer is selected via the ``optimization/optimizer``
config group. The default is AdamW:

.. code:: yaml

   # optimization/optimizer/adamw.yaml
   _target_: torch.optim.AdamW
   betas: [0.9, 0.95]

The learning rate is set separately via ``config.training.optimization.lr``
and is not part of the optimizer config. At runtime, ``BaseGraphModule``
computes an effective LR by applying the rule configured under
``optimization/lr_scaling`` (see :ref:`lr-scaling`) and passes that as
the ``lr`` argument when instantiating the optimizer.

To override the optimizer at the command line:

.. code:: bash

   anemoi-training train training/optimization/optimizer=ademamix

Or inline in a training config override:

.. code:: yaml

   training:
     optimization:
       optimizer:
         _target_: torch.optim.AdamW
         betas: [0.9, 0.95]
         weight_decay: 0.1

.. _lr-scaling:

**************************
 Learning Rate Scaling
**************************

``config.training.optimization.lr`` is a *local* (per-replica) learning
rate. Before the optimizer is built, it is converted to an effective
learning rate by a scaling rule configured under
``optimization/lr_scaling``. The rule receives the base LR and the
number of model replicas, defined as

.. math::

   \texttt{num\_replicas} =
       \frac{\texttt{num\_nodes} \times \texttt{num\_gpus\_per\_node}}
            {\texttt{num\_gpus\_per\_model}}

(for ensemble training, ``num_gpus_per_ensemble`` is used as the
divisor instead).

The default is ``linear``, which reproduces the historical behaviour:

.. code:: yaml

   # optimization/lr_scaling/linear.yaml
   _target_: anemoi.training.optimizers.lr_scaling.LinearLRScaling

To select a different rule:

.. code:: bash

   anemoi-training train training/optimization/lr_scaling=sqrt

Or inline:

.. code:: yaml

   training:
     optimization:
       lr_scaling:
         _target_: anemoi.training.optimizers.lr_scaling.SqrtLRScaling

Available rules
===============

``optimization/lr_scaling: linear`` (default)
   ``lr * num_replicas``. The linear scaling rule, appropriate for
   SGD-style optimizers.

``optimization/lr_scaling: sqrt``
   ``lr * sqrt(num_replicas)``. Commonly used for Adam-family
   optimizers, where the update magnitude does not grow linearly with
   batch size.

``optimization/lr_scaling: none``
   ``lr`` unchanged. The configured value is passed to the optimizer
   as-is; use this when ``lr`` is already meant as the global rate.

``optimization/lr_scaling: auto``
   Selects a rule based on the optimizer ``_target_``: ``sqrt`` for
   Adam-family optimizers (``Adam``, ``AdamW``, ``AdEMAMix``),
   ``linear`` for ``SGD``. For ``ZeroRedundancyOptimizer`` the inner
   ``optimizer_class`` is inspected instead. For unrecognised
   optimizers it falls back to ``linear`` and logs a warning. The
   selected rule is reported in an INFO log at startup.

Custom rules
============

Any callable taking ``(lr, num_replicas, optimizer_name)`` and
returning a float can be used via ``_target_``, including classes from
external packages:

.. code:: yaml

   training:
     optimization:
       lr_scaling:
         _target_: my_package.my_scalers.MyCustomScaling
         extra_arg: 1.5

**************************
 Learning Rate Schedulers
**************************

The LR scheduler is configured under ``optimization/lr_scheduler``.
The default is ``CosineLRScheduler`` from ``timm.scheduler``:

.. code:: yaml

   # optimization/lr_scheduler/cosine_scheduler.yaml
   _target_: timm.scheduler.CosineLRScheduler
   lr_min: 3e-7
   t_initial: ${training.max_steps}
   warmup_t: 1000
   t_in_epochs: false  # t_initial and warmup_t are in steps, not epochs

Any scheduler compatible with the ``timm`` scheduler interface or the
standard PyTorch ``LRScheduler`` interface can be used by specifying a
``_target_``. To use a different scheduler:

.. code:: bash

   anemoi-training train training/optimization/lr_scheduler=<your_preset>

To disable the scheduler entirely (constant LR), set ``lr_scheduler``
to ``null``:

.. code:: yaml

   training:
     optimization:
       lr_scheduler: null

``BaseGraphModule.configure_optimizers`` returns just the optimizer when
``lr_scheduler`` is absent or null. When a scheduler is configured, it
returns a tuple of ``([optimizer], [{"scheduler": scheduler,
**pl_lr_scheduler}])``, which is the format Lightning expects when both
an optimizer and a scheduler are used.

************************************
 Lightning Scheduler Integration
************************************

PyTorch Lightning wraps the scheduler in its own configuration layer
that controls *how* Lightning calls the scheduler during training —
independently of the scheduler's own parameters. This is configured
via ``pl_lr_scheduler``:

.. code:: yaml

   pl_lr_scheduler:
     interval: step  # "step" or "epoch"

The most important field is ``interval``, which tells Lightning whether
to step the scheduler after every batch (``step``) or after every epoch
(``epoch``). The default is ``step``, which is appropriate for the
default cosine scheduler where ``t_initial`` and ``warmup_t`` are given
in steps.

Any additional key accepted by Lightning's ``LRSchedulerConfig`` can
be added here — for example, ``monitor: val/loss`` when using
``ReduceLROnPlateau``. See the `Lightning docs
<https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.core.LightningModule.html#lightning.pytorch.core.LightningModule.configure_optimizers>`_
for the full list of options.

For ``timm`` schedulers, the stepping is handled by a custom
``lr_scheduler_step`` in ``BaseGraphModule`` that calls
``scheduler.step_update`` instead of the standard Lightning path, so
``interval: step`` works correctly with ``timm`` schedulers out of the
box.

********************
 Available Presets
********************

Optimizer Presets
=================

``optimization/optimizer: adamw`` (default)
   Standard AdamW. Parameters: ``betas``.

``optimization/optimizer: ademamix``
   :ref:`AdEMAMix <ademamix>` optimizer. Parameters: ``betas``,
   ``alpha``, ``beta3_warmup``, ``alpha_warmup``, ``weight_decay``.

``optimization/optimizer: zero``
   ``ZeroRedundancyOptimizer`` wrapping AdamW for memory-efficient
   distributed training. Parameters: ``betas``.

LR Scheduler Presets
====================

``optimization/lr_scheduler: cosine_scheduler`` (default)
   Cosine annealing with warm-up via ``timm.scheduler.CosineLRScheduler``.

********************
 AdEMAMix Optimizer
********************

.. _ademamix:

``AdEMAMix`` is a custom optimizer implemented in
``anemoi.training.optimizers.AdEMAMix`` and taken from the `Apple ML
AdEMAMix project <https://github.com/apple/ml-ademamix>`_. It combines
elements of Adam and exponential moving average (EMA) mixing for
improved stability and generalization.

The optimizer maintains **three exponential moving averages (EMAs)** of
the gradients. See <https://arxiv.org/abs/2409.03137> for more details.

To activate it, use the preset or override inline:

.. code:: bash

   anemoi-training train training/optimization/optimizer=ademamix

Or inline:

.. code:: yaml

   training:
     optimization:
       optimizer:
         _target_: anemoi.training.optimizers.AdEMAMix.AdEMAMix
         betas: [0.9, 0.95, 0.9999]
         alpha: 8.0
         beta3_warmup: 260000
         alpha_warmup: 260000
         weight_decay: 0.01

**************************
 Implementation Reference
**************************

.. automodule:: anemoi.training.optimizers.AdEMAMix
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.training.optimizers.lr_scaling
   :members:
   :no-undoc-members:
   :show-inheritance:
