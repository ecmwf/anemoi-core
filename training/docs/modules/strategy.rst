##########
 Strategy
##########

.. _strategy target:

This module defines the strategy for parallelising model training
across GPUs. It also seeds the random number generators for each rank
to control stochastic parts of a run. This improves repeatability, but
does not guarantee exact reproducibility because floating-point numerics
and distributed reductions can vary across environments. The implementation builds on the PyTorch Lightning
`DDP Strategy <https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.strategies.DDPStrategy.html>`__
but layers several communication groups on top of vanilla DDP so that
models, readers, and ensemble members can coordinate work explicitly.

.. note::

   Generally you should not need to change this module, as it is
   independent of the system being used for training.

Anemoi Training provides different sharding strategies for the
deterministic or ensemble-based model tasks.

-------------------------
 Base strategy template
-------------------------

The :class:`~anemoi.training.distributed.strategy.BaseDDPStrategy` bundles the common logic shared by all
strategies:

* initializes the different process group layouts (model, reader, ensemble)
* configures DDP and injects per-parameter gradient scaling hooks
* passes the reader group of each rank to the datasets in
   ``process_dataloader``, so that each rank of a reader group reads its
   own part of the grid
* reports in ``distributed_sampler_kwargs`` how the samples are split
   between groups of ranks that train on the same samples
* gives every rank the base seed of rank 0, so that a freshly drawn base seed
   is the same on all ranks
* seeds ``torch``, ``numpy`` and PyTorch Lightning RNGs in a controlled way

To implement a new strategy inherit from
:class:`~anemoi.training.distributed.strategy.BaseDDPStrategy` and
override:

* ``_setup_communication_groups``: define how the ranks are split across
   model, reader, and optional ensemble groups. The method must return the
   model communication group ID for the current rank. Most strategies use
   the helpers in :mod:`anemoi.training.distributed.groups` to stay
   consistent with the existing layouts.
* ``sample_comm_group_size`` (optional): the number of ranks that train on
   the same samples. It defaults to the model communication group size;
   the ensemble strategy uses the ensemble group size. The datamodule
   reads the resulting split from ``distributed_sampler_kwargs`` and builds
   a sampler that gives each group its own share of the samples.

Understanding communication groups
==================================

``BaseDDPStrategy`` composes three complementary layouts:

* **Model communication group**: shards a single model across
   ``num_gpus_per_model`` ranks. Parameters that do not receive a full
   batch on each rank are rescaled during gradient reduction to preserve
   balanced updates.
* **Reader layout and groups**: within each model group, ranks are
   subdivided into reader groups of size ``read_group_size``. The
   :class:`~anemoi.training.distributed.groups.ReaderLayout` decides which
   rank loads which shard, and the dataset receives that information via
   ``set_reader_group_info`` when ``process_dataloader`` runs.
* **Ensemble groups** (optional): needed only when training ensemble
   models. ``_setup_communication_groups`` builds a second hierarchy that
   spreads ensemble members across GPUs and exposes both the coarse group
   (all ranks holding different members) and subgroups (used for member
   specific reductions).

.. autoclass:: anemoi.training.distributed.strategy.BaseDDPStrategy
   :members:
   :no-undoc-members:
   :show-inheritance:

Because the layouts are computed centrally inside the strategy, models
and dataloaders receive a consistent view of the world even when the
hardware topology changes between runs.

For deterministic models, the ``DDPGroupStrategy`` is used while for
ensemble models, the ``DDPEnsGroupStrategy`` is used which in addition
to sharding the model also distributes the ensemble members across GPUs.

******************
 DDPGroupStrategy
******************

``DDPGroupStrategy`` is the default choice for deterministic models.
It extends :class:`~anemoi.training.distributed.strategy.BaseDDPStrategy` by:

* building model and reader layouts during ``_setup_communication_groups``
* wiring the resulting communication groups into the model via
   ``set_model_comm_group`` and ``set_reader_groups``
* passing the reader layout information to datasets via
   ``process_dataloader`` so each rank knows which shard to load and how
   to size data windows using ``shard_shapes``

This strategy is best suited when every rank should work on the same
model parameters but potentially different spatial shards of the input
data.

.. autoclass:: anemoi.training.distributed.strategy.DDPGroupStrategy
   :members:
   :no-undoc-members:
   :show-inheritance:

*********************
 DDPEnsGroupStrategy
*********************

``DDPEnsGroupStrategy`` also subclasses
:class:`~anemoi.training.distributed.strategy.BaseDDPStrategy`. Compared
with ``DDPGroupStrategy`` it adds a second set of communication groups so that ensemble members can be
distributed across GPUs. The strategy keeps three invariants in place:

* Each model shard still runs inside a model communication group, so the
   encoder/processor/decoder stack remains data parallel.
* Each reader group continues to coordinate file access, ensuring that
   ensemble training does not multiply I/O contention.
* Ensemble groups and subgroups expose APIs such as
   ``set_ens_comm_group`` and ``set_ens_comm_subgroup`` that models use
   to collect statistics across ensemble members (for example mean and
   spread) without interfering with the gradient exchange streams.

Use this strategy whenever ``system.hardware.num_gpus_per_ensemble`` is
greater than one or when ensemble-specific
metrics must be aggregated online.

.. autoclass:: anemoi.training.distributed.strategy.DDPEnsGroupStrategy
   :members:
   :no-undoc-members:
   :show-inheritance:

**********************
 SingleDeviceStrategy
**********************

``SingleDeviceStrategy`` wraps PyTorch Lightning's single-device strategy
for runs on one device (for example a CPU or a single GPU while
debugging). It accepts the distributed strategies' arguments, but requires
``num_gpus_per_model``, ``num_gpus_per_ensemble`` and ``read_group_size``
to all equal 1. It ignores the supported DDP keyword arguments. When
switching from a sharded configuration, reset the group sizes as well as
changing ``_target_``.

.. autoclass:: anemoi.training.distributed.single.SingleDeviceStrategy
   :members:
   :no-undoc-members:
   :show-inheritance:

**********************
 Communication groups
**********************

Helpers that compute the model, reader and ensemble layouts and create
the corresponding process groups.

.. automodule:: anemoi.training.distributed.groups
   :members:
   :no-undoc-members:
