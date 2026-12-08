# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import os
from abc import abstractmethod
from collections.abc import Sequence

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.strategies.ddp import DDPStrategy

from anemoi.training.distributed.groups import build_ensemble_layout
from anemoi.training.distributed.groups import build_model_layout
from anemoi.training.distributed.groups import build_reader_layout
from anemoi.training.distributed.groups import create_ensemble_process_groups
from anemoi.training.distributed.groups import create_model_process_groups
from anemoi.training.distributed.groups import create_reader_process_groups
from anemoi.training.distributed.groups import get_my_ensemble_comm_group
from anemoi.training.distributed.groups import get_my_model_comm_group
from anemoi.training.distributed.groups import get_my_reader_group
from anemoi.training.utils.seeding import SeedContext
from anemoi.training.utils.seeding import derive_seed
from anemoi.training.utils.seeding import get_base_seed

LOGGER = logging.getLogger(__name__)


def noop_comm_hook(state, bucket):  # noqa: ANN001, ANN202
    """DDP communication hook that returns the local gradients of a bucket: no reduction (timing reference only).

    Without annotations on purpose: DistributedDataParallel.register_comm_hook rejects a hook whose `bucket` or return
    annotation is not exactly dist.GradBucket and torch.futures.Future[torch.Tensor].
    """
    del state
    fut = torch.futures.Future()
    fut.set_result(bucket.buffer())
    return fut


def register_gradient_scaling_hooks(
    model: torch.nn.Module,
    model_comm_group_size: float,
    skip_grad_scaling: Sequence[str] | None = None,
) -> None:
    """Register parameter hooks to compensate DDP averaging over sharded inputs.

    DDP averages gradients over all ranks, including ranks that contribute only
    part of a model or ensemble. Scale these partial gradients by the corresponding
    communication group size so that DDP sums their contributions.

    Parameters
    ----------
    model : torch.nn.Module
        The model to register hooks on.
    model_comm_group_size : float
        Gradient scaling factor: the model communication group size or, for an
        additional ensemble registration, the ensemble communication subgroup size.
    skip_grad_scaling : Sequence[str] | None
        Parameter name patterns to exclude. If None, scale every parameter
        requiring gradients.
    """
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if skip_grad_scaling is not None and any(skip_name in name for skip_name in skip_grad_scaling):
            continue
        param.register_hook(lambda grad: grad * float(model_comm_group_size))


def seed_rnd(model_comm_group_id: int, global_rank: int) -> None:
    """Seed the random number generators for the rank."""
    base_seed = get_base_seed()
    initial_seed = derive_seed(base_seed, SeedContext.MODEL, model_comm_group_id)
    rnd_seed = pl.seed_everything(initial_seed)  # note: workers are seeded independently in dataloader
    np_rng = np.random.default_rng(rnd_seed)
    sanity_rnd = (torch.rand(1)[0], np_rng.random())
    LOGGER.debug(
        (
            "Strategy: Rank %d, model comm group id %d, base seed %d, seeded with %d, "
            "running with random seed: %d, sanity rnd: %s"
        ),
        global_rank,
        model_comm_group_id,
        base_seed,
        initial_seed,
        rnd_seed,
        sanity_rnd,
    )


class BaseDDPStrategy(DDPStrategy):
    """Base DDP strategy with common functionality for group communication strategies."""

    def __init__(
        self,
        num_gpus_per_model: int,
        read_group_size: int,
        use_local_synchronization: bool = True,
        broadcast_buffers: bool = False,
        **kwargs: dict,
    ) -> None:
        """Initialise the distributed strategy.

        Parameters
        ----------
        num_gpus_per_model : int
            Number of GPUs per model to shard over.
        read_group_size : int
            Number of GPUs per reader group.
        use_local_synchronization : bool, optional
            Use synchronization local to the group when creating process groups.
        broadcast_buffers : bool, optional
            Whether to broadcast module buffers at the start of each iteration. Defaults to False.
        **kwargs : dict
            Additional keyword arguments.
        """
        super().__init__(**kwargs, broadcast_buffers=broadcast_buffers)
        self.model_comm_group_size = num_gpus_per_model
        self.read_group_size = read_group_size
        self.use_local_synchronization = use_local_synchronization
        self.shard_sizes: dict | None = None

    @abstractmethod
    def _setup_communication_groups(self) -> int:
        """Set up communication groups for distributed training.

        Returns
        -------
        int
            The model communication group ID for this rank.
        """
        raise NotImplementedError

    def setup(self, trainer: pl.Trainer) -> None:
        model_comm_group_id = self._setup_communication_groups()

        super().setup(trainer)

        # Prepare optimizer with reference weights (must be done AFTER optimizer creation
        # but BEFORE optimizer state is loaded from checkpoint)
        if hasattr(self.precision_plugin, "prepare_optimizer"):
            LOGGER.info("Preparing optimizer with precision plugin")
            for optimizer in trainer.optimizers:
                self.precision_plugin.prepare_optimizer(optimizer, self.lightning_module)

        # Set compute dtype from precision plugin if the model was converted.
        # Use lightning_module to access the unwrapped LightningModule (not the DDP wrapper).
        if hasattr(self.precision_plugin, "_model_converted") and self.precision_plugin._model_converted:
            first_param = next(self.lightning_module.parameters())
            self.lightning_module.set_compute_dtype(first_param.dtype)

        self.shard_sizes = self._setup_shard_sizes(trainer)
        seed_rnd(model_comm_group_id, self.global_rank)

    def configure_ddp(self) -> None:
        """Configure DDP with custom gradient hooks."""
        self.register_parameter_hooks()
        super().configure_ddp()

        # Register fp32 gradient reduction hook if the precision plugin provides one
        # (e.g. bf16 training with fp32 gradient all-reduce).
        # ANEMOI_BF16_GRAD_REDUCE=1 keeps the all-reduce in bf16 (half the bytes, lower precision).
        bf16_grad_reduce = os.environ.get("ANEMOI_BF16_GRAD_REDUCE", "0") == "1"
        if bf16_grad_reduce:
            LOGGER.info("ANEMOI_BF16_GRAD_REDUCE=1: gradients are all-reduced in their parameter dtype")
        # ANEMOI_DDP_COMM_HOOK=noop: timing reference without any gradient reduction
        # ANEMOI_DDP_PROBE_DIR: record ready/done CUDA events of every bucket (diagnostics.callbacks.ddp_probe)
        comm_hook = os.environ.get("ANEMOI_DDP_COMM_HOOK", "")
        assert comm_hook in ("", "noop"), f"ANEMOI_DDP_COMM_HOOK must be unset or 'noop', got '{comm_hook}'"
        probe = os.environ.get("ANEMOI_DDP_PROBE_DIR", "")
        hook = None
        if comm_hook == "noop":
            LOGGER.warning("ANEMOI_DDP_COMM_HOOK=noop: gradients are NOT reduced (replicas and model shards diverge)")

            hook = noop_comm_hook
        elif hasattr(self.precision_plugin, "get_ddp_communication_hook") and not bf16_grad_reduce:
            hook = self.precision_plugin.get_ddp_communication_hook()
        elif probe:
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

            hook = allreduce_hook
        if hook is not None:
            if probe:
                from anemoi.training.diagnostics.callbacks.ddp_probe import wrap

                hook = wrap(hook)
            # self.model is the DDP-wrapped model after super().configure_ddp()
            self.model.register_comm_hook(state=self.model.process_group, hook=hook)
            LOGGER.info("Registered DDP comm hook %s", getattr(hook, "__name__", hook))

    def _setup_shard_sizes(self, trainer: pl.Trainer) -> dict:
        """Set up shard sizes for the dataloader.

        Parameters
        ----------
        trainer : pl.Trainer
            The PyTorch Lightning trainer.

        Returns
        -------
        dict
            A dictionary containing the shard sizes for each dataset.
        """
        # For training, the model is wrapped in DDP and the LightningModule is accessible via trainer.model.module
        # For evaluation, the model is not wrapped in DDP and the LightningModule is accessible via trainer.model
        model = getattr(trainer.model, "module", trainer.model)
        shard_sizes = model.shard_sizes
        assert shard_sizes is not None, "Shard shapes should be set after setup"
        return shard_sizes

    def register_parameter_hooks(self) -> None:
        """Register parameter hooks for gradient reduction."""
        register_gradient_scaling_hooks(
            self.model,
            self.model_comm_group_size,
            skip_grad_scaling=("trainable", "no_gradscaling"),
        )


class DDPGroupStrategy(BaseDDPStrategy):
    """Distributed Data Parallel strategy with group communication."""

    def _setup_communication_groups(self) -> int:
        """Set up model and reader communication groups.

        Returns
        -------
        int
            The model communication group ID for this rank.
        """
        model_layout = build_model_layout(
            world_size=self.world_size,
            global_rank=self.global_rank,
            model_comm_group_size=self.model_comm_group_size,
        )
        reader_layout = build_reader_layout(
            model_comm_group_ranks=model_layout.model_comm_group_ranks,
            model_comm_group_size=self.model_comm_group_size,
            read_group_size=self.read_group_size,
            model_comm_group_rank=model_layout.model_comm_group_rank,
            global_rank=self.global_rank,
        )
        model_comm_groups = create_model_process_groups(
            model_layout.model_comm_group_ranks,
            use_local_synchronization=self.use_local_synchronization,
        )
        reader_groups = create_reader_process_groups(
            reader_layout.reader_group_ranks,
            use_local_synchronization=self.use_local_synchronization,
        )
        model_comm_group = model_comm_groups[model_layout.model_comm_group_id]
        model_reader_groups = reader_groups[model_layout.model_comm_group_id]

        self.model.set_model_comm_group(
            model_comm_group,
            model_layout.model_comm_group_id,
            model_layout.model_comm_group_rank,
            model_layout.model_comm_num_groups,
            self.model_comm_group_size,
        )
        self.model.set_reader_groups(
            model_reader_groups,
            reader_layout.reader_group_id,
            reader_layout.reader_group_rank,
            reader_layout.reader_group_size,
        )

        LOGGER.debug(
            "Rank %d model_comm_group_id: %d model_comm_group: %s model_comm_group_rank: %d "
            "reader_group_id: %d reader_group: %s reader_group_rank: %d reader_group_root (global): %d",
            self.global_rank,
            model_layout.model_comm_group_id,
            str(model_layout.model_comm_group_ranks[model_layout.model_comm_group_id]),
            model_layout.model_comm_group_rank,
            reader_layout.reader_group_id,
            reader_layout.reader_group_ranks[model_layout.model_comm_group_id, reader_layout.reader_group_id],
            reader_layout.reader_group_rank,
            reader_layout.reader_group_root,
        )

        return model_layout.model_comm_group_id

    def process_dataloader(self, dataloader: torch.utils.data.DataLoader) -> torch.utils.data.DataLoader:
        """Pass communication group information to the dataloader for distributed training.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            Dataloader to process.

        Returns
        -------
        torch.utils.data.DataLoader
            Processed dataloader.

        """
        dataloader = super().process_dataloader(dataloader)

        # pass model and reader group information to the dataloaders dataset
        model_comm_group_id, model_comm_group_rank, model_comm_num_groups = get_my_model_comm_group(
            self.model_comm_group_size,
            self.global_rank,
            self.world_size,
        )
        _, reader_group_rank, _, _ = get_my_reader_group(
            model_comm_group_rank,
            self.read_group_size,
            self.global_rank,
        )

        dataloader.dataset.set_comm_group_info(
            self.global_rank,
            model_comm_group_id,
            model_comm_group_rank,
            model_comm_num_groups,
            reader_group_rank,
            self.read_group_size,
            self.shard_sizes,
        )

        return dataloader


class DDPEnsGroupStrategy(BaseDDPStrategy):
    """Distributed Data Parallel strategy with group communication for ensembles."""

    def __init__(
        self,
        num_gpus_per_model: int,
        num_gpus_per_ensemble: int,
        read_group_size: int,
        use_local_synchronization: bool = True,
        **kwargs,
    ) -> None:
        """Initialize the distributed strategy.

        Parameters
        ----------
        num_gpus_per_model : int
            Number of GPUs per model to shard over.
        read_group_size : int
            Number of GPUs per reader group.
        use_local_synchronization : bool, optional
            Use synchronization local to the group when creating process groups.
        **kwargs : dict
            Additional keyword arguments.

        """
        super().__init__(
            num_gpus_per_model=num_gpus_per_model,
            read_group_size=read_group_size,
            use_local_synchronization=use_local_synchronization,
            **kwargs,
        )
        self.ens_comm_group_size = num_gpus_per_ensemble

    def register_parameter_hooks(self) -> None:
        """Compensate DDP averaging across model and ensemble shards."""
        super().register_parameter_hooks()
        # We need to compensate for ensemble sharding because every parameter sees only local ensemble members
        register_gradient_scaling_hooks(self.model, self.ens_comm_subgroup_size)

    def _setup_communication_groups(self) -> int:
        """Set up model, reader, and ensemble communication groups.

        Returns
        -------
        int
            The model communication group ID for this rank.
        """
        model_layout = build_model_layout(
            world_size=self.world_size,
            global_rank=self.global_rank,
            model_comm_group_size=self.model_comm_group_size,
        )
        reader_layout = build_reader_layout(
            model_comm_group_ranks=model_layout.model_comm_group_ranks,
            model_comm_group_size=self.model_comm_group_size,
            read_group_size=self.read_group_size,
            model_comm_group_rank=model_layout.model_comm_group_rank,
            global_rank=self.global_rank,
        )
        model_comm_groups = create_model_process_groups(
            model_layout.model_comm_group_ranks,
            use_local_synchronization=self.use_local_synchronization,
        )
        reader_groups = create_reader_process_groups(
            reader_layout.reader_group_ranks,
            use_local_synchronization=self.use_local_synchronization,
        )
        model_comm_group = model_comm_groups[model_layout.model_comm_group_id]
        model_reader_groups = reader_groups[model_layout.model_comm_group_id]

        self.model.set_model_comm_group(
            model_comm_group,
            model_layout.model_comm_group_id,
            model_layout.model_comm_group_rank,
            model_layout.model_comm_num_groups,
            self.model_comm_group_size,
        )
        self.model.set_reader_groups(
            model_reader_groups,
            reader_layout.reader_group_id,
            reader_layout.reader_group_rank,
            reader_layout.reader_group_size,
        )

        LOGGER.info(
            "Rank %d model_comm_group_id: %d model_comm_group: %s "
            "model_comm_group_rank: %d model_comm_group.size(): %d "
            "reader_group_id: %d reader_group: %s reader_group_rank: %d "
            "reader_group_root (global): %d "
            "model_reader_groups: %s reader_groups: %s",
            self.global_rank,
            model_layout.model_comm_group_id,
            str(model_layout.model_comm_group_ranks[model_layout.model_comm_group_id]),
            model_layout.model_comm_group_rank,
            model_comm_group.size(),
            reader_layout.reader_group_id,
            reader_layout.reader_group_ranks[model_layout.model_comm_group_id, reader_layout.reader_group_id],
            reader_layout.reader_group_rank,
            reader_layout.reader_group_root,
            model_reader_groups,
            reader_groups,
        )

        ensemble_layout = build_ensemble_layout(
            world_size=self.world_size,
            global_rank=self.global_rank,
            ens_comm_group_size=self.ens_comm_group_size,
            model_comm_group_size=self.model_comm_group_size,
            model_comm_group_rank=model_layout.model_comm_group_rank,
        )
        self.ens_comm_subgroup_size = ensemble_layout.ens_comm_subgroup_size
        ensemble_groups = create_ensemble_process_groups(
            ensemble_layout,
            use_local_synchronization=self.use_local_synchronization,
        )

        self.model.set_ens_comm_group(
            ensemble_groups.ens_comm_group,
            ensemble_layout.ens_comm_group_id,
            ensemble_layout.ens_comm_group_rank,
            ensemble_layout.ens_comm_num_groups,
            self.ens_comm_group_size,
        )
        self.model.set_ens_comm_subgroup(
            ensemble_groups.ens_comm_subgroup,
            ensemble_layout.ens_comm_subgroup_id,
            ensemble_layout.ens_comm_subgroup_rank,
            ensemble_layout.ens_comm_num_subgroups,
            ensemble_layout.ens_comm_subgroup_size,
        )

        LOGGER.info(
            "Rank %d ens_comm_group_id: %d ens_comm_group: %s ens_comm_group_rank: %d "
            "ens_comm_group_size: %d ens_comm_group.size(): %d ens_comm_subgroup_id: %d "
            "ens_comm_subgroup: %s ens_comm_subgroup_rank: %d ens_comm_subgroup.size(): %d ",
            self.global_rank,
            ensemble_layout.ens_comm_group_id,
            str(ensemble_layout.ens_comm_group_ranks[ensemble_layout.ens_comm_group_id]),
            ensemble_layout.ens_comm_group_rank,
            self.ens_comm_group_size,
            ensemble_groups.ens_comm_group.size(),
            ensemble_layout.ens_comm_subgroup_id,
            str(ensemble_layout.ens_comm_subgroup_ranks[ensemble_layout.ens_comm_subgroup_id]),
            ensemble_layout.ens_comm_subgroup_rank,
            ensemble_layout.ens_comm_subgroup_size,
        )

        return model_layout.model_comm_group_id

    def process_dataloader(self, dataloader: torch.utils.data.DataLoader) -> torch.utils.data.DataLoader:
        """Pass communication group information to the dataloader for distributed training.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            Dataloader to process.

        Returns
        -------
        torch.utils.data.DataLoader
            Processed dataloader.

        """
        dataloader = super().process_dataloader(dataloader)

        # pass model and reader group information to the dataloaders dataset
        model_comm_group_id, model_comm_group_rank, model_comm_num_groups = get_my_model_comm_group(
            self.model_comm_group_size,
            self.global_rank,
            self.world_size,
        )
        _, reader_group_rank, _, _ = get_my_reader_group(
            model_comm_group_rank,
            self.read_group_size,
            self.global_rank,
        )
        ens_comm_group_id, ens_comm_group_rank, ens_comm_num_groups = get_my_ensemble_comm_group(
            self.ens_comm_group_size,
            self.global_rank,
            self.world_size,
        )

        dataloader.dataset.set_comm_group_info(
            self.global_rank,
            model_comm_group_id,
            model_comm_group_rank,
            model_comm_num_groups,
            reader_group_rank,
            self.read_group_size,
            self.shard_sizes,
        )

        dataloader.dataset.set_ens_comm_group_info(
            ens_comm_group_id,
            ens_comm_group_rank,
            ens_comm_num_groups,
        )

        return dataloader
