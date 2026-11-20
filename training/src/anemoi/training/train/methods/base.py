# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

import logging
import re
from abc import ABC
from abc import abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from timm.scheduler.scheduler import Scheduler as TimmScheduler
from torch_geometric.data import HeteroData

from anemoi.graphs.projection_helpers import DEFAULT_DATASET_NAME
from anemoi.graphs.projection_helpers import uses_fused_dataset_graph
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.balanced_partition import get_partition_range
from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.interface import AnemoiModelInterface
from anemoi.models.utils.config import get_multiple_datasets_config
from anemoi.training.checkpoint.loading.base import apply_checkpoint_corrections
from anemoi.training.checkpoint.loading.base import extract_checkpoint_variables_metadata
from anemoi.training.checkpoint.loading.base import preserve_anemoi_metadata
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.loss import get_metric_ranges
from anemoi.training.losses.scaler_tensor import TENSOR_SPEC
from anemoi.training.losses.scaler_tensor import LossScaler
from anemoi.training.losses.scalers import create_scalers
from anemoi.training.losses.scalers.base_scaler import AvailableCallbacks
from anemoi.training.losses.scalers.base_scaler import BaseScaler
from anemoi.training.losses.scalers.base_scaler import BaseUpdatingScaler
from anemoi.training.losses.utils import check_loss_tree_variable_units
from anemoi.training.losses.utils import print_variable_scaling
from anemoi.training.train.step_output import TrainingStepOutput
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.masks import build_output_masks
from anemoi.training.utils.resolve_config import is_container
from anemoi.training.utils.resolve_config import is_mapping
from anemoi.training.utils.resolve_config import is_sequence
from anemoi.training.utils.seeding import SeedContext
from anemoi.training.utils.seeding import choose_base_seed
from anemoi.training.utils.seeding import derive_seed
from anemoi.training.utils.seeding import get_base_seed
from anemoi.training.utils.seeding import seed_random_generators
from anemoi.training.utils.seeding import set_base_seed
from anemoi.training.utils.variables_metadata import ExtractVariableGroupAndLevel

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pytorch_lightning.utilities.types import LRSchedulerTypeUnion
    from pytorch_lightning.utilities.types import OptimizerLRScheduler
    from torch.distributed.distributed_c10d import ProcessGroup

    from anemoi.models.data_indices.collection import IndexCollection
    from anemoi.training.schemas.base_schema import BaseSchema
    from anemoi.training.tasks.base import BaseTask
    from anemoi.training.utils.index_space import IndexSpace

LOGGER = logging.getLogger(__name__)


def validation_metric_keys(metric: torch.nn.Module) -> list[str] | None:
    """Metric keys a validation metric restricts its logging to (None: every metric range)."""
    return getattr(getattr(metric, "loss", metric), "metric_keys", None)


# helpers for building the loss config
def resolve_subgrid_node(node: object, output_mask: object, dataset_name: str) -> None:
    """Recursively replace ``subgrid: output_mask`` placeholders with the mask tuple."""
    if is_mapping(node):
        for k, v in node.items():
            if is_container(v) and not isinstance(v, str):
                resolve_subgrid_node(v, output_mask, dataset_name)
            elif (k, v) == ("subgrid", "output_mask"):
                node[k] = output_mask.as_tuple()
                LOGGER.info("Resolved subgrid for dataset '%s' to output_mask as tuple: %s", dataset_name, node[k])
    elif is_sequence(node) and not isinstance(node, str):
        for item in node:
            resolve_subgrid_node(item, output_mask, dataset_name)


def resolve_subgrid(config: Mapping, output_mask: Mapping) -> None:
    """Resolve ``subgrid: output_mask`` placeholders for every dataset in ``config``."""
    for dataset_name, dataset_config in config.items():
        if dataset_config is not None:
            resolve_subgrid_node(dataset_config, output_mask[dataset_name], dataset_name)


class BaseTrainingModule(pl.LightningModule, ABC):
    """Abstract base class for Anemoi GNN forecasters using PyTorch Lightning.

    This class encapsulates the shared functionality for distributed training,
    scaling, and evaluation of graph-based neural network models across multiple GPUs and nodes.
    It provides hooks for defining losses, metrics, optimizers, and distributed sharding strategies.

    Key Features
    ------------
    - Supports model and data parallelism through model and reader process groups.
    - Handles graph data via `torch_geometric.data.HeteroData` format.
    - Supports sharded input batches and reconstruction via `allgather`.
    - Integrates modular loss and metric functions with support for variable scaling.
    - Enables deferred creation of variable scalers post-model instantiation.
    - Fully compatible with PyTorch Lightning training and validation loops.

    Subclass Responsibilities
    -------------------------
    Child classes must implement the `_step` method, which defines the forward and loss computation
    for training and validation steps.

    Parameters
    ----------
    config : BaseSchema
        Configuration object defining all parameters.
    task : BaseTask
        Training task that defines the prediction workflow.
    graph_data : HeteroData
        Graph-structured input data containing node and edge features, keyed by dataset name.
    statistics : dict
        Dictionary of training statistics (mean, std, etc.) used for normalization.
    statistics_tendencies : dict
        Statistics related to tendencies (if used).
    data_indices : dict[str, IndexCollection]
        Maps feature names to index ranges used for training and loss functions.
    metadata : dict
        Dictionary with metadata such as dataset provenance and variable descriptions.
    supporting_arrays : dict
        Numpy arrays (e.g., topography, masks) needed during inference and stored in checkpoints.

    Attributes
    ----------
    model : AnemoiModelInterface
        Wrapper for the underlying GNN model and its pre/post-processing logic.
    loss : BaseLoss
        Training loss function, optionally supporting variable scaling and sharding.
    metrics : dict[str, BaseLoss | Callable]
        Dictionary of validation metrics (often loss-style) computed during evaluation.
    scalers : dict
        Variable-wise scaling functions (e.g., standardization).
    val_metric_ranges : dict
        Mapping of variable groups for which to calculate validation metrics.
    output_mask : nn.Module
        Masking module that filters outputs during inference.
    n_step_input : int
        Number of input timesteps provided to the model.
    n_step_output : int
        Number of output timesteps predicted by the model.
    keep_batch_sharded : bool
        Whether to keep input batches split across GPUs instead of gathering them.

    Distributed Training
    --------------------
    The module can be configured to work in multi-node, multi-GPU environments with support for:
    - Custom communication groups for model and reader parallelism
    - Sharded input and output tensors
    - Support for `ZeroRedundancyOptimizer` and learning rate warmup

    Notes
    -----
    - This class should not be used directly. Subclass it and override `_step`.

    See Also
    --------
    - `AnemoiModelInterface`
    - `BaseLoss`
    - `IndexCollection`
    - `CosineLRScheduler`
    - `create_scalers`, `LossScaler`

    """

    def __init__(
        self,
        *,
        config: BaseSchema,
        task: BaseTask,
        graph_data: dict[str, HeteroData],
        statistics: dict,
        statistics_tendencies: dict,
        data_indices: dict[str, IndexCollection],
        metadata: dict,
        supporting_arrays: dict,
    ) -> None:
        """Initialize graph neural network forecaster.

        Parameters
        ----------
        config : DictConfig
            Job configuration
        task : BaseTask
            Training task.
        graph_data : HeteroData
            Graph objects keyed by dataset name
        statistics : dict
            Statistics of the training data
        statistics_tendencies : dict
            Statistics of data tendencies.
        data_indices : dict[str, IndexCollection]
            Indices of the training data,
        metadata : dict
            Provenance information
        supporting_arrays : dict
            Supporting NumPy arrays to store in the checkpoint

        """
        super().__init__()
        self.task = task

        assert isinstance(graph_data, HeteroData), "graph_data must be a HeteroData object"
        assert isinstance(data_indices, dict), "data_indices must be a dict keyed by dataset name"

        graph_data = graph_data.to(self.device)
        self.dataset_names = list(data_indices.keys())

        # Create output_mask dictionary for each dataset
        self.output_mask = build_output_masks(get_multiple_datasets_config(config.model.output_mask), graph_data)

        # Handle supporting_arrays merge with all output masks
        combined_supporting_arrays = supporting_arrays.copy()
        for dataset_name, mask in self.output_mask.items():
            combined_supporting_arrays[dataset_name].update(mask.supporting_arrays)

        self.n_step_input = self.task.num_input_timesteps
        self.n_step_output = self.task.num_output_timesteps

        self.model = AnemoiModelInterface(
            statistics=statistics,
            statistics_tendencies=statistics_tendencies,
            data_indices=data_indices,
            metadata=metadata,
            n_step_input=self.n_step_input,
            n_step_output=self.n_step_output,
            supporting_arrays=combined_supporting_arrays,
            graph_data=graph_data,
            config=config,
        )
        self.config = config

        self.data_indices = data_indices
        self._check_bounding_normalisers()

        self.save_hyperparameters(
            ignore=list(config.diagnostics.checkpoint.exclude_hyperparameters),
        )

        self.statistics_tendencies = statistics_tendencies

        # Initialize components for multi-dataset
        self.target_dataset_names = []  # list of dataset names used for loss computation
        self.scalers = {}  # dict of dict of tensors
        self.updating_scalars = {}  # dict of dict of objects
        self.val_metric_ranges = {}  # dict of dict of lists
        self._scaling_values_log = {}  # dict of dict[str, float]
        self.loss = torch.nn.ModuleDict()
        self.metrics = torch.nn.ModuleDict()

        dataset_variable_groups = get_multiple_datasets_config(self.config.training.variable_groups)
        loss_configs = self._build_loss_configs()

        scalers_configs = get_multiple_datasets_config(config.training.scalers)
        val_metrics_configs = get_multiple_datasets_config(config.training.validation_metrics)
        metrics_to_log = get_multiple_datasets_config(config.training.metrics)
        for dataset_name in self.dataset_names:
            if dataset_name not in loss_configs or loss_configs[dataset_name] is None:
                LOGGER.warning("Dataset %s is skipped for loss & metric computation.", dataset_name)
                continue

            self.target_dataset_names.append(dataset_name)

            fused = uses_fused_dataset_graph(graph_data, self.dataset_names)
            data_node_name = dataset_name if fused else DEFAULT_DATASET_NAME

            # Create dataset-specific metadata extractor
            metadata_extractor = ExtractVariableGroupAndLevel(
                variable_groups=dataset_variable_groups[dataset_name],
                metadata_variables=metadata["dataset"][dataset_name].get("variables_metadata"),
            )

            dataset_scalers, dataset_updating_scalars = create_scalers(
                scalers_configs[dataset_name],
                data_indices=data_indices[dataset_name],
                task=self.task,
                graph_data=graph_data,
                statistics=statistics[dataset_name],
                statistics_tendencies=(
                    statistics_tendencies[dataset_name] if statistics_tendencies is not None else None
                ),
                metadata_extractor=metadata_extractor,
                nodes_name=dataset_name,
                output_mask=self.output_mask[dataset_name],
            )
            self.scalers[dataset_name] = dataset_scalers
            self.updating_scalars[dataset_name] = dataset_updating_scalars

            self.val_metric_ranges[dataset_name] = get_metric_ranges(
                metadata_extractor,
                output_data_indices=data_indices[dataset_name].model.output,
                metrics_to_log=metrics_to_log[dataset_name],
            )

            self.loss[dataset_name] = get_loss_function(
                loss_configs[dataset_name],
                dataset_scalers,
                data_indices[dataset_name],
                graph_data=graph_data,
                data_node_name=data_node_name,
                normalizer=self._dataset_normalizer(dataset_name),
            )

            # Check unit compatibility between predicted and target variables
            ds_variables_metadata = metadata["dataset"][dataset_name].get("variables_metadata")
            check_loss_tree_variable_units(self.loss[dataset_name], ds_variables_metadata)

            self.metrics[dataset_name] = self._build_metrics_for_dataset(
                val_metrics_configs[dataset_name],
                scalers=dataset_scalers,
                data_indices=data_indices[dataset_name],
                graph_data=graph_data,
                data_node_name=data_node_name,
                normalizer=self._dataset_normalizer(dataset_name),
            )
            self._check_metric_keys(self.metrics[dataset_name], self.val_metric_ranges[dataset_name])
            self._initialise_updating_scalers(
                scalers=dataset_scalers,
                updating_scalers=dataset_updating_scalars,
                loss_obj=self.loss[dataset_name],
                metrics_dict=self.metrics[dataset_name],
            )
            self._scaling_values_log[dataset_name] = print_variable_scaling(
                self.loss[dataset_name],
                data_indices[dataset_name],
            )

        # Stateless, so it can be switched on or off when resuming from a checkpoint.
        self.loss_gradient_scaler = LossScaler.from_config(config.training.loss_gradient_scaling)
        LOGGER.info("Loss gradient scaling: %s", self.loss_gradient_scaler or "disabled")

        self.is_first_step = True

        LOGGER.info("GraphModule with n_step_input=%s and n_step_output=%s", self.n_step_input, self.n_step_output)
        self.effective_lr = (
            config.system.hardware.num_nodes
            * config.system.hardware.num_gpus_per_node
            * config.training.optimization.lr
            / config.system.hardware.num_gpus_per_model
        )
        self.model_comm_group = None
        self.reader_groups = None

        reader_group_size = self.config.dataloader.read_group_size

        self._validate_spatial_processor_target_grid(graph_data)

        self.shard_sizes = {}
        for dataset_name in self.dataset_names:
            if dataset_name in self.model.spatial_pre_processors:
                # Readers deliver the un-projected grid, so shard over the projector's source grid.
                grid_size = self.model.spatial_pre_processors[dataset_name].input_grid_size
            else:
                grid_size = graph_data[dataset_name].num_nodes  # TODO(Mario): Replace by dataset.grid_size
            self.shard_sizes[dataset_name] = get_balanced_partition_sizes(grid_size, reader_group_size)

        self.grid_dim = -2

        # check sharding support
        self.keep_batch_sharded = self.config.model.keep_batch_sharded
        read_group_supports_sharding = reader_group_size == self.config.system.hardware.num_gpus_per_model
        assert read_group_supports_sharding or not self.keep_batch_sharded, (
            f"Reader group size {reader_group_size} does not match the number of GPUs per model "
            f"{self.config.system.hardware.num_gpus_per_model}, but `model.keep_batch_sharded=True` was set. ",
            "Please set `model.keep_batch_sharded=False` or set `dataloader.read_group_size` ="
            "`hardware.num_gpus_per_model`.",
        )

        # set flag if loss and metrics support sharding
        self._check_sharding_support()

        LOGGER.debug("n_step_input: %d", self.n_step_input)

        # lazy init model and reader group info, will be set by the DDPGroupStrategy:
        self.model_comm_group_id = 0
        self.model_comm_group_rank = 0
        self.model_comm_num_groups = 1
        self.model_comm_group_size = 1

        self.reader_group_id = 0
        self.reader_group_rank = 0
        self.reader_group_size = 1

        self.grid_shard_sizes = dict.fromkeys(self.dataset_names, None)
        self.grid_shard_slice = dict.fromkeys(self.dataset_names, None)

    @property
    def plot_adapter(self) -> Any:
        """Single entry point for diagnostics plot callbacks (replaces 5 small methods)."""
        return self.task._plot_adapter

    def _get_loss_name(self) -> str:
        """Get the loss name for multi-dataset cases."""
        # For multi-dataset, use a generic name or combine dataset names
        return "multi_dataset"

    def _check_sharding_support(self) -> None:
        self.loss_supports_sharding = all(
            getattr(leaf, "supports_sharding", False) for loss in self.loss.values() for leaf in loss.iter_leaf_losses()
        )
        self.metrics_support_sharding = all(
            getattr(metric, "supports_sharding", False)
            for dataset_metrics in self.metrics.values()
            for metric in dataset_metrics.values()
        )
        if not self.loss_supports_sharding and self.keep_batch_sharded:
            unsupported_losses = [
                type(leaf).__name__
                for loss in self.loss.values()
                for leaf in loss.iter_leaf_losses()
                if not getattr(leaf, "supports_sharding", False)
            ]
            LOGGER.warning(
                "Some loss functions do not support sharding: %s. "
                "This may lead to increased memory usage and slower training.",
                ", ".join(unsupported_losses),
            )
        if not self.metrics_support_sharding and self.keep_batch_sharded:
            unsupported_metrics = [
                f"{dataset_name}.{metric_name}"
                for dataset_name, dataset_metrics in self.metrics.items()
                for metric_name, metric in dataset_metrics.items()
                if not getattr(metric, "supports_sharding", False)
            ]
            LOGGER.warning(
                "Some validation metrics do not support sharding: %s. "
                "This may lead to increased memory usage and slower training.",
                ", ".join(unsupported_metrics),
            )

    @cached_property
    def logger_enabled(self) -> bool:
        return self.trainer.logger is not None

    def _build_metrics_for_dataset(
        self,
        validation_metrics_configs: dict,
        scalers: dict,
        data_indices: IndexCollection,
        graph_data: object | None = None,
        data_node_name: str = DEFAULT_DATASET_NAME,
        normalizer: torch.nn.Module | None = None,
    ) -> torch.nn.ModuleDict:
        return torch.nn.ModuleDict(
            {
                metric_name: get_loss_function(
                    val_metric_config,
                    scalers=scalers,
                    data_indices=data_indices,
                    graph_data=graph_data,
                    data_node_name=data_node_name,
                    normalizer=normalizer,
                )
                for metric_name, val_metric_config in validation_metrics_configs.items()
            },
        )

    def _check_metric_keys(self, metrics: torch.nn.ModuleDict, metric_ranges: dict) -> None:
        """Fail at build time if a metric asks for metric keys that are never computed."""
        for metric_name, metric in metrics.items():
            keys = validation_metric_keys(metric)
            missing = sorted(set(keys or []) - set(metric_ranges))
            if missing:
                msg = (
                    f"Validation metric {metric_name!r}: metric_keys {missing} are not metric ranges. Use variable "
                    f"names listed in training.metrics, or group keys such as {sorted(metric_ranges)[:5]}."
                )
                raise ValueError(msg)

    def _check_bounding_normalisers(self) -> None:
        """Fail loudly if a bounding restates a normalisation method the data normaliser does not use.

        Boundings only receive dataset statistics, so layers that denormalise internally
        (e.g. ``HydrostaticGeopotential``) restate the per-variable method in their config
        and expose it as ``normalizer_methods``. A silent mismatch would produce a wrong but
        plausible-looking physical column.
        """
        boundings = getattr(getattr(self.model, "model", None), "boundings", None)
        if boundings is None:
            return
        for dataset_name, dataset_boundings in boundings.items():
            normalizer = self._dataset_normalizer(dataset_name)
            for bounding in dataset_boundings:
                restated = getattr(bounding, "normalizer_methods", None)
                if not restated:
                    continue
                if normalizer is None:
                    msg = (
                        f"{type(bounding).__name__} restates normaliser methods "
                        f"but dataset {dataset_name!r} has no normaliser"
                    )
                    raise ValueError(msg)
                actual = {name: normalizer.methods.get(name, normalizer.default) for name in restated}
                mismatch = {name: (restated[name], actual[name]) for name in restated if restated[name] != actual[name]}
                if mismatch:
                    msg = (
                        f"{type(bounding).__name__} for dataset {dataset_name!r} restates normaliser methods that "
                        f"differ from the data normaliser (variable: (bounding, data)): {mismatch}"
                    )
                    raise ValueError(msg)

    def _dataset_normalizer(self, dataset_name: str) -> torch.nn.Module | None:
        """Return the input normaliser of a dataset's pre-processors, if any.

        Losses declaring ``LossFactoryContextKey.NORMALIZER`` use its affine
        ``_norm_mul``/``_norm_add`` buffers (DATA_FULL variable axis) to evaluate
        physical-space operators on normalised predictions.
        """
        pre_processors = getattr(getattr(self, "model", None), "pre_processors", None)
        if pre_processors is None or dataset_name not in pre_processors:
            return None
        processors = getattr(pre_processors[dataset_name], "processors", {})
        for processor in processors.values():
            if hasattr(processor, "_norm_mul") and hasattr(processor, "_norm_add"):
                return processor
        return None

    def forward(self, x: dict[str, torch.Tensor], **kwargs) -> dict[str, torch.Tensor]:
        """Forward method.

        This method calls the model's forward method with the appropriate
        communication group and sharding information.
        """
        return self.model(
            x,
            model_comm_group=self.model_comm_group,
            grid_shard_sizes=self.grid_shard_sizes,
            **kwargs,
        )

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["task_state"] = self.task.training_runtime_state_dict()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # The task's training runtime state (e.g. rollout step) is resume state the
        # checkpoint pipeline does not apply, so restore it here.
        self.task.load_training_runtime_state_dict(checkpoint.get("task_state", {}))

        # A resume is loaded once, by Trainer.fit(ckpt_path=), which calls this hook
        # on the dict it is about to load: this is the only place the corrections can
        # run for it (the pipeline resolves the file and loads nothing). Lightning
        # holds a reference to this dict, so a replacement (a migration may return a
        # new object) is written back in place rather than rebound.
        trainer = getattr(self, "_trainer", None)
        corrected = apply_checkpoint_corrections(checkpoint, self, self.config)
        if corrected is not checkpoint:
            checkpoint.clear()
            checkpoint.update(corrected)

        # Checkpoint conversion loads the module without creating a Trainer; only a
        # training run that continues from the checkpoint takes over its seed.
        if trainer is not None:
            self._restore_base_seed(checkpoint)

        # Anemoi constructs the task and datasets from the config before Lightning
        # restores their checkpoint state. Now that the checkpoint rollout is restored,
        # update any constructed datasets so workers load the required input and target
        # time steps. Checkpoint conversion creates no datamodule either, so only
        # synchronize if a datamodule is attached.
        if trainer is not None and trainer.datamodule is not None:
            trainer.datamodule.sync_dataset_state()

        preserve_anemoi_metadata(self, checkpoint)
        extract_checkpoint_variables_metadata(self, checkpoint)

    def _restore_base_seed(self, checkpoint: dict) -> None:
        """Continue with the checkpoint's base seed, unless ``training.seed`` sets one.

        The chosen seed replaces the one picked at start-up, before the data order and
        the random numbers of the training steps are derived from it. It also goes into
        the run metadata, together with the trainer seed derived from it, so that the
        checkpoints of this run store the seed it trains with.
        """
        checkpoint_seed = checkpoint["hyper_parameters"]["metadata"].get("base_seed")
        if checkpoint_seed is None:
            # Checkpoints from older versions store no base seed. The run keeps the seed it
            # started with, which all ranks already share.
            LOGGER.warning(
                "The checkpoint stores no base seed; training continues with base seed %d, "
                "and the run does not continue exactly.",
                get_base_seed(),
            )
            return

        base_seed = choose_base_seed(self.config.training.seed, checkpoint_seed)
        set_base_seed(base_seed)
        LOGGER.info("Training continues with base seed %d", base_seed)

        trainer_seed = derive_seed(base_seed, SeedContext.TRAINER)
        metadata = self.hparams["metadata"]
        for entry in (metadata, metadata["metadata_inference"]):
            entry["base_seed"] = base_seed
            entry["seed"] = trainer_seed

    def _update_scaler_for_dataset(
        self,
        name: str,
        scaler_builder: BaseScaler,
        callback: AvailableCallbacks,
        loss_obj: torch.nn.Module,
        metrics_dict: dict,
        dataset_name: str,
    ) -> None:
        """Update a single scaler for loss and metrics objects."""
        kwargs = {"model": self.model, "dataset_name": dataset_name}

        scaler = scaler_builder.update_scaling_values(callback, **kwargs)
        if scaler is None:  # If scaler is None, no update to be applied
            return

        self._apply_scaler_update(name, scaler[1], loss_obj, metrics_dict)

    @classmethod
    def _initialise_updating_scalers(
        cls,
        scalers: dict[str, TENSOR_SPEC],
        updating_scalers: dict[str, BaseUpdatingScaler],
        loss_obj: torch.nn.Module,
        metrics_dict: dict[str, torch.nn.Module],
    ) -> None:
        """Move updating scalers into runtime storage before training starts."""
        for name in updating_scalers:
            cls._apply_scaler_update(name, scalers[name][1], loss_obj, metrics_dict)

    @classmethod
    def _apply_scaler_update(
        cls,
        name: str,
        scaler: torch.Tensor,
        loss_obj: torch.nn.Module,
        metrics_dict: dict[str, torch.nn.Module],
    ) -> None:
        """Apply one updating scaler to every loss or metric that uses it."""
        if cls._can_update_scaler(loss_obj, name):
            loss_obj.update_scaler(scaler=scaler, name=name)

        for metric in metrics_dict.values():
            if cls._can_update_scaler(metric, name):
                metric.update_scaler(scaler=scaler, name=name)

    @staticmethod
    def _can_update_scaler(loss_or_metric: torch.nn.Module, scaler_name: str) -> bool:
        """Whether a module can update a scaler with this name.

        Standard losses/metrics expose a ``scaler`` container, while composite losses
        (e.g., ``CombinedLoss``) intentionally remove this attribute and route updates
        through their ``update_scaler`` implementation.
        """
        if not hasattr(loss_or_metric, "update_scaler"):
            return False

        scaler = getattr(loss_or_metric, "scaler", None)
        if scaler is None:
            return True

        return scaler_name in scaler

    def update_scalers(self, callback: AvailableCallbacks) -> None:
        """Update scalers, calling the defined function on them, updating if not None."""
        # Multi-dataset case: {'dataset_a': {'nan_mask_weights': scaler, ...}, 'dataset_b': {...}}
        for dataset_name, dataset_scalers in self.updating_scalars.items():
            for name, scaler_builder in dataset_scalers.items():
                self._update_scaler_for_dataset(
                    name,
                    scaler_builder,
                    callback,
                    self.loss[dataset_name],
                    self.metrics[dataset_name],
                    dataset_name=dataset_name,
                )

    def set_model_comm_group(
        self,
        model_comm_group: ProcessGroup,
        model_comm_group_id: int,
        model_comm_group_rank: int,
        model_comm_num_groups: int,
        model_comm_group_size: int,
    ) -> None:
        self.model_comm_group = model_comm_group
        self.model_comm_group_id = model_comm_group_id
        self.model_comm_group_rank = model_comm_group_rank
        self.model_comm_num_groups = model_comm_num_groups
        self.model_comm_group_size = model_comm_group_size

    def set_reader_groups(
        self,
        reader_groups: list[ProcessGroup],
        reader_group_id: int,
        reader_group_rank: int,
        reader_group_size: int,
    ) -> None:
        self.reader_groups = reader_groups
        self.reader_group_id = reader_group_id
        self.reader_group_rank = reader_group_rank
        self.reader_group_size = reader_group_size

    def _prepare_tensors_for_loss(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        dataset_name: str,
        validation_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, slice | None]:
        """Prepare tensors for loss computation, handling sharding if necessary.

        Parameters
        ----------
        y_pred : torch.Tensor
            Predicted values
        y : torch.Tensor
            Target values
        dataset_name : str
            Dataset being processed.
        validation_mode : bool
            Whether in validation mode

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, slice | None]
            Prepared y_pred, y, and grid_shard_slice
        """
        # Handle multi-dataset case for grid shard slice and sizes
        grid_shard_slice = self.grid_shard_slice[dataset_name]
        grid_shard_sizes = self.grid_shard_sizes[dataset_name]

        is_sharded = grid_shard_slice is not None

        sharding_supported = (self.loss_supports_sharding) and (  # loss calculated in training and validation mode
            self.metrics_support_sharding or not validation_mode
        )

        if is_sharded and not sharding_supported:  # gather tensors if loss or metrics do not support sharding
            y_pred_full = gather_tensor(torch.clone(y_pred), self.grid_dim, grid_shard_sizes, self.model_comm_group)
            y_full = gather_tensor(torch.clone(y), self.grid_dim, grid_shard_sizes, self.model_comm_group)
            final_grid_shard_slice = None
        else:
            y_pred_full, y_full = y_pred, y
            final_grid_shard_slice = grid_shard_slice

        return y_pred_full, y_full, final_grid_shard_slice

    def _compute_loss(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        grid_shard_slice: slice | None = None,
        dataset_name: str | None = None,
        pred_layout: IndexSpace | str | None = None,
        target_layout: IndexSpace | str | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        """Compute the loss function.

        Parameters
        ----------
        y_pred : torch.Tensor
            Predicted values
        y : torch.Tensor
            Target values
        grid_shard_slice : slice | None
            Grid shard slice for distributed training
        dataset_name : str
            Dataset name for multi-dataset scenarios
        pred_layout : IndexSpace | str | None
            Variable layout of the predictions.
        target_layout : IndexSpace | str | None
            Variable layout of the targets.
        **_kwargs
            Additional arguments

        Returns
        -------
        torch.Tensor
            Computed loss
        """
        loss = self.loss[dataset_name]
        loss_kwargs = {
            "grid_shard_slice": grid_shard_slice,
            "group": self.model_comm_group,
        }
        if pred_layout is not None:
            loss_kwargs["pred_layout"] = pred_layout
        if target_layout is not None:
            loss_kwargs["target_layout"] = target_layout
        if "reference" in _kwargs:
            # Residual base for increment losses (SpectralIncrementSmoothnessLoss); other losses ignore it.
            loss_kwargs["reference"] = _kwargs["reference"]
        if getattr(loss, "needs_shard_layout_info", False):
            # grid_shard_sizes must stay consistent with grid_shard_slice: if the tensors were
            # gathered to the full grid (grid_shard_slice is None), the loss must be told it is
            # not sharded, otherwise it would re-shard an already-full tensor. See _prepare_tensors_for_loss.
            loss_kwargs.update(
                grid_dim=self.grid_dim,
                grid_shard_sizes=self.grid_shard_sizes[dataset_name] if grid_shard_slice is not None else None,
            )

        if self.loss_gradient_scaler is not None and y_pred.requires_grad:
            # Reduce the gradient norms over the model group only if the grid is still sharded here.
            y_pred = self.loss_gradient_scaler(
                y_pred,
                group=self.model_comm_group if grid_shard_slice is not None else None,
            )

        return loss(y_pred, y, **loss_kwargs)

    def _compute_metrics(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        grid_shard_slice: slice | None = None,
        dataset_name: str | None = None,
        pred_layout: IndexSpace | str | None = None,
        target_layout: IndexSpace | str | None = None,
        rollout_step: int | None = None,
        **_kwargs,
    ) -> dict[str, torch.Tensor]:
        """Compute validation metrics.

        Parameters
        ----------
        y_pred : torch.Tensor
            Predicted values
        y : torch.Tensor
            Target values
        grid_shard_slice : slice | None
            Grid shard slice for distributed training
        dataset_name : str | None
            Dataset name for multi-dataset scenarios.
        pred_layout : IndexSpace | str | None
            Variable layout of the predictions.
        target_layout : IndexSpace | str | None
            Variable layout of the targets.
        rollout_step : int | None
            Current rollout step index, used to produce per-step metric key suffixes.
        **_kwargs
            Additional arguments.

        Returns
        -------
        dict[str, torch.Tensor]
            Computed metrics
        """
        return self.calculate_val_metrics(
            y_pred,
            y,
            step=rollout_step,
            grid_shard_slice=grid_shard_slice,
            dataset_name=dataset_name,
            pred_layout=pred_layout,
            target_layout=target_layout,
        )

    def compute_dataset_loss_metrics(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        validation_mode: bool = False,
        dataset_name: str | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor], torch.Tensor]:
        """Compute loss and metrics for the given predictions and targets.

        Parameters
        ----------
        y_pred : torch.Tensor
            Predicted values
        y : torch.Tensor
            Target values
        validation_mode : bool, optional
            Whether to compute validation metrics
        dataset_name : str | None, optional
            Dataset being processed.
        **kwargs
            Additional arguments to pass to loss computation

        Returns
        -------
        tuple[torch.Tensor | None, dict[str, torch.Tensor], torch.Tensor]
            Loss, metrics dictionary (if validation_mode), and full predictions
        """
        # Prepare tensors for loss/metrics computation
        y_pred_full, y_full, grid_shard_slice = self._prepare_tensors_for_loss(
            y_pred,
            y,
            validation_mode=validation_mode,
            dataset_name=dataset_name,
        )
        reference = kwargs.get("reference")
        was_gathered = grid_shard_slice is None and self.grid_shard_slice[dataset_name] is not None
        if isinstance(reference, torch.Tensor) and was_gathered:
            # The prediction was gathered to the full grid; the reference must follow it.
            kwargs["reference"] = gather_tensor(
                reference,
                self.grid_dim,
                self.grid_shard_sizes[dataset_name],
                self.model_comm_group,
            )

        loss = self._compute_loss(
            y_pred=y_pred_full,
            y=y_full,
            grid_shard_slice=grid_shard_slice,
            dataset_name=dataset_name,
            **kwargs,
        )

        # Compute metrics if in validation mode
        metrics_next = {}
        if validation_mode:
            metrics_next = self._compute_metrics(
                y_pred_full,
                y_full,
                grid_shard_slice=grid_shard_slice,
                dataset_name=dataset_name,
                **kwargs,
            )

        return loss, metrics_next, y_pred

    def compute_loss_metrics(
        self,
        y_pred: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        validation_mode: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Compute loss and metrics for the given predictions and targets.

        Parameters
        ----------
        y_pred : dict[str, torch.Tensor]
            Predicted values
        y : dict[str, torch.Tensor]
            Target values
        validation_mode : bool, optional
            Whether to compute validation metrics
        **kwargs
            Additional arguments to pass to loss computation

        Returns
        -------
        tuple[torch.Tensor | None, dict[str, torch.Tensor], dict[str, torch.Tensor]]
            Loss, metrics dictionary (if validation_mode), and full predictions
        """
        assert isinstance(y_pred, dict), "y_pred must be a dict keyed by dataset name"
        assert isinstance(y, dict), "y must be a dict keyed by dataset name"
        # Prepare tensors for loss/metrics computation
        total_loss, metrics_next, y_preds = None, {}, {}
        # ``reference`` (residual base per dataset, for increment losses) arrives keyed by dataset
        # name; each dataset's loss gets its own tensor (or None when it has no background).
        references = kwargs.pop("reference", None)
        for dataset_name in self.target_dataset_names:
            if dataset_name not in y:
                continue
            if dataset_name not in y_pred:
                err_msg = (
                    f"Your model is not predicting dataset '{dataset_name}' (not included in any decoder) but "
                    f"you have defined a loss function over it."
                )
                raise ValueError(err_msg)

            dataset_kwargs = dict(kwargs)
            if references is not None:
                dataset_kwargs["reference"] = references.get(dataset_name)
            dataset_loss, dataset_metrics, y_preds[dataset_name] = self.compute_dataset_loss_metrics(
                y_pred[dataset_name],
                y[dataset_name],
                validation_mode=validation_mode,
                dataset_name=dataset_name,
                **dataset_kwargs,
            )

            if dataset_loss is not None:
                total_loss = dataset_loss if total_loss is None else total_loss + dataset_loss

                if validation_mode:
                    metrics_next[self._dataset_loss_metric_name(dataset_name)] = dataset_loss

            # Prefix dataset name to metric keys
            for metric_name, metric_value in dataset_metrics.items():
                metrics_next[f"{dataset_name}_{metric_name}"] = metric_value

        return total_loss, metrics_next, y_preds

    def _dataset_loss_metric_name(self, dataset_name: str) -> str:
        """Metric key under which the validation loss of ``dataset_name`` is logged."""
        loss_obj = self.loss[dataset_name]
        loss_name = getattr(loss_obj, "name", loss_obj.__class__.__name__.lower())
        return f"{dataset_name}_{loss_name}_loss"

    def on_after_batch_transfer(self, batch: dict[str, torch.Tensor], _: int) -> dict[str, torch.Tensor]:
        """Assemble batch after transfer to GPU by gathering the batch shards if needed.

        Also normalize the batch in-place if needed.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            Batch to transfer

        Returns
        -------
        dict[str, torch.Tensor]
            Batch after transfer
        """
        assert isinstance(batch, dict), "batch must be a dict keyed by dataset name"
        # Gathering/sharding of batch
        batch = self._setup_batch_sharding(batch)

        # Spatial preprocessing (e.g. CrossGridProjector for downscaling).
        # Owned by the model; applied before normalization so projectors see raw values.
        for ds_name, projector in self.model.spatial_pre_processors.items():
            if ds_name in batch:
                batch[ds_name], output_grid_shard_sizes = projector(
                    batch[ds_name],
                    model_comm_group=self.model_comm_group,
                    grid_shard_sizes=self.grid_shard_sizes[ds_name],
                )
                self.grid_shard_sizes[ds_name] = output_grid_shard_sizes
                if output_grid_shard_sizes is None:
                    self.grid_shard_slice[ds_name] = None
                else:
                    start, end = get_partition_range(
                        partition_sizes=output_grid_shard_sizes,
                        partition_id=self.model_comm_group_rank,
                    )
                    self.grid_shard_slice[ds_name] = slice(start, end)

        # Batch normalization
        batch = self._normalize_batch(batch)

        # Prepare scalers, e.g. init delayed scalers and update scalers
        self._prepare_loss_scalers()

        return batch

    def _setup_batch_sharding(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Setup batch sharding before every step.

        If the batch is sharded, it will be setup with the grid shard sizes and slice.
        Otherwise, the batch will be allgathered.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            Batch to setup

        Returns
        -------
        dict[str, torch.Tensor]
            Batch after setup
        """
        assert isinstance(batch, dict), "batch must be a dict keyed by dataset name"
        self.grid_shard_sizes = {}
        self.grid_shard_slice = {}

        for dataset_name in batch:
            if self.keep_batch_sharded and self.model_comm_group_size > 1:
                self.grid_shard_sizes[dataset_name] = self.shard_sizes[dataset_name]
                start, end = get_partition_range(
                    partition_sizes=self.grid_shard_sizes[dataset_name],
                    partition_id=self.reader_group_rank,
                )
                self.grid_shard_slice[dataset_name] = slice(start, end)
            else:
                self.grid_shard_sizes[dataset_name] = None
                self.grid_shard_slice[dataset_name] = None
                batch[dataset_name] = self.allgather_batch(batch[dataset_name], self.shard_sizes[dataset_name])
        return batch

    def transfer_batch_to_device(
        self,
        batch: dict[str, torch.Tensor],
        device: torch.device,
        _dataloader_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Transfer batch to device, handling dictionary batches."""
        transferred_batch = {}
        for dataset_name, dataset_batch in batch.items():
            transferred_batch[dataset_name] = (
                dataset_batch.to(device, non_blocking=True)
                if isinstance(dataset_batch, torch.Tensor)
                else dataset_batch
            )
        return transferred_batch

    def _normalize_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Normalize batch for training and validation before every step.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            Batch to prepare

        Returns
        -------
        dict[str, torch.Tensor]
            Normalized batch
        """
        assert isinstance(batch, dict), "batch must be a dict keyed by dataset name"
        for dataset_name in batch:
            batch[dataset_name] = self.model.pre_processors[dataset_name](batch[dataset_name])  # normalized in-place
        return batch

    def _prepare_loss_scalers(self) -> None:
        """Prepare scalers for training and validation before every step."""
        # Delayed scalers need to be initialized after the pre-processors once
        if self.is_first_step:
            self.update_scalers(callback=AvailableCallbacks.ON_TRAINING_START)
            self.is_first_step = False
        self.update_scalers(callback=AvailableCallbacks.ON_BATCH_START)
        return

    @abstractmethod
    def _step(
        self,
        batch: dict[str, torch.Tensor],
        validation_mode: bool = False,
    ) -> TrainingStepOutput:
        pass

    def _combine_loss_and_metrics(
        self,
        step_losses: list[torch.Tensor],
        step_metrics: list[dict[str, torch.Tensor]],
        predictions: list[dict[str, torch.Tensor]],
    ) -> TrainingStepOutput:
        """Average all losses over the training rollout; keep the per-step metrics of every unrolled step.

        Validation may unroll more steps than training. The total loss and the per-dataset
        losses only cover the first ``task.num_steps`` steps, so ``val_*_loss`` is directly
        comparable to ``train_*_loss``. Validation metrics are reported for every step.
        """
        num_loss_steps = self.task.num_steps
        loss = sum(step_losses[:num_loss_steps]) / num_loss_steps
        loss_names = {self._dataset_loss_metric_name(name) for name in self.target_dataset_names}
        metrics: dict[str, torch.Tensor] = {}
        for i, metrics_next in enumerate(step_metrics):
            for name, value in metrics_next.items():
                if name not in loss_names:
                    metrics[name] = value
                elif i < num_loss_steps:
                    metrics[name] = metrics.get(name, 0.0) + value / num_loss_steps
        return TrainingStepOutput(loss=loss, metrics=metrics, predictions=predictions)

    def allgather_batch(self, batch: torch.Tensor, grid_shard_sizes: list[int] | None) -> torch.Tensor:
        """Allgather the shards of a grid-sharded tensor across the reader group.

        The shard sizes must be supplied by the caller because a tensor may live on the
        reader grid (before spatial preprocessing) or on the projected grid (after it).

        Gathering over the reader group is valid for both: post-projection shards are laid
        out over the model comm group, and ``keep_batch_sharded`` asserts in ``__init__``
        that the reader group and the model comm group coincide. When they do not,
        ``grid_shard_sizes`` is ``None`` post-projection and this returns early.

        Parameters
        ----------
        batch : torch.Tensor
            Grid-shard of the current reader rank.
        grid_shard_sizes : list[int] | None
            Shard size per rank, or ``None`` when the tensor is already replicated.

        Returns
        -------
        torch.Tensor
            Allgathered (full) tensor.
        """
        if grid_shard_sizes is None or self.reader_group_size == 1:
            return batch  # already have the full grid

        expected_size = grid_shard_sizes[self.reader_group_rank]
        if batch.shape[self.grid_dim] != expected_size:
            msg = (
                f"Expected grid shard of size {expected_size} on reader rank {self.reader_group_rank}, "
                f"got {batch.shape[self.grid_dim]}. The supplied shard sizes describe a different grid "
                f"than the tensor."
            )
            raise ValueError(msg)

        return gather_tensor(
            batch,
            self.grid_dim,
            grid_shard_sizes,
            self.reader_groups[self.reader_group_id],
        )

    def calculate_val_metrics(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        grid_shard_slice: slice | None = None,
        dataset_name: str | None = None,
        step: int | None = None,
        pred_layout: IndexSpace | str | None = None,
        target_layout: IndexSpace | str | None = None,
        without_scalers: list[str] | list[int] | None = None,
        skip_metrics_across_time: bool = False,
        **_kwargs,
    ) -> dict[str, torch.Tensor]:
        """Calculate metrics on the validation output.

        Parameters
        ----------
        y_pred : torch.Tensor
            Predicted ensemble
        y : torch.Tensor
            Ground truth (target).
        grid_shard_slice : slice | None, optional
            Grid shard slice for distributed validation.
        dataset_name : str | None, optional
            Dataset being processed.
        step : int | None, optional
            Step number
        pred_layout : IndexSpace | str | None, optional
            Variable layout of the predictions.
        target_layout : IndexSpace | str | None, optional
            Variable layout of the targets.
        without_scalers : list[str] | list[int] | None, optional
            Scalers to omit from metric calculation.
        skip_metrics_across_time : bool, optional
            Leave out metrics whose score spans several output steps, for callers
            that pass a single step at a time.
        **_kwargs
            Additional arguments.

        Returns
        -------
        val_metrics : dict[str, torch.Tensor]
            validation metrics and predictions
        """
        metrics = {}

        # Handle multi-dataset case for post-processors
        post_processor = self.model.post_processors[dataset_name]
        metrics_dict = self.metrics[dataset_name]
        val_metric_ranges = self.val_metric_ranges[dataset_name]

        y_postprocessed = post_processor(y, in_place=False)
        y_pred_postprocessed = post_processor(y_pred, in_place=False)

        suffix = "" if step is None else f"/{step + 1}"
        for metric_name, metric in metrics_dict.items():
            # Validation now compares the model output tensor with the full target tensor.
            # Those can contain different variables, so the metric needs to know how to
            # line them up before computing the score. Other metrics do not have this information.
            assert isinstance(
                metric,
                BaseLoss,
            ), f"Validation metric {metric_name!r} must inherit BaseLoss, got {type(metric)}"
            if skip_metrics_across_time and metric.scores_across_time:
                continue

            metric_keys = validation_metric_keys(metric)
            for mkey, indices in val_metric_ranges.items():
                if metric_keys is not None and mkey not in metric_keys:
                    continue
                metric_step_name = f"{metric_name}_metric/{dataset_name}/{mkey}{suffix}"
                if metric.has_scaler_for_dim(TensorDim.VARIABLE):
                    exception_msg = (
                        "Validation metrics cannot be scaled over the variable dimension in the post processed space."
                    )
                    raise ValueError(exception_msg)

                scaler_index = torch.as_tensor(indices, device=y_pred_postprocessed.device, dtype=torch.long)
                metric_kwargs = {
                    "scaler_indices": (..., scaler_index),
                    "grid_shard_slice": grid_shard_slice,
                    "group": self.model_comm_group,
                }
                # tensor 'scaler_indices[1]' size mismatch at index 0. expected 13, actual 1"
                torch._dynamo.mark_dynamic(metric_kwargs["scaler_indices"][-1], 0)
                if pred_layout is not None:
                    metric_kwargs["pred_layout"] = pred_layout
                if target_layout is not None:
                    metric_kwargs["target_layout"] = target_layout
                if without_scalers is not None:
                    metric_kwargs["without_scalers"] = without_scalers
                if getattr(metric, "needs_shard_layout_info", False):
                    # grid_shard_sizes must stay consistent with grid_shard_slice: if the tensors
                    # were gathered to the full grid (grid_shard_slice is None), the metric must be
                    # told it is not sharded, otherwise it would re-shard an already-full tensor.
                    metric_kwargs.update(
                        grid_dim=self.grid_dim,
                        grid_shard_sizes=self.grid_shard_sizes[dataset_name] if grid_shard_slice is not None else None,
                    )

                metric_value = metric(y_pred_postprocessed, y_postprocessed, **metric_kwargs)
                # Detach and clone the metric value to avoid in-place modifications affecting the original tensor
                # This was impacting cuda graphs
                # TODO(cathal): double check now that everything compiles
                metrics[metric_step_name] = metric_value.detach().clone()

        return metrics

    def on_train_batch_start(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        """Seed the random number generators for this training batch.

        The seed depends only on the base seed, the model communication group, the
        epoch and the batch, so a run resumed from a checkpoint draws the same random
        numbers as an uninterrupted run. Ranks of one model group share the seed and
        stay in step; different groups, such as different ensemble members, draw
        different numbers. Seeding takes well under a millisecond and runs on the
        host only, hence does not slow down training.
        """
        del batch
        seed = derive_seed(
            get_base_seed(),
            SeedContext.TRAINING_BATCH,
            self.model_comm_group_id,
            self.current_epoch,
            batch_idx,
        )
        seed_random_generators(seed)
        LOGGER.debug("Epoch %d, batch %d: random number generators seeded with %d", self.current_epoch, batch_idx, seed)

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        assert isinstance(batch, dict), "batch must be a dict keyed by dataset name"
        # Get batch size (handle dict of tensors)
        batch_size = next(iter(batch.values())).shape[0]

        step_output = self._step(batch)
        train_loss = step_output.loss

        self.log(
            "train_" + self._get_loss_name() + "_loss",
            train_loss,
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            logger=self.logger_enabled,
            batch_size=batch_size,
            sync_dist=True,
        )

        self.task.log_extra(logger=self.log, logger_enabled=self.logger_enabled)

        return train_loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> TrainingStepOutput:
        """Calculate the loss over a validation batch using the training loss function.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            Validation batch.
        batch_idx : int
            Batch index.

        Returns
        -------
        TrainingStepOutput
            Output of the validation step.
        """
        del batch_idx
        assert isinstance(batch, dict), "batch must be a dict keyed by dataset name"

        # Get batch size (handle dict of tensors)
        batch_size = next(iter(batch.values())).shape[0]

        with torch.no_grad():
            step_output = self._step(batch, validation_mode=True)
        val_loss = step_output.loss
        metrics = step_output.metrics

        self.log(
            "val_" + self._get_loss_name() + "_loss",
            val_loss,
            on_epoch=True,
            on_step=True,
            prog_bar=True,
            logger=self.logger_enabled,
            batch_size=batch_size,
            sync_dist=True,
        )

        for mname, mvalue in metrics.items():
            self.log(
                "val_" + mname,
                mvalue,
                on_epoch=True,
                on_step=False,
                prog_bar=False,
                logger=self.logger_enabled,
                batch_size=batch_size,
                sync_dist=True,
            )

        return step_output

    def lr_scheduler_step(self, scheduler: LRSchedulerTypeUnion, metric: Any | None = None) -> None:
        """Step the learning rate scheduler by Pytorch Lightning.

        Parameters
        ----------
        scheduler : LRSchedulerTypeUnion
            Learning rate scheduler object.
        metric : Any
            Metric object for e.g. ReduceLRonPlateau. Default is None.

        """
        if isinstance(scheduler, TimmScheduler):
            cfg = next(c for c in self.trainer.lr_scheduler_configs if c.scheduler is scheduler)
            if cfg.interval == "step":
                scheduler.step_update(self.trainer.global_step, metric)
            else:
                scheduler.step(self.current_epoch + 1, metric)
            return

        super().lr_scheduler_step(scheduler, metric)

    def on_train_start(self) -> None:
        """Log the effective task state after checkpoint restoration."""
        super().on_train_start()
        self.task.log_training_state()

    def _ran_all_batches_of_epoch(self) -> bool:
        """Whether the epoch that is ending trained on all of its batches.

        Training that stops early, for example on max_steps or a time limit, also
        ends the current epoch. The checkpoint saved at the end of training then
        resumes inside that epoch.
        """
        batches_run = self.trainer.fit_loop.epoch_loop.batch_progress.current.ready
        return batches_run == self.trainer.num_training_batches

    def on_train_epoch_end(self) -> None:
        # The rollout and the data shuffle move on only after a full epoch, so that
        # a run resumed inside an epoch keeps that epoch's rollout and shuffle.
        if self._ran_all_batches_of_epoch():
            self.task.on_train_epoch_end(current_epoch=self.current_epoch)
            # Default epoch checkpoints are saved at validation end, before this
            # hook. On resume Lightning finishes the saved epoch here, so the
            # datamodule also reaches the next epoch before its dataloaders are used.
            self.trainer.datamodule.set_epoch(self.current_epoch + 1)
        super().on_train_epoch_end()

    def configure_optimizers(
        self,
    ) -> OptimizerLRScheduler:
        """Create optimizer and LR scheduler based on Hydra config."""
        optimization_config = self.config.training.optimization
        param_groups = self._optimizer_param_groups(getattr(optimization_config, "param_groups", None))
        if param_groups is None:
            params = filter(lambda p: p.requires_grad, self.parameters())
            optimizer = instantiate(optimization_config.optimizer, params=params, lr=self.effective_lr)
        else:
            # Group dicts hold tensors, which Hydra would wrap in DictConfig; pass them to the bound class instead.
            optimizer_cls = instantiate(optimization_config.optimizer, _partial_=True, lr=self.effective_lr)
            optimizer = optimizer_cls(param_groups)
        self.log_optimizer(optimizer)

        if not getattr(optimization_config, "lr_scheduler", None):
            return optimizer

        scheduler = instantiate(optimization_config.lr_scheduler, optimizer=optimizer)
        return [optimizer], [{"scheduler": scheduler, **optimization_config.pl_lr_scheduler}]  # type: ignore[return-value]

    def _optimizer_param_groups(self, group_configs: Any) -> list[dict[str, Any]] | None:
        """Split the trainable parameters into optimizer parameter groups.

        Each entry of ``training.optimization.param_groups`` has a ``name``, a list of regex ``patterns`` matched
        (``re.search``) against the parameter names, and ``options``: optimizer settings that override the
        optimizer config for the matched parameters (e.g. ``eps``, ``weight_decay``). A parameter joins the first
        group with a matching pattern; the rest form the default group, listed first. With no groups configured
        this returns None and the optimizer receives the plain parameter list, as before.

        Parameters
        ----------
        group_configs : Any
            The ``param_groups`` config list, or None.

        Returns
        -------
        list[dict[str, Any]] | None
            Parameter-group dicts for the optimizer, or None when no groups are configured.
        """
        if not group_configs:
            return None
        groups = [dict(g) if isinstance(g, dict) else OmegaConf.to_container(g, resolve=True) for g in group_configs]
        compiled = [[re.compile(p) for p in g["patterns"]] for g in groups]
        members: list[list[torch.nn.Parameter]] = [[] for _ in groups]
        default: list[torch.nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            index = next((i for i, pats in enumerate(compiled) if any(p.search(name) for p in pats)), None)
            (default if index is None else members[index]).append(param)

        param_groups: list[dict[str, Any]] = [{"params": default}]
        for group, params in zip(groups, members, strict=True):
            if not params:
                msg = f"Optimizer parameter group {group['name']!r} matches no trainable parameter: {group['patterns']}"
                raise ValueError(msg)
            param_groups.append({"params": params, **group.get("options", {})})
            LOGGER.info(
                "Optimizer parameter group %r: %d tensors, %d parameters, options %s",
                group["name"],
                len(params),
                sum(p.numel() for p in params),
                group.get("options", {}),
            )
        LOGGER.info(
            "Optimizer default parameter group: %d tensors, %d parameters",
            len(default),
            sum(p.numel() for p in default),
        )
        return param_groups

    @staticmethod
    def log_optimizer(optimizer: torch.optim.Optimizer) -> None:
        """Log optimizer type and settings."""
        defaults_to_log = {k: v for k, v in optimizer.defaults.items() if k != "params"}
        LOGGER.info("Optimizer initialized: %s", type(optimizer).__name__)
        LOGGER.info("Optimizer settings: %s", defaults_to_log)

    def _validate_spatial_processor_target_grid(self, graph_data: HeteroData) -> None:
        """Check each spatial projector's target grid against its dataset's graph nodes."""
        for dataset_name, projector in self.model.spatial_pre_processors.items():
            dataset_grid_size = graph_data[dataset_name].num_nodes
            if projector.output_grid_size != dataset_grid_size:
                msg = (
                    f"Spatial processor for dataset {dataset_name!r} produces a target grid of "
                    f"{projector.output_grid_size} points, but its graph node set {dataset_name!r} has "
                    f"{dataset_grid_size}. The encoder runs after projection, so this node set must be "
                    f"built on the projector's output grid. Check that the graph node set is correctly "
                    "constructed and that the projection matrix matches the graph."
                )
                raise ValueError(msg)

    def _validate_spatial_processor_grid_sizes(self) -> None:
        """Check each spatial projector's source grid against the data it will be fed.

        ``shard_sizes`` is derived from ``input_grid_size`` and is what the reader slices
        zarr with, so a disagreement truncates every rank's read instead of raising.
        """
        datamodule = getattr(self.trainer, "datamodule", None)
        if datamodule is None or not self.model.spatial_pre_processors:
            return

        data_readers = datamodule.ds_train.data_readers
        for dataset_name, projector in self.model.spatial_pre_processors.items():
            reader = data_readers.get(dataset_name)
            if reader is None:
                msg = (
                    f"Spatial processor configured for dataset {dataset_name!r}, "
                    "but no corresponding training data reader exists. "
                    "Check data.datasets and dataloader.training.datasets."
                )
                raise ValueError(msg)

            if reader.grid_size != projector.input_grid_size:
                msg = (
                    f"Spatial processor for dataset {dataset_name!r} expects a source grid of "
                    f"{projector.input_grid_size} points, but the dataset provides {reader.grid_size}. "
                    f"Check that the projection matrix matches the dataset resolution."
                )
                raise ValueError(msg)

    def setup(self, stage: str) -> None:
        """Lightning hook that is called after model is initialized but before training starts."""
        if stage == "fit":
            self._validate_spatial_processor_grid_sizes()

        if stage == "fit" and self.trainer.is_global_zero and self.logger is not None:
            hyper_params = OmegaConf.to_container(self.config, resolve=True)
            hyper_params.update({"variable_loss_scaling": self._scaling_values_log})
            self.logger.log_hyperparams(hyper_params)

    def _build_loss_configs(self) -> dict:
        """Fetch the per-dataset training-loss configs and resolve pre-defined entries."""
        loss_configs = get_multiple_datasets_config(self.config.training.training_loss)
        resolve_subgrid(loss_configs, self.output_mask)
        return loss_configs
