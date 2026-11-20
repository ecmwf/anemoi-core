# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from abc import abstractmethod
from typing import Optional

import einops
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import DatasetShardSizes
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.bounding import build_boundings
from anemoi.models.layers.categorical import build_categorical_embeddings
from anemoi.models.layers.graph import NamedNodesAttributes
from anemoi.models.layers.target_features import DecodingTargetFeature
from anemoi.models.layers.target_features import create_decoding_target_features
from anemoi.models.utils.config import get_multiple_datasets_config
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


class BaseGraphModel(nn.Module):
    """Message passing graph neural network."""

    # Whether ``forward`` honours a ``skip_input`` tensor as the source of the
    # additive skip connection. ``forward`` swallows unknown kwargs, so callers
    # check this rather than passing the tensor into a model that ignores it.
    supports_skip_input: bool = False

    # Whether ``_assemble_input`` replaces ``model.categorical_embeddings`` columns
    # with their embeddings. Models that build the encoder input differently must not
    # silently feed raw codes, so they refuse the key instead.
    supports_categorical_embeddings: bool = False

    def __init__(
        self,
        *,
        model_config: DictConfig,
        data_indices: dict,
        statistics: dict,
        n_step_input: int,
        n_step_output: int,
        graph_data: HeteroData,
    ) -> None:
        """Initializes the graph neural network.

        Parameters
        ----------
        model_config : DictConfig
            Model configuration
        data_indices : dict
            Data indices
        statistics : dict
            Data statistics
        graph_data : HeteroData
            Graph definition
        """
        super().__init__()
        self._graph_data = graph_data
        self.data_indices = data_indices
        self.statistics = statistics
        self.n_step_input = n_step_input
        self.n_step_output = n_step_output

        self.dataset_names = list(data_indices.keys())
        self._build_hidden_node_routing(model_config.model.hidden_nodes_name)

        self.latent_skip = model_config.model.latent_skip

        self.node_attributes = NamedNodesAttributes(
            model_config.node_trainable_parameters, self._build_named_node_attributes_graph()
        )

        self._build_encoder_routing(model_config.encoders)
        self._build_decoder_routing(model_config.decoders)

        self._build_categorical_embeddings(model_config.get("categorical_embeddings"), data_indices)
        self._calculate_shapes_and_indices(data_indices)

        self._assert_model_routing()
        self._assert_matching_indices(data_indices)
        self._assert_hidden_nodes_name()

        # build networks
        self._build_networks(model_config)

        # build residual connection
        self._build_residual(
            self._residual_configs_per_dataset(model_config.residual),
            sparse_projector_config=model_config.get("sparse_projector", {}),
        )

        # build boundings
        # Instantiation of model output bounding functions (e.g., to ensure outputs like TP are positive definite)
        # Multi-dataset: create ModuleDict with ModuleList per dataset
        # A plain list is shared by every dataset (restricted to the variables each one has);
        # ``{datasets: {name: [...]}}`` configures each dataset separately.
        bounding_config = model_config.get("bounding", []) or []
        shared_bounding = None if "datasets" in bounding_config or len(self.dataset_names) == 1 else bounding_config
        self.boundings = build_boundings(
            get_multiple_datasets_config(bounding_config, default_dataset_name=self.dataset_names[0]),
            data_indices=self.data_indices,
            statistics=self.statistics,
            shared_config=shared_bounding,
        )

    def _build_hidden_node_routing(self, hidden_nodes_name: str | dict[str, str] | DictConfig) -> None:
        """Determine which hidden mesh each dataset is encoded into."""
        if isinstance(hidden_nodes_name, str):
            hidden_nodes_name = dict.fromkeys(self.dataset_names, hidden_nodes_name)

        if not isinstance(hidden_nodes_name, (dict, DictConfig)):
            raise TypeError(
                f"Hidden nodes name must be a string or a dataset mapping, got {type(hidden_nodes_name)}",
            )

        self.dataset2hidden = dict(hidden_nodes_name)
        missing_datasets = set(self.dataset_names) - set(self.dataset2hidden)
        unknown_datasets = set(self.dataset2hidden) - set(self.dataset_names)
        assert not missing_datasets, f"Hidden node names are missing for datasets {sorted(missing_datasets)}."
        assert not unknown_datasets, (
            f"Hidden node names were configured for unknown datasets {sorted(unknown_datasets)}."
        )
        self.hidden_names = list(dict.fromkeys(self.dataset2hidden.values()))

    def _build_encoder_routing(self, encoders_config: DotDict) -> None:
        """Builds the dataset routing for encoders."""
        self.dataset2encoder: dict[str, str] = {}
        self.encoder2datasets: dict[str, list[str]] = {}
        self.encoder_fusing_strategy: dict[str, str] = {}
        for encoder_name, encoder_config in encoders_config.items():
            datasets_to_encode = encoder_config["source_datasets"]
            self.encoder2datasets[encoder_name] = datasets_to_encode
            for d in datasets_to_encode:
                self.dataset2encoder[d] = encoder_name
            self.encoder_fusing_strategy[encoder_name] = encoder_config.dataset_fusing_strategy

        self.input_datasets = list(self.dataset2encoder.keys())

    def _build_decoder_routing(self, decoders_config: DotDict) -> None:
        """Builds the dataset routing for decoders."""
        self.dataset2decoder: dict[str, str] = {}
        self.decoder2datasets: dict[str, list[str]] = {}
        self.decoders_target_input: dict[str, DecodingTargetFeature] = {}
        for decoder_name, decoder_config in decoders_config.items():
            datasets_to_decode = decoder_config["target_datasets"]
            self.decoder2datasets[decoder_name] = datasets_to_decode
            for d in datasets_to_decode:
                self.dataset2decoder[d] = decoder_name

            self.decoders_target_input[decoder_name] = create_decoding_target_features(
                decoder_config.target_node_features, datasets_to_decode, self
            )

        self.target_datasets = list(self.dataset2decoder.keys())

    def _assert_model_routing(self) -> None:
        """Asserts that the model routing is valid."""
        not_input_datasets = set(self.input_datasets) - set(self.input_dim.keys())
        assert all(d in self.input_datasets for d in self.dataset2encoder.keys()), (
            f"Datasets {not_input_datasets} are in input_datasets but not in data_indices provided to the model. "
        )

        not_target_datasets = set(self.target_datasets) - set(self.output_dim.keys())
        assert all(d in self.target_datasets for d in self.dataset2decoder.keys()), (
            f"Datasets {not_target_datasets} are in target_datasets but not in data_indices provided to the model. "
        )

        for encoder_name, fusing_strategy in self.encoder_fusing_strategy.items():
            if fusing_strategy not in ("not_supported"):
                raise ValueError(f"Encoder '{encoder_name}' has unsupported fusing strategy '{fusing_strategy}'.")

        # Validated here. The target dimension may depend on the shapes computed in _calculate_shapes_and_indices
        for target_features in self.decoders_target_input.values():
            target_features.validate()

    def _build_latent_aggregator(self, aggregator_config: DotDict) -> None:
        """Build the latent aggregator."""
        latent_aggregator_channels = {
            dataset_name: self.encoder[self.dataset2encoder[dataset_name]].hidden_dim
            for dataset_name in self.input_datasets
        }

        self.latent_aggregator = instantiate(
            aggregator_config,
            _recursive_=False,
            input_channels=self.input_dim_latent,
            source_channels=latent_aggregator_channels,
        )

    def _calculate_shapes_and_indices(self, data_indices: dict) -> None:
        """Compute per-dataset input/output channel counts, dimensions and internal data indices."""
        # Multi-dataset: create dictionaries for each property
        self.num_input_channels = {}
        self.num_output_channels = {}
        self.num_input_channels_prognostic = {}
        self.num_input_channels_forcings = {}
        self.num_input_channels_decoding_forcings = {}
        # Number of dedicated "decoder_forcing" role variables per dataset, injected
        # into the decoder at target time. Distinct from num_input_channels_decoding_forcings
        # above (positions of the regular encoder forcings, used by the autoencoder path).
        self.num_decoder_forcing_channels = {}
        self._internal_input_idx = {}
        self._internal_output_idx = {}
        self._forcing_input_idx = {}
        self.input_dim = {}
        self.input_dim_latent = self._calculate_input_dim_latent()
        self.target_dim = {}
        self.output_dim = {}

        for dataset_name, dataset_indices in data_indices.items():
            self._internal_input_idx[dataset_name] = dataset_indices.model.input.prognostic
            self._internal_output_idx[dataset_name] = dataset_indices.model.output.prognostic
            self._forcing_input_idx[dataset_name] = dataset_indices.model.input.forcing

            self.num_input_channels[dataset_name] = len(dataset_indices.model.input)
            self.num_input_channels_forcings[dataset_name] = len(dataset_indices.model.input.forcing)
            self.num_input_channels_prognostic[dataset_name] = len(dataset_indices.model.input.prognostic)
            # `getattr` guards checkpoints whose IndexCollection predates the role.
            self.num_decoder_forcing_channels[dataset_name] = len(
                getattr(dataset_indices.data.input, "decoder_forcing", torch.tensor([], dtype=torch.int))
            )
            self.num_output_channels[dataset_name] = len(dataset_indices.model.output)

            self.input_dim[dataset_name] = self._calculate_input_dim(dataset_name)
            self.target_dim[dataset_name] = self._calculate_target_dim(dataset_name)
            self.output_dim[dataset_name] = self._calculate_output_dim(dataset_name)

    def _assert_hidden_nodes_name(self) -> None:
        for hidden_name in self.hidden_names:
            assert hidden_name in self._graph_data.node_types, (
                f"Hidden nodes name '{hidden_name}' not found in graph data node types {self._graph_data.node_types}"
            )

    def _calculate_input_dim(self, dataset_name: str) -> int:
        """Calculate the encoder input dimension for a given dataset."""
        # Each embedded categorical variable swaps its one raw-code channel for embedding_dim channels.
        num_channels = self.num_input_channels[dataset_name] + getattr(self, "_categorical_extra_channels", {}).get(
            dataset_name, 0
        )
        return self.n_step_input * num_channels + self.node_attributes.attr_ndims[dataset_name]

    def _build_categorical_embeddings(self, config: DictConfig | None, data_indices: dict) -> None:
        """Build per-dataset embeddings for ``model.categorical_embeddings``.

        Records, per dataset, the model-input positions of the categorical variables
        (in config order) and of the remaining continuous variables.
        """
        self.categorical_embeddings = nn.ModuleDict()
        self._categorical_extra_channels = {}
        if not config:
            return
        if not self.supports_categorical_embeddings:
            msg = f"model.categorical_embeddings is not supported by {type(self).__name__}."
            raise NotImplementedError(msg)

        for dataset_name, specs in config.items():
            if dataset_name not in data_indices:
                msg = f"model.categorical_embeddings: unknown dataset '{dataset_name}', expected one of {list(data_indices)}."
                raise ValueError(msg)
            if not specs:
                continue
            name_to_index = data_indices[dataset_name].model.input.name_to_index
            missing = [name for name in specs if name not in name_to_index]
            if missing:
                msg = f"model.categorical_embeddings: {missing} are not model inputs of dataset '{dataset_name}'."
                raise ValueError(msg)

            embeddings = build_categorical_embeddings(specs)
            categorical_idx = [name_to_index[name] for name in embeddings]
            continuous_idx = [i for i in range(len(name_to_index)) if i not in set(categorical_idx)]
            self.register_buffer(
                f"_categorical_idx_{dataset_name}", torch.tensor(categorical_idx, dtype=torch.long), persistent=False
            )
            self.register_buffer(
                f"_continuous_idx_{dataset_name}", torch.tensor(continuous_idx, dtype=torch.long), persistent=False
            )
            self.categorical_embeddings[dataset_name] = embeddings
            self._categorical_extra_channels[dataset_name] = sum(e.embedding_dim - 1 for e in embeddings.values())
            LOGGER.info(
                "Dataset '%s': embedding categorical inputs %s",
                dataset_name,
                {name: (e.num_codes, e.embedding_dim, e.unknown_prob) for name, e in embeddings.items()},
            )

    def _embed_categorical_inputs(self, x: Tensor, dataset_name: str) -> Tensor:
        """Replace categorical columns of ``x`` (..., vars) with their embeddings.

        Continuous columns come first, in model-input order, then each embedding in
        config order. Lookups run on the float32 input, before any autocast Linear.
        """
        embeddings = self.categorical_embeddings
        if dataset_name not in embeddings:
            return x
        categorical_idx = getattr(self, f"_categorical_idx_{dataset_name}")
        continuous_idx = getattr(self, f"_continuous_idx_{dataset_name}")
        parts = [x.index_select(-1, continuous_idx)]
        for i, embedding in enumerate(embeddings[dataset_name].values()):
            parts.append(embedding(x[..., categorical_idx[i]]).to(dtype=x.dtype))
        return torch.cat(parts, dim=-1)

    def _calculate_input_dim_latent(self) -> int:
        """Calculate the latent input dimension."""
        hidden_dims = {
            hidden_name: self.node_attributes.attr_ndims[hidden_name]
            for hidden_name in dict.fromkeys(self.dataset2hidden.values())
        }
        assert len(set(hidden_dims.values())) == 1, (
            f"All hidden meshes must have the same node attribute dimension, got {hidden_dims}."
        )
        return next(iter(hidden_dims.values()))

    def _calculate_target_dim(self, dataset_name: str) -> int:
        """Calculate the decoder target input dimension for a given dataset.

        Decoder target features are per-node vectors attached to the destination nodes of the
        hidden-to-data decoder. The returned width is the sum of the feature blocks listed in
        ``decoders_target_input`` for this dataset's decoder, plus the decoder-forcing channels
        concatenated onto the destination features at each output step (0 extra channels when
        no decoder_forcing variables are configured).
        """
        if dataset_name not in self.dataset2decoder:
            LOGGER.warning(
                "Dataset '%s' does not have a decoder associated with it. Target dimension will be calculated as 0.",
                dataset_name,
            )
            return 0

        return (
            self.decoders_target_input[self.dataset2decoder[dataset_name]].dim
            + self.n_step_output * self.num_decoder_forcing_channels[dataset_name]
        )

    def _calculate_output_dim(self, dataset_name: str) -> int:
        """Calculate the decoder output dimension for a given dataset."""
        return self.n_step_output * self.num_output_channels[dataset_name]

    def _assert_matching_indices(self, data_indices: dict) -> None:
        # Multi-dataset: check assertions for each dataset
        for dataset_name, dataset_indices in data_indices.items():
            dataset_internal_output_idx = self._internal_output_idx[dataset_name]
            dataset_internal_input_idx = self._internal_input_idx[dataset_name]

            assert len(dataset_internal_output_idx) == len(dataset_indices.model.output.full) - len(
                dataset_indices.model.output.diagnostic
            ), (
                f"Dataset '{dataset_name}': Mismatch between the internal data indices ({len(dataset_internal_output_idx)}) and "
                f"the output indices excluding diagnostic variables "
                f"({len(dataset_indices.model.output.full) - len(dataset_indices.model.output.diagnostic)})",
            )
            assert len(dataset_internal_input_idx) == len(
                dataset_internal_output_idx,
            ), (
                f"Dataset '{dataset_name}': Model indices must match {dataset_internal_input_idx} != {dataset_internal_output_idx}"
            )

    def _assert_valid_sharding(
        self,
        batch_size: int,
        ensemble_size: int,
        in_out_sharded: bool,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> None:
        assert not (in_out_sharded and model_comm_group is None), (
            "If input is sharded, model_comm_group must be provided."
        )

        if model_comm_group is not None:
            assert model_comm_group.size() == 1 or batch_size == 1, (
                "Only batch size of 1 is supported when model is sharded across GPUs"
            )

            assert model_comm_group.size() == 1 or ensemble_size == 1, (
                "Ensemble size per device must be 1 when model is sharded across GPUs"
            )

    def _resolve_in_out_sharded(
        self,
        dataset_names: list[str],
        grid_shard_sizes: DatasetShardSizes | None,
    ) -> dict[str, bool]:
        in_out_sharded: dict[str, bool] = {}
        for dataset_name in dataset_names:
            if grid_shard_sizes is None:
                in_out_sharded[dataset_name] = False
            else:
                in_out_sharded[dataset_name] = grid_shard_sizes[dataset_name] is not None

        return in_out_sharded

    def _get_consistent_dim(self, x: dict[str, Tensor], dim: int) -> int:
        dim_sizes = [_x.shape[dim] for _x in x.values()]
        # Assert all datasets have the same sizes
        assert all(bs == dim_sizes[0] for bs in dim_sizes), f"Dimensions must be the same across datasets: {dim_sizes}"

        return dim_sizes[0]

    def _get_active_hidden_name(self, dataset_names: list[str]) -> str:
        """Return the single hidden mesh used by the datasets in the batch."""
        active_hidden_names = list(dict.fromkeys(self.dataset2hidden[dataset_name] for dataset_name in dataset_names))
        if len(active_hidden_names) != 1:
            raise ValueError(f"All datasets in a batch must use the same hidden mesh, got {active_hidden_names}.")
        return active_hidden_names[0]

    @abstractmethod
    def _build_networks(self, model_config: DotDict) -> None:
        """Builds the networks for the model."""
        pass

    @abstractmethod
    def _assemble_input(
        self,
        x,
        batch_size,
        grid_shard_sizes: DatasetShardSizes | None = None,
        model_comm_group: ProcessGroup | None = None,
    ):
        pass

    @abstractmethod
    def _assemble_output(self, x_out, x_skip, batch_size, ensemble_size, dtype):
        pass

    def _residual_configs_per_dataset(self, residual_config: DotDict) -> dict[str, DotDict]:
        """Map each dataset to its residual config.

        ``residual_config`` is one of:

        - a single residual config (has ``_target_``), shared by every dataset;
        - ``{datasets: {dataset_name: residual config}}`` (the multi-dataset config form);
        - a mapping ``{dataset_name: residual config}``.

        The mappings must name every dataset exactly.
        """
        if "_target_" in residual_config:
            return {dataset_name: residual_config for dataset_name in self.dataset_names}
        if "datasets" in residual_config:
            residual_config = residual_config["datasets"]

        missing = sorted(set(self.dataset_names) - set(residual_config))
        unknown = sorted(set(residual_config) - set(self.dataset_names))
        if missing or unknown:
            msg = (
                "model.residual must be a single residual config (with _target_) or a mapping with one entry "
                f"per dataset {sorted(self.dataset_names)}; missing {missing}, unknown {unknown}."
            )
            raise ValueError(msg)
        return {dataset_name: residual_config[dataset_name] for dataset_name in self.dataset_names}

    def _build_residual(self, residual_configs: dict[str, DotDict], sparse_projector_config: DotDict) -> None:
        """Instantiate the per-dataset residual connection modules."""
        self.residual = torch.nn.ModuleDict()
        sparse_projector_num_chunks = sparse_projector_config.get("num_chunks", 1)
        for dataset_name, residual_config in residual_configs.items():
            assert residual_config is not None, f"Residual config for dataset '{dataset_name}' is None."
            # _recursive_=False so composite residuals (e.g. PerVariableGroupResidual)
            # receive their nested sub-residual configs unresolved and can instantiate
            # them with the shared kwargs forwarded here.
            self.residual[dataset_name] = instantiate(
                residual_config,
                _recursive_=False,
                graph=self._graph_data,
                data_node_name=dataset_name,
                statistics=self.statistics[dataset_name],
                data_indices=self.data_indices[dataset_name],
                dataset_name=dataset_name,
                sparse_projector_num_chunks=sparse_projector_num_chunks,
            )

    def _build_named_node_attributes_graph(self) -> HeteroData:
        node_attributes_graph = HeteroData()
        for dataset_name in self.dataset_names:
            node_attributes_graph[dataset_name].x = self._graph_data[dataset_name].x
            node_attributes_graph[dataset_name].num_nodes = self._graph_data[dataset_name].num_nodes

        for hidden_name in self.hidden_names:
            node_attributes_graph[hidden_name].x = self._graph_data[hidden_name].x
            node_attributes_graph[hidden_name].num_nodes = self._graph_data[hidden_name].num_nodes

        return node_attributes_graph

    @abstractmethod
    def forward(
        self,
        x: dict[str, Tensor],
        *,
        model_comm_group: Optional[ProcessGroup] = None,
        grid_shard_sizes: DatasetShardSizes | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        """Forward pass of the model.

        Parameters
        ----------
        x : dict[str, Tensor]
            Input data.
        model_comm_group : Optional[ProcessGroup], optional
            Model communication group, by default None.
        grid_shard_sizes : DatasetShardSizes, optional
            Per-dataset shard sizes for the grid dimension. ``None`` means the
            corresponding dataset is replicated, not sharded.
        **kwargs
            Additional model-specific arguments.

        Returns
        -------
        dict[str, Tensor]
            Output of the model, with the same shape as the input (sharded if
            the corresponding input dataset is sharded).
        """
        pass

    def _append_decoder_forcings(
        self,
        x_dst: torch.Tensor,
        decoder_forcings: Optional[dict[str, torch.Tensor]],
        dataset_name: str,
        ensemble_size: int,
    ) -> torch.Tensor:
        """Concatenate this dataset's decoder forcings onto the decoder's destination features.

        Parameters
        ----------
        x_dst : torch.Tensor
            Destination node features, shape ``((batch ensemble grid), channels)``.
        decoder_forcings : Optional[dict[str, torch.Tensor]]
            Per-dataset forcings, shape
            ``(batch, n_step_output, ensemble, grid, num_decoder_forcing_channels)``.
            ``None``, or a dict without this dataset, leaves ``x_dst`` untouched.
        dataset_name : str
            Dataset being decoded.
        ensemble_size : int
            Members folded into ``x_dst``'s node axis. Forcings describe the grid point
            and time rather than the member, so a single-member tensor is broadcast.

        Returns
        -------
        torch.Tensor
            ``x_dst``, with the forcings appended along the feature axis.
        """
        if decoder_forcings is None or dataset_name not in decoder_forcings:
            return x_dst

        df = decoder_forcings[dataset_name]
        assert df.shape[1] == self.n_step_output, (
            f"decoder_forcings time dim ({df.shape[1]}) must match n_step_output ({self.n_step_output})."
        )
        assert df.shape[-1] == self.num_decoder_forcing_channels[dataset_name], (
            f"decoder_forcings channels ({df.shape[-1]}) must match "
            f"num_decoder_forcing_channels ({self.num_decoder_forcing_channels[dataset_name]})."
        )
        if df.shape[2] != ensemble_size:
            df = df.expand(-1, -1, ensemble_size, -1, -1)
        df = einops.rearrange(df, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)")
        return torch.cat((x_dst, df), dim=-1)

    def _normalize_decoder_forcings(
        self,
        decoder_forcings: dict[str, torch.Tensor],
        pre_processors: nn.ModuleDict,
        grid_shard_sizes: DatasetShardSizes | None = None,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> dict[str, torch.Tensor]:
        """Normalize and (if needed) shard raw decoder-forcing tensors for inference.

        Training extracts decoder forcings from the already-preprocessed batch, so
        they arrive normalized; inference loads them raw and must match that
        convention. Each raw tensor is scattered into a full-width data tensor,
        passed through the same pre-processors as the input, re-sliced at the
        ``decoder_forcing`` positions, and sharded on the grid dimension to line
        up with the sharded decoder destination features.

        Parameters
        ----------
        decoder_forcings : dict[str, torch.Tensor]
            Raw decoder-forcing tensors per dataset, shape
            ``(batch, n_step_output, ensemble, grid, num_decoder_forcing_channels)``.
        pre_processors : nn.ModuleDict
            Pre-processing modules keyed by dataset name.
        grid_shard_sizes : DatasetShardSizes, optional
            Per-dataset grid shard sizes; ``None`` means replicated.
        model_comm_group : ProcessGroup, optional
            Model communication group used when sharding.

        Returns
        -------
        dict[str, torch.Tensor]
            Normalized (and sharded) decoder-forcing tensors per dataset.
        """
        normalized_df = {}
        for ds_name, df_tensor in decoder_forcings.items():
            df_idx = self.data_indices[ds_name].data.input.decoder_forcing.to(device=df_tensor.device, dtype=torch.long)
            total_vars = len(self.data_indices[ds_name].name_to_index)
            full = torch.zeros(*df_tensor.shape[:-1], total_vars, dtype=df_tensor.dtype, device=df_tensor.device)
            full.index_copy_(-1, df_idx, df_tensor)
            full = pre_processors[ds_name](full, in_place=False)
            df = full.index_select(-1, df_idx)
            if grid_shard_sizes is not None and grid_shard_sizes.get(ds_name) is not None:
                df = shard_tensor(df, -2, grid_shard_sizes[ds_name], model_comm_group)
            normalized_df[ds_name] = df
        return normalized_df

    def _normalize_skip_input(
        self,
        skip_input: dict[str, torch.Tensor | None],
        x: dict[str, torch.Tensor],
        pre_processors: nn.ModuleDict,
        n_step_input: int,
        grid_shard_sizes: DatasetShardSizes | None = None,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> dict[str, torch.Tensor]:
        """Normalize and (if needed) shard a raw skip-connection base for inference.

        Training builds ``skip_input`` from the already-preprocessed batch, so it
        arrives normalized, ensemble-expanded and sharded exactly like ``x``.
        Inference holds raw 4-D input tensors, and its own pre-processors act on
        state dictionaries rather than tensors, so the conversion has to happen
        here. Each tensor is therefore given the same treatment ``x`` receives in
        :meth:`predict_step` -- ensemble dimension, then sharding, then
        pre-processing -- which is deliberately the reverse of the order used by
        :meth:`_normalize_decoder_forcings`.

        A ``None`` value means no background exists yet (the first DA cycle). It
        becomes zeros *after* normalization, matching the ``torch.zeros_like`` that
        training applies to an already-normalized ``x``. Passing a raw zeros tensor
        instead would normalize to ``-mean/stdev`` and defeat the all-zero cold-start
        base that ``ClimatologySkipConnection(missing_value=0.0)`` relies on.

        Parameters
        ----------
        skip_input : dict[str, torch.Tensor | None]
            Raw per-dataset residual bases, each shape
            ``(batch, n_step_input, grid, variables)``, or ``None`` for "no
            background". Already-5-D tensors are passed through untouched.
        x : dict[str, torch.Tensor]
            The normalized (and sharded) model input, used as the shape reference
            for ``None`` entries.
        pre_processors : nn.ModuleDict
            Pre-processing modules keyed by dataset name.
        n_step_input : int
            Number of input timesteps.
        grid_shard_sizes : DatasetShardSizes, optional
            Per-dataset grid shard sizes; ``None`` means replicated.
        model_comm_group : ProcessGroup, optional
            Model communication group used when sharding.

        Returns
        -------
        dict[str, torch.Tensor]
            Normalized (and sharded) residual bases, one per dataset in ``x``.
        """
        normalized_si = {}
        for ds_name in x:
            si = skip_input.get(ds_name)
            if si is None:
                normalized_si[ds_name] = torch.zeros_like(x[ds_name])
                continue
            if si.ndim == 4:
                si = si[:, 0:n_step_input, None, ...]  # add dummy ensemble dimension as 3rd index
            if grid_shard_sizes is not None and grid_shard_sizes.get(ds_name) is not None:
                si = shard_tensor(si, -2, grid_shard_sizes[ds_name], model_comm_group)
            normalized_si[ds_name] = pre_processors[ds_name](si, in_place=False)
        return normalized_si

    @staticmethod
    def _apply_spatial_preprocessor(
        tensors: tuple[Tensor, ...],
        dataset_name: str,
        spatial_pre_processors: Optional[nn.ModuleDict],
        model_comm_group: Optional[ProcessGroup],
        grid_shard_sizes: DatasetShardSizes | None,
    ) -> tuple[tuple[Tensor, ...], DatasetShardSizes | None]:
        """Apply one dataset's spatial preprocessor to tensors sharing a source grid."""
        if spatial_pre_processors is None or dataset_name not in spatial_pre_processors:
            return tensors, grid_shard_sizes

        source_grid_shard_sizes = grid_shard_sizes[dataset_name] if grid_shard_sizes is not None else None
        projected_tensors = []
        output_grid_shard_sizes: ShardSizes = None
        for index, tensor in enumerate(tensors):
            projected_tensor, tensor_grid_shard_sizes = spatial_pre_processors[dataset_name](
                tensor,
                model_comm_group=model_comm_group,
                grid_shard_sizes=source_grid_shard_sizes,
            )
            if index == 0:
                output_grid_shard_sizes = tensor_grid_shard_sizes
            elif tensor_grid_shard_sizes != output_grid_shard_sizes:
                raise RuntimeError(
                    f"Spatial preprocessor for {dataset_name!r} returned inconsistent target-grid shard sizes."
                )
            projected_tensors.append(projected_tensor)

        if grid_shard_sizes is not None:
            grid_shard_sizes[dataset_name] = output_grid_shard_sizes
        return tuple(projected_tensors), grid_shard_sizes

    def predict_step(
        self,
        batch: dict[str, torch.Tensor],
        pre_processors: nn.ModuleDict,
        post_processors: nn.ModuleDict,
        n_step_input: int,
        model_comm_group: Optional[ProcessGroup] = None,
        gather_out: bool = True,
        spatial_pre_processors: Optional[nn.ModuleDict] = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Prediction step for the model.

        Base implementation applies pre-processing, performs a forward pass, and applies post-processing.
        Subclasses can override this for different behavior, such as transport sampling.

        Parameters
        ----------
        batch : torch.Tensor
            Input batched data (before pre-processing).
        pre_processors : nn.Module
            Pre-processing module.
        post_processors : nn.Module
            Post-processing module.
        n_step_input : int
            Number of input timesteps.
        model_comm_group : Optional[ProcessGroup]
            Process group for distributed training.
        gather_out : bool
            Whether to gather output tensors across distributed processes.
        spatial_pre_processors : Optional[nn.ModuleDict]
            Spatial preprocessors keyed by dataset name (e.g. CrossGridProjector).
            Applied after grid sharding but before normalisation.
        **kwargs
            Additional arguments.

        Returns
        -------
        dict[str, torch.Tensor]
            Model output (after post-processing).
        """
        with torch.no_grad():
            dataset_names = list(batch.keys())

            for dataset_name in dataset_names:
                assert len(batch[dataset_name].shape) == 4, (
                    f"The {dataset_name} input tensor has an incorrect shape: expected a 4-dimensional tensor, got {batch[dataset_name].shape}!"
                )
                # Dimensions are: batch, timesteps, grid, variables

            x = {}
            for dataset_name in dataset_names:
                x[dataset_name] = batch[dataset_name][
                    :, 0:n_step_input, None, ...
                ]  # add dummy ensemble dimension as 3rd index

            # Handle distributed processing
            grid_shard_sizes: DatasetShardSizes | None = None
            if model_comm_group is not None:
                grid_shard_sizes = {}
                for dataset_name in dataset_names:
                    grid_shard_sizes[dataset_name] = get_shard_sizes(
                        x[dataset_name], -2, model_comm_group=model_comm_group
                    )
                    x[dataset_name] = shard_tensor(
                        x[dataset_name], -2, grid_shard_sizes[dataset_name], model_comm_group
                    )

            # Spatial preprocessing: applied after grid sharding, before normalisation.
            for dataset_name in dataset_names:
                (projected_tensor,), grid_shard_sizes = self._apply_spatial_preprocessor(
                    (x[dataset_name],),
                    dataset_name,
                    spatial_pre_processors,
                    model_comm_group,
                    grid_shard_sizes,
                )
                x[dataset_name] = projected_tensor

            for dataset_name in dataset_names:
                x[dataset_name] = pre_processors[dataset_name](x[dataset_name], in_place=False)

            # Normalize any raw decoder forcings the same way as the inputs, and
            # shard them to match x. Training passes already-normalized/sharded
            # decoder forcings, so this branch only runs at inference time.
            decoder_forcings = kwargs.pop("decoder_forcings", None)
            if decoder_forcings is not None:
                decoder_forcings = self._normalize_decoder_forcings(
                    decoder_forcings,
                    pre_processors,
                    grid_shard_sizes=grid_shard_sizes,
                    model_comm_group=model_comm_group,
                )
                kwargs["decoder_forcings"] = decoder_forcings

            # Same for a raw skip-connection base. Done after x has been sharded and
            # pre-processed, since both are needed to match it.
            skip_input = kwargs.pop("skip_input", None)
            if skip_input is not None:
                kwargs["skip_input"] = self._normalize_skip_input(
                    skip_input,
                    x,
                    pre_processors,
                    n_step_input,
                    grid_shard_sizes=grid_shard_sizes,
                    model_comm_group=model_comm_group,
                )

            # Perform forward pass
            y_hat = self.forward(
                x,
                model_comm_group=model_comm_group,
                grid_shard_sizes=grid_shard_sizes,
                **kwargs,
            )

            # Apply post-processing (input-only datasets, i.e. without a decoder, have no output)
            for dataset_name in y_hat:
                y_hat[dataset_name] = post_processors[dataset_name](y_hat[dataset_name], in_place=False)

            # Gather output if needed
            if gather_out and model_comm_group is not None:
                assert grid_shard_sizes is not None
                for dataset_name in y_hat:
                    y_hat[dataset_name] = gather_tensor(
                        y_hat[dataset_name], -2, grid_shard_sizes[dataset_name], model_comm_group
                    )

        return y_hat

    @abstractmethod
    def fill_metadata(self, md_dict) -> None:
        """To be implemented in subclasses to fill model-specific metadata."""
        pass
