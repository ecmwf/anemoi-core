# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Optional

import einops
import torch
from hydra.utils import instantiate
from torch import Tensor
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.graphs.create import HeteroData
from anemoi.models.data.batch import Batch
from anemoi.models.distributed.graph import ensure_sharded
from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.distributed.shapes import DatasetShardSizes
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.distributed.utils import model_is_distributed
from anemoi.models.layers.graph_provider import BaseGraphProvider
from anemoi.models.layers.graph_provider import NoOpGraphProvider
from anemoi.models.layers.graph_provider import build_graph_provider
from anemoi.models.layers.graph_provider import check_layer_edges
from anemoi.models.layers.node_embedder import NOOP_NODE_EMBEDDER_TARGET
from anemoi.models.layers.node_embedder import NoOpNodeEmbedder
from anemoi.models.layers.node_embedder import is_noop_node_embedder_config
from anemoi.models.layers.processor import NoOpProcessor
from anemoi.models.models import BaseGraphModel
from anemoi.models.models.base import DatasetFusingStrategy
from anemoi.models.models.staged_decoder import StagedDecoderEdges
from anemoi.models.models.staged_decoder import staged_decoder_layouts
from anemoi.models.utils.config import COORDS_DIM
from anemoi.utils.config import DotDict

if TYPE_CHECKING:
    from anemoi.models.data.flat import FlatSource
    from anemoi.models.data.sources.base import BaseTemplate
    from anemoi.models.data.sources.base import Source

LOGGER = logging.getLogger(__name__)


def _uses_node_positions(component_config: DotDict) -> bool:
    """Whether a processor or mapper config asks for layers built on node positions."""
    return (
        component_config.get("attention_implementation") == "neighbourhood"
        or component_config.get("rotary_embeddings") is not None
    )


def latlons_to_sincos(latlon: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.sin(latlon), torch.cos(latlon)], dim=-1)


def gathered_batch_sizes(batch_sizes: tuple[int, ...] | None, shard_sizes: ShardSizes) -> tuple[int, ...] | None:
    """Return per-(sample, member) node counts for coordinates gathered across ``shard_sizes``.

    Dynamic graphs are built on the gathered coordinates, so their per-sample blocks must count
    all the gathered nodes, not just this rank's shard.

    Parameters
    ----------
    batch_sizes : tuple[int, ...] or None
        This rank's node count per ``(sample, member)``; ``None`` for gridded sources.
    shard_sizes : ShardSizes
        Per-rank node counts, or ``None`` when the source is not sharded. The observation
        reader sets them even for a single rank, where nothing is gathered.

    Returns
    -------
    tuple[int, ...] or None
        Node count per ``(sample, member)`` in the gathered coordinates.
    """
    if batch_sizes is None or shard_sizes is None or len(shard_sizes) == 1:
        return batch_sizes  # nothing is gathered
    if len(batch_sizes) != 1:
        msg = (
            "A sharded tabular source supports one sample with one ensemble member, but this one has "
            f"{len(batch_sizes)} (sample, member) blocks. Gathered rows are ordered by rank, so the "
            "nodes of one member are not contiguous and no per-member graph can be built on them."
        )
        raise NotImplementedError(msg)
    return (sum(shard_sizes),)


def _format_dims(dims: dict[str, int]) -> str:
    """Helper function. Prints one dataset per line, counts aligned, largest first so the odd one out stands out."""
    pad = max(len(name) for name in dims)
    ordered = sorted(dims.items(), key=lambda item: (-item[1], item[0]))
    return "\n".join(f"      {name:<{pad}}  {count}" for name, count in ordered)


def _mismatched_input_dims_message(encoder_name: str, in_dims: dict[str, int]) -> str:
    """Explain why a 'none' encoder cannot take source datasets with differing numbers of input channels."""
    return (
        f"Encoder '{encoder_name}' has dataset_fusing_strategy 'none', which feeds each source dataset "
        f"to the encoder mapper as is (NoOpNodeEmbedder), so all {len(in_dims)} of its source datasets must "
        f"have the same number of input channels. Got:\n"
        f"{_format_dims(in_dims)}\n"
        "    These are assembled encoder input channels (variables + coordinates + trainable node "
        "parameters + any timedelta node features), not raw variable counts.\n"
        "    To share one encoder across datasets with different input channels, set\n"
        f"        model.encoders.{encoder_name}.dataset_fusing_strategy: 'sequential'\n"
        f"        model.encoders.{encoder_name}.node_embedder:\n"
        "          _target_: anemoi.models.layers.node_embedder.LinearNodeEmbedder\n"
        f"          num_channels: {max(in_dims.values())}\n"
        "    which projects each dataset onto num_channels before the shared mapper.\n"
        "    Alternatively, give these datasets separate encoders if they should not share weights."
    )


def _several_sources_message(encoder_name: str, dataset_names: list[str]) -> str:
    """Explain why a 'none' encoder cannot encode several source datasets in one batch."""
    return (
        f"Encoder '{encoder_name}' has dataset_fusing_strategy 'none' but the batch holds "
        f"{len(dataset_names)} of its source datasets: {dataset_names}. 'none' does not fuse: it "
        "encodes one source dataset per batch, so several source_datasets are only valid when each "
        "batch carries one of them (e.g. multi-domain training with MultiDomainLoadingPolicy).\n"
        "    To encode several source datasets in the same batch, set\n"
        f"        model.encoders.{encoder_name}.dataset_fusing_strategy: 'sequential'\n"
        f"    with a model.encoders.{encoder_name}.node_embedder block, or give them separate encoders."
    )


def _mismatched_edge_dims_message(encoder_name: str, edge_dims: dict[str, int]) -> str:
    """Explain a per-source edge-dimension mismatch, which is a graph-config problem."""
    return (
        f"Encoder '{encoder_name}' has source datasets whose encoder graphs supply different edge "
        f"feature counts, so they cannot share one mapper. Got:\n"
        f"{_format_dims(edge_dims)}\n"
        "    The number of edge features comes from the graph, not the model: a static (gridded) source contributes "
        "the attributes named in the mapper's sub_graph_edge_attributes plus trainable_size, while a "
        "dynamic (observation) source contributes every attribute declared on its edges and no "
        "trainable parameters.\n"
        "    Align the 'attributes' of each source's '<dataset> -> hidden' edge in the graph config, "
        "or give these datasets separate encoders."
    )


def _mismatched_concat_channels_rows_message(encoder_name: str, rows: dict[str, tuple]) -> str:
    """Explain why the source datasets of a 'concat_channels' encoder cannot be concatenated node by node."""
    return (
        f"Encoder '{encoder_name}' has dataset_fusing_strategy 'concat_channels', which concatenates the channels "
        "of its source datasets node by node, so they must have the same nodes, split the same way across ranks. "
        "Got (rows, shard sizes):\n" + "\n".join(f"      {name}: {value}" for name, value in rows.items())
    )


@dataclass(frozen=True)
class EncoderSource:
    """One source dataset, assembled and paired with its encoder edges.

    Produced by _prepare_encoder_source and consumed by the fusing strategies, so that
    assembling a source is done identically however it is later encoded. A source that a
    'concat_channels' encoder encodes on the edges of its first source dataset has no edges of its own.
    """

    dataset_name: str
    x_data_latent: Tensor
    x_skip: Tensor | None
    edge_attr: Tensor | None
    edge_index: Tensor | None
    shard_info: BipartiteGraphShardInfo


def _check_layer_rows(layer: torch.nn.Module, label: str, dataset_name: str, is_tabular: bool) -> None:
    """Refuse a layer that needs the same number of rows in every sample on a tabular dataset.

    Such a layer (its class sets ``needs_equal_rows_per_sample``) splits the rows into equal blocks, one per
    sample. The number of observations of a tabular dataset varies between samples, so one sample would see the
    rows of another, or the rows would not split evenly.
    """
    if is_tabular and getattr(layer, "needs_equal_rows_per_sample", False):
        raise ValueError(
            f"{label} is a {type(layer).__name__}, whose attention needs the same number of rows in every sample, "
            f"but runs on {dataset_name!r}, a tabular dataset whose number of observations varies between "
            "samples; use a graph or point-wise mapper there."
        )


class AnemoiModelEncProcDec(BaseGraphModel):
    """Message passing graph neural network."""

    def __setstate__(self, state: dict) -> None:
        """To ensure compatibility with older checkpoints, we set an empty ``decoder_stage_graph_provider``."""
        super().__setstate__(state)
        if "decoder_stage_graph_provider" not in self._modules:
            self.decoder_stage_graph_provider = torch.nn.ModuleDict()

    def _configure_dynamic_node_attributes(self, dynamic_node_config: DotDict) -> None:
        """Instantiate runtime timedelta encoders for dynamic dataset nodes."""
        timedelta_target = "anemoi.graphs.nodes.attributes.Timedeltas"
        for dataset_name, node_config in dynamic_node_config.items():
            runtime_attributes = {}
            for attribute_name, attribute_config in (node_config.get("attributes") or {}).items():
                if attribute_config.get("_target_") != timedelta_target:
                    continue
                runtime_attributes[attribute_name] = instantiate(attribute_config, name=attribute_name)

            if runtime_attributes:
                self.dynamic_node_attributes[dataset_name] = runtime_attributes
                self.dynamic_node_attribute_dims[dataset_name] = sum(
                    attribute.ndim for attribute in runtime_attributes.values()
                )

    def _encode_dynamic_node_attributes(self, dataset_name: str, x_flat: "FlatSource") -> torch.Tensor | None:
        """Encode configured per-node runtime attributes."""
        attribute_builders = self.dynamic_node_attributes.get(dataset_name)
        if not attribute_builders:
            return None
        if x_flat.timedeltas is None:
            raise ValueError(
                f"Dataset {dataset_name!r} configures timedelta node attributes, "
                "but the batch does not provide timedeltas."
            )
        if x_flat.timedeltas.shape[0] != x_flat.coordinates.shape[0]:
            raise ValueError(
                f"Dataset {dataset_name!r} has {x_flat.timedeltas.shape[0]} timedeltas "
                f"for {x_flat.coordinates.shape[0]} coordinates."
            )

        features = [attribute.compute(x_flat.timedeltas) for attribute in attribute_builders.values()]
        return torch.cat(features, dim=-1)

    def _projecting_node_embedder(self, encoder_name: str) -> torch.nn.Module | None:
        """This encoder's node embedder if it changes its input, or None if the input passes through.

        None for a NoOpNodeEmbedder, and for encoders with no entry at all: models pickled before every
        encoder had a node embedder only hold the projecting ones.
        """
        if encoder_name not in self.encoder_src_projection:
            return None
        node_embedder = self.encoder_src_projection[encoder_name]
        return None if isinstance(node_embedder, NoOpNodeEmbedder) else node_embedder

    def _encoder_projects_sources(self, encoder_name: str) -> bool:
        """Whether this encoder maps its source datasets through a projecting node embedder.

        True for 'sequential' encoders. Once the node embedders are built this is read off the modules,
        so models pickled before node embedders were explicit (single-source 'sequential' without a
        projection) keep their behaviour. Before that (decoder target input channels are
        computed first) it follows the configured strategy.
        """
        if "encoder_src_projection" in self._modules:
            return self._projecting_node_embedder(encoder_name) is not None
        return self.encoder_fusing_strategy[encoder_name] == DatasetFusingStrategy.SEQUENTIAL

    def _project_source(
        self,
        encoder_name: str,
        dataset_name: str,
        x_data_latent: Tensor,
        src_shard_sizes: ShardSizes = None,
        model_comm_group: ProcessGroup | None = None,
    ) -> Tensor:
        """Apply this encoder's node embedder to one source dataset, unless it is a pass-through.

        Under model sharding a source that is replicated on every rank (``src_shard_sizes`` is
        None) is sharded before the node embedder and gathered after it. The node embedder is applied row by row,
        so its weight gradient on each rank then covers only that rank's rows, as the strategy's
        gradient scaling expects; applied to all rows it would be counted once per rank. The
        mapper still receives the replicated input it gets for an unprojected source.
        """
        node_embedder = self._projecting_node_embedder(encoder_name)
        if node_embedder is None:
            return x_data_latent
        # Indexed by dataset name rather than called: models pickled before LinearNodeEmbedder hold a plain ModuleDict.
        projection = node_embedder[dataset_name]
        if src_shard_sizes is not None or not model_is_distributed(model_comm_group):
            return projection(x_data_latent)
        x_shard, shard_sizes = ensure_sharded(x_data_latent, 0, None, model_comm_group)
        return gather_tensor(projection(x_shard), 0, shard_sizes, model_comm_group)

    def _build_encoding_networks(self, encoders_config: DotDict) -> None:
        """Instantiate one node embedder and one mapper per encoder.

        Requires self.encoder_graph_provider to be populated, since an encoder's edge
        dimension comes from its source datasets' graph providers.
        """
        # Node embedders keyed by encoder name: a NoOpNodeEmbedder for 'none' encoders, a projecting one
        # (per-dataset projections onto the mapper's input channels) for 'sequential' encoders. The
        # attribute name is part of the state-dict keys of the projecting ones.
        self.encoder_src_projection = torch.nn.ModuleDict()

        self.encoder = torch.nn.ModuleDict()
        for encoder_name, encoder_config in encoders_config.items():
            source_datasets = self.encoder2datasets[encoder_name]
            strategy = self.encoder_fusing_strategy[encoder_name]
            in_dims = {d: self.input_dim[d] for d in source_datasets}
            edge_dims = {
                d: self.encoder_graph_provider[d].edge_dim for d in source_datasets if d in self.encoder_graph_provider
            }
            if len(set(edge_dims.values())) > 1:
                raise ValueError(_mismatched_edge_dims_message(encoder_name, edge_dims))

            node_embedder_config = encoder_config.get("node_embedder")
            if strategy in (DatasetFusingStrategy.NONE, DatasetFusingStrategy.CONCAT_CHANNELS):
                # 'none' and 'concat_channels' never project: null or another node embedder falls back to the
                # pass-through one.
                if node_embedder_config is None or not is_noop_node_embedder_config(node_embedder_config):
                    node_embedder_config = DotDict({"_target_": NOOP_NODE_EMBEDDER_TARGET})
            if strategy == DatasetFusingStrategy.CONCAT_CHANNELS:
                # The mapper takes the concatenated input of all source datasets, as one source.
                in_dims = {source_datasets[0]: self.encoded_input_dim(source_datasets[0])}
            elif strategy == DatasetFusingStrategy.NONE and len(set(in_dims.values())) > 1:
                raise ValueError(_mismatched_input_dims_message(encoder_name, in_dims))
            layer_kernels = node_embedder_config.get("layer_kernels") or encoder_config.mapper.get("layer_kernels")
            node_embedder = instantiate(
                node_embedder_config,
                _recursive_=False,  # layer_kernels are instantiated by the node embedder
                in_channels=in_dims,
                layer_kernels=layer_kernels,
            )
            self.encoder_src_projection[encoder_name] = node_embedder
            in_channels_src = node_embedder.num_channels

            self.encoder[encoder_name] = instantiate(
                encoder_config.mapper,
                _recursive_=False,  # Avoids instantiation of layer_kernels here
                in_channels_src=in_channels_src,
                in_channels_dst=self.input_dim_latent,
                edge_dim=next(iter(edge_dims.values())),
                **self._mapper_node_coords(
                    f"encoder '{encoder_name}'",
                    encoder_config.mapper,
                    src_nodes=self.encoder2datasets[encoder_name],
                    dst_nodes=[self.dataset2hidden[d] for d in self.encoder2datasets[encoder_name]],
                ),
            )
            # A 'concat_channels' encoder runs on the edges of its first source dataset only.
            for dataset_name in self.encoder2datasets[encoder_name]:
                if self._concat_channels_follower(dataset_name):
                    continue
                label = f"The encoder '{encoder_name}'"
                check_layer_edges(
                    self.encoder[encoder_name],
                    self.encoder_graph_provider[dataset_name],
                    label,
                    dataset_name,
                    self.dataset2hidden[dataset_name],
                )
                _check_layer_rows(
                    self.encoder[encoder_name], label, dataset_name, not self.is_dataset_static[dataset_name]
                )

    def encoded_input_dim(self, dataset_name: str) -> int:
        """Input channels the encoder mapper takes for ``dataset_name``.

        The dataset's assembled input channels, or for a 'concat_channels' encoder those of all its source
        datasets together (with the coordinates only once, from the first source dataset).
        """
        encoder_name = self.dataset2encoder[dataset_name]
        if self.encoder_fusing_strategy[encoder_name] == DatasetFusingStrategy.CONCAT_CHANNELS:
            return sum(self.input_dim[d] for d in self.encoder2datasets[encoder_name])
        return self.input_dim[dataset_name]

    def _check_concat_channels_sources(self, static_graph: HeteroData, atol: float = 1e-6) -> None:
        """Check that the source datasets of each 'concat_channels' encoder sit on the same grid nodes.

        Coordinates are compared with a tolerance, since a node set built on the output grid of a
        spatial processor may be rounded differently from the native one.
        """
        for encoder_name, datasets in self.encoder2datasets.items():
            if self.encoder_fusing_strategy[encoder_name] != DatasetFusingStrategy.CONCAT_CHANNELS:
                continue
            tabular = [d for d in datasets if not self.is_dataset_static.get(d, True)]
            if tabular:
                raise ValueError(
                    f"Encoder '{encoder_name}' has dataset_fusing_strategy 'concat_channels', which concatenates the "
                    f"channels of its source datasets node by node, but {tabular} have no fixed grid. Use "
                    "'sequential' for them."
                )
            lead = static_graph[datasets[0]].x
            for dataset_name in datasets[1:]:
                coordinates = static_graph[dataset_name].x
                if coordinates.shape != lead.shape or not torch.allclose(coordinates, lead, rtol=0, atol=atol):
                    raise ValueError(
                        f"Encoder '{encoder_name}' has dataset_fusing_strategy 'concat_channels', which concatenates "
                        f"the channels of its source datasets node by node, but the nodes of '{dataset_name}' "
                        f"({coordinates.shape[0]}) differ from those of '{datasets[0]}' ({lead.shape[0]}). Build both node sets on the same grid, "
                        "e.g. on the output grid of a spatial processor."
                    )

    def _build_encoding_graphproviders(
        self, encoders_config: DotDict, static_graph: HeteroData, dynamic_graph_config: DotDict
    ) -> None:
        """Builds the graph providers for the encoding networks.

        A dataset that a 'concat_channels' encoder encodes on the edges of its first source dataset gets none.
        """
        self._check_concat_channels_sources(static_graph)

        self.encoder_graph_provider = torch.nn.ModuleDict()
        for dataset_name in self.dataset_names:
            if dataset_name not in self.input_datasets:
                LOGGER.info(
                    f"Dataset {dataset_name} is not part of the input as it doesn't have a corresponding encoder."
                )
                continue
            if self._concat_channels_follower(dataset_name):
                continue

            encoder_config = encoders_config[self.dataset2encoder[dataset_name]]
            hidden_name = self.dataset2hidden[dataset_name]

            self.encoder_graph_provider[dataset_name] = build_graph_provider(
                dataset_name, hidden_name, encoder_config.mapper, static_graph, dynamic_graph_config
            )

    def _build_processing_graphproviders(
        self, processor_config: DotDict, static_graph: HeteroData, dynamic_graph_config: DotDict
    ) -> None:
        """Builds the graph providers for the processor network."""

        self.processor_graph_provider = torch.nn.ModuleDict()
        for hidden_name in self.hidden_names:
            self.processor_graph_provider[hidden_name] = build_graph_provider(
                hidden_name, hidden_name, processor_config, static_graph, dynamic_graph_config
            )

    def _build_processing_networks(self, processor_config: DotDict) -> None:
        processor_edge_dims = [provider.edge_dim for provider in self.processor_graph_provider.values()]
        assert all(dim == processor_edge_dims[0] for dim in processor_edge_dims), (
            f"All hidden meshes must have the same processor edge dimension, got {processor_edge_dims}."
        )
        processor_edge_dim = processor_edge_dims[0]

        self.processor = instantiate(
            processor_config,
            _recursive_=False,  # Avoids instantiation of layer_kernels here
            edge_dim=processor_edge_dim,
            **self._processor_node_coords("processor", processor_config, nodes=self.hidden_names),
        )
        for hidden_name, provider in self.processor_graph_provider.items():
            check_layer_edges(self.processor, provider, "The processor", hidden_name, hidden_name)

        assert (
            isinstance(self.processor, NoOpProcessor)
            or self.processor.num_channels == self.latent_aggregator.hidden_dim
        ), (
            f"Processor number of channels ({self.processor.num_channels}) must match latent aggregator output channels"
            f" ({self.latent_aggregator.hidden_dim})."
        )

    def _build_decoding_graphproviders(
        self, decoders_config: DotDict, static_graph: HeteroData, dynamic_graph_config: DotDict
    ) -> None:
        """Builds the graph providers for the decoding network.

        ``decoder_graph_provider`` holds, for each target dataset, the edges of the mapper onto its
        nodes, from the node set given by ``decoder_source_nodes``. The other stages of a staged decoder get their
        edges from its ``StagedDecoderEdges`` in ``decoder_stage_graph_provider``.
        """
        layouts = staged_decoder_layouts(decoders_config)
        self.decoder_stage_graph_provider = torch.nn.ModuleDict()
        for decoder_name, layout in layouts.items():
            routes = {
                dataset_name: layout.route(self.dataset2hidden[dataset_name], dataset_name)
                for dataset_name in self.decoder2datasets[decoder_name]
            }
            self.decoder_stage_graph_provider[decoder_name] = StagedDecoderEdges(
                layout, routes, static_graph, dynamic_graph_config
            )

        self.decoder_graph_provider = torch.nn.ModuleDict()
        for dataset_name in self.dataset_names:
            if dataset_name not in self.target_datasets:
                LOGGER.info(
                    f"Dataset {dataset_name} is not part of the output as it doesn't have a corresponding decoder."
                )
                continue

            decoder_name = self.dataset2decoder[dataset_name]
            layout = layouts.get(decoder_name)
            if layout is not None and not layout.target_mapper_reads_edges:
                # As for the other stages of a staged decoder, a mapper that reads no edges gets none.
                provider = NoOpGraphProvider()
            else:
                # The provider reads which edge attributes to use and how many values to learn per edge from the
                # settings of the mapper onto the target nodes.
                mapper_config = (
                    layout.target_mapper_config if layout is not None else decoders_config[decoder_name].mapper
                )
                provider = build_graph_provider(
                    self.decoder_source_nodes(dataset_name),
                    dataset_name,
                    mapper_config,
                    static_graph,
                    dynamic_graph_config,
                )
            self.decoder_graph_provider[dataset_name] = provider

    def decoder_source_nodes(self, dataset_name: str) -> str:
        """The node set the decoder of ``dataset_name`` maps onto its nodes from.

        This is the hidden mesh, or for a staged decoder the node set before its mapper onto the target nodes.
        """
        decoder_name = self.dataset2decoder[dataset_name]
        if decoder_name in self.decoder_stage_graph_provider:
            return self.decoder_stage_graph_provider[decoder_name].target_source(dataset_name)
        return super().decoder_source_nodes(dataset_name)

    def _build_decoding_networks(self, decoders_config: DotDict) -> None:
        """Builds the decoding networks.

        Each stage of a staged decoder gets the number of features per edge from its graph providers and the
        width of the node features of each named node set it maps onto.
        """
        self.decoder = torch.nn.ModuleDict()
        for decoder_name, decoder_config in decoders_config.items():
            decoder_in_channels_dst = [self.target_dim[d] for d in self.decoder2datasets[decoder_name]]
            assert all(ch == decoder_in_channels_dst[0] for ch in decoder_in_channels_dst), (
                f"All datasets for decoder {decoder_name} must have the same target dimension, "
                f"but got {decoder_in_channels_dst}."
            )
            decoder_output_channels_dst = [self.output_dim[d] for d in self.decoder2datasets[decoder_name]]
            assert all(ch == decoder_output_channels_dst[0] for ch in decoder_output_channels_dst), (
                f"All datasets for decoder {decoder_name} must have the same output dimension, "
                f"but got {decoder_output_channels_dst}."
            )
            decoder_edge_dims = [self.decoder_graph_provider[d].edge_dim for d in decoder_config.target_datasets]
            assert all(dim == decoder_edge_dims[0] for dim in decoder_edge_dims), (
                f"All datasets for decoder {decoder_name} must have the same edge dimension, "
                f"but got {decoder_edge_dims}."
            )

            stage_kwargs = {}
            stage_edges = (
                self.decoder_stage_graph_provider[decoder_name] if decoder_name in self.decoder_node_sets else None
            )
            if stage_edges is not None:
                # The stages get no node coordinates, so none of them may build its attention from node positions.
                for index, stage in enumerate(decoder_config.mapper.stages):
                    layer_config = stage.get("processor") or stage.get("mapper")
                    if _uses_node_positions(layer_config):
                        raise ValueError(
                            f"Stage {index} of the decoder '{decoder_name}' uses node positions (neighbourhood "
                            "attention or rotary embeddings), which the stages of a StagedBackwardMapper do not "
                            "support yet."
                        )
                stage_kwargs = {
                    "stage_edge_dims": stage_edges.edge_dims(),
                    "node_channels": {
                        name: COORDS_DIM + self.node_attributes.num_trainable_parameters.get(name, 0)
                        for name in self.decoder_node_sets[decoder_name]
                    },
                }
            self.decoder[decoder_name] = instantiate(
                decoder_config.mapper,
                _recursive_=False,  # Avoids instantiation of layer_kernels here
                in_channels_src=self.latent_aggregator.hidden_dim,
                in_channels_dst=decoder_in_channels_dst[0],
                out_channels_dst=decoder_output_channels_dst[0],
                edge_dim=decoder_edge_dims[0],
                **stage_kwargs,
                **self._mapper_node_coords(
                    f"decoder '{decoder_name}'",
                    decoder_config.mapper,
                    src_nodes=[self.dataset2hidden[d] for d in decoder_config.target_datasets],
                    dst_nodes=decoder_config.target_datasets,
                ),
            )
            # A staged decoder checks each of its stages; a plain decoder is one mapper from the hidden mesh.
            if stage_edges is not None:
                stage_edges.check_stage_layers(
                    decoder_name,
                    self.decoder[decoder_name],
                    target_providers=self.decoder_graph_provider,
                    tabular_datasets=[name for name, is_static in self.is_dataset_static.items() if not is_static],
                )
            else:
                for dataset_name in self.decoder2datasets[decoder_name]:
                    label = f"The decoder '{decoder_name}'"
                    check_layer_edges(
                        self.decoder[decoder_name],
                        self.decoder_graph_provider[dataset_name],
                        label,
                        self.dataset2hidden[dataset_name],
                        dataset_name,
                    )
                    _check_layer_rows(
                        self.decoder[decoder_name], label, dataset_name, not self.is_dataset_static[dataset_name]
                    )

    def _build_networks(self, model_config: DotDict, static_graph: HeteroData, dynamic_graph_config: DotDict) -> None:
        """Builds the model components."""
        self._build_encoding_graphproviders(model_config.encoders, static_graph, dynamic_graph_config)
        self._build_encoding_networks(model_config.encoders)

        self._build_latent_aggregator(model_config.latent_aggregator)
        self._build_processing_graphproviders(model_config.processor, static_graph, dynamic_graph_config)
        self._build_processing_networks(model_config.processor)

        self._build_decoding_graphproviders(model_config.decoders, static_graph, dynamic_graph_config)
        self._build_decoding_networks(model_config.decoders)

    def _mapper_node_coords(
        self, component: str, mapper_config: DotDict, src_nodes: list[str], dst_nodes: list[str]
    ) -> dict[str, Tensor]:
        """Source and destination node coordinates for a mapper that uses node positions, else nothing."""
        if not _uses_node_positions(mapper_config):
            return {}
        return {
            "src_node_coords": self._shared_coordinates(component, src_nodes),
            "dst_node_coords": self._shared_coordinates(component, dst_nodes),
        }

    def _processor_node_coords(self, component: str, processor_config: DotDict, nodes: list[str]) -> dict[str, Tensor]:
        """Node coordinates for a processor that uses node positions, else nothing."""
        if not _uses_node_positions(processor_config):
            return {}
        return {"node_coords": self._shared_coordinates(component, nodes)}

    def _shared_coordinates(self, component: str, nodes: list[str]) -> Tensor:
        """Coordinates of the node sets one component runs on, which must all be the same nodes."""
        try:
            return self.graph_geometry.shared_coordinates(nodes)
        except KeyError as err:
            raise ValueError(
                f"The {component} uses node positions (neighbourhood attention or rotary embeddings), which only "
                f"gridded datasets and hidden meshes have. {err.args[0]}"
            ) from err
        except ValueError as err:
            raise ValueError(f"The {component} uses node positions, so it needs one set of nodes. {err}") from err

    def _assemble_input(
        self,
        x: "Source",
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
        dataset_name: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, "Source", ShardSizes, tuple[int, ...] | None, torch.Tensor | None]:
        assert dataset_name is not None, "dataset_name must be provided when using multiple datasets."

        x_flat: "FlatSource" = x.flatten()  # flatten data to (nodes, features)
        grid_shard_sizes = x_flat.shard_sizes
        batch_sizes = gathered_batch_sizes(x_flat.batch_sizes, grid_shard_sizes)

        # Only a dataset with a decoder has outputs to add its residual connection to. A dataset the model
        # only reads can still have one, to build the reference another dataset's tendencies are taken against.
        if dataset_name in self.residual and dataset_name in self.dataset2decoder:
            x_skip = self.residual[dataset_name](
                x.values,
                grid_shard_sizes=grid_shard_sizes,
                model_comm_group=model_comm_group,
                n_step_output=self.n_step_output[dataset_name],
            )
        else:
            x_skip = None

        inputs = [x_flat.values]
        if self._with_coordinates(dataset_name):
            inputs.append(latlons_to_sincos(x_flat.coordinates))
        dynamic_node_attributes = self._encode_dynamic_node_attributes(dataset_name, x_flat)
        if dynamic_node_attributes is not None:
            inputs.append(dynamic_node_attributes.to(device=x_flat.values.device, dtype=x_flat.values.dtype))

        if dataset_name in self.node_attributes:
            trainable_parameters = self.node_attributes(dataset_name, batch_size=batch_size)
            if grid_shard_sizes is not None:
                trainable_parameters = shard_tensor(trainable_parameters, 0, grid_shard_sizes, model_comm_group)

            inputs.append(trainable_parameters)

        x_data_latent = torch.cat(inputs, dim=-1)

        # gather full coordinates for correct graph building in the encoder
        coordinates = x_flat.coordinates
        timedeltas = x_flat.timedeltas
        if grid_shard_sizes is not None:
            coordinates = gather_tensor(coordinates, dim=0, sizes=grid_shard_sizes, mgroup=model_comm_group)
            if timedeltas is not None:
                timedeltas = gather_tensor(timedeltas, dim=0, sizes=grid_shard_sizes, mgroup=model_comm_group)

        return coordinates, x_data_latent, x_skip, grid_shard_sizes, batch_sizes, timedeltas

    def _assemble_target(
        self,
        x_input_data: "Source",
        x_encoded_data: Tensor | None,
        x_target_forcing: "Source",
        target_spec: "BaseTemplate",
        batch_size: int,
        grid_shard_sizes: DatasetShardSizes | None = None,
        model_comm_group: ProcessGroup | None = None,
        dataset_name: str | None = None,
    ) -> tuple[Tensor, Tensor, ShardSizes, tuple[int, ...] | None, Tensor | None]:
        """Assemble the decoder destination features for a single dataset.

        Concatenates the feature blocks listed in ``decoders_target_input`` for this dataset's
        decoder into the per-node vector fed to the decoder as ``x_dst``.

        Parameters
        ----------
        x_input_data : Source
            Input data view used by decoder features derived from model inputs.
        x_encoded_data : Tensor or None
            Encoder-updated source features, when requested by the decoder configuration.
        x_target_forcing : Source
            Target-side forcing data and coordinates used by decoder target features.
        target_spec : BaseTemplate
            What to decode for this dataset: its nodes (coordinates, timedeltas, sizes) and variables.
        batch_size : int
            Flattened batch size used to assemble target features.
        grid_shard_sizes : DatasetShardSizes or None, optional
            Optional explicit shard metadata; target-view metadata determines the assembled layout.
        model_comm_group : ProcessGroup or None, optional
            Model communication group used for sharding and gathering.
        dataset_name : str or None, optional
            Dataset whose decoder destination features are assembled.

        Returns
        -------
        target_coords : Tensor
            Coordinates of the target nodes, shape (N, 2) for lat/lon.
        x_target_latent : Tensor
            Latent features for the target nodes, shape (N, F) where F is the concatenated feature dimension.
        grid_shard_sizes : ShardSizes
            Shard sizes for the target nodes, or None if the dataset is not sharded.
        data_batch_sizes : tuple[int, ...] | None
            Batch sizes for the target nodes, or None if the dataset is not batched.
        target_timedeltas : Tensor | None
            Timedeltas for the target nodes, or None if the dataset does not have timedeltas (gridded).
        """
        assert dataset_name is not None, "dataset_name must be provided when using multiple datasets."

        flat_target_spec: "FlatSource" = target_spec.flatten()

        target_features = self.decoders_target_input[self.dataset2decoder[dataset_name]]
        x_target_node_features = target_features.tensor(
            x_input_data,
            x_encoded_data,
            x_target_forcing,
            flat_target_spec,
            batch_size=batch_size,
            grid_shard_sizes=grid_shard_sizes,
            model_comm_group=model_comm_group,
            dataset_name=dataset_name,
        )

        target_coords = flat_target_spec.coordinates
        target_timedeltas = flat_target_spec.timedeltas
        grid_shard_sizes = flat_target_spec.shard_sizes
        target_batch_sizes = gathered_batch_sizes(flat_target_spec.batch_sizes, grid_shard_sizes)
        if grid_shard_sizes is not None:
            target_coords = gather_tensor(target_coords, dim=0, sizes=grid_shard_sizes, mgroup=model_comm_group)
            if target_timedeltas is not None:
                target_timedeltas = gather_tensor(
                    target_timedeltas, dim=0, sizes=grid_shard_sizes, mgroup=model_comm_group
                )

        # Fail fast with a clear message if the decoder destination features do not line up with the
        # target nodes. Only valid when unsharded (under sharding the composite gathers
        # target_coords to full size while x_target_node_features stays local).
        if grid_shard_sizes is None:
            assert x_target_node_features.shape[0] == target_coords.shape[0], (
                f"Decoder x_dst rows ({x_target_node_features.shape[0]}) != target node count "
                f"({target_coords.shape[0]}) for dataset '{dataset_name}'. This usually means an "
                f"'encoded_data' target feature is used for a dataset whose input and target node "
                f"sets differ (e.g. tabular observations); use ['coordinates', 'target_forcings'] "
                f"instead."
            )

        return (
            target_coords,
            x_target_node_features,
            grid_shard_sizes,
            target_batch_sizes,
            target_timedeltas,
        )

    def _assemble_output(
        self,
        x_out: torch.Tensor,
        x_skip: torch.Tensor | None,
        template: "BaseTemplate",
        dtype: torch.dtype,
        dataset_name: str,
    ) -> "Source":
        # residual connection (just for the prognostic variables)
        assert dataset_name is not None, "dataset_name must be provided for multi-dataset case"

        # The decoder output becomes a source shaped and named like the template.
        pred = template.unflatten(x_out.to(torch.promote_types(dtype, torch.float32)))
        pred = self._add_residual(pred, x_skip, dataset_name)
        pred = self.boundings[dataset_name](pred)

        return pred

    def _add_residual(self, pred: "Source", x_skip: torch.Tensor | None, dataset_name: str) -> "Source":
        """Add the residual connection to the prognostic variables of ``pred``; the diagnostics stay as they are."""
        if x_skip is None:
            return pred
        assert x_skip.ndim == 5, (
            f"Residual must be (batch, time, ensemble, grid, variables), but got shape {x_skip.shape}"
        )
        assert x_skip.shape[1] == pred.values.shape[1], (
            f"Residual time dimension ({x_skip.shape[1]}) must match output time dimension ({pred.values.shape[1]})."
        )
        new_data = pred.values.clone()
        new_data[..., self._internal_output_idx[dataset_name]] += x_skip[..., self._internal_input_idx[dataset_name]]
        return pred.clone(values=new_data)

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

    def _prepare_encoder_source(
        self,
        x: "Source",
        *,
        dataset_name: str,
        batch_size: int,
        hidden_coordinates: Tensor,
        hidden_coordinates_batched: Tensor,
        hidden_batch_sizes: tuple[int, ...],
        shard_sizes_hidden: ShardSizes,
        model_comm_group: ProcessGroup | None = None,
    ) -> EncoderSource:
        """Assemble one source dataset and its encoder edges.

        A dataset without nodes in this batch is still returned, with zero rows and zero edges, so
        that the encoder still runs and contributes a latent (see ``_encoder_source_from_rows``).
        """
        assembled = self._assemble_input(
            x,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
            dataset_name=dataset_name,
        )
        return self._encoder_source_from_rows(
            dataset_name,
            assembled,
            batch_size=batch_size,
            hidden_coordinates=hidden_coordinates,
            hidden_coordinates_batched=hidden_coordinates_batched,
            hidden_batch_sizes=hidden_batch_sizes,
            shard_sizes_hidden=shard_sizes_hidden,
            model_comm_group=model_comm_group,
        )

    def _encoder_source_from_rows(
        self,
        dataset_name: str,
        assembled: tuple[Tensor, Tensor, Tensor | None, ShardSizes, tuple[int, ...] | None, Tensor | None],
        *,
        batch_size: int,
        hidden_coordinates: Tensor,
        hidden_coordinates_batched: Tensor,
        hidden_batch_sizes: tuple[int, ...],
        shard_sizes_hidden: ShardSizes,
        model_comm_group: ProcessGroup | None = None,
    ) -> EncoderSource:
        """Pair a dataset's assembled encoder rows with its encoder edges.

        ``assembled`` is what ``_assemble_input`` returns. Empty rows are not skipped: the encoder then
        runs with no edges and still updates the hidden nodes. Skipping would leave a model with a single
        source dataset without any latent, and would make a sample's latent depend on whether other
        samples in its batch have observations.
        """
        data_coords, x_data_latent, x_skip, shard_sizes_data, data_batch_sizes, data_timedeltas = assembled
        if self._concat_channels_follower(dataset_name):
            # Encoded on the edges of the first source dataset of its 'concat_channels' encoder.
            return EncoderSource(
                dataset_name=dataset_name,
                x_data_latent=x_data_latent,
                x_skip=x_skip,
                edge_attr=None,
                edge_index=None,
                shard_info=BipartiteGraphShardInfo(src_nodes=shard_sizes_data, dst_nodes=shard_sizes_hidden),
            )
        if data_coords.shape[0] == 0:
            LOGGER.debug(
                "No data points for dataset %s in the batch (data_coords.shape = %s), "
                + "will encode without edges ...",
                dataset_name,
                list(data_coords.shape),
            )

        graph_batch_kwargs = (
            {"src_batch_sizes": data_batch_sizes, "dst_batch_sizes": hidden_batch_sizes}
            if data_batch_sizes is not None
            else {}
        )
        edge_attr, edge_index, edge_shard_sizes = self.encoder_graph_provider[dataset_name].get_edges(
            batch_size=batch_size,
            src_coords=data_coords,
            dst_coords=hidden_coordinates_batched if data_batch_sizes is not None else hidden_coordinates,
            src_timedeltas=data_timedeltas,
            model_comm_group=model_comm_group,
            **graph_batch_kwargs,
        )

        edge_attr = edge_attr.to(dtype=x_data_latent.dtype)
        assert edge_index.shape[1] == edge_attr.shape[0], (
            f"Encoder edge_index shape {list(edge_index.shape)} does not match "
            f"edge_attr shape {list(edge_attr.shape)} for dataset {dataset_name}."
        )

        return EncoderSource(
            dataset_name=dataset_name,
            x_data_latent=x_data_latent,
            x_skip=x_skip,
            edge_attr=edge_attr,
            edge_index=edge_index,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=shard_sizes_data,  # None if not sharded (in_out_sharded=False)
                dst_nodes=shard_sizes_hidden,
                edges=edge_shard_sizes,
            ),
        )

    def _decode_rows(
        self,
        dataset_name: str,
        x_latent_proc: Tensor,
        assembled_target: tuple[Tensor, Tensor, ShardSizes, tuple[int, ...] | None, Tensor | None],
        *,
        batch_size: int,
        shard_sizes_hidden: ShardSizes,
        edge_dtype: torch.dtype,
        keep_x_dst_sharded: bool,
        model_comm_group: ProcessGroup | None = None,
        mapper_kwargs: dict | None = None,
        node_cond: Callable[[str], Tensor] | None = None,
    ) -> Tensor:
        """Decode the processed latent onto a dataset's target rows and return the decoder output.

        ``assembled_target`` is what ``_assemble_target`` returns (or rows built like it).
        ``mapper_kwargs`` are extra decoder arguments (e.g. the noise conditioning of a transport model).
        A staged decoder also gets the edges of its other stages and the node features of the node sets it maps
        onto; with ``node_cond``, which gives the conditioning on a named node set, also that conditioning.
        """
        target_coords, target_data_latent, shard_sizes_data, data_batch_sizes, data_timedeltas = assembled_target
        if target_coords.numel() == 0:
            LOGGER.debug(
                "No data points for dataset %s in the batch (data_coords.shape = %s), "
                + "will decode to a size-zero tensor ...",
                dataset_name,
                list(target_coords.shape),
            )
        device = x_latent_proc.device
        decoder_name = self.dataset2decoder[dataset_name]

        def coordinates(node_name: str) -> Tensor:
            return self._hidden_coordinates(node_name).to(device)

        # Edges onto the target nodes, from the hidden mesh or the node set a staged decoder moves from. Tabular
        # targets build them per batch, from one copy of the source nodes per sample and member.
        source_coordinates = coordinates(self.decoder_source_nodes(dataset_name))
        graph_batch_kwargs = {}
        if data_batch_sizes is not None:
            graph_batch_kwargs = {
                "src_batch_sizes": (source_coordinates.shape[0],) * batch_size,
                "dst_batch_sizes": data_batch_sizes,
            }
            source_coordinates = einops.repeat(source_coordinates, "n f -> (repeat n) f", repeat=batch_size)
        decoder_edge_attr, decoder_edge_index, dec_edge_shard_sizes = self.decoder_graph_provider[
            dataset_name
        ].get_edges(
            batch_size=batch_size,
            src_coords=source_coordinates,
            dst_coords=target_coords,
            dst_timedeltas=data_timedeltas,
            model_comm_group=model_comm_group,
            **graph_batch_kwargs,
        )
        decoder_edge_attr = decoder_edge_attr.to(dtype=edge_dtype)

        dec_shard_info = BipartiteGraphShardInfo(
            src_nodes=shard_sizes_hidden,
            dst_nodes=shard_sizes_data,  # None if not sharded
            edges=dec_edge_shard_sizes,
        )

        mapper_kwargs = dict(mapper_kwargs or {})
        if decoder_name in self.decoder_node_sets:
            node_sets = self.decoder_node_sets[decoder_name]
            mapper_kwargs["stage_edges"] = self.decoder_stage_graph_provider[decoder_name].stage_edges(
                dataset_name,
                coordinates=coordinates,
                target_coords=target_coords,
                data_timedeltas=data_timedeltas,
                data_batch_sizes=data_batch_sizes,
                batch_size=batch_size,
                device=device,
                dtype=edge_dtype,
                model_comm_group=model_comm_group,
            )
            mapper_kwargs["node_inputs"] = {
                name: self._static_node_features(name, batch_size, device, model_comm_group, dtype=edge_dtype)
                for name in node_sets
            }
            if node_cond is not None:
                mapper_kwargs["node_cond"] = {name: node_cond(name) for name in node_sets}

        return self.decoder[decoder_name](
            (x_latent_proc, target_data_latent),
            batch_size=batch_size,
            shard_info=dec_shard_info,
            edge_attr=decoder_edge_attr,
            edge_index=decoder_edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=keep_x_dst_sharded,
            **mapper_kwargs,
        )

    def _static_node_features(
        self,
        node_name: str,
        batch_size: int,
        device: torch.device,
        model_comm_group: ProcessGroup | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, ShardSizes]:
        """Features of the nodes of a static node set, one copy per sample and member, split across the group.

        Each node gets the sine and cosine of its coordinates and its learned node parameters, if any. With
        ``dtype`` the features are cast to it.
        """
        coordinates = self._hidden_coordinates(node_name).to(device)
        features = einops.repeat(latlons_to_sincos(coordinates), "n f -> (repeat n) f", repeat=batch_size)
        trainable_parameters = self.node_attributes(node_name, batch_size=batch_size)
        if trainable_parameters is not None:
            features = torch.cat([features, trainable_parameters], dim=-1)
        if dtype is not None:
            features = features.to(dtype)
        shard_sizes = get_shard_sizes(features, 0, model_comm_group)
        return shard_tensor(features, 0, shard_sizes, model_comm_group), shard_sizes

    def _initial_hidden_latent(
        self,
        hidden_name: str,
        *,
        batch_size: int,
        device: torch.device,
        model_comm_group: ProcessGroup | None = None,
    ) -> tuple[Tensor, Tensor, ShardSizes]:
        """The starting latent of a hidden mesh: its coordinates and trainable parameters, one copy per sample.

        Returns the mesh coordinates, the latent (sharded across the model group) and its shard sizes.
        """
        hidden_coordinates = self._hidden_coordinates(hidden_name).to(device)
        x_hidden_latent, shard_sizes_hidden = self._static_node_features(
            hidden_name, batch_size, device, model_comm_group
        )
        return hidden_coordinates, x_hidden_latent, shard_sizes_hidden

    @staticmethod
    def _hidden_edges(
        graph_provider: BaseGraphProvider,
        src_coordinates: Tensor,
        dst_coordinates: Tensor,
        x_latent: Tensor,
        *,
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
    ) -> tuple[Tensor, Tensor, ShardSizes]:
        """Edges between two hidden meshes (or within one), on the device and in the dtype of ``x_latent``."""
        edge_attr, edge_index, edge_shard_sizes = graph_provider.get_edges(
            src_coords=src_coordinates,
            dst_coords=dst_coordinates,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )
        return (
            edge_attr.to(device=x_latent.device, dtype=x_latent.dtype),
            edge_index.to(x_latent.device),
            edge_shard_sizes,
        )

    def _run_processor(
        self,
        processor: torch.nn.Module,
        graph_provider: BaseGraphProvider,
        x_latent: Tensor,
        *,
        hidden_coordinates: Tensor,
        shard_sizes_hidden: ShardSizes,
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
        **processor_kwargs,
    ) -> Tensor:
        """Run ``processor`` on the latent of one hidden mesh, over the edges of ``graph_provider``."""
        edge_attr, edge_index, edge_shard_sizes = self._hidden_edges(
            graph_provider,
            hidden_coordinates,
            hidden_coordinates,
            x_latent,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )
        return processor(
            x=x_latent,
            batch_size=batch_size,
            shard_info=GraphShardInfo(nodes=shard_sizes_hidden, edges=edge_shard_sizes),
            edge_attr=edge_attr,
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            **processor_kwargs,
        )

    def _process(
        self,
        x_latent: Tensor,
        *,
        hidden_name: str,
        hidden_coordinates: Tensor,
        shard_sizes_hidden: ShardSizes,
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
    ) -> Tensor:
        """Turn the aggregated latent on ``hidden_name`` into the latent the decoders read.

        Runs the processor on that mesh, with the latent skip connection when it is enabled.
        """
        x_latent_proc = self._run_processor(
            self.processor,
            self.processor_graph_provider[hidden_name],
            x_latent,
            hidden_coordinates=hidden_coordinates,
            shard_sizes_hidden=shard_sizes_hidden,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )

        if self.latent_skip:
            x_latent_proc = x_latent_proc + x_latent
        return x_latent_proc

    def _encode_sources(
        self,
        encoder_name: str,
        sources: list[EncoderSource],
        *,
        x_hidden_latent: Tensor,
        x_data_latent_dict: dict[str, Tensor],
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
        mapper_kwargs: dict[str, dict] | None = None,
    ) -> dict[str, Tensor]:
        """Encode one encoder's source datasets, returning its latents keyed by dataset name.

        With ``sequential`` every source dataset is projected by the encoder's node embedder and gets its
        own pass through the shared mapper against the same unmodified hidden latent, yielding
        its own latent; the latent aggregator combines them. With ``none`` the batch may hold only
        one of the encoder's source datasets, which is encoded unprojected. ``mapper_kwargs`` holds
        extra mapper arguments per dataset (e.g. the noise conditioning of a transport model).
        """
        if self.encoder_fusing_strategy[encoder_name] == DatasetFusingStrategy.NONE and len(sources) > 1:
            raise ValueError(_several_sources_message(encoder_name, [source.dataset_name for source in sources]))
        if self.encoder_fusing_strategy[encoder_name] == DatasetFusingStrategy.CONCAT_CHANNELS:
            return self._encode_concat_channels(
                encoder_name,
                sources,
                x_hidden_latent=x_hidden_latent,
                x_data_latent_dict=x_data_latent_dict,
                batch_size=batch_size,
                model_comm_group=model_comm_group,
                mapper_kwargs=mapper_kwargs,
            )

        projects = self._encoder_projects_sources(encoder_name)
        latents: dict[str, Tensor] = {}

        for source in sources:
            x_src = self._project_source(
                encoder_name,
                source.dataset_name,
                source.x_data_latent,
                src_shard_sizes=source.shard_info.src_nodes,
                model_comm_group=model_comm_group,
            )
            x_data_latent, x_latent = self.encoder[encoder_name](
                (x_src, x_hidden_latent),
                batch_size=batch_size,
                shard_info=source.shard_info,
                edge_attr=source.edge_attr,
                edge_index=source.edge_index,
                model_comm_group=model_comm_group,
                keep_x_dst_sharded=True,  # always keep x_latent sharded for the processor
                **(mapper_kwargs or {}).get(source.dataset_name, {}),
            )
            # Decoder target features expect the *assembled* (pre-projection) input channels, so a
            # projecting encoder reports its input rather than the mapper's src passthrough.
            x_data_latent_dict[source.dataset_name] = source.x_data_latent if projects else x_data_latent
            latents[source.dataset_name] = x_latent

        return latents

    def _encode_concat_channels(
        self,
        encoder_name: str,
        sources: list[EncoderSource],
        *,
        x_hidden_latent: Tensor,
        x_data_latent_dict: dict[str, Tensor],
        batch_size: int,
        model_comm_group: ProcessGroup | None = None,
        mapper_kwargs: dict[str, dict] | None = None,
    ) -> dict[str, Tensor]:
        """Encode all source datasets of a 'concat_channels' encoder in one pass.

        Their assembled inputs are concatenated along the channels, node by node, in the order listed
        under ``source_datasets``, and encoded with the edges (and the extra mapper arguments) of
        the first source dataset. The sources sit on the same nodes (``_check_concat_channels_sources``), so only
        the rows of the first source dataset carry the node coordinates (see ``_with_coordinates``).
        The one latent is named after the first source dataset. Every
        source dataset gets the concatenated encoder input as its encoded data, so its decoder sees the
        other datasets at its nodes too.
        """
        expected = self.encoder2datasets[encoder_name]
        present = [source.dataset_name for source in sources]
        if present != expected:
            raise ValueError(
                f"Encoder '{encoder_name}' has dataset_fusing_strategy 'concat_channels', which needs all its "
                f"source datasets {expected} in every batch; got {present}."
            )
        lead = sources[0]
        rows = {source.dataset_name: (source.x_data_latent.shape[0], source.shard_info.src_nodes) for source in sources}
        if any(value != rows[lead.dataset_name] for value in rows.values()):
            raise ValueError(_mismatched_concat_channels_rows_message(encoder_name, rows))

        x_src = torch.cat([source.x_data_latent for source in sources], dim=-1)
        x_data_latent, x_latent = self.encoder[encoder_name](
            (x_src, x_hidden_latent),
            batch_size=batch_size,
            shard_info=lead.shard_info,
            edge_attr=lead.edge_attr,
            edge_index=lead.edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=True,  # always keep x_latent sharded for the processor
            **(mapper_kwargs or {}).get(lead.dataset_name, {}),
        )
        for source in sources:
            x_data_latent_dict[source.dataset_name] = x_data_latent
        return {lead.dataset_name: x_latent}

    def forward(
        self,
        batch: Batch,
        target_forcings: Batch,
        target_template: dict[str, "BaseTemplate"],
        *,
        model_comm_group: Optional[ProcessGroup] = None,
        **kwargs,
    ) -> Batch:
        """Forward pass of the model.

        Parameters
        ----------
        batch : Batch
            Typed batch envelope. Each source's ``values`` carries the per-dataset input
            tensors; its ``coordinates`` carry the per-dataset coordinate
            tensors used by dynamic graph providers / node attributes. Per-dataset
            grid sharding is carried by the batch and read through the source
            views (``view.flatten().shard_sizes``).
        target_forcings : Batch
            Decoder conditioning: the forcing variables at the output valid times.
        target_template : dict[str, BaseTemplate]
            What to predict per decoded dataset: the output variables and target nodes.
        model_comm_group : Optional[ProcessGroup], optional
            Model communication group, by default None.
        **kwargs
            Additional keyword arguments forwarded to the mappers and processor.

        Returns
        -------
        Batch
            Output of the model, built by updating `target` per decoded dataset (sharded
            if the input is sharded).
        """
        dataset_names = list(batch.keys())

        # Extract and validate batch & ensemble sizes across datasets
        batch_size = batch.batch_size
        ensemble_sizes = {dataset_name: batch[dataset_name].ensemble_size for dataset_name in dataset_names}
        if len(set(ensemble_sizes.values())) != 1:
            raise ValueError("All datasets must have the same ensemble size")
        ensemble_size = next(iter(ensemble_sizes.values()))

        in_out_sharded = self._resolve_in_out_sharded(batch)
        for dataset_name in dataset_names:
            self._assert_valid_sharding(batch_size, ensemble_size, in_out_sharded[dataset_name], model_comm_group)

        # The graph and mappers operate on one node copy per sample and member.
        batch_size *= ensemble_size

        # Latents produced by the encoders, keyed by dataset name
        hidden_name = self._get_active_hidden_name(dataset_names)
        dataset_latents = {}
        x_skip_dict = {}
        x_data_latent_dict = {}

        # Prepare hidden latent
        hidden_coordinates, x_hidden_latent, shard_sizes_hidden = self._initial_hidden_latent(
            hidden_name, batch_size=batch_size, device=batch.device, model_comm_group=model_comm_group
        )
        hidden_coordinates_batched = einops.repeat(hidden_coordinates, "n f -> (repeat n) f", repeat=batch_size)
        hidden_batch_sizes = (hidden_coordinates.shape[0],) * batch_size

        # Encoders are iterated in config order, and their source datasets in the order listed
        # under `source_datasets`, so the fusing order is the one the user wrote down.
        for encoder_name, source_datasets in self.encoder2datasets.items():
            sources = []
            for dataset_name in source_datasets:
                if dataset_name not in batch:
                    continue

                source = self._prepare_encoder_source(
                    batch[dataset_name],
                    dataset_name=dataset_name,
                    batch_size=batch_size,
                    hidden_coordinates=hidden_coordinates,
                    hidden_coordinates_batched=hidden_coordinates_batched,
                    hidden_batch_sizes=hidden_batch_sizes,
                    shard_sizes_hidden=shard_sizes_hidden,
                    model_comm_group=model_comm_group,
                )
                x_skip_dict[dataset_name] = source.x_skip
                sources.append(source)

            if not sources:
                continue

            dataset_latents.update(
                self._encode_sources(
                    encoder_name,
                    sources,
                    x_hidden_latent=x_hidden_latent,
                    x_data_latent_dict=x_data_latent_dict,
                    batch_size=batch_size,
                    model_comm_group=model_comm_group,
                )
            )

        # Combine all encoded latents
        x_latent = self.latent_aggregator(x_hidden_latent, dataset_latents)

        # Processor
        x_latent_proc = self._process(
            x_latent,
            hidden_name=hidden_name,
            hidden_coordinates=hidden_coordinates,
            shard_sizes_hidden=shard_sizes_hidden,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )

        # Decoder
        x_out_dict = {}
        for dataset_name, target_dataset_template in target_template.items():
            if dataset_name not in self.target_datasets:
                continue

            target_coords, target_data_latent, shard_sizes_data, data_batch_sizes, data_timedeltas = (
                self._assemble_target(
                    batch[dataset_name],
                    x_data_latent_dict.get(dataset_name, None),
                    target_forcings.get(dataset_name, None),
                    target_dataset_template,
                    batch_size=batch_size,
                    model_comm_group=model_comm_group,
                    dataset_name=dataset_name,
                )
            )

            x_out = self._decode_rows(
                dataset_name,
                x_latent_proc,
                (target_coords, target_data_latent, shard_sizes_data, data_batch_sizes, data_timedeltas),
                batch_size=batch_size,
                shard_sizes_hidden=shard_sizes_hidden,
                edge_dtype=x_latent.dtype,
                keep_x_dst_sharded=in_out_sharded[dataset_name],  # keep x_out sharded iff in_out_sharded
                model_comm_group=model_comm_group,
            )

            x_out_dict[dataset_name] = self._assemble_output(
                x_out,
                x_skip_dict.get(dataset_name, None),
                target_dataset_template,
                dtype=x_out.dtype,
                dataset_name=dataset_name,
            )

        return Batch(x_out_dict)

    def fill_metadata(self, md_dict) -> None:
        pass
