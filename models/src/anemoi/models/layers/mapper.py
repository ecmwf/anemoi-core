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
from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import Tensor, nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import offload_wrapper
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.typing import Adj, PairTensor

from anemoi.models.distributed.graph import ensure_sharded, gather_tensor
from anemoi.models.distributed.khop_edges import (
    GraphPartition,
    build_graph_partition,
    build_graph_partition_from_shard_info,
    ensure_edges_are_dst_sorted,
    shard_edges_1hop,
    shard_graph_to_local,
)
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.block import GraphConvMapperBlock, GraphTransformerMapperBlock, TransformerMapperBlock
from anemoi.models.layers.data_extractor import build_data_extractor
from anemoi.models.layers.mlp import MLP, MLPImplementation
from anemoi.models.layers.neighbourhood_attention import LayerSplit, NeighbourhoodBand, build_grid_neighbourhood
from anemoi.models.layers.spherical_rotary import build_spherical_rotary
from anemoi.models.layers.utils import (
    compute_mlp_hidden_dim,
    load_layer_kernels,
    maybe_checkpoint,
    refuse_dropout_when_sharded,
    run_in_precision,
)
from anemoi.models.schemas.decoder import ComputePrecision
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)

# Number of chunks used in inference (https://github.com/ecmwf/anemoi-core/pull/406)
NUM_CHUNKS_INFERENCE = int(os.environ.get("ANEMOI_INFERENCE_NUM_CHUNKS", "1"))
NUM_CHUNKS_INFERENCE_MAPPER = int(os.environ.get("ANEMOI_INFERENCE_NUM_CHUNKS_MAPPER", NUM_CHUNKS_INFERENCE))


class BaseMapper(nn.Module, ABC):
    """Base Mapper from source dimension to destination dimension.

    Subclasses must implement pre_process() and post_process() methods
    specialized for their mapper type.
    """

    # Whether ``forward`` returns the updated source-node latent (width ``num_channels``) rather
    # than passing the source input through. It sets the width of the ``encoded_data`` decoder
    # target feature.
    returns_src_latent: bool = False

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        hidden_dim: int,
        out_channels_dst: Optional[int] = None,
        cpu_offload: bool = False,
        gradient_checkpointing: bool = True,
        layer_kernels: DotDict,
        **kwargs,
    ) -> None:
        """Initialize BaseMapper."""
        super().__init__()

        self.in_channels_src = in_channels_src
        self.in_channels_dst = in_channels_dst
        self.hidden_dim = hidden_dim
        self.out_channels_dst = out_channels_dst
        self.gradient_checkpointing = gradient_checkpointing
        self.layer_factory = load_layer_kernels(layer_kernels)

        self.proc = NotImplemented

    def offload_layers(self, cpu_offload):
        if cpu_offload:
            self.proc = nn.ModuleList([offload_wrapper(x) for x in self.proc])

    @abstractmethod
    def pre_process(self, x):
        pass

    @abstractmethod
    def post_process(self, x_dst):
        pass

    @abstractmethod
    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Optional[Tensor] = None,
        edge_index: Optional[Adj] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> Tensor | PairTensor:
        """Forward pass of the mapper.

        Parameters
        ----------
        x : PairTensor
            Input tensor pair (source, destination).
        batch_size : int
            Batch size.
        shard_info : BipartiteGraphShardInfo
            Shard metadata. Each field is a list of per-rank partition sizes
            along the sharded dimension, or None if the tensor is replicated.
        edge_attr : Tensor, optional
            Edge attributes (required for graph-based mappers).
        edge_index : Adj, optional
            Edge indices (required for graph-based mappers).
        model_comm_group : ProcessGroup, optional
            Model communication group.
        keep_x_dst_sharded : bool, optional
            Whether to keep destination sharded, by default False.
        edges_are_dst_sorted : bool, optional
            Whether `edge_index` and `edge_attr` are already ordered by destination node.
            Edges from graph providers already are. Pass False for custom full-graph
            edges that are not ordered this way. If edges are already sharded, each rank
            is expected to already have the right edges for its local destination nodes.
        **kwargs : dict
            Additional keyword arguments passed to the mapper implementation.
            When supported, ``cond=(cond_src, cond_dst)`` must have the same node
            ordering and sharding as ``x``. The mapper transforms conditioning
            alongside its corresponding node features.

        Returns
        -------
        Tensor or PairTensor
            Mapper output tensor or tensor pair.
        """
        pass


class GraphTransformerBaseMapper(BaseMapper, ABC):
    """Graph Transformer Base Mapper from hidden -> data or data -> hidden."""

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        num_heads: int,
        mlp_hidden_ratio: float,
        edge_dim: int,
        attn_channels: Optional[int] = None,
        qk_norm: bool = False,
        mlp_implementation: MLPImplementation = "mlp",
        cpu_offload: bool = False,
        layer_kernels: DotDict = None,
        shard_strategy: str = "edges",
        graph_attention_backend: str = "triton",
        edge_pre_mlp: bool = False,
        **kwargs,
    ) -> None:
        """Initialize GraphTransformerBaseMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Hidden dimension
        out_channels_dst : int, optional
            Output channels of the destination node, by default None
        num_chunks : int
            Number of chunks to split into
        num_heads: int
            Number of heads in transformer
        mlp_hidden_ratio: float
            ratio of mlp hidden dimension to embedding dimension
        edge_dim : int
            Edge feature dimension
        attn_channels : int, optional
            Internal attention width used for q/k/v and edge projections. If
            None, defaults to the hidden dimension. This allows reducing the
            number of channels used for the attention computation without
            changing the width of the surrounding MLPs.
        qk_norm : bool, optional
            Whether to use query and key normalization, default False
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        cpu_offload : bool, optional
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict, optional
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        shard_strategy : str, optional
            Strategy to shard tensors, by default "edges"
        graph_attention_backend: str, by default "triton"
            Backend to use for graph transformer conv, options are "triton" and "pyg"
        edge_pre_mlp: bool, by default False
            Allow for edge feature mixing
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            hidden_dim=num_channels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            layer_kernels=layer_kernels,
            **kwargs,
        )

        self.num_chunks = num_chunks

        Linear = self.layer_factory.Linear

        self.proc = GraphTransformerMapperBlock(
            in_channels=num_channels,
            hidden_dim=compute_mlp_hidden_dim(num_channels, mlp_hidden_ratio),
            out_channels=num_channels,
            attn_channels=attn_channels,
            num_heads=num_heads,
            edge_dim=edge_dim,
            qk_norm=qk_norm,
            mlp_implementation=mlp_implementation,
            layer_kernels=self.layer_factory,
            shard_strategy=shard_strategy,
            graph_attention_backend=graph_attention_backend,
            edge_pre_mlp=edge_pre_mlp,
        )

        self.offload_layers(cpu_offload)

        self.emb_nodes_dst = Linear(self.in_channels_dst, self.hidden_dim)

        self.shard_strategy = shard_strategy

        assert shard_strategy in ["heads", "edges"], (
            f"Invalid shard strategy '{shard_strategy}' for {self.__class__.__name__}. "
            f"Supported strategies are 'heads' and 'edges'."
        )

    def prepare_edge_sharding_wrapper(
        self,
        x: PairTensor,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        cond: Optional[tuple[Tensor, Tensor]] = None,
        edges_are_dst_sorted: bool = True,
    ):
        x_dst = x[1]
        num_dst = sum(shard_info.dst_nodes) if shard_info.dst_is_sharded() else x_dst.size(0)
        edge_attr, edge_index = ensure_edges_are_dst_sorted(
            edge_attr,
            edge_index,
            num_dst=num_dst,
            edges_are_sharded=shard_info.edges_are_sharded(),
            model_comm_group=model_comm_group,
            edges_are_dst_sorted=edges_are_dst_sorted,
        )

        # build a GraphPartition for the distributed shard (across GPUs)
        shard_partition = build_graph_partition_from_shard_info(
            edge_index,
            x,
            shard_info,
            model_comm_group,
        )

        # shard to local rank: gathers src, shards dst+edges, relabels dst, drops unconnected src
        (x_src, x_dst), edge_attr, edge_index, shard_info, cond = shard_graph_to_local(
            shard_partition,
            x,
            edge_attr,
            edge_index,
            shard_info,
            model_comm_group,
            cond=cond,
        )

        # build a second GraphPartition for local chunking within this shard
        num_chunks = max(self.num_chunks, NUM_CHUNKS_INFERENCE_MAPPER)
        chunk_partition = build_graph_partition(
            edge_index,
            num_parts=num_chunks,
            num_nodes=(x_src.shape[0], x_dst.shape[0]),
        )

        return x_src, x_dst, edge_attr, edge_index, shard_info, cond, chunk_partition

    def run_processor_chunk(
        self,
        chunk_partition: GraphPartition,
        chunk_id: int,
        x: tuple[Tensor, Tensor],
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
        cond: Optional[tuple[Tensor, Tensor]] = None,
        **kwargs,
    ) -> Tensor:
        # O(1) slicing: extract subgraph for this chunk
        (x_src_chunk, x_dst_chunk), edge_attr_chunk, edge_index_chunk, cond_chunk = chunk_partition.materialise(
            chunk_id, x, edge_attr, edge_index, cond=cond
        )
        chunk_size = (x_src_chunk.shape[0], x_dst_chunk.shape[0])

        # pre-process chunk, embedding x_src/x_dst
        x_src_chunk, x_dst_chunk = self.pre_process((x_src_chunk, x_dst_chunk))

        (_, x_dst_out), _ = self.proc(
            (x_src_chunk, x_dst_chunk),
            edge_attr_chunk,
            edge_index_chunk,
            shard_info,
            batch_size,
            chunk_size,
            model_comm_group,
            cond=cond_chunk,
            **kwargs,
        )

        return self.post_process(x_dst_out)

    def mapper_forward_with_edge_sharding(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        cond: Optional[tuple[Tensor, Tensor]] = None,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        x_src, x_dst, edge_attr, edge_index, shard_info, cond, chunk_partition = maybe_checkpoint(
            self.prepare_edge_sharding_wrapper,
            self.gradient_checkpointing,
            x,
            shard_info,
            batch_size,
            edge_attr,
            edge_index,
            model_comm_group,
            cond,
            edges_are_dst_sorted,
        )

        out_channels = self.out_channels_dst if self.out_channels_dst is not None else self.hidden_dim
        out_type = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x_dst.dtype
        out_dst = torch.empty((*x_dst.shape[:-1], out_channels), device=x_dst.device, dtype=out_type)

        for chunk_id in range(chunk_partition.num_parts):
            dst_range = chunk_partition._get_dst_range(chunk_id)
            out_dst[dst_range] = maybe_checkpoint(
                self.run_processor_chunk,
                self.gradient_checkpointing,
                chunk_partition,
                chunk_id,
                (x_src, x_dst),
                edge_attr,
                edge_index,
                shard_info,
                batch_size,
                model_comm_group,
                cond,
                edges_are_dst_sorted=True,  # ensured by prepare_edge_sharding_wrapper
                **kwargs,
            ).to(dtype=out_type)

        if not keep_x_dst_sharded:  # gather after processing chunks
            out_dst = gather_tensor(out_dst, 0, shard_info.dst_nodes, model_comm_group)

        return out_dst

    def mapper_forward_with_heads_sharding(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        cond: Optional[tuple[Tensor, Tensor]] = None,
        **kwargs,
    ) -> PairTensor:
        x_src, x_dst = x
        shard_sizes_src, shard_sizes_dst, shard_sizes_edges = (
            shard_info.src_nodes,
            shard_info.dst_nodes,
            shard_info.edges,
        )

        if shard_info.edges_are_sharded():
            # Heads sharding needs full edge_index — gather it
            edge_index = gather_tensor(edge_index, 1, shard_sizes_edges, model_comm_group)

        # ensure everything is sharded for all-all later
        x_src, shard_sizes_src = ensure_sharded(x_src, 0, shard_sizes_src, model_comm_group)
        x_dst, shard_sizes_dst = ensure_sharded(x_dst, 0, shard_sizes_dst, model_comm_group)
        edge_attr, shard_sizes_edges = ensure_sharded(edge_attr, 0, shard_sizes_edges, model_comm_group)
        if cond is not None:
            cond_src, _ = ensure_sharded(cond[0], 0, shard_info.src_nodes, model_comm_group)
            cond_dst, _ = ensure_sharded(cond[1], 0, shard_info.dst_nodes, model_comm_group)
            cond = (cond_src, cond_dst)
        size = (sum(shard_sizes_src), sum(shard_sizes_dst))

        # update ShardInfo
        shard_info = BipartiteGraphShardInfo(
            src_nodes=shard_sizes_src,
            dst_nodes=shard_sizes_dst,
            edges=shard_sizes_edges,
        )

        x_src, x_dst = self.pre_process((x_src, x_dst))

        (x_src, x_dst), edge_attr = self.proc(
            x=(x_src, x_dst),
            edge_attr=edge_attr,
            edge_index=edge_index,
            shard_info=shard_info,
            batch_size=batch_size,
            size=size,
            model_comm_group=model_comm_group,
            edges_are_dst_sorted=edges_are_dst_sorted,
            cond=cond,
            **kwargs,
        )

        x_dst = self.post_process(x_dst)

        if not keep_x_dst_sharded:  # gather after processing
            x_dst = gather_tensor(x_dst, 0, shard_info.dst_nodes, model_comm_group)

        return x_dst

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        refuse_dropout_when_sharded(self, model_comm_group)

        kwargs_forward = {
            "x": x,
            "batch_size": batch_size,
            "shard_info": shard_info,
            "edge_attr": edge_attr,
            "edge_index": edge_index,
            "model_comm_group": model_comm_group,
            "keep_x_dst_sharded": keep_x_dst_sharded,
            "edges_are_dst_sorted": edges_are_dst_sorted,
            **kwargs,
        }

        if self.shard_strategy == "edges":
            return self.mapper_forward_with_edge_sharding(**kwargs_forward)
        else:  # self.shard_strategy == "heads"
            return maybe_checkpoint(
                self.mapper_forward_with_heads_sharding,
                self.gradient_checkpointing,
                **kwargs_forward,
            )


class GraphTransformerForwardMapper(GraphTransformerBaseMapper):
    """Graph Transformer Mapper from data -> hidden."""

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        num_heads: int,
        mlp_hidden_ratio: float,
        edge_dim: int,
        attn_channels: Optional[int] = None,
        qk_norm: bool = False,
        mlp_implementation: MLPImplementation = "mlp",
        cpu_offload: bool = False,
        layer_kernels: DotDict = None,
        shard_strategy: str = "edges",
        graph_attention_backend: str = "triton",
        edge_pre_mlp: bool = False,
        **kwargs,
    ) -> None:
        """Initialize GraphTransformerForwardMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Hidden dimension
        out_channels_dst : int, optional
            Must remain ``None`` for forward graph-transformer mappers.
        num_chunks : int
            Number of chunks to split into
        num_heads: int
            Number of heads in transformer
        mlp_hidden_ratio: float
            ratio of mlp hidden dimension to embedding dimension
        edge_dim : int
            Edge feature dimension
        attn_channels : int, optional
            Internal attention width used for q/k/v and edge projections. If
            None, defaults to the hidden dimension. This allows reducing the
            number of channels used for the attention computation without
            changing the width of the surrounding MLPs.
        qk_norm : bool, optional
            Whether to use query and key normalization, default False
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        cpu_offload : bool
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
        shard_strategy : str, optional
            Strategy to shard tensors, by default "edges"
        graph_attention_backend: str, by default "triton"
            Backend to use for graph transformer conv, options are "triton" and "pyg"
        edge_pre_mlp: bool, by default False
            Allow for edge feature mixing
        """
        assert out_channels_dst is None, "GraphTransformerForwardMapper does not support out_channels_dst."
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            out_channels_dst=None,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            qk_norm=qk_norm,
            num_heads=num_heads,
            mlp_hidden_ratio=mlp_hidden_ratio,
            edge_dim=edge_dim,
            mlp_implementation=mlp_implementation,
            attn_channels=attn_channels,
            layer_kernels=layer_kernels,
            shard_strategy=shard_strategy,
            graph_attention_backend=graph_attention_backend,
            edge_pre_mlp=edge_pre_mlp,
            **kwargs,
        )

        self.emb_nodes_src = self.layer_factory.Linear(self.in_channels_src, self.hidden_dim)

    def pre_process(self, x):
        x_src, x_dst = x
        x_src = self.emb_nodes_src(x_src)
        x_dst = self.emb_nodes_dst(x_dst)
        return x_src, x_dst

    def post_process(self, x_dst, **kwargs):
        return x_dst

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = True,
        **kwargs,
    ) -> PairTensor:
        x_dst = super().forward(
            x,
            batch_size,
            shard_info,
            edge_attr,
            edge_index,
            model_comm_group,
            keep_x_dst_sharded,
            **kwargs,
        )
        return x[0], x_dst


class GraphTransformerBackwardMapper(GraphTransformerBaseMapper):
    """Graph Transformer Mapper from hidden -> data."""

    data_extractor_precision: ComputePrecision = "autocast"

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        num_heads: int,
        mlp_hidden_ratio: float,
        edge_dim: int,
        attn_channels: Optional[int] = None,
        qk_norm: bool = False,
        mlp_implementation: MLPImplementation = "mlp",
        initialise_data_extractor_zero: bool = False,
        data_extractor: Optional[DotDict] = None,
        data_extractor_precision: ComputePrecision = "autocast",
        cpu_offload: bool = False,
        layer_kernels: DotDict = None,
        shard_strategy: str = "edges",
        graph_attention_backend: str = "triton",
        edge_pre_mlp: bool = False,
        **kwargs,
    ) -> None:
        """Initialize GraphTransformerBackwardMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Hidden dimension
        out_channels_dst : int
            Output channels of the destination node
        num_chunks : int
            Number of chunks to split into
        num_heads: int
            Number of heads in transformer
        mlp_hidden_ratio: float
            Ratio of mlp hidden dimension to embedding dimension
        edge_dim : int
            Edge feature dimension
        attn_channels : int, optional
            Internal attention width used for q/k/v and edge projections. If
            None, defaults to the hidden dimension. This allows reducing the
            number of channels used for the attention computation without
            changing the width of the surrounding MLPs.
        qk_norm : bool, optional
            Whether to use query and key normalization, default False
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        initialise_data_extractor_zero : bool, default False:
            Whether to initialise the data extractor to zero
        data_extractor : DotDict, optional
            Hydra config for the decoder's output layer. Defaults to LinearDataExtractor.
        data_extractor_precision : ComputePrecision, default "autocast"
            Precision the data extractor runs in. "autocast" follows the surrounding
            autocast; a dtype name runs it in that dtype with autocast switched off.
        cpu_offload : bool, optional
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict, optional
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        shard_strategy : str, optional
            Strategy to shard tensors, by default "edges"
        graph_attention_backend: str, by default "triton"
            Backend to use for graph transformer conv, options are "triton" and "pyg"
        edge_pre_mlp: bool, by default False
            Allow for edge feature mixing
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            qk_norm=qk_norm,
            num_heads=num_heads,
            mlp_hidden_ratio=mlp_hidden_ratio,
            edge_dim=edge_dim,
            mlp_implementation=mlp_implementation,
            attn_channels=attn_channels,
            layer_kernels=layer_kernels,
            shard_strategy=shard_strategy,
            graph_attention_backend=graph_attention_backend,
            edge_pre_mlp=edge_pre_mlp,
            **kwargs,
        )

        if self.in_channels_src != self.hidden_dim:
            LOGGER.info(
                f"The processor latents are linearly projected from {self.in_channels_src} to {self.hidden_dim} channels."
            )
            self.emb_nodes_src = self.layer_factory.Linear(self.in_channels_src, self.hidden_dim)
        else:
            self.emb_nodes_src = nn.Identity()

        self.node_data_extractor = build_data_extractor(
            data_extractor,
            in_channels=self.hidden_dim,
            out_channels=self.out_channels_dst,
            zero_init=initialise_data_extractor_zero,
        )
        self.data_extractor_precision = data_extractor_precision

    def pre_process(self, x):
        x_src, x_dst = x
        x_src = self.emb_nodes_src(x_src)
        x_dst = self.emb_nodes_dst(x_dst)
        return x_src, x_dst

    def post_process(self, x_dst):
        return run_in_precision(self.node_data_extractor, x_dst, self.data_extractor_precision)


class GNNBaseMapper(BaseMapper, ABC):
    """Base for Graph Neural Network Mapper from hidden -> data or data -> hidden."""

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        mlp_extra_layers: int,
        edge_dim: int,
        mlp_hidden_ratio: float = 1.0,
        mlp_implementation: MLPImplementation = "mlp",
        cpu_offload: bool = False,
        layer_kernels: DotDict = None,
        **kwargs,
    ) -> None:
        """Initialize GNNBaseMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Hidden dimension
        out_channels_dst : int, optional
            Output channels of the destination node
        num_chunks : int
            Number of chunks to split into
        mlp_extra_layers : int
            Number of extra layers in MLP
        edge_dim : int
            Edge feature dimension
        mlp_hidden_ratio : float
            Ratio of MLP hidden dimension to hidden_dim. Default 1.0 preserves existing behaviour.
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        cpu_offload : bool, optional
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict, optional
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            hidden_dim=num_channels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            layer_kernels=layer_kernels,
            **kwargs,
        )

        self.emb_edges = MLP(
            in_features=edge_dim,
            hidden_dim=compute_mlp_hidden_dim(num_channels, mlp_hidden_ratio),
            out_features=num_channels,
            layer_kernels=self.layer_factory,
            n_extra_layers=mlp_extra_layers + 1,
            mlp_implementation=mlp_implementation,
        )

    def mapper_forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        x_src, x_dst = x
        shard_sizes_src, shard_sizes_dst, shard_sizes_edges = (
            shard_info.src_nodes,
            shard_info.dst_nodes,
            shard_info.edges,
        )

        # Ensure src and dst are sharded
        x_src, shard_sizes_src = ensure_sharded(x_src, 0, shard_sizes_src, model_comm_group)
        x_dst, shard_sizes_dst = ensure_sharded(x_dst, 0, shard_sizes_dst, model_comm_group)
        size = (sum(shard_sizes_src), sum(shard_sizes_dst))

        if not shard_info.edges_are_sharded():
            # Edges not pre-sharded, do 1-hop sorting and sharding here
            edge_attr, edge_index, shard_sizes_edges = shard_edges_1hop(
                edge_attr,
                edge_index,
                size[0],
                size[1],
                model_comm_group,
                edges_are_dst_sorted=edges_are_dst_sorted,
            )

        shard_info = BipartiteGraphShardInfo(
            src_nodes=shard_sizes_src,
            dst_nodes=shard_sizes_dst,
            edges=shard_sizes_edges,
        )

        edge_attr = self.emb_edges(edge_attr)

        x_src, x_dst = self.pre_process((x_src, x_dst))

        (x_src, x_dst), edge_attr = self.proc(
            (x_src, x_dst),
            edge_attr,
            edge_index,
            shard_info,
            model_comm_group,
            size=size,
            **kwargs,
        )

        x_dst = self.post_process(x_dst)

        if not keep_x_dst_sharded:
            x_dst = gather_tensor(x_dst, 0, shard_info.dst_nodes, model_comm_group)

        return x_src, x_dst

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        refuse_dropout_when_sharded(self, model_comm_group)
        return maybe_checkpoint(
            self.mapper_forward,
            self.gradient_checkpointing,
            x=x,
            batch_size=batch_size,
            shard_info=shard_info,
            edge_attr=edge_attr,
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=keep_x_dst_sharded,
            edges_are_dst_sorted=edges_are_dst_sorted,
            **kwargs,
        )


class GNNForwardMapper(GNNBaseMapper):
    """Graph Neural Network Mapper data -> hidden."""

    returns_src_latent = True

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        mlp_extra_layers: int,
        edge_dim: int,
        mlp_hidden_ratio: float = 1.0,
        mlp_implementation: MLPImplementation = "mlp",
        cpu_offload: bool = False,
        layer_kernels: DotDict,
        **kwargs,
    ) -> None:
        """Initialize GNNForwardMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Hidden dimension
        out_channels_dst : int
            Output channels of the destination node, by default None
        num_chunks: int
            Number of chunks to split into
        mlp_extra_layers : int
            Number of extra layers in MLP
        edge_dim : int
            Edge feature dimension
        mlp_hidden_ratio : float
            Ratio of MLP hidden dimension to hidden_dim. Default 1.0 preserves existing behaviour.
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        cpu_offload : bool, optional
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            mlp_extra_layers=mlp_extra_layers,
            edge_dim=edge_dim,
            mlp_hidden_ratio=mlp_hidden_ratio,
            mlp_implementation=mlp_implementation,
            layer_kernels=layer_kernels,
            **kwargs,
        )

        mlp_hidden_dim = compute_mlp_hidden_dim(num_channels, mlp_hidden_ratio)

        self.proc = GraphConvMapperBlock(
            in_channels=num_channels,
            out_channels=num_channels,
            layer_kernels=self.layer_factory,
            mlp_extra_layers=mlp_extra_layers,
            mlp_hidden_ratio=mlp_hidden_ratio,
            mlp_implementation=mlp_implementation,
            update_src_nodes=True,
            num_chunks=num_chunks,
        )

        self.offload_layers(cpu_offload)

        self.emb_nodes_src = MLP(
            in_features=in_channels_src,
            hidden_dim=mlp_hidden_dim,
            out_features=num_channels,
            layer_kernels=self.layer_factory,
            n_extra_layers=mlp_extra_layers + 1,
            mlp_implementation=mlp_implementation,
        )

        self.emb_nodes_dst = MLP(
            in_features=in_channels_dst,
            hidden_dim=mlp_hidden_dim,
            out_features=num_channels,
            layer_kernels=self.layer_factory,
            n_extra_layers=mlp_extra_layers + 1,
            mlp_implementation=mlp_implementation,
        )

    def mapper_forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        """Update source features while preserving their input layout."""

        x_src, x_dst = x
        shard_sizes_src = shard_info.src_nodes
        src_is_sharded = shard_info.src_is_sharded()

        if not src_is_sharded:
            # Retain the source partition for gathering the updated rows below.
            x_src, shard_sizes_src = ensure_sharded(x_src, 0, shard_sizes_src, model_comm_group)
            shard_info = BipartiteGraphShardInfo(
                src_nodes=shard_sizes_src,
                dst_nodes=shard_info.dst_nodes,
                edges=shard_info.edges,
            )

        x_src, x_dst = super().mapper_forward(
            (x_src, x_dst),
            batch_size,
            shard_info,
            edge_attr,
            edge_index,
            model_comm_group,
            keep_x_dst_sharded,
            edges_are_dst_sorted=edges_are_dst_sorted,
            **kwargs,
        )
        # Restore the input source layout independently of the destination layout.
        if not src_is_sharded:
            x_src = gather_tensor(x_src, 0, shard_sizes_src, model_comm_group)

        return x_src, x_dst

    def pre_process(self, x):
        x_src, x_dst = x
        x_src = self.emb_nodes_src(x_src)
        x_dst = self.emb_nodes_dst(x_dst)
        return x_src, x_dst

    def post_process(self, x_dst, **kwargs):
        return x_dst


class GNNBackwardMapper(GNNBaseMapper):
    """Graph Neural Network Mapper from hidden -> data."""

    data_extractor_precision: ComputePrecision = "autocast"

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        mlp_extra_layers: int,
        edge_dim: int,
        mlp_hidden_ratio: float = 1.0,
        mlp_implementation: MLPImplementation = "mlp",
        data_extractor_precision: ComputePrecision = "autocast",
        cpu_offload: bool = False,
        layer_kernels: DotDict,
        **kwargs,
    ) -> None:
        """Initialize GNNBackwardMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Number of channels in the hidden layers
        out_channels_dst : int
            Output channels of the destination node
        num_chunks: int
            Number of chunks to split into
        mlp_extra_layers : int
            Number of extra layers in MLP
        edge_dim : int
            Edge feature dimension
        mlp_hidden_ratio : float
            Ratio of MLP hidden dimension to hidden_dim. Default 1.0 preserves existing behaviour.
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        data_extractor_precision : ComputePrecision, default "autocast"
            Precision the data extractor runs in. "autocast" follows the surrounding
            autocast; a dtype name runs it in that dtype with autocast switched off.
        cpu_offload : bool
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            mlp_extra_layers=mlp_extra_layers,
            edge_dim=edge_dim,
            mlp_hidden_ratio=mlp_hidden_ratio,
            mlp_implementation=mlp_implementation,
            layer_kernels=layer_kernels,
            **kwargs,
        )

        mlp_hidden_dim = compute_mlp_hidden_dim(num_channels, mlp_hidden_ratio)

        self.proc = GraphConvMapperBlock(
            in_channels=num_channels,
            out_channels=num_channels,
            layer_kernels=self.layer_factory,
            mlp_extra_layers=mlp_extra_layers,
            mlp_hidden_ratio=mlp_hidden_ratio,
            mlp_implementation=mlp_implementation,
            update_src_nodes=False,
            num_chunks=num_chunks,
        )

        self.offload_layers(cpu_offload)

        self.node_data_extractor = MLP(
            in_features=self.hidden_dim,
            hidden_dim=mlp_hidden_dim,
            out_features=self.out_channels_dst,
            layer_kernels=self.layer_factory,
            n_extra_layers=mlp_extra_layers + 1,
            layer_norm=False,
            final_activation=False,
            mlp_implementation=mlp_implementation,
        )
        self.data_extractor_precision = data_extractor_precision

        self.emb_nodes_dst = None
        if in_channels_dst != num_channels:
            self.emb_nodes_dst = MLP(
                in_features=in_channels_dst,
                hidden_dim=mlp_hidden_dim,
                out_features=num_channels,
                layer_kernels=self.layer_factory,
                n_extra_layers=mlp_extra_layers + 1,
                mlp_implementation=mlp_implementation,
            )

    def pre_process(self, x):
        x_src, x_dst = x
        if self.emb_nodes_dst is not None:
            x_dst = self.emb_nodes_dst(x_dst)
        return x_src, x_dst

    def post_process(self, x_dst):
        return run_in_precision(self.node_data_extractor, x_dst, self.data_extractor_precision)

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Tensor,
        edge_index: Adj,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> Tensor:

        _, x_dst = super().forward(
            x,
            batch_size,
            shard_info,
            edge_attr,
            edge_index,
            model_comm_group,
            keep_x_dst_sharded,
            edges_are_dst_sorted=edges_are_dst_sorted,
            **kwargs,
        )
        return x_dst


class PointWiseMapper(BaseMapper, ABC):
    """PointWise Mapper from hidden -> data or data -> hidden."""

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        cpu_offload: bool = False,
        gradient_checkpointing: bool = True,
        layer_kernels: dict | None = None,
    ):
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            hidden_dim=num_channels,
            cpu_offload=cpu_offload,
            gradient_checkpointing=gradient_checkpointing,
            layer_kernels=layer_kernels,
        )

    def mapper_forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
    ) -> PairTensor:
        x_src, x_dst = x

        # Ensure src is sharded
        x_src, shard_sizes_src = ensure_sharded(x_src, 0, shard_info.src_nodes, model_comm_group)

        x_dst = self.pre_process((x_src, x_dst))

        x_dst = self.post_process(x_dst)

        if not keep_x_dst_sharded:
            x_dst = gather_tensor(x_dst, 0, shard_sizes_src, model_comm_group)

        return x_dst

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Optional[Tensor] = None,
        edge_index: Optional[Adj] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        refuse_dropout_when_sharded(self, model_comm_group)
        return maybe_checkpoint(
            self.mapper_forward,
            self.gradient_checkpointing,
            x=x,
            batch_size=batch_size,
            shard_info=shard_info,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=keep_x_dst_sharded,
        )


class PointWiseForwardMapper(PointWiseMapper):
    """PointWise Mapper from data -> hidden."""

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        cpu_offload: bool = False,
        gradient_checkpointing: bool = True,
        layer_kernels: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            cpu_offload=cpu_offload,
            gradient_checkpointing=gradient_checkpointing,
            layer_kernels=layer_kernels,
        )
        self.emb_nodes_src = self.layer_factory.Linear(self.in_channels_src, self.hidden_dim)

    def pre_process(self, x):
        x_src, x_dst = x
        return self.emb_nodes_src(x_src)

    def post_process(self, x_dst):
        return x_dst

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Optional[Tensor] = None,
        edge_index: Optional[Adj] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        x_dst = super().forward(
            x,
            batch_size,
            shard_info,
            edge_attr,
            edge_index,
            model_comm_group,
            keep_x_dst_sharded,
            **kwargs,
        )
        return x[0], x_dst


class PointWiseBackwardMapper(PointWiseMapper):
    """PointWise Mapper from hidden -> data."""

    data_extractor_precision: ComputePrecision = "autocast"

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: int,
        initialise_data_extractor_zero: bool = False,
        data_extractor: dict | None = None,
        data_extractor_precision: ComputePrecision = "autocast",
        cpu_offload: bool = False,
        gradient_checkpointing: bool = True,
        layer_kernels: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            cpu_offload=cpu_offload,
            gradient_checkpointing=gradient_checkpointing,
            layer_kernels=layer_kernels,
        )
        self.out_channels_dst = out_channels_dst

        self.node_data_extractor = build_data_extractor(
            data_extractor,
            in_channels=self.hidden_dim,
            out_channels=self.out_channels_dst,
            zero_init=initialise_data_extractor_zero,
            layer_kernels=layer_kernels or None,
        )
        self.data_extractor_precision = data_extractor_precision

    def pre_process(self, x):
        x_src, x_dst = x
        return x_src

    def post_process(self, x_dst):
        return run_in_precision(self.node_data_extractor, x_dst, self.data_extractor_precision)


class TransformerBaseMapper(BaseMapper, ABC):
    """Transformer Base Mapper from hidden -> data or data -> hidden."""

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        num_heads: int,
        mlp_hidden_ratio: float,
        attn_channels: Optional[int] = None,
        window_size: Optional[int] = None,
        dropout_p: float = 0.0,
        qk_norm: bool = False,
        mlp_implementation: MLPImplementation = "mlp",
        attention_implementation: str = "scaled_dot_product_attention",
        cpu_offload: bool = False,
        layer_kernels: DotDict,
        neighbourhood: Optional[dict] = None,
        rotary_embeddings: Optional[dict] = None,
        src_node_coords: Optional[Tensor] = None,
        dst_node_coords: Optional[Tensor] = None,
        **kwargs,
    ) -> None:
        """Initialize TransformerBaseMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Number of channels in the hidden layers
        out_channels_dst : int, optional
            Output channels of the destination node, by default None
        mlp_hidden_ratio: float
            Ratio of mlp hidden dimension to embedding dimension
        attn_channels : int, optional
            Internal attention width used for q/k/v projections. If None,
            defaults to the hidden dimension. This allows reducing the number
            of channels used for the attention computation without changing
            the width of the surrounding MLPs.
        qk_norm: bool, optional
            Normalize query and key, by default False
        dropout_p: float, optional
            Dropout probability used for multi-head self attention, default 0.1
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        attention_implementation: str
            A predefined string which selects which underlying attention
            implementation, by default "scaled_dot_product_attention"
        window_size: int, optional
            1/2 size of shifted window for attention computation, by default None
        cpu_offload : bool
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        neighbourhood : dict, optional
            Settings of attention_implementation "neighbourhood"; see
            :func:`anemoi.models.layers.neighbourhood_attention.build_grid_neighbourhood`
        rotary_embeddings : dict, optional
            Rotary position embeddings; see :func:`anemoi.models.layers.spherical_rotary.build_spherical_rotary`
        src_node_coords : Tensor, optional
            Latitude and longitude of the source nodes in radians
        dst_node_coords : Tensor, optional
            Latitude and longitude of the destination nodes in radians
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            hidden_dim=num_channels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            layer_kernels=layer_kernels,
            cpu_offload=cpu_offload,
            **kwargs,
        )

        grid_neighbourhood = build_grid_neighbourhood(
            attention_implementation, neighbourhood, src_node_coords, query_coords=dst_node_coords
        )
        self.proc = TransformerMapperBlock(
            num_channels=num_channels,
            hidden_dim=compute_mlp_hidden_dim(num_channels, mlp_hidden_ratio),
            attn_channels=attn_channels,
            num_heads=num_heads,
            window_size=window_size,
            layer_kernels=self.layer_factory,
            dropout_p=dropout_p,
            qk_norm=qk_norm,
            mlp_implementation=mlp_implementation,
            attention_implementation=attention_implementation,
            neighbourhood=grid_neighbourhood,
            rotary=build_spherical_rotary(
                rotary_embeddings, (attn_channels or num_channels) // num_heads, dst_node_coords, src_node_coords
            ),
        )

        # How neighbourhood attention splits the work into bands, or None (see forward_in_bands).
        self.split: Optional[LayerSplit] = (
            None if grid_neighbourhood is None else grid_neighbourhood.layer_split(cpu_offload)
        )

        self.offload_layers(cpu_offload)

        self.emb_nodes_dst = nn.Linear(self.in_channels_dst, self.hidden_dim)

    def mapper_forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        cond: Optional[tuple[Tensor, Tensor]] = None,
    ) -> PairTensor:
        x_src, x_dst = x
        shard_sizes_src, shard_sizes_dst = shard_info.src_nodes, shard_info.dst_nodes

        # Ensure src and dst are sharded
        x_src, shard_sizes_src = ensure_sharded(x_src, 0, shard_sizes_src, model_comm_group)
        x_dst, shard_sizes_dst = ensure_sharded(x_dst, 0, shard_sizes_dst, model_comm_group)
        if cond is not None:
            cond_src, _ = ensure_sharded(cond[0], 0, shard_info.src_nodes, model_comm_group)
            cond_dst, _ = ensure_sharded(cond[1], 0, shard_info.dst_nodes, model_comm_group)
            cond = (cond_src, cond_dst)

        shard_info = BipartiteGraphShardInfo(
            src_nodes=shard_sizes_src,
            dst_nodes=shard_sizes_dst,
            edges=shard_info.edges,
        )

        x_src, x_dst = self.pre_process((x_src, x_dst))

        (x_src, x_dst), _ = self.proc(
            (x_src, x_dst),
            shard_info,
            batch_size,
            model_comm_group,
            cond=cond,
        )

        x_dst = self.post_process(x_dst)

        if not keep_x_dst_sharded:
            x_dst = gather_tensor(x_dst, 0, shard_info.dst_nodes, model_comm_group)

        return x_dst

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Optional[Tensor] = None,
        edge_index: Optional[Adj] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        edges_are_dst_sorted: bool = True,
        **kwargs,
    ) -> PairTensor:
        refuse_dropout_when_sharded(self, model_comm_group)
        sharded = model_comm_group is not None and model_comm_group.size() > 1
        if self.split is not None and self.split.used(sharded):
            return self.forward_in_bands(
                x, batch_size, shard_info, model_comm_group, keep_x_dst_sharded, cond=kwargs.get("cond")
            )
        return maybe_checkpoint(
            self.mapper_forward,
            self.gradient_checkpointing,
            x=x,
            batch_size=batch_size,
            shard_info=shard_info,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=keep_x_dst_sharded,
            **kwargs,
        )

    def forward_in_bands(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        cond: Optional[tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        """Run the mapper band by band, with one checkpoint per band, to save memory.

        Each band runs the whole mapper for its destination points. Across GPUs, each GPU first
        fetches the points its bands need, then runs them without communication. The output is
        gathered onto every GPU unless ``keep_x_dst_sharded``.
        """
        x_src, x_dst = x
        sharded = model_comm_group is not None and model_comm_group.size() > 1
        if sharded:
            assert batch_size == 1, "Only batch size of 1 is supported when model is sharded across GPUs"
            if cond is not None:
                cond = (
                    ensure_sharded(cond[0], 0, shard_info.src_nodes, model_comm_group)[0],
                    ensure_sharded(cond[1], 0, shard_info.dst_nodes, model_comm_group)[0],
                )
            x_src, src_sizes = ensure_sharded(x_src, 0, shard_info.src_nodes, model_comm_group)
            x_dst, dst_sizes = ensure_sharded(x_dst, 0, shard_info.dst_nodes, model_comm_group)
        else:
            src_sizes = dst_sizes = None
        work = self.split.work(
            batch_size,
            x_src.device,
            model_comm_group if sharded else None,
            query_shard_sizes=dst_sizes,
            key_shard_sizes=src_sizes,
        )

        x_src, x_dst = work.gather_keys(x_src), work.gather_queries(x_dst)
        if cond is not None:
            cond = (work.gather_keys(cond[0]), work.gather_queries(cond[1]))

        out = None
        for band in work.bands:
            band_cond = None if cond is None else (work.keys_of(cond[0], band), work.queries_of(cond[1], band))
            out_band = maybe_checkpoint(
                self.forward_band,
                self.gradient_checkpointing,
                work.keys_of(x_src, band),
                work.queries_of(x_dst, band),
                band,
                band_cond,
            )
            out = work.keep(out, out_band, band)
        out = out.view(batch_size * work.num_own_queries, -1)

        if sharded and not keep_x_dst_sharded:
            out = gather_tensor(out, 0, dst_sizes, model_comm_group)
        return out

    def forward_band(
        self,
        x_src: Tensor,
        x_dst: Tensor,
        band: NeighbourhoodBand,
        cond: Optional[tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        """The mapper for one band: embeddings, transformer block and output layer."""
        x_src, x_dst = self.pre_process((x_src, x_dst))
        x_dst = self.proc.forward_band((x_src, x_dst), band, cond=cond)
        return self.post_process(x_dst)


class TransformerForwardMapper(TransformerBaseMapper):
    """Transformer Mapper from data -> hidden."""

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        num_heads: int,
        mlp_hidden_ratio: float,
        attn_channels: Optional[int] = None,
        qk_norm: bool = False,
        dropout_p: float = 0.0,
        mlp_implementation: MLPImplementation = "mlp",
        attention_implementation: str = "scaled_dot_product_attention",
        cpu_offload: bool = False,
        window_size: Optional[int] = None,
        layer_kernels: DotDict,
        **kwargs,  # accept not needed extra arguments like subgraph etc.
    ) -> None:
        """Initialize TransformerForwardMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Hidden dimension
        out_channels_dst : int, optional
            Output channels of the destination node, by default None
        mlp_hidden_ratio: float
            Ratio of mlp hidden dimension to embedding dimension
        attn_channels : int, optional
            Internal attention width used for q/k/v projections. If None,
            defaults to the hidden dimension. This allows reducing the number
            of channels used for the attention computation without changing
            the width of the surrounding MLPs.
        qk_norm: bool, optional
            Normalize query and key, by default False
        dropout_p: float, optional
            Dropout probability used for multi-head self attention, default 0.1
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        attention_implementation: str
            A predefined string which selects which underlying attention
            implementation, by default "scaled_dot_product_attention"
        window_size: int, optional
            1/2 size of shifted window for attention computation, by default None
        cpu_offload : bool
            Whether to offload processing to CPU, by default False
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            layer_kernels=layer_kernels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            num_heads=num_heads,
            mlp_hidden_ratio=mlp_hidden_ratio,
            attn_channels=attn_channels,
            window_size=window_size,
            dropout_p=dropout_p,
            qk_norm=qk_norm,
            mlp_implementation=mlp_implementation,
            attention_implementation=attention_implementation,
            **kwargs,
        )

        self.emb_nodes_src = nn.Linear(self.in_channels_src, self.hidden_dim)

    def pre_process(self, x):
        x_src, x_dst = x
        x_src = self.emb_nodes_src(x_src)
        x_dst = self.emb_nodes_dst(x_dst)
        return x_src, x_dst

    def post_process(self, x_dst, **kwargs):
        return x_dst

    def forward(
        self,
        x: PairTensor,
        batch_size: int,
        shard_info: BipartiteGraphShardInfo,
        edge_attr: Optional[Tensor] = None,
        edge_index: Optional[Adj] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        keep_x_dst_sharded: bool = False,
        **kwargs,
    ) -> PairTensor:
        x_dst = super().forward(
            x,
            batch_size,
            shard_info,
            edge_attr,
            edge_index,
            model_comm_group,
            keep_x_dst_sharded,
            **kwargs,
        )
        return x[0], x_dst


class TransformerBackwardMapper(TransformerBaseMapper):
    """Graph Transformer Mapper from hidden -> data."""

    data_extractor_precision: ComputePrecision = "autocast"

    def __init__(
        self,
        *,
        in_channels_src: int,
        in_channels_dst: int,
        num_channels: int,
        out_channels_dst: Optional[int] = None,
        num_chunks: int,
        num_heads: int,
        mlp_hidden_ratio: float,
        attn_channels: Optional[int] = None,
        qk_norm: bool = False,
        dropout_p: float = 0.0,
        mlp_implementation: MLPImplementation = "mlp",
        attention_implementation: str = "scaled_dot_product_attention",
        cpu_offload: bool = False,
        window_size: Optional[int] = None,
        data_extractor_precision: ComputePrecision = "autocast",
        layer_kernels: DotDict,
        data_extractor: Optional[DotDict] = None,
        **kwargs,  # accept not needed extra arguments like subgraph etc.
    ) -> None:
        """Initialize TransformerBackwardMapper.

        Parameters
        ----------
        in_channels_src : int
            Input channels of the source node
        in_channels_dst : int
            Input channels of the destination node
        num_channels : int
            Number of channels in the hidden layers
        out_channels_dst : int, optional
            Output channels of the destination node, by default None
        mlp_hidden_ratio: float
            Ratio of mlp hidden dimension to embedding dimension
        attn_channels : int, optional
            Internal attention width used for q/k/v projections. If None,
            defaults to the hidden dimension. This allows reducing the number
            of channels used for the attention computation without changing
            the width of the surrounding MLPs.
        qk_norm: bool, optional
            Normalize query and key, by default False
        dropout_p: float, optional
            Dropout probability used for multi-head self attention, default 0.1
        mlp_implementation: MLPImplementation
            Implementation of feed-forward blocks in mapper layers.
        attention_implementation: str
            A predefined string which selects which underlying attention
            implementation, by default "scaled_dot_product_attention"
        window_size: int, optional
            1/2 size of shifted window for attention computation, by default None
        cpu_offload : bool
            Whether to offload processing to CPU, by default False
        data_extractor_precision : ComputePrecision, default "autocast"
            Precision the data extractor runs in. "autocast" follows the surrounding
            autocast; a dtype name runs it in that dtype with autocast switched off.
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        data_extractor : DotDict, optional
            Hydra config for the decoder's output layer. Defaults to LinearDataExtractor.
        """
        super().__init__(
            in_channels_src=in_channels_src,
            in_channels_dst=in_channels_dst,
            num_channels=num_channels,
            layer_kernels=layer_kernels,
            out_channels_dst=out_channels_dst,
            num_chunks=num_chunks,
            cpu_offload=cpu_offload,
            num_heads=num_heads,
            mlp_hidden_ratio=mlp_hidden_ratio,
            attn_channels=attn_channels,
            window_size=window_size,
            dropout_p=dropout_p,
            qk_norm=qk_norm,
            mlp_implementation=mlp_implementation,
            attention_implementation=attention_implementation,
            **kwargs,
        )

        self.node_data_extractor = build_data_extractor(
            data_extractor, in_channels=self.hidden_dim, out_channels=self.out_channels_dst
        )
        self.data_extractor_precision = data_extractor_precision

    def pre_process(self, x):
        x_src, x_dst = x
        x_dst = self.emb_nodes_dst(x_dst)
        return x_src, x_dst

    def post_process(self, x_dst):
        return run_in_precision(self.node_data_extractor, x_dst, self.data_extractor_precision)
