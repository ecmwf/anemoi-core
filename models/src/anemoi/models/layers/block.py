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
from typing import NamedTuple, Optional, Union

import einops
import torch
from torch import Tensor, nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.typing import Adj, OptPairTensor, Size

from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.graph import all_to_all_transpose, halo_exchange, shard_tensor, sync_tensor
from anemoi.models.distributed.halo import HaloInfo
from anemoi.models.distributed.khop_edges import sort_edges_1hop_chunks
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, GraphShardInfo, ShardSizes, get_shard_sizes
from anemoi.models.distributed.utils import model_is_distributed
from anemoi.models.layers.attention import MultiHeadCrossAttention, MultiHeadSelfAttention
from anemoi.models.layers.conv import GraphConv, GraphTransformerConv
from anemoi.models.layers.mlp import MLP, MLPImplementation, build_feedforward_layer
from anemoi.models.layers.neighbourhood_attention import Neighbourhood, NeighbourhoodBand
from anemoi.models.layers.spherical_rotary import SphericalRotaryEmbedding
from anemoi.models.layers.utils import compute_mlp_hidden_dim
from anemoi.models.triton.utils import edge_index_to_csc, is_triton_available
from anemoi.utils.config import DotDict

if is_triton_available():
    from anemoi.models.triton.gt import graph_transformer_attention_conv
    from anemoi.models.triton.gt_fused import graph_transformer_attention_fused_edges, supports_fused_edges

LOGGER = logging.getLogger(__name__)


class FusedEdges(NamedTuple):
    """Unprojected edge features handed to the fused attention kernel.

    The ``lin_edge`` projection is computed inside the kernel, so the [num_edges, heads*channels]
    tensor is never materialised. Only used with ``graph_attention_backend="triton_fused"``.
    """

    attr: Tensor  # [num_edges, edge_dim]
    weight: Tensor  # [heads*channels, edge_dim]
    bias: Tensor  # [heads*channels]


# Number of chunks used in inference (https://github.com/ecmwf/anemoi-core/pull/66)
NUM_CHUNKS_INFERENCE = int(os.environ.get("ANEMOI_INFERENCE_NUM_CHUNKS", "1"))
NUM_CHUNKS_INFERENCE_PROCESSOR = int(os.environ.get("ANEMOI_INFERENCE_NUM_CHUNKS_PROCESSOR", NUM_CHUNKS_INFERENCE))
# Change attention implementation during inference runtime
ATTENTION_BACKEND = os.environ.get("ANEMOI_INFERENCE_GRAPHTRANSFORMER_ATTENTION_BACKEND", "")


class BaseBlock(nn.Module, ABC):
    """Base class for network blocks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @abstractmethod
    def forward(
        self,
        x: OptPairTensor,
        edge_attr: torch.Tensor,
        edge_index: Adj,
        shard_info: Union[GraphShardInfo, BipartiteGraphShardInfo],
        batch_size: int,
        size: Optional[Size] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        **layer_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class PointWiseMLPProcessorBlock(BaseBlock):
    """Point-wise block with MLPs."""

    def __init__(self, *, num_channels: int, hidden_dim: int, layer_kernels: DotDict, dropout_p: float = 0.0):
        super().__init__()
        assert dropout_p is None or (0.0 <= dropout_p <= 1.0), "dropout_p must be in [0.0, 1.0]"
        activation = layer_kernels.Activation()
        if "GLU" in activation.__class__.__name__.upper():
            raise ValueError(
                "GLU-based activations are not supported in PointWiseMLPProcessorBlock. "
                "Use a standard activation (GELU, ReLU, SiLU) via layer_kernels.Activation."
            )
        layers = [
            layer_kernels.Linear(num_channels, hidden_dim),
            # This pattern has been proven to produce good results in point-wise models
            layer_kernels.LayerNorm(hidden_dim),
            activation,
        ]
        if num_channels != hidden_dim:
            layers.append(layer_kernels.Linear(hidden_dim, num_channels))

        if dropout_p is not None and dropout_p > 0:
            layers.append(nn.Dropout(p=dropout_p))

        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        x: Tensor,
        shard_info: GraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
        **layer_kwargs,
    ) -> tuple[Tensor]:
        return (self.mlp(x),)


class TransformerProcessorBlock(BaseBlock):
    """Transformer block with MultiHeadSelfAttention and MLPs."""

    def __init__(
        self,
        *,
        num_channels: int,
        hidden_dim: int,
        num_heads: int,
        window_size: Optional[int],
        layer_kernels: DotDict,
        attn_channels: Optional[int] = None,
        dropout_p: float = 0.0,
        qk_norm: bool = False,
        attention_implementation: str = "triton_attention",
        mlp_implementation: MLPImplementation = "mlp",
        neighbourhood: Optional[Neighbourhood] = None,
        rotary: Optional[SphericalRotaryEmbedding] = None,
    ):
        super().__init__()

        self.layer_norm_attention = layer_kernels.LayerNorm(normalized_shape=num_channels)
        self.layer_norm_mlp = layer_kernels.LayerNorm(normalized_shape=num_channels)

        self.attention = MultiHeadSelfAttention(
            num_heads=num_heads,
            embed_dim=num_channels,
            attn_channels=attn_channels,
            window_size=window_size,
            qkv_bias=False,
            is_causal=False,
            qk_norm=qk_norm,
            dropout_p=dropout_p,
            layer_kernels=layer_kernels,
            attention_implementation=attention_implementation,
            neighbourhood=neighbourhood,
            rotary=rotary,
        )

        self.mlp = MLP(
            in_features=num_channels,
            hidden_dim=hidden_dim,
            out_features=num_channels,
            layer_kernels=layer_kernels,
            n_extra_layers=0,
            layer_norm=False,
            mlp_implementation=mlp_implementation,
        )

    def forward(
        self,
        x: Tensor,
        shard_info: GraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
        cond: Optional[Tensor] = None,
        **layer_kwargs,
    ) -> tuple[Tensor]:

        # In case we have conditionings we pass these to the layer norm
        cond_kwargs = {"cond": cond} if cond is not None else {}

        x = x + self.attention(
            self.layer_norm_attention(x, **cond_kwargs), shard_info, batch_size, model_comm_group=model_comm_group
        )
        x = x + self.mlp(
            self.layer_norm_mlp(
                x,
                **cond_kwargs,
            )
        )
        return (x,)

    def forward_band(self, x: Tensor, band: NeighbourhoodBand, cond: Optional[Tensor] = None) -> Tensor:
        """:meth:`forward` for one band of points.

        Parameters
        ----------
        x : Tensor
            Input of the band's key points (which include its queries), ``(batch, band key points, num_channels)``.
        band : NeighbourhoodBand
            The band.
        cond : Tensor, optional
            Conditioning of the band's key points, like ``x``.

        Returns
        -------
        Tensor
            ``(batch, band query points, num_channels)``.
        """
        queries = band.queries_in_keys
        cond_kwargs = {"cond": cond} if cond is not None else {}
        cond_query_kwargs = {"cond": cond[:, queries]} if cond is not None else {}

        x_query = x[:, queries] + self.attention.forward_band(self.layer_norm_attention(x, **cond_kwargs), band)
        return x_query + self.mlp(self.layer_norm_mlp(x_query, **cond_query_kwargs))


class TransformerMapperBlock(BaseBlock):
    """Transformer mapper block with MultiHeadCrossAttention and MLPs."""

    def __init__(
        self,
        *,
        num_channels: int,
        hidden_dim: int,
        num_heads: int,
        window_size: Optional[int],
        layer_kernels: DotDict,
        attn_channels: Optional[int] = None,
        dropout_p: float = 0.0,
        qk_norm: bool = False,
        attention_implementation: str = "scaled_dot_product_attention",
        mlp_implementation: MLPImplementation = "mlp",
        neighbourhood: Optional[Neighbourhood] = None,
        rotary: Optional[SphericalRotaryEmbedding] = None,
    ):
        super().__init__()

        LayerNorm = layer_kernels.LayerNorm

        self.layer_norm_attention_src = LayerNorm(normalized_shape=num_channels)
        self.layer_norm_attention_dst = LayerNorm(normalized_shape=num_channels)
        self.layer_norm_mlp = LayerNorm(normalized_shape=num_channels)

        self.attention = MultiHeadCrossAttention(
            num_heads=num_heads,
            embed_dim=num_channels,
            attn_channels=attn_channels,
            window_size=window_size,
            qkv_bias=False,
            qk_norm=qk_norm,
            is_causal=False,
            dropout_p=dropout_p,
            layer_kernels=layer_kernels,
            attention_implementation=attention_implementation,
            neighbourhood=neighbourhood,
            rotary=rotary,
        )

        self.mlp = MLP(
            in_features=num_channels,
            hidden_dim=hidden_dim,
            out_features=num_channels,
            layer_kernels=layer_kernels,
            n_extra_layers=0,
            layer_norm=False,
            mlp_implementation=mlp_implementation,
        )

    def forward(
        self,
        x: OptPairTensor,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
        cond: Optional[tuple[Tensor, Tensor]] = None,
    ) -> tuple[Tensor, Tensor]:
        cond_src_kwargs = {"cond": cond[0]} if cond is not None else {}
        cond_dst_kwargs = {"cond": cond[1]} if cond is not None else {}

        x_src = self.layer_norm_attention_src(x[0], **cond_src_kwargs)
        x_dst = self.layer_norm_attention_dst(x[1], **cond_dst_kwargs)
        x_dst = x_dst + self.attention((x_src, x_dst), shard_info, batch_size, model_comm_group=model_comm_group)
        x_dst = x_dst + self.mlp(self.layer_norm_mlp(x_dst, **cond_dst_kwargs))
        return (x_src, x_dst), None  # logic expects return of edge_attr

    def forward_band(
        self,
        x: OptPairTensor,
        band: NeighbourhoodBand,
        cond: Optional[tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        """:meth:`forward` for one band of destination points.

        Parameters
        ----------
        x : OptPairTensor
            Source input of the band's key points and destination input of its query points.
        band : NeighbourhoodBand
            The band.
        cond : tuple[Tensor, Tensor], optional
            Conditioning of the band's source and destination points, like ``x``.

        Returns
        -------
        Tensor
            ``(batch, band query points, num_channels)``.
        """
        cond_src_kwargs = {"cond": cond[0]} if cond is not None else {}
        cond_dst_kwargs = {"cond": cond[1]} if cond is not None else {}

        x_src = self.layer_norm_attention_src(x[0], **cond_src_kwargs)
        x_dst = self.layer_norm_attention_dst(x[1], **cond_dst_kwargs)
        x_dst = x_dst + self.attention.forward_band((x_src, x_dst), band)
        return x_dst + self.mlp(self.layer_norm_mlp(x_dst, **cond_dst_kwargs))


class GraphConvBaseBlock(BaseBlock):
    """Message passing block with MLPs for node embeddings."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_chunks: int,
        mlp_extra_layers: int = 0,
        mlp_hidden_ratio: float = 1.0,
        mlp_implementation: MLPImplementation = "mlp",
        update_src_nodes: bool = True,
        layer_kernels: DotDict,
        edge_dim: Optional[int] = None,
        **kwargs,
    ) -> None:
        """Initialize GNNBlock.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        num_chunks : int
            do message passing in X chunks
        mlp_extra_layers : int
            Extra layers in MLP, by default 0
        mlp_hidden_ratio : float
            Ratio of MLP hidden dimension to out_channels. Default 1.0 preserves existing behaviour.
        update_src_nodes: bool
            Update src if src and dst nodes are given, by default True
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        """
        super().__init__(**kwargs)

        hidden_dim = compute_mlp_hidden_dim(out_channels, mlp_hidden_ratio)

        if edge_dim:
            self.emb_edges = MLP(
                in_features=edge_dim,
                hidden_dim=hidden_dim,
                out_features=out_channels,
                layer_kernels=layer_kernels,
                n_extra_layers=mlp_extra_layers + 1,
                mlp_implementation=mlp_implementation,
            )
        else:
            self.emb_edges = None

        self.update_src_nodes = update_src_nodes
        self.num_chunks = num_chunks

        self.node_mlp = MLP(
            in_features=2 * in_channels,
            hidden_dim=hidden_dim,
            out_features=out_channels,
            layer_kernels=layer_kernels,
            n_extra_layers=mlp_extra_layers + 1,
            mlp_implementation=mlp_implementation,
        )

        self.conv = GraphConv(
            in_channels=in_channels,
            out_channels=out_channels,
            layer_kernels=layer_kernels,
            mlp_extra_layers=mlp_extra_layers,
            mlp_implementation=mlp_implementation,
        )

    @abstractmethod
    def forward(
        self,
        x: OptPairTensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: Union[GraphShardInfo, BipartiteGraphShardInfo],
        model_comm_group: Optional[ProcessGroup] = None,
        size: Optional[Size] = None,
        **layer_kwargs,
    ) -> tuple[Tensor, Tensor]: ...


class GraphConvProcessorBlock(GraphConvBaseBlock):
    def forward(
        self,
        x: OptPairTensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: GraphShardInfo,
        model_comm_group: Optional[ProcessGroup] = None,
        size: Optional[Size] = None,
        **layer_kwargs,
    ) -> tuple[Tensor, Tensor]:
        if self.emb_edges is not None:
            edge_attr = self.emb_edges(edge_attr)

        x_in = sync_tensor(x, 0, shard_info.nodes, model_comm_group)

        if self.num_chunks > 1:
            edge_index_list = torch.tensor_split(edge_index, self.num_chunks, dim=1)
            edge_attr_list = torch.tensor_split(edge_attr, self.num_chunks, dim=0)
            edges_out = []
            for i in range(self.num_chunks):
                out1, edges_out1 = self.conv(x_in, edge_attr_list[i], edge_index_list[i], size=size)
                edges_out.append(edges_out1)
                if i == 0:
                    out = torch.zeros_like(out1)
                out = out + out1
            edges_new = torch.cat(edges_out, dim=0)
        else:
            out, edges_new = self.conv(x_in, edge_attr, edge_index, size=size)

        out = shard_tensor(out, 0, shard_info.nodes, model_comm_group, gather_in_backward=False)

        nodes_new = self.node_mlp(torch.cat([x, out], dim=1)) + x

        return nodes_new, edges_new


class GraphConvMapperBlock(GraphConvBaseBlock):
    def __ini__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_chunks: int,
        mlp_extra_layers: int = 0,
        update_src_nodes: bool = True,
        layer_kernels: DotDict,
        **kwargs,
    ) -> None:
        """Initialize GNN Mapper Block.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        num_chunks : int
            Number of chunks.
        mlp_extra_layers : int, optional
            Extra layers in MLP, by default 0.
        update_src_nodes : bool, optional
            Update src if src and dst nodes are given, by default True.
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear".
        kwargs : dict
            Additional arguments for the base class.
        """
        super().__init__(
            self,
            in_channels=in_channels,
            out_channels=out_channels,
            layer_kernels=layer_kernels,
            mlp_extra_layers=mlp_extra_layers,
            update_src_nodes=update_src_nodes,
            num_chunks=num_chunks,
            **kwargs,
        )

    def forward(
        self,
        x: OptPairTensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: BipartiteGraphShardInfo,
        model_comm_group: Optional[ProcessGroup] = None,
        size: Optional[Size] = None,
        **layer_kwargs,
    ) -> tuple[Tensor, Tensor]:

        x_src = sync_tensor(x[0], 0, shard_info.src_nodes, model_comm_group)
        x_dst = sync_tensor(x[1], 0, shard_info.dst_nodes, model_comm_group)
        x_in = (x_src, x_dst)

        if self.num_chunks > 1:
            edge_index_list = torch.tensor_split(edge_index, self.num_chunks, dim=1)
            edge_attr_list = torch.tensor_split(edge_attr, self.num_chunks, dim=0)
            edges_out = []
            for i in range(self.num_chunks):
                out1, edges_out1 = self.conv(x_in, edge_attr_list[i], edge_index_list[i], size=size)
                edges_out.append(edges_out1)
                if i == 0:
                    out = torch.zeros_like(out1)
                out = out + out1
            edges_new = torch.cat(edges_out, dim=0)
        else:
            out, edges_new = self.conv(x_in, edge_attr, edge_index, size=size)

        out = shard_tensor(out, 0, shard_info.dst_nodes, model_comm_group, gather_in_backward=False)

        nodes_new_dst = self.node_mlp(torch.cat([x[1], out], dim=1)) + x[1]

        # update only needed in forward mapper
        nodes_new_src = x[0] if not self.update_src_nodes else self.node_mlp(torch.cat([x[0], x[0]], dim=1)) + x[0]

        nodes_new = (nodes_new_src, nodes_new_dst)

        return nodes_new, edges_new


class GraphTransformerBaseBlock(BaseBlock, ABC):
    """Message passing block with MLPs for node embeddings."""

    def __init__(
        self,
        *,
        in_channels: int,
        hidden_dim: int,
        out_channels: int,
        num_heads: int,
        edge_dim: int,
        bias: bool = True,
        qk_norm: bool = False,
        mlp_implementation: MLPImplementation = "mlp",
        update_src_nodes: bool = False,
        layer_kernels: DotDict,
        attn_channels: Optional[int] = None,
        graph_attention_backend: str = "triton",
        edge_pre_mlp: bool = False,
        **kwargs,
    ) -> None:
        """Initialize GraphTransformerBlock.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        attn_channels : int, optional
            Internal attention width used for q/k/v and edge projections. If
            None, defaults to out_channels.
        num_heads : int,
            Number of heads
        edge_dim : int,
            Edge dimension
        bias : bool, by default True,
            Add bias or not
        qk_norm : bool, by default False
            Normalize query and key
        update_src_nodes: bool, by default False
            Update src if src and dst nodes are given
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        graph_attention_backend: str, by default "triton"
            Backend to use for graph transformer conv, options are "triton", "triton_fused" (inference only; edge projection fused into the attention kernel) and "pyg"
        edge_pre_mlp: bool, by default False
            Allow for edge feature mixing
        """
        super().__init__(**kwargs)

        self.update_src_nodes = update_src_nodes

        self.attn_channels = out_channels if attn_channels is None else attn_channels
        if self.attn_channels <= 0:
            raise ValueError(f"attn_channels must be > 0, got {self.attn_channels}")
        if self.attn_channels % num_heads != 0:
            raise ValueError(
                f"attn_channels ({self.attn_channels}) must be divisible by num_heads ({num_heads}) in {self.__class__.__name__}."
            )

        self.out_channels_conv = self.attn_channels // num_heads
        self.num_heads = num_heads
        self.qk_norm = qk_norm

        Linear = layer_kernels.Linear
        LayerNorm = layer_kernels.LayerNorm
        self.lin_key = Linear(in_channels, num_heads * self.out_channels_conv)
        self.lin_query = Linear(in_channels, num_heads * self.out_channels_conv)
        self.lin_value = Linear(in_channels, num_heads * self.out_channels_conv)
        self.lin_self = Linear(in_channels, num_heads * self.out_channels_conv, bias=bias)
        self.lin_edge = Linear(edge_dim, num_heads * self.out_channels_conv)  # , bias=False)

        self.projection = Linear(self.attn_channels, out_channels)

        if self.qk_norm:
            self.q_norm = layer_kernels.QueryNorm(self.out_channels_conv)
            self.k_norm = layer_kernels.KeyNorm(self.out_channels_conv)

        self.layer_norm_attention = LayerNorm(normalized_shape=in_channels)
        self.layer_norm_mlp_dst = LayerNorm(normalized_shape=out_channels)
        self.node_dst_mlp = MLP(
            in_features=out_channels,
            hidden_dim=hidden_dim,
            out_features=out_channels,
            layer_kernels=layer_kernels,
            n_extra_layers=0,
            layer_norm=False,
            mlp_implementation=mlp_implementation,
        )

        # Optional edge preprocessing MLP
        if edge_pre_mlp:
            self.edge_pre_mlp = build_feedforward_layer(
                in_features=edge_dim,
                out_features=edge_dim,
                layer_kernels=layer_kernels,
                mlp_implementation="mlp",
            )
        else:
            self.edge_pre_mlp = nn.Identity()

        self.graph_attention_backend = graph_attention_backend
        self._attention_backend_applied = False
        self.set_attention_function()

    def set_attention_function(self):
        # Check if 'ANEMOI_INFERENCE_GRAPHTRANSFORMER_ATTENTION_BACKEND' env var has been set
        if ATTENTION_BACKEND != "":
            if ATTENTION_BACKEND == self.graph_attention_backend:
                # Attention backend has already been updated, return early
                return

            LOGGER.info(
                "'ANEMOI_INFERENCE_GRAPHTRANSFORMER_ATTENTION_BACKEND' environment variable has been set. Overwriting attention backend from '%s' to '%s'",
                self.graph_attention_backend,
                ATTENTION_BACKEND,
            )
            self.graph_attention_backend = ATTENTION_BACKEND

        assert self.graph_attention_backend in [
            "triton",
            "triton_fused",
            "pyg",
        ], (
            f"Backend '{self.graph_attention_backend}' not supported for GraphTransformerBlock, valid options are 'triton', 'triton_fused' and 'pyg'"
        )

        if not is_triton_available():
            LOGGER.warning(
                f"{self.__class__.__name__} requested the triton graph attention backend but triton is not available. Falling back to 'pyg' backend."
            )
            self.graph_attention_backend = "pyg"

        if self.graph_attention_backend in ("triton", "triton_fused"):
            LOGGER.info(f"{self.__class__.__name__} using {self.graph_attention_backend} graph attention backend.")
            self.conv = graph_transformer_attention_conv
        else:
            self.conv = GraphTransformerConv(out_channels=self.out_channels_conv)

    def run_node_dst_mlp(self, x, **layer_kwargs):
        return self.node_dst_mlp(self.layer_norm_mlp_dst(x, **layer_kwargs))

    def get_qkve(
        self,
        x: OptPairTensor,
        edge_attr: Tensor,
    ):
        x_src, x_dst = x if isinstance(x, tuple) else (x, x)

        query = self.lin_query(x_dst)
        key = self.lin_key(x_src)
        value = self.lin_value(x_src)

        if self._can_fuse_edge_projection(x_src, x_dst, edge_attr):
            lin_edge = self.lin_edge
            bias = lin_edge.bias if lin_edge.bias is not None else torch.zeros_like(lin_edge.weight[:, 0])
            return query, key, value, FusedEdges(edge_attr, lin_edge.weight, bias)

        edges = self.lin_edge(self.edge_pre_mlp(edge_attr))

        return query, key, value, edges

    def _can_fuse_edge_projection(self, x_src: Tensor, x_dst: Tensor, edge_attr: Tensor) -> bool:
        """Whether ``lin_edge`` can be computed inside the attention kernel (inference only)."""
        if self.graph_attention_backend != "triton_fused":
            return False
        lin_edge = self.lin_edge
        return (
            type(lin_edge) is nn.Linear
            and isinstance(self.edge_pre_mlp, nn.Identity)
            and getattr(self, "shard_strategy", "edges") == "edges"
            and edge_attr.is_cuda
            and edge_attr.ndim == 2
            and edge_attr.shape[-1] == lin_edge.in_features
            and supports_fused_edges(lin_edge.in_features)
            and not (
                torch.is_grad_enabled() and any(t.requires_grad for t in (x_src, x_dst, edge_attr, lin_edge.weight))
            )
        )

    def _materialize_edges(self, edges: FusedEdges) -> Tensor:
        """Project fused edge features the unfused way (fallback path)."""
        return einops.rearrange(
            self.lin_edge(self.edge_pre_mlp(edges.attr)),
            "nodes (heads vars) -> nodes heads vars",
            heads=self.num_heads,
            vars=self.out_channels_conv,
        )

    def prepare_qkve_edge_sharding(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edges: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        query, key, value = (
            einops.rearrange(
                t,
                "nodes (heads vars) -> nodes heads vars",
                heads=self.num_heads,
                vars=self.out_channels_conv,
            )
            for t in (query, key, value)
        )
        if not isinstance(edges, FusedEdges):
            edges = einops.rearrange(
                edges,
                "nodes (heads vars) -> nodes heads vars",
                heads=self.num_heads,
                vars=self.out_channels_conv,
            )
        return query, key, value, edges

    def _apply_qk_norm(self, query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        if self.qk_norm:
            query = self.q_norm(query)
            key = self.k_norm(key)

        return query, key

    def _forward_edges_sharded_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edges: Tensor,
        edge_index: Adj,
        size: Union[int, tuple[int, int]],
        num_chunks: int,
        edges_are_dst_sorted: bool,
    ) -> Tensor:
        query, key, value, edges = self.prepare_qkve_edge_sharding(query, key, value, edges)
        query, key = self._apply_qk_norm(query, key)

        out = self.attention_block(
            query,
            key,
            value,
            edges,
            edge_index,
            size,
            num_chunks,
            edges_are_dst_sorted=edges_are_dst_sorted,
        )

        return einops.rearrange(out, "nodes heads vars -> nodes (heads vars)")

    def shard_qkve_heads(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edges: Tensor,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, ShardSizes]:
        """Shards qkv and edges along head dimension using all_to_all_transpose."""
        if model_comm_group is not None:
            assert model_comm_group.size() == 1 or batch_size == 1, (
                "Only batch size of 1 is supported when model is sharded across GPUs"
            )

        query, key, value, edges = (
            einops.rearrange(
                t,
                "(batch grid) (heads vars) -> batch heads grid vars",
                heads=self.num_heads,
                vars=self.out_channels_conv,
                batch=batch_size,
            )
            for t in (query, key, value, edges)
        )

        head_shard_sizes = get_shard_sizes(query, -3, model_comm_group)
        # Shard heads: split along heads (dim -3), gather along grid (dim -2)
        query = all_to_all_transpose(query, -3, head_shard_sizes, -2, shard_info.dst_nodes, model_comm_group)
        key = all_to_all_transpose(key, -3, head_shard_sizes, -2, shard_info.src_nodes, model_comm_group)
        value = all_to_all_transpose(value, -3, head_shard_sizes, -2, shard_info.src_nodes, model_comm_group)
        edges = all_to_all_transpose(edges, -3, head_shard_sizes, -2, shard_info.edges, model_comm_group)

        query, key, value, edges = (
            einops.rearrange(t, "batch heads grid vars -> (batch grid) heads vars") for t in (query, key, value, edges)
        )

        return query, key, value, edges, head_shard_sizes

    def _forward_heads_sharded_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edges: Tensor,
        edge_index: Adj,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        size: Union[int, tuple[int, int]],
        model_comm_group: Optional[ProcessGroup],
        num_chunks: int,
        edges_are_dst_sorted: bool,
    ) -> Tensor:
        query, key, value, edges, head_shard_sizes = self.shard_qkve_heads(
            query, key, value, edges, shard_info, batch_size, model_comm_group
        )
        query, key = self._apply_qk_norm(query, key)

        out = self.attention_block(
            query,
            key,
            value,
            edges,
            edge_index,
            size,
            num_chunks,
            edges_are_dst_sorted=edges_are_dst_sorted,
        )

        return self.shard_output_seq(out, shard_info, head_shard_sizes, batch_size, model_comm_group)

    def apply_gt(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edges: Tensor,
        edge_index: Adj,
        size: Union[int, tuple[int, int]],
        edges_are_dst_sorted: bool = True,
    ) -> Tensor:
        # self.conv requires size to be a tuple
        conv_size = (size, size) if isinstance(size, int) else size

        # Check once at runtime if 'ANEMOI_INFERENCE_GRAPHTRANSFORMER_ATTENTION_BACKEND' env var has been set and update backend if so
        if ATTENTION_BACKEND != "" and not self._attention_backend_applied:
            self.set_attention_function()
            self._attention_backend_applied = True

        if self.graph_attention_backend in ("triton", "triton_fused"):
            csc, perm, reverse = edge_index_to_csc(
                edge_index, num_nodes=conv_size, reverse=True, edges_are_dst_sorted=edges_are_dst_sorted
            )

            if perm is not None:
                edges = edges.index_select(0, perm)

            args_conv = (edges, csc, reverse)
        else:
            args_conv = (edges, edge_index, conv_size)

        return self.conv(query, key, value, *args_conv)

    def attention_block(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edges: Tensor,
        edge_index: Adj,
        size: Union[int, tuple[int, int]],
        num_chunks: int,
        edges_are_dst_sorted: bool = True,
    ) -> Tensor:
        if isinstance(edges, FusedEdges):
            out = self._fused_attention_block(
                query, key, value, edges, edge_index, size, num_chunks, edges_are_dst_sorted
            )
            if out is not None:
                return out
            edges = self._materialize_edges(edges)

        # split 1-hop edges into chunks, compute self.conv chunk-wise
        if num_chunks > 1:
            edge_attr_list, edge_index_list = sort_edges_1hop_chunks(
                num_nodes=size,
                edge_attr=edges,
                edge_index=edge_index,
                num_chunks=num_chunks,
                edges_are_dst_sorted=edges_are_dst_sorted,
            )
            # shape: (num_nodes, num_heads, out_channels_conv)
            out = torch.zeros((*query.shape[:-1], self.out_channels_conv), device=query.device)
            for i in range(num_chunks):
                out += self.apply_gt(
                    query=query,
                    key=key,
                    value=value,
                    edges=edge_attr_list[i],
                    edge_index=edge_index_list[i],
                    size=size,
                    edges_are_dst_sorted=edges_are_dst_sorted,
                )
        else:
            out = self.apply_gt(
                query=query,
                key=key,
                value=value,
                edges=edges,
                edge_index=edge_index,
                size=size,
                edges_are_dst_sorted=edges_are_dst_sorted,
            )

        return out

    def _fused_fallback(self, reason: str) -> None:
        """Log (once per block) that the fused kernel is not used, and let the caller use the unfused path."""
        if not getattr(self, "_fused_fallback_logged", False):
            LOGGER.warning(f"{self.__class__.__name__}: triton_fused falls back to the unfused path: {reason}.")
            self._fused_fallback_logged = True

    def _fused_attention_block(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        edges: FusedEdges,
        edge_index: Adj,
        size: Union[int, tuple[int, int]],
        num_chunks: int,
        edges_are_dst_sorted: bool,
    ) -> Optional[Tensor]:
        """Attention with the edge projection fused into the kernel.

        Chunking is done over destination ranges: the kernel runs one program per destination node over
        a CSC layout, so a chunk is ``query[d0:d1]`` with ``colptr[d0:d1 + 1]`` (absolute edge offsets);
        no per-chunk edge tensors are built. Returns ``None`` if the edges are not destination-sorted
        (caller falls back to the unfused path).
        """
        if self.graph_attention_backend != "triton_fused":
            return None
        if not edges_are_dst_sorted:
            return self._fused_fallback("edges are not destination-sorted")

        conv_size = (size, size) if isinstance(size, int) else size
        (row, colptr), perm = edge_index_to_csc(
            edge_index, num_nodes=conv_size, reverse=False, edges_are_dst_sorted=True
        )[:2]
        if perm is not None:
            return self._fused_fallback("edges need a permutation to CSC order")

        if query.dtype not in (torch.float32, torch.bfloat16):
            return self._fused_fallback(f"query dtype {query.dtype} is not supported")
        emulate_bf16 = query.dtype == torch.bfloat16
        n_dst = query.shape[0]
        if num_chunks <= 1 or n_dst <= 1:
            return graph_transformer_attention_fused_edges(
                query, key, value, edges.attr, edges.weight, edges.bias, row, colptr, emulate_bf16
            )

        outs, start = [], 0
        for size_i in get_balanced_partition_sizes(n_dst, min(num_chunks, n_dst)):
            outs.append(
                graph_transformer_attention_fused_edges(
                    query[start : start + size_i],
                    key,
                    value,
                    edges.attr,
                    edges.weight,
                    edges.bias,
                    row,
                    colptr[start : start + size_i + 1],
                    emulate_bf16,
                )
            )
            start += size_i
        return torch.cat(outs, dim=0)

    def shard_output_seq(
        self,
        out: Tensor,
        shard_info: BipartiteGraphShardInfo,
        head_shard_sizes: ShardSizes,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> Tensor:
        """Shards Tensor sequence dimension using all_to_all_transpose."""
        out = einops.rearrange(out, "(batch grid) heads vars -> batch heads grid vars", batch=batch_size)

        # Shard sequence: split along grid (dim -2), gather along heads (dim -3)
        out = all_to_all_transpose(out, -2, shard_info.dst_nodes, -3, head_shard_sizes, model_comm_group)

        out = einops.rearrange(out, "batch heads grid vars -> (batch grid) (heads vars)")

        return out

    @abstractmethod
    def forward(
        self,
        x: OptPairTensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        size: Union[int, tuple[int, int]],
        model_comm_group: Optional[ProcessGroup] = None,
        **kwargs,
    ): ...


class GraphTransformerMapperBlock(GraphTransformerBaseBlock):
    """Graph Transformer Block for node embeddings."""

    def __init__(
        self,
        *,
        in_channels: int,
        hidden_dim: int,
        out_channels: int,
        num_heads: int,
        edge_dim: int,
        bias: bool = True,
        qk_norm: bool = False,
        mlp_implementation: MLPImplementation = "mlp",
        update_src_nodes: bool = False,
        layer_kernels: DotDict,
        shard_strategy: str = "edges",
        graph_attention_backend: str = "triton",
        edge_pre_mlp: bool = False,
        **kwargs,
    ) -> None:
        """Initialize GraphTransformerBlock.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        hidden_dim : int
            Hidden dimension
        out_channels : int
            Number of output channels.
        num_heads : int,
            Number of heads
        edge_dim : int,
            Edge dimension
        bias : bool
            Apply bias in layers, by default Tru
        qk_norm: bool
            Normalize query and key, by default False
        update_src_nodes: bool
            Update src if src and dst nodes are given, by default False
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        shard_strategy: str, by default "edges"
            Strategy to shard tensors
        graph_attention_backend: str, by default "triton"
            Backend to use for graph transformer conv, options are "triton", "triton_fused" (inference only; edge projection fused into the attention kernel) and "pyg"
        edge_pre_mlp: bool, by default False
            Allow for edge feature mixing
        """

        super().__init__(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            out_channels=out_channels,
            edge_dim=edge_dim,
            layer_kernels=layer_kernels,
            num_heads=num_heads,
            bias=bias,
            qk_norm=qk_norm,
            mlp_implementation=mlp_implementation,
            update_src_nodes=update_src_nodes,
            graph_attention_backend=graph_attention_backend,
            edge_pre_mlp=edge_pre_mlp,
            **kwargs,
        )

        LayerNorm = layer_kernels.LayerNorm

        self.layer_norm_attention_src = LayerNorm(normalized_shape=in_channels)
        self.layer_norm_attention_dest = self.layer_norm_attention

        if self.update_src_nodes:
            self.layer_norm_mlp_src = LayerNorm(normalized_shape=out_channels)
            self.node_src_mlp = MLP(
                in_features=out_channels,
                hidden_dim=hidden_dim,
                out_features=out_channels,
                layer_kernels=layer_kernels,
                n_extra_layers=0,
                layer_norm=False,
                mlp_implementation=mlp_implementation,
            )
        else:
            self.layer_norm_mlp_src = nn.Identity()
            self.node_src_mlp = nn.Identity()

        self.shard_strategy = shard_strategy

    def run_node_src_mlp(self, x, **layer_kwargs):
        return self.node_src_mlp(self.layer_norm_mlp_src(x, **layer_kwargs))

    def forward(
        self,
        x: OptPairTensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        size: Union[int, tuple[int, int]],
        model_comm_group: Optional[ProcessGroup] = None,
        cond: Optional[tuple[Tensor, Tensor]] = None,
        edges_are_dst_sorted: bool = True,
        **layer_kwargs,
    ):
        x_skip = x

        # In case we have conditionings we pass these to the layer norm
        cond_src_kwargs = {"cond": cond[0]} if cond is not None else {}
        cond_dst_kwargs = {"cond": cond[1]} if cond is not None else {}

        x = (
            self.layer_norm_attention_src(x[0], **cond_src_kwargs),
            self.layer_norm_attention_dest(x[1], **cond_dst_kwargs),
        )

        x_r = self.lin_self(x[1])

        query, key, value, edges = self.get_qkve(x, edge_attr)

        if self.shard_strategy == "heads":
            out = self._forward_heads_sharded_attention(
                query,
                key,
                value,
                edges,
                edge_index,
                shard_info,
                batch_size,
                size,
                model_comm_group,
                num_chunks=1,
                edges_are_dst_sorted=edges_are_dst_sorted,
            )
        else:
            out = self._forward_edges_sharded_attention(
                query,
                key,
                value,
                edges,
                edge_index,
                size,
                num_chunks=1,
                edges_are_dst_sorted=edges_are_dst_sorted,
            )

        out = self.projection(out + x_r)
        out = out + x_skip[1]

        nodes_new_dst = self.run_node_dst_mlp(out, **cond_dst_kwargs) + out

        if self.update_src_nodes:
            nodes_new_src = self.run_node_src_mlp(x_skip[0], **cond_src_kwargs) + x_skip[0]
        else:
            nodes_new_src = x_skip[0]

        nodes_new = (nodes_new_src, nodes_new_dst)

        return nodes_new, edge_attr


class GraphTransformerProcessorBlock(GraphTransformerBaseBlock):
    """Graph Transformer Block for node embeddings."""

    def __init__(
        self,
        *,
        in_channels: int,
        hidden_dim: int,
        out_channels: int,
        num_heads: int,
        edge_dim: int,
        bias: bool = True,
        qk_norm: bool = False,
        mlp_implementation: MLPImplementation = "mlp",
        update_src_nodes: bool = False,
        layer_kernels: DotDict,
        shard_strategy: str = "edges",
        graph_attention_backend: str = "triton",
        edge_pre_mlp: bool = False,
        **kwargs,
    ) -> None:
        """Initialize GraphTransformerBlock.

        Parameters
        ----------
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        num_heads : int,
            Number of heads
        edge_dim : int,
            Edge dimension
        bias : bool
            Add bias or not, by default True
        qk_norm: bool
            Normalize query and key, by default False
        update_src_nodes: bool
            Update src if src and dst nodes are given, by default False
        layer_kernels : DotDict
            A dict of layer implementations e.g. layer_kernels.Linear = "torch.nn.Linear"
            Defined in config/models/<model>.yaml
        shard_strategy: str, by default "edges"
            Strategy to shard tensors, options are "edges" and "heads"
        graph_attention_backend: str, by default "triton"
            Backend to use for graph transformer conv, options are "triton", "triton_fused" (inference only; edge projection fused into the attention kernel) and "pyg"
        edge_pre_mlp: bool, by default False
            Allow for edge feature mixing
        """

        super().__init__(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            out_channels=out_channels,
            edge_dim=edge_dim,
            layer_kernels=layer_kernels,
            num_heads=num_heads,
            bias=bias,
            qk_norm=qk_norm,
            mlp_implementation=mlp_implementation,
            update_src_nodes=update_src_nodes,
            graph_attention_backend=graph_attention_backend,
            edge_pre_mlp=edge_pre_mlp,
            **kwargs,
        )

        self.shard_strategy = shard_strategy

    def _forward_edges_shard_strategy(
        self,
        x: Tensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: GraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup],
        num_chunks: int,
        edges_are_dst_sorted: bool,
        halo_info: Optional[HaloInfo] = None,
    ) -> Tensor:
        if model_is_distributed(model_comm_group) and halo_info is None:
            raise ValueError(
                "Distributed edge-sharded GraphTransformerProcessorBlock requires halo_info "
                "from GraphTransformerProcessor."
            )
        if halo_info is not None:
            x_plus_halo = halo_exchange(x, halo_info, model_comm_group)
            edge_index_for_attention = halo_info.edge_index_local
            # attention_size: local nodes (dst) attend to local + halo nodes (src)
            attention_size = (halo_info.total_src_nodes, halo_info.num_local_dst_nodes)
        else:
            x_plus_halo = x
            edge_index_for_attention = edge_index
            attention_size = (x.size(0), x.size(0))

        # compute q on local nodes (dst), and k,v on local + halo nodes (src)
        query, key, value, edges = self.get_qkve((x_plus_halo, x), edge_attr)

        return self._forward_edges_sharded_attention(
            query,
            key,
            value,
            edges,
            edge_index_for_attention,
            attention_size,
            num_chunks,
            edges_are_dst_sorted=edges_are_dst_sorted,
        )

    def _forward_heads_shard_strategy(
        self,
        x: Tensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: GraphShardInfo,
        batch_size: int,
        size: Union[int, tuple[int, int]],
        model_comm_group: Optional[ProcessGroup],
        num_chunks: int,
        edges_are_dst_sorted: bool,
    ) -> Tensor:
        query, key, value, edges = self.get_qkve(x, edge_attr)

        bipartite_shard_info = BipartiteGraphShardInfo(
            src_nodes=shard_info.nodes,
            dst_nodes=shard_info.nodes,
            edges=shard_info.edges,
        )

        return self._forward_heads_sharded_attention(
            query,
            key,
            value,
            edges,
            edge_index,
            bipartite_shard_info,
            batch_size,
            size,
            model_comm_group,
            num_chunks,
            edges_are_dst_sorted=edges_are_dst_sorted,
        )

    def forward(
        self,
        x: OptPairTensor,
        edge_attr: Tensor,
        edge_index: Adj,
        shard_info: GraphShardInfo,
        batch_size: int,
        size: Union[int, tuple[int, int]],
        model_comm_group: Optional[ProcessGroup] = None,
        cond: Optional[Tensor] = None,
        edges_are_dst_sorted: bool = True,
        halo_info: Optional[HaloInfo] = None,
        **kwargs,
    ):
        x_skip = x

        # In case we have conditionings we pass these to the layer norm
        cond_kwargs = {"cond": cond} if cond is not None else {}

        x = self.layer_norm_attention(x, **cond_kwargs)
        x_r = self.lin_self(x)

        # "inner" chunking for memory reductions in inference, controlled via env variable:
        num_chunks = 1 if self.training else NUM_CHUNKS_INFERENCE_PROCESSOR

        if self.shard_strategy == "edges":
            out = self._forward_edges_shard_strategy(
                x,
                edge_attr,
                edge_index,
                shard_info,
                batch_size,
                model_comm_group,
                num_chunks,
                edges_are_dst_sorted,
                halo_info,
            )
        else:
            out = self._forward_heads_shard_strategy(
                x,
                edge_attr,
                edge_index,
                shard_info,
                batch_size,
                size,
                model_comm_group,
                num_chunks,
                edges_are_dst_sorted,
            )

        # out = self.projection(out + x_r) in chunks:
        out = torch.cat([self.projection(chunk) for chunk in torch.tensor_split(out + x_r, num_chunks, dim=0)], dim=0)

        out = out + x_skip
        nodes_new = self.run_node_dst_mlp(out, **cond_kwargs) + out

        return nodes_new, edge_attr
