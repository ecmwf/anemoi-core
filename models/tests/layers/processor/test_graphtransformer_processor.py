# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from unittest.mock import Mock

import pytest
import torch
from torch_geometric.data import HeteroData

from anemoi.models.distributed.halo import HaloInfo
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.block import GraphTransformerProcessorBlock
from anemoi.models.layers.graph import TrainableTensor
from anemoi.models.layers.graph_provider import create_graph_provider
from anemoi.models.layers.processor import GraphTransformerProcessor
from anemoi.models.layers.utils import compute_mlp_hidden_dim
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.utils.config import DotDict


@dataclass
class GraphTransformerProcessorConfig:
    num_layers: int = 2
    num_channels: int = 128
    num_chunks: int = 2
    num_heads: int = 16
    mlp_hidden_ratio: int = 4
    attn_channels: int | None = None
    qk_norm: bool = True
    cpu_offload: bool = False
    layer_kernels: field(default_factory=DotDict) = None
    graph_attention_backend: str = "pyg"
    edge_dim: int = None  # Will be set from graph_provider
    edge_pre_mlp: bool = False

    def __post_init__(self):
        self.layer_kernels = load_layer_kernels(instance=False)


class TestGraphTransformerProcessor:
    """Test the GraphTransformerProcessor class."""

    NUM_NODES: int = 100
    NUM_EDGES: int = 200

    @pytest.fixture(scope="module")
    def fake_graph(self, device) -> tuple[HeteroData, int]:
        graph = HeteroData()
        graph["nodes"].x = torch.rand((self.NUM_NODES, 2), device=device)
        graph[("nodes", "to", "nodes")].edge_index = torch.randint(
            0, self.NUM_NODES, (2, self.NUM_EDGES), device=device
        )
        graph[("nodes", "to", "nodes")].edge_attr1 = torch.rand((self.NUM_EDGES, 3), device=device)
        graph[("nodes", "to", "nodes")].edge_attr2 = torch.rand((self.NUM_EDGES, 4), device=device)
        return graph

    @pytest.fixture
    def graphtransformer_init(self):
        return GraphTransformerProcessorConfig()

    @pytest.fixture
    def graph_provider(self, fake_graph, device):
        provider = create_graph_provider(
            graph=fake_graph[("nodes", "to", "nodes")],
            edge_attribute_names=["edge_attr1", "edge_attr2"],
            src_size=self.NUM_NODES,
            dst_size=self.NUM_NODES,
            trainable_size=6,
        )
        return provider.to(device)

    @pytest.fixture
    def graphtransformer_processor(self, graphtransformer_init, graph_provider, device):
        config = asdict(graphtransformer_init)
        config["edge_dim"] = graph_provider.edge_dim
        return GraphTransformerProcessor(**config).to(device)

    def test_graphtransformer_processor_init(self, graphtransformer_processor, graphtransformer_init, graph_provider):
        assert graphtransformer_processor.num_chunks == graphtransformer_init.num_chunks
        assert graphtransformer_processor.num_channels == graphtransformer_init.num_channels
        assert (
            graphtransformer_processor.chunk_size
            == graphtransformer_init.num_layers // graphtransformer_init.num_chunks
        )
        assert isinstance(graph_provider.trainable, TrainableTensor)

    def test_all_blocks(self, graphtransformer_processor):
        assert all(isinstance(block, GraphTransformerProcessorBlock) for block in graphtransformer_processor.proc)

    def test_custom_attn_channels(self, graphtransformer_init, graph_provider, device):
        config = asdict(graphtransformer_init)
        config["edge_dim"] = graph_provider.edge_dim
        config["attn_channels"] = 96

        processor = GraphTransformerProcessor(**config).to(device)

        assert processor.proc[0].attn_channels == 96
        assert processor.proc[0].out_channels_conv == 96 // graphtransformer_init.num_heads
        assert processor.proc[0].projection.in_features == 96
        assert processor.proc[0].projection.out_features == graphtransformer_init.num_channels

    def test_forward(self, graphtransformer_processor, graphtransformer_init, graph_provider):
        batch_size = 1

        x = torch.rand(
            (self.NUM_NODES, graphtransformer_init.num_channels),
            device=next(graphtransformer_processor.parameters()).device,
        )
        shard_info = GraphShardInfo(nodes=[self.NUM_NODES], edges=[self.NUM_EDGES * batch_size])

        # Run forward pass of processor
        edge_attr, edge_index, _ = graph_provider.get_edges(batch_size=batch_size)
        output = graphtransformer_processor.forward(
            x,
            batch_size,
            shard_info,
            edge_attr,
            edge_index,
        )
        assert output.shape == (self.NUM_NODES, graphtransformer_init.num_channels)

        # Generate dummy target and loss function
        loss_fn = torch.nn.MSELoss()
        target = torch.rand((self.NUM_NODES, graphtransformer_init.num_channels), device=output.device)
        loss = loss_fn(output, target)

        # Check loss
        assert loss.item() >= 0

        # Backward pass
        loss.backward()

        # Check gradients of trainable tensor
        assert graph_provider.trainable.trainable.grad.shape == (
            self.NUM_EDGES,
            6,
        )

        # Check gradients of processor
        for param in graphtransformer_processor.parameters():
            assert param.grad is not None, f"param.grad is None for {param}"
            assert param.grad.shape == param.shape, (
                f"param.grad.shape ({param.grad.shape}) != param.shape ({param.shape}) for {param}"
            )

    def test_processor_shares_one_halo_info_across_layers(
        self, graphtransformer_processor, graphtransformer_init, graph_provider, monkeypatch
    ):
        batch_size = 1
        x = torch.rand(
            (self.NUM_NODES, graphtransformer_init.num_channels),
            device=next(graphtransformer_processor.parameters()).device,
        )
        edge_attr, edge_index, _ = graph_provider.get_edges(batch_size=batch_size)
        shard_info = GraphShardInfo(nodes=[self.NUM_NODES], edges=[self.NUM_EDGES])
        halo_info = HaloInfo(
            num_local_src_nodes=self.NUM_NODES,
            num_local_dst_nodes=self.NUM_NODES,
            num_halo_nodes=0,
            send_indices=(),
            recv_counts=(),
            edge_index_local=edge_index,
        )
        monkeypatch.setattr(
            graphtransformer_processor,
            "_get_or_build_cached_halo_info",
            lambda *args: halo_info,
        )

        received_halo_info = []
        hooks = [
            block.register_forward_pre_hook(
                lambda module, args, kwargs: received_halo_info.append(kwargs["halo_info"]),
                with_kwargs=True,
            )
            for block in graphtransformer_processor.proc
        ]
        try:
            with torch.no_grad():
                graphtransformer_processor(
                    x,
                    batch_size,
                    shard_info,
                    edge_attr,
                    edge_index,
                )
        finally:
            for hook in hooks:
                hook.remove()

        assert received_halo_info == [halo_info] * graphtransformer_init.num_layers

    def test_distributed_block_requires_halo_info(self, graphtransformer_processor):
        block = graphtransformer_processor.proc[0]
        group = Mock()
        group.size.return_value = 2
        x = torch.empty(0, graphtransformer_processor.num_channels, device=next(block.parameters()).device)
        with pytest.raises(ValueError, match="requires halo_info"):
            block._forward_edges_shard_strategy(
                x, torch.empty(0), torch.empty(2, 0, dtype=torch.long), GraphShardInfo(), 1, group, 1, True
            )

    def test_distributed_halo_requires_sharded_nodes(self, graphtransformer_processor, graph_provider):
        _, edge_index, _ = graph_provider.get_edges(batch_size=1)
        x = torch.empty(self.NUM_NODES, graphtransformer_processor.num_channels, device=edge_index.device)
        group = Mock()
        group.size.return_value = 2
        with pytest.raises(ValueError, match="sharded nodes"):
            graphtransformer_processor._get_or_build_cached_halo_info(
                x, edge_index, GraphShardInfo(nodes=None, edges=[self.NUM_EDGES, 0]), 1, group
            )

    def test_processor_caches_halo_info_for_each_graph_layout(self, graphtransformer_processor, monkeypatch):
        group = Mock()
        graph_a = GraphShardInfo(nodes=[60, 40], edges=[120, 80])
        graph_b = GraphShardInfo(nodes=[50, 50], edges=[100, 100])
        x = torch.empty(60, graphtransformer_processor.num_channels)
        edge_index = torch.empty(2, 120, dtype=torch.long)
        halo_a = Mock(spec=HaloInfo)
        halo_b = Mock(spec=HaloInfo)

        monkeypatch.setattr(
            "anemoi.models.layers.processor.model_is_distributed",
            lambda _group: True,
        )
        monkeypatch.setattr(
            "anemoi.models.layers.processor.halo_cache_specs",
            lambda shard_info, _group: (tuple(shard_info.nodes), tuple(shard_info.edges)),
        )
        monkeypatch.setattr(
            "anemoi.models.layers.processor.build_graph_partition_from_shard_info",
            Mock(),
        )
        build_halo = Mock(side_effect=[halo_a, halo_b])
        monkeypatch.setattr("anemoi.models.layers.processor.build_halo_info", build_halo)

        assert graphtransformer_processor._get_or_build_cached_halo_info(x, edge_index, graph_a, 1, group) is halo_a
        assert graphtransformer_processor._get_or_build_cached_halo_info(x, edge_index, graph_b, 1, group) is halo_b
        assert graphtransformer_processor._get_or_build_cached_halo_info(x, edge_index, graph_a, 1, group) is halo_a
        assert build_halo.call_count == 2
        assert len(graphtransformer_processor._halo_info_cache) == 2

    def test_processor_keeps_equal_layouts_separate_by_graph_identity(
        self, graphtransformer_processor, monkeypatch
    ):
        group = Mock()
        shard_info = GraphShardInfo(nodes=[60, 40], edges=[120, 80])
        x = torch.empty(60, graphtransformer_processor.num_channels)
        edge_index = torch.empty(2, 120, dtype=torch.long)
        halo_a = Mock(spec=HaloInfo)
        halo_b = Mock(spec=HaloInfo)

        monkeypatch.setattr(
            "anemoi.models.layers.processor.model_is_distributed",
            lambda _group: True,
        )
        monkeypatch.setattr(
            "anemoi.models.layers.processor.halo_cache_specs",
            lambda graph_shard_info, _group: (tuple(graph_shard_info.nodes), tuple(graph_shard_info.edges)),
        )
        monkeypatch.setattr(
            "anemoi.models.layers.processor.build_graph_partition_from_shard_info",
            Mock(),
        )
        build_halo = Mock(side_effect=[halo_a, halo_b])
        monkeypatch.setattr("anemoi.models.layers.processor.build_halo_info", build_halo)

        assert (
            graphtransformer_processor._get_or_build_cached_halo_info(
                x, edge_index, shard_info, 1, group, graph_cache_key="domain_a_hidden"
            )
            is halo_a
        )
        assert (
            graphtransformer_processor._get_or_build_cached_halo_info(
                x, edge_index, shard_info, 1, group, graph_cache_key="domain_b_hidden"
            )
            is halo_b
        )
        assert (
            graphtransformer_processor._get_or_build_cached_halo_info(
                x, edge_index, shard_info, 1, group, graph_cache_key="domain_a_hidden"
            )
            is halo_a
        )
        assert build_halo.call_count == 2
        assert len(graphtransformer_processor._halo_info_cache) == 2

    def test_unsorted_edges_are_sorted_before_forward(
        self, graphtransformer_processor, graphtransformer_init, graph_provider
    ):
        batch_size = 1
        x = torch.rand(
            (self.NUM_NODES, graphtransformer_init.num_channels),
            device=next(graphtransformer_processor.parameters()).device,
        )
        shard_info = GraphShardInfo(nodes=[self.NUM_NODES], edges=[self.NUM_EDGES * batch_size])
        edge_attr, edge_index, _ = graph_provider.get_edges(batch_size=batch_size)

        with torch.no_grad():
            output_sorted = graphtransformer_processor.forward(
                x,
                batch_size,
                shard_info,
                edge_attr,
                edge_index,
            )

            perm = torch.randperm(edge_index.shape[1], device=edge_index.device)
            output_unsorted = graphtransformer_processor.forward(
                x,
                batch_size,
                shard_info,
                edge_attr[perm],
                edge_index[:, perm],
                edges_are_dst_sorted=False,
            )

        assert torch.allclose(output_sorted, output_unsorted, atol=1e-4)

    def test_graphtransformer_processor_accepts_fractional_mlp_hidden_ratio(
        self, graphtransformer_init, graph_provider, device
    ):
        config = asdict(graphtransformer_init)
        config["edge_dim"] = graph_provider.edge_dim
        config["mlp_hidden_ratio"] = 2.67
        processor = GraphTransformerProcessor(**config).to(device)

        expected_hidden_dim = compute_mlp_hidden_dim(graphtransformer_init.num_channels, 2.67)
        assert processor.proc[0].node_dst_mlp.mlp[0].out_features == expected_hidden_dim
