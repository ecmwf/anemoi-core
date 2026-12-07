# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for torch.compile of full mappers and processors without graph breaks."""

import copy

import pytest
import torch
import torch.distributed as dist
from torch_geometric.data import HeteroData

from anemoi.models.distributed.khop_edges import build_graph_chunk_plan
from anemoi.models.distributed.khop_edges import build_graph_partition
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.graph_provider import create_graph_provider
from anemoi.models.layers.mapper import GraphTransformerBackwardMapper
from anemoi.models.layers.mapper import GraphTransformerForwardMapper
from anemoi.models.layers.processor import GraphTransformerProcessor
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.utils.compile import _meets_library_versions_for_compile

NUM_SRC = 300
NUM_DST = 120
NUM_EDGES = 1500
NUM_CHANNELS = 64

requires_compile_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and _meets_library_versions_for_compile()),
    reason="needs a GPU and triton",
)


@pytest.fixture(scope="module")
def single_rank_group(tmp_path_factory):
    """Give a process group of size 1, as training does with 1 GPU per model.

    Some code (for example the dropout guard) only runs when the group is not None.
    """
    created = False
    if not dist.is_initialized():
        store = dist.FileStore(str(tmp_path_factory.mktemp("dist") / "store"), 1)
        dist.init_process_group("nccl", store=store, rank=0, world_size=1)
        created = True
    yield dist.new_group([0])
    if created:
        dist.destroy_process_group()


def _sorted_edge_index(num_src: int, num_dst: int, num_edges: int, generator: torch.Generator) -> torch.Tensor:
    edge_index = torch.stack(
        [
            torch.randint(0, num_src, (num_edges,), generator=generator),
            torch.randint(0, num_dst, (num_edges,), generator=generator),
        ]
    )
    order = torch.argsort(edge_index[1], stable=True)
    return edge_index[:, order]


@pytest.mark.parametrize("num_parts", [1, 3])
def test_graph_chunk_plan_matches_partition(num_parts: int) -> None:
    """Make sure that the chunk plan gives the same subgraphs as GraphPartition.materialise."""
    generator = torch.Generator().manual_seed(0)
    edge_index = _sorted_edge_index(NUM_SRC, NUM_DST, NUM_EDGES, generator)
    x = (torch.randn(NUM_SRC, 4, generator=generator), torch.randn(NUM_DST, 4, generator=generator))
    edge_attr = torch.randn(NUM_EDGES, 2, generator=generator)

    partition = build_graph_partition(edge_index, num_parts, (NUM_SRC, NUM_DST))
    plan = build_graph_chunk_plan(edge_index, num_parts, (NUM_SRC, NUM_DST))
    assert plan.num_parts == num_parts

    for chunk_id in range(num_parts):
        (x_src_ref, x_dst_ref), edge_attr_ref, edge_index_ref, _ = partition.materialise(
            chunk_id, x, edge_attr, edge_index.clone()
        )
        dst_start, dst_end = plan.dst_ranges[chunk_id]
        edge_start, edge_end = plan.edge_ranges[chunk_id]
        torch.testing.assert_close(x[0][plan.src_ids[chunk_id]], x_src_ref)
        torch.testing.assert_close(x[1][dst_start:dst_end], x_dst_ref)
        torch.testing.assert_close(edge_attr[edge_start:edge_end], edge_attr_ref)
        torch.testing.assert_close(plan.edge_indices[chunk_id], edge_index_ref)


def _graph_provider(num_src: int, num_dst: int, device: torch.device):
    generator = torch.Generator().manual_seed(1)
    graph = HeteroData()
    graph[("src", "to", "dst")].edge_index = _sorted_edge_index(num_src, num_dst, NUM_EDGES, generator)
    graph[("src", "to", "dst")].edge_attr1 = torch.rand((NUM_EDGES, 3), generator=generator)
    provider = create_graph_provider(
        graph=graph[("src", "to", "dst")],
        edge_attribute_names=["edge_attr1"],
        src_size=num_src,
        dst_size=num_dst,
        trainable_size=4,
    )
    return provider.to(device)


def _compile_and_compare(module: torch.nn.Module, make_inputs, run) -> None:
    """Compile a copy of the module with fullgraph=True and dynamic=False, then compare it to eager.

    Fullgraph compilation fails when there is a graph break. The test does two steps:
    the second step makes sure that the cached chunk plans do not cause a recompilation.
    """
    torch._dynamo.reset()
    compiled = copy.deepcopy(module)
    compiled.compile(fullgraph=True, dynamic=False)

    for step in range(2):
        out_eager = run(module, make_inputs())
        out_compiled = run(compiled, make_inputs())
        torch.testing.assert_close(out_compiled, out_eager, rtol=1e-3, atol=1e-3, msg=f"forward, step {step}")

        out_eager.square().mean().backward()
        out_compiled.square().mean().backward()
        for (name, p_eager), p_compiled in zip(module.named_parameters(), compiled.parameters()):
            torch.testing.assert_close(p_compiled.grad, p_eager.grad, rtol=1e-3, atol=1e-3, msg=name)
        module.zero_grad(set_to_none=True)
        compiled.zero_grad(set_to_none=True)


@requires_compile_gpu
@pytest.mark.parametrize("mapper_cls", [GraphTransformerForwardMapper, GraphTransformerBackwardMapper])
@pytest.mark.parametrize("num_chunks", [1, 2])
def test_graphtransformer_mapper_compiles_fullgraph(mapper_cls, num_chunks: int, single_rank_group) -> None:
    """Make sure that a full graph transformer mapper compiles without graph breaks and agrees with eager."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    provider = _graph_provider(NUM_SRC, NUM_DST, device)
    is_forward = mapper_cls is GraphTransformerForwardMapper
    src_channels = 5 if is_forward else NUM_CHANNELS
    dst_channels = 6 if is_forward else NUM_CHANNELS
    mapper = mapper_cls(
        in_channels_src=src_channels,
        in_channels_dst=dst_channels,
        num_channels=NUM_CHANNELS,
        out_channels_dst=None if is_forward else 7,
        num_chunks=num_chunks,
        num_heads=4,
        mlp_hidden_ratio=2,
        edge_dim=provider.edge_dim,
        layer_kernels=load_layer_kernels(instance=False),
        graph_attention_backend="triton",
        gradient_checkpointing=True,
    ).to(device)
    shard_info = BipartiteGraphShardInfo(src_nodes=None, dst_nodes=None, edges=None)

    def make_inputs():
        generator = torch.Generator(device=device).manual_seed(2)
        x_src = torch.randn(NUM_SRC, src_channels, device=device, generator=generator)
        x_dst = torch.randn(NUM_DST, dst_channels, device=device, generator=generator)
        return x_src, x_dst

    def run(m, x):
        edge_attr, edge_index, _ = provider.get_edges(batch_size=1)
        out = m(x, 1, shard_info, edge_attr.detach(), edge_index, model_comm_group=single_rank_group)
        return out[1] if isinstance(out, tuple) else out

    _compile_and_compare(mapper, make_inputs, run)


@requires_compile_gpu
def test_graphtransformer_processor_compiles_fullgraph(single_rank_group) -> None:
    """Make sure that a full graph transformer processor compiles without graph breaks and agrees with eager."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    provider = _graph_provider(NUM_DST, NUM_DST, device)
    processor = GraphTransformerProcessor(
        num_layers=4,
        num_channels=NUM_CHANNELS,
        num_chunks=2,
        num_heads=4,
        mlp_hidden_ratio=2,
        edge_dim=provider.edge_dim,
        layer_kernels=load_layer_kernels(instance=False),
        graph_attention_backend="triton",
        gradient_checkpointing=True,
    ).to(device)
    shard_info = GraphShardInfo(nodes=None, edges=None)

    def make_inputs():
        generator = torch.Generator(device=device).manual_seed(2)
        return torch.randn(NUM_DST, NUM_CHANNELS, device=device, generator=generator)

    def run(m, x):
        edge_attr, edge_index, _ = provider.get_edges(batch_size=1)
        return m(x, 1, shard_info, edge_attr.detach(), edge_index, model_comm_group=single_rank_group)

    _compile_and_compare(processor, make_inputs, run)
