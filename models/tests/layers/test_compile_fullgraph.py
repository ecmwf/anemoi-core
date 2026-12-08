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
def test_graph_chunk_plan_gives_chunk_subgraphs(num_parts: int) -> None:
    """Make sure that each chunk of the plan holds the edges of its dst nodes, with local indices."""
    generator = torch.Generator().manual_seed(0)
    edge_index = _sorted_edge_index(NUM_SRC, NUM_DST, NUM_EDGES, generator)

    plan = build_graph_chunk_plan(edge_index, num_parts, (NUM_SRC, NUM_DST))
    assert plan.num_parts == num_parts
    assert plan.dst_ranges[0][0] == 0 and plan.dst_ranges[-1][1] == NUM_DST
    assert plan.edge_ranges[0][0] == 0 and plan.edge_ranges[-1][1] == NUM_EDGES

    for chunk_id in range(num_parts):
        dst_start, dst_end = plan.dst_ranges[chunk_id]
        edge_start, edge_end = plan.edge_ranges[chunk_id]
        in_chunk = (edge_index[1] >= dst_start) & (edge_index[1] < dst_end)
        expected = edge_index[:, in_chunk]

        assert in_chunk.nonzero().squeeze(1).tolist() == list(range(edge_start, edge_end))
        torch.testing.assert_close(plan.src_ids[chunk_id], torch.unique(expected[0]))
        # local indices map back to the global indices
        chunk_edge_index = plan.edge_indices[chunk_id]
        torch.testing.assert_close(plan.src_ids[chunk_id][chunk_edge_index[0]], expected[0])
        torch.testing.assert_close(chunk_edge_index[1] + dst_start, expected[1])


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
    compiled.compile_for_training(fullgraph=True, dynamic=False)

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


def _cpu_mapper() -> GraphTransformerForwardMapper:
    return GraphTransformerForwardMapper(
        in_channels_src=5,
        in_channels_dst=6,
        num_channels=NUM_CHANNELS,
        num_chunks=2,
        num_heads=4,
        mlp_hidden_ratio=2,
        edge_dim=3,
        layer_kernels=load_layer_kernels(instance=False),
    )


def test_mapper_prepass_builds_plans_once_for_each_graph_size(mocker) -> None:
    """Make sure that the mapper pre-pass builds plans for each new graph size, and only one time for each size."""
    mapper = _cpu_mapper()
    build = mocker.patch("anemoi.models.layers.mapper.build_graph_chunk_plan", wraps=build_graph_chunk_plan)
    shard_info = BipartiteGraphShardInfo(src_nodes=None, dst_nodes=None, edges=None)
    generator = torch.Generator().manual_seed(0)

    for num_edges in [NUM_EDGES, NUM_EDGES // 2, NUM_EDGES]:
        edge_index = _sorted_edge_index(NUM_SRC, NUM_DST, num_edges, generator)
        x = (torch.randn(NUM_SRC, 5), torch.randn(NUM_DST, 6))
        mapper.compile_prepass(x, 1, shard_info, torch.randn(num_edges, 3), edge_index)

    assert build.call_count == 2
    assert len(mapper._compiled_chunk_plans) == 2


def test_processor_prepass_skips_edge_preparation_when_halo_is_cached(mocker) -> None:
    """Make sure that the processor pre-pass does not sort and shard the edges again when the halo info is cached."""
    processor = GraphTransformerProcessor(
        num_layers=1,
        num_channels=NUM_CHANNELS,
        num_chunks=1,
        num_heads=4,
        mlp_hidden_ratio=2,
        edge_dim=3,
        layer_kernels=load_layer_kernels(instance=False),
    )
    mocker.patch("anemoi.models.layers.processor.model_is_distributed", return_value=True)
    mocker.patch("anemoi.models.layers.processor.halo_cache_specs", return_value=("specs",))
    prepare_edges = mocker.patch.object(processor, "_prepare_edges")
    build_halo = mocker.patch.object(processor, "_get_or_build_cached_halo_info")
    shard_info = GraphShardInfo(nodes=[NUM_DST, NUM_DST], edges=[NUM_EDGES, NUM_EDGES])
    group = mocker.Mock()
    x, edge_attr, edge_index = torch.randn(NUM_DST, NUM_CHANNELS), torch.randn(NUM_EDGES, 3), torch.zeros(2, NUM_EDGES)

    processor._cached_halo_info, processor._cached_halo_cache_specs = object(), ("specs",)
    processor.compile_prepass(x, 1, shard_info, edge_attr, edge_index, group)
    prepare_edges.assert_not_called()
    build_halo.assert_not_called()

    processor._cached_halo_info = None
    prepare_edges.return_value = (NUM_DST, edge_attr, edge_index, shard_info)
    processor.compile_prepass(x, 1, shard_info, edge_attr, edge_index, group)
    prepare_edges.assert_called_once()
    build_halo.assert_called_once()
