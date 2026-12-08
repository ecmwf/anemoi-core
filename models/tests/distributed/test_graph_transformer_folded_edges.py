# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Sharded graph transformer mappers and processors give the same results with the folded-edge Triton backend as
with the plain one.

With heads sharding, every rank gathers the raw edge attributes and works on its own heads' slice of
the edge projection, so the edge gradients are added up over the ranks. With q/k norms, the folded
kernels apply them to the heads each rank holds.
"""

from copy import deepcopy
from itertools import product

import pytest
import torch
import torch.distributed as dist

from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.khop_edges import shard_edges_1hop
from anemoi.models.distributed.khop_edges import sort_edge_index_by_dst
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.mapper import GraphTransformerForwardMapper
from anemoi.models.layers.processor import GraphTransformerProcessor
from anemoi.models.layers.utils import load_layer_kernels

from ._distributed_runner import _run_distributed_test


def _check_folded_mapper(*, rank, world_size, device, group, shard_strategy, qk_norm) -> None:
    torch.manual_seed(42)
    config = dict(
        in_channels_src=4,
        in_channels_dst=3,
        num_channels=16 * world_size,
        num_heads=2 * world_size,
        num_chunks=1,
        mlp_hidden_ratio=2,
        edge_dim=5,
        edge_pre_mlp=True,
        qk_norm=qk_norm,
        gradient_checkpointing=False,
        layer_kernels=load_layer_kernels(instance=False),
        shard_strategy=shard_strategy,
    )
    plain = GraphTransformerForwardMapper(**config, graph_attention_backend="triton").to(device)
    folded = GraphTransformerForwardMapper(**config, graph_attention_backend="triton_folded_edges").to(device)
    folded.load_state_dict(plain.state_dict())
    reference = deepcopy(plain)

    n_src, n_dst = 4 * world_size + 1, 5 * world_size + 1
    src_sizes = get_balanced_partition_sizes(n_src, world_size)
    dst_sizes = get_balanced_partition_sizes(n_dst, world_size)
    dst_slice = slice(sum(dst_sizes[:rank]), sum(dst_sizes[: rank + 1]))
    # Three sources per destination; the last two destinations have none.
    dst_ids = torch.arange(n_dst - 2, device=device).repeat_interleave(3)
    src_ids = (dst_ids + torch.arange(3, device=device).repeat(n_dst - 2)) % n_src
    edge_index = torch.stack((src_ids, dst_ids))
    edge_attr = torch.randn(len(dst_ids), 5, device=device)
    values = [torch.randn(n_src, 4, device=device), torch.randn(n_dst, 3, device=device)]
    weights = torch.randn(n_dst, 16 * world_size, device=device)

    full = [value.clone().requires_grad_() for value in values]
    full_edges = edge_attr.clone().requires_grad_()
    expected = reference(
        tuple(full),
        batch_size=1,
        shard_info=BipartiteGraphShardInfo(src_nodes=None, dst_nodes=None, edges=None),
        edge_attr=full_edges,
        edge_index=edge_index,
    )[1]
    (expected * weights).sum().backward()

    for src_sharded, dst_sharded in product((False, True), repeat=2):
        layouts = (src_sizes if src_sharded else None, dst_sizes if dst_sharded else None)
        results = []
        for mapper in (plain, folded):
            mapper.zero_grad()
            inputs = [value.clone().requires_grad_() for value in values]
            edges = edge_attr.clone().requires_grad_()
            local = [
                value if sizes is None else shard_tensor(value, 0, sizes, group)
                for value, sizes in zip(inputs, layouts, strict=True)
            ]
            out = mapper(
                tuple(local),
                batch_size=1,
                shard_info=BipartiteGraphShardInfo(src_nodes=layouts[0], dst_nodes=layouts[1], edges=None),
                edge_attr=edges,
                edge_index=edge_index,
                model_comm_group=group,
                keep_x_dst_sharded=True,
            )[1]
            torch.testing.assert_close(out, expected[dst_slice], atol=1e-4, rtol=1e-4)
            (out * weights[dst_slice]).sum().backward()
            for value, expected_value in zip(inputs, full, strict=True):
                torch.testing.assert_close(value.grad, expected_value.grad, atol=1e-4, rtol=1e-4)
            # The backends split the parameter gradients differently over the ranks (with heads sharding,
            # folded gives each rank its own heads' share of the edge projection), so compare the sums
            # over the ranks, which is what training adds up.
            parameter_grads = [parameter.grad.clone() for parameter in mapper.parameters()]
            for grad in parameter_grads:
                dist.all_reduce(grad, group=group)
            results.append([edges.grad] + parameter_grads)

        names = ["edge_attr"] + [name for name, _ in plain.named_parameters()]
        for name, plain_grad, folded_grad in zip(names, *results, strict=True):
            torch.testing.assert_close(folded_grad, plain_grad, atol=1e-4, rtol=1e-4, msg=lambda m, n=name: f"{n}: {m}")


def _check_folded_processor(*, rank, world_size, device, group, shard_strategy, qk_norm, pre_sharded) -> None:
    # An odd number of heads, so heads sharding gives the ranks different numbers of heads.
    num_heads = 2 * world_size + 1
    num_channels = 8 * num_heads
    num_nodes = 12 * world_size + 5
    edge_dim = 5

    # Random edges into all but the last two nodes, which have none.
    generator = torch.Generator().manual_seed(0)
    dst = torch.randint(0, num_nodes - 2, (8 * num_nodes,), generator=generator)
    src = torch.randint(0, num_nodes, (8 * num_nodes,), generator=generator)
    edge_index, perm = sort_edge_index_by_dst(torch.stack((src, dst)), max_value=num_nodes)
    edge_attr = torch.randn(edge_index.shape[1], edge_dim, generator=generator)[perm].to(device)
    edge_index = edge_index.to(device)
    x = torch.randn(num_nodes, num_channels, generator=generator).to(device)
    weights = torch.randn(num_nodes, num_channels, generator=generator).to(device)

    torch.manual_seed(1)
    config = dict(
        num_layers=2,
        num_channels=num_channels,
        num_chunks=1,
        num_heads=num_heads,
        mlp_hidden_ratio=2,
        qk_norm=qk_norm,
        cpu_offload=False,
        layer_kernels=load_layer_kernels(instance=False),
        edge_dim=edge_dim,
        shard_strategy=shard_strategy,
    )
    plain = GraphTransformerProcessor(**config, graph_attention_backend="triton").to(device)
    folded = GraphTransformerProcessor(**config, graph_attention_backend="triton_folded_edges").to(device)
    folded.load_state_dict(plain.state_dict())
    reference = deepcopy(plain)

    # Reference: the whole graph in one process.
    x_full = x.clone().requires_grad_()
    expected = reference(x_full, 1, GraphShardInfo(), edge_attr, edge_index, model_comm_group=None)
    (expected * weights).sum().backward()
    expected_grads = {name: parameter.grad for name, parameter in reference.named_parameters()}

    sizes = get_balanced_partition_sizes(num_nodes, world_size)
    local_nodes = slice(sum(sizes[:rank]), sum(sizes[: rank + 1]))
    edge_shard_sizes = None
    if pre_sharded:
        # Each rank passes only the edges into its own nodes.
        edge_attr, edge_index, edge_shard_sizes = shard_edges_1hop(edge_attr, edge_index, num_nodes, num_nodes, group)
    shard_info = GraphShardInfo(nodes=sizes, edges=edge_shard_sizes)
    tolerances = {"atol": 1e-4, "rtol": 1e-4}

    results = []
    for processor in (plain, folded):
        x_local = x[local_nodes].clone().requires_grad_()
        edges = edge_attr.clone().requires_grad_()
        out = processor(x_local, 1, shard_info, edges, edge_index, model_comm_group=group)
        torch.testing.assert_close(out, expected[local_nodes], **tolerances)
        (out * weights[local_nodes]).sum().backward()
        torch.testing.assert_close(x_local.grad, x_full.grad[local_nodes], **tolerances)
        for name, parameter in processor.named_parameters():
            # Each rank holds its share of the parameter gradients; together they make the whole.
            grad = parameter.grad.clone()
            dist.all_reduce(grad, group=group)
            torch.testing.assert_close(grad, expected_grads[name], **tolerances, msg=lambda m, n=name: f"{n}: {m}")
        results.append(edges.grad)

    torch.testing.assert_close(results[1], results[0], **tolerances, msg=lambda m: f"edge_attr: {m}")


# Edge-sharded processors exchange halo nodes between ranks; they get either the whole edge list or
# each rank's own edges.
CASES = [
    pytest.param("mapper", "edges", False, id="mapper-edges"),
    pytest.param("mapper", "heads", False, id="mapper-heads"),
    pytest.param("processor", "edges", False, id="processor-edges"),
    pytest.param("processor", "edges", True, id="processor-edges-pre_sharded"),
    pytest.param("processor", "heads", False, id="processor-heads"),
]


@pytest.mark.distributed
@pytest.mark.parametrize("qk_norm", [False, True], ids=["no_norm", "qk_norm"])
@pytest.mark.parametrize("layer,shard_strategy,pre_sharded", CASES)
def test_folded_edges_matches_plain_triton_when_sharded(
    distributed_backend, distributed_world_size, layer, shard_strategy, pre_sharded, qk_norm
) -> None:
    if distributed_backend != "nccl":
        pytest.skip("The Triton kernels run on GPUs only.")
    check, extra = (
        (_check_folded_mapper, {}) if layer == "mapper" else (_check_folded_processor, {"pre_sharded": pre_sharded})
    )
    _run_distributed_test(
        check,
        backend=distributed_backend,
        world_size=distributed_world_size,
        shard_strategy=shard_strategy,
        qk_norm=qk_norm,
        **extra,
    )
