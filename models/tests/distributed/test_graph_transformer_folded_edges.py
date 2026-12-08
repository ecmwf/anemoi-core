# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""A sharded graph transformer mapper gives the same results with the folded-edge Triton backend as with the plain one.

With heads sharding, every rank gathers the raw edge attributes and works on its own heads' slice of
the edge projection, so the edge gradients are added up over the ranks.
"""

from copy import deepcopy
from itertools import product

import pytest
import torch

from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.mapper import GraphTransformerForwardMapper
from anemoi.models.layers.utils import load_layer_kernels

from ._distributed_runner import _run_distributed_test


def _check_folded_mapper(*, rank, world_size, device, group, shard_strategy) -> None:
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
            results.append([edges.grad] + [parameter.grad for parameter in mapper.parameters()])

        names = ["edge_attr"] + [name for name, _ in plain.named_parameters()]
        for name, plain_grad, folded_grad in zip(names, *results, strict=True):
            torch.testing.assert_close(folded_grad, plain_grad, atol=1e-4, rtol=1e-4, msg=lambda m, n=name: f"{n}: {m}")


@pytest.mark.distributed
@pytest.mark.parametrize("shard_strategy", ["edges", "heads"])
def test_folded_edges_mapper_matches_plain_triton_when_sharded(
    distributed_backend, distributed_world_size, shard_strategy
) -> None:
    if distributed_backend != "nccl":
        pytest.skip("The Triton kernels run on GPUs only.")
    _run_distributed_test(
        _check_folded_mapper,
        backend=distributed_backend,
        world_size=distributed_world_size,
        shard_strategy=shard_strategy,
    )
