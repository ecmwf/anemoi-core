# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Sharded graph attention gives the same result as the unsharded layer for every inference backend.

The ``triton_fused`` backend projects the edge features inside the attention kernel. An edge shard holds the
edges of a range of destination nodes, so most destination nodes of a rank have no edge at all; this test also
leaves some destination nodes without edges in the full graph.

The fused path is used only for edge sharding and without autograd. Heads sharding (the projected edges are
exchanged between ranks) and training (the kernel has no backward) must fall back to the regular path and give
the same result, including the gradients.
"""

from copy import deepcopy

import pytest
import torch

import anemoi.models.layers.block as block_module
from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.block import GraphTransformerBaseBlock
from anemoi.models.layers.mapper import GraphTransformerForwardMapper
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.triton.utils import is_triton_available

from ._distributed_runner import _run_distributed_test


def _mapper(
    backend: str, num_chunks: int, device: torch.device, shard_strategy: str = "edges"
) -> GraphTransformerForwardMapper:
    torch.manual_seed(0)
    return GraphTransformerForwardMapper(
        in_channels_src=8,
        in_channels_dst=6,
        num_channels=64,
        num_heads=4,
        num_chunks=num_chunks,
        mlp_hidden_ratio=2,
        gradient_checkpointing=False,
        layer_kernels=load_layer_kernels(instance=False),
        edge_dim=3,
        shard_strategy=shard_strategy,
        graph_attention_backend=backend,
    ).to(device)


def _check_fused_edge_attention(
    *, rank, world_size, device, group, attention_backend, num_chunks, shard_strategy
) -> None:
    calls = []  # one entry per launch of the fused kernel (not per entry into the fused code path)
    original = getattr(block_module, "graph_transformer_attention_fused_edges", None)  # absent without triton

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    fused = attention_backend == "triton_fused"
    if fused and original is not None:
        block_module.graph_transformer_attention_fused_edges = counting
    try:
        mapper = _mapper(attention_backend, num_chunks, device, shard_strategy).eval()

        n_src, n_dst = 5 * world_size + 3, 7 * world_size + 2
        src_sizes = get_balanced_partition_sizes(n_src, world_size)
        dst_sizes = get_balanced_partition_sizes(n_dst, world_size)
        dst_slice = slice(sum(dst_sizes[:rank]), sum(dst_sizes[: rank + 1]))

        # Edges sorted by destination; every third destination node has no edge, the others 1 to 4 edges.
        generator = torch.Generator().manual_seed(1)
        degree = torch.randint(1, 5, (n_dst,), generator=generator)
        degree[::3] = 0
        dst_ids = torch.arange(n_dst).repeat_interleave(degree).to(device)
        src_ids = torch.randint(0, n_src, (len(dst_ids),), generator=generator).to(device)
        edge_index = torch.stack((src_ids, dst_ids))
        edge_attr = torch.randn(len(dst_ids), 3, device=device)
        x_src = torch.randn(n_src, 8, device=device)
        x_dst = torch.randn(n_dst, 6, device=device)
        kwargs = dict(batch_size=1, edge_index=edge_index, edge_attr=edge_attr)

        with torch.no_grad():
            expected = mapper(
                (x_src, x_dst), shard_info=BipartiteGraphShardInfo(src_nodes=None, dst_nodes=None, edges=None), **kwargs
            )[1]
            unsharded_calls = len(calls)

            for src_sharded in (False, True):
                src_sizes_used = src_sizes if src_sharded else None
                local = (
                    x_src if not src_sharded else shard_tensor(x_src, 0, src_sizes, group),
                    shard_tensor(x_dst, 0, dst_sizes, group),
                )
                actual = mapper(
                    local,
                    shard_info=BipartiteGraphShardInfo(src_nodes=src_sizes_used, dst_nodes=dst_sizes, edges=None),
                    model_comm_group=group,
                    keep_x_dst_sharded=True,
                    **kwargs,
                )[1]
                torch.testing.assert_close(actual, expected[dst_slice], atol=2e-5, rtol=2e-5)

            if fused:
                if shard_strategy == "edges":
                    assert unsharded_calls > 0, "the unsharded run did not take the fused path"
                    assert len(calls) > unsharded_calls, "the edge-sharded runs did not take the fused path"
                else:
                    # The fused path is tied to shard_strategy="edges", also without a process group.
                    assert not calls, "a heads-strategy layer must not take the fused path"

                # The fused result must also agree with the reference implementation of the same layer.
                reference = deepcopy(mapper)
                for module in reference.modules():
                    if isinstance(module, GraphTransformerBaseBlock):
                        module.graph_attention_backend = "pyg"
                        module.set_attention_function()
                reference_out = reference(
                    (x_src, x_dst),
                    shard_info=BipartiteGraphShardInfo(src_nodes=None, dst_nodes=None, edges=None),
                    **kwargs,
                )[1]
                torch.testing.assert_close(expected, reference_out, atol=1e-4, rtol=1e-4)

    finally:
        if original is not None:
            block_module.graph_transformer_attention_fused_edges = original


@pytest.mark.distributed
@pytest.mark.parametrize(("shard_strategy", "num_chunks"), [("edges", 1), ("edges", 3), ("heads", 1)])
@pytest.mark.parametrize("attention_backend", ["pyg", "triton_fused"])
def test_sharded_attention_matches_unsharded(
    distributed_backend, distributed_world_size, attention_backend, shard_strategy, num_chunks
) -> None:
    if attention_backend == "triton_fused" and not (distributed_backend == "nccl" and is_triton_available()):
        pytest.skip("triton_fused needs CUDA (--distributed-backend nccl) and Triton")
    _run_distributed_test(
        _check_fused_edge_attention,
        backend=distributed_backend,
        world_size=distributed_world_size,
        attention_backend=attention_backend,
        num_chunks=num_chunks,
        shard_strategy=shard_strategy,
    )


def _check_backward(*, rank, world_size, device, group, attention_backend, shard_strategy) -> None:
    """With autograd on, ``triton_fused`` falls back to the regular path: outputs and gradients must agree."""
    calls = []  # launches of the fused kernel
    original = getattr(block_module, "graph_transformer_attention_fused_edges", None)  # absent without triton

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    if original is not None:
        block_module.graph_transformer_attention_fused_edges = counting
    try:
        mapper = _mapper(attention_backend, 1, device, shard_strategy)
        reference = deepcopy(mapper)
        for module in reference.modules():
            if isinstance(module, GraphTransformerBaseBlock):
                module.graph_attention_backend = "pyg"
                module.set_attention_function()

        n_src, n_dst = 5 * world_size + 3, 7 * world_size + 2
        src_sizes = get_balanced_partition_sizes(n_src, world_size)
        dst_sizes = get_balanced_partition_sizes(n_dst, world_size)
        dst_slice = slice(sum(dst_sizes[:rank]), sum(dst_sizes[: rank + 1]))

        generator = torch.Generator().manual_seed(1)
        degree = torch.randint(1, 5, (n_dst,), generator=generator)
        degree[::3] = 0
        dst_ids = torch.arange(n_dst).repeat_interleave(degree).to(device)
        src_ids = torch.randint(0, n_src, (len(dst_ids),), generator=generator).to(device)
        edge_index = torch.stack((src_ids, dst_ids))
        edge_attr = torch.randn(len(dst_ids), 3, device=device)
        values = (torch.randn(n_src, 8, device=device), torch.randn(n_dst, 6, device=device))
        weights = torch.randn(n_dst, 64, device=device)
        kwargs = dict(batch_size=1, edge_index=edge_index, edge_attr=edge_attr)
        no_shard = BipartiteGraphShardInfo(src_nodes=None, dst_nodes=None, edges=None)

        def run(model, inputs, **extra):
            return model(tuple(inputs), shard_info=extra.pop("shard_info", no_shard), **kwargs, **extra)[1]

        # Unsharded reference (pyg backend) with gradients.
        ref_inputs = [v.clone().requires_grad_() for v in values]
        ref_out = run(reference, ref_inputs)
        (ref_out * weights).sum().backward()

        # Unsharded, selected backend, with gradients: the fused path must not be used.
        inputs = [v.clone().requires_grad_() for v in values]
        out = run(mapper, inputs)
        (out * weights).sum().backward()
        assert not calls, "the fused path was used with autograd enabled"
        torch.testing.assert_close(out, ref_out, atol=1e-4, rtol=1e-4)
        for a, b in zip(inputs, ref_inputs, strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-3, rtol=1e-3)
        for (name, p), (_, q) in zip(mapper.named_parameters(), reference.named_parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-3, rtol=1e-3, msg=f"parameter gradient {name}")

        # Sharded, selected backend, with gradients: output and input gradients match the unsharded reference.
        for src_sharded in (False, True):
            sharded_inputs = [v.clone().requires_grad_() for v in values]
            local = (
                sharded_inputs[0] if not src_sharded else shard_tensor(sharded_inputs[0], 0, src_sizes, group),
                shard_tensor(sharded_inputs[1], 0, dst_sizes, group),
            )
            actual = mapper(
                local,
                shard_info=BipartiteGraphShardInfo(
                    src_nodes=src_sizes if src_sharded else None, dst_nodes=dst_sizes, edges=None
                ),
                model_comm_group=group,
                keep_x_dst_sharded=True,
                **kwargs,
            )[1]
            (actual * weights[dst_slice]).sum().backward()
            torch.testing.assert_close(actual, ref_out[dst_slice], atol=1e-4, rtol=1e-4)
            for a, b in zip(sharded_inputs, ref_inputs, strict=True):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-3, rtol=1e-3)
        assert not calls, "the fused path was used with autograd enabled"
    finally:
        if original is not None:
            block_module.graph_transformer_attention_fused_edges = original


@pytest.mark.distributed
@pytest.mark.parametrize("shard_strategy", ["edges", "heads"])
@pytest.mark.parametrize("attention_backend", ["pyg", "triton_fused"])
def test_sharded_attention_gradients_match_unsharded(
    distributed_backend, distributed_world_size, attention_backend, shard_strategy
) -> None:
    if attention_backend == "triton_fused" and not (distributed_backend == "nccl" and is_triton_available()):
        pytest.skip("triton_fused needs CUDA (--distributed-backend nccl) and Triton")
    _run_distributed_test(
        _check_backward,
        backend=distributed_backend,
        world_size=distributed_world_size,
        attention_backend=attention_backend,
        shard_strategy=shard_strategy,
    )
