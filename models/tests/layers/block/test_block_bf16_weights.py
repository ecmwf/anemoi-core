# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Layers run with bf16 weights, without autocast and without hooks, when the stream they receive is float32."""

import pytest
import torch

from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, GraphShardInfo
from anemoi.models.layers.block import MLP, GraphTransformerMapperBlock, GraphTransformerProcessorBlock
from anemoi.models.layers.normalization import ConditionalLayerNorm
from anemoi.models.layers.utils import load_layer_kernels

CHANNELS, EDGE_DIM, HEADS = 16, 3, 2


def _relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _bf16_copy(module: torch.nn.Module) -> torch.nn.Module:
    """The same weights, converted once to bf16 (what the inference option does), with no hooks."""
    import copy

    copy_ = copy.deepcopy(module).to(torch.bfloat16)
    assert not any(m._forward_pre_hooks for m in copy_.modules())
    return copy_


def test_mlp_accepts_a_float32_stream() -> None:
    torch.manual_seed(0)
    mlp = MLP(CHANNELS, 32, CHANNELS, layer_kernels=load_layer_kernels()).eval()
    x = torch.randn(7, CHANNELS)
    with torch.no_grad():
        reference = mlp(x)
        out = _bf16_copy(mlp)(x)
    assert _relative_l2(out, reference) < 5e-2


@pytest.mark.parametrize("qk_norm", [False, True])
def test_processor_block_accepts_a_float32_stream(qk_norm) -> None:
    torch.manual_seed(0)
    block = GraphTransformerProcessorBlock(
        in_channels=CHANNELS,
        hidden_dim=32,
        out_channels=CHANNELS,
        num_heads=HEADS,
        edge_dim=EDGE_DIM,
        qk_norm=qk_norm,
        layer_kernels=load_layer_kernels(),
        graph_attention_backend="pyg",
    ).eval()
    num_nodes = 9
    dst = torch.arange(num_nodes).repeat_interleave(3)
    edge_index = torch.stack((torch.randint(0, num_nodes, (dst.numel(),)), dst))
    x, edge_attr = torch.randn(num_nodes, CHANNELS), torch.randn(dst.numel(), EDGE_DIM)
    shard_info = GraphShardInfo(nodes=[num_nodes], edges=[dst.numel()])
    with torch.no_grad():
        reference, _ = block(x, edge_attr, edge_index, shard_info, 1, num_nodes)
        out, _ = _bf16_copy(block)(x, edge_attr, edge_index, shard_info, 1, num_nodes)
    assert _relative_l2(out, reference) < 5e-2


@pytest.mark.parametrize("update_src_nodes", [False, True])
def test_mapper_block_accepts_a_float32_stream(update_src_nodes) -> None:
    torch.manual_seed(0)
    block = GraphTransformerMapperBlock(
        in_channels=CHANNELS,
        hidden_dim=32,
        out_channels=CHANNELS,
        num_heads=HEADS,
        edge_dim=EDGE_DIM,
        qk_norm=False,
        update_src_nodes=update_src_nodes,
        layer_kernels=load_layer_kernels(),
        graph_attention_backend="pyg",
        shard_strategy="edges",
    ).eval()
    n_src, n_dst = 5, 8
    dst = torch.arange(n_dst).repeat_interleave(2)
    edge_index = torch.stack((torch.randint(0, n_src, (dst.numel(),)), dst))
    x = (torch.randn(n_src, CHANNELS), torch.randn(n_dst, CHANNELS))
    edge_attr = torch.randn(dst.numel(), EDGE_DIM)
    shard_info = BipartiteGraphShardInfo(src_nodes=[n_src], dst_nodes=[n_dst], edges=[dst.numel()])
    with torch.no_grad():
        reference, _ = block(x, edge_attr, edge_index, shard_info, 1, (n_src, n_dst))
        out, _ = _bf16_copy(block)(x, edge_attr, edge_index, shard_info, 1, (n_src, n_dst))
    assert _relative_l2(out[1], reference[1]) < 5e-2


def test_conditional_layer_norm_accepts_a_float32_condition() -> None:
    torch.manual_seed(0)
    norm = ConditionalLayerNorm(CHANNELS, condition_shape=6, zero_init=False).eval()
    x, cond = torch.randn(7, CHANNELS), torch.randn(7, 6)
    with torch.no_grad():
        reference = norm(x, cond)
        out = _bf16_copy(norm)(x, cond)
    assert _relative_l2(out, reference) < 5e-2
