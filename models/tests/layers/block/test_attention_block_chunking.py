# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import pytest
import torch

import anemoi.models.layers.block as block_module
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.block import GraphTransformerProcessorBlock
from anemoi.models.layers.utils import load_layer_kernels


def _block(dtype: torch.dtype) -> GraphTransformerProcessorBlock:
    return GraphTransformerProcessorBlock(
        in_channels=32,
        hidden_dim=16,
        out_channels=32,
        edge_dim=3,
        layer_kernels=load_layer_kernels(),
        num_heads=4,
        bias=True,
        update_src_nodes=False,
        qk_norm=False,
        graph_attention_backend="pyg",
        edge_pre_mlp=False,
    ).to(dtype)


def _inputs(block: GraphTransformerProcessorBlock, dtype: torch.dtype, num_nodes: int = 40, num_edges: int = 200):
    generator = torch.Generator().manual_seed(0)
    dst = torch.sort(torch.randint(0, num_nodes, (num_edges,), generator=generator))[0]
    src = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    edge_index = torch.stack([src, dst])
    shape = (num_nodes, block.num_heads, block.out_channels_conv)
    query, key, value = (torch.randn(shape, generator=generator).to(dtype) for _ in range(3))
    edges = torch.randn((num_edges, block.num_heads, block.out_channels_conv), generator=generator).to(dtype)
    return query, key, value, edges, edge_index


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_chunks", [2, 3])
def test_chunked_attention_accumulates_in_the_query_dtype(dtype, num_chunks):
    """The chunk accumulator follows the dtype of the network: a float32 accumulator broke bf16 weights without autocast."""
    block = _block(dtype)
    query, key, value, edges, edge_index = _inputs(block, dtype)
    size = query.shape[0]

    chunked = block.attention_block(query, key, value, edges, edge_index, size, num_chunks)
    assert chunked.dtype == dtype

    single = block.attention_block(query, key, value, edges, edge_index, size, 1)
    # The chunks hold disjoint destination nodes, so chunking must not change the result.
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(chunked, single, atol=atol, rtol=atol)


def _forward(block, x, edge_attr, edge_index, num_chunks, monkeypatch):
    """Forward pass in inference mode; the processor block reads its number of chunks from the environment."""
    monkeypatch.setattr(block_module, "NUM_CHUNKS_INFERENCE_PROCESSOR", num_chunks)
    num_nodes, num_edges = x.shape[0], edge_attr.shape[0]
    with torch.no_grad():
        out, _ = block.eval()(
            x, edge_attr, edge_index, GraphShardInfo(nodes=[num_nodes], edges=[num_edges]), 1, num_nodes
        )
    return out


@pytest.mark.parametrize("num_nodes", [40, 5])  # 5 nodes with 8 chunks: some chunks have no destination node
@pytest.mark.parametrize("num_chunks", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_block_forward_with_chunks_matches_a_single_chunk(dtype, num_chunks, num_nodes, monkeypatch):
    """A block with bf16 weights fails at the first projection if the chunk accumulator is float32."""
    block = _block(dtype)
    _, _, _, _, edge_index = _inputs(block, dtype, num_nodes=num_nodes, num_edges=5 * num_nodes)
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(num_nodes, 32, generator=generator).to(dtype)
    edge_attr = torch.randn(edge_index.shape[1], 3, generator=generator).to(dtype)

    chunked = _forward(block, x, edge_attr, edge_index, num_chunks, monkeypatch)
    single = _forward(block, x, edge_attr, edge_index, 1, monkeypatch)

    assert chunked.dtype == single.dtype == dtype
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(chunked, single, atol=atol, rtol=atol)


def test_block_forward_with_chunks_under_autocast_is_unchanged(monkeypatch):
    block = _block(torch.float32)
    _, _, _, _, edge_index = _inputs(block, torch.float32)
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(40, 32, generator=generator)
    edge_attr = torch.randn(edge_index.shape[1], 3, generator=generator)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        chunked = _forward(block, x, edge_attr, edge_index, 3, monkeypatch)
        single = _forward(block, x, edge_attr, edge_index, 1, monkeypatch)

    torch.testing.assert_close(chunked, single, atol=1e-2, rtol=1e-2)
