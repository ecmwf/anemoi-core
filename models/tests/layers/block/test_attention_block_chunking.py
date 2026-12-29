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
    atol = 1e-5 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(chunked, single, atol=atol, rtol=atol)
