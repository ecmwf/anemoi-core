# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import importlib

import pytest
import torch
import torch.nn as nn

import anemoi.models.layers.block
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.block import MLP
from anemoi.models.layers.block import GraphTransformerMapperBlock
from anemoi.models.layers.block import GraphTransformerProcessorBlock
from anemoi.models.layers.conv import GraphTransformerConv
from anemoi.models.layers.mlp import GatedMLPLayer
from anemoi.models.layers.utils import load_layer_kernels


def _conditional_layer_kernels(condition_shape: int):
    return load_layer_kernels(
        kernel_config={
            "LayerNorm": {
                "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
                "condition_shape": condition_shape,
            }
        }
    )


@pytest.fixture
def init_proc():
    in_channels = 128
    hidden_dim = 64
    out_channels = 128
    edge_dim = 11
    bias = True
    num_heads = 8
    layer_kernels = load_layer_kernels()
    qk_norm = True
    graph_attention_backend = "pyg"
    edge_pre_mlp = False
    return (
        in_channels,
        hidden_dim,
        out_channels,
        edge_dim,
        layer_kernels,
        bias,
        num_heads,
        qk_norm,
        graph_attention_backend,
        edge_pre_mlp,
    )


@pytest.fixture
def block(init_proc):
    (
        in_channels,
        hidden_dim,
        out_channels,
        edge_dim,
        layer_kernels,
        bias,
        num_heads,
        qk_norm,
        graph_attention_backend,
        edge_pre_mlp,
    ) = init_proc
    return GraphTransformerProcessorBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        edge_dim=edge_dim,
        layer_kernels=layer_kernels,
        num_heads=num_heads,
        bias=bias,
        update_src_nodes=False,
        qk_norm=qk_norm,
        graph_attention_backend=graph_attention_backend,
        edge_pre_mlp=edge_pre_mlp,
    )


@pytest.fixture
def block_with_edge_mlp(init_proc):
    (
        in_channels,
        hidden_dim,
        out_channels,
        edge_dim,
        layer_kernels,
        bias,
        num_heads,
        qk_norm,
        graph_attention_backend,
        edge_pre_mlp,
    ) = init_proc
    return GraphTransformerProcessorBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        edge_dim=edge_dim,
        layer_kernels=layer_kernels,
        num_heads=num_heads,
        bias=bias,
        update_src_nodes=False,
        qk_norm=qk_norm,
        graph_attention_backend=graph_attention_backend,
        edge_pre_mlp=True,
    )


def test_GraphTransformerProcessorBlock_init(init_proc, block):
    (
        _in_channels,
        _hidden_dim,
        out_channels,
        _edge_dim,
        _layer_kernels,
        _bias,
        num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_proc
    assert isinstance(block, GraphTransformerProcessorBlock), (
        "block is not an instance of GraphTransformerProcessorBlock"
    )
    assert block.out_channels_conv == out_channels // num_heads, (
        f"block.out_channels_conv ({block.out_channels_conv}) != out_channels // num_heads ({out_channels // num_heads})"
    )
    assert block.num_heads == num_heads, f"block.num_heads ({block.num_heads}) != num_heads ({num_heads})"
    assert isinstance(block.lin_key, torch.nn.Linear), "block.lin_key is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_query, torch.nn.Linear), "block.lin_query is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_value, torch.nn.Linear), "block.lin_value is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_self, torch.nn.Linear), "block.lin_self is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_edge, torch.nn.Linear), "block.lin_edge is not an instance of torch.nn.Linear"
    assert isinstance(block.conv, GraphTransformerConv), "block.conv is not an instance of GraphTransformerConv"
    assert isinstance(block.projection, torch.nn.Linear), "block.projection is not an instance of torch.nn.Linear"
    assert isinstance(block.node_dst_mlp, MLP), "block.node_dst_mlp is not an instance of MLP"
    assert block.q_norm.bias is None
    assert block.k_norm.bias is None
    assert isinstance(block.edge_pre_mlp, torch.nn.Identity), (
        "block.edge_pre_mlp is not an instance of torch.nn.Identity"
    )


def test_GraphTransformerProcessorBlock_init_edge_mlp(init_proc, block_with_edge_mlp):
    (
        _in_channels,
        _hidden_dim,
        out_channels,
        _edge_dim,
        _layer_kernels,
        _bias,
        num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_proc
    assert isinstance(block_with_edge_mlp, GraphTransformerProcessorBlock), (
        "block is not an instance of GraphTransformerProcessorBlock"
    )
    assert block_with_edge_mlp.out_channels_conv == out_channels // num_heads, (
        f"block.out_channels_conv ({block_with_edge_mlp.out_channels_conv}) != out_channels // num_heads ({out_channels // num_heads})"
    )
    assert block_with_edge_mlp.num_heads == num_heads, (
        f"block.num_heads ({block_with_edge_mlp.num_heads}) != num_heads ({num_heads})"
    )
    assert isinstance(block_with_edge_mlp.lin_key, torch.nn.Linear), (
        "block.lin_key is not an instance of torch.nn.Linear"
    )
    assert isinstance(block_with_edge_mlp.lin_query, torch.nn.Linear), (
        "block.lin_query is not an instance of torch.nn.Linear"
    )
    assert isinstance(block_with_edge_mlp.lin_value, torch.nn.Linear), (
        "block.lin_value is not an instance of torch.nn.Linear"
    )
    assert isinstance(block_with_edge_mlp.lin_self, torch.nn.Linear), (
        "block.lin_self is not an instance of torch.nn.Linear"
    )
    assert isinstance(block_with_edge_mlp.lin_edge, torch.nn.Linear), (
        "block.lin_edge is not an instance of torch.nn.Linear"
    )
    assert isinstance(block_with_edge_mlp.conv, GraphTransformerConv), (
        "block.conv is not an instance of GraphTransformerConv"
    )
    assert isinstance(block_with_edge_mlp.projection, torch.nn.Linear), (
        "block.projection is not an instance of torch.nn.Linear"
    )
    assert isinstance(block_with_edge_mlp.node_dst_mlp, MLP), "block.node_dst_mlp is not an instance of MLP"
    assert block_with_edge_mlp.q_norm.bias is None
    assert block_with_edge_mlp.k_norm.bias is None
    assert isinstance(block_with_edge_mlp.edge_pre_mlp, torch.nn.Sequential), (
        "block_with_edge_mlp.edge_pre_mlp is not an instance of torch.nn.Sequential"
    )
    assert isinstance(block_with_edge_mlp.edge_pre_mlp[0], torch.nn.Linear), (
        "block.edge_pre_mlp[0] is not an instance of torch.nn.Linear"
    )
    assert block_with_edge_mlp.edge_pre_mlp[0].weight.shape == torch.Size([_edge_dim, _edge_dim])
    assert isinstance(block_with_edge_mlp.edge_pre_mlp[1], _layer_kernels.Activation.func), (
        "block.edge_pre_mlp[1] is not an instance of layer_kernels.Activation"
    )


def test_edge_pre_mlp_remains_plain_when_node_mlp_is_gated():
    layer_kernels = load_layer_kernels({"Activation": {"_target_": "torch.nn.GELU"}})
    block = GraphTransformerProcessorBlock(
        in_channels=8,
        hidden_dim=16,
        out_channels=8,
        edge_dim=4,
        layer_kernels=layer_kernels,
        num_heads=2,
        bias=True,
        update_src_nodes=False,
        qk_norm=False,
        graph_attention_backend="pyg",
        edge_pre_mlp=True,
        mlp_implementation="swiglu",
    )

    # Node MLP follows selected implementation.
    assert isinstance(block.node_dst_mlp.mlp[0], GatedMLPLayer)
    # Edge pre-processing MLP is explicitly forced to standard MLP implementation.
    assert isinstance(block.edge_pre_mlp[0], nn.Linear)


def test_GraphTransformerProcessorBlock_custom_attn_channels(init_proc):
    (
        in_channels,
        hidden_dim,
        out_channels,
        edge_dim,
        layer_kernels,
        bias,
        num_heads,
        qk_norm,
        graph_attention_backend,
        _edge_pre_mlp,
    ) = init_proc
    attn_channels = 96

    block = GraphTransformerProcessorBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        attn_channels=attn_channels,
        edge_dim=edge_dim,
        layer_kernels=layer_kernels,
        num_heads=num_heads,
        bias=bias,
        update_src_nodes=False,
        qk_norm=qk_norm,
        graph_attention_backend=graph_attention_backend,
        edge_pre_mlp=False,
    )

    assert block.attn_channels == attn_channels
    assert block.out_channels_conv == attn_channels // num_heads
    assert block.projection.in_features == attn_channels
    assert block.projection.out_features == out_channels


def test_GraphTransformerProcessorBlock_accepts_conditioning():
    condition_shape = 6
    num_nodes = 4
    num_edges = 6
    in_channels = 8
    hidden_dim = 16
    out_channels = 8
    edge_dim = 3

    block = GraphTransformerProcessorBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        num_heads=2,
        edge_dim=edge_dim,
        qk_norm=False,
        update_src_nodes=False,
        layer_kernels=_conditional_layer_kernels(condition_shape),
        graph_attention_backend="pyg",
    )

    x = torch.randn(num_nodes, in_channels)
    cond = torch.randn(num_nodes, condition_shape)
    edge_index = torch.tensor([[0, 1, 2, 3, 0, 2], [1, 2, 3, 0, 2, 1]])
    edge_attr = torch.randn(num_edges, edge_dim)

    shard_info = GraphShardInfo(nodes=[num_nodes], edges=[num_edges])
    x_out, edge_attr_out = block(
        x=x,
        edge_attr=edge_attr,
        edge_index=edge_index,
        shard_info=shard_info,
        batch_size=1,
        size=num_nodes,
        cond=cond,
    )

    assert x_out.shape == x.shape
    assert edge_attr_out.shape == edge_attr.shape


def test_GraphTransformerMapperBlock_accepts_conditioning_on_default_path():
    condition_shape = 6
    in_channels = 8
    hidden_dim = 16
    out_channels = 8
    edge_dim = 3
    num_heads = 2

    block = GraphTransformerMapperBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        num_heads=num_heads,
        edge_dim=edge_dim,
        qk_norm=False,
        update_src_nodes=False,
        layer_kernels=_conditional_layer_kernels(condition_shape),
        graph_attention_backend="pyg",
        shard_strategy="edges",
    )

    num_src_nodes = 3
    num_dst_nodes = 5
    edge_index = torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 4, 0]])
    edge_attr = torch.randn(edge_index.shape[1], edge_dim)
    x = (
        torch.randn(num_src_nodes, in_channels),
        torch.randn(num_dst_nodes, in_channels),
    )
    cond = (
        torch.randn(num_src_nodes, condition_shape),
        torch.randn(num_dst_nodes, condition_shape),
    )

    shard_info = BipartiteGraphShardInfo(
        src_nodes=[num_src_nodes], dst_nodes=[num_dst_nodes], edges=[edge_index.shape[1]]
    )
    (x_src_out, x_dst_out), edge_attr_out = block(
        x=x,
        edge_attr=edge_attr,
        edge_index=edge_index,
        shard_info=shard_info,
        batch_size=1,
        size=(num_src_nodes, num_dst_nodes),
        cond=cond,
    )

    assert x_src_out.shape == x[0].shape
    assert x_dst_out.shape == x[1].shape
    assert edge_attr_out.shape == edge_attr.shape


def test_GraphTransformerMapperBlock_accepts_conditioning_with_heads_sharding():
    condition_shape = 6
    in_channels = 8
    hidden_dim = 16
    out_channels = 8
    edge_dim = 3
    num_heads = 2

    block = GraphTransformerMapperBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        num_heads=num_heads,
        edge_dim=edge_dim,
        qk_norm=False,
        update_src_nodes=False,
        layer_kernels=_conditional_layer_kernels(condition_shape),
        graph_attention_backend="pyg",
        shard_strategy="heads",
    )

    num_src_nodes = 3
    num_dst_nodes = 5
    edge_index = torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 4, 0]])
    edge_attr = torch.randn(edge_index.shape[1], edge_dim)
    x = (
        torch.randn(num_src_nodes, in_channels),
        torch.randn(num_dst_nodes, in_channels),
    )
    cond = (
        torch.randn(num_src_nodes, condition_shape),
        torch.randn(num_dst_nodes, condition_shape),
    )

    shard_info = BipartiteGraphShardInfo(
        src_nodes=[num_src_nodes], dst_nodes=[num_dst_nodes], edges=[edge_index.shape[1]]
    )
    (x_src_out, x_dst_out), edge_attr_out = block(
        x=x,
        edge_attr=edge_attr,
        edge_index=edge_index,
        shard_info=shard_info,
        batch_size=1,
        size=(num_src_nodes, num_dst_nodes),
        cond=cond,
    )

    assert x_src_out.shape == x[0].shape
    assert x_dst_out.shape == x[1].shape
    assert edge_attr_out.shape == edge_attr.shape


def test_GraphTransformerMapperBlock_src_updates_use_src_conditioning():
    condition_shape = 6
    in_channels = 8
    hidden_dim = 16
    out_channels = 8
    edge_dim = 3
    num_heads = 2

    block = GraphTransformerMapperBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        num_heads=num_heads,
        edge_dim=edge_dim,
        qk_norm=False,
        update_src_nodes=True,
        layer_kernels=_conditional_layer_kernels(condition_shape),
        graph_attention_backend="pyg",
        shard_strategy="edges",
    )

    num_src_nodes = 3
    num_dst_nodes = 5
    edge_index = torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 4, 0]])
    edge_attr = torch.randn(edge_index.shape[1], edge_dim)
    x = (
        torch.randn(num_src_nodes, in_channels),
        torch.randn(num_dst_nodes, in_channels),
    )
    cond = (
        torch.randn(num_src_nodes, condition_shape),
        torch.randn(num_dst_nodes, condition_shape),
    )

    shard_info = BipartiteGraphShardInfo(
        src_nodes=[num_src_nodes], dst_nodes=[num_dst_nodes], edges=[edge_index.shape[1]]
    )
    (x_src_out, x_dst_out), edge_attr_out = block(
        x=x,
        edge_attr=edge_attr,
        edge_index=edge_index,
        shard_info=shard_info,
        batch_size=1,
        size=(num_src_nodes, num_dst_nodes),
        cond=cond,
    )

    assert x_src_out.shape == x[0].shape
    assert x_dst_out.shape == x[1].shape
    assert edge_attr_out.shape == edge_attr.shape


def test_GraphTransformerProcessorBlock_shard_qkve_heads(init_proc, block):
    (
        in_channels,
        _hidden_dim,
        _out_channels,
        _edge_dim,
        _layer_kernels,
        _bias,
        num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_proc
    query = torch.randn(in_channels, num_heads * block.out_channels_conv)
    key = torch.randn(in_channels, num_heads * block.out_channels_conv)
    value = torch.randn(in_channels, num_heads * block.out_channels_conv)
    edges = torch.randn(in_channels, num_heads * block.out_channels_conv)
    shard_info = BipartiteGraphShardInfo(src_nodes=[10], dst_nodes=[10], edges=[10])
    batch_size = 1
    query, key, value, edges, head_shard_sizes = block.shard_qkve_heads(
        query, key, value, edges, shard_info, batch_size
    )
    assert query.shape == (in_channels, num_heads, block.out_channels_conv)
    assert key.shape == (in_channels, num_heads, block.out_channels_conv)
    assert value.shape == (in_channels, num_heads, block.out_channels_conv)
    assert edges.shape == (in_channels, num_heads, block.out_channels_conv)
    assert head_shard_sizes == [num_heads]


def test_GraphTransformerProcessorBlock_shard_output_seq(init_proc, block):
    (
        in_channels,
        _hidden_dim,
        _out_channels,
        _edge_dim,
        _layer_kernels,
        _bias,
        num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_proc
    out = torch.randn(in_channels, num_heads, block.out_channels_conv)
    shard_info = BipartiteGraphShardInfo(src_nodes=[10], dst_nodes=[10], edges=[10])
    head_shard_sizes = [num_heads]
    batch_size = 1
    out = block.shard_output_seq(out, shard_info, head_shard_sizes, batch_size)
    assert out.shape == (in_channels, num_heads * block.out_channels_conv)


@pytest.mark.gpu
def test_GraphTransformerProcessorBlock_forward_backward(init_proc, block):
    (
        in_channels,
        _hidden_dim,
        out_channels,
        edge_dim,
        _layer_kernels,
        _bias,
        _num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_proc

    # Generate random input tensor
    x = torch.randn((10, in_channels))
    edge_attr = torch.randn((10, edge_dim))
    edge_index = torch.randint(1, 10, (2, 10))
    shard_info = GraphShardInfo(nodes=[10], edges=[10])
    batch_size = 1
    size = 10

    # Forward pass
    output, _ = block(x, edge_attr, edge_index, shard_info, batch_size, size)

    # Check output shape
    assert output.shape == (10, out_channels)

    # Generate dummy target and loss function
    target = torch.randn((10, out_channels))
    loss_fn = nn.MSELoss()

    # Compute loss
    loss = loss_fn(output, target)

    # Backward pass
    loss.backward()

    # Check gradients
    for param in block.parameters():
        assert param.grad is not None, f"param.grad is None for {param}"
        assert param.grad.shape == param.shape, (
            f"param.grad.shape ({param.grad.shape}) != param.shape ({param.shape}) for {param}"
        )


@pytest.fixture
def test_GraphTransformerProcessorBlock_chunking(init_proc, block, monkeypatch):
    (
        in_channels,
        _hidden_dim,
        _out_channels,
        edge_dim,
        _bias,
        _activation,
        _num_heads,
        _num_chunks,
        _backend,
        _edge_pre_mlp,
    ) = init_proc
    # Initialize GraphTransformerProcessorBlock
    block = block

    # Generate random input tensor
    x = torch.randn((10, in_channels))
    edge_attr = torch.randn((10, edge_dim))
    edge_index = torch.randint(1, 10, (2, 10))
    shapes = (10, 10, 10)
    batch_size = 1
    size = 10
    num_chunks = torch.randint(2, 10, (1,)).item()

    # manually set to non-training mode
    block.eval()

    # result with chunks
    monkeypatch.setenv("ANEMOI_INFERENCE_NUM_CHUNKS", str(num_chunks))
    importlib.reload(anemoi.models.layers.block)
    out_chunked, _ = block(x, edge_attr, edge_index, shapes, batch_size, size)
    # result without chunks, reload block for new env variable
    monkeypatch.setenv("ANEMOI_INFERENCE_NUM_CHUNKS", "1")
    importlib.reload(anemoi.models.layers.block)
    out, _ = block(x, edge_attr, edge_index, shapes, batch_size, size)

    assert out.shape == out_chunked.shape, f"out.shape ({out.shape}) != out_chunked.shape ({out_chunked.shape})"
    assert torch.allclose(out, out_chunked, atol=1e-4), "out != out_chunked"


@pytest.fixture
def init_mapper():
    in_channels = 128
    hidden_dim = 64
    out_channels = 128
    edge_dim = 11
    bias = True
    num_heads = 8
    layer_kernels = load_layer_kernels()
    qk_norm = True
    graph_attention_backend = "pyg"
    edge_pre_mlp = False
    return (
        in_channels,
        hidden_dim,
        out_channels,
        edge_dim,
        layer_kernels,
        bias,
        num_heads,
        qk_norm,
        graph_attention_backend,
        edge_pre_mlp,
    )


@pytest.fixture
def mapper_block(init_mapper):
    (
        in_channels,
        hidden_dim,
        out_channels,
        edge_dim,
        layer_kernels,
        bias,
        num_heads,
        qk_norm,
        graph_attention_backend,
        edge_pre_mlp,
    ) = init_mapper
    return GraphTransformerMapperBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        edge_dim=edge_dim,
        layer_kernels=layer_kernels,
        num_heads=num_heads,
        bias=bias,
        update_src_nodes=False,
        qk_norm=qk_norm,
        graph_attention_backend=graph_attention_backend,
        edge_pre_mlp=edge_pre_mlp,
    )


def test_GraphTransformerMapperBlock_init(init_mapper, mapper_block):
    (
        _in_channels,
        _hidden_dim,
        out_channels,
        _edge_dim,
        _layer_kernels,
        _bias,
        num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_mapper
    block = mapper_block
    assert isinstance(block, GraphTransformerMapperBlock), "block is not an instance of GraphTransformerMapperBlock"
    assert block.out_channels_conv == out_channels // num_heads, (
        f"block.out_channels_conv ({block.out_channels_conv}) != out_channels // num_heads ({out_channels // num_heads})"
    )
    assert block.num_heads == num_heads, f"block.num_heads ({block.num_heads}) != num_heads ({num_heads})"
    assert isinstance(block.lin_key, torch.nn.Linear), "block.lin_key is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_query, torch.nn.Linear), "block.lin_query is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_value, torch.nn.Linear), "block.lin_value is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_self, torch.nn.Linear), "block.lin_self is not an instance of torch.nn.Linear"
    assert isinstance(block.lin_edge, torch.nn.Linear), "block.lin_edge is not an instance of torch.nn.Linear"
    assert isinstance(block.conv, GraphTransformerConv), "block.conv is not an instance of GraphTransformerConv"
    assert isinstance(block.projection, torch.nn.Linear), "block.projection is not an instance of torch.nn.Linear"
    assert isinstance(block.edge_pre_mlp, torch.nn.Identity), (
        "block.edge_pre_mlp is not an instance of torch.nn.Identity"
    )


def test_GraphTransformerMapperBlock_custom_attn_channels(init_mapper):
    (
        in_channels,
        hidden_dim,
        out_channels,
        edge_dim,
        layer_kernels,
        bias,
        num_heads,
        qk_norm,
        graph_attention_backend,
        _edge_pre_mlp,
    ) = init_mapper
    attn_channels = 96

    block = GraphTransformerMapperBlock(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        out_channels=out_channels,
        attn_channels=attn_channels,
        edge_dim=edge_dim,
        layer_kernels=layer_kernels,
        num_heads=num_heads,
        bias=bias,
        update_src_nodes=False,
        qk_norm=qk_norm,
        graph_attention_backend=graph_attention_backend,
        edge_pre_mlp=False,
    )

    assert block.attn_channels == attn_channels
    assert block.out_channels_conv == attn_channels // num_heads
    assert block.projection.in_features == attn_channels
    assert block.projection.out_features == out_channels


def test_GraphTransformerMapperBlock_shard_qkve_heads(init_mapper, mapper_block):
    (
        in_channels,
        _hidden_dim,
        _out_channels,
        _edge_dim,
        _layer_kernels,
        _bias,
        num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_mapper
    block = mapper_block
    query = torch.randn(in_channels, num_heads * block.out_channels_conv)
    key = torch.randn(in_channels, num_heads * block.out_channels_conv)
    value = torch.randn(in_channels, num_heads * block.out_channels_conv)
    edges = torch.randn(in_channels, num_heads * block.out_channels_conv)
    shard_info = BipartiteGraphShardInfo(src_nodes=[10], dst_nodes=[10], edges=[10])
    batch_size = 1
    query, key, value, edges, head_shard_sizes = block.shard_qkve_heads(
        query, key, value, edges, shard_info, batch_size
    )
    assert query.shape == (in_channels, num_heads, block.out_channels_conv)
    assert key.shape == (in_channels, num_heads, block.out_channels_conv)
    assert value.shape == (in_channels, num_heads, block.out_channels_conv)
    assert edges.shape == (in_channels, num_heads, block.out_channels_conv)


def test_GraphTransformerMapperBlock_shard_output_seq(init_mapper, mapper_block):
    (
        in_channels,
        _hidden_dim,
        _out_channels,
        _edge_dim,
        _layer_kernels,
        _bias,
        num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_mapper
    block = mapper_block
    out = torch.randn(in_channels, num_heads, block.out_channels_conv)
    shard_info = BipartiteGraphShardInfo(src_nodes=[10], dst_nodes=[10], edges=[10])
    head_shard_sizes = [num_heads]
    batch_size = 1
    out = block.shard_output_seq(out, shard_info, head_shard_sizes, batch_size)
    assert out.shape == (in_channels, num_heads * block.out_channels_conv)


def test_GraphTransformerMapperBlock_forward_backward(init_mapper, mapper_block):
    (
        in_channels,
        _hidden_dim,
        out_channels,
        edge_dim,
        _layer_kernels,
        _bias,
        _num_heads,
        _qk_norm,
        _backend,
        _edge_pre_mlp,
    ) = init_mapper
    # Initialize GraphTransformerMapperBlock
    block = mapper_block

    # Generate random input tensor
    x = (torch.randn((10, in_channels)), torch.randn((10, in_channels)))
    edge_attr = torch.randn((10, edge_dim))
    edge_index = torch.randint(1, 10, (2, 10))
    shard_info = BipartiteGraphShardInfo(src_nodes=[10], dst_nodes=[10], edges=[10])
    batch_size = 1
    size = (10, 10)

    # Forward pass
    output, _ = block(x, edge_attr, edge_index, shard_info, batch_size, size)

    # Check output shape
    assert output[0].shape == (10, out_channels)
    assert output[1].shape == (10, out_channels)

    # Generate dummy target and loss function
    target = torch.randn((10, out_channels))
    loss_fn = nn.MSELoss()

    # Compute loss
    loss_dst = loss_fn(output[1], target)

    # Backward pass
    loss_dst.backward()

    # Check gradients
    for param in block.parameters():
        assert param.grad is not None, f"param.grad is None for {param}"
        assert param.grad.shape == param.shape, (
            f"param.grad.shape ({param.grad.shape}) != param.shape ({param.shape}) for {param}"
        )


def _dst_sorted_edges(n_src: int, n_dst: int, num_edges: int, generator: torch.Generator) -> torch.Tensor:
    """Random edges sorted by destination; the last three destination nodes have none."""
    edge_index = torch.stack(
        (
            torch.randint(0, n_src, (num_edges,), generator=generator),
            torch.randint(0, n_dst - 3, (num_edges,), generator=generator),
        )
    )
    edge_index = torch.unique(edge_index, dim=1)  # no repeated edges
    return edge_index[:, torch.argsort(edge_index[1], stable=True)]


def _graph_transformer_block(kind: str, backend: str, shard_strategy: str, edge_pre_mlp: bool, edge_dim: int):
    block_class = GraphTransformerProcessorBlock if kind == "processor" else GraphTransformerMapperBlock
    return block_class(
        in_channels=64,
        hidden_dim=96,
        out_channels=64,
        edge_dim=edge_dim,
        layer_kernels=load_layer_kernels(),
        num_heads=4,
        qk_norm=True,
        graph_attention_backend=backend,
        edge_pre_mlp=edge_pre_mlp,
        shard_strategy=shard_strategy,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("num_chunks", [1, 3], ids=["whole", "inference_chunks"])
@pytest.mark.parametrize("edge_pre_mlp", [False, True], ids=["linear_edges", "edge_pre_mlp"])
@pytest.mark.parametrize("shard_strategy", ["edges", "heads"])
@pytest.mark.parametrize("kind", ["processor", "mapper"])
def test_graph_transformer_block_folded_edges_matches_triton(
    kind, shard_strategy, edge_pre_mlp, num_chunks, monkeypatch
):
    """The folded-edge backend gives the outputs and gradients of the plain Triton backend for the same weights."""
    from anemoi.models.triton.utils import is_triton_available

    if not torch.cuda.is_available() or not is_triton_available():
        pytest.skip("needs CUDA and Triton")
    if num_chunks > 1 and kind == "mapper":
        pytest.skip("only the processor chunks its edges at inference")

    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(0)
    edge_dim = 11
    n_src, n_dst = (50, 50) if kind == "processor" else (70, 40)
    edge_index = _dst_sorted_edges(n_src, n_dst, 400, generator).to(device)
    num_edges = edge_index.shape[1]

    torch.manual_seed(0)
    plain = _graph_transformer_block(kind, "triton", shard_strategy, edge_pre_mlp, edge_dim).to(device)
    folded = _graph_transformer_block(kind, "triton_folded_edges", shard_strategy, edge_pre_mlp, edge_dim).to(device)
    folded.load_state_dict(plain.state_dict())
    monkeypatch.setattr(anemoi.models.layers.block, "NUM_CHUNKS_INFERENCE_PROCESSOR", num_chunks)
    if num_chunks > 1:
        plain.eval()
        folded.eval()

    x_src = torch.randn(n_src, 64, generator=generator).to(device)
    x_dst = torch.randn(n_dst, 64, generator=generator).to(device)
    edge_attr = torch.randn(num_edges, edge_dim, generator=generator).to(device)
    target = torch.randn(n_dst, 64, generator=generator).to(device)

    results = []
    for block in (plain, folded):
        inputs = [t.clone().requires_grad_() for t in (x_src, x_dst, edge_attr)]
        if kind == "processor":
            shard_info = GraphShardInfo(nodes=None, edges=None)
            out, _ = block(inputs[1], inputs[2], edge_index, shard_info, batch_size=1, size=n_dst)
            inputs = inputs[1:]
        else:
            shard_info = BipartiteGraphShardInfo(src_nodes=None, dst_nodes=None, edges=None)
            (_, out), _ = block(
                (inputs[0], inputs[1]), inputs[2], edge_index, shard_info, batch_size=1, size=(n_src, n_dst)
            )
        (out * target).sum().backward()
        grads = [t.grad for t in inputs] + [p.grad for p in block.parameters()]
        results.append((out.detach(), grads))

    (plain_out, plain_grads), (folded_out, folded_grads) = results
    torch.testing.assert_close(folded_out, plain_out, atol=2e-5, rtol=2e-5)
    names = ["x_dst", "edge_attr"] if kind == "processor" else ["x_src", "x_dst", "edge_attr"]
    names += [name for name, _ in plain.named_parameters()]
    for name, folded_grad, plain_grad in zip(names, folded_grads, plain_grads, strict=True):
        torch.testing.assert_close(folded_grad, plain_grad, atol=1e-4, rtol=1e-4, msg=lambda m, n=name: f"{n}: {m}")
