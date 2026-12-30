# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The inference backend environment variables must work when they name the backend that is already configured."""

import pytest
import torch

import anemoi.models.layers.block as block_module
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.block import GraphTransformerProcessorBlock
from anemoi.models.layers.conv import GraphTransformerConv
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.triton.utils import is_triton_available


def _make_block(backend: str) -> GraphTransformerProcessorBlock:
    return GraphTransformerProcessorBlock(
        in_channels=16,
        hidden_dim=8,
        out_channels=16,
        num_heads=2,
        edge_dim=3,
        layer_kernels=load_layer_kernels(),
        graph_attention_backend=backend,
    )


def test_env_backend_equal_to_configured_backend_still_sets_conv(monkeypatch):
    monkeypatch.setattr(block_module, "ATTENTION_BACKEND", "pyg")
    block = _make_block("pyg")

    assert block.graph_attention_backend == "pyg"
    assert isinstance(block.conv, GraphTransformerConv)


def test_env_backend_overrides_configured_backend(monkeypatch):
    monkeypatch.setattr(block_module, "ATTENTION_BACKEND", "pyg")
    block = _make_block("triton")

    assert block.graph_attention_backend == "pyg"
    assert isinstance(block.conv, GraphTransformerConv)


def test_runtime_reapplication_keeps_conv(monkeypatch):
    """``apply_gt`` calls ``set_attention_function`` once more at the first forward pass."""
    monkeypatch.setattr(block_module, "ATTENTION_BACKEND", "pyg")
    block = _make_block("pyg")

    block.set_attention_function()

    assert isinstance(block.conv, GraphTransformerConv)
    assert block.graph_attention_backend == "pyg"


def test_forward_pass_works_with_env_backend_equal_to_configured_backend(monkeypatch):
    monkeypatch.setattr(block_module, "ATTENTION_BACKEND", "pyg")
    block = _make_block("pyg").eval()
    num_nodes, num_edges = 6, 12
    generator = torch.Generator().manual_seed(0)
    dst = torch.arange(num_nodes).repeat_interleave(num_edges // num_nodes)
    src = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    x = torch.randn(num_nodes, 16, generator=generator)

    with torch.no_grad():
        out, _ = block(
            x,
            torch.randn(num_edges, 3, generator=generator),
            torch.stack((src, dst)),
            GraphShardInfo(nodes=[num_nodes], edges=[num_edges]),
            1,
            num_nodes,
        )

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_triton_available()),
    reason="the triton backend needs a GPU and triton",
)
@pytest.mark.parametrize("configured", ["triton", "pyg"])
def test_triton_env_backend_equal_to_configured_backend_runs_on_gpu(monkeypatch, configured):
    """The triton backend is selected by the variable or the configuration, and gives the same result as pyg."""
    num_nodes, degree, channels, edge_dim = 50, 6, 16, 3
    generator = torch.Generator().manual_seed(0)
    dst = torch.arange(num_nodes).repeat_interleave(degree)  # destination-sorted, as the triton kernel needs
    src = torch.randint(0, num_nodes, (num_nodes * degree,), generator=generator)
    x = torch.randn(num_nodes, channels, generator=generator).cuda()
    edge_attr = torch.randn(num_nodes * degree, edge_dim, generator=generator).cuda()
    edge_index = torch.stack((src, dst)).cuda()
    shard_info = GraphShardInfo(nodes=[num_nodes], edges=[num_nodes * degree])

    def forward(env_backend, configured_backend):
        monkeypatch.setattr(block_module, "ATTENTION_BACKEND", env_backend)
        torch.manual_seed(0)
        block = _make_block(configured_backend).cuda().eval()
        with torch.no_grad():
            out, _ = block(x, edge_attr, edge_index, shard_info, 1, num_nodes)
        return block, out

    block, out = forward("triton", configured)
    assert block.graph_attention_backend == "triton"

    _, reference = forward("pyg", "pyg")
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)
