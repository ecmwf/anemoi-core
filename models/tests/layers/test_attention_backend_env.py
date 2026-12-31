# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The inference backend environment variable must work when it names the backend that is already configured."""

import torch

import anemoi.models.layers.attention as attention_module
from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.attention import MultiHeadSelfAttention, SDPAAttentionWrapper
from anemoi.models.layers.utils import load_layer_kernels


def _layer() -> MultiHeadSelfAttention:
    return MultiHeadSelfAttention(
        num_heads=2,
        embed_dim=16,
        layer_kernels=load_layer_kernels(),
        attention_implementation="scaled_dot_product_attention",
    )


def test_env_backend_equal_to_configured_backend_still_creates_attention(monkeypatch):
    monkeypatch.setattr(attention_module, "ATTENTION_BACKEND", "scaled_dot_product_attention")
    layer = _layer()

    assert layer.attention_implementation == "scaled_dot_product_attention"
    assert isinstance(layer.attention, SDPAAttentionWrapper)


def test_runtime_reapplication_keeps_attention(monkeypatch):
    """The first forward pass calls ``set_attention_function`` once more."""
    monkeypatch.setattr(attention_module, "ATTENTION_BACKEND", "scaled_dot_product_attention")
    layer = _layer().eval()
    num_nodes = 6
    x = torch.randn(num_nodes, 16)

    with torch.no_grad():
        out = layer(x, GraphShardInfo(nodes=[num_nodes]), batch_size=1)

    assert out.shape == x.shape
    assert isinstance(layer.attention, SDPAAttentionWrapper)
