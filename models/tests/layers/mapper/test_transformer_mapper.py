# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from typing import Optional

import pytest
import torch
from torch import nn

from anemoi.models.distributed.shapes import BipartiteGraphShardInfo
from anemoi.models.layers.mapper import TransformerBackwardMapper
from anemoi.models.layers.mapper import TransformerBaseMapper
from anemoi.models.layers.mapper import TransformerForwardMapper
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.utils.config import DotDict


def _conditional_layer_kernel_config(condition_shape: int):
    return load_layer_kernels(
        kernel_config={
            "LayerNorm": {
                "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
                "condition_shape": condition_shape,
            }
        },
        instance=False,
    )


@dataclass
class MapperConfig:
    in_channels_src: int = 3
    in_channels_dst: int = 4
    num_channels: int = 128
    num_chunks: int = 2
    num_heads: int = 8
    mlp_hidden_ratio: int = 4
    attn_channels: Optional[int] = None
    qk_norm: bool = True
    dropout_p: float = 0.0
    attention_implementation: str = "scaled_dot_product_attention"
    softcap: Optional[float] = None
    use_alibi_slopes: bool = False
    cpu_offload: bool = False
    window_size: Optional[int] = None
    use_rotary_embeddings: bool = False
    layer_kernels: field(default_factory=DotDict) = None

    def __post_init__(self):
        self.layer_kernels = load_layer_kernels(instance=False)


class ConcreteTransformerBaseMapper(TransformerBaseMapper):
    """Concrete implementation of TransformerBaseMapper for testing."""

    def pre_process(self, x):
        x_src, x_dst = x
        return x_src, x_dst

    def post_process(self, x_dst, **kwargs):
        return x_dst


class TestTransformerBaseMapper:
    NUM_SRC_NODES: int = 10
    NUM_DST_NODES: int = 12
    OUT_CHANNELS_DST: int = 5

    @pytest.fixture
    def mapper_init(self):
        return MapperConfig()

    @pytest.fixture
    def mapper(self, mapper_init):
        return ConcreteTransformerBaseMapper(
            **asdict(mapper_init),
            out_channels_dst=self.OUT_CHANNELS_DST,
        )

    @pytest.fixture
    def pair_tensor(self, mapper_init):
        return (
            torch.rand(self.NUM_SRC_NODES, mapper_init.in_channels_src),
            torch.rand(self.NUM_DST_NODES, mapper_init.in_channels_dst),
        )

    def test_initialization(self, mapper, mapper_init):
        assert isinstance(mapper, TransformerBaseMapper)
        assert mapper.in_channels_src == mapper_init.in_channels_src
        assert mapper.in_channels_dst == mapper_init.in_channels_dst
        assert mapper.hidden_dim == mapper_init.num_channels
        assert mapper.out_channels_dst == self.OUT_CHANNELS_DST

    def test_pre_process(self, mapper, pair_tensor):
        # Should be a no-op in the base class
        x = pair_tensor
        x_src, x_dst = mapper.pre_process(x)
        assert x_src.shape == torch.Size(x[0].shape), (
            f"x_src.shape ({x_src.shape}) != torch.Size(x[0].shape) ({torch.Size(x[0].shape)})"
        )
        assert x_dst.shape == torch.Size(x[1].shape), (
            f"x_dst.shape ({x_dst.shape}) != torch.Size(x[1].shape) ({x[1].shape})"
        )

    def test_post_process(self, mapper, pair_tensor):
        x_dst = pair_tensor[1]

        result = mapper.post_process(x_dst)
        assert torch.equal(result, x_dst)


class TestTransformerForwardMapper:
    NUM_SRC_NODES: int = 10
    NUM_DST_NODES: int = 12

    @pytest.fixture
    def mapper_init(self):
        return MapperConfig()

    @pytest.fixture
    def mapper(self, mapper_init, device):
        return TransformerForwardMapper(**asdict(mapper_init)).to(device)

    @pytest.fixture
    def pair_tensor(self, mapper_init, device):
        return (
            torch.rand(self.NUM_SRC_NODES, mapper_init.in_channels_src, device=device),
            torch.rand(self.NUM_DST_NODES, mapper_init.in_channels_dst, device=device),
        )

    def test_custom_attn_channels(self, mapper_init, pair_tensor, device):
        config = asdict(mapper_init)
        config["attn_channels"] = 96

        mapper = TransformerForwardMapper(**config).to(device)

        assert mapper.proc.attention.attn_channels == 96
        assert mapper.proc.attention.projection.in_features == 96
        assert mapper.proc.attention.projection.out_features == mapper_init.num_channels

        batch_size = 1
        shard_info = BipartiteGraphShardInfo(src_nodes=[self.NUM_SRC_NODES], dst_nodes=[self.NUM_DST_NODES])
        _, x_dst = mapper.forward(pair_tensor, batch_size, shard_info)
        assert x_dst.shape == torch.Size([self.NUM_DST_NODES, mapper_init.num_channels])

    def test_forward_backward(self, mapper_init, mapper, pair_tensor):
        batch_size = 1
        shard_info = BipartiteGraphShardInfo(src_nodes=[self.NUM_SRC_NODES], dst_nodes=[self.NUM_DST_NODES])

        x_src, x_dst = mapper.forward(pair_tensor, batch_size, shard_info)
        assert x_src.shape == torch.Size([self.NUM_SRC_NODES, mapper_init.in_channels_src])
        assert x_dst.shape == torch.Size([self.NUM_DST_NODES, mapper_init.num_channels])

        target = torch.rand(self.NUM_DST_NODES, mapper_init.num_channels, device=x_dst.device)
        loss = torch.nn.MSELoss()(x_dst, target)
        loss.backward()

        assert mapper.emb_nodes_src.weight.grad is not None
        assert mapper.emb_nodes_dst.weight.grad is not None
        assert mapper.proc.attention.lin_q.weight.grad is not None
        assert mapper.proc.attention.lin_k.weight.grad is not None
        assert mapper.proc.attention.lin_v.weight.grad is not None
        assert mapper.proc.attention.projection.weight.grad is not None

    def test_forward_accepts_conditioning(self, mapper_init, pair_tensor, device):
        condition_shape = 6
        config = asdict(mapper_init)
        config["layer_kernels"] = _conditional_layer_kernel_config(condition_shape)
        mapper = TransformerForwardMapper(**config).to(device)
        mapper.gradient_checkpointing = False

        batch_size = 1
        shard_info = BipartiteGraphShardInfo(src_nodes=[self.NUM_SRC_NODES], dst_nodes=[self.NUM_DST_NODES])
        cond = (
            torch.randn(self.NUM_SRC_NODES, condition_shape, device=device),
            torch.randn(self.NUM_DST_NODES, condition_shape, device=device),
        )

        x_src, x_dst = mapper.forward(pair_tensor, batch_size, shard_info, cond=cond)

        assert x_src.shape == torch.Size([self.NUM_SRC_NODES, mapper_init.in_channels_src])
        assert x_dst.shape == torch.Size([self.NUM_DST_NODES, mapper_init.num_channels])


class TestTransformerBackwardMapper:
    NUM_SRC_NODES: int = 10
    NUM_DST_NODES: int = 12
    OUT_CHANNELS_DST: int = 5

    @pytest.fixture
    def mapper_init(self):
        # The source features are the processed latent, at the mapper's width.
        return MapperConfig(in_channels_src=MapperConfig.num_channels)

    @pytest.fixture
    def mapper(self, mapper_init, device):
        return TransformerBackwardMapper(
            **asdict(mapper_init),
            out_channels_dst=self.OUT_CHANNELS_DST,
        ).to(device)

    def test_source_features_of_another_width_are_projected(self, mapper_init, device):
        config = {**asdict(mapper_init), "in_channels_src": 3}
        mapper = TransformerBackwardMapper(**config, out_channels_dst=self.OUT_CHANNELS_DST).to(device)
        x_src = torch.rand(self.NUM_SRC_NODES, 3, device=device)
        x_dst = torch.rand(self.NUM_DST_NODES, mapper_init.in_channels_dst, device=device)

        x_src, _ = mapper.pre_process((x_src, x_dst))
        assert x_src.shape == (self.NUM_SRC_NODES, mapper_init.num_channels)

    def test_source_features_at_the_mappers_width_pass_unchanged(self, mapper):
        assert isinstance(mapper.emb_nodes_src, nn.Identity)

    def test_custom_attn_channels(self, mapper_init, device):
        config = asdict(mapper_init)
        config["attn_channels"] = 96

        mapper = TransformerBackwardMapper(
            **config,
            out_channels_dst=self.OUT_CHANNELS_DST,
        ).to(device)

        assert mapper.proc.attention.attn_channels == 96
        assert mapper.proc.attention.projection.in_features == 96
        assert mapper.proc.attention.projection.out_features == mapper_init.num_channels

    def test_forward_backward(self, mapper_init, mapper, device):
        batch_size = 1
        x = (
            torch.rand(self.NUM_SRC_NODES, mapper_init.num_channels, device=device),
            torch.rand(self.NUM_DST_NODES, mapper_init.in_channels_dst, device=device),
        )
        shard_info = BipartiteGraphShardInfo(src_nodes=[self.NUM_SRC_NODES], dst_nodes=[self.NUM_DST_NODES])

        out = mapper.forward(x, batch_size, shard_info)
        assert out.shape == torch.Size([self.NUM_DST_NODES, self.OUT_CHANNELS_DST])

        target = torch.rand(self.NUM_DST_NODES, self.OUT_CHANNELS_DST, device=out.device)
        loss = torch.nn.MSELoss()(out, target)
        loss.backward()

        assert mapper.emb_nodes_dst.weight.grad is not None
        assert mapper.proc.attention.lin_q.weight.grad is not None
        assert mapper.proc.attention.lin_k.weight.grad is not None
        assert mapper.proc.attention.lin_v.weight.grad is not None
        assert mapper.proc.attention.projection.weight.grad is not None
        assert mapper.node_data_extractor[1].weight.grad is not None

    def test_forward_accepts_conditioning(self, mapper_init, device):
        condition_shape = 6
        config = asdict(mapper_init)
        config["layer_kernels"] = _conditional_layer_kernel_config(condition_shape)
        mapper = TransformerBackwardMapper(
            **config,
            out_channels_dst=self.OUT_CHANNELS_DST,
        ).to(device)
        mapper.gradient_checkpointing = False

        batch_size = 1
        x = (
            torch.rand(self.NUM_SRC_NODES, mapper_init.num_channels, device=device),
            torch.rand(self.NUM_DST_NODES, mapper_init.in_channels_dst, device=device),
        )
        shard_info = BipartiteGraphShardInfo(src_nodes=[self.NUM_SRC_NODES], dst_nodes=[self.NUM_DST_NODES])
        cond = (
            torch.randn(self.NUM_SRC_NODES, condition_shape, device=device),
            torch.randn(self.NUM_DST_NODES, condition_shape, device=device),
        )

        out = mapper.forward(x, batch_size, shard_info, cond=cond)

        assert out.shape == torch.Size([self.NUM_DST_NODES, self.OUT_CHANNELS_DST])
