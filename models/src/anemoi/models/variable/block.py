from typing import Optional

from torch import nn
from torch import Tensor

from anemoi.models.distributed.shapes import (
    BipartiteGraphShardInfo,
    GraphShardInfo,
)
from anemoi.models.layers.attention import (
    MultiHeadSelfAttention,
    MultiHeadCrossAttention,
)


class VariableTransformerBlock(nn.Module):
    SUPPORTED_ATTENTION_BACKEND = frozenset(
        {
            "scaled_dot_product_attention",
            "flash_attention",
            "triton_attention",
        }
    )

    def __init__(
        self,
        emb_dim: int,
        attention_method: MultiHeadSelfAttention | MultiHeadCrossAttention,
        mlp_ratio: int = 2,
    ) -> None:

        super().__init__()

        assert isinstance(emb_dim, int) and emb_dim > 0, (
            f"Embedding dimension must be a positive integer, "
            f"got emb_dim={emb_dim}."
        )

        assert isinstance(mlp_ratio, int) and mlp_ratio > 0, (
            f"MLP expansion ratio must be a positive integer, "
            f"got mlp_ratio={mlp_ratio}."
        )

        assert isinstance(
            attention_method, (MultiHeadSelfAttention, MultiHeadCrossAttention)
        ), (
            f"Expected MultiHeadSelfAttention or MultiHeadCrossAttention, "
            f"got {type(attention_method).__name__}."
        )

        assert attention_method.lin_q.in_features == emb_dim, (
            f"Attention input dimension must match the Transformer embedding "
            f"dimension, got {attention_method.lin_q.in_features} and {emb_dim}."
        )

        assert attention_method.window_size is None, (
            "Sliding-window attention is not supported for variable-level attention, "
            f"got window_size={attention_method.window_size}."
        )

        assert (
            attention_method.rotary is None
        ), "Rotary positional embeddings are not supported for variable-level attention."

        assert (
            attention_method.neighbourhood is None
        ), "Neighbourhood attention is not supported for variable-level attention."

        assert not attention_method.is_causal, (
            "Causal attention is not supported for variable-level attention, "
            "as variable tokens do not follow an autoregressive ordering."
        )

        assert (
            attention_method.attention_implementation
            in self.SUPPORTED_ATTENTION_BACKEND
        ), (
            f"Unsupported attention backend: "
            f"{attention_method.attention_implementation}. "
            f"Supported backends: {sorted(self.SUPPORTED_ATTENTION_BACKEND)}."
        )

        self.attention_method = attention_method
        self.is_cross_attention = isinstance(attention_method, MultiHeadCrossAttention)

        self.source_norm = nn.LayerNorm(emb_dim)
        self.mlp_norm = nn.LayerNorm(emb_dim)

        self.query_norm = nn.LayerNorm(emb_dim) if self.is_cross_attention else None

        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, mlp_ratio * emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim * mlp_ratio, emb_dim),
        )

    def forward(
        self, queries: Tensor, batch_size: int, source: Optional[Tensor] = None
    ) -> Tensor:
        if self.is_cross_attention:
            assert (
                source is not None
            ), "Cross-attention requires source tokens to construct keys and values."

            attn = self.attention_method(
                x=(self.source_norm(source), self.query_norm(queries)),
                batch_size=batch_size,
                shard_info=BipartiteGraphShardInfo(),
                model_comm_group=None,
            )
        else:
            assert source is None, (
                "Self-attention does not accept separate source tokens, "
                "as queries, keys and values are derived from the same input."
            )
            attn = self.attention_method(
                x=self.source_norm(queries),
                batch_size=batch_size,
                grid_shard_sizes=GraphShardInfo(),
                model_comm_group=None,
            )

        queries = queries + attn
        return queries + self.mlp(self.mlp_norm(queries))
