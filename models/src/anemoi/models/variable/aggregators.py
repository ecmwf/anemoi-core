from abc import ABC, abstractmethod
from typing import Optional

import torch

from einops import rearrange
from torch import Tensor
from torch import nn

from anemoi.models.layers.attention import (
    MultiHeadSelfAttention,
    MultiHeadCrossAttention,
)
from anemoi.utils.config import DotDict
from .block import VariableTransformerBlock


class BaseAggregation(nn.Module, ABC):
    """Base class for aggregation and disaggregation of variable representations.

    Provides common dimensionality validation for mappings between
    physical variable embeddings and latent representations.

    Parameters
    ----------
    input_dim : int
        Embedding dimension of the input tokens.
    output_dim : int, optional
        Fixed feature dimension of the aggregated representation.
        If None, the output dimension is determined dynamically
        during the forward pass.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: Optional[int] = None,
    ) -> None:
        super().__init__()

        assert isinstance(input_dim, int) and input_dim > 0, (
            f"Input dimension must be a positive integer, "
            f"got input_dim={input_dim}."
        )

        assert output_dim is None or (isinstance(output_dim, int) and output_dim > 0), (
            f"Output dimension must be None or a positive integer, "
            f"got output_dim={output_dim}."
        )

        self.input_dim = input_dim
        self.output_dim = output_dim


class BaseAggregator(BaseAggregation):
    """Base class for variable-agnostic aggregation of physical embeddings.

    Aggregates a variable number of physical tokens into a fixed-dimensional
    latent representation while preserving the batch, temporal, ensemble
    and spatial dimensions.

    Parameters
    ----------
    input_dim : int
        Embedding dimension of the input variable tokens.
    output_dim : int
        Combined latent feature dimension per grid point and time step.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
    ) -> None:
        assert output_dim is not None, "Aggregation requires a fixed output dimension."

        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
        )

    @abstractmethod
    def forward(self, tokens: Tensor) -> Tensor:
        """Aggregate physical variable embeddings into latent representations.

        Parameters
        ----------
        tokens : Tensor
            Input variable embeddings, shaped
            ``(batch, time, ensemble, grid, vars, embedding_dim)``.

        Returns
        -------
        Tensor
            Aggregated latent representation, shaped
            ``(batch, time, ensemble, grid, num_latents, embedding_dim)``.

            The combined latent feature dimension corresponds to
            ``output_dim``.
        """
        ...


class BaseDisaggregator(BaseAggregation):
    """Base class for variable-agnostic disaggregation of latent representations.

    Maps spatially decoded latent tokens to physical variable predictions
    conditioned on variable-specific metadata queries.

    The number and ordering of output variables are determined dynamically
    by the supplied queries.

    Parameters
    ----------
    input_dim : int
        Embedding dimension of the source latent tokens and metadata queries.

    Notes
    -----
    Unlike aggregation, disaggregation does not require a fixed output
    feature dimension. The number of output variables is determined
    during the forward pass.
    """

    def __init__(
        self,
        input_dim: int,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            output_dim=None,
        )

    @abstractmethod
    def forward(
        self,
        source: Tensor,
        queries: Tensor,
    ) -> Tensor:
        """Disaggregate latent representations into physical predictions.

        Parameters
        ----------
        source : Tensor
            Spatially decoded latent tokens, shaped
            ``(num_nodes, num_latents, embedding_dim)``.
        queries : Tensor
            Variable-specific metadata embeddings, shaped
            ``(num_output_variables, embedding_dim)``.

        Returns
        -------
        Tensor
            Physical variable predictions, shaped
            ``(num_nodes, num_output_variables)``.

            The ordering of the output variables follows the ordering
            of the metadata queries.
        """
        ...


class PerceiverAggregator(BaseAggregator):
    """Perceiver-based aggregator for variable-agnostic physical embeddings.

    Uses learnable latent queries to aggregate a variable number of
    contextualized physical tokens through cross-attention. The resulting
    latent representation is refined through latent self-attention.

    Both attention stages employ pre-normalization, residual connections
    and feed-forward networks.

    Aggregation is performed independently for each batch sample, time step,
    ensemble member and grid point, without spatial communication.

    Parameters
    ----------
    input_dim : int
        Embedding dimension of the contextualized variable tokens.
    output_dim : int
        Combined latent feature dimension per grid point and time step.
        Must be divisible by ``input_dim``.
    num_heads : int
        Number of attention heads.
    layer_kernels : DotDict
        Layer implementations used by the attention mechanisms.
    mlp_ratio : int, optional
        Expansion factor of the feed-forward hidden dimension, by default 2.
    attn_channels : int, optional
        Internal attention projection dimension. Defaults to ``input_dim``.
    qkv_bias : bool, optional
        Whether to include bias in the query, key and value projections,
        by default False.
    qk_norm : bool, optional
        Whether to normalize projected queries and keys, by default False.
    dropout_p : float, optional
        Attention dropout probability, by default 0.0.
    attention_implementation : str, optional
        Attention backend, by default "scaled_dot_product_attention".

    Notes
    -----
    The number of learnable latent queries is determined by
    ``output_dim // input_dim``.

    The aggregator preserves the embedding dimension of individual tokens
    while replacing the variable dimension with a fixed latent dimension.

    Spatial chunking, activation checkpointing and final feature flattening
    are handled externally by the input transform.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_heads: int,
        layer_kernels: DotDict,
        mlp_ratio: int = 2,
        attn_channels: Optional[int] = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        dropout_p: float = 0.0,
        attention_implementation: str = "scaled_dot_product_attention",
    ) -> None:

        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
        )

        attention_kwargs = {
            "embed_dim": input_dim,
            "num_heads": num_heads,
            "layer_kernels": layer_kernels,
            "attn_channels": attn_channels,
            "qkv_bias": qkv_bias,
            "qk_norm": qk_norm,
            "dropout_p": dropout_p,
            "attention_implementation": attention_implementation,
            "is_causal": False,
            "window_size": None,
            "neighbourhood": None,
            "rotary": None,
        }

        assert output_dim % input_dim == 0, (
            f"Output dimension must be divisible by input dimension, "
            f"got output_dim={output_dim} and input_dim={input_dim}."
        )

        assert isinstance(num_heads, int) and num_heads > 0, (
            f"Number of attention heads must be a positive integer, "
            f"got num_heads={num_heads}."
        )

        self.num_latents = output_dim // input_dim

        self.latent_queries = nn.Parameter(torch.empty(self.num_latents, input_dim))

        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)

        self.self_attention_transformer = VariableTransformerBlock(
            emb_dim=input_dim,
            attention_method=MultiHeadSelfAttention(**attention_kwargs),
            mlp_ratio=mlp_ratio,
        )
        self.cross_attention_transformer = VariableTransformerBlock(
            emb_dim=input_dim,
            attention_method=MultiHeadCrossAttention(**attention_kwargs),
            mlp_ratio=mlp_ratio,
        )

    def perceiver(self, tokens: Tensor, batch_size: int) -> Tensor:
        """Aggregate and refine physical embeddings in latent space.

        First aggregates contextualized variable tokens using learnable latent
        queries through cross-attention, followed by latent self-attention.
        Each attention stage is accompanied by a feed-forward network,
        pre-normalization and residual connections.

        Parameters
        ----------
        tokens : Tensor
            Flattened contextualized variable tokens, shaped
            ``(batch_size * vars, embedding_dim)``.
        batch_size : int
            Effective attention batch size, corresponding to
            ``batch * time * ensemble * grid``.

        Returns
        -------
        Tensor
            Flattened latent representation, shaped
            ``(batch_size * num_latents, embedding_dim)``.
        """

        latent_Q = self.latent_queries.to(dtype=tokens.dtype, device=tokens.device)
        latent_Q = latent_Q.unsqueeze(0).expand(batch_size, -1, -1)
        latent_Q = rearrange(latent_Q, "N K D -> (N K) D")

        latent = self.cross_attention_transformer(
            queries=latent_Q,
            batch_size=batch_size,
            source=tokens,
        )

        latent = self.self_attention_transformer(
            queries=latent,
            batch_size=batch_size,
            source=None,
        )

        return latent

    def forward(self, tokens: Tensor) -> Tensor:
        """Aggregate variable tokens independently at each grid point.

        Parameters
        ----------
        tokens : Tensor
            Contextualized variable embeddings, shaped
            ``(batch, time, ensemble, grid, vars, embedding_dim)``.

        Returns
        -------
        Tensor
            Aggregated latent representation, shaped
            ``(batch, time, ensemble, grid, num_latents, embedding_dim)``.
        """

        B, T, E, G, V, EMB_DIM = tokens.shape

        assert (
            EMB_DIM == self.input_dim
        ), f"Expected embedding dimension {self.input_dim}, got {EMB_DIM}."

        assert V > 0, "At least one variable token is required."

        tokens = rearrange(tokens, "B T E G V EMB_DIM -> (B T E G V) EMB_DIM")
        latent = self.perceiver(
            tokens=tokens,
            batch_size=B * T * E * G,
        )

        return rearrange(
            latent,
            "(B T E G K) D -> B T E G K D",
            B=B,
            T=T,
            E=E,
            G=G,
            K=self.num_latents,
        )


class PerceiverDisAggregator(BaseDisaggregator):
    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        layer_kernels: DotDict,
        mlp_ratio: int = 2,
        attn_channels: Optional[int] = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        dropout_p: float = 0.0,
        attention_implementation: str = "scaled_dot_product_attention",
    ) -> None:

        super().__init__(input_dim=input_dim)

        attention_kwargs = {
            "embed_dim": input_dim,
            "num_heads": num_heads,
            "layer_kernels": layer_kernels,
            "attn_channels": attn_channels,
            "qkv_bias": qkv_bias,
            "qk_norm": qk_norm,
            "dropout_p": dropout_p,
            "attention_implementation": attention_implementation,
            "is_causal": False,
            "window_size": None,
            "neighbourhood": None,
            "rotary": None,
        }

        assert isinstance(num_heads, int) and num_heads > 0, (
            f"Number of attention heads must be a positive integer, "
            f"got num_heads={num_heads}."
        )

        self.cross_attention_transformer = VariableTransformerBlock(
            emb_dim=input_dim,
            attention_method=MultiHeadCrossAttention(**attention_kwargs),
            mlp_ratio=mlp_ratio,
        )

        self.prediction_head = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, 1),
        )
        self.projection_normalize = nn.LayerNorm(input_dim)

    def perceiver(
        self,
        source: Tensor,
        queries: Tensor,
        batch_size: int,
    ) -> Tensor:
        """Decode physical variable predictions from latent representations.

        Uses variable-specific metadata queries to attend to spatially decoded
        latent tokens through cross-attention. The resulting variable
        embeddings are normalized and projected to scalar predictions.

        Parameters
        ----------
        source : Tensor
            Flattened spatial latent tokens, shaped
            ``(batch_size * num_latents, embedding_dim)``.
        queries : Tensor
            Flattened variable-specific metadata queries, shaped
            ``(batch_size * num_output_variables, embedding_dim)``.
        batch_size : int
            Effective attention batch size, corresponding to the number
            of independent spatially decoded nodes.

        Returns
        -------
        Tensor
            Flattened scalar predictions, shaped
            ``(batch_size * num_output_variables, 1)``.
        """

        latent = self.cross_attention_transformer(
            queries=queries,
            batch_size=batch_size,
            source=source,
        )

        return self.prediction_head(self.projection_normalize(latent))

    def forward(self, source: Tensor, queries: Tensor) -> Tensor:
        N, K, EMB_DIM = source.shape
        OUTPUT_V = queries.shape[0]

        assert EMB_DIM == self.input_dim, (
            f"Expected embedding dimension of source tensor "
            f"{self.input_dim}, got {EMB_DIM}."
        )

        assert K > 0, "At least one source latent is required."

        assert OUTPUT_V > 0, "At least one output variable query is required."

        assert queries.shape[-1] == self.input_dim, (
            f"Expected embedding dimension of query tensor "
            f"{self.input_dim}, got {queries.shape[-1]}."
        )

        queries = queries.to(
            device=source.device,
            dtype=source.dtype,
        )
        queries = queries.unsqueeze(0).expand(N, -1, -1)

        queries = rearrange(
            queries,
            "N V EMB_DIM -> (N V) EMB_DIM",
        )
        source = rearrange(
            source,
            "N K EMB_DIM -> (N K) EMB_DIM",
        )
        decoded = self.perceiver(
            source=source,
            queries=queries,
            batch_size=N,
        )

        return rearrange(
            decoded,
            "(N V) 1 -> N V",
            N=N,
            V=OUTPUT_V,
        )
