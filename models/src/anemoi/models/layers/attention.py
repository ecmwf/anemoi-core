# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

import importlib
import logging
import math
import os
from typing import Optional, Union

import einops
import torch
from torch import Tensor, nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch.nn.attention.flex_attention import create_mask
from torch_geometric.typing import PairTensor

from anemoi.models.distributed.graph import all_to_all_transpose
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, GraphShardInfo, ShardSizes, get_shard_sizes
from anemoi.models.layers.attention_wrapper import AttentionWrapper
from anemoi.models.layers.neighbourhood_attention import Neighbourhood, NeighbourhoodBand
from anemoi.models.layers.spherical_rotary import SphericalRotaryEmbedding
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)

# Change attention implementation during inference runtime
ATTENTION_BACKEND = os.environ.get("ANEMOI_INFERENCE_TRANSFORMER_ATTENTION_BACKEND", "")


class MultiHeadSelfAttention(nn.Module):
    """Multi Head Self Attention Pytorch Layer

    allows for four different attention implementations:
    - scaled dot product attention, see https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
    - Triton attention, the flash attention algorithm written in Triton, see :mod:`anemoi.models.triton.attention`
    - flash-attn 4, 3 or 2, see https://github.com/Dao-AILab/flash-attention
    - neighbourhood attention on a global grid, see :mod:`anemoi.models.layers.neighbourhood_attention`

    The config parameter "model.processor.attention_implementation" is used to control which attention implementation is used.

    "scaled_dot_product_attention" (SDPA)
        PyTorch attention, on CPUs and GPUs. A sliding window is computed in blocks.

    "triton_attention"
        Flash attention in Triton, for GPUs. Self and cross attention, sliding windows, no dropout.

    "flash_attention"
        The flash-attn package for GPUs, using the newest of versions 4, 3 and 2 that is installed.
        Self and cross attention, sliding windows, no dropout.

    For all three, a sliding window needs queries and keys of the same length.

    "neighbourhood"
        Each query attends to the keys around it on a grid (octahedral, HEALPix, icosahedral), set
        by ``neighbourhood``. Not affected by ANEMOI_INFERENCE_TRANSFORMER_ATTENTION_BACKEND, since
        the other implementations attend to different keys.
    """

    def __init__(
        self,
        num_heads: int,
        embed_dim: int,
        layer_kernels: DotDict,
        attn_channels: Optional[int] = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        is_causal: bool = False,
        window_size: Optional[int] = None,
        dropout_p: float = 0.0,
        attention_implementation: str = "scaled_dot_product_attention",
        neighbourhood: Optional[Neighbourhood] = None,
        rotary: Optional[SphericalRotaryEmbedding] = None,
    ):
        """Initialize MultiHeadSelfAttention.

        Parameters
        ----------
        num_heads : int
            number of heads
        embed_dim : int
            Input and output embedding dimension
        attn_channels : int, optional
            Internal attention width used for q/k/v projections. If None,
            defaults to embed_dim.
        qkv_bias : bool, optional
            bias for querys, keys and values, by default False
        qk_norm : bool, optional
            normalize q and k, by default False
        is_causal : bool, optional
            apply causal attention mask, by default False
        window_size : Optional[int], optional
            window_size, by default None
        dropout_p : float, optional
            dropout probability, by default 0.0
        attention_implementation: str
            A predefined string which selects which underlying attention
            implementation, by default "scaled_dot_product_attention"
        neighbourhood : Neighbourhood, optional
            Grids and settings for the "neighbourhood" implementation.
        rotary : SphericalRotaryEmbedding, optional
            Rotary position embeddings, shared by the attention layers of a model component.
        """
        super().__init__()

        self.attn_channels = embed_dim if attn_channels is None else attn_channels
        if self.attn_channels <= 0:
            raise ValueError(f"attn_channels must be > 0, got {self.attn_channels}")
        if self.attn_channels % num_heads != 0:
            raise ValueError(f"attn_channels ({self.attn_channels}) must be divisible by number of heads ({num_heads})")

        self.attention_implementation = attention_implementation
        self._attention_backend_applied = False

        self.num_heads = num_heads
        self.head_dim = self.attn_channels // num_heads  # q k v
        self.window_size = window_size
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        self.qk_norm = qk_norm
        self.neighbourhood = neighbourhood
        self.rotary = rotary

        self.set_attention_function()

        linear = layer_kernels.Linear
        self.lin_q = nn.Linear(embed_dim, self.attn_channels, bias=qkv_bias)
        self.lin_k = nn.Linear(embed_dim, self.attn_channels, bias=qkv_bias)
        self.lin_v = nn.Linear(embed_dim, self.attn_channels, bias=qkv_bias)

        self.projection = linear(self.attn_channels, embed_dim, bias=True)

        if self.qk_norm:
            self.q_norm = layer_kernels["QueryNorm"](self.head_dim)
            self.k_norm = layer_kernels["KeyNorm"](self.head_dim)

    def set_attention_function(self):
        attn_funcs = {
            "scaled_dot_product_attention": SDPAAttentionWrapper,
            "triton_attention": TritonAttentionWrapper,
            "flash_attention": FlashAttentionWrapper,
        }

        # Check if 'ANEMOI_INFERENCE_TRANSFORMER_ATTENTION_BACKEND' env var has been set
        if ATTENTION_BACKEND and self.attention_implementation != "neighbourhood":
            if ATTENTION_BACKEND == self.attention_implementation:
                # Attention backend has already been updated, return early
                return
            LOGGER.info(
                "'ANEMOI_INFERENCE_TRANSFORMER_ATTENTION_BACKEND' environment variable has been set. Overwriting attention backend from '%s' to '%s'",
                self.attention_implementation,
                ATTENTION_BACKEND,
            )
            self.attention_implementation = ATTENTION_BACKEND

        implementations = [*attn_funcs, "neighbourhood"]
        assert self.attention_implementation in implementations, (
            f"backend '{self.attention_implementation}' not supported. \
              Please change model.processor.attention_implementation to one of: {implementations}"
        )

        # initalise the attn func here
        if self.attention_implementation == "neighbourhood":
            if self.neighbourhood is None:
                raise ValueError(
                    "The 'neighbourhood' attention implementation needs a neighbourhood, see build_grid_neighbourhood."
                )
            self.attention = self.neighbourhood.attention_module()
        else:
            self.attention = attn_funcs[self.attention_implementation]()
        self.attention.check_supported(dropout_p=self.dropout_p > 0, window_size=self.window_size is not None)
        self.attention.check_head_dim(self.head_dim)

    def attention_computation(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        grid_shard_sizes: Union[ShardSizes, tuple[ShardSizes, ShardSizes]],
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> Tensor:
        if model_comm_group:
            assert model_comm_group.size() == 1 or batch_size == 1, (
                "Only batch size of 1 is supported when model is sharded accross GPUs"
            )

        query, key, value = (
            einops.rearrange(
                t,
                "(batch grid) (heads vars) -> batch heads grid vars",
                batch=batch_size,
                heads=self.num_heads,
            )
            for t in (query, key, value)
        )

        # Shard heads: split along heads (dim -3), gather along sequence/grid (dim -2)
        q_shard_sizes = grid_shard_sizes[1] if isinstance(grid_shard_sizes, tuple) else grid_shard_sizes
        kv_shard_sizes = grid_shard_sizes[0] if isinstance(grid_shard_sizes, tuple) else grid_shard_sizes
        head_shard_sizes = get_shard_sizes(query, -3, model_comm_group)

        query = all_to_all_transpose(query, -3, head_shard_sizes, -2, q_shard_sizes, model_comm_group)
        key, value = (
            all_to_all_transpose(t, -3, head_shard_sizes, -2, kv_shard_sizes, model_comm_group) for t in (key, value)
        )

        dropout_p = self.dropout_p if self.training else 0.0

        if self.qk_norm:
            query = self.q_norm(query)
            key = self.k_norm(key)

        # All nodes are here in node order; across GPUs the heads are split, not the nodes.
        if self.rotary is not None:
            query, key = self.rotary(query, key)

        out = self.attention(
            query,
            key,
            value,
            batch_size,
            causal=False,
            window_size=self.window_size,
            dropout_p=dropout_p,
        )

        # Shard sequence: split along sequence/grid (dim -2), gather along heads (dim -3)
        out = all_to_all_transpose(out, -2, q_shard_sizes, -3, head_shard_sizes, model_comm_group)

        out = einops.rearrange(out, "batch heads grid vars -> (batch grid) (heads vars)")

        out = self.projection(out)

        return out

    def forward(
        self,
        x: Tensor,
        grid_shard_sizes: GraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> Tensor:

        query = self.lin_q(x)
        key = self.lin_k(x)
        value = self.lin_v(x)

        # Check once at runtime if the Attention backend env var has been set, and update attention backend accordingly
        if (
            ATTENTION_BACKEND
            and not self._attention_backend_applied
            and self.attention_implementation != "neighbourhood"
        ):
            self.set_attention_function()
            self._attention_backend_applied = True

        return self.attention_computation(query, key, value, grid_shard_sizes.nodes, batch_size, model_comm_group)

    def attend_band(self, query: Tensor, key: Tensor, value: Tensor, band: NeighbourhoodBand) -> Tensor:
        """Neighbourhood attention and output projection for one band of queries.

        Same as :meth:`attention_computation` on the whole grid, restricted to the band.

        Parameters
        ----------
        query : Tensor
            Projected queries of the band, ``(batch, band query points, channels)``.
        key, value : Tensor
            Projected keys and values of the band, ``(batch, band key points, channels)``.
        band : NeighbourhoodBand
            The band.

        Returns
        -------
        Tensor
            ``(batch, band query points, embed_dim)``.
        """
        query, key, value = (
            einops.rearrange(t, "batch grid (heads vars) -> batch heads grid vars", heads=self.num_heads)
            for t in (query, key, value)
        )
        if self.qk_norm:
            query = self.q_norm(query)
            key = self.k_norm(key)
        if self.rotary is not None:
            query = self.rotary.turn_queries(query, band.query_points)
            key = self.rotary.turn_keys(key, band.key_points)

        out = band.attention(
            query,
            key,
            value,
            query.shape[0],
            window_size=self.window_size,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = einops.rearrange(out, "batch heads grid vars -> batch grid (heads vars)")
        return self.projection(out)

    def forward_band(self, x: Tensor, band: NeighbourhoodBand) -> Tensor:
        """Self attention for one band of points.

        Parameters
        ----------
        x : Tensor
            Input of the band's key points (which include its queries), ``(batch, band key points, embed_dim)``.
        band : NeighbourhoodBand
            The band.

        Returns
        -------
        Tensor
            ``(batch, band query points, embed_dim)``.
        """
        queries = x[:, band.queries_in_keys]
        return self.attend_band(self.lin_q(queries), self.lin_k(x), self.lin_v(x), band)


def check_window_lengths(query: Tensor, key: Tensor, window_size: Optional[int]) -> None:
    """Raises if a sliding window is asked for between sequences of different lengths."""
    if window_size is not None and query.shape[-2] != key.shape[-2]:
        raise ValueError(
            "A sliding window needs queries and keys of the same length, as position i of one is "
            f"position i of the other; got {query.shape[-2]} queries and {key.shape[-2]} keys. Use "
            "window_size: null for global cross attention, or neighbourhood attention for local "
            "cross attention between two grids."
        )


class SDPAAttentionWrapper(AttentionWrapper):
    """Wrapper for Pytorch scaled dot product attention
    To use this attention implementation: model.processor.attention_implementation='scaled_dot_product_attention'
    """

    def __init__(self):
        super().__init__()

        from torch.nn.functional import scaled_dot_product_attention

        self.attention = scaled_dot_product_attention
        LOGGER.info("Using scaled_dot_product_attention.")

        self.attn_mask = None

    @staticmethod
    def create_sliding_window_mask(num_queries: int, num_keys: int, window_size: int, device="cpu") -> Tensor:
        """Mask of the keys within ``window_size`` positions of each query.

        Parameters
        ----------
        num_queries, num_keys : int
            Number of queries and keys.
        window_size : int
            Positions a query reaches on each side.
        device : str
            Device for the mask tensor.

        Returns
        -------
        Tensor
            Boolean ``(num_queries, num_keys)``, True where the query attends to the key.
        """

        def within_window(batch, head, query_idx, key_idx):
            return (query_idx - key_idx).abs() <= window_size

        return create_mask(within_window, 1, 1, num_queries, num_keys, device=device)[0, 0]

    def windowed_attention(self, query: Tensor, key: Tensor, value: Tensor, window_size: int, dropout_p: float):
        """Sliding window in blocks of ``window_size`` queries, each with only the ``3 * window_size`` keys around it."""
        batch_size, _, length, _ = query.shape
        padding = -length % window_size

        query = nn.functional.pad(query, (0, 0, 0, padding))
        # Split the queries into blocks. Each block is handled as its own attention problem.
        query = einops.rearrange(query, "batch heads (block q) vars -> block (batch heads) q vars", q=window_size)

        def windows(t: Tensor) -> Tensor:
            # Each block sees its own keys, plus the same number of keys on either side.
            t = nn.functional.pad(t, (0, 0, window_size, window_size + padding))
            t = t.unfold(2, 3 * window_size, window_size)  # the new window is the last axis
            return einops.rearrange(t, "batch heads block vars window -> block (batch heads) window vars")

        key, value = windows(key), windows(value)

        mask = torch.ones(window_size, 3 * window_size, dtype=torch.bool, device=query.device)
        # Each query may only look a short way left and right.
        # The first cut hides keys that are too far left. The second hides keys that are too far right.
        # Every block uses this same pattern.
        mask = mask.triu().tril(2 * window_size).repeat(len(query), 1, 1, 1)
        # The first block was given empty keys before the start. Hide them.
        mask[0, ..., :window_size] = False
        # The last two blocks can see empty keys after the end. Hide those too.
        mask[-2, ..., 3 * window_size - padding :] = False
        mask[-1, ..., 2 * window_size - padding :] = False

        out = self.attention(query, key, value, attn_mask=mask, dropout_p=dropout_p)
        # Join the blocks back into one sequence.
        out = einops.rearrange(out, "block (batch heads) q vars -> batch heads (block q) vars", batch=batch_size)
        return out[:, :, :length]

    def forward(
        self,
        query,
        key,
        value,
        batch_size: int,
        causal=False,
        window_size=None,
        dropout_p=0.0,
    ):
        check_window_lengths(query, key, window_size)
        # Use blocks only above 4 windows. Up to that length, a full mask is as fast or faster.
        if window_size and query.shape[2] > 4 * window_size:
            return self.windowed_attention(query, key, value, window_size, dropout_p)

        if window_size is not None and (
            self.attn_mask is None
            or self.attn_mask.shape != (query.shape[2], key.shape[2])
            or self.attn_mask.device != query.device
        ):
            self.attn_mask = self.create_sliding_window_mask(
                query.shape[2], key.shape[2], window_size, device=query.device
            )

        # A length-1 head axis can carry any stride; after the heads are shared out across ranks it carries
        # stride 1, which the memory-efficient kernel rejects at launch ("cutlassF: no kernel found to launch").
        # Squeezing it out and adding it back gives it the usual stride, without copying.
        query, key, value = (t.squeeze(1).unsqueeze(1) if t.shape[1] == 1 else t for t in (query, key, value))

        out = self.attention(
            query,
            key,
            value,
            # None for global attention.
            attn_mask=self.attn_mask,
            is_causal=False,
            dropout_p=dropout_p,
        )

        return out


class TritonAttentionWrapper(AttentionWrapper):
    """Flash attention in Triton. Queries and keys may differ in number, as in the mappers."""

    unsupported = frozenset({"dropout_p"})

    def __init__(self):
        super().__init__()

        # Helper function to check if triton is available
        # Prevents strange errors from importing triton functions on unsupported systems
        from anemoi.models.triton.utils import is_triton_available

        if not is_triton_available():
            raise ImportError(
                "Triton is not supported on your system. Either it is not installed or no GPUs are available"
            )

        from anemoi.models.triton.attention import TritonAttention

        self.attention = TritonAttention

    def check_head_dim(self, head_dim: int) -> None:
        if head_dim not in (16, 32, 64, 128, 256):
            raise ValueError(f"{self.describe()} needs heads of 16, 32, 64, 128 or 256 channels, got {head_dim}.")

    def forward(
        self,
        query,
        key,
        value,
        batch_size: int,
        causal: bool = False,
        window_size: int = None,
        dropout_p: float = 0.0,
    ):
        check_window_lengths(query, key, window_size)
        softmax_scale = 1 / math.sqrt(query.size(-1))

        out = self.attention.apply(query, key, value, causal, window_size, softmax_scale).to(query.dtype)

        return out


class FlashAttentionWrapper(AttentionWrapper):
    """flash-attn for GPUs, using the newest of versions 4, 3 and 2 that is installed.

    Self and cross attention, sliding windows, no dropout.
    """

    unsupported = frozenset({"dropout_p"})

    # Newest first
    VERSIONS = (
        (4, "flash_attn.cute"),
        (3, "flash_attn_interface"),
        (2, "flash_attn"),
    )

    def __init__(self):
        super().__init__()
        errors = []
        for version, module in self.VERSIONS:
            try:
                self.attention = importlib.import_module(module).flash_attn_func
            except ImportError as error:
                errors.append(f"version {version} ({module}): {error}")
                continue
            self.version = version
            LOGGER.info("Using flash-attn %d.", version)
            return
        raise ImportError("attention_implementation 'flash_attention' needs flash-attn 4, 3 or 2. " + "; ".join(errors))

    def describe(self) -> str:
        return f"flash-attn {self.version}"

    def check_head_dim(self, head_dim: int) -> None:
        if self.version == 4:
            # flash-attn 4 on Blackwell GPUs takes heads of up to 128 channels, or exactly 256.
            fits, sizes = head_dim <= 128 or head_dim == 256, "at most 128 channels or exactly 256"
        else:
            fits, sizes = head_dim <= 256, "at most 256 channels"
        if not fits or head_dim % 8:
            raise ValueError(f"{self.describe()} needs heads of {sizes}, a multiple of 8, got {head_dim}.")

    def forward(
        self,
        query,
        key,
        value,
        batch_size: int,
        causal: bool = False,
        window_size: Optional[int] = None,
        dropout_p: float = 0.0,
    ):
        check_window_lengths(query, key, window_size)
        window = (-1, -1) if window_size is None else (window_size, window_size)
        # flash-attn takes (batch, points, heads, channels).
        query, key, value = (t.transpose(1, 2) for t in (query, key, value))
        out = self.attention(query, key, value, causal=causal, window_size=window)
        # flash-attn 4, and some builds of flash-attn 3, also return the log-sum-exp of the scores.
        if isinstance(out, tuple):
            out = out[0]
        return out.transpose(1, 2)


class MultiHeadCrossAttention(MultiHeadSelfAttention):
    """Multi Head Cross Attention Pytorch Layer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(
        self,
        x: PairTensor,
        shard_info: BipartiteGraphShardInfo,
        batch_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> Tensor:
        query = self.lin_q(x[1])
        key = self.lin_k(x[0])
        value = self.lin_v(x[0])

        shard_sizes = (shard_info.src_nodes, shard_info.dst_nodes)

        return self.attention_computation(query, key, value, shard_sizes, batch_size, model_comm_group)

    def forward_band(self, x: PairTensor, band: NeighbourhoodBand) -> Tensor:
        """Cross attention for one band of queries.

        Parameters
        ----------
        x : PairTensor
            Inputs of the band's key points and query points, ``(batch, points, embed_dim)`` each.
        band : NeighbourhoodBand
            The band.

        Returns
        -------
        Tensor
            ``(batch, band query points, embed_dim)``.
        """
        return self.attend_band(self.lin_q(x[1]), self.lin_k(x[0]), self.lin_v(x[0]), band)


class PointwiseMultiHeadCrossAttention(nn.Module):
    """Attend over source tokens independently at each hidden node."""

    def __init__(
        self,
        num_heads: int,
        embed_dim: int,
        layer_kernels: DotDict,
        attn_channels: Optional[int] = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn_channels = embed_dim if attn_channels is None else attn_channels
        if self.attn_channels % num_heads != 0:
            raise ValueError(
                f"attn_channels ({self.attn_channels}) must be divisible by number of heads ({num_heads}).",
            )

        self.num_heads = num_heads
        self.head_dim = self.attn_channels // num_heads
        self.dropout_p = dropout_p
        self.qk_norm = qk_norm

        linear = layer_kernels.Linear
        self.lin_q = linear(embed_dim, self.attn_channels, bias=qkv_bias)
        self.lin_k = linear(embed_dim, self.attn_channels, bias=qkv_bias)
        self.lin_v = linear(embed_dim, self.attn_channels, bias=qkv_bias)
        self.projection = linear(self.attn_channels, embed_dim, bias=True)

        if qk_norm:
            self.q_norm = layer_kernels.QueryNorm(self.head_dim)
            self.k_norm = layer_kernels.KeyNorm(self.head_dim)

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        """Apply cross-attention over source tokens at each hidden node."""
        query = einops.rearrange(self.lin_q(query), "grid (heads vars) -> grid heads vars", heads=self.num_heads)
        key, value = (
            einops.rearrange(tensor, "grid sources (heads vars) -> grid heads sources vars", heads=self.num_heads)
            for tensor in (self.lin_k(key), self.lin_v(value))
        )

        if self.qk_norm:
            query = self.q_norm(query)
            key = self.k_norm(key)

        # Score each source against the node's query: (g,h,s,v) @ (g,h,v,1) -> (g,h,s)
        scores = (key @ query.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.head_dim)
        # Turn the scores into weights over the sources that sum to 1 at each node and head.
        weights = nn.functional.dropout(scores.softmax(dim=-1), p=self.dropout_p, training=self.training)
        # Weighted average of the source values: (g,h,1,s) @ (g,h,s,v) -> (g,h,v)
        output = (weights.unsqueeze(-2) @ value).squeeze(-2)
        return self.projection(einops.rearrange(output, "grid heads vars -> grid (heads vars)"))
