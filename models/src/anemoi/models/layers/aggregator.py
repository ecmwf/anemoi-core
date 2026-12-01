# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from abc import ABC
from abc import abstractmethod
from collections.abc import Mapping
from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch import Tensor
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.utils import model_is_distributed
from anemoi.models.layers.attention import PointwiseMultiHeadCrossAttention
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.layers.utils import maybe_checkpoint
from anemoi.utils.config import DotDict


def hidden_coverage(
    edge_index: Tensor,
    num_rows: int,
    shard_sizes: ShardSizes = None,
    model_comm_group: ProcessGroup | None = None,
) -> Tensor:
    """Which latent rows of this rank have at least one incoming edge.

    Parameters
    ----------
    edge_index : Tensor
        Encoder edges into the hidden mesh, ``(2, num_edges)``. Destination indices count rows of the whole
        latent (all ranks, batch and ensemble members included). They may be all the edges or only those
        into this rank's rows, as the graph providers return them under model sharding.
    num_rows : int
        Number of latent rows on this rank.
    shard_sizes : ShardSizes, optional
        Rows per rank the latent is sharded with; ``None`` when it is not sharded.
    model_comm_group : ProcessGroup, optional
        Model communication group the latent is sharded over.

    Returns
    -------
    Tensor
        Boolean mask of shape ``(num_rows,)``, sharded like the latent.
    """
    offset = 0
    if shard_sizes is not None and model_is_distributed(model_comm_group):
        rank = dist.get_rank(group=model_comm_group)
        assert shard_sizes[rank] == num_rows, f"Rank {rank} holds {num_rows} latent rows, shard sizes {shard_sizes}."
        offset = sum(shard_sizes[:rank])
    rows = edge_index[1] - offset
    # Edges into other ranks' rows go to a spare row that is dropped: a boolean index would sync with the host.
    rows = torch.where((rows >= 0) & (rows < num_rows), rows, num_rows)
    covered = torch.zeros(num_rows + 1, dtype=torch.bool, device=edge_index.device)
    covered[rows] = True
    return covered[:num_rows]


class BaseLatentAggregator(nn.Module, ABC):
    """Combine named dataset latents for the processor."""

    #: Whether the aggregator restricts each source to the hidden nodes its encoder edges reach. It then needs a
    #: coverage mask per source in ``forward`` (see :func:`hidden_coverage`). Only aggregators that implement it
    #: set it.
    mask_uncovered: bool = False

    def __init__(
        self,
        *,
        input_channels: int,
        source_channels: Mapping[str, int],
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        if input_channels <= 0:
            raise ValueError(f"{self.__class__.__name__}: input_channels must be positive, got {input_channels}.")

        if not source_channels:
            raise ValueError(f"{self.__class__.__name__}: At least one latent source is required.")

        self.input_channels = input_channels
        self.source_channels = dict(source_channels)
        self.source_names = tuple(source_channels)
        self.gradient_checkpointing = gradient_checkpointing

    @property
    @abstractmethod
    def hidden_dim(self) -> int:
        """Return the channel dimension of the aggregated latent tensor."""

    def forward(
        self,
        hidden_latent: Tensor,
        latents: Mapping[str, Tensor],
        coverage: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        """Aggregate dataset latents in configured source order.

        ``coverage`` maps each source to a boolean mask over the latent's leading dimensions: the hidden nodes
        the source's encoder edges reach. It is required when ``mask_uncovered`` is set and refused otherwise.
        """
        if hidden_latent.shape[-1] != self.input_channels:
            raise ValueError(
                f"Hidden latent must have {self.input_channels} channels, got {hidden_latent.shape[-1]}.",
            )
        if not latents:
            raise ValueError("At least one latent tensor is required.")

        unknown_sources = set(latents).difference(self.source_channels)
        if unknown_sources:
            raise ValueError(f"Unknown latent sources: {sorted(unknown_sources)}.")

        source_names = tuple(name for name in self.source_names if name in latents)
        source_latents = tuple(latents[name] for name in source_names)
        for source_name, latent in zip(source_names, source_latents, strict=True):
            expected_channels = self.source_channels[source_name]
            if latent.shape[-1] != expected_channels:
                raise ValueError(
                    f"Latent source '{source_name}' must have {expected_channels} channels, got {latent.shape[-1]}.",
                )
            if latent.shape[:-1] != hidden_latent.shape[:-1]:
                raise ValueError(
                    f"Latent source '{source_name}' and the hidden latent must have matching leading dimensions, "
                    f"got {latent.shape[:-1]} and {hidden_latent.shape[:-1]}.",
                )

        args = (hidden_latent, source_names, source_latents)
        source_coverage = self._source_coverage(hidden_latent, source_names, coverage)
        if source_coverage is not None:
            args += (source_coverage,)
        return maybe_checkpoint(self._forward, self.gradient_checkpointing, *args)

    def _source_coverage(
        self,
        hidden_latent: Tensor,
        source_names: Sequence[str],
        coverage: Mapping[str, Tensor] | None,
    ) -> tuple[Tensor, ...] | None:
        """The coverage masks of the active sources, in source order, checked; ``None`` without masking."""
        if not self.mask_uncovered:
            if coverage is not None:
                raise ValueError(f"{self.__class__.__name__} got coverage masks, but mask_uncovered is off.")
            return None
        if coverage is None:
            raise ValueError(
                f"{self.__class__.__name__} has mask_uncovered set and needs a coverage mask per source, "
                "which this model does not provide."
            )
        missing = [name for name in source_names if name not in coverage]
        if missing:
            raise ValueError(f"Missing coverage masks for latent sources {missing}.")
        for name in source_names:
            mask = coverage[name]
            if mask.dtype != torch.bool or mask.shape != hidden_latent.shape[:-1]:
                raise ValueError(
                    f"Coverage mask of '{name}' must be boolean with shape {tuple(hidden_latent.shape[:-1])}, "
                    f"got {mask.dtype} {tuple(mask.shape)}."
                )
        return tuple(coverage[name] for name in source_names)

    @abstractmethod
    def _forward(
        self,
        hidden_latent: Tensor,
        source_names: Sequence[str],
        source_latents: Sequence[Tensor],
    ) -> Tensor:
        """Aggregate dataset latents."""


class SumAggregator(BaseLatentAggregator):
    """Sum latents element-wise."""

    def __init__(self, *, input_channels: int, source_channels: Mapping[str, int]) -> None:
        super().__init__(input_channels=input_channels, source_channels=source_channels)
        self._hidden_dim = next(iter(self.source_channels.values()))
        if any(channels != self._hidden_dim for channels in self.source_channels.values()):
            raise ValueError(
                f"All latent sources must have the same channel dimension for {self.__class__.__name__}, "
                f"got {self.source_channels}.",
            )

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    def _forward(
        self,
        hidden_latent: Tensor,
        source_names: Sequence[str],
        source_latents: Sequence[Tensor],
    ) -> Tensor:
        if len(source_latents) == 1:
            return source_latents[0]
        return torch.stack(tuple(source_latents), dim=0).sum(dim=0)


class MeanAggregator(BaseLatentAggregator):
    """Average latents element-wise."""

    def __init__(self, *, input_channels: int, source_channels: Mapping[str, int]) -> None:
        super().__init__(input_channels=input_channels, source_channels=source_channels)
        self._hidden_dim = next(iter(self.source_channels.values()))
        if any(channels != self._hidden_dim for channels in self.source_channels.values()):
            raise ValueError(
                f"All latent sources must have the same channel dimension for {self.__class__.__name__}, "
                f"got {self.source_channels}.",
            )

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    def _forward(
        self,
        hidden_latent: Tensor,
        source_names: Sequence[str],
        source_latents: Sequence[Tensor],
    ) -> Tensor:
        if len(source_latents) == 1:
            return source_latents[0]
        return torch.stack(tuple(source_latents), dim=0).mean(dim=0)


class ConcatAggregator(BaseLatentAggregator):
    """Concatenate dataset latents in source order."""

    @property
    def hidden_dim(self) -> int:
        return sum(self.source_channels.values())

    def _forward(
        self,
        hidden_latent: Tensor,
        source_names: Sequence[str],
        source_latents: Sequence[Tensor],
    ) -> Tensor:
        if tuple(source_names) != self.source_names:
            missing_sources = set(self.source_names).difference(source_names)
            raise ValueError(
                f"{self.__class__.__name__} requires every configured latent source; "
                f"missing {sorted(missing_sources)}.",
            )
        return torch.cat(tuple(source_latents), dim=-1)


class PointwiseCrossAttentionAggregator(BaseLatentAggregator):
    """Fuse dataset latents with pointwise cross-attention over sources."""

    def __init__(
        self,
        *,
        input_channels: int,
        source_channels: Mapping[str, int],
        num_channels: int,
        num_heads: int,
        layer_kernels: DotDict | None = None,
        attn_channels: int | None = None,
        dropout_p: float = 0.0,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__(
            input_channels=input_channels,
            source_channels=source_channels,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.num_channels = num_channels
        self.layer_factory = load_layer_kernels(layer_kernels)
        self.hidden_projection = self.layer_factory.Linear(input_channels, num_channels)
        self.hidden_norm = self.layer_factory.LayerNorm(normalized_shape=num_channels)
        self.source_norm = self.layer_factory.LayerNorm(normalized_shape=num_channels)
        self.source_projections = nn.ModuleDict(
            {
                source_name: self.layer_factory.Linear(channels, num_channels)
                for source_name, channels in self.source_channels.items()
            },
        )
        self.source_embeddings = nn.ParameterDict(
            {source_name: nn.Parameter(0.02 * torch.randn(num_channels)) for source_name in self.source_names},
        )
        self.attention = PointwiseMultiHeadCrossAttention(
            num_heads=num_heads,
            embed_dim=num_channels,
            layer_kernels=self.layer_factory,
            attn_channels=attn_channels,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            dropout_p=dropout_p,
        )

    @property
    def hidden_dim(self) -> int:
        return self.num_channels

    def _forward(
        self,
        hidden_latent: Tensor,
        source_names: Sequence[str],
        source_latents: Sequence[Tensor],
    ) -> Tensor:
        projected_latents = tuple(
            self.source_projections[name](latent) for name, latent in zip(source_names, source_latents, strict=True)
        )
        values = self.source_norm(torch.stack(projected_latents, dim=-2))
        keys = values + torch.stack([self.source_embeddings[name] for name in source_names])
        residual = self.hidden_projection(hidden_latent)
        query = self.hidden_norm(residual)
        update = self.attention(query, keys, values)
        return residual + update


class GatedLatentFusion(nn.Module):
    """Gated residual block that folds an encoder latent into a running latent.

    Both tensors are node-aligned, so the block works pointwise: the two
    layer-normalised latents are concatenated and fed to a sigmoid gate and a
    two-layer MLP. The result is added to the running latent as a gated
    residual.

    Weights are shared across nodes; the parameter count depends only on
    ``hidden_dim`` and ``input_dim``.

    Parameters
    ----------
    hidden_dim : int
        Channels of the running latent and of the output.
    input_dim : int, optional
        Channels of the encoder latent. Defaults to ``hidden_dim``.
    value_init_scale : float, optional
        Scale the initial weights of the value MLP's output layer and zero its
        bias. ``0.0`` starts the block as an exact identity; the encoder then
        gets no gradient at first.

    ``forward`` takes an optional boolean ``covered`` mask over the nodes:
    nodes outside it keep ``latent`` exactly.
    """

    def __init__(self, hidden_dim: int, input_dim: int | None = None, value_init_scale: float | None = None) -> None:
        super().__init__()
        input_dim = hidden_dim if input_dim is None else input_dim
        if value_init_scale is not None and value_init_scale < 0:
            raise ValueError(f"value_init_scale must be non-negative, got {value_init_scale}.")
        # Separate norms: the running latent and a fresh encoder output have
        # different scales and distributions.
        self.norm_latent = nn.LayerNorm(hidden_dim)
        self.norm_input = nn.LayerNorm(input_dim)
        self.to_gate = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.to_value = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        if value_init_scale is not None:
            with torch.no_grad():
                self.to_value[-1].weight.mul_(value_init_scale)
                self.to_value[-1].bias.zero_()

    def forward(self, latent: Tensor, encoder_output: Tensor, covered: Tensor | None = None) -> Tensor:
        """Fold ``encoder_output`` (nodes, input_dim) into ``latent`` (nodes, hidden_dim), at ``covered`` nodes only."""
        combined = torch.cat([self.norm_latent(latent), self.norm_input(encoder_output)], dim=-1)
        gate = self.to_gate(combined)
        value = self.to_value(combined)
        if covered is None:
            return latent + gate * value
        # The update reads the running latent too, so zeroing the encoder output would not leave a node alone.
        # ``where`` keeps uncovered rows exactly (no -0.0, no NaN from a non-finite update) and passes them no
        # gradient through the update.
        return torch.where(covered.unsqueeze(-1), latent + gate * value, latent)


class GatedFusionAggregator(BaseLatentAggregator):
    """Fold auxiliary latents into the principal latent, one gated block per source.

    Auxiliary sources may be absent at call time and may differ in width; the
    output width is the principal source's. The merge order is shuffled in
    training and follows the configured order in eval.

    With ``mask_uncovered``, each auxiliary source changes only the hidden
    nodes its encoder edges reach (its coverage mask); every other node keeps
    the running latent exactly. The principal source is not masked.
    """

    def __init__(
        self,
        *,
        input_channels: int,
        source_channels: Mapping[str, int],
        principal_source: str | None = None,
        value_init_scale: float | None = None,
        mask_uncovered: bool = False,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__(
            input_channels=input_channels,
            source_channels=source_channels,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.mask_uncovered = mask_uncovered
        self.principal_source = principal_source if principal_source is not None else self.source_names[0]
        if self.principal_source not in self.source_channels:
            raise ValueError(
                f"{self.__class__.__name__}: principal_source {self.principal_source!r} "
                f"is not one of the latent sources {self.source_names}.",
            )
        self._hidden_dim = self.source_channels[self.principal_source]

        self.fusion = nn.ModuleDict(
            {
                name: GatedLatentFusion(
                    hidden_dim=self._hidden_dim,
                    input_dim=self.source_channels[name],
                    value_init_scale=value_init_scale,
                )
                for name in self.source_names
                if name != self.principal_source
            },
        )

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    def _forward(
        self,
        hidden_latent: Tensor,
        source_names: Sequence[str],
        source_latents: Sequence[Tensor],
        source_coverage: Sequence[Tensor] | None = None,
    ) -> Tensor:
        latents = dict(zip(source_names, source_latents, strict=True))
        coverage = dict(zip(source_names, source_coverage, strict=True)) if source_coverage is not None else {}
        if self.principal_source not in latents:
            raise ValueError(
                f"{self.__class__.__name__} requires the principal source {self.principal_source!r}; "
                f"got {sorted(latents)}.",
            )

        x_latent = latents[self.principal_source]
        remaining = [name for name in source_names if name != self.principal_source]
        if self.training:
            # torch RNG, not Python's ``random``: checkpointing restores the torch RNG state for the
            # recompute in backward, so the merge order matches the forward pass. The CPU generator,
            # which draws nothing for a single auxiliary source.
            remaining = [remaining[i] for i in torch.randperm(len(remaining)).tolist()]
        for name in remaining:
            x_latent = self.fusion[name](x_latent, latents[name], covered=coverage.get(name))
        return x_latent
