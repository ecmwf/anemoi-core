# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# Temporal variogram score of order p (Scheuerer & Hamill, 2015), per grid point and variable,
# over the T output steps of one model call:
#
#   VS_p = sum_{i<j} w_ij * ( |y_i - y_j|^p - E_F |X_i - X_j|^p )^2
#
# With M members, o_ij = |y_i - y_j|^p and v_ij^m = |x_i^m - x_j^m|^p:
#
#   plain: sum_{i<j} w_ij * ( o_ij - (1/M) sum_m v_ij^m )^2
#   fair:  sum_{i<j} w_ij * [ o_ij^2 - (2/M) o_ij sum_m v_ij^m + 1/(M(M-1)) sum_{m!=m'} v_ij^m v_ij^m' ]
#
# w_ij depends on the lag j - i and is normalised to sum to one.
# The score ignores constant shifts over time, so combine it with a marginal score such as CRPS.

from typing import Literal

import torch
from torch.distributed.distributed_c10d import ProcessGroup
from torch.utils.checkpoint import checkpoint

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources.base import Source
from anemoi.models.data.utils import apply_pairwise
from anemoi.training.losses.base import BaseLoss, Squash_mode
from anemoi.training.utils.enums import TensorDim

LagWeighting = Literal["uniform", "inverse_lag"]


class TemporalVariogramScoreLoss(BaseLoss):
    """Variogram score over pairs of output steps, at each grid point and variable.

    Promotes temporal coherence of the ensemble forecast but ignores constant shifts over time, so it must
    be combined with a marginal loss such as CRPS. Pairs of steps further apart than ``max_lag`` are skipped,
    and each pair is weighted uniformly or by the inverse of its lag.
    """

    def __init__(
        self,
        p: float = 0.5,
        fair: bool = True,
        lag_weighting: LagWeighting = "uniform",
        max_lag: int | None = None,
        pair_chunk_size: int | None = None,
        ignore_nans: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        super().__init__(ignore_nans=ignore_nans)
        if p <= 0.0:
            msg = f"p must be strictly positive, got {p}."
            raise ValueError(msg)
        if lag_weighting not in ("uniform", "inverse_lag"):
            msg = f"Unknown lag_weighting {lag_weighting!r}. Expected 'uniform' or 'inverse_lag'."
            raise ValueError(msg)
        if max_lag is not None and max_lag < 1:
            msg = f"max_lag must be at least 1, got {max_lag}."
            raise ValueError(msg)
        if pair_chunk_size is not None and pair_chunk_size < 1:
            msg = f"pair_chunk_size must be at least 1, got {pair_chunk_size}."
            raise ValueError(msg)
        self.p = p
        self.fair = fair
        self.lag_weighting = lag_weighting
        self.max_lag = max_lag
        self.pair_chunk_size = pair_chunk_size

    @property
    def name(self) -> str:
        prefix = "f" if self.fair else ""
        return f"{prefix}variogram_score_time_p{self.p:g}"

    @property
    def scores_across_time(self) -> bool:
        return True

    def _pairs(
        self,
        num_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step indices (i, j) with i < j and their normalised weights w_ij."""
        i, j = torch.triu_indices(num_steps, num_steps, offset=1, device=device)
        lag = j - i
        if self.max_lag is not None:
            keep = lag <= self.max_lag
            i, j, lag = i[keep], j[keep], lag[keep]
        weights = 1.0 / lag.to(dtype) if self.lag_weighting == "inverse_lag" else torch.ones_like(lag, dtype=dtype)
        return i, j, weights / weights.sum()

    def _abs_pow(self, d: torch.Tensor) -> torch.Tensor:
        """|d|^p with a zero gradient at d = 0, where the plain power gives NaN for p < 1."""
        a = d.abs()
        nonzero = a > 0
        return torch.where(nonzero, torch.where(nonzero, a, 1.0).pow(self.p), 0.0)

    def _variogram_score(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        weights: torch.Tensor,
        pair_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """Pair-weighted variogram score, shape (batch, 1, 1, grid, variables)."""
        M = pred.shape[2]  # noqa: N806
        o = self._abs_pow(target[:, i] - target[:, j])  # o_ij, (batch, pairs, 1, grid, variables)
        v = self._abs_pow(pred[:, i] - pred[:, j])  # v_ij^m, (batch, pairs, members, grid, variables)

        v_mean = v.mean(dim=2, keepdim=True)  # (1/M) sum_m v^m, the estimate of E = E_F |X_i - X_j|^p
        if self.fair:
            # (o - E)^2 = o^2 - 2 o E + E^2, with E^2 estimated without bias by 1/(M(M-1)) sum_{m!=m'} v^m v^m'.
            # sum_{m!=m'} v^m v^m' = (sum_m v^m)^2 - sum_m (v^m)^2.
            cross = (v.sum(dim=2, keepdim=True).square() - v.square().sum(dim=2, keepdim=True)) / (M * (M - 1))
            pair_score = o.square() - 2.0 * o * v_mean + cross
        else:
            pair_score = (o - v_mean).square()

        if pair_valid is not None:
            pair_score = torch.where(pair_valid, pair_score, 0.0)  # Pairs that touch a NaN step contribute nothing.

        return (weights.view(1, -1, 1, 1, 1) * pair_score).sum(dim=1, keepdim=True)

    def _chunked_variogram_score(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        weights: torch.Tensor,
        pair_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """Variogram score summed over chunks of pairs, each recomputed in the backward pass to bound memory."""
        size = self.pair_chunk_size or len(i)
        score = 0.0
        for start in range(0, len(i), size):
            chunk = slice(start, start + size)
            chunk_valid = None if pair_valid is None else pair_valid[:, chunk]
            args = (pred, target, i[chunk], j[chunk], weights[chunk], chunk_valid)
            if torch.is_grad_enabled() and size < len(i):
                score = score + checkpoint(self._variogram_score, *args, use_reentrant=False)
            else:
                score = score + self._variogram_score(*args)
        return score

    def forward(self, pred: Source, target: Source, squash: bool = True, **kwargs) -> torch.Tensor:
        return apply_pairwise(pred, target, self._evaluate_loss_tensor, squash=squash, **kwargs)

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        layout = layout.normalized(pred.ndim)
        if layout.pattern != "batch time ensemble grid variables" or target.shape[2] != 1:
            msg = (
                "TemporalVariogramScoreLoss expects (batch, time, ensemble, grid, variables) tensors "
                f"with a singleton target ensemble, got {tuple(pred.shape)} and {tuple(target.shape)}."
            )
            raise ValueError(msg)
        num_steps, num_members = pred.shape[1], pred.shape[2]
        if num_steps < 2:
            msg = f"TemporalVariogramScoreLoss needs at least two output steps, got {num_steps}."
            raise ValueError(msg)
        if self.fair and num_members < 2:
            msg = "The fair variogram score needs at least two members; set fair=False for one member."
            raise ValueError(msg)

        i, j, weights = self._pairs(num_steps, pred.device, pred.dtype)

        pair_valid = None
        if self.ignore_nans:
            valid = torch.isfinite(target) & torch.isfinite(pred).all(dim=2, keepdim=True)
            pred = pred.masked_fill(~valid, 0.0)
            target = target.masked_fill(~valid, 0.0)
            pair_valid = valid[:, i] & valid[:, j]

        score = self._chunked_variogram_score(pred, target, i, j, weights, pair_valid)

        # Time scalers are dropped: the score has no time axis left.
        scaler = self.scaler.without_by_dim(TensorDim.TIME)
        if without_scalers:
            scaler = scaler.without(without_scalers)
        score = scaler.scale_iteratively(
            score,
            subset_indices=scaler_indices,
            layout=layout,
            grid_shard_slice=grid_shard_slice,
        )
        return self.reduce(
            score,
            layout=layout,
            squash=squash,
            squash_mode=squash_mode,
            group=group if grid_shard_slice is not None else None,
        )
