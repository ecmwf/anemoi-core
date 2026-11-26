# (C) Copyright 2024- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import TYPE_CHECKING

import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.data import TensorLayout
from anemoi.training.losses.base import Squash_mode
from anemoi.training.losses.mse import MSELoss

if TYPE_CHECKING:
    from anemoi.models.data import Source

LOGGER = logging.getLogger(__name__)


class NaNAwareMSELoss(MSELoss):
    """MSE loss with density-weighted NaN handling (ported from feat/testeos).

    On a gridded target, missing (NaN) targets are left out and each variable is rescaled by
    ``num_grid_points / num_valid_points``, per sample, output step and member. With unit-sum
    node weights the loss of a variable is then the (node-weighted) mean squared error over its
    observed points, so a variable observed at 1 % of the grid weighs as much as a complete one.
    The plain ``MSELoss`` with ``ignore_nans`` sums over the observed points instead, which scales
    each variable by its coverage.

    Tabular targets are passed to ``MSELoss``, which already averages over the observations that
    exist.
    """

    name: str = "nan_aware_mse"

    def __init__(self, ignore_nans: bool = False) -> None:
        super().__init__(ignore_nans=ignore_nans)
        # The density weights count NaNs over the full grid; per-shard counts would be wrong,
        # so the loss is computed on the gathered grid.
        self.supports_sharding = False

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        valid_counts: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Calculate the density-weighted MSE of one gridded or tabular tensor.

        Parameters
        ----------
        pred : torch.Tensor
            Prediction tensor in ``layout``.
        target : torch.Tensor
            Target tensor in ``layout``; NaN marks a missing target.
        layout : TensorLayout
            Layout describing the logical axes of pred / target.
        squash : bool, optional
            Reduce the variable dimension, by default True.
        scaler_indices : tuple[int, ...], optional
            Indices to subset the calculated scaler with, by default None.
        without_scalers : list[str] | list[int] | None, optional
            Scalers to exclude, by name or dimension. By default None.
        grid_shard_slice : slice, optional
            Slice of the grid if the tensors come sharded, by default None.
        group : ProcessGroup, optional
            Distributed group to reduce over, by default None.
        squash_mode : {"avg", "sum"}, optional
            Reduction mode for the variable dimension, by default ``"avg"``.
        valid_counts : torch.Tensor, optional
            Tabular observations only: per-variable observation counts, see :meth:`BaseLoss.reduce`.
        **kwargs
            Passed on to ``MSELoss`` for tabular tensors.

        Returns
        -------
        torch.Tensor
            Weighted loss.
        """
        if not layout.has_axis("time"):
            return super()._forward_impl(
                pred,
                target,
                layout,
                squash=squash,
                scaler_indices=scaler_indices,
                without_scalers=without_scalers,
                grid_shard_slice=grid_shard_slice,
                group=group,
                squash_mode=squash_mode,
                valid_counts=valid_counts,
                **kwargs,
            )

        is_sharded = grid_shard_slice is not None
        grid = layout.grid

        # Density weights are target-driven: only target NaNs count.
        nan_mask = torch.isnan(target)
        num_points = target.shape[grid]
        valid_points = (num_points - nan_mask.sum(dim=grid, keepdim=True)).clamp(min=1)
        density_weights = num_points / valid_points

        target = target.masked_fill(nan_mask, 0.0)
        pred = pred.masked_fill(nan_mask, 0.0)

        out = self.calculate_difference(pred, target) * density_weights
        out = self.scale(
            out,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=grid_shard_slice,
        )
        return self.reduce(
            out,
            layout=layout,
            squash=squash,
            group=group if is_sharded else None,
            squash_mode=squash_mode,
        )


class BandNaNAwareMSELoss(NaNAwareMSELoss):
    """NaNAwareMSELoss restricted to a latitude band (ported from feat/testeos).

    Targets outside ``lat_min <= latitude < lat_max`` are treated as missing, so the per-variable
    valid-count normalisation of :class:`NaNAwareMSELoss` runs over the band only and the result is
    the mean squared error over the band's valid observations (times the node weights). Use it as
    extra ``validation_metrics`` entries to follow NH / Tropics / SH skill separately. The latitudes
    come from the target's coordinates, so it works on gridded and tabular datasets. Missing targets
    are always ignored.

    A sample with no valid observation of a variable in the band contributes 0 for that variable
    (e.g. SH radiosonde variables at 06/18 UTC). The logged epoch mean is then lower than the mean
    over observed samples, but the same samples are empty in every run, so runs remain comparable.
    """

    name: str = "band_nan_aware_mse"

    def __init__(
        self,
        lat_min: float,
        lat_max: float,
        metric_keys: list[str] | None = None,
        ignore_nans: bool = True,
        **kwargs,
    ) -> None:
        """Initialise BandNaNAwareMSELoss.

        Parameters
        ----------
        lat_min, lat_max : float
            Band edges in degrees; ``lat_max >= 90`` includes the pole.
        metric_keys : list[str], optional
            As a validation metric, log only these metric keys: variable names listed in
            ``training.metrics`` (e.g. ``z_500``) or group keys (e.g. ``pl_t``, ``all``). Default:
            every metric range, like the other metrics.
        ignore_nans : bool, optional
            Accepted for config compatibility; the band masks targets with NaN, so NaNs are always ignored.
        **kwargs
            Ignored.
        """
        del ignore_nans, kwargs
        super().__init__(ignore_nans=True)
        if lat_min >= lat_max:
            msg = f"{self.__class__.__name__}: lat_min={lat_min} must be below lat_max={lat_max}."
            raise ValueError(msg)
        self.lat_min = float(lat_min)
        self.lat_max = float(lat_max)
        self.metric_keys = list(metric_keys) if metric_keys is not None else None

    def _band_mask(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Whether each point of ``(grid, 2)`` [lat, lon] radian coordinates lies in the band."""
        latitudes = torch.rad2deg(coordinates[:, 0].double())
        return (latitudes >= self.lat_min) & ((latitudes < self.lat_max) | (self.lat_max >= 90.0))

    def _mask_outside_band(self, values: torch.Tensor, coordinates: torch.Tensor, layout: TensorLayout) -> torch.Tensor:
        in_band = self._band_mask(coordinates).to(values.device)
        shape = [1] * values.ndim
        shape[layout.axis("grid", ndim=values.ndim)] = -1
        return values.masked_fill(~in_band.view(shape), torch.nan)

    def forward(self, pred: "Source", target: "Source", squash: bool = True, **kwargs) -> torch.Tensor:
        """NaN-aware MSE over the targets inside the latitude band.

        Parameters
        ----------
        pred : Source
            Prediction.
        target : Source
            Target; its coordinates locate the points.
        squash : bool, optional
            Reduce the variable dimension, by default True.
        **kwargs
            Passed to :class:`NaNAwareMSELoss`.

        Returns
        -------
        torch.Tensor
            Weighted loss.
        """
        if target.is_tabular:
            values = [
                self._mask_outside_band(sample, coordinates, target.layout)
                for sample, coordinates in zip(target.values, target.coordinates, strict=True)
            ]
        else:
            values = self._mask_outside_band(target.values, target.coordinates, target.layout)
        return super().forward(pred, target.clone(values=values), squash, **kwargs)

    def extra_repr(self) -> str:
        return f"lat_min={self.lat_min}, lat_max={self.lat_max}, metric_keys={self.metric_keys}"
