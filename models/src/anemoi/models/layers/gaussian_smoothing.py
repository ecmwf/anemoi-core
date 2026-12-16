# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Gaussian smoothing over a fixed neighbour list.

    y[n] = sum_k w[n, k] * x[idx[n, k]] / sum_k w[n, k],   w[n, k] = exp(-d[n, k]**2 / (2 * sigma**2))

``d`` is the great-circle distance to the neighbour, computed from the unit vectors of the points
in the forward and the backward pass. No weights are stored, so one neighbour list
(:class:`anemoi.models.layers.graph_provider.NeighbourListProvider`) serves any ``sigma``.

Backends: ``"triton"`` (:mod:`anemoi.models.triton.gaussian_smoothing`, GPU only) and ``"torch"``,
which runs on any device, in bands of rows to limit the memory.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from anemoi.models.layers.projection_backend import (
    PROJECTION_BACKENDS,
    ProjectionBackend,
    accumulation_dtype,
    check_triton_backend,
)

# Neighbour values gathered at once by the eager torch backend; bounds its extra memory.
_TORCH_GATHER_ELEMENTS = 2**26


def squared_neighbour_distances(
    unit_vectors: Tensor, neighbours: Tensor, points: slice | Tensor, dtype: torch.dtype
) -> Tensor:
    """Squared great-circle distances in radians from each point in ``points`` to its neighbours."""
    return _squared_angles(unit_vectors[points], unit_vectors[neighbours[points].long()], dtype)


def _squared_angles(here: Tensor, there: Tensor, dtype: torch.dtype) -> Tensor:
    """Squared great-circle distances from ``here`` (n, 3) to ``there`` (n, k, 3)."""
    chord = (there.to(dtype) - here.to(dtype)[:, None, :]).square().sum(dim=-1).sqrt()
    angle = 2.0 * torch.asin(torch.clamp(chord * 0.5, max=1.0))
    return angle * angle


def _normalised_weights(
    unit_vectors: Tensor, neighbours: Tensor, points: slice, sigma: float, dtype: torch.dtype
) -> Tensor:
    """Gaussian weights of each point's neighbours, normalised to sum to one."""
    weights = torch.exp(-squared_neighbour_distances(unit_vectors, neighbours, points, dtype) / (2.0 * sigma**2))
    return weights / weights.sum(dim=1, keepdim=True)


def _rows_per_band(batch: int, num_neighbours: int, channels: int, num_points: int) -> int:
    return max(1, min(num_points, _TORCH_GATHER_ELEMENTS // max(1, batch * num_neighbours * channels)))


class _TorchGaussianSmoothing(torch.autograd.Function):
    """Eager torch backend, in bands of rows to bound the memory."""

    @staticmethod
    def forward(ctx, x: Tensor, neighbours: Tensor, unit_vectors: Tensor, sigma: float) -> Tensor:
        batch, num_points, channels = x.shape
        acc_dtype = accumulation_dtype(x.dtype)
        rows = _rows_per_band(batch, neighbours.shape[1], channels, num_points)
        out = torch.empty_like(x)
        for start in range(0, num_points, rows):
            band = slice(start, start + rows)
            weights = _normalised_weights(unit_vectors, neighbours, band, sigma, acc_dtype)
            gathered = x[:, neighbours[band].long()].to(acc_dtype)  # (batch, band rows, neighbours, channels)
            out[:, band] = torch.einsum("rk,brkc->brc", weights, gathered).to(x.dtype)
        ctx.save_for_backward(neighbours, unit_vectors)
        ctx.sigma = sigma
        ctx.shape = x.shape
        ctx.dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor) -> tuple[Tensor, None, None, None]:
        neighbours, unit_vectors = ctx.saved_tensors
        batch, num_points, channels = ctx.shape
        acc_dtype = accumulation_dtype(ctx.dtype)
        rows = _rows_per_band(batch, neighbours.shape[1], channels, num_points)
        grad_x = torch.zeros(ctx.shape, dtype=acc_dtype, device=grad_out.device)
        for start in range(0, num_points, rows):
            band = slice(start, start + rows)
            weights = _normalised_weights(unit_vectors, neighbours, band, ctx.sigma, acc_dtype)
            sent = weights[None, :, :, None] * grad_out[:, band, None, :].to(acc_dtype)
            grad_x.index_add_(1, neighbours[band].long().reshape(-1), sent.flatten(1, 2))
        return grad_x.to(ctx.dtype), None, None, None


def gaussian_smooth(
    x: Tensor,
    neighbours: Tensor,
    unit_vectors: Tensor,
    sigma: float,
    backend: ProjectionBackend = "triton",
    reverse_neighbours: Callable[[], tuple[Tensor, Tensor]] | None = None,
) -> Tensor:
    """Smooth ``x`` with a Gaussian of width ``sigma`` over each point's neighbours.

    Parameters
    ----------
    x : Tensor
        Field of shape ``(..., num_points, channels)``.
    neighbours : Tensor
        Neighbours of each point, shape ``(num_points, num_neighbours)``, integer.
    unit_vectors : Tensor
        Position of each point on the unit sphere, shape ``(num_points, 3)``.
    sigma : float
        Width of the Gaussian, in radians.
    backend : str
        ``"triton"`` (GPU) or ``"torch"`` (any device).
    reverse_neighbours : Callable, optional
        For the triton backend: returns the reverse neighbour table for the backward pass, see
        :meth:`~anemoi.models.layers.graph_provider.NeighbourListProvider.get_reverse_neighbours`.
        If not given, the backward pass makes the table again on every call.

    Returns
    -------
    Tensor
        The smoothed field, with the shape and dtype of ``x``.

    Raises
    ------
    RuntimeError
        If the backend is ``"triton"`` and ``x`` is not on a GPU, or Triton is not installed.
    """
    if backend not in PROJECTION_BACKENDS:
        raise ValueError(f"Gaussian smoothing backend must be one of {PROJECTION_BACKENDS}, got '{backend}'.")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")
    num_points = neighbours.shape[0]
    if x.shape[-2] != num_points or unit_vectors.shape != (num_points, 3):
        raise ValueError(
            f"Expected a field of {num_points} points and unit vectors of shape ({num_points}, 3), "
            f"got a field of shape {tuple(x.shape)} and unit vectors of shape {tuple(unit_vectors.shape)}."
        )

    shape = x.shape
    # Explicit sizes so that a field with zero channels reshapes too.
    flat = x.reshape(math.prod(shape[:-2]), shape[-2], shape[-1]).contiguous()
    if backend == "triton":
        check_triton_backend(x, "Gaussian smoothing")
        from anemoi.models.triton.gaussian_smoothing import gaussian_smooth_triton

        if reverse_neighbours is None:

            def reverse_neighbours() -> tuple[Tensor, Tensor]:
                from anemoi.models.layers.graph_provider import transpose_table

                readers, _, counts = transpose_table(neighbours, num_points)
                return readers, counts

        out = gaussian_smooth_triton(flat, neighbours, unit_vectors, float(sigma), reverse_neighbours)
    else:
        out = _TorchGaussianSmoothing.apply(flat, neighbours, unit_vectors, float(sigma))
    return out.reshape(shape)
