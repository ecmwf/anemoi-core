# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Triton Gaussian smoothing over a neighbour list.

See :mod:`anemoi.models.layers.gaussian_smoothing` for the maths. The kernels are in
:mod:`anemoi.models.triton.neighbour_sum`. The forward kernel calculates the weights of a tile of
neighbours from the unit vectors and accumulates the weighted values; it also stores the per-point
weight sums for the backward pass. The backward kernel calculates the weights again.

Block sizes are fixed (tuned on an A100 at O320), so there is no autotuning.
"""

import torch

from anemoi.models.layers.projection_backend import accumulation_dtype
from anemoi.models.triton.neighbour_sum import NeighbourWeights, Tile, neighbour_sum_backward, neighbour_sum_forward

_FWD_TILE = Tile(points=8, neighbours=16, channels=128, warps=4)
_BWD_TILE = Tile(points=8, neighbours=4, channels=32, warps=4)


class GaussianSmoothingTriton(torch.autograd.Function):
    """Gaussian smoothing of a ``(batch, num_points, channels)`` field."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, neighbours: torch.Tensor, unit_vectors: torch.Tensor, sigma: float):
        acc_dtype = accumulation_dtype(x.dtype)
        x = x.contiguous()
        neighbours = neighbours.contiguous()
        weights = NeighbourWeights(
            unit_vectors=unit_vectors.contiguous(),
            scale=torch.full((1,), 1.0 / (2.0 * sigma**2), dtype=acc_dtype, device=x.device),
            totals=torch.empty(x.shape[1], dtype=acc_dtype, device=x.device),
        )
        out = neighbour_sum_forward(x, neighbours, weights, _FWD_TILE)
        ctx.save_for_backward(neighbours, weights.unit_vectors, weights.scale, weights.totals)
        ctx.dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        neighbours, unit_vectors, scale, totals = ctx.saved_tensors
        weights = NeighbourWeights(unit_vectors=unit_vectors, scale=scale, totals=totals)
        grad_x = neighbour_sum_backward(grad_out, neighbours, weights, neighbours.shape[0], ctx.dtype, _BWD_TILE)
        return grad_x, None, None, None


def gaussian_smooth_triton(
    x: torch.Tensor, neighbours: torch.Tensor, unit_vectors: torch.Tensor, sigma: float
) -> torch.Tensor:
    """See :func:`anemoi.models.layers.gaussian_smoothing.gaussian_smooth`."""
    return GaussianSmoothingTriton.apply(x, neighbours, unit_vectors, sigma)
