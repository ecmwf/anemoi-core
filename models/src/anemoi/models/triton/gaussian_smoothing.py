# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Triton Gaussian smoothing over a neighbour list.

See :mod:`anemoi.models.layers.gaussian_smoothing` for the maths. The kernel is in
:mod:`anemoi.models.triton.neighbour_sum`. The forward pass calculates the weights of a tile of
neighbours from the unit vectors and accumulates the weighted values; it also stores the per-point
weight sums. The backward pass is the sum over the reverse neighbour table
(:meth:`~anemoi.models.layers.graph_provider.NeighbourListProvider.get_reverse_neighbours`), with
the weights calculated again and divided by the sums of the forward pass. It needs no atomic adds
and no float32 copy of the gradient, and it gives the same gradients on every run.
"""

from collections.abc import Callable

import torch

from anemoi.models.layers.projection_backend import accumulation_dtype
from anemoi.models.triton.neighbour_sum import NeighbourWeights, Tile, neighbour_sum, tile_for

# Tiles by GPU generation (major compute capability). Ampere: tuned on an A100 at O320. Hopper: swept
# on a GH200 at O320 with 128 neighbours, best mean over 32, 100 and 256 channels. The number of
# pipeline stages made no difference.
_FORWARD_TILES = {
    8: Tile(points=8, neighbours=16, channels=128, warps=4, stages=3),
    9: Tile(points=2, neighbours=16, channels=128, warps=1, stages=1),
}
_BACKWARD_TILES = {
    8: Tile(points=8, neighbours=16, channels=128, warps=4, stages=3),
    9: Tile(points=2, neighbours=16, channels=64, warps=1, stages=1),
}


class GaussianSmoothingTriton(torch.autograd.Function):
    """Gaussian smoothing of a ``(batch, num_points, channels)`` field."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        neighbours: torch.Tensor,
        unit_vectors: torch.Tensor,
        sigma: float,
        reverse_neighbours: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    ):
        acc_dtype = accumulation_dtype(x.dtype)
        weights = NeighbourWeights(
            unit_vectors=unit_vectors.contiguous(),
            scale=torch.full((1,), 1.0 / (2.0 * sigma**2), dtype=acc_dtype, device=x.device),
            totals=torch.empty(x.shape[1], dtype=acc_dtype, device=x.device),
        )
        out = neighbour_sum(x, neighbours.contiguous(), weights, tile_for(_FORWARD_TILES, x.device))
        ctx.save_for_backward(weights.unit_vectors, weights.scale, weights.totals)
        ctx.reverse_neighbours = reverse_neighbours
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        unit_vectors, scale, totals = ctx.saved_tensors
        readers, counts = ctx.reverse_neighbours()
        weights = NeighbourWeights(row_lengths=counts, unit_vectors=unit_vectors, scale=scale, totals=totals)
        grad_x = neighbour_sum(grad_out, readers, weights, tile_for(_BACKWARD_TILES, grad_out.device))
        return grad_x, None, None, None, None


def gaussian_smooth_triton(
    x: torch.Tensor,
    neighbours: torch.Tensor,
    unit_vectors: torch.Tensor,
    sigma: float,
    reverse_neighbours: Callable[[], tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """See :func:`anemoi.models.layers.gaussian_smoothing.gaussian_smooth`.

    ``reverse_neighbours`` returns the reverse neighbour table and is called only in the backward pass.
    """
    return GaussianSmoothingTriton.apply(x, neighbours, unit_vectors, sigma, reverse_neighbours)
