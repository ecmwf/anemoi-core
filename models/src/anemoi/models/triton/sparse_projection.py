# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Triton sparse projection stored as a padded table.

    y[t] = sum_k w[t, k] * x[idx[t, k]],   k < length[t]

with the table from :meth:`anemoi.models.layers.graph_provider.ProjectionGraphProvider.get_table`.
The kernels are in :mod:`anemoi.models.triton.neighbour_sum`. They stop at each row's length, so
the padding is never read. Uneven rows cost no extra work, and a NaN in the input only reaches the
rows that hold it, as with ``torch.sparse.mm``.

Block sizes are fixed (tuned on an A100).
"""

import torch

from anemoi.models.triton.neighbour_sum import (
    NeighbourWeights,
    Tile,
    block_size,
    neighbour_sum_backward,
    neighbour_sum_forward,
)

# Forward tiles: one for wide tables, one for narrow ones such as interpolation from a coarser grid.
# The neighbour block is the largest one; narrower tables use a smaller power of two.
_FWD_TILE = Tile(points=8, neighbours=8, channels=128, warps=2)
_FWD_SHORT_ROWS_TILE = Tile(points=16, neighbours=4, channels=128, warps=2)
_SHORT_ROWS_WIDTH = 32
_BWD_TILE = Tile(points=8, neighbours=4, channels=32, warps=4)


def _fit_to_table(tile: Tile, num_neighbours: int) -> Tile:
    return tile._replace(neighbours=block_size(num_neighbours, tile.neighbours))


class SparseProjectionTriton(torch.autograd.Function):
    """Projection of a ``(batch, source points, channels)`` field."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, neighbours: torch.Tensor, weights: torch.Tensor, row_lengths: torch.Tensor):
        x = x.contiguous()
        neighbours = neighbours.contiguous()
        table_weights = NeighbourWeights(weights=weights.contiguous(), row_lengths=row_lengths.contiguous())
        num_neighbours = neighbours.shape[1]
        tile = _FWD_SHORT_ROWS_TILE if num_neighbours <= _SHORT_ROWS_WIDTH else _FWD_TILE
        out = neighbour_sum_forward(x, neighbours, table_weights, _fit_to_table(tile, num_neighbours))
        ctx.save_for_backward(neighbours, table_weights.weights, table_weights.row_lengths)
        ctx.num_sources = x.shape[1]
        ctx.dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        neighbours, weights, row_lengths = ctx.saved_tensors
        grad_x = neighbour_sum_backward(
            grad_out,
            neighbours,
            NeighbourWeights(weights=weights, row_lengths=row_lengths),
            ctx.num_sources,
            ctx.dtype,
            _fit_to_table(_BWD_TILE, neighbours.shape[1]),
        )
        return grad_x, None, None, None


def project_triton(
    x: torch.Tensor, neighbours: torch.Tensor, weights: torch.Tensor, row_lengths: torch.Tensor
) -> torch.Tensor:
    """Projection of a ``(batch, source points, channels)`` field.

    Used by :class:`anemoi.models.layers.sparse_projector.SparseProjector`.
    """
    return SparseProjectionTriton.apply(x, neighbours, weights, row_lengths)
