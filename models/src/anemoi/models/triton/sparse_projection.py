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
The kernel is in :mod:`anemoi.models.triton.neighbour_sum`. It stops at each row's length, so the
padding is never read. Uneven rows cost no extra work, and a NaN in the input only reaches the
rows that hold it, as with ``torch.sparse.mm``.

The backward pass is the same sum over the transposed table
(:meth:`~anemoi.models.layers.graph_provider.ProjectionGraphProvider.get_transposed_table`), so
it needs no atomic adds and no float32 copy of the gradient, and it gives the same gradients on
every run.
"""

from collections.abc import Callable

import torch

from anemoi.models.triton.neighbour_sum import NeighbourWeights, Tile, neighbour_sum, tile_for

Table = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

# Tiles by GPU generation (major compute capability), for narrow tables such as interpolation from
# a coarser grid, and for wide ones. Ampere: tuned on an A100. Hopper: swept on a GH200 on O96 <-> O320
# projections and an O320 table of 128 neighbours, best mean over 32, 100 and 256 channels.
# The number of pipeline stages made no difference.
_SHORT_ROWS_WIDTH = 32
_SHORT_ROWS_TILES = {
    8: Tile(points=16, neighbours=4, channels=128, warps=2, stages=3),
    9: Tile(points=32, neighbours=1, channels=64, warps=1, stages=1),
}
_WIDE_ROWS_TILES = {
    8: Tile(points=8, neighbours=8, channels=128, warps=2, stages=3),
    9: Tile(points=2, neighbours=16, channels=64, warps=1, stages=1),
}


def _project(x: torch.Tensor, table: Table) -> torch.Tensor:
    neighbours, weights, row_lengths = table
    tiles = _SHORT_ROWS_TILES if neighbours.shape[1] <= _SHORT_ROWS_WIDTH else _WIDE_ROWS_TILES
    return neighbour_sum(
        x, neighbours, NeighbourWeights(weights=weights, row_lengths=row_lengths), tile_for(tiles, x.device)
    )


class SparseProjectionTriton(torch.autograd.Function):
    """Projection of a ``(batch, source points, channels)`` field."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, table: Table, transposed_table: Callable[[], Table]):
        ctx.transposed_table = transposed_table
        return _project(x, table)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return _project(grad_out, ctx.transposed_table()), None, None


def project_triton(x: torch.Tensor, table: Table, transposed_table: Callable[[], Table]) -> torch.Tensor:
    """Projection of a ``(batch, source points, channels)`` field.

    Used by :class:`anemoi.models.layers.sparse_projector.SparseProjector`.

    Parameters
    ----------
    x : torch.Tensor
        Field of shape ``(batch, sources, channels)``.
    table : tuple[Tensor, Tensor, Tensor]
        Source nodes, weights and row lengths of the padded table.
    transposed_table : Callable
        Returns the transposed table; called only in the backward pass.

    Returns
    -------
    torch.Tensor
        Field of shape ``(batch, targets, channels)``.
    """
    return SparseProjectionTriton.apply(x, table, transposed_table)
