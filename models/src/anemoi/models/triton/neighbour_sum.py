# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Triton kernel for a weighted sum over a table of neighbours.

    y[t] = sum_k w[t, k] * x[idx[t, k]],   k < length[t]

The sparse projection (:mod:`anemoi.models.triton.sparse_projection`) and the Gaussian smoothing
(:mod:`anemoi.models.triton.gaussian_smoothing`) use this kernel, in the forward and in the
backward pass. The weights are of one of three kinds:

- Stored: the kernel reads ``w`` and the row lengths from a padded table.
- Gaussian: every row has all ``num_neighbours`` entries. The kernel calculates ``w`` from the
  unit vectors of the points and divides by the sum of the weights of the row. It stores these
  sums for the backward pass.
- Transposed Gaussian, for the backward pass of the smoothing: the table holds, for each point,
  the points that read it. The kernel calculates ``w`` as above and divides by the sum of the
  weights of the point that reads it.

The backward pass of a weighted sum is the weighted sum over the transposed table. Thus each
output is a sum in a fixed order, and results and gradients are the same on every run.

Accumulation is in float32 (float64 for float64 inputs). The block sizes come from a table per GPU
generation (:func:`tile_for`); there is no autotuning.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from anemoi.models.layers.projection_backend import accumulation_dtype
from anemoi.models.triton.utils import torch_dtype_to_triton

# Kinds of weights, see the module docstring.
STORED, GAUSSIAN, GAUSSIAN_TRANSPOSED = 0, 1, 2


class Tile(NamedTuple):
    """Block sizes, warps and pipeline stages of one kernel launch.

    ``neighbours`` and ``channels`` are the largest blocks: narrower tables and fields use the
    smallest power of two that holds them.
    """

    points: int
    neighbours: int
    channels: int
    warps: int
    stages: int


def block_size(size: int, largest: int, smallest: int = 1) -> int:
    """Power of two not smaller than ``size``, limited to ``[smallest, largest]``."""
    return min(largest, max(smallest, triton.next_power_of_2(size)))


def tile_for(tiles: dict[int, Tile], device: torch.device) -> Tile:
    """Tile for the GPU generation of ``device``.

    ``tiles`` maps the major compute capability (8: Ampere, 9: Hopper) to a tile. A GPU older than
    the oldest generation in ``tiles`` uses the oldest tile, and a GPU newer than the newest one
    uses the newest tile. Between them, a GPU uses the tile of the newest generation that is not
    newer than it.
    """
    known = sorted(tiles)
    major = min(max(torch.cuda.get_device_capability(device)[0], known[0]), known[-1])
    return tiles[max(m for m in known if m <= major)]


@triton.jit
def _load_unit_vectors(unit_vectors_ptr, points, mask, ACC: tl.constexpr):
    """x, y and z of the unit vectors of ``points``."""
    ux = tl.load(unit_vectors_ptr + points * 3 + 0, mask=mask, other=0.0).to(ACC)
    uy = tl.load(unit_vectors_ptr + points * 3 + 1, mask=mask, other=0.0).to(ACC)
    uz = tl.load(unit_vectors_ptr + points * 3 + 2, mask=mask, other=0.0).to(ACC)
    return ux, uy, uz


@triton.jit
def _gaussian_weights(unit_vectors_ptr, neighbour, tile_mask, px, py, pz, scale, ACC: tl.constexpr):
    """Unnormalised Gaussian weights of a tile of neighbours; ``scale`` is ``1 / (2 * sigma**2)``.

    The weight depends only on the distance, so it is the same in both directions, to the last bit.
    """
    nx, ny, nz = _load_unit_vectors(unit_vectors_ptr, neighbour, tile_mask, ACC)
    dx = nx - px[:, None]
    dy = ny - py[:, None]
    dz = nz - pz[:, None]
    chord = tl.sqrt(dx * dx + dy * dy + dz * dz)
    angle = 2.0 * libdevice.asin(tl.minimum(chord * 0.5, 1.0))
    return tl.where(tile_mask, tl.exp(-angle * angle * scale), 0.0)


@triton.jit
def _tile_mask(point_mask, ks, lengths, num_neighbours, WEIGHTS: tl.constexpr):
    """Mask of the stored entries in a tile. Every Gaussian row has all ``num_neighbours`` entries."""
    if WEIGHTS == 1:
        mask = point_mask[:, None] & (ks < num_neighbours)[None, :]
    else:
        mask = point_mask[:, None] & (ks[None, :] < lengths[:, None])
    return mask


@triton.jit
def _neighbour_sum(
    x_ptr,
    out_ptr,
    neighbours_ptr,
    weights_ptr,
    lengths_ptr,
    unit_vectors_ptr,
    scale_ptr,
    totals_ptr,
    num_sources,
    num_targets,
    channels,
    num_neighbours,
    WEIGHTS: tl.constexpr,
    ACC: tl.constexpr,
    BLOCK_POINTS: tl.constexpr,
    BLOCK_NEIGHBOURS: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
):
    points = (tl.program_id(0) * BLOCK_POINTS + tl.arange(0, BLOCK_POINTS)).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    field = tl.program_id(2).to(tl.int64)
    # Start of this field in the input and the output.
    x_field = x_ptr + field * num_sources * channels
    out_field = out_ptr + field * num_targets * channels
    point_mask = points < num_targets
    col_mask = cols < channels
    if WEIGHTS == 1:
        lengths = None
        longest = num_neighbours
    else:
        lengths = tl.load(lengths_ptr + points, mask=point_mask, other=0)
        longest = tl.max(lengths, axis=0)
    if WEIGHTS != 0:
        scale = tl.load(scale_ptr).to(ACC)
        px, py, pz = _load_unit_vectors(unit_vectors_ptr, points, point_mask, ACC)

    acc = tl.zeros([BLOCK_POINTS, BLOCK_CHANNELS], dtype=ACC)
    total = tl.zeros([BLOCK_POINTS], dtype=ACC)
    # Loop to the longest row in the block; shorter rows are masked.
    for k0 in range(0, longest, BLOCK_NEIGHBOURS):
        ks = k0 + tl.arange(0, BLOCK_NEIGHBOURS)
        tile_mask = _tile_mask(point_mask, ks, lengths, num_neighbours, WEIGHTS)
        table = points[:, None] * num_neighbours + ks[None, :]
        neighbour = tl.load(neighbours_ptr + table, mask=tile_mask, other=0).to(tl.int64)
        if WEIGHTS == 0:
            weight = tl.load(weights_ptr + table, mask=tile_mask, other=0.0).to(ACC)
        else:
            weight = _gaussian_weights(unit_vectors_ptr, neighbour, tile_mask, px, py, pz, scale, ACC)
            if WEIGHTS == 1:
                total += tl.sum(weight, axis=1)
            else:
                weight = weight / tl.load(totals_ptr + neighbour, mask=tile_mask, other=1.0)
        values = tl.load(
            x_field + neighbour[:, :, None] * channels + cols[None, None, :],
            mask=tile_mask[:, :, None] & col_mask[None, None, :],
            other=0.0,
        )
        acc += tl.sum(weight[:, :, None] * values.to(ACC), axis=1)

    if WEIGHTS == 1:
        total = tl.where(point_mask, total, 1.0)
        acc = acc / total[:, None]
        # The weight sums are the same for every field and channel block, so one program stores them.
        if tl.program_id(1) == 0 and tl.program_id(2) == 0:
            tl.store(totals_ptr + points, total, mask=point_mask)

    tl.store(
        out_field + points[:, None] * channels + cols[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=point_mask[:, None] & col_mask[None, :],
    )


class NeighbourWeights(NamedTuple):
    """Weights of a neighbour sum.

    - Stored: ``weights`` and ``row_lengths``.
    - Gaussian: ``unit_vectors``, ``scale`` and ``totals``. ``totals`` receives the sum of the
      weights of each row.
    - Transposed Gaussian: ``unit_vectors``, ``scale``, ``row_lengths`` and ``totals``, which holds
      the sums of the forward pass.

    ``scale`` is a one-element tensor that holds ``1 / (2 * sigma**2)``, so that all widths use one
    compiled kernel.
    """

    weights: torch.Tensor | None = None
    row_lengths: torch.Tensor | None = None
    unit_vectors: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    totals: torch.Tensor | None = None

    @property
    def kind(self) -> int:
        if self.unit_vectors is None:
            return STORED
        return GAUSSIAN if self.row_lengths is None else GAUSSIAN_TRANSPOSED


def neighbour_sum(
    x: torch.Tensor,
    neighbours: torch.Tensor,
    weights: NeighbourWeights,
    tile: Tile,
    kernel: triton.JITFunction = _neighbour_sum,
) -> torch.Tensor:
    """Weighted sum over the neighbours of ``x`` of shape ``(batch, sources, channels)``.

    Parameters
    ----------
    x : torch.Tensor
        Field of shape ``(batch, sources, channels)``.
    neighbours : torch.Tensor
        ``int32`` table of shape ``(targets, num_neighbours)``.
    weights : NeighbourWeights
        Weights of the sum.
    tile : Tile
        Block sizes, warps and stages.
    kernel : triton.JITFunction
        The kernel; another compilation of it can be given for tests and benchmarks.

    Returns
    -------
    torch.Tensor
        Sums of shape ``(batch, targets, channels)``, in the dtype of ``x``.
    """
    x = x.contiguous()
    batch, num_sources, channels = x.shape
    num_targets, num_neighbours = neighbours.shape
    out = torch.empty(batch, num_targets, channels, dtype=x.dtype, device=x.device)
    block_channels = block_size(channels, tile.channels, smallest=16)
    grid = (triton.cdiv(num_targets, tile.points), triton.cdiv(channels, block_channels), batch)
    # The kernel does not read the pointers of the other kinds of weights.
    unused = neighbours
    # A rank can hold zero channels when the grid is split by channels.
    if out.numel() > 0:
        with torch.cuda.device(out.device):
            kernel[grid](
                x,
                out,
                neighbours,
                unused if weights.weights is None else weights.weights,
                unused if weights.row_lengths is None else weights.row_lengths,
                unused if weights.unit_vectors is None else weights.unit_vectors,
                unused if weights.scale is None else weights.scale,
                unused if weights.totals is None else weights.totals,
                num_sources,
                num_targets,
                channels,
                num_neighbours,
                WEIGHTS=weights.kind,
                ACC=torch_dtype_to_triton(accumulation_dtype(x.dtype)),
                BLOCK_POINTS=tile.points,
                BLOCK_NEIGHBOURS=block_size(num_neighbours, tile.neighbours),
                BLOCK_CHANNELS=block_channels,
                num_warps=tile.warps,
                num_stages=tile.stages,
            )
    return out
