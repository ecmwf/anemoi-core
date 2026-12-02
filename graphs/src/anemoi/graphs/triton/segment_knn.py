# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Kernels of the segmented, constrained k-nearest-neighbour search (``segment_knn``).

Both kernels find, for each query, the k nearest searched points of the query's segment whose squared chord distance
d2 satisfies ``min2 < d2 <= max2`` (a negative ``min2`` lets in points at distance 0) and, with ``SKIP_SELF``, that
are not the query itself. They keep the k best in registers (``anemoi.graphs.triton.topk``) and write ``(M, k)``
indices (int32, -1 padded) and chord distances (float32, +inf padded), unsorted. Offsets are int64 throughout. The
Python side, which prepares the inputs, is ``anemoi.graphs.edges.builders.euclidean.segment_knn``.

``tiled`` compares a tile of consecutive queries with every point of their segments, ``BLOCK_S`` points at a time. Per
source tile it offers each query its nearest remaining candidates, smallest first, and stops as soon as no query of the
tile can improve, so a tile with nothing within ``max2`` costs one reduction. O(n^2) per segment, no memory beyond the
output.

``cells`` uses a uniform 3D grid with cell edge h >= max chord, cells keyed by (segment, ix, iy, iz) and sorted.
Every point within h of a query lies in the 27 cells around the query's cell. For each of the 9 (ix, iy) neighbours,
the 3 cells along z have consecutive keys, so their points form one contiguous range of the key-sorted points, found
with two binary searches over the occupied cells.
"""

import torch

from anemoi.graphs.triton._compat import tl
from anemoi.graphs.triton._compat import triton
from anemoi.graphs.triton.topk import topk_init
from anemoi.graphs.triton.topk import topk_insert


# The sizes change from call to call: not specialised (on divisibility by 16, or == 1), so that new sizes do not
# compile new variants of the kernels (each 0.5-3 s cold, more for large k).
@triton.jit(do_not_specialize=["M"])
def _tiled_kernel(
    y_ptr,
    x_ptr,
    yseg_ptr,
    xoff_ptr,
    out_i_ptr,
    out_d_ptr,
    M,
    min2,
    max2,
    SKIP_SELF: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    m = offs < M
    qx = tl.load(y_ptr + offs * 3 + 0, mask=m, other=0.0)
    qy = tl.load(y_ptr + offs * 3 + 1, mask=m, other=0.0)
    qz = tl.load(y_ptr + offs * 3 + 2, mask=m, other=0.0)
    seg = tl.load(yseg_ptr + offs, mask=m, other=0)
    lo = tl.load(xoff_ptr + seg, mask=m, other=0)
    hi = tl.load(xoff_ptr + seg + 1, mask=m, other=0)
    # the tile scans the union of its queries' segments; a query only accepts points of its own
    lo_t = tl.min(tl.where(m, lo, 9223372036854775807), axis=0)
    hi_t = tl.max(tl.where(m, hi, 0), axis=0)

    col, best_d, best_i, worst, wpos = topk_init(BLOCK_Q, K, KP)
    scol = tl.arange(0, BLOCK_S)
    for s in range(lo_t, hi_t, BLOCK_S):
        j = s + scol
        jm = j < hi_t
        px = tl.load(x_ptr + j * 3 + 0, mask=jm, other=0.0)
        py = tl.load(x_ptr + j * 3 + 1, mask=jm, other=0.0)
        pz = tl.load(x_ptr + j * 3 + 2, mask=jm, other=0.0)
        dx = px[None, :] - qx[:, None]
        dy = py[None, :] - qy[:, None]
        dz = pz[None, :] - qz[:, None]
        d = dx * dx + dy * dy + dz * dz
        ok = m[:, None] & (j[None, :] >= lo[:, None]) & (j[None, :] < hi[:, None]) & (d > min2) & (d <= max2)
        if SKIP_SELF:
            ok = ok & (j[None, :] != offs[:, None])
        d = tl.where(ok, d, float("inf"))
        # offer each query its nearest remaining candidates of the tile, smallest first: a candidate that is not among
        # a query's k best of the tile cannot be among its overall k best, and the loop ends once none improves
        dmin, jpos = tl.min(d, axis=1, return_indices=True)
        improving = tl.max((dmin < worst).to(tl.int32), axis=0) > 0
        while improving:
            best_d, best_i, worst, wpos = topk_insert(best_d, best_i, worst, wpos, col, dmin, (s + jpos).to(tl.int32))
            d = tl.where(scol[None, :] == jpos[:, None], float("inf"), d)
            dmin, jpos = tl.min(d, axis=1, return_indices=True)
            improving = tl.max((dmin < worst).to(tl.int32), axis=0) > 0

    o = offs[:, None] * K + col
    om = m[:, None] & (col < K)
    tl.store(out_i_ptr + o, best_i, mask=om)
    tl.store(out_d_ptr + o, tl.sqrt(best_d), mask=om)


@triton.jit
def _lower_bound(keys_ptr, num_keys, nsteps, target):
    """First position in the sorted ``keys`` (length ``num_keys``) whose key is >= target, per query."""
    lo = tl.zeros_like(target)
    hi = tl.zeros_like(target) + num_keys
    for _ in range(nsteps):
        mid = (lo + hi) // 2
        v = tl.load(keys_ptr + mid, mask=mid < num_keys, other=9223372036854775807)
        right = v < target
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    return lo


@triton.jit(do_not_specialize=["num_cells", "nsteps", "G", "M"])
def _cells_kernel(
    y_ptr,
    ykey_ptr,
    x_ptr,
    cell_keys_ptr,
    cell_start_ptr,
    num_cells,
    nsteps,
    G,
    out_i_ptr,
    out_d_ptr,
    M,
    min2,
    max2,
    SKIP_SELF: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < M
    qx = tl.load(y_ptr + offs * 3 + 0, mask=m, other=0.0)
    qy = tl.load(y_ptr + offs * 3 + 1, mask=m, other=0.0)
    qz = tl.load(y_ptr + offs * 3 + 2, mask=m, other=0.0)
    key = tl.load(ykey_ptr + offs, mask=m, other=0)

    col, best_d, best_i, worst, wpos = topk_init(BLOCK, K, KP)
    G64 = G.to(tl.int64)  # int64: (ix offset * G + iy offset) * G overflows int32 once G * G reaches 2^31
    for r in range(9):  # a loop, not unrolled: the body holds the top-k update, and 9 copies compile slowly
        base = key + ((r // 3 - 1) * G64 + (r % 3 - 1)) * G64  # the (ix, iy) neighbour, same iz
        a = _lower_bound(cell_keys_ptr, num_cells, nsteps, base - 1)
        b = _lower_bound(cell_keys_ptr, num_cells, nsteps, base + 2)
        lo = tl.load(cell_start_ptr + a, mask=m, other=0)
        n = tl.where(m, tl.load(cell_start_ptr + b, mask=m, other=0) - lo, 0)
        for j in range(tl.max(n, axis=0)):
            valid = j < n
            c = lo + j
            px = tl.load(x_ptr + c * 3 + 0, mask=valid, other=0.0)
            py = tl.load(x_ptr + c * 3 + 1, mask=valid, other=0.0)
            pz = tl.load(x_ptr + c * 3 + 2, mask=valid, other=0.0)
            dx = px - qx
            dy = py - qy
            dz = pz - qz
            d = dx * dx + dy * dy + dz * dz
            ok = valid & (d > min2) & (d <= max2)
            if SKIP_SELF:
                ok = ok & (c != offs)
            d = tl.where(ok, d, float("inf"))
            best_d, best_i, worst, wpos = topk_insert(best_d, best_i, worst, wpos, col, d, c.to(tl.int32))

    o = offs[:, None] * K + col
    om = m[:, None] & (col < K)
    tl.store(out_i_ptr + o, best_i, mask=om)
    tl.store(out_d_ptr + o, tl.sqrt(best_d), mask=om)


def _outputs(m: int, k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((m, k), dtype=torch.int32, device=device),
        torch.empty((m, k), dtype=torch.float32, device=device),
    )


def tiled(
    y: torch.Tensor,
    x: torch.Tensor,
    y_segment: torch.Tensor,
    x_offsets: torch.Tensor,
    k: int,
    min2: float,
    max2: float,
    skip_self: bool,
    block_q: int = 4,
    block_s: int = 256,
    num_warps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiled kernel. ``y``/``x`` (M, 3)/(N, 3) float32 contiguous; ``y_segment`` (M,) int32 segment of each query;
    ``x_offsets`` (S+1,) int64. ``y`` must be ordered by segment (consecutive queries share segments).

    Few queries per tile: the early exit ends a source block once none of the tile's queries improves, which happens
    sooner the fewer queries share it, and small tiles give more programs. On an A100 (2k-30k points, 150-3000 km,
    k = 4-128) 4 queries, 256 points, 1 warp was the best or within 6% of it, 3-7x faster than 32-64 queries, 64
    points, 4 warps.
    """
    out_i, out_d = _outputs(y.shape[0], k, y.device)
    if y.shape[0] > 0:
        _tiled_kernel[(triton.cdiv(y.shape[0], block_q),)](
            y, x, y_segment, x_offsets, out_i, out_d, y.shape[0], float(min2), float(max2),
            SKIP_SELF=skip_self, K=k, KP=triton.next_power_of_2(k), BLOCK_Q=block_q, BLOCK_S=block_s,
            num_warps=num_warps,
        )  # fmt: skip
    return out_i, out_d


def cells(
    y: torch.Tensor,
    y_key: torch.Tensor,
    x: torch.Tensor,
    cell_keys: torch.Tensor,
    cell_start: torch.Tensor,
    grid_size: int,
    k: int,
    min2: float,
    max2: float,
    skip_self: bool,
    block: int | None = None,
    num_warps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cell-list kernel. ``x`` sorted by cell key; ``cell_keys`` (C,) the sorted occupied keys, ``cell_start``
    (C+1,) where their points start in ``x``; ``y``/``y_key`` the queries and their keys, best sorted by key. With
    ``skip_self``, ``y`` is ``x`` and no query gets itself.
    """
    if block is None:
        # Narrow blocks: a block loops until its query with the most candidates is done, and holds (block, k) best in
        # registers. On an A100 with surface reports (27k per window, 2-500 km, k = 4-32), 16 (k <= 8) or 8 queries
        # and 1 warp were the best or within ~10-25% of it, up to 2.4x faster than 32-64 queries. From ~1M queries
        # at k <= 8, 32 is faster (1M station-like points, 150 km: 39 vs 61 ms).
        block = (32 if y.shape[0] >= 500_000 else 16) if k <= 8 else 8
    out_i, out_d = _outputs(y.shape[0], k, y.device)
    num_cells = cell_keys.shape[0]
    if y.shape[0] > 0 and num_cells > 0:
        nsteps = max(1, int(num_cells).bit_length() + 1)
        _cells_kernel[(triton.cdiv(y.shape[0], block),)](
            y, y_key, x, cell_keys, cell_start, num_cells, nsteps, grid_size, out_i, out_d, y.shape[0],
            float(min2), float(max2),
            SKIP_SELF=skip_self, K=k, KP=triton.next_power_of_2(k), BLOCK=block, num_warps=num_warps,
        )  # fmt: skip
    elif y.shape[0] > 0:
        out_i.fill_(-1)
        out_d.fill_(float("inf"))
    return out_i, out_d
