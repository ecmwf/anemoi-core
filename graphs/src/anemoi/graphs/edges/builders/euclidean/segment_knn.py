# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Exact k-nearest neighbours within segments and a distance range, for point sets that change every call.

Made for observations ("tabular" data): for each report, its k nearest other reports of the same time window, farther
than a minimum distance (co-located reports differ by observation error only) and at most a maximum distance. The
reports change from batch to batch and need not cover the globe, so nothing is precomputed (unlike
``lookup_knn``). Segments (time windows, samples) are given as CSR offsets, and edges never join two segments.

Distances are chord (Euclidean) distances between unit vectors, which order points like great-circle distances
(``km_to_chord`` converts). Methods:

- ``tiled`` (CUDA): every query against every point of its segment, in tiles, with the k best kept in registers. Exact
  for any range; cost O(n^2) per segment, memory O(output).
- ``cells`` (CUDA, finite ``max_chord``): a uniform 3D grid with cell edge ``max_chord``; a query only scans the 27
  cells around its own. Cost about n x (points within ``max_chord``), for large segments.
- ``torch``: chunked float64 distance matrices and ``topk``. The reference, and the CPU path.
- ``auto``: ``torch`` without CUDA/Triton; else ``cells`` when the largest segment has at least
  ``CELLS_MIN_SEGMENT`` points and ``max_chord <= CELLS_MAX_CHORD``, else ``tiled``.

The kernels compute squared distances in float32 from coordinate differences, accurate to about 1e-7 in chord
(under a metre on the Earth): pairs within that of ``min_chord``, ``max_chord`` or of a tie may be decided differently
from the float64 reference. Points with non-finite coordinates are never neighbours, and get none.
"""

import math
from collections.abc import Sequence
from typing import Literal

import torch

from anemoi.graphs.triton import segment_knn as kernels
from anemoi.graphs.triton._compat import HAS_TRITON

EARTH_RADIUS_KM = 6371.0
# auto: the cell-list kernel from this segment size on, for a max chord up to this (about 3200 km). On an A100 it is
# faster than the tiled kernel above both (1.1 vs 25 ms at 30k points and 150 km; 0.84 vs 1.04 ms at 2k points), and
# still at 5000 km for 30k points (10 vs 21 ms); see plans/triton-knn.md
CELLS_MIN_SEGMENT = 2_000
CELLS_MAX_CHORD = 0.5

Offsets = Sequence[int] | torch.Tensor | None
Method = Literal["auto", "tiled", "cells", "torch"]


def km_to_chord(distance_km: float, radius_km: float = EARTH_RADIUS_KM) -> float:
    """Chord length on the unit sphere of a great-circle distance (clamped at half the circumference)."""
    return 2.0 * math.sin(min(distance_km / (2.0 * radius_km), math.pi / 2))


def _offsets(offsets: Offsets, n: int, name: str) -> list[int]:
    """Segment offsets as a host list, checked. A tensor on the GPU is copied to the host (a synchronisation)."""
    if offsets is None:
        return [0, n]
    off = offsets.tolist() if isinstance(offsets, torch.Tensor) else [int(o) for o in offsets]
    if len(off) < 2 or off[0] != 0 or off[-1] != n or any(b < a for a, b in zip(off, off[1:])):
        raise ValueError(f"{name} must rise from 0 to the number of points ({n}), got {off}")
    return off


def _unit_float32(p: torch.Tensor, name: str) -> torch.Tensor:
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"{name} must be (N, 3) unit vectors, got shape {tuple(p.shape)}")
    return p.to(torch.float32).contiguous()


def segment_knn(
    x: torch.Tensor,
    y: torch.Tensor | None = None,
    k: int = 8,
    *,
    x_offsets: Offsets = None,
    y_offsets: Offsets = None,
    min_chord: float = 0.0,
    max_chord: float = 2.0,
    method: Method = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """The k nearest points of ``x`` for each query, within its segment and chord range ``(min_chord, max_chord]``.

    Parameters
    ----------
    x : torch.Tensor
        (N, 3) unit vectors, the searched points.
    y : torch.Tensor, optional
        (M, 3) unit vectors, the queries. None: a self-join (the queries are ``x``, a point is not its own neighbour).
    k : int
        Number of neighbours.
    x_offsets, y_offsets : sequence of int or torch.Tensor, optional
        Segment offsets (S+1 values from 0 to N, resp. M): segment s is ``x[x_offsets[s]:x_offsets[s+1]]``, searched
        by the queries ``y[y_offsets[s]:y_offsets[s+1]]``. None: one segment. A self-join uses ``x_offsets``.
    min_chord, max_chord : float
        Neighbours have ``min_chord < chord <= max_chord``; so even ``min_chord=0`` excludes coincident points.
    method : {"auto", "tiled", "cells", "torch"}
        See the module docstring.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        (M, k) indices into ``x`` (int64, -1 where there are fewer than k neighbours) and chord distances (float32,
        +inf there), on the device of ``x``. The neighbours of a query are not sorted.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if not 0.0 <= min_chord < max_chord:
        raise ValueError(f"need 0 <= min_chord < max_chord, got {min_chord} and {max_chord}")
    self_join = y is None
    x = _unit_float32(x, "x")
    y = x if self_join else _unit_float32(y, "y").to(x.device)
    if self_join and y_offsets is not None:
        raise ValueError("a self-join takes x_offsets only")
    xo = _offsets(x_offsets, x.shape[0], "x_offsets")
    if self_join:
        yo = xo
    elif (x_offsets is None) != (y_offsets is None):
        raise ValueError("x_offsets and y_offsets go together")
    else:
        yo = _offsets(y_offsets, y.shape[0], "y_offsets")
    if len(xo) != len(yo):
        raise ValueError(f"x_offsets and y_offsets give {len(xo) - 1} and {len(yo) - 1} segments")

    if method == "auto":
        method = _choose(x, xo, max_chord)
    if method != "torch" and not (x.is_cuda and HAS_TRITON):
        raise ValueError(f"method={method!r} needs CUDA tensors and Triton; use 'torch' or 'auto'")
    if method == "torch":
        return _torch(x, y, k, xo, yo, min_chord, max_chord, self_join)
    min2, max2 = min_chord * min_chord, max_chord * max_chord
    if method == "tiled":
        y_segment = _segment_ids(yo, y.device)
        out_i, out_d = kernels.tiled(
            y, x, y_segment, torch.tensor(xo, dtype=torch.int64, device=x.device), k, min2, max2, self_join
        )
        return out_i.long(), out_d
    if method == "cells":
        return _cells(x, y, k, xo, yo, min2, max_chord, self_join)
    raise ValueError(f"unknown method {method!r}")


def segment_knn_edges(
    x: torch.Tensor,
    k: int,
    *,
    offsets: Offsets = None,
    min_chord: float = 0.0,
    max_chord: float = 2.0,
    method: Method = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-join edges: (source_index, destination_index), int64, from each point (destination) to its neighbours
    (sources), see :func:`segment_knn`. Points with fewer than k neighbours get fewer edges.
    """
    idx, _ = segment_knn(x, None, k, x_offsets=offsets, min_chord=min_chord, max_chord=max_chord, method=method)
    valid = idx >= 0
    destination = torch.arange(idx.shape[0], device=idx.device).unsqueeze(1).expand_as(idx)
    return idx[valid], destination[valid]


def _choose(x: torch.Tensor, xo: list[int], max_chord: float) -> str:
    if not (x.is_cuda and HAS_TRITON):
        return "torch"
    largest = max(b - a for a, b in zip(xo, xo[1:]))
    if largest >= CELLS_MIN_SEGMENT and max_chord <= CELLS_MAX_CHORD:
        return "cells"
    return "tiled"


def _segment_ids(offsets: list[int], device: torch.device) -> torch.Tensor:
    counts = torch.tensor([b - a for a, b in zip(offsets, offsets[1:])], device=device)
    return torch.repeat_interleave(torch.arange(len(counts), device=device, dtype=torch.int32), counts)


def _torch(
    x: torch.Tensor,
    y: torch.Tensor,
    k: int,
    xo: list[int],
    yo: list[int],
    min_chord: float,
    max_chord: float,
    self_join: bool,
    budget_bytes: int = 1 << 28,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference: per segment, float64 distance matrices of row chunks (``budget_bytes`` each) and ``topk``."""
    out_i = torch.full((y.shape[0], k), -1, dtype=torch.int64, device=x.device)
    out_d = torch.full((y.shape[0], k), float("inf"), dtype=torch.float32, device=x.device)
    for s in range(len(xo) - 1):
        x0, x1, y0, y1 = xo[s], xo[s + 1], yo[s], yo[s + 1]
        if x1 == x0 or y1 == y0:
            continue
        xs = x[x0:x1].double()
        kk = min(k, x1 - x0)
        chunk = max(1, budget_bytes // (8 * (x1 - x0)))
        for r0 in range(y0, y1, chunk):
            r1 = min(r0 + chunk, y1)
            # not the matmul form, whose cancellation leaves ~1e-8 for coincident points (then not excluded)
            chord = torch.cdist(y[r0:r1].double(), xs, compute_mode="donot_use_mm_for_euclid_dist")
            ok = (chord > min_chord) & (chord <= max_chord)  # False for NaN
            if self_join:
                rows = torch.arange(r1 - r0, device=x.device)
                ok[rows, rows + (r0 - x0)] = False
            chord = chord.masked_fill(~ok, float("inf"))
            d, i = torch.topk(chord, kk, dim=1, largest=False)
            found = torch.isfinite(d)
            out_i[r0:r1, :kk] = torch.where(found, i + x0, -1)
            out_d[r0:r1, :kk] = d.float()
    return out_i, out_d


def _cell_keys(p: torch.Tensor, segment: torch.Tensor, h: float, grid: int) -> torch.Tensor:
    """int64 key (segment, ix, iy, iz) of each point's cell; indices from 1 to grid - 2, so neighbours stay in range."""
    ijk = (torch.floor((p + 1.0) / h).long() + 1).clamp_(1, grid - 2)
    return ((segment.long() * grid + ijk[:, 0]) * grid + ijk[:, 1]) * grid + ijk[:, 2]


def _cells(
    x: torch.Tensor,
    y: torch.Tensor,
    k: int,
    xo: list[int],
    yo: list[int],
    min2: float,
    max_chord: float,
    self_join: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cell-list search: sort the points by cell key, find the occupied cells, query in key order, map back."""
    # cells a little larger than max_chord: two points within max_chord then differ by at most one cell per axis
    # also after float32 rounding of (p + 1) / h
    h = max_chord * (1.0 + 1e-5)
    grid = math.ceil(2.0 / h) + 3
    num_segments = len(xo) - 1
    if num_segments * grid**3 >= 2**62:
        raise ValueError(f"max_chord={max_chord} is too small for the cell grid ({grid}^3 cells per segment)")
    x_key = _cell_keys(x, _segment_ids(xo, x.device), h, grid)
    x_key, x_perm = torch.sort(x_key)
    xs = x[x_perm].contiguous()
    cell_keys, counts = torch.unique_consecutive(x_key, return_counts=True)
    cell_start = torch.zeros(cell_keys.shape[0] + 1, dtype=torch.int64, device=x.device)
    torch.cumsum(counts, 0, out=cell_start[1:])
    if self_join:
        ys, y_key, y_perm = xs, x_key, x_perm
    else:
        y_key, y_perm = torch.sort(_cell_keys(y, _segment_ids(yo, y.device), h, grid))
        ys = y[y_perm].contiguous()
    out_i, out_d = kernels.cells(ys, y_key, xs, cell_keys, cell_start, grid, k, min2, max_chord * max_chord, self_join)
    # back to the caller's order: rows by the query permutation, indices through the point permutation
    found = out_i >= 0
    idx = torch.where(found, x_perm[out_i.clamp(min=0).long()], -1)
    res_i = torch.empty_like(idx)
    res_d = torch.empty_like(out_d)
    res_i[y_perm] = idx
    res_d[y_perm] = out_d
    return res_i, res_d
