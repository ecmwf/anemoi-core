# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The k best candidates per query, kept in registers: shared by the k-nearest-neighbour kernels.

A tile of ``BLOCK`` queries holds ``(BLOCK, KP)`` distances and indices, KP the next power of two of k. Padding
columns hold -inf so that they are never the worst. ``worst``/``wpos`` (the largest of the k best and its column) are
carried along and recomputed only after a candidate was accepted, which once the k best have filled up is rare.
"""

from anemoi.graphs.triton._compat import tl
from anemoi.graphs.triton._compat import triton


@triton.jit
def topk_init(BLOCK: tl.constexpr, K: tl.constexpr, KP: tl.constexpr):
    """Empty k best: distances +inf (-inf in the padding columns), indices -1."""
    col = tl.arange(0, KP)[None, :]
    best_d = tl.where(
        col < K,
        tl.full([BLOCK, KP], float("inf"), tl.float32),
        tl.full([BLOCK, KP], float("-inf"), tl.float32),
    )
    best_i = tl.full([BLOCK, KP], -1, dtype=tl.int32)
    worst, wpos = tl.max(best_d, axis=1, return_indices=True)
    return col, best_d, best_i, worst, wpos


@triton.jit
def topk_insert(best_d, best_i, worst, wpos, col, d, c):
    """Offer one candidate per query (distance ``d``, index ``c``, int32): it replaces the worst if closer.

    Ties keep the earlier candidate. The reduction over the k columns runs only if some query of the tile accepted
    its candidate (a branch on a tile-wide value, so without divergence).
    """
    accept = d < worst
    upd = (col == wpos[:, None]) & accept[:, None]
    best_d = tl.where(upd, d[:, None], best_d)
    best_i = tl.where(upd, c[:, None], best_i)
    if tl.max(accept.to(tl.int32), axis=0) > 0:
        worst, wpos = tl.max(best_d, axis=1, return_indices=True)
    return best_d, best_i, worst, wpos
