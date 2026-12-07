# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""On-GPU redistribution of grid-sharded samples from the reader layout to a renumbered graph layout.

Readers keep loading contiguous index ranges of the dataset (latitude bands on a row-major grid, cheap reads). When the
graph's data nodes are renumbered (e.g. so that EQ regions are contiguous index blocks), rank r must instead own the
dataset points ``new2old[block_r]``. One all-to-all over the reader group moves every point from its band owner to its
block owner, in block order.

Enabled by ``ANEMOI_GRID_PERM=<file.npy>``: int array new index -> dataset index of the graph's data nodes.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.distributed as dist

LOGGER = logging.getLogger(__name__)


class GridRedistributor:
    """Band layout -> permuted-block layout along the grid dimension, for one dataset and one rank."""

    def __init__(self, new2old: np.ndarray, shard_sizes: list[int], rank: int, group: dist.ProcessGroup) -> None:
        n = int(sum(shard_sizes))
        assert new2old.shape == (n,), f"permutation has {new2old.shape[0]} entries, grid has {n} points"
        bounds = np.concatenate([[0], np.cumsum(shard_sizes)])
        lo, hi = int(bounds[rank]), int(bounds[rank + 1])
        nparts = len(shard_sizes)

        old2new = np.empty(n, dtype=np.int64)
        old2new[new2old] = np.arange(n, dtype=np.int64)

        # send: own band points, ordered by new index (hence grouped by destination block)
        new_of_band = old2new[lo:hi]
        send_order = np.argsort(new_of_band, kind="stable")
        dest = np.searchsorted(bounds, new_of_band, side="right") - 1
        self.send_counts = np.bincount(dest, minlength=nparts).tolist()

        # receive: own block points, grouped by source band, in block order within each source
        src = np.searchsorted(bounds, new2old[lo:hi], side="right") - 1
        recv_order = np.argsort(src, kind="stable")
        self.recv_counts = np.bincount(src, minlength=nparts).tolist()

        self.send_order = torch.from_numpy(send_order)
        self.recv_order = torch.from_numpy(recv_order)
        self.group = group
        self.size = hi - lo
        LOGGER.info(
            "GridRedistributor rank %d: %d points, %.1f%% stay local, %d send peers, %d recv peers",
            rank,
            self.size,
            100.0 * self.send_counts[rank] / max(self.size, 1),
            sum(c > 0 for i, c in enumerate(self.send_counts) if i != rank),
            sum(c > 0 for i, c in enumerate(self.recv_counts) if i != rank),
        )

    def __call__(self, x: torch.Tensor, grid_dim: int) -> torch.Tensor:
        if self.send_order.device != x.device:
            self.send_order = self.send_order.to(x.device)
            self.recv_order = self.recv_order.to(x.device)
        assert x.shape[grid_dim] == self.size, (x.shape, grid_dim, self.size)
        with torch.profiler.record_function("grid_redistribute"):
            xs = x.movedim(grid_dim, 0)
            send = xs.index_select(0, self.send_order)
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, self.recv_counts, self.send_counts, group=self.group)
            out = torch.empty_like(recv).index_copy_(0, self.recv_order, recv)
            return out.movedim(0, grid_dim).contiguous()
