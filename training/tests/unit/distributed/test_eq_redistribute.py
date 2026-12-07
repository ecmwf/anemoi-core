# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""GridRedistributor: band shards -> permuted blocks must equal slicing the permuted full field."""

from __future__ import annotations

import os
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from anemoi.training.distributed.eq_redistribute import GridRedistributor

WORLD_SIZE = 4


def _shard_bounds(grid_size: int, world_size: int) -> tuple[list[int], np.ndarray]:
    sizes = [grid_size // world_size + (i < grid_size % world_size) for i in range(world_size)]
    return sizes, np.concatenate([[0], np.cumsum(sizes)])


def _run_rank(rank: int, world_size: int, init_file: str, grid_size: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        new2old = np.random.default_rng(0).permutation(grid_size).astype(np.int32)
        sizes, bounds = _shard_bounds(grid_size, world_size)
        lo, hi = int(bounds[rank]), int(bounds[rank + 1])
        # (batch, time, grid, variables), as the training batch; every value is unique
        full = torch.arange(2 * 3 * grid_size * 5, dtype=torch.float32).view(2, 3, grid_size, 5)
        band = full[:, :, lo:hi].contiguous()

        out = GridRedistributor(new2old, sizes, rank, dist.group.WORLD)(band, -2)
        expected = full[:, :, torch.from_numpy(new2old[lo:hi]).long()]
        assert torch.equal(out, expected), f"rank {rank}: redistributed block differs from the permuted field"

        # the identity permutation moves nothing
        same = GridRedistributor(np.arange(grid_size), sizes, rank, dist.group.WORLD)(band, -2)
        assert torch.equal(same, band), f"rank {rank}: identity permutation changed the shard"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("grid_size", [1003, 64])
def test_grid_redistributor_matches_permuted_field(grid_size: int) -> None:
    fd, path = tempfile.mkstemp(prefix="anemoi_eq_redistribute_", suffix=".tmp")
    os.close(fd)
    try:
        mp.spawn(_run_rank, args=(WORLD_SIZE, path, grid_size), nprocs=WORLD_SIZE, join=True)
    finally:
        Path(path).unlink(missing_ok=True)


def test_grid_redistributor_counts_are_consistent() -> None:
    """Send and receive counts of all ranks describe the same transfer (no process group needed)."""
    grid_size = 257
    new2old = np.random.default_rng(1).permutation(grid_size)
    sizes, _ = _shard_bounds(grid_size, WORLD_SIZE)
    plans = [GridRedistributor(new2old, sizes, rank, None) for rank in range(WORLD_SIZE)]
    for src in range(WORLD_SIZE):
        assert sum(plans[src].send_counts) == sizes[src]
        assert sum(plans[src].recv_counts) == sizes[src]
        for dst in range(WORLD_SIZE):
            assert plans[src].send_counts[dst] == plans[dst].recv_counts[src]


def test_grid_redistributor_rejects_wrong_permutation_length() -> None:
    sizes, _ = _shard_bounds(100, WORLD_SIZE)
    with pytest.raises(AssertionError, match="permutation has"):
        GridRedistributor(np.arange(99), sizes, 0, None)
