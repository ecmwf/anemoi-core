# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The churn noise of the EDM Heun sampler does not depend on how the grid is sharded.

Two CPU processes (gloo) each hold one grid shard; their churned Heun samples, put side by side, must equal
the one-process sample with the same seed. Before the fix each rank drew ``randn_like`` of its own shard with
the shared seed, so every shard got the same noise pattern.
"""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from anemoi.models.samplers.diffusion_samplers import EDMHeunSampler
from anemoi.models.samplers.diffusion_samplers import grid_noise_like

SIZES = [5, 7]  # grid shard sizes of the two ranks
SHAPE = (2, 1, 1, sum(SIZES), 3)  # (batch, time, ensemble, grid, vars)


def _denoise(x, y, sigma, model_comm_group=None, grid_shard_sizes=None):
    """A point-wise denoiser (no communication), so any difference comes from the noise."""
    del x, model_comm_group, grid_shard_sizes
    return {k: 0.5 * v / (1.0 + sigma[k]) for k, v in y.items()}


def _sample(y_init: torch.Tensor, group=None, sizes=None) -> torch.Tensor:
    sigmas = torch.tensor([10.0, 3.0, 1.0, 0.3, 0.0], dtype=torch.float64)
    sampler = EDMHeunSampler(S_churn=2.5, S_min=0.0, S_max=1e5, S_noise=1.05, dtype=torch.float64)
    out = sampler.sample(
        {"in_lres": torch.zeros(1)},
        {"out_hres": y_init.clone()},
        sigmas,
        _denoise,
        model_comm_group=group,
        grid_shard_sizes=None if sizes is None else {"out_hres": sizes},
    )
    return out["out_hres"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, queue) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        group = dist.new_group(list(range(world)))
        lo = sum(SIZES[:rank])
        y_full = torch.randn(SHAPE, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        torch.manual_seed(42)
        noise = grid_noise_like(y_full[..., lo : lo + SIZES[rank], :], SIZES, group)
        torch.manual_seed(7)
        sample = _sample(y_full[..., lo : lo + SIZES[rank], :], group, SIZES)
        queue.put((rank, noise, sample))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
def test_sharded_churn_equals_the_one_process_draw():
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, 2, port, queue)) for r in range(2)]
    for p in procs:
        p.start()
    got = dict((r, (n, s)) for r, n, s in (queue.get(timeout=120) for _ in procs))
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    noise = torch.cat([got[0][0], got[1][0]], dim=-2)
    sample = torch.cat([got[0][1], got[1][1]], dim=-2)

    y_full = torch.randn(SHAPE, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    torch.manual_seed(42)
    assert torch.equal(noise, grid_noise_like(y_full))
    torch.manual_seed(7)
    assert torch.equal(sample, _sample(y_full))
    # the two shards' noise patterns differ (the defect made them equal on the shared rows)
    assert not torch.equal(got[0][0][..., :5, :], got[1][0][..., :5, :])


def test_unsharded_noise_is_randn_like():
    y = torch.zeros(SHAPE)
    torch.manual_seed(3)
    a = grid_noise_like(y)
    torch.manual_seed(3)
    assert torch.equal(a, torch.randn_like(y))
