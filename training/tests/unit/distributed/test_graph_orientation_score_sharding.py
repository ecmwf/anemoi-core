# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Compare the grid-sharded graph orientation score and its gradients with the unsharded ones on CPU."""

import faulthandler
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import HeteroData

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources.base import Source
from anemoi.models.layers.spectral_helpers import legendre_gauss_weights
from anemoi.training.losses import GraphOrientationScoreLoss
from anemoi.training.losses.base import CheckpointedLoss
from anemoi.training.utils.enums import TensorDim

NLAT = 16
WORLD_SIZE = 2
RANK_STACK_DUMP_SECONDS = 60
TEST_TIMEOUT_SECONDS = 300
LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)


def _view(data: torch.Tensor) -> Source:
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"v{i}" for i in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[-2], 2, device=data.device),
        layout=LAYOUT,
    )


def _graph_data() -> HeteroData:
    """Data nodes of an octahedral grid with NLAT latitude rings."""
    lons_per_lat = [20 + 4 * i for i in range(NLAT // 2)]
    lons_per_lat = lons_per_lat + lons_per_lat[::-1]
    nodes, _ = legendre_gauss_weights(NLAT)
    lat = np.repeat(np.arcsin(np.flip(nodes)), lons_per_lat)
    lon = np.concatenate([2.0 * np.pi * np.arange(n) / n for n in lons_per_lat])
    graph = HeteroData()
    graph["data"].x = torch.from_numpy(np.stack([lat, lon], axis=-1)).float()
    graph["data"].num_nodes = len(lat)
    return graph


def _check_sharded_orientation_scores(rank: int, init_file: str) -> None:
    faulthandler.dump_traceback_later(RANK_STACK_DUMP_SECONDS, exit=False)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=60),
    )
    try:
        loss = GraphOrientationScoreLoss(
            graph_data=_graph_data(),
            difference_edges={"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 9},
            pooling_edges={"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 32},
            steepness_fit="squared",
        )
        n_points = loss.geometry.shape[0]
        grid_shard_sizes = [n_points // 2 + 7, n_points - n_points // 2 - 7]
        start = sum(grid_shard_sizes[:rank])
        grid_shard_slice = slice(start, start + grid_shard_sizes[rank])
        checkpointed = CheckpointedLoss(loss)

        def plain(*args: object, **kwargs: object) -> torch.Tensor:
            return loss(*args, **kwargs)

        def outer_checkpoint(*args: object, **kwargs: object) -> torch.Tensor:
            # The training module checkpoints the whole loss computation.
            return checkpoint(loss, *args, use_reentrant=False, **kwargs)

        def checkpointed_loss(*args: object, **kwargs: object) -> torch.Tensor:
            return checkpointed(*args, **kwargs)

        # With one variable, the second rank scores none of them.
        for n_variables in (1, 3):
            generator = torch.Generator().manual_seed(n_variables)
            pred = torch.randn(1, 2, 3, n_points, n_variables, dtype=torch.float64, generator=generator)
            target = torch.randn(1, 2, 1, n_points, n_variables, dtype=torch.float64, generator=generator)
            unsharded_pred = pred.clone().requires_grad_()
            expected = loss(_view(unsharded_pred), _view(target))
            expected.backward()

            for name, evaluate in [
                ("plain", plain),
                ("outer checkpoint", outer_checkpoint),
                ("checkpointed loss", checkpointed_loss),
            ]:
                sharded_pred = pred[:, :, :, grid_shard_slice].clone().requires_grad_()
                actual = evaluate(
                    _view(sharded_pred),
                    _view(target[:, :, :, grid_shard_slice]),
                    grid_shard_slice=grid_shard_slice,
                    group=dist.group.WORLD,
                    grid_dim=LAYOUT.axis(TensorDim.GRID),
                    grid_shard_sizes=grid_shard_sizes,
                )
                actual.backward()

                msg = f"rank={rank}, variables={n_variables}, {name}"
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12, msg=msg)
                torch.testing.assert_close(
                    sharded_pred.grad,
                    unsharded_pred.grad[:, :, :, grid_shard_slice],
                    rtol=1e-12,
                    atol=1e-12,
                    msg=msg,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.skipif(torch.__version__ < "2.8", reason="Hangs intermittently with torch 2.6 in CI")
def test_sharded_orientation_score_and_gradients_match_unsharded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Also with gradient checkpointing and a rank that scores no variable."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    context = mp.spawn(
        _check_sharded_orientation_scores,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=WORLD_SIZE,
        join=False,
    )
    deadline = time.monotonic() + TEST_TIMEOUT_SECONDS
    while not context.join(timeout=1):
        if time.monotonic() > deadline:
            for process in context.processes:
                process.kill()
            pytest.fail(f"Ranks did not finish within {TEST_TIMEOUT_SECONDS} s")
