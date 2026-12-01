# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The coverage mask of a sharded latent is the full mask's rows of each rank.

Skipped by default. Pass ``--distributed`` to run.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from anemoi.models.distributed.khop_edges import shard_edges_1hop
from anemoi.models.distributed.khop_edges import sort_edge_index_by_dst
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.aggregator import hidden_coverage

from ._distributed_runner import _run_distributed_test

NUM_SRC, NUM_DST, NUM_EDGES = 30, 23, 40


def _test_coverage_rank(*, rank: int, world_size: int, device: torch.device, group: dist.ProcessGroup) -> None:
    generator = torch.Generator().manual_seed(0)
    # Edges into the first half of the destination rows only, so some ranks hold uncovered rows only.
    edge_index = torch.stack(
        [
            torch.randint(0, NUM_SRC, (NUM_EDGES,), generator=generator),
            torch.randint(0, NUM_DST // 2, (NUM_EDGES,), generator=generator),
        ]
    )
    edge_index, _ = sort_edge_index_by_dst(edge_index, max_value=NUM_DST)
    edge_index = edge_index.to(device)
    full = hidden_coverage(edge_index, NUM_DST)
    expected_full = torch.zeros(NUM_DST, dtype=torch.bool, device=device)
    expected_full[edge_index[1]] = True
    assert torch.equal(full, expected_full)

    shard_sizes = get_shard_sizes(torch.empty(NUM_DST, 1), 0, group)
    expected = full.split(shard_sizes)[rank]
    edge_attr = torch.zeros(NUM_EDGES, 1, device=device)
    # As the graph providers hand edges to the encoders: sharded by destination rows ...
    _, local_edges, _ = shard_edges_1hop(edge_attr, edge_index, NUM_SRC, NUM_DST, group)
    assert torch.equal(hidden_coverage(local_edges, shard_sizes[rank], shard_sizes, group), expected)
    # ... or all of them on every rank.
    assert torch.equal(hidden_coverage(edge_index, shard_sizes[rank], shard_sizes, group), expected)


@pytest.mark.distributed
def test_coverage_of_a_sharded_latent(distributed_backend: str, distributed_world_size: int) -> None:
    _run_distributed_test(_test_coverage_rank, backend=distributed_backend, world_size=distributed_world_size)
