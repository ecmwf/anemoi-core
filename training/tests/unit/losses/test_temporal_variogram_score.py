# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources.base import Source
from anemoi.training.losses.temporal_variogram_score import TemporalVariogramScoreLoss


def _view(data: torch.Tensor) -> Source:
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"v{i}" for i in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[-2], 2, device=data.device),
        layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
    )


def test_temporal_variogram_score_has_finite_gradients_at_zero() -> None:
    pred = torch.zeros(1, 3, 3, 3, 2, dtype=torch.float64, requires_grad=True)
    target = torch.zeros(1, 3, 1, 3, 2, dtype=torch.float64)
    loss = TemporalVariogramScoreLoss()

    score = loss(_view(pred), _view(target))
    score.backward()

    assert torch.isfinite(score)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("pair_chunk_size", [1, 4, 100])
def test_temporal_variogram_score_chunking_matches_unchunked(pair_chunk_size: int) -> None:
    torch.manual_seed(0)
    values = torch.randn(2, 6, 4, 7, 3, dtype=torch.float64)
    target = torch.randn(2, 6, 1, 7, 3, dtype=torch.float64)

    scores, grads = [], []
    for chunk in (None, pair_chunk_size):
        pred = values.clone().requires_grad_(True)
        score = TemporalVariogramScoreLoss(pair_chunk_size=chunk)(_view(pred), _view(target))
        score.backward()
        scores.append(score.detach())
        grads.append(pred.grad)

    torch.testing.assert_close(scores[1], scores[0])
    torch.testing.assert_close(grads[1], grads[0])
