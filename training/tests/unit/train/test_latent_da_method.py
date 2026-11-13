# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""LatentDATraining: withheld-cell analysis targets and the choice of analysed times."""

import functools
from collections import Counter
from types import SimpleNamespace

import torch

from anemoi.training.train.methods.latent_da import LatentDATraining

_TIMES = 4


def _stub(mode: str, empty_times: tuple[int, ...] = ()) -> SimpleNamespace:
    """A stand-in carrying the withheld masks for one dataset over the 4 assimilated times."""
    clean = torch.randn(2, _TIMES, 1, 5, 3)
    dropped = torch.zeros_like(clean, dtype=torch.bool)
    for t in range(_TIMES):
        if t not in empty_times:
            dropped[:, t, :, t % 5, 0] = True
    stub = SimpleNamespace(_withheld={"data": (clean, dropped)}, analysis_times=mode)
    stub._analysis_target = functools.partial(LatentDATraining._analysis_target, stub)
    return stub


def _select(stub: SimpleNamespace) -> set[int]:
    return LatentDATraining._select_analysis_times(stub, list(range(_TIMES)))


def test_analysis_target_keeps_only_withheld_cells() -> None:
    stub = _stub("all")
    target = stub._analysis_target("data", 2)
    clean, dropped = stub._withheld["data"]
    assert target.shape == (2, 1, 1, 5, 3)
    assert torch.equal(~torch.isnan(target), dropped[:, 2:3])
    torch.testing.assert_close(target[dropped[:, 2:3]], clean[:, 2:3][dropped[:, 2:3]])


def test_all_and_last_skip_times_without_withheld_cells() -> None:
    assert _select(_stub("all", empty_times=(1,))) == {0, 2, 3}
    assert _select(_stub("last")) == {3}
    assert _select(_stub("last", empty_times=(3,))) == set()


def test_random_picks_one_time_uniformly_among_candidates() -> None:
    torch.manual_seed(0)
    stub = _stub("random", empty_times=(0,))
    counts = Counter()
    for _ in range(3000):
        chosen = _select(stub)
        assert len(chosen) == 1
        counts.update(chosen)
    assert set(counts) == {1, 2, 3}
    assert all(abs(c / 3000 - 1 / 3) < 0.04 for c in counts.values())


def test_no_withheld_cells_anywhere() -> None:
    assert _select(_stub("random", empty_times=tuple(range(_TIMES)))) == set()


def _stub_with_task(mode: str, skip_cold_start: bool) -> SimpleNamespace:
    """Input window at batch times (0, 1), DA cycles at 2, 3, then a forecast step at 4."""
    stub = _stub(mode)
    stub.analysis_skip_cold_start = skip_cold_start
    stub.task = SimpleNamespace(get_batch_output_indices=lambda rollout_step: (rollout_step + 1,))
    stub._select_analysis_times = functools.partial(LatentDATraining._select_analysis_times, stub)
    return stub


def test_cold_start_time_is_skipped() -> None:
    steps = ({"rollout_step": 1, "is_da": True}, {"rollout_step": 2, "is_da": True}, {"rollout_step": 3})
    pick = LatentDATraining._analysis_times_this_step
    assert pick(_stub_with_task("all", skip_cold_start=True), [0, 1], steps) == {1, 2, 3}
    assert pick(_stub_with_task("all", skip_cold_start=False), [0, 1], steps) == {0, 1, 2, 3}
    torch.manual_seed(0)
    stub = _stub_with_task("random", skip_cold_start=True)
    assert set().union(*(pick(stub, [0, 1], steps) for _ in range(300))) == {1, 2, 3}
