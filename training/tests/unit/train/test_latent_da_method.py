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

import pytest
import torch

from anemoi.models.preprocessing.structured_dropout import StructuredObsDropout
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


def test_full_batch_target_scores_every_cell_in_output_columns() -> None:
    """analysis_cells: all with no dropout: the target is the batch itself, in DATA_OUTPUT columns."""
    batch = torch.randn(2, _TIMES, 1, 5, 4)
    out_idx = torch.tensor([0, 2, 3])
    stub = SimpleNamespace(_withheld={"data": (batch, None)}, analysis_times="last")
    stub._loss_target_idx = lambda *_: out_idx
    stub._analysis_target = functools.partial(LatentDATraining._analysis_target, stub)
    target = stub._analysis_target("data", 1)
    assert torch.equal(target, batch[:, 1:2].index_select(-1, out_idx))
    assert LatentDATraining._select_analysis_times(stub, [0, 1]) == {1}


class _FakeDropout(StructuredObsDropout):
    """Withholds a fixed set of grid cells over the first ``multi_step`` times."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.multi_step = 2

    def __call__(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        x[:, : self.multi_step, :, :2] = float("nan")
        return x


def _normalize(
    cells: str | None,
    with_dropout: bool,
    score_diagnostics: bool = False,
) -> tuple[SimpleNamespace, torch.Tensor]:
    """Run LatentDATraining._normalize_batch on a stub; returns the stub and the raw batch.

    DATA_OUTPUT columns are DATA_FULL 0 and 2; column 2 is a diagnostic.
    """
    latent_cfg = {"analysis_loss_weight": 0.2} | ({"analysis_cells": cells} if cells else {})
    processors = {"dropout": _FakeDropout()} if with_dropout else {}
    stub = SimpleNamespace(
        training=True,
        analysis_loss_weight=0.2,
        analysis_cells=LatentDATraining.analysis_cells.fget(SimpleNamespace(_latent_training_config=latent_cfg)),
        analysis_score_diagnostics=score_diagnostics,
        model=SimpleNamespace(pre_processors={"data": SimpleNamespace(processors=processors)}),
    )
    stub._loss_target_idx = lambda *_: torch.tensor([0, 2])
    stub._diagnostic_output_columns = lambda *_: torch.tensor([False, True])
    stub._check_variable_mask_inputs = lambda *_: None
    x = torch.randn(2, 3, 1, 5, 3)
    x[0, :, 0, 4, 0] = float("nan")  # a cell with no observation
    LatentDATraining._normalize_batch(stub, {"data": x.clone()})
    return stub, x


def test_withheld_mode_marks_only_dropped_observed_cells() -> None:
    for cells in (None, "withheld"):  # the default is unchanged
        stub, x = _normalize(cells, with_dropout=True)
        clean, scored = stub._withheld["data"]
        assert torch.equal(clean.nan_to_num(-9), x[:, :2][..., [0, 2]].nan_to_num(-9))
        expected = torch.zeros_like(scored)
        expected[:, :, :, :2] = True
        assert torch.equal(scored, expected)


def test_all_mode_with_dropout_marks_every_observed_cell() -> None:
    stub, x = _normalize("all", with_dropout=True)
    _, scored = stub._withheld["data"]
    assert torch.equal(scored, ~torch.isnan(x[:, :2][..., [0, 2]]))


def test_no_dropout_scores_nothing_unless_all() -> None:
    stub, _ = _normalize("withheld", with_dropout=False)
    assert stub._withheld == {}
    stub, x = _normalize("all", with_dropout=False)
    batch, scored = stub._withheld["data"]
    assert scored is None
    assert torch.equal(batch.nan_to_num(-9), x.nan_to_num(-9))


def test_invalid_analysis_cells_raises() -> None:
    with pytest.raises(ValueError, match="analysis_cells"):
        LatentDATraining.analysis_cells.fget(SimpleNamespace(_latent_training_config={"analysis_cells": "some"}))


def _guard_stub(variable_mask: bool, processors: dict) -> SimpleNamespace:
    model = SimpleNamespace(
        model=SimpleNamespace(_uses_variable_mask=lambda _: variable_mask),
        pre_processors={"data": SimpleNamespace(processors=processors)},
    )
    stub = SimpleNamespace(model=model)
    stub._check_variable_mask_inputs = functools.partial(LatentDATraining._check_variable_mask_inputs, stub)
    return stub


def test_variable_mask_refuses_an_imputer() -> None:
    from anemoi.models.preprocessing.imputer import InputOnlyImputer

    imputer = InputOnlyImputer.__new__(InputOnlyImputer)
    _guard_stub(variable_mask=False, processors={"imputer": imputer})._check_variable_mask_inputs("data")
    _guard_stub(variable_mask=True, processors={"dropout": _FakeDropout()})._check_variable_mask_inputs("data")
    stub = _guard_stub(variable_mask=True, processors={"imputer": imputer})
    with pytest.raises(ValueError, match="Remove the imputer"):
        stub._check_variable_mask_inputs("data")


def test_score_diagnostics_adds_every_observed_diagnostic_cell() -> None:
    stub, x = _normalize("withheld", with_dropout=True, score_diagnostics=True)
    _, scored = stub._withheld["data"]
    clean = x[:, :2][..., [0, 2]]
    expected = torch.zeros_like(scored)
    expected[:, :, :, :2, 0] = True  # the prognostic only where dropped
    expected[..., 1] = ~torch.isnan(clean[..., 1])  # the diagnostic wherever observed
    assert torch.equal(scored, expected)
    stub_off, _ = _normalize("withheld", with_dropout=True, score_diagnostics=False)
    assert not torch.equal(stub_off._withheld["data"][1], scored)


def test_diagnostic_output_columns() -> None:
    from omegaconf import OmegaConf

    from anemoi.models.data_indices.collection import IndexCollection

    indices = IndexCollection(
        OmegaConf.create({"forcing": ["f"], "diagnostic": ["d"], "target": ["t"]}),
        {"a": 0, "d": 1, "f": 2, "t": 3, "b": 4},
    )
    stub = SimpleNamespace(data_indices={"data": indices})
    stub._loss_target_idx = functools.partial(LatentDATraining._loss_target_idx, stub)
    cols = LatentDATraining._diagnostic_output_columns(stub, "data", torch.device("cpu"))
    assert cols.tolist() == [False, True, False, False]  # DATA_OUTPUT: a, d, t, b
