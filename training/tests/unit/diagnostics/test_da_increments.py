# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from anemoi.training.diagnostics.callbacks.da_increments import DAIncrementPlot
from anemoi.training.diagnostics.callbacks.da_increments import da_increment_fields
from anemoi.training.diagnostics.callbacks.da_increments import da_increment_stats
from anemoi.training.diagnostics.callbacks.da_increments import summarise_stats
from anemoi.training.diagnostics.callbacks.plot import PlottingSettings


def test_da_increment_fields_and_stats() -> None:
    obs = np.array([1.0, np.nan, 3.0])
    raw = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])  # mean 1
    cor = raw + 1.0  # mean 2
    f = da_increment_fields(obs, raw, cor)
    np.testing.assert_allclose(f["omf"], [-1.0, np.nan, 1.0])
    np.testing.assert_allclose(f["omf_raw"], [0.0, np.nan, 2.0])
    np.testing.assert_allclose(f["spread"], np.full(3, np.sqrt(2.0)))
    np.testing.assert_allclose(f["member0"], cor[0])
    s = summarise_stats(da_increment_stats(f))
    assert s["nobs"] == 2
    assert s["omf_mean"] == pytest.approx(0.0)
    assert s["omf_rms"] == pytest.approx(1.0)
    assert s["omf_raw_rms"] == pytest.approx(np.sqrt(2.0))
    assert s["spread_rms"] == pytest.approx(np.sqrt(2.0))
    assert summarise_stats(np.zeros(6)) == {"nobs": 0}


def test_da_increment_fields_single_member_has_zero_spread() -> None:
    f = da_increment_fields(np.ones(4), np.zeros((1, 4)), np.zeros((1, 4)))
    np.testing.assert_allclose(f["spread"], 0.0)


def _da_module(n_members: int = 3, grid: int = 6) -> tuple[MagicMock, list[dict], dict]:
    """Two DA cycles + one forecast step; batch times [input 0, DA 1, DA 2, target 3]; vars a, b."""
    pl_module = MagicMock()
    steps = [
        {"rollout_step": 0, "is_da": True},
        {"rollout_step": 1, "is_da": True},
        {"rollout_step": 2, "is_da": False},
    ]
    pl_module.task.steps.return_value = steps
    pl_module.task.get_metric_name.side_effect = lambda rollout_step, **_: f"_rstep{rollout_step}"
    pl_module.task.get_batch_output_indices.side_effect = lambda rollout_step: [rollout_step + 1]
    pl_module.data_indices = {
        "data": SimpleNamespace(
            model=SimpleNamespace(output=SimpleNamespace(name_to_index={"a": 0, "b": 1})),
            data=SimpleNamespace(output=SimpleNamespace(full=torch.tensor([0, 1]))),
        ),
    }
    pl_module.corrector = {}
    latlon = torch.deg2rad(torch.stack([torch.linspace(-60, 60, grid), torch.linspace(0, 300, grid)], dim=1))
    pl_module.model.model._graph_data = {"data": SimpleNamespace(x=latlon)}
    batch = torch.arange(4 * grid * 2, dtype=torch.float32).reshape(1, 4, 1, grid, 2)
    batch[:, :, :, ::2, 0] = torch.nan  # variable a observed at odd cells only
    preds = [{"data": torch.full((1, 1, n_members, grid, 2), float(i))} for i in range(len(steps))]
    preds[0]["data"][:, :, 1] += 2.0  # members differ at DA cycle 1
    return pl_module, preds, {"data": batch}


def test_da_increment_plot_fields_stats_and_dumps(tmp_path: Path) -> None:
    pl_module, preds, batch = _da_module()
    cb = DAIncrementPlot(
        parameters=["a", "b", "missing"],
        plotting_settings=PlottingSettings(asynchronous=False, save_basedir=str(tmp_path)),
    )
    cb.post_processors = {"data": lambda x, **_: x}  # identity denormalisation

    steps = cb._compute_and_accumulate(pl_module, preds, batch)["data"]
    assert [(label, is_da, bi) for label, is_da, bi, _ in steps] == [
        ("rstep0", True, 1),
        ("rstep1", True, 2),
        ("rstep2", False, 3),
    ]
    obs_b = batch["data"][0, 2, 0, :, 1].numpy()
    np.testing.assert_allclose(steps[1][3]["b"]["omf"], obs_b - 1.0)  # DA cycle 2: forecast 1 everywhere
    assert np.isnan(steps[0][3]["a"]["obs"][::2]).all()
    # cycle 1 members are [0, 2, 0] -> mean 2/3, unbiased std
    np.testing.assert_allclose(steps[0][3]["a"]["spread"], np.full(6, np.std([0, 2, 0], ddof=1)), rtol=1e-6)

    cb._plot(MagicMock(logger=None), pl_module, ["data"], None, batch, batch_idx=0, epoch=0, steps={"data": steps})
    dump = np.load(tmp_path / "da_increments" / "data_batch0000_epoch000.npz")
    assert bool(dump["rstep0_is_da"]) and not bool(dump["rstep2_is_da"])
    np.testing.assert_allclose(dump["rstep1/b/omf"], obs_b - 1.0)
    assert (tmp_path / "plots" / "da_increment_data_rstep0_batch0000_rank0_epoch000.jpg").exists()
    assert (tmp_path / "plots" / "da_increment_data_rstep1_batch0000_rank0_epoch000.jpg").exists()
    assert not (tmp_path / "plots" / "da_increment_data_rstep2_batch0000_rank0_epoch000.jpg").exists()

    cb.on_validation_epoch_end(MagicMock(current_epoch=0), pl_module)
    stats = json.loads((tmp_path / "da_increments" / "stats_epoch000.json").read_text())
    assert stats["data"]["rstep0"]["a"]["nobs"] == 3
    assert stats["data"]["rstep1"]["b"]["nobs"] == 6
    assert stats["data"]["rstep2"]["b"]["omf_rms"] == pytest.approx(
        float(np.sqrt(np.mean((batch["data"][0, 3, 0, :, 1].numpy() - 2.0) ** 2))),
    )
    assert cb._sums == {}


def test_da_increment_plot_applies_corrector_to_da_cycles() -> None:
    pl_module, preds, batch = _da_module()

    class _Corrector(torch.nn.Module):
        def forward(self, y_hat: torch.Tensor, cvars: torch.Tensor) -> torch.Tensor:
            del cvars
            return y_hat + 10.0

    pl_module.corrector = torch.nn.ModuleDict({"data": _Corrector()})
    pl_module.task.get_targets.return_value = {"data": torch.zeros(1, 1, 1, 6, 3)}
    pl_module.data_indices["data"].data.input = SimpleNamespace(corrector=torch.tensor([2]))
    cb = DAIncrementPlot(parameters=["b"], plotting_settings=PlottingSettings(asynchronous=False))
    cb.post_processors = {"data": lambda x, **_: x}
    steps = cb._compute_and_accumulate(pl_module, preds, batch)["data"]
    f = steps[1][3]["b"]
    np.testing.assert_allclose(f["fc_mean"], f["fc_raw_mean"] + 10.0)
    np.testing.assert_allclose(f["omf_raw"] - f["omf"], 10.0)
