# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.graph_provider import ProjectionGraphProvider
from anemoi.training.diagnostics.callbacks.scale_errors import MultiscaleErrorPlot
from anemoi.training.diagnostics.callbacks.scale_errors import band_decompose
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.multiscale import MultiscaleLossWrapper
from anemoi.training.tasks import DAForecaster

N_GRID = 6
VARS = ["z_500", "t_850", "cos_latitude"]


def _ring_provider(weight: float) -> ProjectionGraphProvider:
    """Smoother over a ring of N_GRID nodes: each node averages itself and its neighbours."""
    src, dst = [], []
    for i in range(N_GRID):
        for j in (i - 1, i, i + 1):
            src.append(j % N_GRID)
            dst.append(i)
    graph = HeteroData()
    graph["data"].num_nodes = N_GRID
    graph[("data", "to", "data")].edge_index = torch.tensor([src, dst])
    graph[("data", "to", "data")].edge_weight = torch.full((len(src),), weight)
    return ProjectionGraphProvider(
        graph=graph,
        edges_name=("data", "to", "data"),
        edge_weight_attribute="edge_weight",
        row_normalize=False,
    )


class RecordingLoss(BaseLoss):
    """Per-scale loss that records what the multiscale wrapper hands it."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def forward(self, pred: torch.Tensor, target: torch.Tensor, squash: bool = True, **kwargs) -> torch.Tensor:
        del squash, kwargs
        self.seen.append((pred.clone(), target.clone()))
        return pred.new_tensor(0.0)


@pytest.fixture
def wrapper(monkeypatch: pytest.MonkeyPatch) -> MultiscaleLossWrapper:
    providers = [_ring_provider(0.2), _ring_provider(0.3), None]  # coarsest first, full resolution last
    monkeypatch.setattr(MultiscaleLossWrapper, "_load_smoothing_matrices", lambda *_args, **_kwargs: providers)
    return MultiscaleLossWrapper(per_scale_loss=RecordingLoss(), weights=[1.0, 1.0, 1.0])


def _tensors(n_members: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    pred = torch.randn((1, 1, n_members, N_GRID, 2), generator=gen)
    target = torch.randn((1, 1, 1, N_GRID, 2), generator=gen)
    target[..., 1, 0] = torch.nan
    target[..., 4, 1] = torch.nan
    return pred, target


def test_bands_match_what_the_loss_scores(wrapper: MultiscaleLossWrapper) -> None:
    pred, target = _tensors()
    wrapper(pred, target)
    bands = band_decompose(wrapper, pred, target)
    assert len(bands) == len(wrapper.loss.seen) == 3
    for (band_pred, band_target), (seen_pred, seen_target) in zip(bands, wrapper.loss.seen, strict=True):
        torch.testing.assert_close(band_pred, seen_pred)
        torch.testing.assert_close(band_target, seen_target, equal_nan=True)


def test_bands_telescope_to_the_masked_field(wrapper: MultiscaleLossWrapper) -> None:
    pred, target = _tensors()
    bands = band_decompose(wrapper, pred, target)
    missing = torch.isnan(target)
    torch.testing.assert_close(sum(b[0] for b in bands), pred.masked_fill(missing, 0.0))
    total_target = sum(torch.nan_to_num(b[1]) for b in bands)
    torch.testing.assert_close(total_target, torch.nan_to_num(target))
    assert all(torch.isnan(b[1][missing]).all() for b in bands)


def _pl_module(wrapper: MultiscaleLossWrapper, pred: torch.Tensor, target: torch.Tensor) -> SimpleNamespace:
    task = DAForecaster(
        multistep_input=2,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 1, "maximum": 1},
        validation_rollout=1,
        da_cycles=2,
    )
    name_to_index = {name: i for i, name in enumerate(VARS)}
    data_indices = {"data": IndexCollection(DictConfig({"forcing": ["cos_latitude"], "diagnostic": []}), name_to_index)}
    n_times = len(task.get_offsets("validation"))
    batch = torch.zeros((1, n_times, 1, N_GRID, len(VARS)))
    batch[..., :2] = target  # same target at every time
    preds = [{"data": pred} for _ in task.steps("validation")]
    lat = np.linspace(-60.0, 60.0, N_GRID)
    lon = np.linspace(0.0, 300.0, N_GRID)
    pl_module = SimpleNamespace(
        task=task,
        data_indices=data_indices,
        loss={"data": wrapper},
        model=SimpleNamespace(
            pre_processors={"data": SimpleNamespace(processors={})},
            model=SimpleNamespace(
                _graph_data={"data": SimpleNamespace(x=torch.tensor(np.deg2rad(np.stack([lat, lon], 1))))},
            ),
        ),
        local_rank=0,
    )
    return pl_module, {"data": batch}, preds


def test_compute_bands_scores_and_plot(wrapper: MultiscaleLossWrapper, tmp_path: Path) -> None:
    pred, target = _tensors(n_members=4)
    pl_module, batch, preds = _pl_module(wrapper, pred, target)
    callback = MultiscaleErrorPlot(
        parameters=["z_500", "t_850", "2t"],  # 2t is not an output: skipped
        band_names=["coarse", "mid", "fine"],
        steps=["rstep0"],
    )
    callback.save_basedir = str(tmp_path)
    result = callback.compute_bands(pl_module, "data", preds, batch)
    assert result["variables"] == ["z_500", "t_850"]
    arrays = result["steps"]["rstep0"]
    assert arrays["target"].shape == (3, N_GRID, 2)
    assert np.isnan(arrays["target"][:, 1, 0]).all()

    # the scores pool the observed cells: check the full-resolution z_500 RMSE by hand
    bands = band_decompose(wrapper, pred[..., :2], target)
    err = bands[2][0][0, 0].mean(0) - bands[2][1][0, 0, 0]
    expected = float(torch.sqrt(torch.nanmean(err[:, 0] ** 2)))
    scores = callback.scores()
    assert scores["val_scale_rmse/fine/z_500/rstep0"] == pytest.approx(expected, rel=1e-6)
    assert {f"val_scale_{k}/mid/t_850/rstep0" for k in ("rmse", "spread", "ssr")} <= set(scores)

    latlons = {"data": np.rad2deg(pl_module.model.model._graph_data["data"].x.numpy())}
    callback._plot(SimpleNamespace(logger=None), pl_module, ["data"], {"data": result}, latlons, epoch=0)
    assert len(list((tmp_path / "plots").glob("scale_err_data_*_rstep0_rank0_epoch000.jpg"))) == 2


def test_band_names_must_match_the_loss(wrapper: MultiscaleLossWrapper) -> None:
    pred, target = _tensors()
    pl_module, batch, preds = _pl_module(wrapper, pred, target)
    callback = MultiscaleErrorPlot(parameters=["z_500"], band_names=["a", "b"])
    with pytest.raises(ValueError, match="band_names"):
        callback.compute_bands(pl_module, "data", preds, batch)


def test_scores_reset_each_validation_epoch(wrapper: MultiscaleLossWrapper) -> None:
    pred, target = _tensors()
    pl_module, batch, preds = _pl_module(wrapper, pred, target)
    callback = MultiscaleErrorPlot(parameters=["z_500"])
    callback.compute_bands(pl_module, "data", preds, batch)
    assert callback.scores()
    callback.on_validation_epoch_start(None, pl_module)
    assert callback.scores() == {}
