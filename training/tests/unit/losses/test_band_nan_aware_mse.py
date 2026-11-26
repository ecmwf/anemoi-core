# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""BandNaNAwareMSELoss: NaN-aware MSE over a latitude band, and metric_keys of validation metrics."""

from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import DictConfig
from pydantic import TypeAdapter
from pydantic import ValidationError

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import BandNaNAwareMSELoss
from anemoi.training.losses import NaNAwareMSELoss
from anemoi.training.losses import get_loss_function
from anemoi.training.schemas.training import BandNaNAwareMSELossSchema
from anemoi.training.schemas.training import LossSchemas
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

GRIDDED = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
LATS = torch.tensor([-60.0, -30.0, -10.0, 0.0, 10.0, 30.0, 60.0, 90.0])


def _coordinates(lats: torch.Tensor) -> torch.Tensor:
    return torch.deg2rad(torch.stack([lats, torch.zeros_like(lats)], dim=-1))


def _gridded(values: torch.Tensor) -> GriddedSource:
    return GriddedSource(
        name="data",
        values=values,
        variables=[f"v{i}" for i in range(values.shape[-1])],
        statistics={},
        coordinates=_coordinates(LATS),
        layout=GRIDDED,
    )


@pytest.mark.parametrize(
    ("lat_min", "lat_max", "cells"),
    [(-90.0, -20.0, [0, 1]), (-20.0, 20.0, [2, 3, 4]), (20.0, 90.0, [5, 6, 7])],
)
def test_band_nan_aware_mse_is_band_mean(lat_min: float, lat_max: float, cells: list[int]) -> None:
    band = BandNaNAwareMSELoss(lat_min, lat_max)
    band.add_scaler(TensorDim.GRID, torch.full((8,), 1.0 / 8), name="node_weights")
    pred = torch.randn(1, 1, 1, 8, 2, generator=torch.Generator().manual_seed(0))
    target = torch.randn(1, 1, 1, 8, 2, generator=torch.Generator().manual_seed(1))
    target[..., 1, 0] = torch.nan
    target[..., 4, 1] = torch.nan

    out = band(_gridded(pred), _gridded(target), squash=False)

    for var in range(2):
        valid = [c for c in cells if not torch.isnan(target[0, 0, 0, c, var])]
        expected = torch.mean((pred[0, 0, 0, valid, var] - target[0, 0, 0, valid, var]) ** 2)
        torch.testing.assert_close(out[var], expected)


def test_band_nan_aware_mse_ignores_outside_band() -> None:
    band = BandNaNAwareMSELoss(-90.0, -20.0)
    target = torch.zeros(1, 1, 1, 8, 1)
    target[..., 2:, :] = 100.0  # large errors outside the SH band only
    assert band(_gridded(torch.zeros(1, 1, 1, 8, 1)), _gridded(target)).item() == 0.0


def test_band_nan_aware_mse_on_tabular_rows() -> None:
    """Tabular rows are located by their own coordinates: only the in-band observations are scored."""
    layout = TensorLayout(grid=0, variables=1)
    rows = [LATS[:4], LATS[4:]]  # sample 0 has SH rows, sample 1 has none

    def tabular(samples: list[torch.Tensor]) -> TabularSource:
        return TabularSource(
            name="obs",
            values=samples,
            variables=["v0"],
            statistics={},
            coordinates=[_coordinates(lats) for lats in rows],
            layout=layout,
            boundaries=[(slice(0, len(lats)),) for lats in rows],
            timedeltas=[torch.zeros(len(lats)) for lats in rows],
        )

    target = tabular([torch.tensor([[1.0], [3.0], [100.0], [100.0]]), torch.full((4, 1), 100.0)])
    pred = tabular([torch.zeros(4, 1), torch.zeros(4, 1)])
    out = BandNaNAwareMSELoss(-90.0, -20.0)(pred, target)
    # sample 0: mean of 1 and 9 over its two SH rows; sample 1 has no SH row and contributes 0
    torch.testing.assert_close(out, torch.tensor((1.0 + 9.0) / 2 / 2))


def test_band_nan_aware_mse_from_factory() -> None:
    data_indices = IndexCollection(DictConfig({"forcing": [], "diagnostic": []}), {"a": 0})
    config = DictConfig(
        {"_target_": "anemoi.training.losses.BandNaNAwareMSELoss", "lat_min": -20.0, "lat_max": 20.0, "scalers": []},
    )
    metric = get_loss_function(config, scalers={}, data_indices=data_indices)
    inner = getattr(metric, "loss", metric)
    assert isinstance(inner, BandNaNAwareMSELoss)
    pred, target = _gridded(torch.zeros(1, 1, 1, 8, 1)), _gridded(torch.ones(1, 1, 1, 8, 1))
    out = metric(pred, target, pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_OUTPUT)
    torch.testing.assert_close(out, torch.tensor(8.0))  # N * band mean without node weights


def test_band_nan_aware_mse_rejects_bad_bands() -> None:
    with pytest.raises(ValueError, match="below"):
        BandNaNAwareMSELoss(20.0, -20.0)
    adapter = TypeAdapter(LossSchemas)
    config = {"_target_": "anemoi.training.losses.BandNaNAwareMSELoss", "scalers": [], "lat_min": -20.0}
    schema = adapter.validate_python({**config, "lat_max": 20.0, "metric_keys": ["z_500"]})
    assert isinstance(schema, BandNaNAwareMSELossSchema)
    assert schema.metric_keys == ["z_500"]
    with pytest.raises(ValidationError, match="below"):
        adapter.validate_python({**config, "lat_max": -30.0})


def _val_metrics_module(metrics: dict) -> MagicMock:
    module = MagicMock(spec=BaseTrainingModule)
    module._postprocess_dataset_view = lambda view, *_args, **_kwargs: view
    module.metrics = {"data": torch.nn.ModuleDict(metrics)}
    module.val_metric_ranges = {"data": {"a": [0], "b": [1], "all": [0, 1]}}
    module.model_comm_group = None
    return module


def test_band_metric_keys_limit_logged_ranges() -> None:
    module = _val_metrics_module(
        {"mse": NaNAwareMSELoss(), "mse_sh": BandNaNAwareMSELoss(-90.0, -20.0, metric_keys=["a"])},
    )
    pred, target = _gridded(torch.zeros(1, 1, 1, 8, 2)), _gridded(torch.ones(1, 1, 1, 8, 2))

    logged = BaseTrainingModule.calculate_val_metrics(module, pred, target, dataset_name="data", step=0)

    assert sorted(logged) == [
        "mse_metric/data/a/1",
        "mse_metric/data/all/1",
        "mse_metric/data/b/1",
        "mse_sh_metric/data/a/1",
    ]


def test_unknown_metric_keys_raise() -> None:
    metrics = torch.nn.ModuleDict({"mse_sh": BandNaNAwareMSELoss(-90.0, -20.0, metric_keys=["z_500"])})
    with pytest.raises(ValueError, match="z_500"):
        BaseTrainingModule._check_metric_keys(metrics, {"a": [0], "all": [0]})
    BaseTrainingModule._check_metric_keys(torch.nn.ModuleDict({"mse": NaNAwareMSELoss()}), {"a": [0]})
