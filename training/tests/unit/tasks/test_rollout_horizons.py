# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import pytest
import torch

from anemoi.training.losses.mse import MSELoss
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.tasks.rollout_horizons import RolloutHorizons
from anemoi.training.utils.index_space import IndexSpace


def test_fixed_horizon_alignment_and_first_lead(tmp_path):
    Dataset = pytest.importorskip("netCDF4").Dataset
    grid = tmp_path / "grid.nc"
    table = tmp_path / "annual.nc"
    with Dataset(grid, "w") as ds:
        ds.uuidOfHGrid = "test-grid"
        ds.number_of_grid_used = 33
        ds.createDimension("cell", 2)
        for name, values in [("clat", [0.0, 0.1]), ("clon", [0.5, 0.6])]:
            key = ds.createVariable(name, "f8", ("cell",))
            key.units = "radian"
            key[:] = values
    with Dataset(table, "w") as ds:
        ds.uuidOfHGrid = "test-grid"
        ds.number_of_grid_used = 33
        ds.dataValues = "decorrelation time [h]"
        for name, size in [("time", 1), ("height", 2), ("ncells", 2)]:
            ds.createDimension(name, size)
        ds.createVariable("height", "i4", ("height",))[:] = [49, 57]
        ds.createVariable("T", "f4", ("time", "height", "ncells"))[:] = [[[1, 6], [12, 2]]]
        ds.createVariable("T_2M", "f4", ("time", "ncells"))[:] = [[6, 9]]
    graph = torch.tensor([[0.1, 0.6], [0.0, 0.5]])
    names = ["T_57", "CAPE_ML", "T_2M", "T_49"]
    horizons = RolloutHorizons.from_netcdf("data", table, grid, graph, names)
    pred = torch.zeros(1, 3, 1, 2, 4)
    leads = [10800, 21600, 32400]
    mask = horizons.mask(pred, leads, leads[0], None)
    expected = torch.tensor([
        [[True, True, True, True], [True, True, True, True]],
        [[False, True, True, True], [True, True, True, False]],
        [[False, True, True, False], [True, True, False, False]],
    ])
    torch.testing.assert_close(mask, expected)
    torch.testing.assert_close(
        horizons.mask(pred[..., 1:, :], leads, leads[0], slice(1, 2)), expected[:, 1:, :]
    )
    with pytest.raises(ValueError, match="one-to-one"):
        RolloutHorizons.from_netcdf("data", table, grid, graph[[0, 0]], names)
    with Dataset(grid, "a") as ds:
        ds.number_of_grid_used = 26
    with pytest.raises(ValueError, match="number_of_grid_used"):
        RolloutHorizons.from_netcdf("data", table, grid, graph, names)


def test_rollout_mask_zeroes_only_excluded_gradients():
    pred = torch.tensor([[[[[2.0, float("nan")], [3.0, 4.0]]]]], requires_grad=True)
    truth = torch.zeros_like(pred)
    active = torch.tensor([[[True, False], [False, True]]])
    score = MSELoss()(pred, truth, rollout_loss_mask=active)
    torch.testing.assert_close(score, torch.tensor(10.0))
    score.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[[[[2.0, 0.0], [0.0, 4.0]]]]]))


def test_rollout_mask_follows_variable_filtering():
    mapper = LossVariableMapper(MSELoss())
    mapper.data_indices = object()
    mapper.predicted_indices_by_layout[IndexSpace.MODEL_OUTPUT] = [1]
    mapper.target_indices_by_layout[IndexSpace.DATA_OUTPUT] = [1]
    pred = torch.ones(1, 1, 1, 1, 2, requires_grad=True)
    masked = mapper(
        pred,
        torch.zeros_like(pred),
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_OUTPUT,
        rollout_loss_mask=torch.tensor([[[True, False]]]),
    )
    torch.testing.assert_close(masked, torch.tensor(0.0))
    masked.backward()
    torch.testing.assert_close(pred.grad, torch.zeros_like(pred))


def test_parent_grid_refinement_selection(tmp_path):
    Dataset = pytest.importorskip("netCDF4").Dataset
    grid = tmp_path / "parent.nc"
    table = tmp_path / "annual.nc"
    with Dataset(grid, "w") as ds:
        ds.uuidOfHGrid = "shared-grid"
        ds.number_of_grid_used = 26
        ds.createDimension("cell", 3)
        for name, values in [("clat", [0.0, 0.1, 0.2]), ("clon", [0.5, 0.6, 0.7])]:
            variable = ds.createVariable(name, "f8", ("cell",))
            variable.units = "radian"
            variable[:] = values
        ds.createVariable("refinement_level_c", "i4", ("cell",))[:] = [4, 5, 7]
    with Dataset(table, "w") as ds:
        ds.uuidOfHGrid = "shared-grid"
        ds.number_of_grid_used = 33
        ds.dataValues = "decorrelation time [h]"
        ds.createDimension("time", 1)
        ds.createDimension("ncells", 2)
        ds.createVariable("T_2M", "f4", ("time", "ncells"))[:] = [[1, 6]]

    graph = torch.tensor([[0.1, 0.6], [0.0, 0.5]])
    names = ["T_2M", "TOT_PREC"]
    with pytest.raises(ValueError, match="number_of_grid_used"):
        RolloutHorizons.from_netcdf("data", table, grid, graph, names)
    horizons = RolloutHorizons.from_netcdf("data", table, grid, graph, names, grid_max_refinement_level=5)
    pred = torch.zeros(1, 2, 1, 2, 2)
    expected = torch.tensor([[[True, True], [True, True]], [[True, True], [False, True]]])
    torch.testing.assert_close(horizons.mask(pred, [10800, 21600], 10800, None), expected)
    with pytest.raises(ValueError, match="cell count"):
        RolloutHorizons.from_netcdf("data", table, grid, graph, names, grid_max_refinement_level=4)
    with Dataset(table, "a") as ds:
        ds.uuidOfHGrid = "other-grid"
    with pytest.raises(ValueError, match="uuidOfHGrid"):
        RolloutHorizons.from_netcdf("data", table, grid, graph, names, grid_max_refinement_level=5)
