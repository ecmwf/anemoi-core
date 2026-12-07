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
from omegaconf import DictConfig
from torch import nn
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.output_smoother import OutputSmoother
from anemoi.models.layers.output_smoother import match_variables
from anemoi.models.models.ens_encoder_processor_decoder import AnemoiEnsModelEncProcDec


def _graph() -> HeteroData:
    """Reduced-Gaussian-like grid of ~1000 nodes (about 600 km spacing)."""
    lats, lons = [], []
    for lat in np.linspace(-85.0, 85.0, 30):
        n_lon = max(4, int(60 * np.cos(np.deg2rad(lat))))
        lats.extend([lat] * n_lon)
        lons.extend(np.linspace(0.0, 360.0, n_lon, endpoint=False))
    graph = HeteroData()
    graph["data"].x = torch.tensor(np.deg2rad(np.stack([lats, lons], axis=1)), dtype=torch.float32)
    graph["data"].num_nodes = len(lats)
    return graph


GRAPH = _graph()
N = GRAPH["data"].num_nodes
SIGMA = 600.0 / 6371.0


def _smoother(channels: list[int]) -> OutputSmoother:
    return OutputSmoother(GRAPH, "data", channels, num_nearest_neighbours=16, sigma=SIGMA)


def test_match_variables_keeps_output_order() -> None:
    names = ["z_500", "2t", "t_850", "msl", "u_250"]
    assert match_variables(names, ["t_*", "z_*", "msl"]) == ["z_500", "t_850", "msl"]


def test_constants_kept_noise_damped_other_channels_untouched() -> None:
    torch.manual_seed(0)
    smoother = _smoother([0, 2])
    x = torch.randn(2, 1, 3, N, 3)
    x[..., 0] += 5.0
    y = smoother(x)
    torch.testing.assert_close(y[..., 1], x[..., 1])  # not selected
    # white noise: the variance drops; the mean (5) stays
    assert float(y[..., 0].var()) < 0.5 * float(x[..., 0].var())
    assert float(y[..., 0].mean()) == pytest.approx(5.0, abs=0.1)
    const = torch.full((1, 1, 1, N, 3), 7.0)
    torch.testing.assert_close(smoother(const), const)  # rows sum to 1


def test_gradients_pass_and_sharded_grid_rejected() -> None:
    smoother = _smoother([1])
    x = torch.randn(1, 1, 2, N, 2, requires_grad=True)
    smoother(x).sum().backward()
    assert x.grad is not None
    assert torch.equal(x.grad[..., 0], torch.ones_like(x.grad[..., 0]))
    with pytest.raises(ValueError, match="full grid"):
        smoother(torch.randn(1, 1, 1, N - 1, 2))


def _model(smoothing: dict) -> AnemoiEnsModelEncProcDec:
    names = ["cos_latitude", "z_500", "t_850", "2t", "msl"]
    model = AnemoiEnsModelEncProcDec.__new__(AnemoiEnsModelEncProcDec)
    nn.Module.__init__(model)
    model._graph_data = GRAPH
    model.data_indices = {
        "data": IndexCollection(
            DictConfig({"forcing": ["cos_latitude"], "diagnostic": []}), {n: i for i, n in enumerate(names)}
        ),
    }
    model.dataset_names = ["data"]
    model.n_step_output = 1
    model.boundings = {"data": []}
    model._build_output_smoothers(smoothing)
    return model


def test_assemble_output_smooths_only_the_configured_outputs() -> None:
    model = _model({"data": {"variables": ["z_*", "msl"], "num_nearest_neighbours": 16, "sigma": SIGMA}})
    out_index = model.data_indices["data"].model.output.name_to_index
    batch_size, ens = 1, 2
    torch.manual_seed(1)
    x_out = torch.randn(batch_size * ens * N, len(out_index))
    y = model._assemble_output(x_out, None, batch_size, batch_size * ens, torch.float32, dataset_name="data")
    raw = x_out.reshape(batch_size, 1, ens, N, -1)
    for name in ("t_850", "2t"):
        torch.testing.assert_close(y[..., out_index[name]], raw[..., out_index[name]])
    for name in ("z_500", "msl"):
        assert float(y[..., out_index[name]].var()) < 0.5 * float(raw[..., out_index[name]].var())


def test_no_smoothing_by_default_and_bad_config_raises() -> None:
    assert len(_model({}).output_smoothers) == 0
    with pytest.raises(ValueError, match="match no output"):
        _model({"data": {"variables": ["q_*"], "num_nearest_neighbours": 8, "sigma": SIGMA}})
