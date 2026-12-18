# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from pathlib import Path

import pytest
import test_icon_wavelet
import torch
from hydra import compose
from hydra import initialize_config_module
from omegaconf import DictConfig
from pydantic import TypeAdapter
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import ICONWaveletAMSELoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.schemas.training import LossSchemas
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

small_icon_grid = test_icon_wavelet.small_icon_grid


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"))],
)
def test_icon_wavelet_preset_optimizer_step(small_icon_grid: tuple[Path, torch.Tensor], device: str) -> None:
    grid_path, coordinates = small_icon_grid
    with initialize_config_module(config_module="anemoi.training.config", version_base=None):
        config = compose(
            config_name="config",
            overrides=[
                "training/training_loss=icon_wavelet",
                f'training.training_loss.datasets.data.grid_path="{grid_path}"',
            ],
        )
    loss_config = config.training.training_loss.datasets.data
    TypeAdapter(LossSchemas).validate_python(loss_config)

    graph = HeteroData()
    graph["data"].x = coordinates.float()
    data_indices = IndexCollection(DictConfig({"forcing": [], "diagnostic": [], "target": []}), {"a": 0, "b": 1})
    loss = get_loss_function(
        loss_config,
        scalers={
            "pressure_level": (TensorDim.VARIABLE, torch.ones(2)),
            "general_variable": (TensorDim.VARIABLE, torch.tensor([1.0, 0.75])),
            "time_steps": (TensorDim.TIME, torch.ones(1)),
        },
        data_indices=data_indices,
        graph_data=graph,
        data_node_name="data",
    ).to(device)
    assert isinstance(loss, LossVariableMapper)
    assert isinstance(loss.loss, ICONWaveletAMSELoss)
    assert all(buffer.device.type == device for buffer in loss.loss.buffers())

    lat, lon = coordinates.to(device=device, dtype=torch.float32).T
    features = torch.stack((torch.sin(3 * lon) * lat.cos(), lat.cos()), dim=-1)[None, None, None]
    target = torch.stack((torch.sin(3 * (lon + 0.25)) * lat.cos(), torch.cos(2 * lat)), dim=-1)[None, None, None]
    model = torch.nn.Linear(2, 2, bias=False, device=device)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2, device=device))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
        prediction = model(features)
        before = loss(prediction, target, pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_OUTPUT)
    assert prediction.dtype == (torch.float16 if device == "cuda" else torch.float32)
    assert before.ndim == 0
    assert before.device.type == device
    assert before.dtype == torch.float32
    assert torch.isfinite(before) and before > 0

    before.backward()
    assert model.weight.grad is not None
    assert torch.isfinite(model.weight.grad).all()
    assert torch.count_nonzero(model.weight.grad) > 0
    optimizer.step()

    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
        after = loss(model(features), target, pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_OUTPUT)
    assert torch.isfinite(after)
    assert 0 <= after < before
