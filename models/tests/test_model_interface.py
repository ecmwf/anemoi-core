# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch_geometric.data import HeteroData

from anemoi.models.data import Batch
from anemoi.models.interface import AnemoiModelInterface


def _projection_graph() -> HeteroData:
    graph = HeteroData()
    graph["source"].num_nodes = 2
    graph["projected"].num_nodes = 1
    graph["source", "to", "projected"].edge_index = torch.tensor([[0, 1], [0, 0]])
    return graph


class _GraphModel(torch.nn.Module):
    """Stand-in model: like the real ones, it receives the static graph from the interface."""

    def __init__(self, *, static_graph_data, dynamic_graph_config, **kwargs) -> None:
        super().__init__()
        self.received_graph = static_graph_data


def test_interface_passes_complete_graph_to_spatial_preprocessor(tmp_path) -> None:
    graph_path = tmp_path / "graph.pt"
    torch.save(_projection_graph(), graph_path)
    config = OmegaConf.create(
        {
            "data": {
                "datasets": {
                    "projected": {
                        "processors": {},
                        "spatial_processor": {
                            "_target_": "anemoi.models.preprocessing.cross_grid_projector.CrossGridProjector",
                            "edges_name": ["source", "to", "projected"],
                        },
                    }
                },
            },
            "graph": {"overwrite": False},
            "system": {"input": {"graph": str(graph_path)}},
            "model": {"model": {"_target_": f"{__name__}._GraphModel", "hidden_nodes_name": "projected"}},
        }
    )
    model_interface = AnemoiModelInterface.__new__(AnemoiModelInterface)
    torch.nn.Module.__init__(model_interface)
    model_interface.config = config
    model_interface.statistics = {}
    model_interface.statistics_tendencies = None
    model_interface.data_indices = {}
    model_interface.data_types = {"source": "gridded"}
    model_interface.n_step_input = {}
    model_interface.n_step_output = {}

    model_interface._build_model()

    # The interface loads the graph and hands the same object to the model.
    assert model_interface.graph_data is model_interface.model.received_graph
    projector = model_interface.spatial_pre_processors["projected"]
    projected, grid_shard_sizes = projector(torch.tensor([[[[[1.0], [3.0]]]]]))

    assert grid_shard_sizes is None
    torch.testing.assert_close(projected, torch.tensor([[[[[2.0]]]]]))


# ── Time: the model's input/output offsets through predict_step ─────────────

_HOUR = datetime.timedelta(hours=1)
_REF = datetime.datetime(2024, 1, 1, 12)
_INPUT_OFFSETS = (-6 * _HOUR, 0 * _HOUR)
_OUTPUT_OFFSETS = (6 * _HOUR,)


class _Identity(torch.nn.Module):
    def forward(self, x, in_place=False, **_kwargs):
        del in_place
        return x


def _timed_interface() -> AnemoiModelInterface:
    """An interface that knows its offsets, whose model predicts noise on the target template."""
    model_interface = AnemoiModelInterface.__new__(AnemoiModelInterface)
    torch.nn.Module.__init__(model_interface)
    model_interface.statistics = {"data": {}}
    model_interface.statistics_tendencies = None
    model_interface.data_indices = {"data": SimpleNamespace(name_to_index={"var": 0})}
    model_interface.n_step_input = {"data": 2}
    model_interface.n_step_output = {"data": 1}
    model_interface.input_offsets = {"data": _INPUT_OFFSETS}
    model_interface.output_offsets = {"data": _OUTPUT_OFFSETS}
    model_interface.pre_processors = {"data": _Identity()}
    model_interface.post_processors = {"data": _Identity()}
    model_interface.model = SimpleNamespace(
        predict_step=lambda x, target_template, **_kwargs: Batch(
            {name: template.randn(torch.float32) for name, template in target_template.items()}
        ),
    )
    return model_interface


def _payload(n_steps: int, **time) -> dict:
    return {
        "values": torch.zeros(n_steps, 1, 3, 1),
        "data_type": "gridded",
        "variables": ["var"],
        "latitudes": [0.0, 1.0, 2.0],
        "longitudes": [0.0, 1.0, 2.0],
        "layout": ("time", "ensemble", "grid", "variables"),
        **time,
    }


def test_predict_step_returns_the_output_offsets_from_the_input_reference() -> None:
    model_interface = _timed_interface()
    template = {"data": {key: value for key, value in _payload(1).items() if key != "values"}}

    undated = model_interface.predict_step({"data": _payload(2)}, target_template=template)
    dated = model_interface.predict_step({"data": _payload(2, reference_date=_REF)}, target_template=template)

    assert undated["data"]["time_offsets"] == _OUTPUT_OFFSETS
    assert "reference_date" not in undated["data"]
    assert dated["data"]["time_offsets"] == _OUTPUT_OFFSETS
    assert dated["data"]["reference_date"] == _REF


def test_predict_step_rejects_inputs_at_other_offsets() -> None:
    model_interface = _timed_interface()
    template = {"data": {key: value for key, value in _payload(1).items() if key != "values"}}
    payload = _payload(2, time_offsets=(-12 * _HOUR, 0 * _HOUR), reference_date=_REF)

    with pytest.raises(ValueError, match="model takes them at \\[-6h, 0h\\]"):
        model_interface.predict_step({"data": payload}, target_template=template)


def test_interface_offsets_must_count_the_steps() -> None:
    from anemoi.models.interface import _checked_offsets

    assert _checked_offsets({"data": list(_INPUT_OFFSETS)}, {"data": 2}, "input") == {"data": _INPUT_OFFSETS}
    with pytest.raises(ValueError, match="takes 1 input steps but was given the input offsets \\[-6h, 0h\\]"):
        _checked_offsets({"data": list(_INPUT_OFFSETS)}, {"data": 1}, "input")
