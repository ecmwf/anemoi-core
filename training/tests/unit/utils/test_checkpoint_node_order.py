# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for the check that the graph has its nodes in the same order as the checkpoint's graph."""

import pytest
import torch
from torch import nn
from torch_geometric.data import HeteroData

from anemoi.models.layers.graph import StaticGraphGeometry
from anemoi.training.checkpoint.base import CheckpointContext
from anemoi.training.checkpoint.exceptions import CheckpointIncompatibleError
from anemoi.training.checkpoint.loading.base import LoadingStrategy
from anemoi.training.checkpoint.loading.strategies import (
    ColdStartLoader,
    TransferLearningLoader,
    WeightsOnlyLoader,
)
from anemoi.training.utils.checkpoint import check_node_coordinates_match_checkpoint

LOADERS = [WeightsOnlyLoader, ColdStartLoader, TransferLearningLoader]


def _graph(hidden: torch.Tensor, data: torch.Tensor) -> HeteroData:
    graph = HeteroData()
    graph["hidden"].x = hidden
    graph["era5"].x = data
    return graph


class _Model(nn.Module):
    """A model with the graph geometry and a trainable tensor for each hidden node."""

    def __init__(self, graph: HeteroData) -> None:
        super().__init__()
        self.static_graph_geometry = StaticGraphGeometry(graph, ["hidden", "era5"])
        self.trainable_hidden = nn.Parameter(torch.zeros(graph["hidden"].num_nodes, 3))
        self.linear = nn.Linear(2, 2)


def _checkpoint(graph_data: object, model: nn.Module | None = None) -> dict:
    checkpoint = {"hyper_parameters": {"graph_data": graph_data}}
    if model is not None:
        checkpoint["state_dict"] = model.state_dict()
    return checkpoint


def test_same_node_order_passes() -> None:
    graph = _graph(torch.rand(10, 2), torch.rand(6, 2))
    check_node_coordinates_match_checkpoint(_Model(graph), _checkpoint(graph))


def test_different_node_order_raises() -> None:
    hidden, data = torch.rand(10, 2), torch.rand(6, 2)
    model = _Model(_graph(hidden[torch.randperm(10)], data))

    with pytest.raises(CheckpointIncompatibleError, match=r"hidden: \d+/10 nodes differ") as exc_info:
        check_node_coordinates_match_checkpoint(model, _checkpoint(_graph(hidden, data)))

    message = str(exc_info.value)
    assert "system.input.graph" in message
    assert "['hyper_parameters']['graph_data']" in message
    assert exc_info.value.details["mismatched_node_coordinates"]


def test_per_dataset_graphs_are_compared() -> None:
    """Older checkpoints store one graph for each dataset, with the grid as the node set ``data``."""
    hidden, data = torch.rand(10, 2), torch.rand(6, 2)
    per_dataset = HeteroData()
    per_dataset["hidden"].x = hidden
    per_dataset["data"].x = data
    model = _Model(_graph(hidden, data[torch.randperm(6)]))

    with pytest.raises(CheckpointIncompatibleError, match=r"era5: \d+/6 nodes differ"):
        check_node_coordinates_match_checkpoint(model, _checkpoint({"era5": per_dataset}))


@pytest.mark.parametrize("graph_data", [None, {}, "not a graph"])
def test_checkpoint_without_graph_is_not_checked(graph_data: object) -> None:
    model = _Model(_graph(torch.rand(10, 2), torch.rand(6, 2)))
    check_node_coordinates_match_checkpoint(model, _checkpoint(graph_data))
    check_node_coordinates_match_checkpoint(model, {})


def test_different_number_of_nodes_is_not_checked() -> None:
    """A different mesh is not a different order: the load handles the tensors with a different shape."""
    data = torch.rand(6, 2)
    model = _Model(_graph(torch.rand(8, 2), data))
    check_node_coordinates_match_checkpoint(model, _checkpoint(_graph(torch.rand(10, 2), data)))


def test_model_without_graph_geometry_is_not_checked() -> None:
    check_node_coordinates_match_checkpoint(nn.Linear(2, 2), _checkpoint(_graph(torch.rand(10, 2), torch.rand(6, 2))))


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_loader_with_same_node_order_loads(loader_cls: type[LoadingStrategy]) -> None:
    graph = _graph(torch.rand(10, 2), torch.rand(6, 2))
    checkpoint_model = _Model(graph)
    model = _Model(graph)

    loader_cls().process(CheckpointContext(model=model, checkpoint_data=_checkpoint(graph, checkpoint_model)))

    assert torch.equal(model.linear.weight, checkpoint_model.linear.weight)


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_loader_with_different_node_order_raises(loader_cls: type[LoadingStrategy]) -> None:
    """A graph built again with the same nodes in a different order must not load without an error."""
    hidden, data = torch.rand(10, 2), torch.rand(6, 2)
    checkpoint_graph = _graph(hidden, data)
    checkpoint_model = _Model(checkpoint_graph)
    with torch.no_grad():
        checkpoint_model.trainable_hidden.copy_(torch.rand(10, 3))
    model = _Model(_graph(hidden[torch.randperm(10)], data))
    before = model.trainable_hidden.detach().clone()

    with pytest.raises(CheckpointIncompatibleError, match=r"hidden: .*nodes differ"):
        loader_cls().process(
            CheckpointContext(model=model, checkpoint_data=_checkpoint(checkpoint_graph, checkpoint_model)),
        )

    # The check runs before the load, so the model is not changed.
    assert torch.equal(model.trainable_hidden, before)


def test_transfer_learning_to_a_different_mesh_loads() -> None:
    data = torch.rand(6, 2)
    checkpoint_graph = _graph(torch.rand(10, 2), data)
    checkpoint_model = _Model(checkpoint_graph)
    model = _Model(_graph(torch.rand(8, 2), data))

    result = TransferLearningLoader().process(
        CheckpointContext(model=model, checkpoint_data=_checkpoint(checkpoint_graph, checkpoint_model)),
    )

    assert torch.equal(model.linear.weight, checkpoint_model.linear.weight)
    assert "trainable_hidden" in result.metadata["skipped_params"]
