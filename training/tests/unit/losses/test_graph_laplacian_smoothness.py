# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch
from omegaconf import DictConfig
from pydantic import TypeAdapter
from pytest_mock import MockerFixture
from torch_geometric.data import HeteroData

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources.gridded import GriddedSource
from anemoi.training.losses import CombinedLoss, GraphLaplacianSmoothnessLoss, get_loss_function
from anemoi.training.schemas.training import CombinedLossSchema, LossSchemas


def _view(data: torch.Tensor) -> GriddedSource:
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"v{i}" for i in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[-2], 2, device=data.device),
        layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
    )


@pytest.fixture
def graph_data() -> HeteroData:
    """Four nodes, each joined to itself and two or three neighbours, with uneven weights."""
    graph = HeteroData()
    graph["data"].num_nodes = 4
    graph["data", "to", "data"].edge_index = torch.tensor(
        [
            [0, 1, 2, 1, 0, 2, 3, 2, 0, 1, 3, 3, 2],
            [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3],
        ],
    )
    graph["data", "to", "data"].weight = torch.tensor(
        [1.0, 0.5, 1.5, 2.0, 1.0, 0.25, 0.75, 3.0, 0.2, 0.3, 0.5, 1.0, 1.0],
    )
    return graph


def _loss_graph(row_normalize: bool) -> dict[str, object]:
    return {"edges_name": ["data", "to", "data"], "edge_weight_attribute": "weight", "row_normalize": row_normalize}


def _reference_score(pred: torch.Tensor, graph: HeteroData, row_normalize: bool) -> torch.Tensor:
    """Laplacian worked out edge by edge, squared and averaged over the members: (batch, time, grid, variable)."""
    store = graph["data", "to", "data"]
    src, dst = store.edge_index
    weights = store.weight.to(pred.dtype)
    keep = src != dst
    src, dst, weights = src[keep], dst[keep], weights[keep]
    laplacian = torch.zeros_like(pred)
    for node in range(pred.shape[-2]):
        rows = dst == node
        node_weights = weights[rows]
        if row_normalize:
            node_weights = node_weights / node_weights.sum()
        differences = pred[..., node : node + 1, :] - pred[..., src[rows], :]
        laplacian[..., node, :] = (differences * node_weights.view(-1, 1)).sum(dim=-2)
    return laplacian.square().mean(dim=2)


def _inputs(ensemble_size: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    pred = torch.randn(2, 2, ensemble_size, 4, 3, dtype=torch.float64, generator=generator)
    target = torch.randn(2, 2, 1, 4, 3, dtype=torch.float64, generator=generator)
    return pred, target


@pytest.mark.parametrize("row_normalize", [True, False])
@pytest.mark.parametrize("ensemble_size", [1, 3])
def test_laplacian_smoothness_matches_edge_by_edge_reference(
    graph_data: HeteroData,
    row_normalize: bool,
    ensemble_size: int,
) -> None:
    pred, target = _inputs(ensemble_size)
    loss = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(row_normalize), graph_data=graph_data)

    actual = loss(_view(pred), _view(target), squash=False)
    # Gridded losses sum over time and grid and average over the batch.
    expected = _reference_score(pred, graph_data, row_normalize).sum(dim=(1, 2)).mean(dim=0)

    torch.testing.assert_close(actual, expected)


def test_laplacian_smoothness_is_zero_for_a_constant_field(graph_data: HeteroData) -> None:
    pred = torch.full((1, 1, 2, 4, 2), 3.5, dtype=torch.float64)
    loss = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data)

    torch.testing.assert_close(loss(_view(pred), _view(pred[:, :, :1])), torch.zeros((), dtype=torch.float64))


def test_laplacian_smoothness_does_not_read_the_target(graph_data: HeteroData) -> None:
    pred, target = _inputs(ensemble_size=2)
    missing_target = torch.full_like(target, torch.nan)
    loss = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data)

    gradients = []
    values = []
    for current_target in (target, missing_target):
        current_pred = pred.clone().requires_grad_()
        value = loss(_view(current_pred), _view(current_target))
        value.backward()
        values.append(value.detach())
        gradients.append(current_pred.grad)

    assert torch.isfinite(values[1])
    torch.testing.assert_close(values[0], values[1])
    torch.testing.assert_close(gradients[0], gradients[1])


def _reference_score_with_nans(pred: torch.Tensor, graph: HeteroData, row_normalize: bool) -> torch.Tensor:
    """Laplacian over the neighbours present, point by point; NaN where a node does not count."""
    store = graph["data", "to", "data"]
    src, dst = store.edge_index
    weights = store.weight.to(pred.dtype)
    keep = src != dst
    src, dst, weights = src[keep], dst[keep], weights[keep]
    batch, time, members, nodes, variables = pred.shape
    score = torch.full_like(pred, torch.nan)
    for b in range(batch):
        for t in range(time):
            for e in range(members):
                for v in range(variables):
                    field = pred[b, t, e, :, v]
                    for node in range(nodes):
                        rows = dst == node
                        node_weights = weights[rows]
                        if row_normalize:
                            node_weights = node_weights / node_weights.sum()
                        neighbours = field[src[rows]]
                        present = torch.isfinite(neighbours)
                        if not torch.isfinite(field[node]) or not present.any():
                            continue
                        node_weights = node_weights[present]
                        if row_normalize:
                            node_weights = node_weights / node_weights.sum()
                        laplacian = (node_weights * (field[node] - neighbours[present])).sum()
                        score[b, t, e, node, v] = laplacian.square()
    return score.mean(dim=2)


@pytest.mark.parametrize("row_normalize", [True, False])
def test_laplacian_smoothness_leaves_out_missing_predictions(graph_data: HeteroData, row_normalize: bool) -> None:
    pred, target = _inputs(ensemble_size=2)
    # Node 1 is missing in one member, so nodes 0 and 2 lose a neighbour and node 1 drops out. Node 2
    # is missing in every member of the second sample, which also leaves node 3 with no neighbour.
    pred[0, 0, 0, 1, 0] = torch.nan
    pred[1, :, :, 2, 2] = torch.nan
    actual_pred = pred.clone().requires_grad_()
    reference_pred = pred.clone().requires_grad_()
    loss = GraphLaplacianSmoothnessLoss(
        loss_graph=_loss_graph(row_normalize),
        graph_data=graph_data,
        ignore_nans=True,
    )

    actual = loss(_view(actual_pred), _view(target), squash=False)
    actual.sum().backward()
    reference = _reference_score_with_nans(reference_pred, graph_data, row_normalize)
    expected = torch.nan_to_num(reference, nan=0.0).sum(dim=(1, 2)).mean(dim=0)
    expected.sum().backward()

    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(actual_pred.grad).all()
    torch.testing.assert_close(actual_pred.grad, torch.nan_to_num(reference_pred.grad, nan=0.0))


def test_laplacian_smoothness_matches_plain_path_without_missing_values(graph_data: HeteroData) -> None:
    pred, target = _inputs(ensemble_size=2)
    plain = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data)
    masked = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data, ignore_nans=True)

    torch.testing.assert_close(masked(_view(pred), _view(target)), plain(_view(pred), _view(target)))


def test_laplacian_smoothness_is_nan_for_missing_predictions_without_ignore_nans(graph_data: HeteroData) -> None:
    pred, target = _inputs(ensemble_size=2)
    pred[0, 0, 0, 1, 0] = torch.nan
    loss = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data)

    assert torch.isnan(loss(_view(pred), _view(target)))


def test_laplacian_smoothness_ignores_self_edges(graph_data: HeteroData) -> None:
    store = graph_data["data", "to", "data"]
    keep = store.edge_index[0] != store.edge_index[1]
    open_graph = HeteroData()
    open_graph["data"].num_nodes = 4
    open_graph["data", "to", "data"].edge_index = store.edge_index[:, keep]
    open_graph["data", "to", "data"].weight = store.weight[keep]
    pred, target = _inputs(ensemble_size=2)

    closed = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data)
    opened = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=open_graph)

    torch.testing.assert_close(closed(_view(pred), _view(target)), opened(_view(pred), _view(target)))


def test_laplacian_smoothness_gradient_matches_autograd_reference(graph_data: HeteroData) -> None:
    pred, target = _inputs(ensemble_size=3)
    actual_pred = pred.clone().requires_grad_()
    reference_pred = pred.clone().requires_grad_()
    loss = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data)

    loss(_view(actual_pred), _view(target)).backward()
    _reference_score(reference_pred, graph_data, row_normalize=True).sum(dim=(1, 2)).mean(dim=0).mean().backward()

    torch.testing.assert_close(actual_pred.grad, reference_pred.grad)


def test_laplacian_smoothness_shards_only_the_prediction(
    graph_data: HeteroData,
    mocker: MockerFixture,
) -> None:
    pred, target = _inputs(ensemble_size=2)
    transposed = []

    def record(tensor: torch.Tensor, *_args: object) -> torch.Tensor:
        transposed.append(tensor)
        return tensor

    mocker.patch("anemoi.training.losses.graph_laplacian_smoothness.all_to_all_transpose", side_effect=record)
    mocker.patch("anemoi.training.losses.graph_score_base.all_to_all_transpose", side_effect=record)
    mocker.patch("anemoi.training.losses.graph_laplacian_smoothness.get_shard_sizes", return_value=[3])
    mocker.patch("anemoi.training.losses.base.reduce_tensor", side_effect=lambda tensor, _group: tensor)
    loss = GraphLaplacianSmoothnessLoss(loss_graph=_loss_graph(True), graph_data=graph_data)

    result = loss(
        _view(pred),
        _view(target),
        grid_shard_slice=slice(0, 4),
        grid_shard_sizes=[4],
        grid_dim=3,
        group=object(),
    )

    # One exchange gathers the prediction, the other hands the score back grid-sharded.
    assert len(transposed) == 2
    assert transposed[0] is pred
    assert loss.needs_shard_layout_info
    torch.testing.assert_close(result, loss(_view(pred), _view(target)))


def test_laplacian_smoothness_schema_and_factory(graph_data: HeteroData) -> None:
    config = {
        "_target_": "anemoi.training.losses.combined.CombinedLoss",
        "scalers": [],
        "loss_weights": [1.0, 0.05],
        "losses": [
            {"_target_": "anemoi.training.losses.MSELoss", "scalers": []},
            {
                "_target_": "anemoi.training.losses.GraphLaplacianSmoothnessLoss",
                "scalers": [],
                "loss_graph": _loss_graph(True),
            },
        ],
    }
    direct = TypeAdapter(LossSchemas).validate_python(config["losses"][1])
    combined_schema = CombinedLossSchema.model_validate(config)
    combined = get_loss_function(DictConfig(config), graph_data=graph_data, data_node_name="data")
    pred, target = _inputs(ensemble_size=1)

    assert direct.target_ == "anemoi.training.losses.GraphLaplacianSmoothnessLoss"
    assert combined_schema.losses[1].loss_graph.row_normalize is True
    assert isinstance(combined, CombinedLoss)
    assert isinstance(combined.losses[1], GraphLaplacianSmoothnessLoss)
    assert torch.isfinite(combined(_view(pred), _view(target)))
