# (C) Copyright 2024-2026 Anemoi contributors.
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
from torch_geometric.data import HeteroData

from anemoi.graphs.processors.post_process import RemoveEdgesCrossingArea
from anemoi.graphs.processors.post_process import RemoveEdgesOutsideArea
from anemoi.graphs.processors.post_process import RemoveSelfEdges
from anemoi.graphs.processors.post_process import RemoveUnconnectedNodes
from anemoi.graphs.processors.post_process import RestrictEdgeLength
from anemoi.graphs.processors.post_process import SubsetNodesInArea


def test_remove_unconnected_nodes(graph_with_isolated_nodes: HeteroData):
    processor = RemoveUnconnectedNodes(nodes_name="test_nodes", ignore=None, save_mask_indices_to_attr=None)

    assert graph_with_isolated_nodes["test_nodes"].num_nodes != 4

    processor.update_graph(graph_with_isolated_nodes)

    assert graph_with_isolated_nodes["test_nodes"].num_nodes == 4
    assert torch.equal(graph_with_isolated_nodes["test_nodes"].x, torch.tensor([[2], [3], [4], [5]]))
    assert "original_indices" not in graph_with_isolated_nodes["test_nodes"]


def test_remove_unconnected_nodes_with_indices_attr(graph_with_isolated_nodes: HeteroData):
    processor = RemoveUnconnectedNodes(
        nodes_name="test_nodes", ignore=None, save_mask_indices_to_attr="original_indices"
    )

    assert graph_with_isolated_nodes["test_nodes"].num_nodes != 4

    processor.update_graph(graph_with_isolated_nodes)

    assert graph_with_isolated_nodes["test_nodes"].num_nodes == 4
    assert torch.equal(graph_with_isolated_nodes["test_nodes"].x, torch.tensor([[2], [3], [4], [5]]))
    assert torch.equal(
        graph_with_isolated_nodes["test_nodes", "to", "test_nodes"].edge_index, torch.tensor([[1, 2, 3], [0, 1, 2]])
    )
    assert torch.equal(graph_with_isolated_nodes["test_nodes"].original_indices, torch.tensor([[1], [2], [3], [4]]))


def test_remove_unconnected_nodes_with_ignore(graph_with_isolated_nodes: HeteroData):
    processor = RemoveUnconnectedNodes(nodes_name="test_nodes", ignore="mask_attr", save_mask_indices_to_attr=None)

    assert graph_with_isolated_nodes["test_nodes"].num_nodes != 5

    processor.update_graph(graph_with_isolated_nodes)

    assert graph_with_isolated_nodes["test_nodes"].num_nodes == 5
    assert torch.equal(graph_with_isolated_nodes["test_nodes"].x, torch.tensor([[1], [2], [3], [4], [5]]))
    assert torch.equal(
        graph_with_isolated_nodes["test_nodes", "to", "test_nodes"].edge_index, torch.tensor([[2, 3, 4], [1, 2, 3]])
    )


@pytest.mark.parametrize(
    "nodes_name,ignore,save_mask_indices_to_attr",
    [
        ("test_nodes", None, "original_indices"),
        ("test_nodes", "mask_attr", None),
        ("test_nodes", None, None),
    ],
)
def test_remove_unconnected_nodes_parametrized(
    graph_with_isolated_nodes: HeteroData,
    nodes_name: str,
    ignore: str | None,
    save_mask_indices_to_attr: str | None,
):
    processor = RemoveUnconnectedNodes(
        nodes_name=nodes_name, ignore=ignore, save_mask_indices_to_attr=save_mask_indices_to_attr
    )

    processor.update_graph(graph_with_isolated_nodes)

    assert isinstance(graph_with_isolated_nodes, HeteroData)
    pruned_nodes = 4 if ignore is None else 5
    assert graph_with_isolated_nodes[nodes_name].num_nodes == pruned_nodes

    if save_mask_indices_to_attr:
        assert save_mask_indices_to_attr in graph_with_isolated_nodes[nodes_name]
        assert graph_with_isolated_nodes[nodes_name][save_mask_indices_to_attr].ndim == 2
    else:
        assert graph_with_isolated_nodes[nodes_name].node_attrs()


def test_sort_edge_index_by_source_nodes(graph_nodes_and_edges: HeteroData):
    from anemoi.graphs.processors.post_process import SortEdgeIndexBySourceNodes

    processor = SortEdgeIndexBySourceNodes(descending=True)
    processor.update_graph(graph_nodes_and_edges)

    expected_edge_index = torch.tensor([[3, 2, 1, 0], [2, 1, 0, 3]])

    sorted_edges = graph_nodes_and_edges[("test_nodes", "to", "test_nodes")]
    assert torch.equal(sorted_edges.edge_index, expected_edge_index)
    assert torch.equal(sorted_edges.edge_attr, 10 * expected_edge_index[0][:, None])


def test_sort_edge_index_by_target_nodes(graph_nodes_and_edges: HeteroData):
    from anemoi.graphs.processors.post_process import SortEdgeIndexByTargetNodes

    processor = SortEdgeIndexByTargetNodes(descending=True)
    processor.update_graph(graph_nodes_and_edges)

    expected_edge_index = torch.tensor([[0, 3, 2, 1], [3, 2, 1, 0]])

    sorted_edges = graph_nodes_and_edges[("test_nodes", "to", "test_nodes")]
    assert torch.equal(sorted_edges.edge_index, expected_edge_index)
    assert torch.equal(sorted_edges.edge_attr, 10 * expected_edge_index[0][:, None])


def test_sort_edge_index_ascending_order(graph_nodes_and_edges: HeteroData):
    from anemoi.graphs.processors.post_process import SortEdgeIndexBySourceNodes

    processor = SortEdgeIndexBySourceNodes(descending=False)
    processor.update_graph(graph_nodes_and_edges)

    expected_edge_index = torch.tensor([[0, 1, 2, 3], [3, 0, 1, 2]])

    sorted_edges = graph_nodes_and_edges[("test_nodes", "to", "test_nodes")]
    assert torch.equal(sorted_edges.edge_index, expected_edge_index)
    assert torch.equal(sorted_edges.edge_attr, 10 * expected_edge_index[0][:, None])


def test_restrict_edge_length(graph_long_and_short_edges: HeteroData):
    """Test removal of all long ( > 1000km) edges."""
    graph = graph_long_and_short_edges
    expected_nodes_x = graph["test_nodes"].x.detach().clone()

    short_mask = torch.tensor([1, 0, 0, 1], dtype=torch.bool)
    expected_edge_index = graph["test_nodes", "to", "test_nodes"].edge_index[:, short_mask]

    assert not torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, expected_edge_index)

    processor = RestrictEdgeLength("test_nodes", "test_nodes", 1000)
    processor.update_graph(graph)

    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, expected_edge_index)
    # initial nodes remain
    assert torch.equal(graph["test_nodes"].x, expected_nodes_x)


def test_restrict_edge_length_source_mask(graph_long_and_short_edges: HeteroData):
    """Test removal of all long ( > 1000km) edges with source in southern hemisphere."""
    graph = graph_long_and_short_edges
    expected_nodes_x = graph["test_nodes"].x.detach().clone()

    long_southern_source_mask = torch.tensor([0, 1, 0, 0], dtype=torch.bool)
    expected_edge_index = graph["test_nodes", "to", "test_nodes"].edge_index[:, ~long_southern_source_mask]

    assert not torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, expected_edge_index)

    processor = RestrictEdgeLength("test_nodes", "test_nodes", 1000, source_mask_attr_name="southern_hemisphere_mask")
    processor.update_graph(graph)

    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, expected_edge_index)
    # initial nodes remain
    assert torch.equal(graph["test_nodes"].x, expected_nodes_x)


def test_restrict_edge_length_target_mask(graph_long_and_short_edges: HeteroData):
    """Test removal of all long ( > 1000km) edges with target in southern hemisphere."""
    graph = graph_long_and_short_edges
    expected_nodes_x = graph["test_nodes"].x.detach().clone()

    long_southern_target_mask = torch.tensor([0, 0, 1, 0], dtype=torch.bool)
    expected_edge_index = graph["test_nodes", "to", "test_nodes"].edge_index[:, ~long_southern_target_mask]

    assert not torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, expected_edge_index)

    processor = RestrictEdgeLength("test_nodes", "test_nodes", 1000, target_mask_attr_name="southern_hemisphere_mask")
    processor.update_graph(graph)

    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, expected_edge_index)
    # initial nodes remain
    assert torch.equal(graph["test_nodes"].x, expected_nodes_x)


def test_remove_self_edges():
    graph = HeteroData()
    graph["test_nodes"].x = torch.tensor([[0], [1], [2]])
    graph["test_nodes", "to", "test_nodes"].edge_index = torch.tensor([[0, 1, 1, 2], [0, 0, 1, 2]])
    graph["test_nodes", "to", "test_nodes"].edge_attr = torch.tensor([[10], [11], [12], [13]])

    processor = RemoveSelfEdges("test_nodes", "test_nodes")
    processor.update_graph(graph)

    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, torch.tensor([[1], [0]]))
    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_attr, torch.tensor([[11]]))


def test_subset_nodes_in_area(graph_long_and_short_edges: HeteroData):
    processor = SubsetNodesInArea("test_nodes", (90, -1, -90, 1))

    assert graph_long_and_short_edges["test_nodes"].num_nodes != 2
    assert not torch.all(
        graph_long_and_short_edges["test_nodes", "to", "test_nodes"].edge_index == torch.tensor([[0], [1]])
    )

    processor.update_graph(graph_long_and_short_edges)

    # test the processor removes the nodes outside
    assert graph_long_and_short_edges["test_nodes"].num_nodes == 2
    # test the processor removes the edges from/to removed nodes
    assert torch.all(
        graph_long_and_short_edges["test_nodes", "to", "test_nodes"].edge_index == torch.tensor([[0], [1]])
    )


@pytest.fixture
def graph_crossing_a_pole() -> HeteroData:
    """Graph with 4 nodes on a meridian and 3 edges, only one of them crossing the north pole."""
    graph = HeteroData()
    # Latitudes, in radians, at 0º, 45º, 89º and -45º longitude 0.
    graph["test_nodes"].x = torch.tensor([[0.0, 0.0], [np.pi / 4, 0.0], [np.pi / 2 - 0.02, 0.0], [-np.pi / 4, 0.0]])
    graph["test_nodes"].mask = torch.tensor([True, True, False, True]).unsqueeze(-1)
    # The restricted area is a cap around the north pole, marked on the reference nodes.
    graph["reference_nodes"].x = torch.tensor([[np.pi / 2, 0.0], [0.0, 0.0], [-np.pi / 2, 0.0]])
    graph["reference_nodes"].is_pole = torch.tensor([True, False, False]).unsqueeze(-1)
    # (2 -> 3) goes over the north pole, (0 -> 1) and (0 -> 3) do not.
    graph["test_nodes", "to", "test_nodes"].edge_index = torch.tensor([[2, 0, 0], [3, 1, 3]])
    graph["test_nodes", "to", "test_nodes"].edge_attr = torch.tensor([[1.0], [2.0], [3.0]])
    return graph


def test_remove_edges_crossing_area(graph_crossing_a_pole: HeteroData):
    """Test only the edge crossing the restricted area is removed."""
    processor = RemoveEdgesCrossingArea("test_nodes", "test_nodes", "reference_nodes", "is_pole", num_middle_points=3)
    graph = graph_crossing_a_pole
    processor.update_graph(graph)

    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, torch.tensor([[0, 0], [1, 3]]))


def test_remove_edges_crossing_area_with_masks(graph_crossing_a_pole: HeteroData):
    """Test the edge crossing the restricted area is kept when its source node is masked out."""
    processor = RemoveEdgesCrossingArea(
        "test_nodes",
        "test_nodes",
        "reference_nodes",
        "is_pole",
        num_middle_points=3,
        source_mask_attr_name="mask",
        target_mask_attr_name="mask",
    )
    graph = graph_crossing_a_pole
    processor.update_graph(graph)

    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, torch.tensor([[2, 0, 0], [3, 1, 3]]))


def test_remove_edges_outside_area(graph_crossing_a_pole: HeteroData):
    """Test the complementary processor removes the edges leaving the restricted area.

    The attribute is inverted, so here the restricted area is everything but the pole cap. No
    edge stays inside the cap, not even the one crossing it, so all of them are removed.
    """
    processor = RemoveEdgesOutsideArea("test_nodes", "test_nodes", "reference_nodes", "is_pole", num_middle_points=3)
    graph = graph_crossing_a_pole
    processor.update_graph(graph)

    assert graph["test_nodes", "to", "test_nodes"].edge_index.shape[1] == 0


def test_points_along_great_circle():
    """Test the points sampled along an edge are spaced evenly along the great circle."""
    a = np.array([[1.0, 0.0, 0.0]])
    b = np.array([[0.0, 1.0, 0.0]])

    p = RemoveEdgesCrossingArea._points_along_great_circle(a, b, 1 / 3)

    np.testing.assert_allclose(p, [[np.cos(np.pi / 6), np.sin(np.pi / 6), 0.0]], atol=1e-12)


def test_remove_edges_crossing_area_antipodal(graph_crossing_a_pole: HeteroData):
    """Test an edge between antipodal nodes is removed, as the points along it are undefined."""
    graph = graph_crossing_a_pole
    # Node 4, at (0º, 180º), is antipodal to node 0, at (0º, 0º). Its nearest reference node is not the pole.
    graph["test_nodes"].x = torch.cat([graph["test_nodes"].x, torch.tensor([[0.0, np.pi]])])
    graph["test_nodes"].mask = torch.cat([graph["test_nodes"].mask, torch.tensor([[True]])])
    graph["test_nodes", "to", "test_nodes"].edge_index = torch.tensor([[0, 0], [1, 4]])
    graph["test_nodes", "to", "test_nodes"].edge_attr = torch.tensor([[1.0], [2.0]])
    processor = RemoveEdgesCrossingArea("test_nodes", "test_nodes", "reference_nodes", "is_pole")

    processor.update_graph(graph)

    assert torch.equal(graph["test_nodes", "to", "test_nodes"].edge_index, torch.tensor([[0], [1]]))


@pytest.mark.parametrize("num_middle_points", [0, -1])
def test_fail_remove_edges_crossing_area(num_middle_points: int):
    """Test RemoveEdgesCrossingArea initialization with an invalid number of middle points."""
    with pytest.raises(ValueError, match="num_middle_points must be >= 1"):
        RemoveEdgesCrossingArea(
            "test_nodes", "test_nodes", "reference_nodes", "is_pole", num_middle_points=num_middle_points
        )
