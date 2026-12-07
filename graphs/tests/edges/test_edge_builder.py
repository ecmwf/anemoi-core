# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from torch_geometric.data import HeteroData

from anemoi.graphs.edges import CutOffEdges
from anemoi.graphs.edges import EdgeBuilder
from anemoi.graphs.edges import KNNEdges
from anemoi.graphs.edges.attributes import EdgeDirection
from anemoi.graphs.edges.attributes import EdgeLength

EDGE_TYPE = ("test_nodes", "to", "test_nodes")


class CountingEdgeLength(EdgeLength):
    """EdgeLength that counts how many times it is computed."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_calls = 0

    def __call__(self, *args, **kwargs):
        self.num_calls += 1
        return super().__call__(*args, **kwargs)


def test_attributes_computed_once_on_combined_edges(graph_with_nodes: HeteroData):
    """Edge connection builders with different methods and masks are combined before computing the attributes once."""
    knn = KNNEdges("test_nodes", "test_nodes", 1, source_mask_attr_name="mask2")
    graph_knn = knn.update_graph(HeteroData(test_nodes=graph_with_nodes["test_nodes"]))
    num_knn_edges = graph_knn[EDGE_TYPE].edge_index.shape[1]

    edge_length = CountingEdgeLength()
    edges = EdgeBuilder(
        "test_nodes",
        "test_nodes",
        edge_builders=[knn, CutOffEdges("test_nodes", "test_nodes", cutoff_distance_km=20000.0)],
        attributes=[edge_length, EdgeDirection()],
    )
    edges.update_graph(graph_with_nodes)

    num_edges = graph_with_nodes[EDGE_TYPE].edge_index.shape[1]
    assert num_edges > num_knn_edges
    assert graph_with_nodes[EDGE_TYPE].edge_type == "KNNEdges,CutOffEdges"
    assert edge_length.num_calls == 1
    assert graph_with_nodes[EDGE_TYPE].edge_length.shape[0] == num_edges
    assert graph_with_nodes[EDGE_TYPE].edge_direction.shape[0] == num_edges


def test_edge_connection_builder_does_not_compute_attributes(graph_with_nodes: HeteroData):
    """Edge connection builders only register the edge connections."""
    CutOffEdges("test_nodes", "test_nodes", cutoff_distance_km=20000.0).update_graph(graph_with_nodes)
    assert set(graph_with_nodes[EDGE_TYPE].keys()) == {"edge_index", "edge_type"}


def test_fail_edge_connection_builder_with_other_nodes():
    with pytest.raises(ValueError, match="builds the edges"):
        EdgeBuilder("data", "hidden", edge_builders=[KNNEdges("hidden", "data", 3)])


def test_fail_without_builders():
    with pytest.raises(ValueError, match="No edge builders"):
        EdgeBuilder("data", "hidden", edge_builders=[])


def test_fail_duplicated_attribute_names():
    with pytest.raises(ValueError, match="Duplicated edge attribute names"):
        EdgeBuilder(
            "data",
            "hidden",
            edge_builders=[KNNEdges("data", "hidden", 3)],
            attributes=[EdgeLength(), EdgeLength(norm="unit-max")],
        )
