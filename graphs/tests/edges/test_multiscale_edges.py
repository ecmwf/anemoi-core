# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import networkx as nx
import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

from anemoi.graphs.edges import MultiScaleEdges
from anemoi.graphs.generate import tri_icosahedron
from anemoi.graphs.generate.masks import AreaMaskBuilder
from anemoi.graphs.nodes import HexNodes
from anemoi.graphs.nodes import StretchedTriNodes
from anemoi.graphs.nodes import TriNodes


class TestMultiScaleEdgesInit:
    def test_init(self):
        """Test MultiScaleEdges initialization."""
        assert isinstance(MultiScaleEdges("test_nodes", "test_nodes", 1, None), MultiScaleEdges)
        assert isinstance(MultiScaleEdges("test_nodes", "test_nodes", 1, scale_resolutions=4), MultiScaleEdges)
        assert isinstance(MultiScaleEdges("test_nodes", "test_nodes", 1, scale_resolutions=[1, 2, 3]), MultiScaleEdges)

    @pytest.mark.parametrize("x_hops", [-0.5, "hello", None, -4])
    def test_fail_init_invalid_x_hops(self, x_hops: int):
        """Test MultiScaleEdges initialization with invalid x_hops."""
        with pytest.raises(AssertionError):
            MultiScaleEdges("test_nodes", "test_nodes", x_hops, None)

    @pytest.mark.parametrize("scale_resolutions", [-1, [-1, 0], "invalid"])
    def test_fail_init_invalid_scale_resolutions(self, scale_resolutions):
        """Test MultiScaleEdges initialization with invalid scale_resolutions."""
        with pytest.raises(AssertionError):
            MultiScaleEdges("test_nodes", "test_nodes", 1, scale_resolutions=scale_resolutions)

    def test_fail_init_diff_nodes(self):
        """Test MultiScaleEdges initialization with invalid nodes."""
        with pytest.raises(AssertionError):
            MultiScaleEdges("test_nodes", "test_nodes2", 0, None)


class TestMultiScaleEdgesTransform:
    @pytest.fixture()
    def tri_ico_graph(self) -> HeteroData:
        """Return a HeteroData object with MultiScaleEdges."""
        graph = HeteroData()
        TriNodes(2, "test_tri_nodes").update_graph(graph)
        graph["fail_nodes"].x = [1, 2, 3]
        graph["fail_nodes"].node_type = "FailNodes"
        return graph

    @pytest.fixture()
    def hex_ico_graph(self) -> HeteroData:
        """Return a HeteroData object with TriNodes."""
        graph = HeteroData()
        HexNodes(1, "test_hex_nodes").update_graph(graph)
        graph["fail_nodes"].x = [1, 2, 3]
        graph["fail_nodes"].node_type = "FailNodes"
        return graph

    def test_transform_same_src_dst_tri_nodes(self, tri_ico_graph: HeteroData):
        """Test MultiScaleEdges update method."""

        edges = MultiScaleEdges("test_tri_nodes", "test_tri_nodes", 1, None)
        assert ("test_tri_nodes", "to", "test_tri_nodes") not in tri_ico_graph.edge_types
        edges.update_graph(tri_ico_graph)
        assert ("test_tri_nodes", "to", "test_tri_nodes") in tri_ico_graph.edge_types

    @pytest.mark.parametrize("edge_resolutions", [[0], [0, 1, 2], [0, 2], [2]])
    def test_fast_1_hop_method(selg, tri_ico_graph: HeteroData, edge_resolutions):
        nodes = tri_ico_graph["test_tri_nodes"]
        fast_edges = tri_icosahedron.add_1_hop_edges(
            nodes_coords_rad=nodes["x"],
            node_resolutions=nodes["_resolutions"],
            edge_resolutions=edge_resolutions,
            node_ordering=nodes["_node_ordering"],
            area_mask_builder=nodes.get("_area_mask_builder", None),
        )
        nx_graph = tri_icosahedron.add_edges_to_nx_graph(
            nodes["_nx_graph"],
            resolutions=edge_resolutions,
            x_hops=1,
            area_mask_builder=nodes.get("_area_mask_builder", None),
        )
        adjmat = nx.to_scipy_sparse_array(nx_graph, format="coo")
        slow_edges = np.stack([adjmat.col, adjmat.row], axis=0)
        # Order of the edges might be different, so lets make sets of the pairs
        fast_edge_pairs = set(map(tuple, fast_edges.T))
        slow_edge_pairs = set(map(tuple, slow_edges.T))
        assert fast_edge_pairs == slow_edge_pairs

    def test_transform_same_src_dst_hex_nodes(self, hex_ico_graph: HeteroData):
        """Test MultiScaleEdges update method."""

        edges = MultiScaleEdges("test_hex_nodes", "test_hex_nodes", 1, None)
        assert ("test_hex_nodes", "to", "test_hex_nodes") not in hex_ico_graph.edge_types
        edges.update_graph(hex_ico_graph)
        assert ("test_hex_nodes", "to", "test_hex_nodes") in hex_ico_graph.edge_types

    @pytest.mark.parametrize("scale_resolutions", [1, [1], [1, 2], None])
    def test_transform_with_scale_resolutions(self, tri_ico_graph: HeteroData, scale_resolutions):
        """Test MultiScaleEdges with different scale_resolutions configurations."""
        edges = MultiScaleEdges("test_tri_nodes", "test_tri_nodes", 1, scale_resolutions=scale_resolutions)

        assert ("test_tri_nodes", "to", "test_tri_nodes") not in tri_ico_graph.edge_types

        edges.update_graph(tri_ico_graph)

        assert ("test_tri_nodes", "to", "test_tri_nodes") in tri_ico_graph.edge_types
        assert len(tri_ico_graph[("test_tri_nodes", "to", "test_tri_nodes")].edge_index) > 0
        assert tri_ico_graph[("test_tri_nodes", "to", "test_tri_nodes")].edge_index.dim() == 2

    def test_diamond_ordering_gives_the_same_edges(self):
        """The edges join the same pairs of points whether the nodes are in latlon or diamond order."""
        pairs = []
        for ordering in ("latlon", "diamonds"):
            graph = HeteroData()
            TriNodes(2, "nodes", ordering=ordering).update_graph(graph)
            graph = MultiScaleEdges("nodes", "nodes", 1, None).update_graph(graph)
            coords = graph["nodes"].x
            edge_index = graph[("nodes", "to", "nodes")].edge_index
            pairs.append({(tuple(coords[a].tolist()), tuple(coords[b].tolist())) for a, b in edge_index.T.tolist()})
        assert pairs[0] == pairs[1]

    def test_transform_fail_nodes(self, tri_ico_graph: HeteroData):
        """Test MultiScaleEdges update method with wrong node type."""
        edges = MultiScaleEdges("fail_nodes", "fail_nodes", 1, None)
        with pytest.raises(ValueError):
            edges.update_graph(tri_ico_graph)


class TestMultiScaleEdgesStretched:
    @pytest.fixture()
    def tri_graph(self, mocker) -> HeteroData:
        """Return a HeteroData object with stretched Tri nodes."""
        graph = HeteroData()
        node_builder = StretchedTriNodes(4, 6, "hidden", None, None)
        node_builder.area_mask_builder = AreaMaskBuilder("hidden", 400)
        node_builder.area_mask_builder.fit_coords(torch.from_numpy(np.array([[0, 0]])))
        # We are considering a 400km radius circle centered at (0, 0) as the area of
        # interest for the stretched graph.

        mocker.patch.object(node_builder.area_mask_builder, "fit", return_value=None)

        node_builder.update_graph(graph)
        return graph

    def test_edges(self, tri_graph: HeteroData):
        """Test MultiScaleEdges update method."""
        edges = MultiScaleEdges("hidden", "hidden", x_hops=1, scale_resolutions=None)

        assert ("hidden", "to", "hidden") not in tri_graph.edge_types

        edges.update_graph(tri_graph)

        assert ("hidden", "to", "hidden") in tri_graph.edge_types
        assert len(tri_graph[("hidden", "to", "hidden")].edge_index) > 0

    @pytest.mark.parametrize("edge_resolutions", [[1], [0, 1, 2, 3, 4, 5, 6], [4, 6], [6]])
    def test_fast_1_hop_method(selg, tri_graph: HeteroData, edge_resolutions):
        nodes = tri_graph["hidden"]
        all_points_mask_builder = AreaMaskBuilder("all_nodes", 1.0)
        all_points_mask_builder.fit_coords(nodes.x.detach().cpu())

        fast_edges = tri_icosahedron.add_1_hop_edges(
            nodes_coords_rad=nodes["x"],
            node_resolutions=nodes["_resolutions"],
            edge_resolutions=edge_resolutions,
            node_ordering=nodes["_node_ordering"],
            area_mask_builder=all_points_mask_builder,
        )

        nx_graph = tri_icosahedron.add_edges_to_nx_graph(
            nodes["_nx_graph"],
            resolutions=edge_resolutions,
            x_hops=1,
            area_mask_builder=all_points_mask_builder,
        )
        adjmat = nx.to_scipy_sparse_array(nx_graph, format="coo")
        slow_edges = np.stack([adjmat.col, adjmat.row], axis=0)

        # Order of the edges might be different, so lets make sets of the pairs
        fast_edge_pairs = set(map(tuple, fast_edges.T))
        slow_edge_pairs = set(map(tuple, slow_edges.T))
        assert fast_edge_pairs == slow_edge_pairs
