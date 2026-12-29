# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import HeteroData

from anemoi.graphs.create import GraphCreator
from anemoi.graphs.edges import CutOffEdges, EdgeBuilder
from anemoi.graphs.edges.attributes import EdgeDirection, EdgeLength
from anemoi.graphs.nodes import LatLonNodes
from anemoi.graphs.nodes.attributes import UniformWeights
from anemoi.graphs.utils import load_graph_from_file
from anemoi.utils.config import DotDict


def assert_graph_tensors(graph: HeteroData) -> None:
    for nodes in graph.node_stores:
        for node_attr in nodes.node_attrs():
            assert isinstance(nodes[node_attr], torch.Tensor)
            assert nodes[node_attr].dtype in [torch.int32, torch.float32], f"{node_attr} is not int32/float32."

    for edges in graph.edge_stores:
        for edge_attr in edges.edge_attrs():
            assert isinstance(edges[edge_attr], torch.Tensor)
            assert edges[edge_attr].dtype in [torch.int32, torch.float32], f"{edge_attr} is not int32/float32."


@pytest.mark.parametrize("module", ["netCDF4", "anemoi.datasets"])
def test_import_without_optional_dependency(module: str):
    """Importing the graph builders does not require the optional dependencies."""
    code = f"import sys; sys.modules[{module!r}] = None; import anemoi.graphs.create"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr


class AddProcessedFlag:
    def update_graph(self, graph: HeteroData) -> None:
        graph["data"].processed = torch.ones((graph["data"].num_nodes, 1), dtype=torch.float32)


class TestGraphCreatorFromFile:
    @pytest.mark.parametrize("name", ["graph.pt", None])
    def test_generate_graph(self, config_file: tuple[Path, str], mock_grids_path: tuple[str, int], name: str):
        """Test GraphCreator.initialize_from_config workflow."""
        tmp_path, config_name = config_file
        graph_path = tmp_path / name if isinstance(name, str) else None
        config_path = tmp_path / config_name

        graph = GraphCreator.initialize_from_config(config=config_path).create_graph(save_path=graph_path)

        assert isinstance(graph, HeteroData)
        assert "test_nodes" in graph.node_types
        assert ("test_nodes", "to", "test_nodes") in graph.edge_types

        assert_graph_tensors(graph)

        for nodes in graph.node_stores:
            for node_attr in nodes.node_attrs():
                assert not node_attr.startswith("_")
        for edges in graph.edge_stores:
            for edge_attr in edges.edge_attrs():
                assert not edge_attr.startswith("_")

        if graph_path is not None:
            assert graph_path.exists()
            graph_saved = torch.load(graph_path, weights_only=False)
            assert graph.node_types == graph_saved.node_types
            assert graph.edge_types == graph_saved.edge_types

    @pytest.mark.parametrize("name", ["graph.pt", None])
    def test_generate_graph_from_python_api(self, tmp_path: Path, name: str):
        """Test graph creation directly from Python builders."""
        graph_path = tmp_path / name if isinstance(name, str) else None

        data_nodes = LatLonNodes(
            latitudes=[45.0, 45.0, 40.0, 40.0],
            longitudes=[5.0, 10.0, 10.0, 5.0],
            name="data",
            attributes=[UniformWeights(name="uniform_weights")],
        )
        hidden_nodes = LatLonNodes(
            latitudes=[45.0, 45.0, 40.0, 40.0],
            longitudes=[5.0, 10.0, 10.0, 5.0],
            name="hidden",
            attributes=[UniformWeights(name="uniform_weights")],
        )

        graph = GraphCreator(
            node_builders=[data_nodes, hidden_nodes],
            edge_builders=[
                EdgeBuilder(
                    source_name="data",
                    target_name="hidden",
                    edge_builders=[CutOffEdges(source_name="data", target_name="hidden", cutoff_distance_km=20000)],
                    attributes=[EdgeLength(norm="unit-std"), EdgeDirection(norm="unit-std")],
                ),
            ],
        ).create_graph(save_path=graph_path)

        assert isinstance(graph, HeteroData)
        assert {"data", "hidden"}.issubset(set(graph.node_types))
        assert ("data", "to", "hidden") in graph.edge_types

        assert graph["data"].x.shape == (4, 2)
        assert graph["hidden"].x.shape == (4, 2)
        assert graph[("data", "to", "hidden")].edge_index.shape[0] == 2
        assert "uniform_weights" in graph["data"]
        assert "edge_length" in graph[("data", "to", "hidden")]
        assert "edge_direction" in graph[("data", "to", "hidden")]

        assert_graph_tensors(graph)

        for nodes in graph.node_stores:
            for node_attr in nodes.node_attrs():
                assert not node_attr.startswith("_")
        for edges in graph.edge_stores:
            for edge_attr in edges.edge_attrs():
                assert not edge_attr.startswith("_")

        if graph_path is not None:
            assert graph_path.exists()
            graph_saved = load_graph_from_file(graph_path)
            assert graph.node_types == graph_saved.node_types
            assert graph.edge_types == graph_saved.edge_types

    def test_post_processors_are_applied(self):
        """Test that Python API post-processors are applied during graph creation."""
        graph = GraphCreator(
            node_builders=[
                LatLonNodes(
                    latitudes=[45.0, 45.0],
                    longitudes=[5.0, 10.0],
                    name="data",
                )
            ],
            post_processors=[AddProcessedFlag()],
        ).create_graph()

        assert "processed" in graph["data"]
        assert torch.equal(graph["data"].processed, torch.ones((2, 1), dtype=torch.float32))


def test_parse_edges_keeps_builder_masks():
    """Source/target masks defined on each edge connection builder are not overridden by the edge builder."""
    config = DotDict(
        {
            "edges": [
                {
                    "source_name": "data",
                    "target_name": "hidden",
                    "edge_builders": [
                        {
                            "_target_": "anemoi.graphs.edges.CutOffEdges",
                            "cutoff_factor": 0.6,
                            "source_mask_attr_name": "mask_a",
                        },
                        {
                            "_target_": "anemoi.graphs.edges.KNNEdges",
                            "num_nearest_neighbours": 3,
                            "target_mask_attr_name": "mask_b",
                        },
                    ],
                    "attributes": {"edge_length": {"_target_": "anemoi.graphs.edges.attributes.EdgeLength"}},
                }
            ]
        }
    )
    (edge_builder,) = GraphCreator.initialize_from_config(config).edge_builders
    cutoff, knn = edge_builder.edge_builders

    assert (cutoff.source_mask_attr_name, cutoff.target_mask_attr_name) == ("mask_a", None)
    assert (knn.source_mask_attr_name, knn.target_mask_attr_name) == (None, "mask_b")
    assert [attribute.name for attribute in edge_builder.attributes] == ["edge_length"]
