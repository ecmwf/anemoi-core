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

from anemoi.graphs.edges import KNNEdges
from anemoi.graphs.edges import MutualKNNEdges
from anemoi.graphs.edges import ReversedKNNEdges
from anemoi.graphs.utils import DISABLE_PYG_LIB_ENV_VAR
from anemoi.graphs.utils import is_pyg_lib_available

needs_pyg_lib = pytest.mark.skipif(not is_pyg_lib_available(), reason="pyg-lib is not installed")


def _edge_set(edge_index: torch.Tensor) -> set:
    """Return the set of (source, target) tuples in an edge_index tensor."""
    return {tuple(col) for col in edge_index.t().tolist()}


def test_init():
    """Test MutualKNNEdges initialization."""
    MutualKNNEdges("test_nodes1", "test_nodes2", 3)


def test_init_with_reversed_k():
    """An explicit reversed k is stored as given."""
    builder = MutualKNNEdges("test_nodes1", "test_nodes2", 3, reversed_num_nearest_neighbours=5)
    assert builder.num_nearest_neighbours == 3
    assert builder.reversed_num_nearest_neighbours == 5


def test_default_reversed_k_matches_forward():
    """Reversed k defaults to the forward k when not provided."""
    builder = MutualKNNEdges("test_nodes1", "test_nodes2", 4)
    assert builder.reversed_num_nearest_neighbours == 4


@pytest.mark.parametrize("num_nearest_neighbours", [-1, 0, 2.6, "hello", None])
def test_fail_init(num_nearest_neighbours):
    """Invalid num_nearest_neighbours raises AssertionError."""
    with pytest.raises(AssertionError):
        MutualKNNEdges("test_nodes1", "test_nodes2", num_nearest_neighbours)


@pytest.mark.parametrize("reversed_num_nearest_neighbours", [-1, 0, 2.6, "hello"])
def test_fail_init_reversed(reversed_num_nearest_neighbours):
    """Invalid reversed_num_nearest_neighbours raises AssertionError."""
    with pytest.raises(AssertionError):
        MutualKNNEdges("test_nodes1", "test_nodes2", 3, reversed_num_nearest_neighbours=reversed_num_nearest_neighbours)


def test_mutual_knn(graph_with_nodes):
    """MutualKNNEdges registers the expected edge type."""
    builder = MutualKNNEdges("test_nodes", "test_nodes", 3)
    assert ("test_nodes", "to", "test_nodes") not in graph_with_nodes.edge_types
    builder.update_graph(graph_with_nodes)
    assert ("test_nodes", "to", "test_nodes") in graph_with_nodes.edge_types


def test_mutual_equals_intersection(graph_with_nodes):
    """Mutual edges are exactly KNN edges intersected with ReversedKNN edges."""
    k = 3
    nodes = graph_with_nodes["test_nodes"]
    mutual = MutualKNNEdges("test_nodes", "test_nodes", k).compute_edge_index(nodes, nodes)
    forward = KNNEdges("test_nodes", "test_nodes", k).compute_edge_index(nodes, nodes)
    reversed_ = ReversedKNNEdges("test_nodes", "test_nodes", k).compute_edge_index(nodes, nodes)

    assert _edge_set(mutual) == _edge_set(forward) & _edge_set(reversed_)


def test_mutual_is_subset_of_knn(graph_with_nodes):
    """Every mutual edge is also a plain KNN edge."""
    k = 4
    nodes = graph_with_nodes["test_nodes"]
    mutual = MutualKNNEdges("test_nodes", "test_nodes", k).compute_edge_index(nodes, nodes)
    forward = KNNEdges("test_nodes", "test_nodes", k).compute_edge_index(nodes, nodes)

    assert _edge_set(mutual).issubset(_edge_set(forward))


def test_mutual_knn_masking(graph_with_nodes):
    """Masked edges stay within the masked node set and indices are remapped."""
    builder = MutualKNNEdges(
        "test_nodes",
        "test_nodes",
        3,
        source_mask_attr_name="mask2",
        target_mask_attr_name="mask2",
    )
    nodes = graph_with_nodes["test_nodes"]
    edge_index = builder.compute_edge_index(nodes, nodes)

    mask2 = nodes["mask2"].squeeze().cpu()
    assert mask2[edge_index[0].cpu()].all()
    assert mask2[edge_index[1].cpu()].all()


@needs_pyg_lib
def test_mutual_knn_sklearn_fallback(graph_with_nodes, monkeypatch):
    """The scikit-learn fallback yields the same mutual edges as the PyG path."""
    nodes = graph_with_nodes["test_nodes"]
    builder = MutualKNNEdges("test_nodes", "test_nodes", 3)
    primary_edges = builder.compute_edge_index(nodes, nodes)

    monkeypatch.setenv(DISABLE_PYG_LIB_ENV_VAR, "1")
    fallback_edges = builder.compute_edge_index(nodes, nodes)

    assert _edge_set(primary_edges) == _edge_set(fallback_edges)


# ---------------------------------------------------------------------------
# Heterogeneous (distinct source vs. target) node-set fixtures and tests
# ---------------------------------------------------------------------------

# src_nodes: 3x4 grid (same layout as the global fixture), scaled to radians.
_SRC_LATS = np.array([-0.15, 0.0, 0.15])
_SRC_LONS = np.array([0.0, 0.25, 0.5, 0.75])
_SRC_COORDS = np.array([[lat, lon] for lat in _SRC_LATS for lon in _SRC_LONS])  # 12 nodes

# tgt_nodes: 2x4 coarser grid — different shape and values from src_nodes.
_TGT_LATS = np.array([-0.3, 0.3])
_TGT_LONS = np.array([0.125, 0.375, 0.625, 0.875])
_TGT_COORDS = np.array([[lat, lon] for lat in _TGT_LATS for lon in _TGT_LONS])  # 8 nodes


@pytest.fixture
def graph_with_two_node_sets() -> HeteroData:
    """Graph with two distinct node sets: 12 src_nodes and 8 tgt_nodes."""
    graph = HeteroData()
    graph["src_nodes"].x = 2 * torch.pi * torch.tensor(_SRC_COORDS, dtype=torch.float64)
    graph["tgt_nodes"].x = 2 * torch.pi * torch.tensor(_TGT_COORDS, dtype=torch.float64)
    return graph


def test_mutual_equals_intersection_heterogeneous(graph_with_two_node_sets):
    """Intersection invariant holds for distinct source/target sets and asymmetric k."""
    k_fwd, k_rev = 3, 2
    src = graph_with_two_node_sets["src_nodes"]
    tgt = graph_with_two_node_sets["tgt_nodes"]

    mutual = MutualKNNEdges("src_nodes", "tgt_nodes", k_fwd, reversed_num_nearest_neighbours=k_rev).compute_edge_index(
        src, tgt
    )
    forward = KNNEdges("src_nodes", "tgt_nodes", k_fwd).compute_edge_index(src, tgt)
    reversed_ = ReversedKNNEdges("src_nodes", "tgt_nodes", k_rev).compute_edge_index(src, tgt)

    assert _edge_set(mutual) == _edge_set(forward) & _edge_set(reversed_)


@needs_pyg_lib
def test_mutual_knn_sklearn_fallback_heterogeneous(graph_with_two_node_sets, monkeypatch):
    """The scikit-learn fallback agrees with the PyG path for distinct node sets and asymmetric k."""
    k_fwd, k_rev = 3, 2
    src = graph_with_two_node_sets["src_nodes"]
    tgt = graph_with_two_node_sets["tgt_nodes"]
    builder = MutualKNNEdges("src_nodes", "tgt_nodes", k_fwd, reversed_num_nearest_neighbours=k_rev)
    primary = builder.compute_edge_index(src, tgt)

    monkeypatch.setenv(DISABLE_PYG_LIB_ENV_VAR, "1")
    fallback = builder.compute_edge_index(src, tgt)

    assert _edge_set(primary) == _edge_set(fallback)


@needs_pyg_lib
@pytest.mark.parametrize("reversed_search", [False, True])
def test_mutual_knn_edge_order_agrees_with_the_sklearn_fallback(graph_with_two_node_sets, reversed_search):
    """pyg-lib and scikit-learn give the same edges, with the search run from either node set."""
    pyg_builder = MutualKNNEdges("src_nodes", "tgt_nodes", 3, reversed_num_nearest_neighbours=2)
    sklearn_builder = MutualKNNEdges("src_nodes", "tgt_nodes", 3, reversed_num_nearest_neighbours=2, backend="sklearn")
    pyg_builder.reversed_search = reversed_search
    sklearn_builder.reversed_search = reversed_search
    src, tgt = pyg_builder.get_cartesian_node_coordinates(
        graph_with_two_node_sets["src_nodes"], graph_with_two_node_sets["tgt_nodes"]
    )

    primary = pyg_builder.compute_edge_index_from_coords(src, tgt)
    fallback = sklearn_builder.compute_edge_index_from_coords(src, tgt)

    assert _edge_set(primary.cpu()) == _edge_set(fallback.cpu())


def test_schema_validates_mutual_knn():
    """A MutualKNNEdges block validates against the edge builder schema union."""
    from pydantic import TypeAdapter

    from anemoi.graphs.schemas.edge_schemas import EdgeBuilderSchemas

    adapter = TypeAdapter(EdgeBuilderSchemas)
    model = adapter.validate_python(
        {
            "_target_": "anemoi.graphs.edges.MutualKNNEdges",
            "num_nearest_neighbours": 3,
            "reversed_num_nearest_neighbours": 5,
        }
    )
    assert model.num_nearest_neighbours == 3
    assert model.reversed_num_nearest_neighbours == 5


def test_schema_rejects_invalid_mutual_knn():
    """An invalid MutualKNNEdges block fails schema validation."""
    from pydantic import TypeAdapter
    from pydantic import ValidationError

    from anemoi.graphs.schemas.edge_schemas import EdgeBuilderSchemas

    adapter = TypeAdapter(EdgeBuilderSchemas)
    with pytest.raises(ValidationError):
        adapter.validate_python({"_target_": "anemoi.graphs.edges.MutualKNNEdges", "num_nearest_neighbours": -1})


def test_mutual_knn_graph_creation(tmp_path, mock_grids_path):
    """An end-to-end recipe using MutualKNNEdges builds a graph via GraphCreator."""
    import yaml

    from anemoi.graphs.create import GraphCreator

    grids_path, _ = mock_grids_path
    cfg = {
        "nodes": {
            "test_nodes": {
                "node_builder": {
                    "_target_": "anemoi.graphs.nodes.NPZFileNodes",
                    "npz_file": grids_path + "/grid-o16.npz",
                },
            },
        },
        "edges": [
            {
                "source_name": "test_nodes",
                "target_name": "test_nodes",
                "edge_builders": [
                    {
                        "_target_": "anemoi.graphs.edges.MutualKNNEdges",
                        "num_nearest_neighbours": 3,
                    },
                ],
            },
        ],
    }
    # The same edge-builder block fed to GraphCreator also passes recipe-schema validation.
    from pydantic import TypeAdapter

    from anemoi.graphs.schemas.edge_schemas import EdgeBuilderSchemas

    TypeAdapter(EdgeBuilderSchemas).validate_python(cfg["edges"][0]["edge_builders"][0])

    config_path = tmp_path / "mutual_knn_config.yaml"
    with config_path.open("w") as file:
        yaml.dump(cfg, file)

    graph = GraphCreator.initialize_from_config(config=config_path).create_graph()
    assert ("test_nodes", "to", "test_nodes") in graph.edge_types


def test_compute_edge_index_from_coords_sklearn_fallback(monkeypatch):
    """The dynamic-coordinate path falls back to scikit-learn and agrees with the PyG path."""
    builder = KNNEdges("src_nodes", "tgt_nodes", num_nearest_neighbours=3)

    generator = torch.Generator().manual_seed(0)
    source_coords = torch.nn.functional.normalize(torch.randn(16, 3, generator=generator), dim=-1)
    target_coords = torch.nn.functional.normalize(torch.randn(7, 3, generator=generator), dim=-1)

    primary = builder.compute_edge_index_from_coords(source_coords, target_coords)

    monkeypatch.setenv(DISABLE_PYG_LIB_ENV_VAR, "1")
    fallback = builder.compute_edge_index_from_coords(source_coords, target_coords)

    assert _edge_set(primary) == _edge_set(fallback)
    # Message passing needs int64 indices on both paths.
    assert primary.dtype == fallback.dtype == torch.int64
