# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import math
from pathlib import Path

import pytest
import torch
from pydantic import TypeAdapter, ValidationError
from torch_geometric.data import HeteroData

from anemoi.graphs.create import GraphCreator
from anemoi.graphs.edges.attributes import (
    AttributeFromSourceNode,
    AttributeFromTargetNode,
    Azimuth,
    DirectionalHarmonics,
    EdgeDirection,
    EdgeLength,
    GaussianDistanceWeights,
    RadialBasisFeatures,
)
from anemoi.graphs.schemas.base_graph import BaseGraphSchema
from anemoi.graphs.schemas.edge_attributes_schemas import EdgeAttributeSchema
from anemoi.utils.config import DotDict

TEST_EDGES = ("test_nodes", "to", "test_nodes")


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("norm", ["l1", "l2", "unit-max", "unit-std", "unit-range"])
def test_directional_features(legacy, graph_nodes_and_edges, norm):
    """EdgeDirection builds on a graph with each norm, in both frames."""
    edge_attr_builder = EdgeDirection(legacy=legacy, norm=norm)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)
    assert isinstance(edge_attr, torch.Tensor)


@pytest.mark.parametrize("lat", [-80.0, -30.0, 0.0, 45.0, 85.0])
@pytest.mark.parametrize("lon", [-180.0, -90.0, 0.0, 30.0, 135.0])
def test_local_edge_direction_is_east_and_north_at_the_target(lat, lon):
    """A source reached along a bearing gives (sin, cos) of that bearing, at any position."""
    bearings = torch.deg2rad(torch.arange(0.0, 360.0, 30.0, dtype=torch.float64))
    angle = torch.tensor(1e-3, dtype=torch.float64)  # about 6 km on the Earth
    target = torch.deg2rad(torch.tensor([[lat, lon]], dtype=torch.float64)).repeat(len(bearings), 1)
    # The point at that angle along a great circle leaving the target on the given bearing.
    lat_t, lon_t = target[:, 0], target[:, 1]
    lat_s = torch.asin(torch.sin(lat_t) * torch.cos(angle) + torch.cos(lat_t) * torch.sin(angle) * torch.cos(bearings))
    lon_s = lon_t + torch.atan2(
        torch.sin(bearings) * torch.sin(angle) * torch.cos(lat_t),
        torch.cos(angle) - torch.sin(lat_t) * torch.sin(lat_s),
    )
    source = torch.stack([lat_s, lon_s], dim=1)

    edge_dirs = EdgeDirection(legacy=False)._compute_edge_attribute(x_i=target, x_j=source)

    expected = torch.stack([torch.sin(bearings), torch.cos(bearings)], dim=1)
    torch.testing.assert_close(edge_dirs, expected, atol=1e-9, rtol=0)


def test_local_edge_direction_through_the_graph():
    """Built on a graph, each edge points from its target node towards its source node."""
    graph = HeteroData()
    # Sources one degree east, north, west and south of a target at (0, 0), and one on the target.
    graph["src"].x = torch.deg2rad(torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0], [0.0, 0.0]]))
    graph["dst"].x = torch.deg2rad(torch.tensor([[0.0, 0.0]]))
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [0, 0, 0, 0, 0]])

    builder = EdgeDirection(legacy=False)
    edge_dirs = builder(x=(graph["src"], graph["dst"]), edge_index=edge_index)

    expected = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [0.0, 0.0]])
    assert edge_dirs.shape[1] == builder.ndim
    torch.testing.assert_close(edge_dirs.cpu(), expected, atol=1e-6, rtol=0)  # the builder computes on CUDA if present


@pytest.mark.parametrize(
    ("target", "source"),
    [
        ((10.0, 20.0), (10.0, 20.0)),
        ((10.0, 0.0), (10.0, 360.0)),
        ((10.0, 180.0), (10.0, -180.0)),
        ((90.0, 0.0), (90.0, 90.0)),
        ((-90.0, 0.0), (-90.0, -135.0)),
        ((30.0, 0.0), (-30.0, 180.0)),
    ],
)
def test_local_edge_direction_is_zero_without_a_bearing(target, source):
    """Nodes at one place, however its longitude is written, or on opposite sides of the Earth give zero."""
    x_i = torch.deg2rad(torch.tensor([target]))
    x_j = torch.deg2rad(torch.tensor([source]))

    edge_dirs = EdgeDirection(legacy=False)._compute_edge_attribute(x_i=x_i, x_j=x_j)

    torch.testing.assert_close(edge_dirs, torch.zeros(1, 2), atol=0, rtol=0)


@pytest.mark.parametrize(("distance_m", "expected_length"), [(100.0, 1.0), (30.0, 0.0)])
def test_local_edge_direction_limit_for_close_nodes(distance_m, expected_length):
    """In float32, nodes 100 m apart keep their bearing and nodes 30 m apart give zero."""
    angle = distance_m / 6_371_000.0
    target = torch.deg2rad(torch.tensor([[45.0, 30.0], [45.0, 30.0]]))
    # One source due north, one due east.
    source = target + torch.tensor([[angle, 0.0], [0.0, angle / math.cos(math.radians(45.0))]])

    edge_dirs = EdgeDirection(legacy=False)._compute_edge_attribute(x_i=target, x_j=source)

    expected = expected_length * torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    torch.testing.assert_close(edge_dirs, expected, atol=1e-3, rtol=0)


@pytest.mark.parametrize(
    ("target_lon", "source_lon"),
    [(359.9, 0.1), (179.9, -179.9), (-0.1, 360.1)],
)
def test_local_edge_direction_across_the_longitude_seam(target_lon, source_lon):
    """An edge crossing 0 or 180 degrees gets the same vector as the same edge written without the jump."""
    target = torch.deg2rad(torch.tensor([[20.0, target_lon], [20.0, -0.1]], dtype=torch.float64))
    source = torch.deg2rad(torch.tensor([[20.0, source_lon], [20.0, 0.1]], dtype=torch.float64))

    edge_dirs = EdgeDirection(legacy=False)._compute_edge_attribute(x_i=target, x_j=source)

    torch.testing.assert_close(edge_dirs[0], edge_dirs[1], atol=1e-9, rtol=0)


def test_azimuth_is_the_compass_bearing():
    """Azimuth is the bearing clockwise from north, from the target node towards the source node."""
    target = torch.zeros(4, 2, dtype=torch.float64)
    # Sources due north, east, south and west of (0, 0).
    source = torch.deg2rad(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=torch.float64))

    azimuth = Azimuth()._compute_edge_attribute(x_i=target, x_j=source)

    expected = torch.tensor([0.0, math.pi / 2, math.pi, -math.pi / 2], dtype=torch.float64)
    torch.testing.assert_close(azimuth, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("edge_attr_cls", [EdgeLength, GaussianDistanceWeights])
@pytest.mark.parametrize("norm", ["l1", "l2", "unit-max", "unit-std", "unit-range"])
def test_edge_lengths(edge_attr_cls, graph_nodes_and_edges, norm):
    """Test EdgeLength compute method."""
    edge_attr_builder = edge_attr_cls(norm=norm)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)
    assert isinstance(edge_attr, torch.Tensor)


@pytest.mark.parametrize("attribute_builder_cls", [AttributeFromSourceNode, AttributeFromTargetNode])
def test_edge_attribute_from_node(attribute_builder_cls, graph_nodes_and_edges: HeteroData):
    """Test edge attribute builder fails with unknown nodes."""
    edge_attr_builder = attribute_builder_cls(node_attr_name="mask")
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)
    assert isinstance(edge_attr, torch.Tensor)


@pytest.mark.parametrize("attribute_builder", [EdgeDirection(), EdgeLength()])
def test_fail_edge_features(attribute_builder, graph_nodes_and_edges):
    """Test edge attribute builder fails with unknown nodes."""
    # with pytest.raises(AssertionError):
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    attribute_builder(x=(source_nodes, target_nodes), edge_index=edge_index)


def test_radial_basis_features_default(graph_nodes_and_edges):
    """Test RadialBasisFeatures with default parameters (adaptive scaling)."""
    edge_attr_builder = RadialBasisFeatures()
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    assert isinstance(edge_attr, torch.Tensor)
    assert edge_attr.shape[0] == edge_index.shape[1]  # num_edges
    assert edge_attr.shape[1] == 5  # default 5 centers

    # Check per-target-node per-RBF-center normalization
    # Within each RBF center, edges to same target should sum to ~1
    target_indices = edge_index[1]  # Target nodes for each edge
    for center_idx in range(edge_attr.shape[1]):
        for target_node in target_indices.unique():
            mask = target_indices == target_node
            center_sum = edge_attr[mask, center_idx].sum()
            assert torch.isclose(center_sum, torch.tensor(1.0, dtype=edge_attr.dtype), atol=1e-6)


def test_radial_basis_features_global_scale(graph_nodes_and_edges):
    """Test RadialBasisFeatures with global r_scale."""
    edge_attr_builder = RadialBasisFeatures(r_scale=1.0)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    assert isinstance(edge_attr, torch.Tensor)
    assert edge_attr.shape[0] == edge_index.shape[1]

    # Check per-target-node per-RBF-center normalization
    target_indices = edge_index[1]
    for center_idx in range(edge_attr.shape[1]):
        for target_node in target_indices.unique():
            mask = target_indices == target_node
            center_sum = edge_attr[mask, center_idx].sum()
            assert torch.isclose(center_sum, torch.tensor(1.0, dtype=edge_attr.dtype), atol=1e-6)


def test_radial_basis_features_custom_centers(graph_nodes_and_edges):
    """Test RadialBasisFeatures with custom centers."""
    custom_centers = [0.0, 0.33, 0.67, 1.0]
    edge_attr_builder = RadialBasisFeatures(centers=custom_centers, sigma=0.15)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    assert isinstance(edge_attr, torch.Tensor)
    assert edge_attr.shape[1] == len(custom_centers)

    # Check per-target-node per-RBF-center normalization
    target_indices = edge_index[1]
    for center_idx in range(edge_attr.shape[1]):
        for target_node in target_indices.unique():
            mask = target_indices == target_node
            center_sum = edge_attr[mask, center_idx].sum()
            assert torch.isclose(center_sum, torch.tensor(1.0, dtype=edge_attr.dtype), atol=1e-6)


def test_radial_basis_features_epsilon(graph_nodes_and_edges):
    """Test RadialBasisFeatures with custom epsilon."""
    edge_attr_builder = RadialBasisFeatures(epsilon=1e-8)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    assert isinstance(edge_attr, torch.Tensor)
    # Should not crash with division by zero


def test_directional_harmonics_default(graph_nodes_and_edges):
    """Test DirectionalHarmonics with default parameters."""
    edge_attr_builder = DirectionalHarmonics()
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    assert isinstance(edge_attr, torch.Tensor)
    assert edge_attr.shape[0] == edge_index.shape[1]  # num_edges
    assert edge_attr.shape[1] == 2 * 3  # default order=3 -> 2*order features


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("order", [1, 2, 3, 5])
def test_directional_harmonics_order(graph_nodes_and_edges, order, legacy):
    """Test DirectionalHarmonics with different orders."""
    edge_attr_builder = DirectionalHarmonics(order=order, legacy=legacy)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    assert isinstance(edge_attr, torch.Tensor)
    assert edge_attr.shape[1] == 2 * order  # sin and cos for each order
    assert edge_attr.shape[1] == edge_attr_builder.ndim


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("norm", ["l1", "l2", "unit-max", "unit-std", "unit-range"])
def test_directional_harmonics_with_norm(graph_nodes_and_edges, norm, legacy):
    """Test DirectionalHarmonics with different normalization methods."""
    edge_attr_builder = DirectionalHarmonics(order=2, legacy=legacy, norm=norm)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    assert isinstance(edge_attr, torch.Tensor)
    assert edge_attr.shape[1] == 2 * 2  # order=2


@pytest.mark.parametrize("legacy", [True, False])
def test_directional_harmonics_values(graph_nodes_and_edges, legacy):
    """Test that DirectionalHarmonics produces reasonable values."""
    edge_attr_builder = DirectionalHarmonics(order=1, legacy=legacy, norm=None)
    edge_index = graph_nodes_and_edges[TEST_EDGES].edge_index
    source_nodes = graph_nodes_and_edges[TEST_EDGES[0]]
    target_nodes = graph_nodes_and_edges[TEST_EDGES[2]]
    edge_attr = edge_attr_builder(x=(source_nodes, target_nodes), edge_index=edge_index)

    # For order=1, features are [sin(ψ), cos(ψ)]
    # sin²(ψ) + cos²(ψ) = 1
    sin_vals = edge_attr[:, 0]
    cos_vals = edge_attr[:, 1]
    norms = sin_vals**2 + cos_vals**2

    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


@pytest.mark.parametrize("lat", [-70.0, 0.0, 50.0])
@pytest.mark.parametrize("lon", [-150.0, 20.0, 170.0])
def test_local_directional_harmonics_are_multiples_of_the_bearing(lat, lon):
    """With legacy=False, order 1 is the local edge direction and order m is (sin, cos) of m times the bearing."""
    order = 4
    bearings = torch.deg2rad(torch.arange(5.0, 360.0, 25.0, dtype=torch.float64))
    target = torch.deg2rad(torch.tensor([[lat, lon]], dtype=torch.float64)).repeat(len(bearings), 1)
    lat_t, lon_t = target[:, 0], target[:, 1]
    angle = torch.tensor(1e-3, dtype=torch.float64)
    lat_s = torch.asin(torch.sin(lat_t) * torch.cos(angle) + torch.cos(lat_t) * torch.sin(angle) * torch.cos(bearings))
    lon_s = lon_t + torch.atan2(
        torch.sin(bearings) * torch.sin(angle) * torch.cos(lat_t),
        torch.cos(angle) - torch.sin(lat_t) * torch.sin(lat_s),
    )
    source = torch.stack([lat_s, lon_s], dim=1)

    harmonics = DirectionalHarmonics(order=order, legacy=False)._compute_edge_attribute(x_i=target, x_j=source)
    edge_dirs = EdgeDirection(legacy=False)._compute_edge_attribute(x_i=target, x_j=source)

    torch.testing.assert_close(harmonics[:, :2], edge_dirs, atol=0, rtol=0)
    for m in range(1, order + 1):
        expected = torch.stack([torch.sin(m * bearings), torch.cos(m * bearings)], dim=1)
        torch.testing.assert_close(harmonics[:, 2 * (m - 1) : 2 * m], expected, atol=1e-9, rtol=0)


def test_local_directional_harmonics_are_zero_without_a_bearing():
    """With legacy=False, every harmonic of an edge without a bearing is zero."""
    x_i = torch.deg2rad(torch.tensor([[10.0, 20.0], [10.0, 0.0], [90.0, 0.0], [30.0, 0.0]]))
    x_j = torch.deg2rad(torch.tensor([[10.0, 20.0], [10.0, 360.0], [90.0, 90.0], [-30.0, 180.0]]))

    harmonics = DirectionalHarmonics(order=3, legacy=False)._compute_edge_attribute(x_i=x_i, x_j=x_j)

    torch.testing.assert_close(harmonics, torch.zeros(4, 6), atol=0, rtol=0)


@pytest.mark.parametrize(
    "config",
    [
        {"_target_": "anemoi.graphs.edges.attributes.EdgeDirection", "norm": "unit-std"},
        {"_target_": "anemoi.graphs.edges.attributes.EdgeDirection", "norm": "unit-std", "legacy": False},
        {"_target_": "anemoi.graphs.edges.attributes.DirectionalHarmonics", "order": 2},
        {"_target_": "anemoi.graphs.edges.attributes.DirectionalHarmonics", "order": 2, "legacy": False},
    ],
)
def test_direction_schemas_accept_legacy(config):
    """The direction schemas accept the legacy switch and default it to True."""
    validated = TypeAdapter(EdgeAttributeSchema).validate_python(config)

    assert validated.legacy is config.get("legacy", True)


@pytest.mark.parametrize("config", [{"sigma": 0.5}, {"norm": "l2"}, {"sigma": 0.1, "norm": "l1"}])
def test_gaussian_distance_weights_schema_accepts_sigma(config):
    """The Gaussian weights schema accepts sigma, and both sigma and norm are optional."""
    target = "anemoi.graphs.edges.attributes.GaussianDistanceWeights"
    validated = TypeAdapter(EdgeAttributeSchema).validate_python({"_target_": target, **config})

    assert validated.sigma == config.get("sigma", 1.0)


@pytest.mark.parametrize("builder_cls", [AttributeFromSourceNode, AttributeFromTargetNode])
def test_edge_attribute_from_node_schema_takes_node_attr_name(builder_cls):
    """The from-node schemas take the node attribute name, as the builders do, and no norm."""
    target = f"{builder_cls.__module__}.{builder_cls.__name__}"
    adapter = TypeAdapter(EdgeAttributeSchema)

    validated = adapter.validate_python({"_target_": target, "node_attr_name": "uniform"})

    assert validated.node_attr_name == "uniform"
    assert not hasattr(validated, "norm")
    with pytest.raises(ValidationError):
        adapter.validate_python({"_target_": target})
    with pytest.raises(ValidationError):
        adapter.validate_python({"_target_": target, "node_attr_name": "uniform", "norm": "unit-std"})


def test_graph_with_edge_attribute_from_source_node_validates_and_builds(
    config_file: tuple[Path, str], mock_grids_path: tuple[str, int]
):
    """A config using AttributeFromSourceNode passes the schema and builds a graph."""
    tmp_path, config_name = config_file
    config = DotDict.from_file(str(tmp_path / config_name))
    config["overwrite"] = True
    config["nodes"]["test_nodes"]["node_builder"].update(lat_key="latitudes", lon_key="longitudes")
    config["nodes"]["test_nodes"]["attributes"] = {
        "uniform": {"_target_": "anemoi.graphs.nodes.attributes.UniformWeights", "norm": "unit-max"}
    }
    config["edges"][0]["attributes"] = {
        "disc_weight": {
            "_target_": "anemoi.graphs.edges.attributes.AttributeFromSourceNode",
            "node_attr_name": "uniform",
        }
    }

    BaseGraphSchema.model_validate(config)
    graph = GraphCreator.initialize_from_config(config).create_graph()

    edges = graph[("test_nodes", "to", "test_nodes")]
    assert edges["disc_weight"].shape[0] == edges.edge_index.shape[1]
