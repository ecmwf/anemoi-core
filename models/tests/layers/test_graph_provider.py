# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch
from scipy.sparse import csr_matrix, save_npz
from torch_geometric.data import HeteroData
from torch_geometric.data.storage import NodeStorage

from anemoi.graphs.edges.attributes import EdgeLength, Timedeltas
from anemoi.models.layers.graph_provider import (
    DynamicGraphProvider,
    ProjectionGraphProvider,
    StaticGraphProvider,
    transpose_table,
    use_torch_projections,
)
from anemoi.models.layers.sparse_projector import SparseProjector


def test_projection_graph_provider_preserves_row_normalized_weights() -> None:
    graph = HeteroData()
    graph["src"].num_nodes = 3
    graph["dst"].num_nodes = 2

    edge_index = torch.tensor([[0, 1, 2, 0], [0, 0, 1, 1]])
    edge_weight = torch.tensor([0.25, 0.75, 0.6, 0.4])  # per-target sums: [1.0, 1.0]

    graph[("src", "to", "dst")].edge_index = edge_index
    graph[("src", "to", "dst")].gauss_weight = edge_weight

    provider = ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        edge_weight_attribute="gauss_weight",
        row_normalize=False,
        backend="torch",
    )

    edges = provider.get_edges()
    assert edges.layout == torch.sparse_csr

    matrix = edges.to_dense()
    assert matrix.shape == (graph["dst"].num_nodes, graph["src"].num_nodes)

    row_sums = matrix.sum(dim=1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)


def test_projection_graph_provider_accepts_int32_edge_index() -> None:
    graph = HeteroData()
    graph["src"].num_nodes = 3
    graph["dst"].num_nodes = 2

    # GraphCreator may yield int32 edge indices; provider should handle this.
    edge_index = torch.tensor([[0, 1, 2, 0], [0, 0, 1, 1]], dtype=torch.int32)
    edge_weight = torch.tensor([0.25, 0.75, 0.6, 0.4], dtype=torch.float32)

    graph[("src", "to", "dst")].edge_index = edge_index
    graph[("src", "to", "dst")].gauss_weight = edge_weight

    provider = ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        edge_weight_attribute="gauss_weight",
        row_normalize=False,
        backend="torch",
    )

    edges = provider.get_edges()
    assert edges.layout == torch.sparse_csr

    matrix = edges.to_dense()
    assert matrix.shape == (graph["dst"].num_nodes, graph["src"].num_nodes)
    row_sums = matrix.sum(dim=1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)


def test_projection_graph_provider_does_not_mutate_graph_weights() -> None:
    graph = _make_graph_with_edges()
    graph["data"].area = torch.tensor([2.0, 3.0, 4.0])
    original_weights = graph["data", "to", "target"].gauss_weight.clone()

    ProjectionGraphProvider(
        graph=graph,
        edges_name=("data", "to", "target"),
        edge_weight_attribute="gauss_weight",
        src_node_weight_attribute="area",
    )

    torch.testing.assert_close(graph["data", "to", "target"].gauss_weight, original_weights)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {
            "file_path": "/unused/projection.npz",
            "edges_name": ("data", "to", "target"),
        },
    ],
)
def test_projection_graph_provider_requires_exactly_one_source(kwargs) -> None:
    with pytest.raises(ValueError, match="Exactly one of file_path or edges_name"):
        ProjectionGraphProvider(**kwargs)


def _make_graph_with_edges() -> HeteroData:
    graph = HeteroData()
    graph["data"].num_nodes = 3
    graph["target"].num_nodes = 2
    edge_index = torch.tensor([[0, 1, 2, 0], [0, 0, 1, 1]])
    edge_weight = torch.tensor([0.25, 0.75, 0.6, 0.4])
    graph[("data", "to", "target")].edge_index = edge_index
    graph[("data", "to", "target")].gauss_weight = edge_weight
    return graph


def test_from_config_returns_none_for_none() -> None:
    assert ProjectionGraphProvider.from_config(None) is None


def test_from_config_returns_none_for_empty_dict() -> None:
    assert ProjectionGraphProvider.from_config({}) is None


def test_from_config_file_mode(mocker) -> None:
    import numpy as np

    # rows do not sum to 1, so row_normalize (forwarded to the file path) is observable.
    mocker.patch(
        "anemoi.models.layers.graph_provider.load_npz",
        return_value=csr_matrix(np.array([[2.0, 2.0], [1.0, 3.0]])),
    )

    normalized = ProjectionGraphProvider.from_config(
        {"matrix_path": "/fake/path.npz", "row_normalize": True}, backend="torch"
    )
    assert isinstance(normalized, ProjectionGraphProvider)
    row_sums = normalized.get_edges().to_dense().sum(dim=1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)

    unnormalized = ProjectionGraphProvider.from_config(
        {"matrix_path": "/fake/path.npz", "row_normalize": False}, backend="torch"
    )
    row_sums = unnormalized.get_edges().to_dense().sum(dim=1)
    assert torch.allclose(row_sums, torch.tensor([4.0, 4.0]), atol=1e-6)


def test_from_config_edges_mode() -> None:
    graph = _make_graph_with_edges()
    provider = ProjectionGraphProvider.from_config(
        {
            "edges_name": ("data", "to", "target"),
            "edge_weight_attribute": "gauss_weight",
        },
        graph_data=graph,
        backend="torch",
    )
    assert isinstance(provider, ProjectionGraphProvider)
    matrix = provider.get_edges().to_dense()
    assert matrix.shape == (2, 3)


def test_from_config_edges_mode_requires_graph_data() -> None:
    with pytest.raises(ValueError, match="graph_data is required"):
        ProjectionGraphProvider.from_config({"edges_name": ("data", "to", "target")})


def test_from_config_ambiguous_raises() -> None:
    with pytest.raises(ValueError, match="at most one of"):
        ProjectionGraphProvider.from_config(
            {"matrix_path": "/fake/path.npz", "edges_name": ("data", "to", "target")},
        )


def test_from_config_invalid_raises() -> None:
    with pytest.raises(ValueError, match="must specify"):
        ProjectionGraphProvider.from_config({"unknown_key": "value"})


def test_projection_graph_provider_row_normalizes_csr_matrix() -> None:
    graph = HeteroData()
    graph["src"].num_nodes = 3
    graph["dst"].num_nodes = 2

    graph[("src", "to", "dst")].edge_index = torch.tensor([[0, 1, 2, 0], [0, 0, 1, 1]])
    graph[("src", "to", "dst")].gauss_weight = torch.tensor([2.0, 8.0, 6.0, 4.0])

    provider = ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        edge_weight_attribute="gauss_weight",
        row_normalize=True,
        backend="torch",
    )

    edges = provider.get_edges()
    assert edges.layout == torch.sparse_csr

    expected = torch.tensor([[0.2, 0.8, 0.0], [0.4, 0.0, 0.6]])
    assert torch.allclose(edges.to_dense(), expected, atol=1e-6)


def test_projection_graph_provider_retains_requested_dtype() -> None:
    graph = HeteroData()
    graph["src"].num_nodes = 3
    graph["dst"].num_nodes = 2
    graph[("src", "to", "dst")].edge_index = torch.tensor([[0, 1, 2, 0], [0, 0, 1, 1]])

    provider = ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        backend="torch",
    )

    float64_matrix = provider.get_edges(dtype=torch.float64)

    assert float64_matrix.dtype == torch.float64
    assert provider.get_edges(dtype=torch.float64) is float64_matrix


def test_projection_graph_provider_loads_npz_as_csr(tmp_path) -> None:
    file_path = tmp_path / "projection.npz"
    expected = torch.tensor([[0.25, 0.75, 0.0], [0.4, 0.0, 0.6]], dtype=torch.float32)
    save_npz(file_path, csr_matrix(expected.numpy()))

    provider = ProjectionGraphProvider(
        file_path=file_path,
        row_normalize=False,
        backend="torch",
    )

    edges = provider.get_edges()
    assert edges.layout == torch.sparse_csr
    assert torch.allclose(edges.to_dense(), expected)


def _uneven_provider(backend: str = "triton") -> ProjectionGraphProvider:
    """Four target nodes reading 2, 0, 3 and 1 of five source nodes."""
    graph = HeteroData()
    graph["src"].num_nodes = 5
    graph["dst"].num_nodes = 4
    graph[("src", "to", "dst")].edge_index = torch.tensor([[4, 1, 0, 2, 3, 2], [0, 0, 2, 2, 2, 3]])
    graph[("src", "to", "dst")].weight = torch.tensor([0.5, 0.25, 0.1, 0.2, 0.3, 1.0])
    return ProjectionGraphProvider(
        graph=graph, edges_name=("src", "to", "dst"), edge_weight_attribute="weight", backend=backend
    )


def _dense_from_table(neighbours: torch.Tensor, weights: torch.Tensor, num_sources: int) -> torch.Tensor:
    dense = torch.zeros(neighbours.shape[0], num_sources)
    dense.scatter_add_(1, neighbours.long(), weights)
    return dense


def test_projection_table_holds_the_matrix() -> None:
    neighbours, weights, row_lengths = _uneven_provider("triton").get_table()

    assert neighbours.dtype == row_lengths.dtype == torch.int32
    assert weights.dtype == torch.float32
    assert neighbours.shape == weights.shape == (4, 3)
    assert row_lengths.tolist() == [2, 0, 3, 1]
    expected = _uneven_provider("torch").get_edges().to_dense()
    torch.testing.assert_close(_dense_from_table(neighbours, weights, 5), expected)
    # The empty row has zero weights.
    assert (weights[1] == 0).all()


def test_each_backend_keeps_only_its_form_of_the_matrix() -> None:
    table_provider = _uneven_provider("triton")
    matrix_provider = _uneven_provider("torch")

    assert table_provider.shape == matrix_provider.shape == (4, 5)
    assert table_provider.projection_matrix is None
    assert matrix_provider.projection_table is None
    with pytest.raises(ValueError, match="get_table"):
        table_provider.get_edges()
    with pytest.raises(ValueError, match="get_edges"):
        matrix_provider.get_table()


def test_transposed_table_holds_the_transposed_matrix() -> None:
    provider = _uneven_provider("triton")
    neighbours, weights, _ = provider.get_table()

    rows, transposed_weights, counts = provider.get_transposed_table()

    num_targets, num_sources = provider.shape
    torch.testing.assert_close(
        _dense_from_table(rows, transposed_weights, num_targets),
        _dense_from_table(neighbours, weights, num_sources).T,
    )
    # Source 0 is read by target 2, source 2 by targets 2 and 3, and so on.
    assert counts.tolist() == [1, 1, 2, 1, 1]
    assert provider.get_transposed_table() is provider.get_transposed_table()


def test_transposed_table_keeps_the_rows_in_order_in_bands(monkeypatch) -> None:
    from anemoi.models.layers import graph_provider

    generator = torch.Generator().manual_seed(0)
    neighbours = torch.randint(0, 50, (300, 7), generator=generator, dtype=torch.int32)
    row_lengths = torch.randint(0, 8, (300,), generator=generator, dtype=torch.int32)
    weights = torch.rand(300, 7, generator=generator)

    expected = transpose_table(neighbours, 50, row_lengths, weights)
    monkeypatch.setattr(graph_provider, "_TABLE_BAND_ENTRIES", 20)
    rows, transposed_weights, counts = transpose_table(neighbours, 50, row_lengths, weights)

    assert all(torch.equal(a, b) for a, b in zip((rows, transposed_weights, counts), expected, strict=True))
    for column, count in enumerate(counts.tolist()):
        assert rows[column, :count].tolist() == sorted(rows[column, :count].tolist())
    stored = torch.arange(7)[None, :] < row_lengths[:, None]
    assert counts.tolist() == torch.bincount(neighbours[stored].long(), minlength=50).tolist()


def test_transposed_table_refuses_tables_that_are_too_large(monkeypatch) -> None:
    from anemoi.models.layers import graph_provider

    # 4 rows that all read column 0 of 2 make a transposed table of 2 x 4 entries.
    neighbours = torch.zeros(4, 1, dtype=torch.int32)
    transpose_table(neighbours, 2)
    monkeypatch.setattr(graph_provider, "_MAX_TABLE_ENTRIES", 8)
    transpose_table(neighbours, 2)
    monkeypatch.setattr(graph_provider, "_MAX_TABLE_ENTRIES", 7)
    with pytest.raises(ValueError, match="too large"):
        transpose_table(neighbours, 2)


def test_projection_table_built_in_bands_is_the_same(monkeypatch) -> None:
    from anemoi.models.layers import graph_provider

    expected = _uneven_provider().get_table()
    monkeypatch.setattr(graph_provider, "_TABLE_BAND_ENTRIES", 3)
    banded = _uneven_provider().get_table()

    for table, expected_table in zip(banded, expected):
        torch.testing.assert_close(table, expected_table)


def test_projection_table_refuses_tables_that_are_too_large(monkeypatch) -> None:
    from anemoi.models.layers import graph_provider

    # Four rows padded to the longest row of 3 make a table of 12 entries.
    monkeypatch.setattr(graph_provider, "_MAX_TABLE_ENTRIES", 12)
    _uneven_provider("triton")
    monkeypatch.setattr(graph_provider, "_MAX_TABLE_ENTRIES", 11)
    with pytest.raises(ValueError, match="too large"):
        _uneven_provider("triton")


def test_projection_table_is_shared_by_copies() -> None:
    import copy

    provider = _uneven_provider()
    table = provider.get_table()

    assert provider.get_table() is table
    copied = copy.deepcopy(provider)
    assert all(copied_table is shared for copied_table, shared in zip(copied.get_table(), table, strict=True))


def test_switching_to_the_torch_backend_gives_the_matrix_back() -> None:
    provider = _uneven_provider("triton")
    expected = _uneven_provider("torch")

    provider.use_torch_backend()

    assert provider.backend == "torch"
    assert provider.projection_table is None
    torch.testing.assert_close(provider.get_edges().to_dense(), expected.get_edges().to_dense())
    # Rows of 2, 0, 3 and 1 entries project as with the torch matrix.
    x = torch.randn(2, 5, 3)
    torch.testing.assert_close(SparseProjector()(x, provider), SparseProjector()(x, expected))


def test_provider_pickled_by_an_older_version_gets_the_torch_backend() -> None:
    import pickle

    # Providers pickled before the triton backend existed have no backend, shape or table.
    old = _uneven_provider("torch")
    for name in ("backend", "shape", "projection_table"):
        del old.__dict__[name]

    provider = pickle.loads(pickle.dumps(old))

    assert provider.backend == "torch"
    assert provider.projection_table is None
    assert provider.shape == tuple(provider.get_edges().shape)
    x = torch.randn(2, 5, 3)
    torch.testing.assert_close(SparseProjector()(x, provider), SparseProjector()(x, _uneven_provider("torch")))


def test_triton_backend_on_a_cpu_tells_how_to_switch_to_torch() -> None:
    provider = _uneven_provider("triton")

    with pytest.raises(RuntimeError, match="runs only on a GPU.*use_torch_projections"):
        SparseProjector()(torch.randn(2, 5, 3), provider)


def test_use_torch_projections_switches_every_projection_in_a_model() -> None:
    model = torch.nn.ModuleDict(
        {
            "residual": _uneven_provider("triton"),
            "nested": torch.nn.Sequential(torch.nn.Linear(2, 2), _uneven_provider("triton")),
            "already_torch": _uneven_provider("torch"),
        }
    )

    use_torch_projections(model)

    providers = [module for module in model.modules() if isinstance(module, ProjectionGraphProvider)]
    assert len(providers) == 3
    assert all(provider.backend == "torch" and provider.projection_table is None for provider in providers)


def test_matrix_first_cast_in_inference_mode_can_be_used_in_training() -> None:
    # Lightning runs validation, the first use of the loss, under torch.inference_mode.
    provider = _uneven_provider("torch")
    x = torch.randn(2, 5, 3, dtype=torch.float64)
    with torch.inference_mode():
        SparseProjector()(x, provider, matrix_dtype=torch.float64)

    x = x.clone().requires_grad_(True)
    SparseProjector()(x, provider, matrix_dtype=torch.float64).sum().backward()

    assert x.grad is not None


class _FixedEdgeBuilder:
    @staticmethod
    def compute_edge_index_from_coords(source_coords: torch.Tensor, target_coords: torch.Tensor) -> torch.Tensor:
        del source_coords, target_coords
        return torch.tensor([[0, 1, 2, 0], [0, 0, 1, 1]])


def _dynamic_provider(attribute) -> DynamicGraphProvider:
    provider = DynamicGraphProvider.__new__(DynamicGraphProvider)
    torch.nn.Module.__init__(provider)
    provider.edge_builder = _FixedEdgeBuilder()
    provider.attributes_config = {"feature": attribute}
    provider._edge_dim = attribute.ndim
    provider._capture_request = None
    provider._captured_graph = None
    return provider


def test_dynamic_graph_provider_routes_source_timedeltas() -> None:
    provider = _dynamic_provider(Timedeltas(node_axis="source", scale_seconds=3600.0))
    src_coords = torch.tensor([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    dst_coords = torch.tensor([[0.0, 0.0], [0.3, 0.3]])

    edge_attr, edge_index = provider.build_graph(
        src_coords,
        dst_coords,
        src_timedeltas=torch.tensor([-3600.0, 0.0, 7200.0]),
    )

    assert torch.equal(edge_index, torch.tensor([[0, 1, 2, 0], [0, 0, 1, 1]], device=edge_index.device))
    assert torch.equal(
        edge_attr.squeeze(-1),
        torch.tensor([-1.0, 0.0, 2.0, -1.0], device=edge_attr.device),
    )


def test_dynamic_graph_provider_routes_target_timedeltas() -> None:
    provider = _dynamic_provider(Timedeltas(node_axis="target", scale_seconds=3600.0))
    src_coords = torch.tensor([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    dst_coords = torch.tensor([[0.0, 0.0], [0.3, 0.3]])

    edge_attr, _ = provider.build_graph(
        src_coords,
        dst_coords,
        dst_timedeltas=torch.tensor([1800.0, 3600.0]),
    )

    assert torch.equal(edge_attr.squeeze(-1), torch.tensor([0.5, 0.5, 1.0, 1.0], device=edge_attr.device))


def test_dynamic_graph_provider_batches_timedeltas_with_coordinates() -> None:
    provider = _dynamic_provider(Timedeltas(node_axis="source", scale_seconds=3600.0))
    src_coords = torch.zeros(6, 2)
    dst_coords = torch.zeros(4, 2)

    edge_attr, edge_index = provider.build_graph(
        src_coords,
        dst_coords,
        src_timedeltas=torch.tensor([-3600.0, 0.0, 3600.0, 7200.0, 10800.0, 14400.0]),
        src_batch_sizes=(3, 3),
        dst_batch_sizes=(2, 2),
    )

    assert torch.equal(
        edge_index,
        torch.tensor(
            [[0, 1, 2, 0, 3, 4, 5, 3], [0, 0, 1, 1, 2, 2, 3, 3]],
            device=edge_index.device,
        ),
    )
    assert torch.equal(
        edge_attr.squeeze(-1),
        torch.tensor([-1.0, 0.0, 1.0, -1.0, 2.0, 3.0, 4.0, 2.0], device=edge_attr.device),
    )


def test_dynamic_graph_provider_batches_empty_and_nonempty_samples_on_one_device() -> None:
    provider = _dynamic_provider(Timedeltas(node_axis="source", scale_seconds=3600.0))

    edge_attr, edge_index = provider.build_graph(
        src_coords=torch.zeros(3, 2),
        dst_coords=torch.zeros(4, 2),
        src_timedeltas=torch.tensor([3600.0, 7200.0, 10800.0]),
        src_batch_sizes=(0, 3),
        dst_batch_sizes=(2, 2),
    )

    assert edge_attr.device == edge_index.device
    assert edge_attr.shape == (4, 1)
    assert torch.equal(
        edge_attr.squeeze(-1),
        torch.tensor([1.0, 2.0, 3.0, 1.0], device=edge_attr.device),
    )


def test_dynamic_graph_capture_keeps_timedeltas_and_encoded_edges() -> None:
    provider = _dynamic_provider(Timedeltas(node_axis="source", scale_seconds=3600.0))
    provider.capture_next_graph("obs", "hidden")
    src_coords = torch.tensor([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    dst_coords = torch.tensor([[0.0, 0.0], [0.3, 0.3]])
    src_timedeltas = torch.tensor([-3600.0, 0.0, 7200.0])

    provider.get_edges(
        src_coords=src_coords,
        dst_coords=dst_coords,
        src_timedeltas=src_timedeltas,
        shard_edges=False,
        act_checkpoint=False,
    )
    graph = provider.consume_captured_graph()

    assert graph is not None
    assert torch.equal(graph["obs"].timedeltas, src_timedeltas)
    assert torch.equal(
        graph[("obs", "to", "hidden")].feature.squeeze(-1),
        torch.tensor([-1.0, 0.0, 2.0, -1.0]),
    )


def test_dynamic_graph_provider_checkpoints_timedelta_inputs() -> None:
    provider = _dynamic_provider(Timedeltas(node_axis="source", scale_seconds=3600.0))
    device = provider.attributes_config["feature"].device

    edge_attr, edge_index, shard_sizes = provider.get_edges(
        src_coords=torch.tensor([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]], device=device),
        dst_coords=torch.tensor([[0.0, 0.0], [0.3, 0.3]], device=device),
        src_timedeltas=torch.tensor([-3600.0, 0.0, 7200.0], device=device),
        shard_edges=False,
    )

    assert edge_attr.shape == (4, 1)
    assert edge_index.shape == (2, 4)
    assert shard_sizes is None


def test_dynamic_graph_provider_keeps_coordinate_attributes_working() -> None:
    provider = _dynamic_provider(EdgeLength(norm=None))
    src_coords = torch.tensor([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    dst_coords = torch.tensor([[0.0, 0.0], [0.3, 0.3]])

    edge_attr, edge_index = provider.build_graph(src_coords, dst_coords)
    source_nodes = NodeStorage()
    source_nodes.x = src_coords
    target_nodes = NodeStorage()
    target_nodes.x = dst_coords
    # anemoi-graphs attribute builders compute on the device picked when they are created
    # (a GPU if one is visible). Pin the reference to the input device, as the provider does.
    reference = EdgeLength(norm=None)
    reference.device = src_coords.device
    expected = reference(
        x=(source_nodes, target_nodes),
        edge_index=edge_index,
    )

    assert torch.allclose(edge_attr, expected)


@pytest.mark.parametrize("trainable_size", [0, 2])
def test_static_graph_provider_expands_edge_attr_with_batch(trainable_size: int) -> None:
    graph = HeteroData()
    graph.edge_index = torch.tensor([[0, 1, 2, 0], [1, 0, 1, 0]], dtype=torch.long)
    graph.edge_attr = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float32)
    provider = StaticGraphProvider(
        graph=graph, edge_attributes=["edge_attr"], src_size=3, dst_size=2, trainable_size=trainable_size
    )
    batch_size = 3

    edge_attr, edge_index, _ = provider.get_edges(batch_size=batch_size, shard_edges=False, act_checkpoint=False)

    num_edges = graph.edge_index.shape[1]
    assert edge_index.shape == (2, batch_size * num_edges)
    assert edge_attr.shape == (batch_size * num_edges, provider.edge_dim)
    # Every sample sees the same (dst-sorted) static attributes.
    torch.testing.assert_close(edge_attr[:, :1], provider.edge_attr.repeat(batch_size, 1))
