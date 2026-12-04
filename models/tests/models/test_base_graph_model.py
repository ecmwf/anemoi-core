# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch_geometric.data import HeteroData

import anemoi.models.data.sources.gridded as gridded_module
import anemoi.models.preprocessing.spatial as spatial_module
from anemoi.models.data import Batch
from anemoi.models.data import TensorLayout
from anemoi.models.layers.residual import NoSkipConnection
from anemoi.models.layers.residual import SkipConnection
from anemoi.models.models.base import BaseGraphModel
from anemoi.models.models.base import hidden_node_names
from anemoi.models.preprocessing.spatial import SpatialPreprocessor
from anemoi.models.utils.config import COORDS_DIM
from anemoi.models.utils.graphs import split_graph_config
from tests.batch_builders import build_batch


class DummyGraphModel(BaseGraphModel):
    def _build_networks(self, model_config, static_graph, dynamic_graph_config) -> None:
        self.seen_hidden_name = model_config.model.hidden_nodes_name

    def _assemble_input(self, x, batch_size, grid_shard_sizes=None, model_comm_group=None):
        return x

    def _assemble_output(self, x_out, x_skip, batch_size, ensemble_size, dtype):
        return x_out

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class _IndexGroup(SimpleNamespace):
    def __len__(self):
        return len(self.prognostic)


def _make_data_indices() -> dict:
    dataset_indices = SimpleNamespace(
        model=SimpleNamespace(
            input=_IndexGroup(prognostic=[0], forcing=[]),
            output=_IndexGroup(
                prognostic=[0], full=[0], diagnostic=[], name_to_index={"var": 0}, ordered_names=["var"]
            ),
            _forcing=[],
        ),
        data=SimpleNamespace(
            input=SimpleNamespace(
                name_to_index={"var": 0},
            ),
        ),
        name_to_index={"var": 0},
    )
    return {"data": dataset_indices}


def _make_graph() -> HeteroData:
    graph = HeteroData()
    graph["data"].x = torch.zeros(2, 2)
    graph["data"].num_nodes = 2
    graph["hidden"].x = torch.zeros(1, 2)
    graph["hidden"].num_nodes = 1
    return graph


def _make_hierarchical_graph() -> HeteroData:
    graph = HeteroData()
    graph["data"].x = torch.zeros(2, 2)
    graph["data"].num_nodes = 2
    for hidden_name in ["hidden_1", "hidden_2", "hidden_3"]:
        graph[hidden_name].x = torch.zeros(1, 2)
        graph[hidden_name].num_nodes = 1
    return graph


def test_base_graph_model_builds_with_omegaconf_config() -> None:
    model_config = OmegaConf.create(
        {
            "node_trainable_parameters": {
                "data": 0,
                "hidden": 0,
            },
            "model": {
                "hidden_nodes_name": "hidden",
                "latent_skip": False,
            },
            "encoders": {
                0: {
                    "source_datasets": ["data"],
                    "dataset_fusing_strategy": "none",
                    "mapper": {},
                },
            },
            "decoders": {
                0: {
                    "target_datasets": ["data"],
                    "target_node_features": ["coordinates"],
                    "mapper": {},
                },
            },
            "residual": {
                "datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection"}},
            },
            "bounding": {"datasets": {"data": []}},
        },
    )

    graph = _make_graph()
    model = DummyGraphModel(
        model_config=model_config,
        data_indices=_make_data_indices(),
        statistics={"data": None},
        n_step_input={"data": 1},
        n_step_output={"data": 1},
        static_graph_data=graph,
        dynamic_graph_config={"nodes": {}, "edges": {}},
    )

    assert model.seen_hidden_name == "hidden"
    assert "data" in model.residual
    assert model.target_dim["data"] == 4


def test_base_graph_model_accepts_omegaconf_hidden_node_lists() -> None:
    model_config = OmegaConf.create(
        {
            "num_channels": 8,
            "node_trainable_parameters": {
                "data": 0,
                "hidden": 0,
            },
            "model": {
                "hidden_nodes_name": ["hidden_1", "hidden_2", "hidden_3"],
                "latent_skip": False,
            },
            "encoders": {
                0: {
                    "source_datasets": ["data"],
                    "dataset_fusing_strategy": "none",
                    "mapper": {},
                },
            },
            "decoders": {
                0: {
                    "target_datasets": ["data"],
                    "target_node_features": ["coordinates"],
                    "mapper": {},
                },
            },
            "residual": {
                "datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection"}},
            },
            "bounding": {"datasets": {"data": []}},
        },
    )

    graph = _make_hierarchical_graph()
    model = DummyGraphModel(
        model_config=model_config,
        data_indices=_make_data_indices(),
        statistics={"data": None},
        n_step_input={"data": 1},
        n_step_output={"data": 1},
        static_graph_data=graph,
        dynamic_graph_config={"nodes": {}, "edges": {}},
    )

    assert list(model.seen_hidden_name) == ["hidden_1", "hidden_2", "hidden_3"]
    assert model.hidden_names == ["hidden_1", "hidden_2", "hidden_3"]
    assert model.graph_geometry.num_nodes["hidden_3"] == 1


# ---------------------------------------------------------------------------
# Hidden-mesh routing (adapted to the routing reading ``_graph_name_hidden``)
# ---------------------------------------------------------------------------


def _route_hidden_nodes(hidden_nodes_name, dataset_names=("a", "b")) -> SimpleNamespace:
    """Run the hidden-node routing on a bare namespace, without building a model."""
    model = SimpleNamespace(dataset_names=list(dataset_names), _graph_name_hidden=hidden_nodes_name)
    BaseGraphModel._build_hidden_node_routing(model)
    return model


def test_hidden_node_routing_string_applies_to_all_datasets() -> None:
    model = _route_hidden_nodes("hidden")

    assert model.dataset2hidden == {"a": "hidden", "b": "hidden"}
    assert model.hidden_names == ["hidden"]


@pytest.mark.parametrize("as_omegaconf", [False, True])
def test_hidden_node_routing_mapping_keeps_order_and_deduplicates(as_omegaconf) -> None:
    mapping = {"a": "hidden_1", "b": "hidden_2", "c": "hidden_1"}
    model = _route_hidden_nodes(OmegaConf.create(mapping) if as_omegaconf else mapping, ("a", "b", "c"))

    assert model.dataset2hidden == mapping
    assert model.hidden_names == ["hidden_1", "hidden_2"]


@pytest.mark.parametrize("as_omegaconf", [False, True])
def test_hierarchical_routing_encodes_every_dataset_into_the_first_level(as_omegaconf) -> None:
    levels = ["hidden_1", "hidden_2"]
    model = _route_hidden_nodes(OmegaConf.create(levels) if as_omegaconf else levels)

    assert model.dataset2hidden == {"a": "hidden_1", "b": "hidden_1"}
    assert model.hidden_names == levels


def test_hidden_node_routing_rejects_mapping_missing_a_dataset() -> None:
    with pytest.raises(AssertionError, match=r"missing for datasets \['b'\]"):
        _route_hidden_nodes({"a": "hidden"})


def test_hidden_node_routing_rejects_mapping_with_unknown_dataset() -> None:
    with pytest.raises(AssertionError, match=r"unknown datasets \['c'\]"):
        _route_hidden_nodes({"a": "hidden", "b": "hidden", "c": "hidden"})


def test_hidden_node_routing_rejects_unsupported_type() -> None:
    with pytest.raises(TypeError, match="Hidden nodes name must be"):
        _route_hidden_nodes(3)


def test_active_hidden_name_for_datasets_sharing_a_mesh() -> None:
    model = _route_hidden_nodes({"a": "hidden_1", "b": "hidden_2", "c": "hidden_1"}, ("a", "b", "c"))

    assert BaseGraphModel._get_active_hidden_name(model, ["a"]) == "hidden_1"
    assert BaseGraphModel._get_active_hidden_name(model, ["a", "c"]) == "hidden_1"
    assert BaseGraphModel._get_active_hidden_name(model, ["b"]) == "hidden_2"


def test_active_hidden_name_rejects_batch_mixing_meshes() -> None:
    model = _route_hidden_nodes({"a": "hidden_1", "b": "hidden_2"})

    with pytest.raises(ValueError, match="same hidden mesh"):
        BaseGraphModel._get_active_hidden_name(model, ["a", "b"])


@pytest.mark.parametrize(
    ("hidden_nodes_name", "expected"),
    [
        ("hidden", ["hidden"]),
        (["hidden_1", "hidden_2"], ["hidden_1", "hidden_2"]),
        ({"a": "hidden_1", "b": "hidden_2", "c": "hidden_1"}, ["hidden_1", "hidden_2"]),
    ],
)
def test_hidden_node_names(hidden_nodes_name, expected) -> None:
    assert hidden_node_names(hidden_nodes_name) == expected
    assert hidden_node_names(OmegaConf.create({"h": hidden_nodes_name}).h) == expected


def test_split_graph_config_marks_mapped_hidden_meshes_static() -> None:
    """A dataset mapping marks its hidden meshes static, not the dataset names."""
    graph_config = OmegaConf.create(
        {
            "nodes": {"a": {}, "b": {}, "hidden_1": {}, "hidden_2": {}},
            "edges": [
                {"source_name": "a", "target_name": "hidden_1", "edge_builders": [], "attributes": {}},
                {"source_name": "hidden_2", "target_name": "hidden_2", "edge_builders": [], "attributes": {}},
            ],
        },
    )
    is_dataset_static = {"a": True, "b": False}

    static, dynamic = split_graph_config(
        graph_config, is_dataset_static, OmegaConf.create({"a": "hidden_1", "b": "hidden_2"})
    )

    assert set(static.nodes) == {"a", "hidden_1", "hidden_2"}
    assert set(dynamic.nodes) == {"b"}
    assert len(static.edges) == 2


def test_latent_input_dim_uses_the_meshes_datasets_are_encoded_into() -> None:
    """Hierarchical levels may differ in trainable size: only the first level is encoded into."""
    model = _route_hidden_nodes(["hidden_1", "hidden_2", "hidden_3"])
    model.node_attributes = SimpleNamespace(num_trainable_parameters={"hidden_1": 8, "hidden_2": 0})

    assert BaseGraphModel._calculate_input_dim_latent(model) == COORDS_DIM + 8


def test_latent_input_dim_rejects_mapped_meshes_of_different_widths() -> None:
    model = _route_hidden_nodes({"a": "hidden_1", "b": "hidden_2"})
    model.node_attributes = SimpleNamespace(num_trainable_parameters={"hidden_1": 8, "hidden_2": 0})

    with pytest.raises(AssertionError, match="same node attribute dimension"):
        BaseGraphModel._calculate_input_dim_latent(model)


def test_unpickling_a_model_without_hidden_routing_fills_it_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inference checkpoints pickle the model; ones pickled before per-mesh routing must still run."""
    model = _make_minimal_model()
    provider = nn.Linear(1, 1)
    state = dict(model.__dict__)
    state["_modules"] = {**state["_modules"], "processor_graph_provider": provider}
    del state["dataset2hidden"], state["hidden_names"]

    restored = DummyGraphModel.__new__(DummyGraphModel)
    restored.__setstate__(state)

    assert restored.dataset2hidden == {"data": "hidden"}
    assert restored.hidden_names == ["hidden"]
    assert isinstance(restored.processor_graph_provider, nn.ModuleDict)
    assert restored.processor_graph_provider["hidden"] is provider


# ---------------------------------------------------------------------------
# predict_step — spatial preprocessor ordering
# ---------------------------------------------------------------------------


def _make_minimal_model() -> DummyGraphModel:
    """Return a DummyGraphModel with a working predict_step."""
    model_config = OmegaConf.create(
        {
            "num_channels": 8,
            "node_trainable_parameters": {"data": 0, "hidden": 0},
            "model": {"hidden_nodes_name": "hidden", "latent_skip": False},
            "encoders": {
                0: {
                    "source_datasets": ["data"],
                    "dataset_fusing_strategy": "none",
                    "mapper": {},
                },
            },
            "decoders": {
                0: {
                    "target_datasets": ["data"],
                    "target_node_features": ["coordinates"],
                    "mapper": {},
                },
            },
            "residual": {
                "datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection"}},
            },
            "bounding": {"datasets": {"data": []}},
        }
    )
    graph = _make_graph()
    return DummyGraphModel(
        model_config=model_config,
        data_indices=_make_data_indices(),
        statistics={"data": None},
        n_step_input={"data": 1},
        n_step_output={"data": 1},
        static_graph_data=graph,
        dynamic_graph_config={"nodes": {}, "edges": {}},
    )


def _gridded_batch(grid: int, variables: list[str]) -> Batch:
    """Single-sample gridded batch on ``grid`` points."""
    return build_batch(
        values={"data": torch.zeros(1, 1, 1, grid, len(variables))},
        coordinates={"data": torch.zeros(grid, 2)},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": variables},
    )


def _target_template(grid: int) -> dict:
    """The decode geometry of ``data``: its grid of ``grid`` points, without data."""
    return {"data": _gridded_batch(grid=grid, variables=["var"])["data"].template()}


def _identity_pre_processor():
    """Pre-processor that returns its input unchanged (identity)."""

    class _Proc:
        def __call__(self, x, in_place=False):
            return x

    return _Proc()


def test_predict_step_spatial_preprocessors_called_before_normalization(monkeypatch):
    """Spatial preprocessors must be called before normalization preprocessors."""
    call_order = []

    class RecordingSpatialProcessor(SpatialPreprocessor):
        def forward(self, x, model_comm_group=None, grid_shard_sizes=None):
            call_order.append("spatial")
            return x, grid_shard_sizes

    class RecordingPreProcessor:
        def __call__(self, x, in_place=False):
            call_order.append("pre")
            return x

    model = _make_minimal_model()

    # Patch forward so predict_step can complete without a real graph network.
    monkeypatch.setattr(model, "forward", lambda x, **kw: Batch({"data": x["data"]}))

    spatial_processors = nn.ModuleDict({"data": RecordingSpatialProcessor()})
    pre_processors = {"data": RecordingPreProcessor()}
    post_processors = {"data": _identity_pre_processor()}

    with torch.no_grad():
        model.predict_step(
            _gridded_batch(grid=2, variables=["var"]),
            target_template=_target_template(grid=2),
            target_forcing=_gridded_batch(grid=2, variables=[]),
            pre_processors=pre_processors,
            post_processors=post_processors,
            spatial_pre_processors=spatial_processors,
        )

    # The pre-processors normalize the inputs, then the target forcings.
    assert call_order == ["spatial", "pre", "pre"], f"Expected spatial before pre, got order: {call_order}"


def test_predict_step_replaces_source_grid_shard_sizes(monkeypatch):
    source_grid_shard_sizes = [4, 4]
    target_grid_shard_sizes = [1, 1]

    class RegriddingSpatialProcessor(SpatialPreprocessor):
        def forward(self, x, model_comm_group=None, grid_shard_sizes=None):
            assert model_comm_group is comm_group
            assert grid_shard_sizes == source_grid_shard_sizes
            return x[..., :2, :], target_grid_shard_sizes

    model = _make_minimal_model()
    comm_group = SimpleNamespace(size=lambda: 2)

    def forward(x, **_kwargs):
        assert x["data"].shard_sizes == target_grid_shard_sizes
        return Batch({"data": x["data"]})

    monkeypatch.setattr(model, "forward", forward)
    monkeypatch.setattr(gridded_module, "get_shard_sizes", lambda *_args, **_kwargs: source_grid_shard_sizes)
    monkeypatch.setattr(gridded_module, "shard_tensor", lambda tensor, *_args, **_kwargs: tensor)
    monkeypatch.setattr(spatial_module, "shard_tensor", lambda tensor, *_args, **_kwargs: tensor)

    out = model.predict_step(
        _gridded_batch(grid=8, variables=["var"]),
        target_template=_target_template(grid=2),
        target_forcing=Batch({}),
        pre_processors={"data": _identity_pre_processor()},
        post_processors={"data": _identity_pre_processor()},
        model_comm_group=comm_group,
        gather_out=False,
        spatial_pre_processors=nn.ModuleDict({"data": RegriddingSpatialProcessor()}),
    )

    assert out["data"].values.shape[-2] == 2
    assert out["data"].shard_sizes == target_grid_shard_sizes


def test_predict_step_skips_input_only_datasets(monkeypatch):
    """Datasets without a decoder (input-only) have no output and must not be post-processed."""
    model = _make_minimal_model()

    # `forcing` feeds an encoder but has no decoder, so forward only returns `data`
    monkeypatch.setattr(
        model, "forward", lambda x, **kw: Batch({"data": x["data"].clone(values=x["data"].values + 1.0)})
    )

    class _NotCalled:
        def __call__(self, x, in_place=False):
            msg = "input-only datasets must not be post-processed"
            raise AssertionError(msg)

    layout = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
    batch = build_batch(
        values={"data": torch.zeros(1, 1, 1, 4, 1), "forcing": torch.zeros(1, 1, 1, 4, 2)},
        coordinates={"data": torch.zeros(4, 2), "forcing": torch.zeros(4, 2)},
        layouts={"data": layout, "forcing": layout},
        variables={"data": ["var"], "forcing": ["f1", "f2"]},
    )

    out = model.predict_step(
        batch,
        target_template=_target_template(grid=4),
        target_forcing=Batch({}),
        pre_processors={"data": _identity_pre_processor(), "forcing": _identity_pre_processor()},
        post_processors={"data": _identity_pre_processor(), "forcing": _NotCalled()},
    )

    assert set(out.dataset_names) == {"data"}
    assert torch.equal(out["data"].values, torch.ones(1, 1, 1, 4, 1))


# ---------------------------------------------------------------------------
# residual defaults
# ---------------------------------------------------------------------------


def _make_input_only_model(residual_datasets: dict) -> DummyGraphModel:
    """Return a DummyGraphModel where `forcing` is encoded but has no decoder."""
    model_config = OmegaConf.create(
        {
            "node_trainable_parameters": {"data": 0, "forcing": 0, "hidden": 0},
            "model": {"hidden_nodes_name": "hidden", "latent_skip": False},
            "encoders": {
                0: {
                    "source_datasets": ["data"],
                    "dataset_fusing_strategy": "none",
                    "mapper": {},
                },
                1: {
                    "source_datasets": ["forcing"],
                    "dataset_fusing_strategy": "none",
                    "mapper": {},
                },
            },
            "decoders": {
                0: {
                    "target_datasets": ["data"],
                    "target_node_features": ["coordinates"],
                    "mapper": {},
                },
            },
            "residual": {"datasets": residual_datasets},
            "bounding": {"datasets": {"data": [], "forcing": []}},
        }
    )
    graph = _make_graph()
    graph["forcing"].x = torch.zeros(3, 2)
    graph["forcing"].num_nodes = 3
    data_indices = _make_data_indices()
    return DummyGraphModel(
        model_config=model_config,
        data_indices={"data": data_indices["data"], "forcing": data_indices["data"]},
        statistics={"data": None, "forcing": None},
        n_step_input={"data": 1, "forcing": 1},
        n_step_output={"data": 1, "forcing": 1},
        static_graph_data=graph,
        dynamic_graph_config={"nodes": {}, "edges": {}},
    )


def test_input_only_dataset_defaults_to_no_skip_connection() -> None:
    model = _make_input_only_model({"data": {"_target_": "anemoi.models.layers.residual.SkipConnection"}})

    assert isinstance(model.residual["data"], SkipConnection)
    assert isinstance(model.residual["forcing"], NoSkipConnection)


def test_input_only_dataset_keeps_configured_residual() -> None:
    model = _make_input_only_model(
        {
            "data": {"_target_": "anemoi.models.layers.residual.SkipConnection"},
            "forcing": {"_target_": "anemoi.models.layers.residual.SkipConnection"},
        }
    )

    assert isinstance(model.residual["forcing"], SkipConnection)
