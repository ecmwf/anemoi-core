# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Check how staged decoders and decoder noise are set up.

``tests/distributed/test_model_sharding_gradients.py`` uses the same model setups to compare outputs and gradients
with the work split across ranks and on a single device.
"""

from functools import partial

import pytest
import torch
from hydra.errors import InstantiationException
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch_geometric.data import HeteroData

from anemoi.models.layers.graph_provider import DynamicGraphProvider
from anemoi.models.layers.graph_provider import NoOpGraphProvider
from anemoi.models.layers.graph_provider import StaticGraphProvider
from anemoi.models.layers.mapper import GNNBackwardMapper
from anemoi.models.layers.mapper import GraphTransformerBackwardMapper
from anemoi.models.layers.mapper import PointWiseBackwardMapper
from anemoi.models.layers.mapper import StagedBackwardMapper
from anemoi.models.layers.normalization import ConditionalLayerNorm
from anemoi.models.layers.processor import GNNProcessor
from anemoi.models.layers.processor import GraphTransformerProcessor
from anemoi.models.layers.processor import PointWiseMLPProcessor
from anemoi.models.layers.processor import TransformerProcessor
from anemoi.models.layers.stage_layout import StageLayout
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.models.ens_encoder_processor_decoder import AnemoiEnsModelEncProcDec
from anemoi.models.models.staged_decoder import StagedDecoderEdges
from anemoi.models.utils.config import COORDS_DIM
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

from ..distributed.test_model_sharding_gradients import DTYPE
from ..distributed.test_model_sharding_gradients import NUM_GRID_POINTS
from ..distributed.test_model_sharding_gradients import _data_indices
from ..distributed.test_model_sharding_gradients import _flat_output
from ..distributed.test_model_sharding_gradients import _forward
from ..distributed.test_model_sharding_gradients import _graph_config
from ..distributed.test_model_sharding_gradients import _model_config
from ..distributed.test_model_sharding_gradients import _points_on_sphere
from ..distributed.test_model_sharding_gradients import _statistics
from ..distributed.test_model_sharding_gradients import _synthetic_batches

NARROW_CHANNELS = 8  # Channels of the narrow stages shared with the sharding tests.
LATENT_CHANNELS = 16


@pytest.fixture(autouse=True)
def _graphs_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build the graphs on the CPU, where the model's parameters start; the setting is undone after each test."""
    monkeypatch.setenv("ANEMOI_GRAPHS_FORCE_CPU", "1")


def _build(
    config: DictConfig,
    graph_layout: str | None,
    model_class: type = AnemoiModelEncProcDec,
    extra_edges: tuple[tuple[str, str], ...] = (),
    drop_edges: tuple[tuple[str, str], ...] = (),
) -> AnemoiModelEncProcDec:
    """Build a model on the sharding tests' graph; ``graph_layout`` picks the decoder edges added to it.

    The model is cast to the sharding tests' float64 and carries the grid coordinates their synthetic batches use.
    """
    latitudes, longitudes = _points_on_sphere(NUM_GRID_POINTS, torch.Generator().manual_seed(0))
    graph_config = _graph_config(latitudes, longitudes, max_obs_neighbours=4096, big_decoder=graph_layout)
    knn = {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 3}
    for source, target in extra_edges:
        graph_config.edges.append(
            {
                "source_name": source,
                "target_name": target,
                "edge_builders": [knn],
                "attributes": graph_config.edges[0].attributes,
            }
        )
    graph_config.edges = [
        edge for edge in graph_config.edges if (edge.source_name, edge.target_name) not in set(drop_edges)
    ]
    static_graph_data, dynamic_graph_config = build_graph(
        DotDict(graph_config),
        is_dataset_static={"grid": True, "obs": False},
        hidden_nodes_name="hidden",
    )
    model = model_class(
        model_config=config,
        static_graph_data=static_graph_data,
        dynamic_graph_config=dynamic_graph_config,
        data_indices=_data_indices(),
        statistics=_statistics(),
        n_step_input={"grid": 2, "obs": 2},
        n_step_output={"grid": 1, "obs": 1},
    )
    model.test_grid_coordinates = static_graph_data["grid"].x
    return model.to(DTYPE)


def _run(model: AnemoiModelEncProcDec) -> dict[str, torch.Tensor]:
    """Forward and backward on one synthetic sample; returns the outputs and checks every parameter got a gradient."""
    outputs = _forward(model, _synthetic_batches(model), transport=False, group=None)
    flat = {name: _flat_output(source) for name, source in outputs.items()}
    sum(out.sum() for out in flat.values()).backward()
    without_gradient = sorted(name for name, parameter in model.named_parameters() if parameter.grad is None)
    assert not without_gradient, f"Parameters without a gradient: {without_gradient}"
    for name, out in flat.items():
        assert torch.isfinite(out).all(), name
    return flat


def _config(layout: str | None, model_class: type = AnemoiModelEncProcDec) -> DictConfig:
    return _model_config(model_class, obs_predicted=True, big_decoder=layout)


def _stages(config: DictConfig, decoder_name: str):
    return config.decoders[decoder_name].mapper.stages


def test_plain_decoder_has_no_stages() -> None:
    model = _build(_config(None), None)

    assert not model.decoder_stage_graph_provider
    assert not model.decoder_node_sets
    for decoder_name in ("grid", "obs"):
        assert isinstance(model.decoder[decoder_name], GraphTransformerBackwardMapper)
        assert model.decoder[decoder_name].node_data_extractor[-1].out_features == model.output_dim[decoder_name]


def test_final_processor_narrows_the_mapper_and_adds_a_head() -> None:
    model = _build(_config("processors"), "processors")

    grid, obs = model.decoder["grid"], model.decoder["obs"]
    assert isinstance(grid, StagedBackwardMapper) and isinstance(obs, StagedBackwardMapper)
    assert [type(stage) for stage in grid.stages] == [
        GraphTransformerProcessor,
        GraphTransformerBackwardMapper,
        GraphTransformerProcessor,
    ]
    assert [type(stage) for stage in obs.stages] == [GraphTransformerBackwardMapper, PointWiseMLPProcessor]
    assert set(model.decoder_stage_graph_provider["grid"]) == {"0", "2"}
    assert set(model.decoder_stage_graph_provider["grid"]["0"]) == {"hidden"}
    assert set(model.decoder_stage_graph_provider["grid"]["2"]) == {"grid"}
    for decoder_name, mapper_index in (("grid", 1), ("obs", 0)):
        decoder = model.decoder[decoder_name]
        assert decoder.stages[mapper_index].node_data_extractor[-1].out_features == NARROW_CHANNELS
        assert isinstance(decoder.head[0], torch.nn.LayerNorm)
        assert (decoder.head[1].in_features, decoder.head[1].out_features) == (
            NARROW_CHANNELS,
            model.output_dim[decoder_name],
        )


def test_zero_initialised_extractor_zeroes_the_head_and_keeps_the_projection() -> None:
    config = _config("processors")
    _stages(config, "grid")[1].mapper.initialise_data_extractor_zero = True
    model = _build(config, "processors")

    head = model.decoder["grid"].head[1]
    assert not head.weight.any() and not head.bias.any()
    assert model.decoder["grid"].stages[1].node_data_extractor[-1].weight.any()


def test_decoder_through_a_mesh_without_data() -> None:
    model = _build(_config("mesh"), "mesh")

    assert model.decoder_node_sets == {"grid": ["mesh"], "obs": ["mesh"]}
    assert model.graph_geometry.coordinates("mesh").shape == (model.graph_geometry.num_nodes["mesh"], 2)
    grid, obs = model.decoder["grid"], model.decoder["obs"]
    assert grid.head is None and obs.head is None
    assert [type(stage) for stage in grid.stages] == [
        GraphTransformerProcessor,
        GraphTransformerBackwardMapper,
        GraphTransformerProcessor,
        GraphTransformerBackwardMapper,
        PointWiseBackwardMapper,
    ]
    # The mapper onto the mesh takes the mesh's coordinates and learned node parameters as destination features.
    mesh_channels = COORDS_DIM + model.node_attributes.num_trainable_parameters["mesh"]
    assert grid.stages[1].in_channels_dst == obs.stages[0].in_channels_dst == mesh_channels
    # Widths: the processor's after the mapper onto the mesh, the mapper's own before the point-wise mapper,
    # and the mapper's own between the two mappers of the observation decoder.
    assert grid.stages[1].node_data_extractor[-1].out_features == NARROW_CHANNELS
    assert grid.stages[3].node_data_extractor[-1].out_features == NARROW_CHANNELS
    assert grid.stages[4].node_data_extractor[-1].out_features == model.output_dim["grid"]
    assert obs.stages[0].node_data_extractor[-1].out_features == LATENT_CHANNELS
    assert obs.stages[1].node_data_extractor[-1].out_features == model.output_dim["obs"]

    # The mappers onto the target nodes start from the mesh; the observation edges are built for each batch.
    assert isinstance(model.decoder_graph_provider["grid"], StaticGraphProvider)
    assert isinstance(model.decoder_graph_provider["obs"], DynamicGraphProvider)
    assert set(model.decoder_stage_graph_provider["grid"]) == {"0", "1", "2", "4"}
    assert set(model.decoder_stage_graph_provider["grid"]["1"]) == {"hidden_to_mesh"}
    assert set(model.decoder_stage_graph_provider["obs"]) == {"0"}


def test_zero_initialisation_applies_to_the_last_mapper() -> None:
    config = _config("mesh")
    _stages(config, "obs")[1].mapper.initialise_data_extractor_zero = True
    model = _build(config, "mesh")

    first, last = model.decoder["obs"].stages
    assert first.node_data_extractor[-1].weight.any()
    assert not last.node_data_extractor[-1].weight.any()


def test_zero_initialisation_is_refused_on_other_mappers() -> None:
    config = _config("mesh")
    _stages(config, "obs")[0].mapper.initialise_data_extractor_zero = True
    with pytest.raises(ValueError, match="only the last mapper may set"):
        _build(config, "mesh")


def test_mesh_must_be_in_the_graph() -> None:
    with pytest.raises(ValueError, match="not static node sets of the graph"):
        _build(_config("mesh"), "processors")


def test_graph_processor_without_edges_is_rejected() -> None:
    with pytest.raises(ValueError, match="needs edges from 'grid' to 'grid'"):
        _build(_config("processors"), None)


def test_graph_transformer_processor_on_observations_is_rejected() -> None:
    config = _config("processors")
    grid_processor = OmegaConf.to_container(_stages(config, "grid")[2].processor)
    _stages(config, "obs")[1].processor = grid_processor
    with pytest.raises(NotImplementedError, match="needs one fixed edge set"):
        _build(config, "processors", extra_edges=(("obs", "obs"),))


def test_point_wise_mapper_must_stay_on_its_nodes() -> None:
    config = _config("mesh")
    point_wise = OmegaConf.to_container(_stages(config, "grid")[4].mapper)
    _stages(config, "obs")[0].mapper = {**point_wise, "num_channels": LATENT_CHANNELS}
    with pytest.raises(ValueError, match="keeps the nodes it is given"):
        _build(config, "mesh")


def test_stage_without_edges_ignores_edges_in_the_graph() -> None:
    # The graph has hidden -> hidden edges for the main processor; a point-wise stage on the hidden mesh reads none.
    config = _config("processors")
    _stages(config, "grid")[0].processor = {
        "_target_": "anemoi.models.layers.processor.PointWiseMLPProcessor",
        "num_channels": LATENT_CHANNELS,
        "num_layers": 1,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {"LayerNorm": {"_target_": "torch.nn.LayerNorm"}, "Linear": {"_target_": "torch.nn.Linear"}},
    }
    model = _build(config, "processors")

    (provider,) = model.decoder_stage_graph_provider["grid"]["0"].values()
    assert isinstance(provider, NoOpGraphProvider)
    assert isinstance(model.decoder["grid"].stages[0], PointWiseMLPProcessor)


def test_processor_must_match_the_width_it_receives() -> None:
    config = _config("processors")
    hidden_processor = _stages(config, "grid")[0].processor
    hidden_processor.num_channels = NARROW_CHANNELS
    hidden_processor.layer_kernels.LayerNorm.normalized_shape = NARROW_CHANNELS
    # Hydra wraps the decoder's channel count error in InstantiationException.
    with pytest.raises(InstantiationException, match="channels, but the features it receives have"):
        _build(config, "processors")


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        (["mesh"], "needs a mapper with nodes: target"),
        (["target", "mesh"], "once on the target nodes"),
    ],
)
def test_stage_order_is_checked(nodes: list[str], message: str) -> None:
    config = _config("mesh")
    mapper = OmegaConf.to_container(_stages(config, "obs")[0].mapper)
    config.decoders.obs.mapper.stages = [{"mapper": mapper, "nodes": name} for name in nodes]
    with pytest.raises(ValueError, match=message):
        _build(config, "mesh")


@pytest.mark.parametrize("layout", ["processors", "mesh"])
def test_ensemble_decoder_noise_conditions_every_stage(layout: str) -> None:
    model = _build(_config(layout, AnemoiEnsModelEncProcDec), layout, AnemoiEnsModelEncProcDec)

    assert model.decoder_noise_injector is not None
    for stage in model.decoder["grid"].stages:
        if isinstance(stage, PointWiseBackwardMapper):  # changes the width only, without layer norms to condition
            continue
        assert any(isinstance(module, ConditionalLayerNorm) for module in stage.modules())


def test_decoder_noise_is_drawn_per_row() -> None:
    model = _build(_config("processors", AnemoiEnsModelEncProcDec), "processors", AnemoiEnsModelEncProcDec)
    injector = model.decoder_noise_injector
    injector.noise_std = 1

    torch.manual_seed(0)
    noise = injector.noise_for_rows(5, None, device=torch.device("cpu"), noise_dtype=DTYPE)
    assert noise.shape == (5, injector.noise_channels)
    assert not torch.allclose(noise[0], noise[1])


def test_ensemble_decoder_noise_needs_matching_noise_channels() -> None:
    config = _config("processors", AnemoiEnsModelEncProcDec)
    config.decoder_noise_injector.noise_channels_dim = 2
    with pytest.raises(ValueError, match="same number of channels"):
        _build(config, "processors", AnemoiEnsModelEncProcDec)


# ---- Layout parsing on its own ----


def _layout(*nodes: str | None) -> StageLayout:
    """A layout whose stages are processors (``None``) and mappers onto the given node sets."""
    return StageLayout.from_config(
        [{"processor": {"num_channels": 4}} if name is None else {"mapper": {}, "nodes": name} for name in nodes]
    )


def test_layout_follows_the_stages_from_the_hidden_mesh() -> None:
    layout = _layout(None, "mesh", None, "target", "target")

    assert layout.kinds == ("processor", "mapper", "processor", "mapper", "mapper")
    assert layout.target_stage == 3
    assert layout.node_sets == ["mesh"]
    assert layout.ends_with_mapper
    route = layout.route("hidden", "era5")
    assert [(stage.src, stage.dst) for stage in route] == [
        ("hidden", "hidden"),
        ("hidden", "mesh"),
        ("mesh", "mesh"),
        ("mesh", "era5"),
        ("era5", "era5"),
    ]
    assert [stage.maps_onto_target for stage in route] == [False, False, False, True, False]
    assert [stage.edges_key for stage in route] == ["hidden", "hidden_to_mesh", "mesh", "mesh_to_era5", "era5"]


def test_layout_can_return_to_the_hidden_mesh() -> None:
    layout = _layout("mesh", "hidden", "target")

    assert layout.node_sets == ["mesh", "hidden"]
    assert [stage.dst for stage in layout.route("hidden", "era5")] == ["mesh", "hidden", "era5"]


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        ([], "at least one stage"),
        ([{"processor": {}, "mapper": {}}], "exactly one of"),
        ([{"mapper": {}}], "needs 'nodes'"),
        ([{"processor": {}, "nodes": "target"}], "takes no 'nodes'"),
        ([{"mapper": {}, "nodes": "mesh"}], "needs a mapper with nodes: target"),
        ([{"mapper": {}, "nodes": "target"}, {"mapper": {}, "nodes": "mesh"}], "once on the target nodes"),
        (
            [{"mapper": {"initialise_data_extractor_zero": True}, "nodes": "mesh"}, {"mapper": {}, "nodes": "target"}],
            "only the last mapper may set",
        ),
    ],
)
def test_layout_refuses_bad_stages(stages: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StageLayout.from_config(stages)


def test_layout_refuses_the_decoders_own_dataset_as_a_node_set() -> None:
    with pytest.raises(ValueError, match="use nodes: target"):
        _layout("era5", "target").check_node_sets(["era5", "cerra"])


# ---- Checks against the graph and the layers ----


def test_own_target_dataset_as_a_node_set_is_refused() -> None:
    config = _config("mesh")
    _stages(config, "grid")[1].nodes = "grid"
    with pytest.raises(ValueError, match="use nodes: target"):
        _build(config, "mesh")


def test_move_onto_the_target_needs_its_edges() -> None:
    with pytest.raises(ValueError, match="needs edges from 'mesh' to 'grid'"):
        _build(_config("mesh"), "mesh", drop_edges=(("mesh", "grid"),))


def test_point_wise_move_onto_the_target_needs_the_same_nodes() -> None:
    config = _config("mesh")
    point_wise = OmegaConf.to_container(_stages(config, "grid")[4].mapper)
    _stages(config, "grid")[3].mapper = point_wise
    with pytest.raises(ValueError, match="keeps the nodes it is given, but maps from 'mesh'"):
        _build(config, "mesh")


# ---- Forward and backward through other layers and node sets ----


def _gnn_layer(target: str, channels: int, **extra) -> dict:
    return {
        "_target_": target,
        "num_channels": channels,
        "trainable_size": 1,
        "sub_graph_edge_attributes": ["edge_length", "edge_dirs"],
        "num_chunks": 1,
        "mlp_extra_layers": 0,
        "mlp_hidden_ratio": 1.0,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {
            "LayerNorm": {"_target_": "torch.nn.LayerNorm", "normalized_shape": channels},
            "Linear": {"_target_": "torch.nn.Linear"},
            "Activation": {"_target_": "torch.nn.GELU"},
        },
        **extra,
    }


def _gnn_mapper(channels: int) -> dict:
    return _gnn_layer("anemoi.models.layers.mapper.GNNBackwardMapper", channels)


def test_stage_missing_edges_for_one_dataset_names_them() -> None:
    """A GNN processor after the target mapper of a decoder for two grids, with edges on grid ``a`` only."""
    layout = StageLayout.from_config(
        [
            {"mapper": _gnn_mapper(NARROW_CHANNELS), "nodes": "target"},
            {"processor": _gnn_layer("anemoi.models.layers.processor.GNNProcessor", NARROW_CHANNELS)},
        ]
    )
    graph = HeteroData()
    for name, num_nodes in (("hidden", 4), ("a", 5), ("b", 6)):
        graph[name].x = torch.zeros(num_nodes, 2)
    graph["a", "to", "a"].edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    graph["a", "to", "a"].edge_length = torch.ones(3, 1)
    graph["a", "to", "a"].edge_dirs = torch.ones(3, 2)
    routes = {name: layout.route("hidden", name) for name in ("a", "b")}
    edges = StagedDecoderEdges(layout, routes, graph, DotDict({}))

    assert isinstance(edges["1"]["b"], NoOpGraphProvider)
    assert edges.edge_dims() == [0, edges["1"]["a"].edge_dim]


def test_gnn_processor_on_the_target_runs_on_a_single_device() -> None:
    config = _config("processors")
    _stages(config, "grid")[2].processor = _gnn_layer(
        "anemoi.models.layers.processor.GNNProcessor", NARROW_CHANNELS, num_layers=1
    )
    model = _build(config, "processors")

    assert isinstance(model.decoder["grid"].stages[2], GNNProcessor)
    outputs = _run(model)
    assert outputs["grid"].shape[0] == NUM_GRID_POINTS


def test_gnn_mapper_and_transformer_processor_stages() -> None:
    config = _config("mesh")
    _stages(config, "grid")[0].processor = {
        "_target_": "anemoi.models.layers.processor.TransformerProcessor",
        "num_channels": LATENT_CHANNELS,
        "num_layers": 1,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "window_size": None,
        "dropout_p": 0.0,
        "attention_implementation": "scaled_dot_product_attention",
        "qk_norm": False,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {
            "LayerNorm": {"_target_": "torch.nn.LayerNorm", "normalized_shape": LATENT_CHANNELS},
            "Linear": {"_target_": "torch.nn.Linear"},
            "Activation": {"_target_": "torch.nn.GELU"},
        },
    }
    _stages(config, "obs")[0].mapper = _gnn_mapper(LATENT_CHANNELS)
    model = _build(config, "mesh")

    assert isinstance(model.decoder["grid"].stages[0], TransformerProcessor)
    assert isinstance(model.decoder["obs"].stages[0], GNNBackwardMapper)
    assert isinstance(next(iter(model.decoder_stage_graph_provider["grid"]["0"].values())), NoOpGraphProvider)
    _run(model)


@pytest.mark.parametrize("mapper_kind", ["gnn", "transformer", "point_wise"])
def test_mapper_projects_wider_features_onto_its_own_width(mapper_kind: str) -> None:
    # The grid decoder's processor on the hidden mesh hands 16 channels to a mapper working at 8.
    config = _config("processors")
    if mapper_kind == "gnn":
        _stages(config, "grid")[1].mapper = _gnn_mapper(NARROW_CHANNELS)
    elif mapper_kind == "transformer":
        _stages(config, "grid")[1].mapper = _transformer_mapper(NARROW_CHANNELS)
    else:
        # A point-wise mapper stays on its nodes: change the width on the hidden mesh before mapping onto the target.
        point_wise = {
            "_target_": "anemoi.models.layers.mapper.PointWiseBackwardMapper",
            "num_channels": NARROW_CHANNELS,
            "cpu_offload": False,
            "gradient_checkpointing": False,
            "layer_kernels": {
                "LayerNorm": {"_target_": "torch.nn.LayerNorm"},
                "Linear": {"_target_": "torch.nn.Linear"},
            },
        }
        grid_mapper = OmegaConf.to_container(_stages(config, "grid")[1].mapper)
        config.decoders.grid.mapper.stages = [
            OmegaConf.to_container(_stages(config, "grid")[0]),
            {"mapper": point_wise, "nodes": "hidden"},
            {
                "mapper": {
                    **grid_mapper,
                    "num_channels": NARROW_CHANNELS,
                    "layer_kernels": _narrow_kernels(grid_mapper),
                },
                "nodes": "target",
            },
        ]
    model = _build(config, "processors")

    narrow = model.decoder["grid"].stages[1]
    assert (narrow.emb_nodes_src.in_features, narrow.emb_nodes_src.out_features) == (LATENT_CHANNELS, NARROW_CHANNELS)
    _run(model)


def _narrow_kernels(layer: dict) -> dict:
    kernels = dict(layer["layer_kernels"])
    kernels["LayerNorm"] = {**kernels["LayerNorm"], "normalized_shape": NARROW_CHANNELS}
    return kernels


def _transformer_mapper(channels: int) -> dict:
    return {
        "_target_": "anemoi.models.layers.mapper.TransformerBackwardMapper",
        "num_channels": channels,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "window_size": None,
        "dropout_p": 0.0,
        "attention_implementation": "scaled_dot_product_attention",
        "qk_norm": False,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {
            "LayerNorm": {"_target_": "torch.nn.LayerNorm", "normalized_shape": channels},
            "Linear": {"_target_": "torch.nn.Linear"},
            "Activation": {"_target_": "torch.nn.GELU"},
        },
    }


def test_mesh_without_learned_node_parameters() -> None:
    config = _config("mesh")
    config.node_trainable_parameters.mesh = 0
    model = _build(config, "mesh")

    assert model.decoder["grid"].stages[1].in_channels_dst == COORDS_DIM
    _run(model)


def test_route_back_to_the_hidden_mesh() -> None:
    config = _config("mesh")
    to_mesh, to_target = (OmegaConf.to_container(stage.mapper) for stage in _stages(config, "obs"))
    config.decoders.obs.mapper.stages = [
        {"mapper": to_mesh, "nodes": "mesh"},
        {"mapper": {**to_mesh, "trainable_size": 1}, "nodes": "hidden"},
        {"mapper": to_target, "nodes": "target"},
    ]
    model = _build(config, "mesh", extra_edges=(("mesh", "hidden"),))

    assert model.decoder_node_sets["obs"] == ["mesh", "hidden"]
    assert model.decoder_source_nodes("obs") == "hidden"
    _run(model)


def test_another_datasets_grid_as_a_node_set() -> None:
    config = _config("mesh")
    to_mesh, to_target = (OmegaConf.to_container(stage.mapper) for stage in _stages(config, "obs"))
    config.decoders.obs.mapper.stages = [
        {"mapper": {**to_mesh, "trainable_size": 0}, "nodes": "grid"},
        {"mapper": to_target, "nodes": "target"},
    ]
    model = _build(config, "mesh", extra_edges=(("grid", "obs"),))

    assert model.decoder_node_sets["obs"] == ["grid"]
    assert model.decoder_source_nodes("obs") == "grid"
    grid_channels = COORDS_DIM + model.node_attributes.num_trainable_parameters["grid"]
    assert model.decoder["obs"].stages[0].in_channels_dst == grid_channels
    _run(model)


# ---- Models pickled before staged decoders and decoder noise ----


def test_model_pickled_before_staged_decoders_still_runs() -> None:
    model = _build(_config(None), None)
    state = dict(model.__dict__)
    state["_modules"] = {
        name: module for name, module in state["_modules"].items() if name != "decoder_stage_graph_provider"
    }
    del state["decoder_node_sets"]

    restored = AnemoiModelEncProcDec.__new__(AnemoiModelEncProcDec)
    restored.__setstate__(state)

    assert restored.decoder_node_sets == {}
    assert len(restored.decoder_stage_graph_provider) == 0
    _run(restored)


def test_ensemble_pickled_before_decoder_noise_still_runs() -> None:
    model = _build(_config(None, AnemoiEnsModelEncProcDec), None, AnemoiEnsModelEncProcDec)
    state = dict(model.__dict__)
    del state["decoder_noise_injector"]

    restored = AnemoiEnsModelEncProcDec.__new__(AnemoiEnsModelEncProcDec)
    restored.__setstate__(state)

    assert restored.decoder_noise_injector is None
    restored.noise_injector.forward = partial(restored.noise_injector.forward, noise_dtype=DTYPE)
    _run(restored)


# ---- Layers that cannot run on observation nodes ----


def _transformer_processor(channels: int) -> dict:
    return {
        "_target_": "anemoi.models.layers.processor.TransformerProcessor",
        "num_channels": channels,
        "num_layers": 1,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "window_size": None,
        "dropout_p": 0.0,
        "attention_implementation": "scaled_dot_product_attention",
        "qk_norm": False,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {
            "LayerNorm": {"_target_": "torch.nn.LayerNorm", "normalized_shape": channels},
            "Linear": {"_target_": "torch.nn.Linear"},
            "Activation": {"_target_": "torch.nn.GELU"},
        },
    }


@pytest.mark.parametrize("position_setting", [{"attention_implementation": "neighbourhood"}, {"rotary_embeddings": {}}])
def test_stage_using_node_positions_is_refused(position_setting: dict) -> None:
    config = _config("processors")
    _stages(config, "obs")[1].processor = {**_transformer_processor(NARROW_CHANNELS), **position_setting}
    with pytest.raises(ValueError, match="Stage 1 of the decoder 'obs' uses node positions"):
        _build(config, "processors")


def test_transformer_processor_on_observations_is_refused() -> None:
    config = _config("processors")
    _stages(config, "obs")[1].processor = _transformer_processor(NARROW_CHANNELS)
    with pytest.raises(ValueError, match="attention needs the same number of rows in every sample, but runs on 'obs'"):
        _build(config, "processors")


def test_transformer_mapper_onto_observations_is_refused() -> None:
    config = _config("mesh")
    _stages(config, "obs")[1].mapper = _transformer_mapper(LATENT_CHANNELS)
    with pytest.raises(ValueError, match="attention needs the same number of rows in every sample, but runs on 'obs'"):
        _build(config, "mesh")
