# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The nested ensemble model leaves the global path of its parent untouched and feeds a fine regional stream.

A small global model (``data`` on ``hidden``) with a regional dataset (``lam``) on a regional fine mesh
(``hidden_fine``), on CPU.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf
from pydantic import TypeAdapter
from pydantic import ValidationError

from anemoi.models.data import Batch
from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models import AnemoiEnsModelEncProcDec
from anemoi.models.models import AnemoiEnsModelEncProcDecNested
from anemoi.models.schemas.models import ModelSchema
from anemoi.models.schemas.models import NestedEnsModelSchema
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

VARIABLES = {"data": ["a", "b"], "lam": ["c", "d", "e"]}
LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
ENSEMBLE_SIZE = 2
FINE_MODULES = {
    "fine_encoder",
    "fine_encoder_graph_provider",
    "coarse_to_fine",
    "coarse_to_fine_graph_provider",
    "fine_processor",
    "fine_processor_graph_provider",
    "fine_noise_projection",
    "fine_noise_projector",
    "fine_decoder",
    "fine_decoder_graph_provider",
}


def _graph():
    generator = torch.Generator().manual_seed(0)
    num_global = 80
    global_lat = torch.rad2deg(torch.asin(2 * torch.rand(num_global, generator=generator) - 1)).tolist()
    global_lon = (360 * torch.rand(num_global, generator=generator) - 180).tolist()
    lam_lat, lam_lon = np.meshgrid(np.arange(40.0, 51.0), np.arange(0.0, 16.0), indexing="ij")
    attributes = {
        "edge_length": {"_target_": "anemoi.graphs.edges.attributes.EdgeLength", "norm": "unit-max"},
        "edge_dirs": {"_target_": "anemoi.graphs.edges.attributes.EdgeDirection", "norm": "unit-std"},
    }

    def edges(source, target, *builders):
        return {"source_name": source, "target_name": target, "edge_builders": list(builders), "attributes": attributes}

    def knn(k):
        return {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": k}

    cutoff = {"_target_": "anemoi.graphs.edges.CutOffEdges", "cutoff_factor": 0.6, "max_num_neighbours": 64}
    config = {
        "nodes": {
            "data": {
                "node_builder": {
                    "_target_": "anemoi.graphs.nodes.LatLonNodes",
                    "latitudes": global_lat,
                    "longitudes": global_lon,
                }
            },
            "hidden": {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 1}},
            "lam": {
                "node_builder": {
                    "_target_": "anemoi.graphs.nodes.LatLonNodes",
                    "latitudes": lam_lat.ravel().tolist(),
                    "longitudes": lam_lon.ravel().tolist(),
                }
            },
            "hidden_fine": {
                "node_builder": {
                    "_target_": "anemoi.graphs.nodes.LimitedAreaTriNodes",
                    "resolution": [4, 5],
                    "reference_node_name": "lam",
                    "mask_attr_name": None,
                    "margin_radius_km": 400,
                }
            },
        },
        "edges": [
            edges("data", "hidden", cutoff),
            edges("hidden", "hidden", {"_target_": "anemoi.graphs.edges.MultiScaleEdges", "x_hops": 1}),
            edges("hidden", "data", knn(3)),
            edges(
                "lam",
                "hidden_fine",
                cutoff,
                {"_target_": "anemoi.graphs.edges.ReversedKNNEdges", "num_nearest_neighbours": 1},
            ),
            edges("hidden_fine", "hidden_fine", {"_target_": "anemoi.graphs.edges.MultiScaleEdges", "x_hops": 1}),
            edges("hidden_fine", "lam", knn(3)),
            edges("hidden", "hidden_fine", knn(3)),
        ],
    }
    graph, dynamic_graph_config = build_graph(
        DotDict(OmegaConf.create(config)), is_dataset_static={"data": True, "lam": True}, hidden_nodes_name="hidden"
    )
    return graph, dynamic_graph_config


def _model_config(num_channels: int = 16, fine_channels: int = 8) -> DictConfig:
    layer_kernels = {
        "LayerNorm": {"_target_": "torch.nn.LayerNorm"},
        "Linear": {"_target_": "torch.nn.Linear"},
        "Activation": {"_target_": "torch.nn.GELU"},
    }
    conditional_kernels = {
        **layer_kernels,
        "LayerNorm": {
            "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
            "condition_shape": 4,
            "zero_init": False,  # so that the noise reaches the output from the first step
            "autocast": False,
        },
    }
    block = {
        "sub_graph_edge_attributes": ["edge_length", "edge_dirs"],
        "trainable_size": 0,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "qk_norm": False,
        "cpu_offload": False,
        "layer_kernels": layer_kernels,
        "graph_attention_backend": "pyg",
    }
    encoder = {"_target_": "anemoi.models.layers.mapper.GraphTransformerForwardMapper", **block}
    decoder = {
        "_target_": "anemoi.models.layers.mapper.GraphTransformerBackwardMapper",
        "initialise_data_extractor_zero": False,
        **block,
    }
    processor = {
        "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
        **block,
        "num_layers": 2,
        "layer_kernels": conditional_kernels,
    }
    return OmegaConf.create(
        {
            "model": {
                "_target_": "anemoi.models.models.AnemoiEnsModelEncProcDecNested",
                "hidden_nodes_name": "hidden",
                "latent_skip": True,
            },
            "condition_on_residual": False,
            "node_trainable_parameters": {},
            "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
            "processor": {**processor, "num_channels": num_channels},
            "encoders": {"data": {"source_datasets": ["data"], "mapper": {**encoder, "num_channels": num_channels}}},
            "decoders": {
                "data": {
                    "target_datasets": ["data"],
                    "target_node_features": ["encoded_data"],
                    "mapper": {**decoder, "num_channels": num_channels},
                }
            },
            "residual": {
                "datasets": {
                    name: {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1} for name in VARIABLES
                }
            },
            "bounding": {"datasets": {}},
            "noise_injector": {
                "_target_": "anemoi.models.layers.ensemble.NoiseConditioning",
                "noise_std": 1,
                "noise_channels_dim": 4,
                "noise_mlp_hidden_dim": 8,
                "layer_kernels": {"Activation": {"_target_": "torch.nn.GELU"}},
            },
            "fine_level": {
                "enabled": True,
                "dataset": "lam",
                "hidden_nodes_name": "hidden_fine",
                "num_channels": fine_channels,
                "encoder": {**encoder, "num_channels": fine_channels},
                "coarse_to_fine": {**decoder, "num_channels": fine_channels},
                "processor": {**processor, "num_channels": fine_channels},
                "decoder": {
                    "target_node_features": ["encoded_data"],
                    "mapper": {**decoder, "num_channels": fine_channels},
                },
            },
        }
    )


def _build(model_class: type, graph, dynamic_graph_config, model_config=None) -> AnemoiEnsModelEncProcDec:
    data_indices = {
        name: IndexCollection(
            DictConfig({"forcing": [], "diagnostic": [], "target": []}), {v: i for i, v in enumerate(variables)}
        )
        for name, variables in VARIABLES.items()
    }
    statistics = {
        name: {
            key: np.full(len(variables), value)
            for key, value in (("mean", 0.0), ("stdev", 1.0), ("minimum", -1.0), ("maximum", 1.0))
        }
        for name, variables in VARIABLES.items()
    }
    return model_class(
        model_config=_model_config() if model_config is None else model_config,
        static_graph_data=graph,
        dynamic_graph_config=dynamic_graph_config,
        data_indices=data_indices,
        statistics=statistics,
        n_step_input=dict.fromkeys(VARIABLES, 2),
        n_step_output=dict.fromkeys(VARIABLES, 1),
    )


def _source(name: str, values: torch.Tensor, graph) -> GriddedSource:
    num_variables = len(VARIABLES[name])
    return GriddedSource(
        name=name,
        variables=VARIABLES[name],
        layout=LAYOUT,
        statistics={key: np.zeros(num_variables) for key in ("mean", "stdev", "minimum", "maximum")},
        values=values,
        coordinates=graph[name].x.float(),
    )


def _inputs(graph, seed: int = 1, batch_size: int = 1) -> Batch:
    generator = torch.Generator().manual_seed(seed)
    return Batch(
        {
            name: _source(
                name,
                torch.randn(batch_size, 2, ENSEMBLE_SIZE, graph[name].num_nodes, len(variables), generator=generator),
                graph,
            )
            for name, variables in VARIABLES.items()
        }
    )


def _step(model, x: Batch, fcstep: int) -> Batch:
    """One forecast step, as the ensemble training method calls it."""
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    return model(x, target_forcings=x.select(variables=[]), target_template=template, fcstep=fcstep)


def _advance(x: Batch, y: Batch) -> Batch:
    """The next input: the last input step followed by the prediction, for every predicted dataset."""
    return Batch(
        {
            name: source.clone(values=torch.cat([source.values[:, 1:], y[name].values.detach()], dim=1))
            if name in y
            else source
            for name, source in x.items()
        }
    )


@pytest.fixture(scope="module")
def graph():
    return _graph()


@pytest.fixture(scope="module")
def models(graph):
    torch.manual_seed(0)
    nested = _build(AnemoiEnsModelEncProcDecNested, *graph)
    parent = _build(AnemoiEnsModelEncProcDec, *graph)
    return nested, parent


def test_parameters_and_global_rollout_match_the_parent(graph, models):
    nested, parent = models
    nested_state, parent_state = nested.state_dict(), parent.state_dict()

    # Every parent key is in the nested model, with the same shape; the others belong to the fine level.
    assert all(nested_state[key].shape == value.shape for key, value in parent_state.items())
    extra = set(nested_state) - set(parent_state)
    assert extra and {key.split(".")[0] for key in extra} <= FINE_MODULES
    parent.load_state_dict(nested_state, strict=False)

    x0 = _inputs(graph[0])
    try:
        for mode in ("on", "off", "no_lam"):
            nested.fine_enabled = mode != "off"
            x_nested = x0 if mode != "no_lam" else Batch({"data": x0["data"]})
            x_parent = x0
            torch.manual_seed(7)
            nested_outputs = []
            for fcstep in (0, 1):
                y = _step(nested, x_nested, fcstep)
                assert ("lam" in y) == (mode == "on")
                nested_outputs.append(y["data"].values)
                x_nested = _advance(x_nested, y)
            nested_rng = torch.get_rng_state()

            torch.manual_seed(7)
            for fcstep, nested_output in zip((0, 1), nested_outputs, strict=True):
                y = _step(parent, x_parent, fcstep)
                assert torch.equal(y["data"].values, nested_output), (
                    f"global output differs at step {fcstep}, fine {mode}"
                )
                x_parent = _advance(x_parent, y)
            assert torch.equal(torch.get_rng_state(), nested_rng), f"RNG state differs, fine {mode}"
    finally:
        nested.fine_enabled = True

    # Under CPU autocast (as anemoi-inference runs) the fine noise projection keeps its float32 matrix.
    outputs = []
    for model in (nested, parent):
        torch.manual_seed(7)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs.append(_step(model, x0, fcstep=0))
    assert torch.equal(outputs[0]["data"].values, outputs[1]["data"].values)
    assert torch.isfinite(outputs[0]["lam"].values).all()
    assert nested.fine_noise_projection.projection_matrix.dtype == torch.float32


def test_regional_loss_trains_only_the_fine_level(graph, models):
    nested, parent = models
    parent_parameters = {name for name, _ in parent.named_parameters()}
    nested.zero_grad(set_to_none=True)

    y = _step(nested, _inputs(graph[0]), fcstep=0)
    (y["lam"].values ** 2).mean().backward()

    for name, parameter in nested.named_parameters():
        if name in parent_parameters:
            assert parameter.grad is None or not parameter.grad.any(), f"parent parameter {name} has a gradient"
        else:
            assert parameter.grad is not None and parameter.grad.any(), f"fine parameter {name} has no gradient"
    assert any(name.startswith("coarse_to_fine.") for name, _ in nested.named_parameters())
    nested.zero_grad(set_to_none=True)


def test_fine_level_reads_the_global_latent(graph, models):
    """Changing only the global input changes the fine latent, on the margin nodes too, and the fine output."""
    nested, _ = models
    static_graph = graph[0]
    covered = static_graph["lam", "to", "hidden_fine"].edge_index[1].unique()
    margin = torch.ones(static_graph["hidden_fine"].num_nodes, dtype=torch.bool)
    margin[covered] = False
    assert margin.any(), "the test graph should have fine nodes without encoder edges"

    captured = {}
    hooks = [
        nested.fine_encoder.register_forward_hook(
            lambda m, a, k, out: captured.update(encoded=out[1]), with_kwargs=True
        ),
        nested.coarse_to_fine.register_forward_hook(lambda m, a, k, out: captured.update(update=out), with_kwargs=True),
        nested.fine_processor.register_forward_pre_hook(
            lambda m, a, kwargs: captured.update(fine=kwargs["x"]), with_kwargs=True
        ),
    ]
    x = _inputs(graph[0])
    x_changed = x.replace("data", x["data"].clone(values=x["data"].values + 1.0))
    runs = []
    with torch.no_grad():
        for inputs in (x, x_changed):
            torch.manual_seed(7)
            y = _step(nested, inputs, fcstep=0)
            runs.append({key: value.reshape(ENSEMBLE_SIZE, margin.numel(), -1) for key, value in captured.items()})
            runs[-1]["lam"] = y["lam"].values
    for hook in hooks:
        hook.remove()

    # The coarse-to-fine update is non-zero on every margin node and is all that changes there.
    assert (runs[0]["update"][:, margin].abs().amax(dim=-1) > 0).all()
    assert torch.equal(runs[0]["encoded"], runs[1]["encoded"])
    assert (runs[0]["fine"][:, margin] != runs[1]["fine"][:, margin]).any(dim=-1).all()
    assert not torch.equal(runs[0]["lam"], runs[1]["lam"])

    # Two samples: changing the global input of the second leaves the regional output of the first alone.
    x = _inputs(graph[0], batch_size=2)
    values = x["data"].values.clone()
    values[1] += 1.0
    outputs = []
    with torch.no_grad():
        for inputs in (x, x.replace("data", x["data"].clone(values=values))):
            torch.manual_seed(7)
            outputs.append(_step(nested, inputs, fcstep=0)["lam"].values)
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert not torch.equal(outputs[0][1], outputs[1][1])


def test_fine_stream_ignores_the_forecast_step_at_init(graph, models):
    """The fine weights that read the forecast step start at zero, and still learn from step 1 on."""
    nested, _ = models
    column = nested.input_dim["lam"] - 1  # the forecast step; no residual conditioning here
    weights = (nested.fine_encoder.emb_nodes_src.weight, nested.fine_decoder.emb_nodes_dst.weight)
    assert all(not weight[:, column].any() for weight in weights)
    assert nested.encoder["data"].emb_nodes_src.weight[:, nested.input_dim["data"] - 1].any(), "parent column zeroed"

    x = _inputs(graph[0])
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    forcings = x.select(variables=[])
    torch.manual_seed(7)
    with torch.no_grad():
        latent = nested._process_latent(x, fcstep=0)

    def fine(fcstep: int) -> torch.Tensor:
        return nested._forward_fine(replace(latent, fcstep=fcstep), x, forcings, template["lam"]).values

    # Same global latent, forecast step 0 or 1: the regional output is identical.
    with torch.no_grad():
        assert torch.equal(fine(0), fine(1))
        original = [weight[:, column].clone() for weight in weights]
        try:
            for weight in weights:
                weight[:, column] = 1.0
            assert not torch.equal(fine(0), fine(1)), "the forecast-step column does not reach the output"
        finally:
            for weight, value in zip(weights, original, strict=True):
                weight[:, column] = value

    # No gradient at step 0, so a single-step run keeps them at zero; a gradient at step 1.
    for fcstep in (0, 1):
        nested.zero_grad(set_to_none=True)
        (fine(fcstep) ** 2).mean().backward()
        assert all(weight.grad[:, column].any() == bool(fcstep) for weight in weights), f"fcstep {fcstep}"
    nested.zero_grad(set_to_none=True)


def test_misconfigured_fine_level_is_refused(graph):
    """The schema and the model both refuse a fine level without the nested model, and the reverse."""
    schema = TypeAdapter(ModelSchema)
    config = OmegaConf.to_container(_model_config())
    config["output_mask"] = {"datasets": {}}
    assert isinstance(schema.validate_python(config), NestedEnsModelSchema)
    parent_target = {
        **config,
        "model": {**config["model"], "_target_": "anemoi.models.models.AnemoiEnsModelEncProcDec"},
    }
    no_fine_level = {key: value for key, value in config.items() if key != "fine_level"}
    for invalid in (parent_target, no_fine_level):
        with pytest.raises(ValidationError, match="fine_level must be set exactly"):
            schema.validate_python(invalid)

    with pytest.raises(AssertionError, match="needs a model.fine_level"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, OmegaConf.create(no_fine_level))
    trainables = _model_config()
    trainables.node_trainable_parameters = {"hidden_fine": 2}
    with pytest.raises(AssertionError, match="node_trainable_parameters must be 0"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, trainables)
