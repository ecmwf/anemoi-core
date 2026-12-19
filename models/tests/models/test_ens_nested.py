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
(``hidden_fine``), on CPU, for each source of the coarse-to-fine mapper.
"""

import pickle
from dataclasses import replace

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from pydantic import TypeAdapter, ValidationError

from anemoi.models.data import Batch, TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models import AnemoiEnsModelEncProcDec, AnemoiEnsModelEncProcDecNested
from anemoi.models.schemas.models import ModelSchema, NestedEnsModelSchema
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

VARIABLES = {"data": ["a", "b"], "lam": ["c", "d", "e"]}
LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
ENSEMBLE_SIZE = 2
SOURCES = ("latent", "decoded", "latent_shuffled")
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
    "fine_node_attributes",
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
            edges("data", "hidden_fine", knn(3)),
        ],
    }
    graph, dynamic_graph_config = build_graph(
        DotDict(OmegaConf.create(config)), is_dataset_static={"data": True, "lam": True}, hidden_nodes_name="hidden"
    )
    return graph, dynamic_graph_config


def _model_config(
    num_channels: int = 16, fine_channels: int = 8, source: str = "latent", trainable: int = 0
) -> DictConfig:
    """``trainable`` sets the fine level's trainable edge and node parameter sizes; the parent has none."""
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
    fine = {"num_channels": fine_channels, "trainable_size": trainable}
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
                "node_trainable_parameters": {"lam": trainable, "hidden_fine": 2 * trainable},
                "encoder": {**encoder, **fine},
                "coarse_to_fine": {**decoder, **fine, "source": source},
                "processor": {**processor, **fine},
                "decoder": {"target_node_features": ["encoded_data"], "mapper": {**decoder, **fine}},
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


def _forecast(model, x: Batch, prime: Batch | None = None) -> tuple[list[Batch], torch.Tensor]:
    """A 2-step rollout from seed 7, after one first step on ``prime`` from the same seed; and the RNG state after."""
    outputs = []
    with torch.no_grad():
        if prime is not None:
            torch.manual_seed(7)
            _step(model, prime, fcstep=0)
        torch.manual_seed(7)
        for fcstep in (0, 1):
            outputs.append(_step(model, x, fcstep))
            x = _advance(x, outputs[-1])
    return outputs, torch.get_rng_state()


@pytest.fixture(scope="module")
def graph():
    return _graph()


@pytest.fixture(scope="module", params=[0, 4], ids=["no_trainable", "trainable"])
def models(graph, request):
    """A nested model per source, all with the same weights except the mapper's source side, and the parent.

    With and without trainable node and edge parameters on the fine level.
    """
    nested = {}
    for source in SOURCES:
        torch.manual_seed(0)
        config = _model_config(source=source, trainable=request.param)
        nested[source] = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
        generator = torch.Generator().manual_seed(3)  # non-zero graph parameters; the parent has none
        with torch.no_grad():
            for name, parameter in nested[source].named_parameters():
                if name.endswith(".trainable"):
                    parameter.copy_(torch.randn(parameter.shape, generator=generator))
    torch.manual_seed(0)
    parent = _build(AnemoiEnsModelEncProcDec, *graph)
    return nested, parent


@pytest.mark.parametrize("source", SOURCES)
def test_parameters_and_global_rollout_match_the_parent(graph, models, source):
    nested, parent = models
    nested = nested[source]
    nested_state, parent_state = nested.state_dict(), parent.state_dict()

    # Every parent key is in the nested model, with the same shape; the others belong to the fine level.
    assert all(nested_state[key].shape == value.shape for key, value in parent_state.items())
    extra = set(nested_state) - set(parent_state)
    assert extra and {key.split(".")[0] for key in extra} <= FINE_MODULES
    trainable = {key for key in extra if key.endswith(".trainable")}
    expected = {f"fine_node_attributes.trainable_tensors.{name}.trainable" for name in ("lam", "hidden_fine")} | {
        f"{module}_graph_provider.trainable.trainable"
        for module in ("fine_encoder", "coarse_to_fine", "fine_processor", "fine_decoder")
    }
    assert trainable == (expected if any(nested.fine_node_trainable_parameters.values()) else set())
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


def test_sources_differ_only_in_what_the_mapper_reads(models):
    """C and C-shuffled have the same parameters; B differs in the mapper's source width and its edge count only."""
    nested, _ = models
    shapes = {
        source: {key: value.shape for key, value in model.state_dict().items()} for source, model in nested.items()
    }
    assert shapes["latent_shuffled"] == shapes["latent"]
    assert shapes["decoded"].keys() == shapes["latent"].keys()
    differ = {key for key, shape in shapes["latent"].items() if shapes["decoded"][key] != shape}
    assert differ and all(
        key.startswith(("coarse_to_fine.emb_nodes_src.", "coarse_to_fine_graph_provider.trainable.")) for key in differ
    ), differ


@pytest.mark.parametrize("source", SOURCES)
def test_regional_loss_trains_only_the_fine_level(graph, models, source):
    nested, parent = models
    nested = nested[source]
    parent_parameters = {name for name, _ in parent.named_parameters()}
    if source == "latent_shuffled":  # a latent kept under inference mode, as after a validation step
        with torch.inference_mode():
            _step(nested, _inputs(graph[0], seed=2), fcstep=0)
    nested.zero_grad(set_to_none=True)

    y = _step(nested, _inputs(graph[0]), fcstep=0)
    (y["lam"].values ** 2).mean().backward()

    for name, parameter in nested.named_parameters():
        if name in parent_parameters:
            assert parameter.grad is None, f"parent parameter {name} has a gradient"
        else:
            assert parameter.grad is not None and parameter.grad.any(), f"fine parameter {name} has no gradient"
    assert any(name.startswith("coarse_to_fine.") for name, _ in nested.named_parameters())
    nested.zero_grad(set_to_none=True)


@pytest.mark.parametrize("source", ["latent", "decoded"])
def test_fine_level_reads_the_global_state(graph, models, source):
    """Changing only the global input changes the fine latent, on the margin nodes too, and the fine output."""
    nested, _ = models
    nested = nested[source]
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
        nested.coarse_to_fine.register_forward_hook(
            lambda m, a, k, out: captured.update(update=out, source=a[0][0]), with_kwargs=True
        ),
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
            # B reads the same member's global forecast, as the model returns it (normalised).
            assert source != "decoded" or torch.equal(captured.pop("source"), y["data"].flatten().values)
            captured.pop("source", None)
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


def test_shuffled_source_reads_the_previous_sample(graph, models):
    """C-shuffled reads the global latent of the previous sample's first step, and never changes the global output."""
    nested, _ = models
    latent, shuffled = nested["latent"], nested["latent_shuffled"]
    x, x_other = _inputs(graph[0], seed=1), _inputs(graph[0], seed=2)
    x_changed = x.replace("data", x["data"].clone(values=x["data"].values + 1.0))

    reference, rng = _forecast(latent, x)
    runs = {
        "own": _forecast(shuffled, x, prime=x),
        "other": _forecast(shuffled, x, prime=x_other),
        "other, changed global": _forecast(shuffled, x_changed, prime=x_other),
    }
    for name in ("own", "other"):
        outputs, rng_shuffled = runs[name]
        assert torch.equal(rng_shuffled, rng), name
        assert all(torch.equal(y["data"].values, y_ref["data"].values) for y, y_ref in zip(outputs, reference)), name
    # Primed with the same sample, it reads C's latent at the first step, and the first step's latent at the second.
    assert torch.equal(runs["own"][0][0]["lam"].values, reference[0]["lam"].values)
    assert not torch.equal(runs["own"][0][1]["lam"].values, reference[1]["lam"].values)
    # Primed with another date: another regional forecast, which does not depend on its own global input.
    assert not torch.equal(runs["other"][0][0]["lam"].values, reference[0]["lam"].values)
    for y, y_changed in zip(runs["other"][0], runs["other, changed global"][0]):
        assert torch.equal(y["lam"].values, y_changed["lam"].values)
        assert not torch.equal(y["data"].values, y_changed["data"].values)

    # Two samples: the second reads the first's latent, the first the one kept from the previous call.
    x = _inputs(graph[0], batch_size=2)
    reference = _forecast(shuffled, x, prime=x_other)[0][0]["lam"].values
    for sample in (0, 1):
        values = x["data"].values.clone()
        values[sample] += 1.0
        lam = _forecast(shuffled, x.replace("data", x["data"].clone(values=values)), prime=x_other)[0][0]["lam"].values
        assert torch.equal(lam[0], reference[0]), f"global input of sample {sample} changed the first sample"
        assert torch.equal(lam[1], reference[1]) == (sample == 1), f"global input of sample {sample}"

    # What the mapper reads: the next call reads the last sample's latent; a latent set for a call is read at any step.
    sources = []
    hooks = [
        m.coarse_to_fine.register_forward_pre_hook(lambda m, a, k: sources.append(a[0][0]), with_kwargs=True)
        for m in (latent, shuffled)
    ]
    try:
        _forecast(latent, x)
        latent_rows = sources[0].reshape(2, -1, sources[0].shape[-1])
        sources.clear()
        _forecast(shuffled, _inputs(graph[0], seed=3), prime=x)
        assert torch.equal(sources[1], latent_rows[1]), "the next call does not read the last sample's latent"

        sources.clear()
        reference = _forecast(latent, x_other)[0]
        donors = list(sources)
        setter = shuffled.register_forward_pre_hook(lambda m, a: m.set_shuffled_latent(donors.pop(0)))
        try:
            outputs = _forecast(shuffled, x_other)[0]
        finally:
            setter.remove()
        assert all(torch.equal(y["lam"].values, y_ref["lam"].values) for y, y_ref in zip(outputs, reference))
    finally:
        for hook in hooks:
            hook.remove()

    # The kept latents are not pickled (torch.save of the model); a model pickled before the switch reads the latent.
    restored = pickle.loads(pickle.dumps(shuffled))
    assert restored._fine_previous_latent is None and restored.fine_source == "latent_shuffled"
    state = latent.__getstate__()
    del state["fine_source"], state["fine_source_dataset"]
    old = AnemoiEnsModelEncProcDecNested.__new__(AnemoiEnsModelEncProcDecNested)
    old.__setstate__(state)
    assert old.fine_source == "latent"
    assert torch.equal(_forecast(old, x)[0][0]["lam"].values, _forecast(latent, x)[0][0]["lam"].values)


@pytest.mark.parametrize("fcstep", [0, 1])
def test_fine_output_does_not_need_the_global_decode(graph, models, fcstep):
    """Without the global dataset in the template, the latent source's fine output and the RNG are the same."""
    nested, _ = models
    x = _inputs(graph[0])
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    runs = []
    with torch.no_grad():
        for names in (("data", "lam"), ("lam",)):
            torch.manual_seed(7)
            y = nested["latent"](x, x.select(variables=[]), {n: template[n] for n in names}, fcstep=fcstep)
            runs.append((set(y.dataset_names), y["lam"].values, torch.get_rng_state()))
        with pytest.raises(ValueError, match="global forecast"):
            nested["decoded"](x, x.select(variables=[]), {"lam": template["lam"]}, fcstep=fcstep)
    assert runs[0][0] == {"data", "lam"} and runs[1][0] == {"lam"}
    assert torch.equal(runs[0][1], runs[1][1]) and torch.equal(runs[0][2], runs[1][2])


def test_fine_output_adds_the_residual(graph):
    """The fine decoder's output is added to the regional dataset's residual connection."""
    config = _model_config()
    config.fine_level.decoder.mapper.initialise_data_extractor_zero = True
    nested = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    x = _inputs(graph[0])
    with torch.no_grad():
        y = _step(nested, x, fcstep=0)
    assert torch.equal(y["lam"].values, x["lam"].values[:, -1:])  # SkipConnection on the last input step


@pytest.mark.parametrize("has_residual", [True, False])
def test_fine_encoder_is_conditioned_on_its_residual(graph, has_residual):
    """condition_on_residual also holds for the regional dataset, when it has a residual connection."""
    config = _model_config()
    config.condition_on_residual = True
    plain = _build(AnemoiEnsModelEncProcDecNested, *graph).input_dim["lam"]
    if not has_residual:
        config.residual.datasets.lam = None
    nested = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    extra = nested.num_input_channels_prognostic["lam"] if has_residual else 0
    assert nested.input_dim["lam"] == plain + extra
    # The zeroed column is the forecast step, which comes before the residual's channels.
    zeroed = (nested.fine_encoder.emb_nodes_src.weight == 0).all(dim=0).nonzero().flatten().tolist()
    assert zeroed == [plain - 1]
    with torch.no_grad():
        y = _step(nested, _inputs(graph[0]), fcstep=0)
    assert torch.isfinite(y["lam"].values).all()


def test_fine_stream_ignores_the_forecast_step_at_init(graph, models):
    """The fine weights that read the forecast step start at zero, and still learn from step 1 on."""
    nested = models[0]["latent"]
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
    config = OmegaConf.to_container(_model_config(trainable=2))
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
    with pytest.raises(AssertionError, match="must be 0 .* Set them in fine_level.node_trainable_parameters"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, trainables)
    trainables = _model_config()
    trainables.fine_level.node_trainable_parameters = {"hidden": 2}
    with pytest.raises(AssertionError, match="only takes 'lam' and 'hidden_fine'"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, trainables)

    # source_dataset goes with source decoded, and names a dataset the global model decodes, with its edges.
    for source, source_dataset, match in (
        ("latent", "data", "only read with source: decoded"),
        ("decoded", "lam", "must name one of the datasets the global model decodes"),
    ):
        invalid = OmegaConf.to_container(_model_config(source=source))
        invalid["output_mask"] = {"datasets": {}}
        invalid["fine_level"]["coarse_to_fine"]["source_dataset"] = source_dataset
        with pytest.raises(ValidationError, match=match):
            schema.validate_python(invalid)
    static_graph = graph[0].clone()
    del static_graph["data", "to", "hidden_fine"]
    with pytest.raises(AssertionError, match="no '\\('data', 'to', 'hidden_fine'\\)' edges"):
        _build(AnemoiEnsModelEncProcDecNested, static_graph, graph[1], _model_config(source="decoded"))
