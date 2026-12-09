# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""A regional dataset fused into a global latent changes only the hidden nodes its encoder edges reach.

A small global ensemble model (``data`` on ``hidden``) and the same model with a regional dataset (``lam``)
encoded onto and decoded from the same mesh, its latent folded into the global one by a
``GatedFusionAggregator`` with ``mask_uncovered``, on CPU. The deterministic model is checked too.
"""

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf

from anemoi.models.data import Batch
from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models import AnemoiEnsModelEncProcDec
from anemoi.models.models import AnemoiModelEncProcDec
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

VARIABLES = {"data": ["a", "b"], "lam": ["c", "d", "e"]}
LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
ENSEMBLE_SIZE = 2
REGIONAL_MODULES = (
    "encoder.lam.",
    "encoder_graph_provider.lam.",
    "decoder.lam.",
    "decoder_graph_provider.lam.",
    "latent_aggregator.fusion.lam.",
)


@pytest.fixture(scope="module")
def graph():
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

    def nodes(latitudes, longitudes):
        return {
            "node_builder": {
                "_target_": "anemoi.graphs.nodes.LatLonNodes",
                "latitudes": list(latitudes),
                "longitudes": list(longitudes),
            }
        }

    knn = {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 3}
    cutoff = {"_target_": "anemoi.graphs.edges.CutOffEdges", "cutoff_factor": 0.6, "max_num_neighbours": 64}
    config = {
        "nodes": {
            "data": nodes(global_lat, global_lon),
            "hidden": {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 2}},
            "lam": nodes(lam_lat.ravel().tolist(), lam_lon.ravel().tolist()),
        },
        "edges": [
            edges("data", "hidden", knn),
            edges("hidden", "hidden", {"_target_": "anemoi.graphs.edges.MultiScaleEdges", "x_hops": 1}),
            edges("hidden", "data", knn),
            # As a limited-area encoder: a cut-off, so only the hidden nodes over the region get edges.
            edges("lam", "hidden", cutoff),
            edges("hidden", "lam", knn),
        ],
    }
    return build_graph(
        DotDict(OmegaConf.create(config)), is_dataset_static={"data": True, "lam": True}, hidden_nodes_name="hidden"
    )


def _model_config(regional: bool, mask_uncovered: bool = True, ensemble: bool = True) -> DictConfig:
    layer_kernels = {
        "LayerNorm": {"_target_": "torch.nn.LayerNorm"},
        "Linear": {"_target_": "torch.nn.Linear"},
        "Activation": {"_target_": "torch.nn.GELU"},
    }
    block = {
        "num_channels": 16,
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
    processor = {"_target_": "anemoi.models.layers.processor.GraphTransformerProcessor", **block, "num_layers": 2}
    if ensemble:
        processor["layer_kernels"] = {
            **layer_kernels,
            "LayerNorm": {
                "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
                "condition_shape": 4,
                "zero_init": False,  # so that the noise reaches the output
                "autocast": False,
            },
        }
    datasets = list(VARIABLES) if regional else ["data"]
    aggregator = (
        {
            "_target_": "anemoi.models.layers.aggregator.GatedFusionAggregator",
            "principal_source": "data",
            "value_init_scale": 0.0,
            "mask_uncovered": mask_uncovered,
        }
        if regional
        else {"_target_": "anemoi.models.layers.aggregator.SumAggregator"}
    )
    return OmegaConf.create(
        {
            "model": {
                "_target_": f"anemoi.models.models.{'AnemoiEnsModelEncProcDec' if ensemble else 'AnemoiModelEncProcDec'}",
                "hidden_nodes_name": "hidden",
                "latent_skip": True,
            },
            "condition_on_residual": False,
            "node_trainable_parameters": {},
            "latent_aggregator": aggregator,
            "processor": processor,
            "encoders": {name: {"source_datasets": [name], "mapper": encoder} for name in datasets},
            "decoders": {
                name: {"target_datasets": [name], "target_node_features": ["encoded_data"], "mapper": decoder}
                for name in datasets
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
        }
    )


def _build(graph, model_config: DictConfig) -> AnemoiModelEncProcDec:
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
    model_class = AnemoiEnsModelEncProcDec if "Ens" in model_config.model._target_ else AnemoiModelEncProcDec
    return model_class(
        model_config=model_config,
        static_graph_data=graph[0],
        dynamic_graph_config=graph[1],
        data_indices=data_indices,
        statistics=statistics,
        n_step_input=dict.fromkeys(VARIABLES, 2),
        n_step_output=dict.fromkeys(VARIABLES, 1),
    )


def _inputs(graph, seed: int = 1, ensemble_size: int = ENSEMBLE_SIZE) -> Batch:
    generator = torch.Generator().manual_seed(seed)
    static_graph = graph[0]
    return Batch(
        {
            name: GriddedSource(
                name=name,
                variables=variables,
                layout=LAYOUT,
                statistics={key: np.zeros(len(variables)) for key in ("mean", "stdev", "minimum", "maximum")},
                values=torch.randn(
                    1, 2, ensemble_size, static_graph[name].num_nodes, len(variables), generator=generator
                ),
                coordinates=static_graph[name].x.float(),
            )
            for name, variables in VARIABLES.items()
        }
    )


def _step(model, x: Batch, fcstep: int) -> Batch:
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    return model(x, target_forcings=x.select(variables=[]), target_template=template, fcstep=fcstep)


def _advance(x: Batch, y: Batch) -> Batch:
    return Batch(
        {
            name: source.clone(values=torch.cat([source.values[:, 1:], y[name].values.detach()], dim=1))
            if name in y
            else source
            for name, source in x.items()
        }
    )


class _AggregatorCalls:
    """Record the latents, the coverage masks and the output of every latent aggregator call."""

    def __init__(self, model: AnemoiEnsModelEncProcDec, retain_grad: bool = False) -> None:
        self.calls = []
        self.retain_grad = retain_grad
        self.handle = model.latent_aggregator.register_forward_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs, output):
        latents = args[1]
        if self.retain_grad:
            for latent in latents.values():
                if latent.requires_grad:
                    latent.retain_grad()
        self.calls.append((dict(latents), kwargs.get("coverage"), output))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def _covered_rows(graph, ensemble_size: int = ENSEMBLE_SIZE) -> torch.Tensor:
    """Latent rows, (batch ensemble grid) as the model orders them, of hidden nodes with incoming lam edges."""
    static_graph = graph[0]
    covered = torch.zeros(static_graph["hidden"].num_nodes, dtype=torch.bool)
    covered[static_graph["lam", "to", "hidden"].edge_index[1]] = True
    return covered.repeat(ensemble_size)


def _regional_model(
    graph, parent, mask_uncovered: bool = True, perturb: bool = False, ensemble: bool = True
) -> AnemoiModelEncProcDec:
    """The model with the regional dataset, holding the parent's weights; the fusion perturbed away from zero."""
    torch.manual_seed(3)
    model = _build(graph, _model_config(regional=True, mask_uncovered=mask_uncovered, ensemble=ensemble))
    missing, unexpected = model.load_state_dict(parent.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(key.startswith(REGIONAL_MODULES) for key in missing), missing
    if perturb:
        torch.manual_seed(4)
        with torch.no_grad():
            for block in model.latent_aggregator.fusion.values():
                block.to_value[-1].weight.normal_()
                block.to_value[-1].bias.normal_()
    return model


@pytest.fixture(scope="module")
def parent(graph):
    torch.manual_seed(0)
    return _build(graph, _model_config(regional=False))


def test_graph_covers_some_hidden_nodes(graph):
    covered = _covered_rows(graph)
    assert 0 < covered.sum() < covered.numel() // 2


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_zero_init_keeps_the_global_latent_and_the_parent_output(graph, parent, mode):
    model = _regional_model(graph, parent)
    model.train(mode == "train")
    parent.train(mode == "train")
    x_model = x_parent = _inputs(graph)

    with torch.no_grad(), _AggregatorCalls(model) as recorded:
        torch.manual_seed(7)
        outputs = []
        for fcstep in (0, 1):
            y = _step(model, x_model, fcstep)
            assert set(y) == {"data", "lam"}
            outputs.append(y["data"].values)
            x_model = _advance(x_model, y)
        rng = torch.get_rng_state()

        torch.manual_seed(7)
        for fcstep, output in zip((0, 1), outputs, strict=True):
            y = _step(parent, x_parent, fcstep)
            assert torch.equal(y["data"].values, output), f"global output differs at step {fcstep}"
            x_parent = _advance(x_parent, y)
    assert torch.equal(torch.get_rng_state(), rng)

    covered = _covered_rows(graph)
    for latents, coverage, output in recorded.calls:
        assert torch.equal(output, latents["data"])
        # The coverage the model hands the aggregator: hidden nodes with incoming encoder edges, per member.
        assert torch.equal(coverage["lam"], covered)
        assert coverage["data"].all()


@pytest.mark.parametrize("ensemble", [True, False], ids=["ensemble", "deterministic"])
@pytest.mark.parametrize("mask_uncovered", [True, False])
def test_fusion_changes_only_the_covered_nodes(graph, parent, mask_uncovered, ensemble):
    """With the mask, uncovered rows stay the global latent bit for bit; without it they change too."""
    ensemble_size = ENSEMBLE_SIZE if ensemble else 1
    if not ensemble:
        torch.manual_seed(0)
        parent = _build(graph, _model_config(regional=False, ensemble=False))
    model = _regional_model(graph, parent, mask_uncovered=mask_uncovered, perturb=True, ensemble=ensemble)
    covered = _covered_rows(graph, ensemble_size)

    with torch.no_grad(), _AggregatorCalls(model) as recorded:
        torch.manual_seed(7)
        _step(model, _inputs(graph, ensemble_size=ensemble_size), fcstep=0)
    ((latents, coverage, output),) = recorded.calls
    changed = (output != latents["data"]).any(dim=-1)

    assert changed[covered].all()
    if mask_uncovered:
        assert torch.equal(output[~covered], latents["data"][~covered])
    else:
        assert coverage is None
        assert changed[~covered].all()


def test_regional_encoder_learns_from_covered_nodes_only(graph, parent):
    model = _regional_model(graph, parent, perturb=True)
    covered = _covered_rows(graph)

    with _AggregatorCalls(model, retain_grad=True) as recorded:
        y = _step(model, _inputs(graph), fcstep=0)
        (y["lam"].values ** 2).mean().backward()
    ((latents, _, _),) = recorded.calls

    lam_grad = latents["lam"].grad
    assert lam_grad[covered].abs().sum(dim=-1).gt(0).all()
    assert not lam_grad[~covered].any()
    assert all(parameter.grad is not None for parameter in model.encoder["lam"].parameters())


def test_concat_channels_encoder_records_the_coverage_of_its_latent(graph):
    config = _model_config(regional=True)
    config.encoders.lam.dataset_fusing_strategy = "concat_channels"
    model = _build(graph, config)

    with torch.no_grad(), _AggregatorCalls(model) as recorded:
        _step(model, _inputs(graph), fcstep=0)
    ((_, coverage, _),) = recorded.calls
    assert torch.equal(coverage["lam"], _covered_rows(graph))
    assert coverage["data"].all()
