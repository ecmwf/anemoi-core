# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Check that a model refuses layers its graph or its datasets cannot serve."""

import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf

from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

from ..distributed.test_model_sharding_gradients import NUM_GRID_POINTS
from ..distributed.test_model_sharding_gradients import _data_indices
from ..distributed.test_model_sharding_gradients import _graph_config
from ..distributed.test_model_sharding_gradients import _model_config
from ..distributed.test_model_sharding_gradients import _points_on_sphere
from ..distributed.test_model_sharding_gradients import _statistics

TRANSFORMER_CHANNELS = 16


@pytest.fixture(autouse=True)
def _graphs_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build the graphs on the CPU, where the model's parameters start; the setting is undone after each test."""
    monkeypatch.setenv("ANEMOI_GRAPHS_FORCE_CPU", "1")


def _build(config: DictConfig, drop_edges: tuple[tuple[str, str], ...] = ()) -> AnemoiModelEncProcDec:
    """Build a model on the sharding tests' graph of a grid and observations, without the edges in ``drop_edges``."""
    latitudes, longitudes = _points_on_sphere(NUM_GRID_POINTS, torch.Generator().manual_seed(0))
    graph_config = _graph_config(latitudes, longitudes, max_obs_neighbours=4096)
    graph_config.edges = [
        edge for edge in graph_config.edges if (edge.source_name, edge.target_name) not in set(drop_edges)
    ]
    static_graph_data, dynamic_graph_config = build_graph(
        DotDict(graph_config),
        is_dataset_static={"grid": True, "obs": False},
        hidden_nodes_name="hidden",
    )
    return AnemoiModelEncProcDec(
        model_config=config,
        static_graph_data=static_graph_data,
        dynamic_graph_config=dynamic_graph_config,
        data_indices=_data_indices(),
        statistics=_statistics(),
        n_step_input={"grid": 2, "obs": 2},
        n_step_output={"grid": 1, "obs": 1},
    )


def _config() -> DictConfig:
    return _model_config(AnemoiModelEncProcDec, obs_predicted=True)


def _transformer_mapper(target: str) -> dict:
    return {
        "_target_": f"anemoi.models.layers.mapper.{target}",
        "num_channels": TRANSFORMER_CHANNELS,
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
            "LayerNorm": {"_target_": "torch.nn.LayerNorm", "normalized_shape": TRANSFORMER_CHANNELS},
            "Linear": {"_target_": "torch.nn.Linear"},
            "Activation": {"_target_": "torch.nn.GELU"},
        },
    }


@pytest.mark.parametrize(
    ("edges", "label"),
    [
        (("grid", "hidden"), "The encoder 'grid'"),
        (("hidden", "hidden"), "The processor"),
        (("hidden", "grid"), "The decoder 'grid'"),
    ],
)
def test_layer_that_reads_edges_needs_them_in_the_graph(edges: tuple[str, str], label: str) -> None:
    source, target = edges
    with pytest.raises(ValueError, match=f"{label} is a .*, which needs edges from '{source}' to '{target}'"):
        _build(_config(), drop_edges=(edges,))


@pytest.mark.parametrize(
    ("part", "mapper", "label"),
    [
        ("encoders", "TransformerForwardMapper", "The encoder 'obs'"),
        ("decoders", "TransformerBackwardMapper", "The decoder 'obs'"),
    ],
)
def test_transformer_mapper_on_observations_is_refused(part: str, mapper: str, label: str) -> None:
    # Attention splits the rows into equal blocks per sample, which observation counts do not allow.
    config = OmegaConf.to_container(_config())
    config[part]["obs"]["mapper"] = _transformer_mapper(mapper)
    with pytest.raises(ValueError, match=f"{label} is a {mapper}, whose attention needs the same number of rows"):
        _build(OmegaConf.create(config))


@pytest.mark.parametrize(
    ("part", "mapper"),
    [("encoders", "TransformerForwardMapper"), ("decoders", "TransformerBackwardMapper")],
)
def test_transformer_mapper_on_a_grid_is_accepted(part: str, mapper: str) -> None:
    config = OmegaConf.to_container(_config())
    # The graph has edges between the grid and the hidden mesh, so the mapper names their attributes.
    config[part]["grid"]["mapper"] = {
        **_transformer_mapper(mapper),
        "sub_graph_edge_attributes": ["edge_length", "edge_dirs"],
    }
    _build(OmegaConf.create(config))
