# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch
from hydra.errors import InstantiationException
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch_geometric.data import HeteroData

from anemoi.models.data import Batch
from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.reduced_grid import ReducedGrid
from anemoi.models.layers.reduced_grid_neighbourhood import ReducedGridAttentionWrapper
from anemoi.models.models import AnemoiModelEncProcDec
from anemoi.models.schemas.models import BaseModelSchema

DATA_GRID = ReducedGrid.octahedral(8)
HIDDEN_GRID = ReducedGrid.octahedral(4)
NUM_CHANNELS = 32
LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)

TRANSFORMER = {
    "num_channels": NUM_CHANNELS,
    "num_chunks": 1,
    "num_heads": 4,
    "mlp_hidden_ratio": 2,
    "window_size": None,
    "dropout_p": 0.0,
    "attention_implementation": "neighbourhood",
    "qk_norm": False,
    "cpu_offload": False,
    "gradient_checkpointing": False,
    "layer_kernels": {},
}


def _graph(data_order: torch.Tensor | None = None) -> HeteroData:
    graph = HeteroData()
    for name, grid in (("data", DATA_GRID), ("hidden", HIDDEN_GRID)):
        graph[name].x = grid.coords.float()
        graph[name].num_nodes = grid.num_points
    if data_order is not None:
        graph["data"].x = graph["data"].x[data_order]
    return graph


def _model_config(neighbourhood: dict) -> DictConfig:
    return OmegaConf.create(
        {
            "model": {
                "num_channels": NUM_CHANNELS,
                "model": {
                    "_target_": "anemoi.models.models.AnemoiModelEncProcDec",
                    "hidden_nodes_name": "hidden",
                    "latent_skip": True,
                },
                "node_trainable_parameters": {"data": 0, "hidden": 0},
                "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
                "processor": {
                    "_target_": "anemoi.models.layers.processor.TransformerProcessor",
                    "num_layers": 2,
                    "neighbourhood": {**neighbourhood, "kernel_size": [3, 5]},
                    **TRANSFORMER,
                },
                "encoders": {
                    "0": {
                        "source_datasets": ["data"],
                        "dataset_fusing_strategy": "none",
                        "mapper": {
                            "_target_": "anemoi.models.layers.mapper.TransformerForwardMapper",
                            "neighbourhood": {**neighbourhood, "kernel_size": [5, 7]},
                            **TRANSFORMER,
                        },
                    },
                },
                "decoders": {
                    "0": {
                        "target_datasets": ["data"],
                        "target_node_features": ["encoded_data"],
                        "mapper": {
                            "_target_": "anemoi.models.layers.mapper.TransformerBackwardMapper",
                            "neighbourhood": {**neighbourhood, "kernel_size": [3, 5]},
                            **TRANSFORMER,
                        },
                    },
                },
                "residual": {
                    "datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1}},
                },
                "bounding": {"datasets": {"data": []}},
                "output_mask": {"datasets": {"data": {"_target_": "anemoi.training.utils.masks.NoOutputMask"}}},
            },
        }
    )


def _data_indices() -> dict[str, IndexCollection]:
    data_config = DictConfig({"forcing": ["force"], "diagnostic": ["diag"], "target": []})
    name_to_index = {"prog0": 0, "prog1": 1, "force": 2, "diag": 3}
    return {"data": IndexCollection(data_config, name_to_index)}


def _model(model_config: DictConfig, graph: HeteroData) -> AnemoiModelEncProcDec:
    return AnemoiModelEncProcDec(
        model_config=model_config,
        data_indices=_data_indices(),
        statistics={"data": None},
        n_step_input={"data": 2},
        n_step_output={"data": 1},
        static_graph_data=graph,
        dynamic_graph_config={"nodes": {}, "edges": {}},
    )


def _build(graph: HeteroData | None = None, neighbourhood: dict | None = None) -> AnemoiModelEncProcDec:
    config = _model_config(neighbourhood or {"grid": "octahedral", "backend": "sdpa"})
    # Checks the configuration as training does before building the model.
    BaseModelSchema(**OmegaConf.to_container(config.model))
    return _model(config.model, graph if graph is not None else _graph())


def _source(variables: list[str], num_steps: int, seed: int, data_order: torch.Tensor | None) -> GriddedSource:
    values = torch.randn(
        2, num_steps, 1, DATA_GRID.num_points, len(variables), generator=torch.Generator().manual_seed(seed)
    )
    coords = DATA_GRID.coords.float()
    if data_order is not None:
        values, coords = values[..., data_order, :], coords[data_order]
    return GriddedSource(
        name="data", variables=variables, layout=LAYOUT, statistics={}, values=values, coordinates=coords
    )


def _run(model: AnemoiModelEncProcDec, data_order: torch.Tensor | None = None) -> torch.Tensor:
    """Forecast for two samples of random inputs; ``data_order`` gives the same inputs with the data points reordered."""
    indices = _data_indices()["data"].model
    inputs = Batch({"data": _source(list(indices.input.ordered_names), 2, 1, data_order)})
    target_forcings = Batch({"data": _source(["force"], 1, 2, data_order)})
    target = Batch({"data": _source(list(indices.output.ordered_names), 1, 3, data_order)})
    return model(inputs, target_forcings, target.template())["data"].values


def test_every_attention_layer_uses_the_grid_neighbourhood():
    model = _build()
    wrappers = [m for m in model.modules() if isinstance(m, ReducedGridAttentionWrapper)]
    # Each attention layer has one neighbourhood, given by its query and key grids.
    grids = {(w.neighbourhood.query_grid, w.neighbourhood.key_grid) for w in wrappers}
    assert (HIDDEN_GRID, DATA_GRID) in grids  # encoder
    assert (HIDDEN_GRID, HIDDEN_GRID) in grids  # processor
    assert (DATA_GRID, HIDDEN_GRID) in grids  # decoder
    assert all(isinstance(layer.attention.attention, ReducedGridAttentionWrapper) for layer in model.processor.proc)


def test_forward_shape_and_gradients():
    torch.manual_seed(0)
    model = _build()
    out = _run(model)
    num_output_vars = len(_data_indices()["data"].model.output)
    assert out.shape == (2, 1, 1, DATA_GRID.num_points, num_output_vars)

    out.pow(2).mean().backward()
    attention = [(name, p) for name, p in model.named_parameters() if ".attention.lin_" in name]
    assert {name.split(".")[0] for name, _ in attention} == {"encoder", "processor", "decoder"}
    missing = [name for name, p in attention if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing, f"Attention parameters without gradient: {missing}"


def test_data_nodes_in_another_order_give_the_same_forecast():
    torch.manual_seed(0)
    in_order = _build()
    perm = torch.randperm(DATA_GRID.num_points, generator=torch.Generator().manual_seed(0))
    out_of_order = _build(graph=_graph(data_order=perm))
    # Same weights; the node coordinates saved with the model stay as each graph has them.
    out_of_order.load_state_dict(dict(in_order.named_parameters()), strict=False)

    expected = _run(in_order)[..., perm, :]
    got = _run(out_of_order, data_order=perm)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_rejects_nodes_that_do_not_form_the_configured_grid():
    with pytest.raises(InstantiationException, match="do not form one of the HEALPix"):
        _build(neighbourhood={"grid": "healpix", "backend": "sdpa"})


def test_rotary_embeddings_reach_encoder_processor_and_decoder():
    from anemoi.models.layers.spherical_rotary import SphericalRotaryEmbedding

    config = _model_config({"grid": "octahedral", "backend": "sdpa"})
    for part in (config.model.processor, config.model.encoders["0"].mapper, config.model.decoders["0"].mapper):
        part.rotary_embeddings = {"max_frequency": 30.0, "backend": "torch"}
    BaseModelSchema(**OmegaConf.to_container(config.model))
    model = _model(config.model, _graph())
    encoder, decoder = model.encoder["0"].proc.attention.rotary, model.decoder["0"].proc.attention.rotary
    processor = {layer.attention.rotary for layer in model.processor.proc}
    assert len(processor) == 1 and isinstance(next(iter(processor)), SphericalRotaryEmbedding)
    # The encoder turns hidden queries and data keys; the decoder the other way round.
    assert (encoder.query_cos.shape[0], encoder.key_cos.shape[0]) == (HIDDEN_GRID.num_points, DATA_GRID.num_points)
    assert (decoder.query_cos.shape[0], decoder.key_cos.shape[0]) == (DATA_GRID.num_points, HIDDEN_GRID.num_points)

    out = _run(model)
    out.pow(2).mean().backward()
    assert all(p.grad is not None for name, p in model.named_parameters() if ".attention.lin_" in name)


def test_icosahedral_processor_between_plain_attention_mappers():
    """A processor on the refined icosahedron, configured and checked as training does, trains end to end."""
    from anemoi.models.layers.icosahedral_neighbourhood import IcosahedralAttentionWrapper
    from tests.layers.test_icosahedral_grid import icosahedron_coords

    config = _model_config({"grid": "octahedral", "backend": "sdpa"})
    config.model.processor.neighbourhood = {"grid": "icosahedral", "radius": 2, "backend": "sdpa"}
    config.model.processor.rotary_embeddings = {"max_frequency": 30.0, "backend": "torch"}
    for part in (config.model.encoders["0"].mapper, config.model.decoders["0"].mapper):
        part.attention_implementation = "scaled_dot_product_attention"
        part.neighbourhood = None
    # Training passes the checked and filled-in configuration on to the model.
    checked = BaseModelSchema(**OmegaConf.to_container(config.model)).model_dump(by_alias=True)
    assert checked["processor"]["neighbourhood"] == {"grid": "icosahedral", "radius": 2, "backend": "sdpa"}

    graph = _graph()
    graph["hidden"].x = icosahedron_coords(2).float()
    graph["hidden"].num_nodes = graph["hidden"].x.shape[0]
    model = _model(DictConfig(checked), graph)
    assert all(isinstance(layer.attention.attention, IcosahedralAttentionWrapper) for layer in model.processor.proc)

    out = _run(model)
    out.pow(2).mean().backward()
    processor = [
        p for name, p in model.named_parameters() if name.startswith("processor.") and ".attention.lin_" in name
    ]
    assert processor and all(p.grad is not None and p.grad.abs().sum() > 0 for p in processor)


def test_icosahedral_neighbourhood_is_refused_in_mappers():
    config = _model_config({"grid": "octahedral", "backend": "sdpa"})
    config.model.encoders["0"].mapper.neighbourhood = {"grid": "icosahedral", "radius": 2}
    with pytest.raises(ValueError, match="kernel_size"):
        BaseModelSchema(**OmegaConf.to_container(config.model))
