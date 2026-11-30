# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Check how decoder processors and decoder noise are set up.

``tests/distributed/test_model_sharding_gradients.py`` uses the same model setups to compare outputs and gradients
with the work split across ranks and on a single device.
"""

import os

import pytest
import torch
from hydra.errors import InstantiationException
from omegaconf import DictConfig

from anemoi.models.layers.mapper import BackwardMapperWithProcessors
from anemoi.models.layers.mapper import GraphTransformerBackwardMapper
from anemoi.models.layers.normalization import ConditionalLayerNorm
from anemoi.models.layers.processor import GraphTransformerProcessor
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.models.ens_encoder_processor_decoder import AnemoiEnsModelEncProcDec
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

from ..distributed.test_model_sharding_gradients import NUM_GRID_POINTS
from ..distributed.test_model_sharding_gradients import _data_indices
from ..distributed.test_model_sharding_gradients import _graph_config
from ..distributed.test_model_sharding_gradients import _model_config
from ..distributed.test_model_sharding_gradients import _points_on_sphere
from ..distributed.test_model_sharding_gradients import _statistics

OUTPUT_CHANNELS = 8  # Channels in the output processors shared with the sharding tests.


def _build(config: DictConfig, grid_edges: bool, model_class: type = AnemoiModelEncProcDec) -> AnemoiModelEncProcDec:
    os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = "1"
    latitudes, longitudes = _points_on_sphere(NUM_GRID_POINTS, torch.Generator().manual_seed(0))
    static_graph_data, dynamic_graph_config = build_graph(
        DotDict(_graph_config(latitudes, longitudes, max_obs_neighbours=4096, big_decoder=grid_edges)),
        is_dataset_static={"grid": True, "obs": False},
        hidden_nodes_name="hidden",
    )
    return model_class(
        model_config=config,
        static_graph_data=static_graph_data,
        dynamic_graph_config=dynamic_graph_config,
        data_indices=_data_indices(),
        statistics=_statistics(),
        n_step_input={"grid": 2, "obs": 2},
        n_step_output={"grid": 1, "obs": 1},
    )


def _config(big_decoder: bool, model_class: type = AnemoiModelEncProcDec) -> DictConfig:
    return _model_config(model_class, obs_predicted=True, big_decoder=big_decoder)


def test_plain_decoder_gets_no_processor_edges() -> None:
    model = _build(_config(big_decoder=False), grid_edges=False)

    assert not model.decoder_hidden_graph_provider
    assert not model.decoder_output_graph_provider
    for decoder_name in ("grid", "obs"):
        assert isinstance(model.decoder[decoder_name], GraphTransformerBackwardMapper)
        assert model.decoder[decoder_name].node_data_extractor[-1].out_features == model.output_dim[decoder_name]


def test_output_processor_narrows_the_mapper_and_adds_a_head() -> None:
    model = _build(_config(big_decoder=True), grid_edges=True)

    assert set(model.decoder_hidden_graph_provider) == {"grid"}
    assert set(model.decoder_output_graph_provider) == {"grid", "obs"}
    assert isinstance(model.decoder["grid"].hidden_processor, GraphTransformerProcessor)
    assert model.decoder["obs"].hidden_processor is None
    for decoder_name in ("grid", "obs"):
        decoder = model.decoder[decoder_name]
        assert isinstance(decoder, BackwardMapperWithProcessors)
        assert decoder.mapper.node_data_extractor[-1].out_features == OUTPUT_CHANNELS
        assert isinstance(decoder.head[0], torch.nn.LayerNorm)
        assert (decoder.head[1].in_features, decoder.head[1].out_features) == (
            OUTPUT_CHANNELS,
            model.output_dim[decoder_name],
        )


def test_zero_initialised_extractor_zeroes_the_head_and_keeps_the_projection() -> None:
    config = _config(big_decoder=True)
    config.decoders.grid.mapper.mapper.initialise_data_extractor_zero = True
    model = _build(config, grid_edges=True)

    head = model.decoder["grid"].head[1]
    assert not head.weight.any() and not head.bias.any()
    assert model.decoder["grid"].mapper.node_data_extractor[-1].weight.any()


def test_graph_output_processor_without_grid_edges_is_rejected() -> None:
    with pytest.raises(ValueError, match="needs edges between the nodes it runs on"):
        _build(_config(big_decoder=True), grid_edges=False)


def test_hidden_processor_must_match_the_latent_width() -> None:
    config = _config(big_decoder=True)
    config.decoders.grid.mapper.hidden_processor.num_channels = OUTPUT_CHANNELS
    config.decoders.grid.mapper.hidden_processor.layer_kernels.LayerNorm.normalized_shape = OUTPUT_CHANNELS
    # Hydra wraps the decoder's channel count error in InstantiationException.
    with pytest.raises(InstantiationException, match="channels, but the latent it processes has"):
        _build(config, grid_edges=True)


def test_ensemble_decoder_noise_conditions_every_decoder_stage() -> None:
    model = _build(_config(big_decoder=True, model_class=AnemoiEnsModelEncProcDec), True, AnemoiEnsModelEncProcDec)

    assert model.decoder_noise_injector is not None
    grid = model.decoder["grid"]
    for stage in (grid.hidden_processor, grid.mapper, grid.output_processor):
        assert any(isinstance(module, ConditionalLayerNorm) for module in stage.modules())


def test_decoder_noise_is_drawn_per_row() -> None:
    model = _build(_config(big_decoder=True, model_class=AnemoiEnsModelEncProcDec), True, AnemoiEnsModelEncProcDec)
    injector = model.decoder_noise_injector
    injector.noise_std = 1

    torch.manual_seed(0)
    noise = injector.noise_for_rows(5, None, device=torch.device("cpu"))
    assert noise.shape == (5, injector.noise_channels)
    assert not torch.allclose(noise[0], noise[1])


def test_ensemble_decoder_noise_needs_matching_noise_channels() -> None:
    config = _config(big_decoder=True, model_class=AnemoiEnsModelEncProcDec)
    config.decoder_noise_injector.noise_channels_dim = 2
    with pytest.raises(ValueError, match="same number of channels"):
        _build(config, True, AnemoiEnsModelEncProcDec)
