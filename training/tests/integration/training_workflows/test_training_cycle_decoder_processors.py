# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import copy
from typing import Any

import pytest
from omegaconf import DictConfig
from omegaconf import OmegaConf
from omegaconf import open_dict

from anemoi.training.train.train import AnemoiTrainer
from anemoi.utils.testing import GetTestArchive
from anemoi.utils.testing import skip_if_offline
from tests.integration.helpers import assert_keys_exist

OUTPUT_CHANNELS = 8


def add_decoder_processors(cfg: DictConfig, *, decoder_noise: bool = False) -> DictConfig:
    """Copy the config and add processors to decoder "0".

    Both processors use the main processor's layer settings. The hidden processor runs one layer. The output
    processor uses ``OUTPUT_CHANNELS`` channels and edges between neighbouring grid points. With ``decoder_noise``,
    the mapper also uses the main processor's layer settings, and the ensemble model draws noise for each target row.
    """
    cfg = copy.deepcopy(cfg)
    with open_dict(cfg):
        cfg.graph.edges.append(
            {
                "source_name": "data",
                "target_name": "data",
                "edge_builders": [
                    {
                        "_target_": "anemoi.graphs.edges.KNNEdges",
                        "num_nearest_neighbours": 8,
                        "source_mask_attr_name": None,
                        "target_mask_attr_name": None,
                    },
                ],
                "attributes": OmegaConf.to_container(cfg.graph.attributes.edges),
            },
        )

        processor = OmegaConf.to_container(cfg.model.processor)
        hidden_processor = copy.deepcopy(processor)
        hidden_processor["num_layers"] = 1
        hidden_processor["num_chunks"] = 1

        output_kernels = copy.deepcopy(processor["layer_kernels"])
        if "normalized_shape" in output_kernels["LayerNorm"]:
            output_kernels["LayerNorm"]["normalized_shape"] = OUTPUT_CHANNELS
        output_processor = {
            "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
            "num_channels": OUTPUT_CHANNELS,
            "trainable_size": 4,
            "sub_graph_edge_attributes": OmegaConf.to_container(cfg.model.attributes.edges),
            "num_layers": 2,
            "num_chunks": 1,
            "mlp_hidden_ratio": 4,
            "num_heads": 2,
            "qk_norm": True,
            "cpu_offload": False,
            "gradient_checkpointing": True,
            "layer_kernels": output_kernels,
            "shard_strategy": "edges",
            "graph_attention_backend": processor.get("graph_attention_backend", "triton"),
        }

        mapper = OmegaConf.to_container(cfg.model.decoders["0"].mapper)
        if decoder_noise:
            cfg.model.decoder_noise_injector = OmegaConf.to_container(cfg.model.noise_injector)
            mapper["layer_kernels"] = copy.deepcopy(processor["layer_kernels"])
        cfg.model.decoders["0"].mapper = {
            "_target_": "anemoi.models.layers.mapper.BackwardMapperWithProcessors",
            "hidden_processor": hidden_processor,
            "mapper": mapper,
            "output_processor": output_processor,
        }
    return cfg


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_global_with_decoder_processors(
    global_config: tuple[DictConfig, str, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url, _ = global_config
    get_test_archive(url)
    trainer = AnemoiTrainer(add_decoder_processors(cfg))
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_ensemble_with_decoder_processors(
    ensemble_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = ensemble_config
    get_test_archive(url)
    trainer = AnemoiTrainer(add_decoder_processors(cfg, decoder_noise=True))
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_edm_transport_with_decoder_processors(
    edm_transport_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = edm_transport_config
    get_test_archive(url)
    trainer = AnemoiTrainer(add_decoder_processors(cfg))
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)
