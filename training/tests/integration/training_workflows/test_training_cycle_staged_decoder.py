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


def _narrow(layer_kernels: dict) -> dict:
    layer_kernels = copy.deepcopy(layer_kernels)
    if "normalized_shape" in layer_kernels["LayerNorm"]:
        layer_kernels["LayerNorm"]["normalized_shape"] = OUTPUT_CHANNELS
    return layer_kernels


def _knn_edges(cfg: DictConfig, source: str, target: str, neighbours: int) -> dict:
    return {
        "source_name": source,
        "target_name": target,
        "edge_builders": [
            {
                "_target_": "anemoi.graphs.edges.KNNEdges",
                "num_nearest_neighbours": neighbours,
                "source_mask_attr_name": None,
                "target_mask_attr_name": None,
            },
        ],
        "attributes": OmegaConf.to_container(cfg.graph.attributes.edges),
    }


def add_staged_decoder(cfg: DictConfig, *, layout: str = "processors", decoder_noise: bool = False) -> DictConfig:
    """Copy the config and make decoder "0" a staged decoder.

    With ``layout="processors"``, the decoder processes on the hidden mesh, maps onto the grid and processes there
    with ``OUTPUT_CHANNELS`` channels, using edges between neighbouring grid points. With ``layout="mesh"``, it
    maps onto a further mesh without data and processes there with ``OUTPUT_CHANNELS`` channels before mapping
    onto the grid. The processor on the hidden mesh uses the main processor's layer settings with one layer. With
    ``decoder_noise``, the mappers also use the main processor's layer settings, and the ensemble model draws
    noise for each target row.
    """
    cfg = copy.deepcopy(cfg)
    with open_dict(cfg):
        processor = OmegaConf.to_container(cfg.model.processor)
        hidden_processor = copy.deepcopy(processor)
        hidden_processor["num_layers"] = 1
        hidden_processor["num_chunks"] = 1
        narrow_processor = {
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
            "layer_kernels": _narrow(processor["layer_kernels"]),
            "shard_strategy": "edges",
            "graph_attention_backend": processor.get("graph_attention_backend", "triton"),
        }

        mapper = OmegaConf.to_container(cfg.model.decoders["0"].mapper)
        if decoder_noise:
            cfg.model.decoder_noise_injector = OmegaConf.to_container(cfg.model.noise_injector)
            mapper["layer_kernels"] = copy.deepcopy(processor["layer_kernels"])

        if layout == "processors":
            cfg.graph.edges.append(_knn_edges(cfg, "data", "data", 8))
            stages = [
                {"processor": hidden_processor},
                {"mapper": mapper, "nodes": "target"},
                {"processor": narrow_processor},
            ]
        else:
            cfg.graph.nodes.mesh = {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 3}}
            for source, target, neighbours in (("hidden", "mesh", 3), ("mesh", "mesh", 8), ("mesh", "data", 3)):
                cfg.graph.edges.append(_knn_edges(cfg, source, target, neighbours))
            cfg.model.node_trainable_parameters.mesh = 4
            narrow_mapper = {
                **copy.deepcopy(mapper),
                "num_channels": OUTPUT_CHANNELS,
                "layer_kernels": _narrow(mapper["layer_kernels"]),
            }
            if "num_heads" in narrow_mapper:
                narrow_mapper["num_heads"] = 2
            stages = [
                {"processor": hidden_processor},
                {"mapper": mapper, "nodes": "mesh"},
                {"processor": narrow_processor},
                {"mapper": narrow_mapper, "nodes": "target"},
            ]
        cfg.model.decoders["0"].mapper = {
            "_target_": "anemoi.models.layers.mapper.StagedBackwardMapper",
            "stages": stages,
        }
    return cfg


@skip_if_offline
@pytest.mark.slow
@pytest.mark.parametrize("layout", ["processors", "mesh"])
def test_training_cycle_global_with_staged_decoder(
    global_config: tuple[DictConfig, str, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
    layout: str,
) -> None:
    cfg, url, _ = global_config
    get_test_archive(url)
    trainer = AnemoiTrainer(add_staged_decoder(cfg, layout=layout))
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
@pytest.mark.parametrize("layout", ["processors", "mesh"])
def test_training_cycle_ensemble_with_staged_decoder(
    ensemble_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
    layout: str,
) -> None:
    cfg, url = ensemble_config
    get_test_archive(url)
    trainer = AnemoiTrainer(add_staged_decoder(cfg, layout=layout, decoder_noise=True))
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
@pytest.mark.parametrize("layout", ["processors", "mesh"])
def test_training_cycle_edm_transport_with_staged_decoder(
    edm_transport_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
    layout: str,
) -> None:
    cfg, url = edm_transport_config
    get_test_archive(url)
    trainer = AnemoiTrainer(add_staged_decoder(cfg, layout=layout))
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)
