# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""``model.input_groups`` replaces grouped encoder-input columns by one fused per-group embedding."""

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models.autoencoder import AnemoiModelAutoEncoder
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.models.ens_encoder_processor_decoder import AnemoiEnsModelEncProcDec
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportModelEncProcDec

_GRID, _HIDDEN, _STEPS = 6, 3, 2
# Model-input order: a, rt, f, geom, b (data order); rt is a categorical code.
_NAME_TO_INDEX = {"a": 0, "rt": 1, "f": 2, "geom": 3, "b": 4}
_CODES = [49001, 21009, 1004]
_EMB = 8


def _data_indices() -> dict:
    data_config = OmegaConf.create({"forcing": ["f"], "diagnostic": [], "corrector": ["rt", "geom"]})
    return {"data": IndexCollection(data_config, _NAME_TO_INDEX)}


def _graph() -> HeteroData:
    torch.manual_seed(0)
    graph = HeteroData()
    graph["data"].x = torch.rand(_GRID, 2)
    graph["hidden"].x = torch.rand(_HIDDEN, 2)
    for src, dst, n_src, n_dst in [
        ("data", "hidden", _GRID, _HIDDEN),
        ("hidden", "hidden", _HIDDEN, _HIDDEN),
        ("hidden", "data", _HIDDEN, _GRID),
    ]:
        dst_idx = torch.arange(max(n_src, n_dst)) % n_dst
        src_idx = torch.arange(max(n_src, n_dst)) % n_src
        graph[src, "to", dst].edge_index = torch.stack([src_idx, dst_idx])
        graph[src, "to", dst].edge_length = torch.rand(src_idx.numel(), 1)
    return graph


def _config(groups: dict | None = None, categorical: dict | None = None) -> OmegaConf:
    block = {
        "trainable_size": 0,
        "sub_graph_edge_attributes": ["edge_length"],
        "num_chunks": 1,
        "mlp_extra_layers": 0,
        "mlp_hidden_ratio": 1.0,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {},
    }
    model = {
        "num_channels": 8,
        "trainable_parameters": {"data": 0, "hidden": 0, "data2hidden": 0, "hidden2data": 0, "hidden2hidden": 0},
        "model": {"hidden_nodes_name": "hidden", "latent_skip": True},
        "encoder": {"_target_": "anemoi.models.layers.mapper.GNNForwardMapper", **block},
        "processor": {"_target_": "anemoi.models.layers.processor.GNNProcessor", "num_layers": 1, **block},
        "decoder": {"_target_": "anemoi.models.layers.mapper.GNNBackwardMapper", **block},
        "residual": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1},
        "bounding": [],
    }
    if groups is not None:
        model["input_groups"] = groups
    if categorical is not None:
        model["categorical_embeddings"] = categorical
    return OmegaConf.create({"model": model})


def _build(groups: dict | None = None, categorical: dict | None = None) -> AnemoiModelEncProcDec:
    return AnemoiModelEncProcDec(
        model_config=_config(groups, categorical),
        data_indices=_data_indices(),
        statistics={"data": None},
        n_step_input=_STEPS,
        n_step_output=1,
        graph_data=_graph(),
    )


def _encoder_in_features(model: nn.Module) -> int:
    return next(m for m in model.encoder["data"].emb_nodes_src.modules() if isinstance(m, nn.Linear)).in_features


def _input(rt_codes: list[float] | None = None) -> torch.Tensor:
    x = torch.randn(1, _STEPS, 1, _GRID, 5)
    x[..., 1] = torch.tensor(rt_codes or [49001, 21009, 1004, 0, 7, 49001])
    return x


_GROUPS = {"data": {"embed_dim": _EMB, "groups": {"obs": ["a", "b"], "sat": ["geom"]}}}
_CAT = {"data": {"rt": {"codes": _CODES, "embedding_dim": 4}}}


def test_input_dim_and_forward() -> None:
    model = _build(_GROUPS)
    attr = model.node_attributes.attr_ndims["data"]
    # a, b, geom leave the per-step block; rt and f stay raw.
    assert model.input_dim["data"] == _STEPS * 2 + _EMB + attr
    assert _encoder_in_features(model) == model.input_dim["data"]
    out = model({"data": torch.randn(1, _STEPS, 1, _GRID, 5)})
    assert out["data"].shape == (1, 1, 1, _GRID, 2)
    assert "input_group_embeddings.data.w1" in model.state_dict()


def test_groups_with_categorical_member() -> None:
    groups = {"data": {"embed_dim": _EMB, "groups": {"sat": ["rt", "geom"]}}}
    model = _build(groups, _CAT)
    attr = model.node_attributes.attr_ndims["data"]
    # Ungrouped a, f, b stay raw; rt (4 embedding columns) and geom are fused.
    assert model.input_dim["data"] == _STEPS * 3 + _EMB + attr
    assert _encoder_in_features(model) == model.input_dim["data"]
    embedding = model.input_group_embeddings["data"]
    # Post-categorical layout: a, f, geom, b continuous (0-3), rt embedding (4-7).
    assert embedding.grouped_columns.tolist() == [2, 4, 5, 6, 7]
    assert embedding.presence_cols.tolist() == [2]  # only geom counts towards presence
    model({"data": _input()})["data"].sum().backward()
    assert model.categorical_embeddings["data"]["rt"].embedding.weight.grad is not None


def test_ensemble_model_supports_groups() -> None:
    config = _config(_GROUPS)
    config.model.condition_on_residual = False
    config.model.noise_injector = {
        "_target_": "anemoi.models.layers.ensemble.NoiseConditioning",
        "noise_std": 1,
        "noise_channels_dim": 4,
        "noise_mlp_hidden_dim": 8,
        "layer_kernels": {"Activation": {"_target_": "torch.nn.GELU"}},
    }
    model = AnemoiEnsModelEncProcDec(
        model_config=config,
        data_indices=_data_indices(),
        statistics={"data": None},
        n_step_input=_STEPS,
        n_step_output=1,
        graph_data=_graph(),
    )
    assert _encoder_in_features(model) == model.input_dim["data"]
    out = model({"data": torch.randn(1, _STEPS, 2, _GRID, 5)}, fcstep=0)
    assert out["data"].shape == (1, 1, 2, _GRID, 2)


def test_unsupported_models_refuse_the_key() -> None:
    assert AnemoiModelEncProcDec.supports_input_groups
    assert AnemoiEnsModelEncProcDec.supports_input_groups
    for cls in (AnemoiModelAutoEncoder, AnemoiTransportModelEncProcDec):
        assert not cls.supports_input_groups, cls.__name__


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        ({"other": {"embed_dim": 4, "groups": {"g": ["a"]}}}, "unknown dataset"),
        ({"data": {"embed_dim": 4, "groups": {"g": ["zz*"]}}}, "matches no"),
    ],
)
def test_invalid_config(groups: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _build(groups)


def test_variable_mask_validity_follows_categorical_layout() -> None:
    """valid in model-input order is mapped to the post-categorical columns; rt gets no presence flag."""
    groups = {"data": {"embed_dim": _EMB, "variable_mask": True, "groups": {"sat": ["rt", "geom"], "obs": ["a", "b"]}}}
    model = _build(groups, _CAT)
    valid = torch.zeros(1, _STEPS, 1, _GRID, 5, dtype=torch.bool)
    valid[..., 1] = True  # rt
    valid[..., 4] = True  # b
    mapped = model._encoder_input_validity(valid, "data")
    # Post-categorical layout: a, f, geom, b (0-3), rt embedding (4-7).
    assert mapped.shape[-1] == 8
    assert mapped[0, 0, 0, 0].tolist() == [False, False, False, True, True, True, True, True]
    embedding = model.input_group_embeddings["data"]
    assert embedding.presence_cols.tolist() == [2, 0, 3]  # geom (sat), then a, b (obs)


def test_variable_mask_in_encoder_processor_decoder_falls_back_to_nonzero() -> None:
    """The base model passes no validity: the embedding reads non-zero values as observed."""
    groups = {"data": {"embed_dim": _EMB, "variable_mask": True, "groups": {"obs": ["a", "b"], "sat": ["geom"]}}}
    model = _build(groups)
    attr = model.node_attributes.attr_ndims["data"]
    assert model.input_dim["data"] == _STEPS * 2 + _EMB + attr
    out = model({"data": torch.randn(1, _STEPS, 1, _GRID, 5)})
    assert out["data"].shape == (1, 1, 1, _GRID, 2)
