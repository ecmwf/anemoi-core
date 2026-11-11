# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""AnemoiLatentDAModel: init / assimilate / step / decode on a toy graph."""

import pytest
import torch
from omegaconf import OmegaConf
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.models.latent_da import AnemoiLatentDAModel

_GRID, _HIDDEN, _C = 6, 3, 8
# Data order: prognostic a, b; diagnostic d; forcing f; corrector geom.
_NAME_TO_INDEX = {"a": 0, "b": 1, "d": 2, "f": 3, "geom": 4}


def _data_indices() -> dict:
    data_config = OmegaConf.create({"forcing": ["f"], "diagnostic": ["d"], "corrector": ["geom"]})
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


def _heads(**overrides) -> dict:
    heads = {
        "conventional": {"variables": ["a", "d"], "dst_variables": ["f"]},
        "sat": {"variables": ["b"], "dst_variables": ["geom"], "hidden_dim": 4},
    }
    heads.update(overrides)
    return {"data": heads}


def _build(heads: dict | None = None, noise_std: float = 0.0, ckpt: list | None = None) -> AnemoiLatentDAModel:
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
        "num_channels": _C,
        "trainable_parameters": {"data": 0, "hidden": 0, "data2hidden": 0, "hidden2data": 0, "hidden2hidden": 0},
        "model": {"hidden_nodes_name": "hidden", "latent_skip": True},
        "encoder": {"_target_": "anemoi.models.layers.mapper.GNNForwardMapper", **block},
        "processor": {"_target_": "anemoi.models.layers.processor.GNNProcessor", "num_layers": 1, **block},
        "decoder": {"_target_": "anemoi.models.layers.mapper.GNNBackwardMapper", **block},
        "residual": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1},
        "bounding": [],
        "input_groups": {"data": {"embed_dim": 4, "groups": {"obs": ["a", "b"], "sat": ["geom"]}}},
        "latent_da": {
            "noise_std": noise_std,
            "checkpoint": ckpt if ckpt is not None else [],
            "heads": heads if heads is not None else _heads(),
        },
    }
    return AnemoiLatentDAModel(
        model_config=OmegaConf.create({"model": model}),
        data_indices=_data_indices(),
        statistics={"data": None},
        n_step_input=2,
        n_step_output=1,
        graph_data=_graph(),
    )


def _x(batch: int = 2) -> dict:
    return {"data": torch.randn(batch, 1, 1, _GRID, 4)}  # model inputs a, b, f, geom


def test_cycle_shapes_and_gradients() -> None:
    model = _build()
    # The update's last layer starts at zero (U = identity), which blocks encoder gradients
    # until it has moved; nudge it so every module is on the gradient path.
    torch.nn.init.normal_(model.update_mlp[-1].weight, std=0.1)
    assert model.n_step_input == 1 and model.n_step_input_window == 2
    z = model.init_state(2)
    assert z.shape == (2 * _HIDDEN, _C)
    z = model.assimilate(z, _x())
    z = model.step(z, _x())
    y = model.decode(z, _x())["data"]
    assert y.shape == (2, 1, 1, _GRID, 3)  # outputs a, b, d
    assert torch.isfinite(y).all()
    y.sum().backward()
    for name in ("encoder", "processor", "forcing_projector", "heads", "update_mlp", "init_state_proj"):
        grads = [p.grad for p in getattr(model, name).parameters() if p.requires_grad]
        assert any(g is not None and g.abs().sum() > 0 for g in grads), name


def test_update_starts_as_identity() -> None:
    model = _build()
    z_b = model.init_state(2)
    torch.testing.assert_close(model.assimilate(z_b, _x()), model.analysis_norm(z_b))


def test_decode_selected_heads_leaves_others_nan() -> None:
    model = _build()
    y = model.decode(model.init_state(2), _x(), heads={"data": ["conventional"]})["data"]
    # Model-output order a, b, d: b comes from the skipped 'sat' head.
    assert torch.isnan(y[..., 1]).all()
    assert torch.isfinite(y[..., [0, 2]]).all()


def test_decode_ignores_observations_outside_dst() -> None:
    model = _build().eval()
    z = model.init_state(1)
    x = _x(1)
    x2 = {"data": x["data"].clone()}
    x2["data"][..., :2] += 10.0  # change observations a, b only
    torch.testing.assert_close(model.decode(z, x)["data"], model.decode(z, x2)["data"])


def test_noise_only_in_training() -> None:
    model = _build(noise_std=0.5)
    z, x = model.init_state(1), _x(1)
    model.eval()
    torch.testing.assert_close(model.step(z, x), model.step(z, x))
    model.train()
    assert not torch.allclose(model.step(z, x), model.step(z, x))


@pytest.mark.parametrize(
    ("heads", "match"),
    [
        (_heads(sat={"variables": ["a"], "dst_variables": []}), "must not overlap"),
        ({"data": {"conventional": {"variables": ["a", "d"]}}}, "not predicted by any head"),
    ],
)
def test_head_config_errors(heads: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _build(heads)


def test_forward_is_not_available() -> None:
    with pytest.raises(NotImplementedError):
        _build()(_x())


def test_checkpointing_matches_plain() -> None:
    torch.manual_seed(1)
    plain = _build()
    ckpt = _build(ckpt=["decode", "assimilate", "step"])
    torch.nn.init.normal_(plain.update_mlp[-1].weight, std=0.1)
    ckpt.load_state_dict(plain.state_dict())
    x = _x()
    outs = []
    for model in (plain, ckpt):
        z = model.assimilate(model.init_state(2), x)
        y = model.decode(model.step(z, x), x)["data"]
        y.sum().backward()
        outs.append((y.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]))
    torch.testing.assert_close(outs[0][0], outs[1][0])
    assert len(outs[0][1]) == len(outs[1][1])
    for a, b in zip(outs[0][1], outs[1][1]):
        torch.testing.assert_close(a, b)


def test_unknown_checkpoint_call() -> None:
    with pytest.raises(ValueError, match="unknown calls"):
        _build(ckpt=["encoder"])
