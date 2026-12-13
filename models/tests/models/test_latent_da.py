# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""AnemoiLatentDAModel: init / assimilate / step / decode on a toy graph."""

import math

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


def _build(
    heads: dict | None = None,
    noise_std: float = 0.0,
    ckpt: list | None = None,
    update_processor: dict | None = None,
    graph: HeteroData | None = None,
    processor: dict | None = None,
    variable_mask: bool = False,
) -> AnemoiLatentDAModel:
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
        "processor": processor or {"_target_": "anemoi.models.layers.processor.GNNProcessor", "num_layers": 1, **block},
        "decoder": {"_target_": "anemoi.models.layers.mapper.GNNBackwardMapper", **block},
        "residual": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1},
        "bounding": [],
        "input_groups": {
            "data": {"embed_dim": 4, "variable_mask": variable_mask, "groups": {"obs": ["a", "b"], "sat": ["geom"]}}
        },
        "latent_da": {
            "noise_std": noise_std,
            "checkpoint": ckpt if ckpt is not None else [],
            "heads": heads if heads is not None else _heads(),
            "update_processor": update_processor,
        },
    }
    return AnemoiLatentDAModel(
        model_config=OmegaConf.create({"model": model}),
        data_indices=_data_indices(),
        statistics={"data": None},
        n_step_input=2,
        n_step_output=1,
        graph_data=graph if graph is not None else _graph(),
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


def test_full_decode_matches_per_head_assembly() -> None:
    """The concatenate-and-permute fast path equals filling the output head by head."""
    model = _build().eval()
    z = model.init_state(2)
    x = _x()
    fast = model.decode(z, x)["data"]
    # Naming every head goes through the per-head (NaN buffer) path.
    slow = model.decode(z, x, heads={"data": list(model.heads["data"])})["data"]
    torch.testing.assert_close(fast, slow)
    assert torch.isfinite(fast).all()


def test_residual_base_is_cached_and_cleared_on_load() -> None:
    import pickle

    model = _build().eval()
    x = _x()
    y1 = model.decode(model.init_state(2), x)["data"]
    assert len(model._residual_base_cache) == 1
    y2 = model.decode(model.init_state(2), x)["data"]
    torch.testing.assert_close(y1, y2)
    assert "_residual_base_cache" not in pickle.loads(pickle.dumps(model)).__dict__
    model.load_state_dict(model.state_dict())
    assert "_residual_base_cache" not in model.__dict__


def _update_processor() -> dict:
    return {
        "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
        "num_layers": 1,
        "num_chunks": 1,
        "num_heads": 2,
        "mlp_hidden_ratio": 1.0,
        "trainable_size": 0,
        "sub_graph_edge_attributes": ["edge_length"],
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {},
        "graph_attention_backend": "pyg",
    }


def _ring_graph() -> HeteroData:
    """Toy graph whose hidden->hidden edges connect each hidden node to its ring neighbours."""
    graph = _graph()
    src = torch.tensor([0, 1, 2, 1, 2, 0, 0, 1, 2])
    dst = torch.tensor([1, 2, 0, 0, 1, 2, 0, 1, 2])
    order = torch.argsort(dst, stable=True)
    graph["hidden", "to", "hidden"].edge_index = torch.stack([src[order], dst[order]])
    graph["hidden", "to", "hidden"].edge_length = torch.rand(src.numel(), 1)
    return graph


def test_default_update_has_no_processor() -> None:
    """Without update_processor the update is the pointwise MLP and the state_dict is unchanged."""
    model = _build()
    assert getattr(model, "update_processor", None) is None
    assert not any(k.startswith(("update_in", "update_processor", "update_spread_norm")) for k in model.state_dict())
    assert model.update_mlp[0].in_features == 2 * _C


def test_update_processor_starts_as_identity_and_trains() -> None:
    model = _build(update_processor=_update_processor(), graph=_ring_graph())
    z_b = model.init_state(2)
    torch.testing.assert_close(model.assimilate(z_b, _x()), model.analysis_norm(z_b))
    torch.nn.init.normal_(model.update_mlp[-1].weight, std=0.1)
    model.decode(model.assimilate(model.init_state(2), _x()), _x())["data"].sum().backward()
    for name in ("update_in", "update_processor", "update_spread_norm", "update_mlp", "encoder"):
        grads = [p.grad for p in getattr(model, name).parameters() if p.requires_grad]
        assert any(g is not None and g.abs().sum() > 0 for g in grads), name


def test_update_processor_spreads_increments() -> None:
    """With the processor, encoder features at one hidden node change the analysis at its neighbours."""
    torch.manual_seed(2)
    model = _build(update_processor=_update_processor(), graph=_ring_graph()).eval()
    torch.nn.init.normal_(model.update_mlp[-1].weight, std=0.1)
    z_b = model.init_state(1)
    e = torch.randn(_HIDDEN, _C)
    e2 = e.clone()
    e2[0] += 5.0  # perturb hidden node 0 only
    outs = []
    for enc in (e, e2):
        model.encode = lambda *_a, enc=enc, **_k: enc
        outs.append(model.assimilate(z_b, _x(1)))
    assert not torch.allclose(outs[0][1:], outs[1][1:])


def test_update_processor_needs_hidden_edges() -> None:
    graph = _graph()
    del graph["hidden", "to", "hidden"]
    with pytest.raises(ValueError, match="hidden->hidden"):
        _build(update_processor=_update_processor(), graph=graph)


def _octahedral_graph() -> HeteroData:
    """Toy graph whose hidden nodes are an O4 grid in grid order (latitude, longitude in radians)."""
    from anemoi.models.layers.reduced_grid import ReducedGrid

    grid = ReducedGrid.octahedral(4)
    rows, positions = grid.rows_and_positions
    lat = torch.deg2rad(torch.tensor(grid.row_latitudes, dtype=torch.float64))[rows]
    lon = 2 * math.pi * positions / torch.tensor(grid.row_lengths, dtype=torch.float64)[rows]
    n_hidden = grid.num_points
    torch.manual_seed(0)
    graph = HeteroData()
    graph["data"].x = torch.rand(_GRID, 2)
    graph["hidden"].x = torch.stack([lat, lon], dim=1).float()
    for src, dst, n_src, n_dst in [
        ("data", "hidden", _GRID, n_hidden),
        ("hidden", "hidden", n_hidden, n_hidden),
        ("hidden", "data", n_hidden, _GRID),
    ]:
        dst_idx = torch.arange(max(n_src, n_dst)) % n_dst
        src_idx = torch.arange(max(n_src, n_dst)) % n_src
        order = torch.argsort(dst_idx, stable=True)
        graph[src, "to", dst].edge_index = torch.stack([src_idx[order], dst_idx[order]])
        graph[src, "to", dst].edge_length = torch.rand(src_idx.numel(), 1)
    return graph


def _neighbourhood_transformer(**overrides) -> dict:
    config = {
        "_target_": "anemoi.models.layers.processor.TransformerProcessor",
        "num_layers": 1,
        "num_chunks": 1,
        "num_heads": 1,  # rotary needs a head dimension of at least 6
        "mlp_hidden_ratio": 1.0,
        "window_size": None,
        "dropout_p": 0.0,
        "softcap": 0.0,
        "qk_norm": False,
        "trainable_size": 0,
        "sub_graph_edge_attributes": ["edge_length"],
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": {},
        "attention_implementation": "neighbourhood",
        "neighbourhood": {"grid": "octahedral", "kernel_size": [3, 5], "backend": "sdpa"},
        "rotary_embeddings": {"max_frequency": 10000, "backend": "torch"},
    }
    return config | overrides


@pytest.mark.parametrize("in_update", [False, True])
def test_neighbourhood_processor_on_octahedral_hidden_grid(in_update: bool) -> None:
    """Neighbourhood attention + rotary embeddings in the latent processor (and update processor) on O4."""
    from anemoi.models.layers.spherical_rotary import SphericalRotaryEmbedding

    model = _build(
        processor=_neighbourhood_transformer(),
        update_processor=_neighbourhood_transformer() if in_update else None,
        graph=_octahedral_graph(),
    )
    assert all(isinstance(layer.attention.rotary, SphericalRotaryEmbedding) for layer in model.processor.proc)
    if in_update:
        assert all(layer.attention.rotary is not None for layer in model.update_processor.proc)
    torch.nn.init.normal_(model.update_mlp[-1].weight, std=0.1)
    z = model.assimilate(model.init_state(2), _x())
    z = model.step(z, _x())
    y = model.decode(z, _x())["data"]
    assert y.shape == (2, 1, 1, _GRID, 3) and torch.isfinite(y).all()
    y.sum().backward()
    grads = [p.grad for p in model.processor.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_sliding_window_processor_gets_no_coordinates() -> None:
    """Without neighbourhood attention or rotary embeddings the processor is built exactly as before."""
    model = _build(
        processor=_neighbourhood_transformer(
            attention_implementation="scaled_dot_product_attention",
            neighbourhood=None,
            rotary_embeddings=None,
            window_size=2,
        ),
        graph=_octahedral_graph(),
    )
    assert all(layer.attention.rotary is None for layer in model.processor.proc)
    assert model.processor.bands is None


def test_variable_mask_reads_missing_from_nans() -> None:
    """With variable_mask a NaN and an observed 0.0 assimilate differently; without, identically."""
    for variable_mask in (False, True):
        torch.manual_seed(3)
        model = _build(variable_mask=variable_mask).eval()
        torch.nn.init.normal_(model.update_mlp[-1].weight, std=0.1)
        x_nan = _x(1)
        x_nan["data"][..., :3, 0] = float("nan")  # obs a missing on cells 0-2
        x_zero = {"data": torch.nan_to_num(x_nan["data"], nan=0.0)}
        z_b = model.init_state(1)
        same = torch.equal(model.assimilate(z_b, x_nan), model.assimilate(z_b, x_zero))
        assert same != variable_mask


def test_variable_mask_cycle_with_nans() -> None:
    """init / assimilate / step / decode with NaNs in the input window and in a DA-cycle time."""
    model = _build(variable_mask=True)
    assert model.input_group_embeddings["data"].variable_mask
    torch.nn.init.normal_(model.update_mlp[-1].weight, std=0.1)  # zero-init U passes no gradient upstream
    xs = []
    for _ in range(3):
        x = _x()
        x["data"][torch.rand(x["data"].shape) < 0.3] = float("nan")
        xs.append(x)
    z = model.assimilate(model.init_state(2), xs[0])
    z = model.assimilate(model.step(z, xs[1]), xs[1])
    y = model.decode(model.step(z, xs[2]), xs[2])["data"]
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert model.input_group_embeddings["data"].w1.grad.abs().sum() > 0
