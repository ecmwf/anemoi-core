# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests of the temporal modifier on a stand-in graph model with the layers and attributes it reads.

The stand-in has the real layer paths and layouts of ``AnemoiModelEncProcDec`` (encoder embedding, decoder
embedding of the target features, output extractor) but no graph and no forward pass; the layers are applied
to hand-built inputs. A real model is covered by the integration test.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from anemoi.training.checkpoint.base import CheckpointContext
from anemoi.training.checkpoint.exceptions import CheckpointConfigError, CheckpointValidationError
from anemoi.training.checkpoint.modifiers.temporal import TemporalModifier

V_PROG, V_FORCE, V_DIAG = 2, 1, 1
V_IN = V_PROG + V_FORCE
V_OUT = V_PROG + V_DIAG
COORDS, TRAINABLE = 4, 2
HIDDEN, EMBEDDED = 5, 6
FEATURES = ("forcings", "target_forcings", "prognostics", "coordinates", "trainable_parameters")


class AnemoiModelEncProcDec(nn.Module):
    """Stand-in graph model (the modifier checks the class name)."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        strategy: str = "sequential",
        datasets: tuple[str, ...] = ("a",),
        features: tuple[str, ...] = FEATURES,
        static: bool = True,
        mlp_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.datasets = list(datasets)
        self.n_step_input = dict.fromkeys(datasets, n_in)
        self.n_step_output = dict.fromkeys(datasets, n_out)
        self.num_input_channels = dict.fromkeys(datasets, V_IN)
        self.num_input_channels_forcings = dict.fromkeys(datasets, V_FORCE)
        self.num_input_channels_prognostic = dict.fromkeys(datasets, V_PROG)
        self.num_output_channels = dict.fromkeys(datasets, V_OUT)
        self.is_dataset_static = dict.fromkeys(datasets, static)
        # as in the real model, only the first source of a concat_channels encoder carries the coordinates
        self.input_dim = {
            d: n_in * V_IN + TRAINABLE + (COORDS if (strategy != "concat_channels" or i == 0) else 0)
            for i, d in enumerate(datasets)
        }
        self.encoder2datasets = {"enc": self.datasets}
        self.dataset2encoder = dict.fromkeys(datasets, "enc")
        self.encoder_fusing_strategy = {"enc": strategy}
        self.decoder2datasets = {"dec": self.datasets}
        self.dataset2decoder = dict.fromkeys(datasets, "dec")
        self.encoder_src_latent_dim = {}

        encoder_input = self.encoded_input_dim(datasets[0])
        self.encoder_src_projection = nn.ModuleDict()
        self.encoder = nn.ModuleDict()
        if strategy == "sequential":
            self.encoder_src_projection["enc"] = nn.ModuleDict(
                {d: nn.Linear(self.input_dim[d], EMBEDDED) for d in datasets},
            )
            self.encoder["enc"] = nn.Module()
            self.encoder["enc"].emb_nodes_src = nn.Linear(EMBEDDED, HIDDEN)
        else:
            self.encoder["enc"] = nn.Module()
            embedding = nn.Linear(encoder_input, HIDDEN)
            self.encoder["enc"].emb_nodes_src = nn.Sequential(embedding, nn.GELU()) if mlp_embedding else embedding

        widths = {
            "forcings": n_in * V_FORCE,
            "target_forcings": n_out * V_FORCE,
            "prognostics": n_in * V_PROG,
            "coordinates": COORDS,
            "trainable_parameters": TRAINABLE,
            "encoded_data": encoder_input,
        }
        self.decoders_target_input = {
            "dec": SimpleNamespace(features=[SimpleNamespace(name=n, dim=widths[n]) for n in features]),
        }
        decoder = nn.Module()
        decoder.emb_nodes_dst = nn.Linear(sum(widths[n] for n in features), HIDDEN)
        decoder.node_data_extractor = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, n_out * V_OUT))
        self.decoder = nn.ModuleDict({"dec": decoder})

    def encoded_input_dim(self, dataset: str) -> int:
        if self.encoder_fusing_strategy["enc"] == "concat_channels":
            return sum(self.input_dim[d] for d in self.datasets)
        return self.input_dim[dataset]

    def _encoder_projects_sources(self, encoder: str) -> bool:
        return self.encoder_fusing_strategy[encoder] == "sequential"


class LightningLike(nn.Module):
    """``context.model``: the graph model sits at ``model.model``."""

    def __init__(self, graph: nn.Module) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.model = graph


def _build(n_in: int, n_out: int, **kwargs) -> LightningLike:
    return LightningLike(AnemoiModelEncProcDec(n_in, n_out, **kwargs))


def _context(new: nn.Module, old: nn.Module, **metadata) -> CheckpointContext:
    return CheckpointContext(model=new, checkpoint_data={"state_dict": old.state_dict()}, metadata=dict(metadata))


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _graph(model: LightningLike) -> AnemoiModelEncProcDec:
    return model.model.model


# --------------------------------------------------------------------------- the transfer itself


def test_sequential_encoder_zero_transfer_keeps_the_outputs_of_the_kept_steps() -> None:
    old, new = _build(2, 1), _build(3, 2)
    context = _context(new, old)

    TemporalModifier(input_times=["a", "k", "k"], output_times=["k", "a"]).process(context)

    n = 7
    # encoder embedding: [steps (V_IN each) | coordinates and trainable]; the added step is the oldest
    x_old = torch.randn(n, 2 * V_IN + COORDS + TRAINABLE)
    x_new = torch.cat([torch.randn(n, V_IN), x_old], dim=1)
    torch.testing.assert_close(
        _graph(new).encoder_src_projection["enc"]["a"](x_new),
        _graph(old).encoder_src_projection["enc"]["a"](x_old),
    )

    # decoder embedding: forcings (in) | target forcings (out) | prognostics (in) | coordinates | trainable
    f, tf, p, rest = 2 * V_FORCE, V_FORCE, 2 * V_PROG, COORDS + TRAINABLE
    d_old = torch.randn(n, f + tf + p + rest)
    xf, xtf, xp, xrest = d_old.split([f, tf, p, rest], dim=1)
    d_new = torch.cat(
        [
            torch.cat([torch.randn(n, V_FORCE), xf], dim=1),  # added oldest forcing step
            torch.cat([xtf, torch.randn(n, V_FORCE)], dim=1),  # added later output step
            torch.cat([torch.randn(n, V_PROG), xp], dim=1),
            xrest,
        ],
        dim=1,
    )
    torch.testing.assert_close(
        _graph(new).decoder["dec"].emb_nodes_dst(d_new),
        _graph(old).decoder["dec"].emb_nodes_dst(d_old),
    )

    # output extractor: the first output step is the old one, the added one starts at zero
    h = torch.randn(n, HIDDEN)
    y_old = _graph(old).decoder["dec"].node_data_extractor[1](h)
    y_new = _graph(new).decoder["dec"].node_data_extractor[1](h)
    torch.testing.assert_close(y_new[:, :V_OUT], y_old)
    assert torch.count_nonzero(y_new[:, V_OUT:]) == 0


@pytest.mark.parametrize("strategy", ["none", "concat_channels"])
def test_mapper_embedding_encoders_follow_their_input_layout(strategy: str) -> None:
    datasets = ("a", "b") if strategy == "concat_channels" else ("a",)
    old = _build(2, 1, strategy=strategy, datasets=datasets)
    new = _build(3, 1, strategy=strategy, datasets=datasets)

    TemporalModifier(input_times=["a", "k", "k"]).process(_context(new, old))

    n = 5
    # one block per dataset, in order: its steps, then its fixed rest (coordinates only on the first)
    parts_old, parts_new = [], []
    for dataset in datasets:
        rest = TRAINABLE + (COORDS if dataset == datasets[0] or strategy != "concat_channels" else 0)
        steps = torch.randn(n, 2 * V_IN)
        fixed = torch.randn(n, rest)
        parts_old.append(torch.cat([steps, fixed], dim=1))
        parts_new.append(torch.cat([torch.randn(n, V_IN), steps, fixed], dim=1))
    torch.testing.assert_close(
        _graph(new).encoder["enc"].emb_nodes_src(torch.cat(parts_new, dim=1)),
        _graph(old).encoder["enc"].emb_nodes_src(torch.cat(parts_old, dim=1)),
    )


def test_dropping_an_input_step_matches_the_old_model_with_that_step_zeroed() -> None:
    old, new = _build(3, 1), _build(2, 1)

    TemporalModifier(input_times=["d", "k", "k"]).process(_context(new, old))

    n = 5
    steps = torch.randn(n, 3 * V_IN)
    fixed = torch.randn(n, COORDS + TRAINABLE)
    zeroed = steps.clone()
    zeroed[:, :V_IN] = 0.0
    torch.testing.assert_close(
        _graph(new).encoder_src_projection["enc"]["a"](torch.cat([steps[:, V_IN:], fixed], dim=1)),
        _graph(old).encoder_src_projection["enc"]["a"](torch.cat([zeroed, fixed], dim=1)),
    )


def test_an_axis_without_tokens_is_copied_unchanged() -> None:
    old, new = _build(2, 2), _build(3, 2)

    TemporalModifier(input_times=["a", "k", "k"]).process(_context(new, old))

    old_extractor = _graph(old).decoder["dec"].node_data_extractor[1]
    new_extractor = _graph(new).decoder["dec"].node_data_extractor[1]
    assert torch.equal(new_extractor.weight, old_extractor.weight)
    assert torch.equal(new_extractor.bias, old_extractor.bias)


def test_the_biases_and_the_other_weights_are_not_touched() -> None:
    old, new = _build(2, 1), _build(3, 2)
    context = _context(new, old)
    layer_norm = _graph(new).decoder["dec"].node_data_extractor[0].weight.detach().clone()
    mapper_weight = _graph(new).encoder["enc"].emb_nodes_src.weight.detach().clone()

    TemporalModifier(input_times=["a", "k", "k"], output_times=["k", "a"]).process(context)

    assert torch.equal(
        _graph(new).encoder_src_projection["enc"]["a"].bias,
        _graph(old).encoder_src_projection["enc"]["a"].bias,
    )
    assert torch.equal(_graph(new).decoder["dec"].emb_nodes_dst.bias, _graph(old).decoder["dec"].emb_nodes_dst.bias)
    assert torch.equal(_graph(new).decoder["dec"].node_data_extractor[0].weight, layer_norm)
    assert torch.equal(_graph(new).encoder["enc"].emb_nodes_src.weight, mapper_weight)


def test_the_parameters_are_updated_in_place() -> None:
    old, new = _build(2, 1), _build(3, 1)
    parameter = _graph(new).decoder["dec"].emb_nodes_dst.weight
    parameter.requires_grad_(False)

    TemporalModifier(input_times=["a", "k", "k"]).process(_context(new, old))

    assert _graph(new).decoder["dec"].emb_nodes_dst.weight is parameter
    assert not parameter.requires_grad


def test_encoded_data_feature_follows_the_encoder_input() -> None:
    features = (*FEATURES, "encoded_data")
    old = _build(2, 1, strategy="none", features=features)
    new = _build(3, 1, strategy="none", features=features)

    TemporalModifier(input_times=["a", "k", "k"]).process(_context(new, old))

    n = 4
    enc_steps, enc_fixed = torch.randn(n, 2 * V_IN), torch.randn(n, COORDS + TRAINABLE)
    other_dims = [2 * V_FORCE, V_FORCE, 2 * V_PROG, COORDS + TRAINABLE]
    f, tf, p, rest = (torch.randn(n, w) for w in other_dims)
    d_old = torch.cat([f, tf, p, rest, enc_steps, enc_fixed], dim=1)
    d_new = torch.cat(
        [
            torch.cat([torch.randn(n, V_FORCE), f], dim=1),
            tf,
            torch.cat([torch.randn(n, V_PROG), p], dim=1),
            rest,
            torch.cat([torch.randn(n, V_IN), enc_steps], dim=1),
            enc_fixed,
        ],
        dim=1,
    )
    torch.testing.assert_close(
        _graph(new).decoder["dec"].emb_nodes_dst(d_new),
        _graph(old).decoder["dec"].emb_nodes_dst(d_old),
    )


def test_a_latent_encoded_data_feature_is_not_time_dependent() -> None:
    features = (*FEATURES, "encoded_data")
    old = _build(2, 1, strategy="none", features=features)
    new = _build(3, 1, strategy="none", features=features)
    for model in (old, new):
        _graph(model).encoder_src_latent_dim = {"enc": 3}
        _graph(model)._encoder_projects_sources = lambda _encoder: False
        _graph(model).decoders_target_input["dec"].features[-1].dim = 3
    # the decoder embedding of a latent encoder: fixed block of 3 instead of the encoder input
    for model, steps in ((old, 2), (new, 3)):
        decoder = _graph(model).decoder["dec"]
        width = steps * V_FORCE + V_FORCE * 1 + steps * V_PROG + COORDS + TRAINABLE + 3
        decoder.emb_nodes_dst = nn.Linear(width, HIDDEN)

    TemporalModifier(input_times=["a", "k", "k"]).process(_context(new, old))

    # the last 3 columns (the latent) are copied as they are
    assert torch.equal(
        _graph(new).decoder["dec"].emb_nodes_dst.weight[:, -3:],
        _graph(old).decoder["dec"].emb_nodes_dst.weight[:, -3:],
    )


# --------------------------------------------------------------------------- metadata


def test_metadata_records_the_transfer_and_clears_the_recovered_skipped_params() -> None:
    old, new = _build(2, 1), _build(3, 2)
    recovered = "model.model.decoder.dec.emb_nodes_dst.weight"
    context = _context(
        new,
        old,
        skipped_params={recovered: "Shape mismatch", "model.model.other.weight": "Shape mismatch"},
        transferred_params=[],
    )

    TemporalModifier(input_times=["a", "k", "k"], output_times=["k", "a"], init="zero").process(context)

    assert context.metadata["skipped_params"] == {"model.model.other.weight": "Shape mismatch"}
    assert recovered in context.metadata["transferred_params"]
    (entry,) = context.metadata["modifiers_applied"]
    assert entry["type"] == "temporal"
    assert entry["init"] == "zero"
    assert entry["datasets"] == ["a"]
    assert recovered.removesuffix(".weight") in entry["layers"]
    extractor = entry["layers"]["model.model.decoder.dec.node_data_extractor.1"]
    assert extractor["output:a"] == {"tokens": ["keep", "add"], "old": 1, "new": 2, "kept": 1, "added": 1, "dropped": 0}


# --------------------------------------------------------------------------- refusals


def test_without_tokens_the_stage_does_nothing() -> None:
    new = _build(3, 1)
    context = CheckpointContext(model=new)
    before = {key: value.clone() for key, value in new.state_dict().items()}

    assert TemporalModifier().process(context) is context

    assert "modifiers_applied" not in context.metadata
    assert all(torch.equal(value, before[key]) for key, value in new.state_dict().items())


def test_the_constructor_checks_tokens_and_init() -> None:
    with pytest.raises(CheckpointConfigError, match="unknown token"):
        TemporalModifier(input_times=["x"])
    with pytest.raises(CheckpointConfigError, match="init"):
        TemporalModifier(input_times=["k"], init="ones")


def test_tokens_must_match_the_steps_of_the_new_model() -> None:
    old, new = _build(2, 1), _build(3, 1)
    with pytest.raises(CheckpointConfigError, match="leaves 2 input step"):
        TemporalModifier(input_times=["k", "k"]).process(_context(new, old))


def test_a_checkpoint_that_does_not_fit_the_tokens_changes_nothing() -> None:
    # the tokens say one output step before, the checkpoint has two: the decoder fails after the encoder fitted
    old, new = _build(2, 2), _build(3, 2)
    before = {key: value.clone() for key, value in new.state_dict().items()}

    with pytest.raises(CheckpointValidationError, match="plan implies"):
        TemporalModifier(input_times=["a", "k", "k"], output_times=["k", "a"]).process(_context(new, old))

    assert all(torch.equal(value, before[key]) for key, value in new.state_dict().items())


def test_a_missing_layer_is_an_error_when_strict_and_skipped_otherwise() -> None:
    old, new = _build(2, 1), _build(3, 1)
    state = {k: v for k, v in old.state_dict().items() if "emb_nodes_dst" not in k}
    context = CheckpointContext(model=new, checkpoint_data={"state_dict": state})
    with pytest.raises(CheckpointValidationError, match="emb_nodes_dst"):
        TemporalModifier(input_times=["a", "k", "k"]).process(context)

    before = _graph(new).decoder["dec"].emb_nodes_dst.weight.detach().clone()
    context = CheckpointContext(model=new, checkpoint_data={"state_dict": state})
    TemporalModifier(input_times=["a", "k", "k"], strict=False).process(context)
    assert torch.equal(_graph(new).decoder["dec"].emb_nodes_dst.weight, before)
    assert "model.model.encoder_src_projection.enc.a" in context.metadata["modifiers_applied"][0]["layers"]


def test_nothing_rebuilt_is_an_error_even_when_not_strict() -> None:
    new = _build(3, 1)
    context = CheckpointContext(model=new, checkpoint_data={"state_dict": {"unrelated": torch.zeros(1)}})
    with pytest.raises(CheckpointConfigError, match="nothing was transferred"):
        TemporalModifier(input_times=["a", "k", "k"], strict=False).process(context)


def test_no_model_or_no_checkpoint_data_is_refused() -> None:
    with pytest.raises(CheckpointConfigError, match=r"context\.model is None"):
        TemporalModifier(input_times=["k"]).process(CheckpointContext(checkpoint_data={}))
    with pytest.raises(CheckpointConfigError, match="no checkpoint data"):
        TemporalModifier(input_times=["k"]).process(CheckpointContext(model=_build(1, 1)))


def test_unsupported_models_are_refused() -> None:
    old = _build(2, 1)
    # tabular datasets
    tabular = _build(3, 1, static=False)
    with pytest.raises(CheckpointConfigError, match="tabular"):
        TemporalModifier(input_times=["a", "k", "k"]).process(_context(tabular, old))
    # another model class
    other = _build(3, 1)
    _graph(other).__class__ = type("AnemoiEnsModelEncProcDec", (AnemoiModelEncProcDec,), {})
    with pytest.raises(CheckpointConfigError, match="AnemoiEnsModelEncProcDec"):
        TemporalModifier(input_times=["a", "k", "k"]).process(_context(other, old))
    # an MLP embedding
    mlp_old, mlp_new = (
        _build(2, 1, strategy="none", mlp_embedding=True),
        _build(3, 1, strategy="none", mlp_embedding=True),
    )
    with pytest.raises(CheckpointConfigError, match="not a linear layer"):
        TemporalModifier(input_times=["a", "k", "k"]).process(_context(mlp_new, mlp_old))
    # no graph model
    with pytest.raises(CheckpointConfigError, match="no graph model"):
        TemporalModifier(input_times=["a", "k", "k"]).process(_context(nn.Linear(2, 2), old))


def test_a_shared_encoder_needs_all_its_datasets() -> None:
    old, new = _build(2, 1, datasets=("a", "b")), _build(3, 1, datasets=("a", "b"))
    with pytest.raises(CheckpointConfigError, match="shared with"):
        TemporalModifier(input_times=["a", "k", "k"], datasets=["a"]).process(_context(new, old))
    with pytest.raises(CheckpointConfigError, match="unknown datasets"):
        TemporalModifier(input_times=["a", "k", "k"], datasets=["z"]).process(_context(new, old))

    TemporalModifier(input_times=["a", "k", "k"], datasets=["a", "b"]).process(_context(new, old))


def test_a_model_given_as_the_graph_model_itself_is_accepted() -> None:
    old, new = AnemoiModelEncProcDec(2, 1), AnemoiModelEncProcDec(3, 1)
    context = CheckpointContext(model=new, checkpoint_data={"state_dict": old.state_dict()})
    TemporalModifier(input_times=["a", "k", "k"]).process(context)
    assert "encoder_src_projection.enc.a" in context.metadata["modifiers_applied"][0]["layers"]
