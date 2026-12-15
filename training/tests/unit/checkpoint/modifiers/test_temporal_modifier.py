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

import datetime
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
        residual: bool = False,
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
        if residual:
            self.residual = nn.ModuleDict({d: nn.Identity() for d in datasets})
        # the prognostic variables come first in the output
        self._internal_output_idx = {d: list(range(V_PROG)) for d in datasets}

    def encoded_input_dim(self, dataset: str) -> int:
        if self.encoder_fusing_strategy["enc"] == "concat_channels":
            return sum(self.input_dim[d] for d in self.datasets)
        return self.input_dim[dataset]

    def _encoder_projects_sources(self, encoder: str) -> bool:
        return self.encoder_fusing_strategy[encoder] == "sequential"


def _hours(*values: int) -> list[datetime.timedelta]:
    return [datetime.timedelta(hours=v) for v in values]


def _forecaster_offsets(
    n_in: int,
    n_out: int,
    timestep: int = 6,
) -> tuple[list[datetime.timedelta], list[datetime.timedelta]]:
    """The offsets of a ``Forecaster``: inputs ``..., -timestep, 0``, outputs ``timestep, 2 * timestep, ...``."""
    return _hours(*(-timestep * (n_in - 1 - i) for i in range(n_in))), _hours(
        *(timestep * (i + 1) for i in range(n_out)),
    )


class LightningLike(nn.Module):
    """``context.model``: the graph model sits at ``model.model``, the task at ``model.task``."""

    def __init__(self, graph: nn.Module, input_offsets: list, output_offsets: list, task_config: dict) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.model = graph
        self.task = SimpleNamespace(
            get_input_offsets=lambda: list(input_offsets),
            get_output_offsets=lambda: list(output_offsets),
        )
        self.task_config = task_config


def _build(
    n_in: int,
    n_out: int,
    input_offsets: list | None = None,
    output_offsets: list | None = None,
    **kwargs,
) -> LightningLike:
    """A model with the offsets of a ``Forecaster`` (6H steps) unless others are given."""
    if input_offsets is None and output_offsets is None:
        input_offsets, output_offsets = _forecaster_offsets(n_in, n_out)
        task_config = {
            "_target_": "anemoi.training.tasks.Forecaster",
            "multistep_input": n_in,
            "multistep_output": n_out,
            "timestep": "6H",
        }
    else:
        task_config = {
            "_target_": "anemoi.training.tasks.OffsetForecaster",
            "input_offsets": [f"{o // datetime.timedelta(hours=1)}H" for o in input_offsets],
            "output_offsets": [f"{o // datetime.timedelta(hours=1)}H" for o in output_offsets],
        }
    return LightningLike(AnemoiModelEncProcDec(n_in, n_out, **kwargs), input_offsets, output_offsets, task_config)


def _checkpoint(old: LightningLike, state: dict | None = None, config: dict | None = None) -> dict:
    """Checkpoint data of ``old``: its weights and the task config that Lightning saved with it."""
    return {
        "state_dict": old.state_dict() if state is None else state,
        "hyper_parameters": {"config": {"task": old.task_config} if config is None else config},
    }


def _context(new: nn.Module, old: LightningLike, **metadata) -> CheckpointContext:
    return CheckpointContext(model=new, checkpoint_data=_checkpoint(old), metadata=dict(metadata))


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _graph(model: LightningLike) -> AnemoiModelEncProcDec:
    return model.model.model


# --------------------------------------------------------------------------- the transfer itself


def test_sequential_encoder_zero_transfer_keeps_the_outputs_of_the_kept_steps() -> None:
    old, new = _build(2, 1), _build(3, 2)
    context = _context(new, old)

    TemporalModifier().process(context)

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

    TemporalModifier().process(_context(new, old))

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

    TemporalModifier().process(_context(new, old))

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

    TemporalModifier().process(_context(new, old))

    old_extractor = _graph(old).decoder["dec"].node_data_extractor[1]
    new_extractor = _graph(new).decoder["dec"].node_data_extractor[1]
    assert torch.equal(new_extractor.weight, old_extractor.weight)
    assert torch.equal(new_extractor.bias, old_extractor.bias)


def test_the_biases_and_the_other_weights_are_not_touched() -> None:
    old, new = _build(2, 1), _build(3, 2)
    context = _context(new, old)
    layer_norm = _graph(new).decoder["dec"].node_data_extractor[0].weight.detach().clone()
    mapper_weight = _graph(new).encoder["enc"].emb_nodes_src.weight.detach().clone()

    TemporalModifier().process(context)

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

    TemporalModifier().process(_context(new, old))

    assert _graph(new).decoder["dec"].emb_nodes_dst.weight is parameter
    assert not parameter.requires_grad


def test_encoded_data_feature_follows_the_encoder_input() -> None:
    features = (*FEATURES, "encoded_data")
    old = _build(2, 1, strategy="none", features=features)
    new = _build(3, 1, strategy="none", features=features)

    TemporalModifier().process(_context(new, old))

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

    TemporalModifier().process(_context(new, old))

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

    TemporalModifier(init="zero").process(context)

    assert context.metadata["skipped_params"] == {"model.model.other.weight": "Shape mismatch"}
    assert recovered in context.metadata["transferred_params"]
    (entry,) = context.metadata["modifiers_applied"]
    assert entry == {
        "type": "temporal",
        "init": "zero",
        "offsets_source": "hyper_parameters.config.task",
        "input_offsets": {"old": ["-6h", "0h"], "new": ["-12h", "-6h", "0h"]},
        "output_offsets": {"old": ["6h"], "new": ["6h", "12h"]},
        "datasets": ["a"],
        "layers": [
            "model.model.encoder_src_projection.enc.a",
            "model.model.decoder.dec.emb_nodes_dst",
            "model.model.decoder.dec.node_data_extractor.1",
        ],
    }


# --------------------------------------------------------------------------- refusals


def test_the_same_offsets_copy_the_layers_and_still_check_the_shapes() -> None:
    old, new = _build(2, 1), _build(2, 1)
    TemporalModifier().process(_context(new, old))
    assert torch.equal(_graph(new).decoder["dec"].emb_nodes_dst.weight, _graph(old).decoder["dec"].emb_nodes_dst.weight)

    # offsets that claim another number of steps than the checkpoint has are refused, not ignored
    with pytest.raises(CheckpointValidationError, match="plan implies"):
        TemporalModifier(old_input_offsets=["-12H", "-6H", "0H"]).process(_context(new, old))


def test_the_constructor_checks_the_offsets_and_init() -> None:
    with pytest.raises(CheckpointConfigError, match="not a duration"):
        TemporalModifier(old_input_offsets=["x"])
    with pytest.raises(CheckpointConfigError, match="repeated"):
        TemporalModifier(old_output_offsets=["6H", "6H"])
    with pytest.raises(CheckpointConfigError, match="init"):
        TemporalModifier(init="ones")


def test_the_task_must_have_the_steps_of_the_new_model() -> None:
    old, new = _build(2, 1), _build(3, 1)
    new.task.get_input_offsets = lambda: _hours(-6, 0)  # the task says two input steps, the model has three
    with pytest.raises(CheckpointConfigError, match="2 input offset"):
        TemporalModifier().process(_context(new, old))


def test_a_checkpoint_that_does_not_fit_its_offsets_changes_nothing() -> None:
    # the config of the checkpoint says one output step, its weights have two: the decoder fails after the encoder
    old, new = _build(2, 2), _build(3, 2)
    wrong = {"task": {"multistep_input": 2, "multistep_output": 1, "timestep": "6H"}}
    before = {key: value.clone() for key, value in new.state_dict().items()}
    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(old, config=wrong))

    with pytest.raises(CheckpointValidationError, match="plan implies"):
        TemporalModifier().process(context)

    assert all(torch.equal(value, before[key]) for key, value in new.state_dict().items())


# --------------------------------------------------------------------------- the offsets


def test_the_offsets_follow_the_time_not_the_position() -> None:
    # the model that predicted +3h and +6h to the hourly one: the common steps are not in the same position
    old = _build(1, 2, input_offsets=_hours(0), output_offsets=_hours(3, 6))
    new = _build(1, 6, input_offsets=_hours(0), output_offsets=_hours(1, 2, 3, 4, 5, 6))

    TemporalModifier().process(_context(new, old))

    h = torch.randn(4, HIDDEN)
    y_old = _graph(old).decoder["dec"].node_data_extractor[1](h).reshape(4, 2, V_OUT)
    y_new = _graph(new).decoder["dec"].node_data_extractor[1](h).reshape(4, 6, V_OUT)
    torch.testing.assert_close(y_new[:, 2], y_old[:, 0])  # +3h
    torch.testing.assert_close(y_new[:, 5], y_old[:, 1])  # +6h
    for added in (0, 1, 3, 4):
        assert torch.count_nonzero(y_new[:, added]) == 0


def test_nearest_starts_the_added_steps_from_the_nearest_old_step_in_time() -> None:
    old = _build(1, 2, input_offsets=_hours(0), output_offsets=_hours(3, 6))
    new = _build(1, 6, input_offsets=_hours(0), output_offsets=_hours(1, 2, 3, 4, 5, 6))

    TemporalModifier(init="nearest").process(_context(new, old))

    h = torch.randn(4, HIDDEN)
    y_old = _graph(old).decoder["dec"].node_data_extractor[1](h).reshape(4, 2, V_OUT)
    y_new = _graph(new).decoder["dec"].node_data_extractor[1](h).reshape(4, 6, V_OUT)
    for slot, old_slot in enumerate([0, 0, 0, 0, 1, 1]):  # +4h is closer to +3h, +5h to +6h
        torch.testing.assert_close(y_new[:, slot], y_old[:, old_slot])


def test_a_forecaster_with_another_timestep_matches_the_common_offsets() -> None:
    # 6H steps to 3H steps: the inputs share 0H only, the output +6H of the old model is the second new output
    old = _build(2, 1)
    new = _build(2, 2, input_offsets=_hours(-3, 0), output_offsets=_hours(3, 6))

    TemporalModifier(init="nearest").process(_context(new, old))

    h = torch.randn(4, HIDDEN)
    y_old = _graph(old).decoder["dec"].node_data_extractor[1](h)
    y_new = _graph(new).decoder["dec"].node_data_extractor[1](h).reshape(4, 2, V_OUT)
    torch.testing.assert_close(y_new[:, 1], y_old)  # +6h
    torch.testing.assert_close(y_new[:, 0], y_old)  # +3h: the nearest old step in time is +6h


def test_new_lead_times_with_nothing_in_common_are_allowed() -> None:
    old = _build(1, 1, input_offsets=_hours(0), output_offsets=_hours(6))
    new = _build(1, 1, input_offsets=_hours(0), output_offsets=_hours(1))
    TemporalModifier().process(_context(new, old))  # zero rows: the residual alone
    assert torch.count_nonzero(_graph(new).decoder["dec"].node_data_extractor[1].weight) == 0

    new = _build(1, 1, input_offsets=_hours(0), output_offsets=_hours(1))
    TemporalModifier(init="nearest").process(_context(new, old))  # +1h starts from the old +6h step
    assert torch.equal(
        _graph(new).decoder["dec"].node_data_extractor[1].weight,
        _graph(old).decoder["dec"].node_data_extractor[1].weight,
    )


def test_input_offsets_with_nothing_in_common_are_refused() -> None:
    old = _build(1, 1, input_offsets=_hours(0), output_offsets=_hours(6))
    new = _build(1, 1, input_offsets=_hours(-1), output_offsets=_hours(6))
    with pytest.raises(CheckpointConfigError, match="none in common"):
        TemporalModifier(old_input_offsets=["0H"], old_output_offsets=["6H"]).process(_context(new, old))


def _extractor_rows(model: LightningLike, n_out: int) -> torch.Tensor:
    weight = _graph(model).decoder["dec"].node_data_extractor[1].weight
    return weight.detach().reshape(n_out, V_OUT, -1)


def test_prognostic_outputs_with_a_residual_start_from_t0() -> None:
    old = _build(1, 1, input_offsets=_hours(0), output_offsets=_hours(6), residual=True)
    new = _build(1, 2, input_offsets=_hours(0), output_offsets=_hours(3, 6), residual=True)

    TemporalModifier(init="interpolate").process(_context(new, old))

    old_rows, new_rows = _extractor_rows(old, 1), _extractor_rows(new, 2)
    torch.testing.assert_close(new_rows[1], old_rows[0])  # +6h, kept
    torch.testing.assert_close(new_rows[0, :V_PROG], 0.5 * old_rows[0, :V_PROG])  # halfway from t0
    torch.testing.assert_close(new_rows[0, V_PROG:], old_rows[0, V_PROG:])  # diagnostic: no t0 point


def test_no_t0_point_without_a_residual_or_with_a_matching_one() -> None:
    offsets = {"input_offsets": _hours(0), "output_offsets": _hours(6)}
    for residual, matching in ((False, False), (True, True)):
        old = _build(1, 1, **offsets, residual=residual)
        new = _build(1, 2, input_offsets=_hours(0), output_offsets=_hours(3, 6), residual=residual)
        if matching:
            _graph(new).residual["a"].pairs_output_steps = True

        TemporalModifier(init="interpolate").process(_context(new, old))

        torch.testing.assert_close(_extractor_rows(new, 2)[0], _extractor_rows(old, 1)[0])


def test_a_shared_decoder_with_different_prognostic_outputs_is_refused() -> None:
    kwargs = {"datasets": ("a", "b"), "residual": True}
    old, new = _build(2, 1, **kwargs), _build(3, 1, **kwargs)
    _graph(new)._internal_output_idx["b"] = [0]
    with pytest.raises(CheckpointConfigError, match="differ in their prognostic outputs"):
        TemporalModifier().process(_context(new, old))


def test_the_offsets_of_the_checkpoint_can_be_the_explicit_offsets_of_an_offset_forecaster() -> None:
    old = _build(2, 1, input_offsets=_hours(-6, 0), output_offsets=_hours(6))
    new = _build(3, 1)
    assert old.task_config["_target_"].endswith("OffsetForecaster")
    context = _context(new, old)

    TemporalModifier().process(context)

    assert context.metadata["modifiers_applied"][0]["layers"]
    assert (
        _graph(new).decoder["dec"].emb_nodes_dst.weight.shape[1]
        > _graph(old).decoder["dec"].emb_nodes_dst.weight.shape[1]
    )


def test_the_offsets_of_an_older_checkpoint_come_from_its_training_config() -> None:
    old, new = _build(2, 1), _build(3, 1)
    legacy = {"training": {"multistep_input": 2}, "data": {"timestep": "6h"}}
    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(old, config=legacy))

    TemporalModifier().process(context)

    entry = context.metadata["modifiers_applied"][0]
    assert entry["layers"]
    assert entry["offsets_source"] == "hyper_parameters.config.training"


def test_the_offsets_of_the_checkpoint_can_be_given() -> None:
    old, new = _build(2, 1), _build(3, 1)
    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(old, config={}))
    with pytest.raises(CheckpointConfigError, match="old_input_offsets"):
        TemporalModifier().process(context)

    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(old, config={}))
    TemporalModifier(old_input_offsets=["-6H", "0H"], old_output_offsets=["6H"]).process(context)
    entry = context.metadata["modifiers_applied"][0]
    assert entry["offsets_source"] == "options"
    assert entry["input_offsets"]["old"] == ["-6h", "0h"]


def test_one_given_axis_overrides_the_checkpoint_and_the_other_is_read() -> None:
    old, new = _build(2, 1), _build(3, 1)
    wrong = {"task": {"multistep_input": 5, "multistep_output": 1, "timestep": "6H"}}
    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(old, config=wrong))

    TemporalModifier(old_input_offsets=["-6H", "0H"]).process(context)

    entry = context.metadata["modifiers_applied"][0]
    assert entry["layers"]
    assert entry["offsets_source"] == "hyper_parameters.config.task and old_input_offsets"


def test_a_model_without_a_task_is_refused() -> None:
    old, new = _build(2, 1), _build(3, 1)
    del new.task
    with pytest.raises(CheckpointConfigError, match="no task"):
        TemporalModifier().process(_context(new, old))


def test_a_missing_layer_is_an_error_when_strict_and_skipped_otherwise() -> None:
    old, new = _build(2, 1), _build(3, 1)
    state = {k: v for k, v in old.state_dict().items() if "emb_nodes_dst" not in k}
    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(old, state))
    with pytest.raises(CheckpointValidationError, match="emb_nodes_dst"):
        TemporalModifier().process(context)

    before = _graph(new).decoder["dec"].emb_nodes_dst.weight.detach().clone()
    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(old, state))
    TemporalModifier(strict=False).process(context)
    assert torch.equal(_graph(new).decoder["dec"].emb_nodes_dst.weight, before)
    assert "model.model.encoder_src_projection.enc.a" in context.metadata["modifiers_applied"][0]["layers"]


def test_nothing_rebuilt_is_an_error_even_when_not_strict() -> None:
    new = _build(3, 1)
    context = CheckpointContext(model=new, checkpoint_data=_checkpoint(_build(2, 1), {"unrelated": torch.zeros(1)}))
    with pytest.raises(CheckpointConfigError, match="nothing was transferred"):
        TemporalModifier(strict=False).process(context)


def test_no_model_or_no_checkpoint_data_is_refused() -> None:
    with pytest.raises(CheckpointConfigError, match=r"context\.model is None"):
        TemporalModifier().process(CheckpointContext(checkpoint_data={}))
    with pytest.raises(CheckpointConfigError, match="no checkpoint data"):
        TemporalModifier().process(CheckpointContext(model=_build(1, 1)))


def test_unsupported_models_are_refused() -> None:
    old = _build(2, 1)
    # tabular datasets
    tabular = _build(3, 1, static=False)
    with pytest.raises(CheckpointConfigError, match="tabular"):
        TemporalModifier().process(_context(tabular, old))
    # another model class
    other = _build(3, 1)
    _graph(other).__class__ = type("AnemoiEnsModelEncProcDec", (AnemoiModelEncProcDec,), {})
    with pytest.raises(CheckpointConfigError, match="AnemoiEnsModelEncProcDec"):
        TemporalModifier().process(_context(other, old))
    # an MLP embedding
    mlp_old, mlp_new = (
        _build(2, 1, strategy="none", mlp_embedding=True),
        _build(3, 1, strategy="none", mlp_embedding=True),
    )
    with pytest.raises(CheckpointConfigError, match="not a linear layer"):
        TemporalModifier().process(_context(mlp_new, mlp_old))
    # no graph model
    with pytest.raises(CheckpointConfigError, match="no graph model"):
        TemporalModifier().process(_context(nn.Linear(2, 2), old))


def test_a_shared_encoder_needs_all_its_datasets() -> None:
    old, new = _build(2, 1, datasets=("a", "b")), _build(3, 1, datasets=("a", "b"))
    with pytest.raises(CheckpointConfigError, match="shared with"):
        TemporalModifier(datasets=["a"]).process(_context(new, old))
    with pytest.raises(CheckpointConfigError, match="unknown datasets"):
        TemporalModifier(datasets=["z"]).process(_context(new, old))

    TemporalModifier(datasets=["a", "b"]).process(_context(new, old))


def test_a_model_given_as_the_graph_model_itself_is_accepted() -> None:
    old, new = _build(2, 1), _build(3, 1)
    new.model.model.task = new.task  # the graph model itself has no task; the stand-in gets it
    context = CheckpointContext(model=new.model.model, checkpoint_data=_checkpoint(old, old.model.model.state_dict()))
    TemporalModifier().process(context)
    assert "encoder_src_projection.enc.a" in context.metadata["modifiers_applied"][0]["layers"]
