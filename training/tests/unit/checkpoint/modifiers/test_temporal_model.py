# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Integration tests of the temporal modifier on a real, tiny ``AnemoiModelEncProcDec``.

The stand-in model of ``test_temporal_modifier.py`` has the layouts of the real model derived by reading the
code; here the layouts are proved against the real thing. A model is built from configuration through
``AnemoiModelInterface`` on the CPU (a ``LatLonNodes`` grid, one ``TriNodes`` hidden level, graph-transformer
data mappers, whose embeddings are plain linear layers), saved as a checkpoint with one number of steps,
and loaded into a model with another one. With ``init: zero`` the forward pass of the new model on the old
steps (plus the added ones, with any content) has to give the output of the old model, which holds only if
every layer was rebuilt with the right columns and rows.

The training tests cannot import the builders of ``models/tests`` (both packages are called ``tests``), so
the small builder here is a reduced copy of ``models/tests/models/test_hierarchical_model.py``.
"""

from __future__ import annotations

import datetime
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from anemoi.models.data.batch import Batch
from anemoi.models.data.sample import create_batched_struct
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.interface import AnemoiModelInterface
from anemoi.training.checkpoint.base import CheckpointContext
from anemoi.training.checkpoint.builder import build_checkpoint_pipeline
from anemoi.training.checkpoint.exceptions import CheckpointConfigError, CheckpointError
from anemoi.training.checkpoint.loading.strategies import TransferLearningLoader
from anemoi.training.checkpoint.modifiers.temporal import TemporalModifier
from anemoi.training.checkpoint.runner import run_checkpoint_pipeline

if TYPE_CHECKING:
    from pathlib import Path

CHANNELS = 8
N_LAT, N_LON = 5, 6
N_GRID = N_LAT * N_LON
EMBEDDED = 6

MAIN, AUX = "era5", "aux"
VARIABLES = ["cos_jd", "lsm", "t2m", "q", "tp"]
FORCING = ["cos_jd", "lsm"]
DIAGNOSTIC = ["tp"]
HIDDEN = "hidden_1"
LAYOUT = ("time", "ensemble", "grid", "variables")

LAYER_KERNELS = {
    "LayerNorm": {"_target_": "torch.nn.LayerNorm"},
    "Linear": {"_target_": "torch.nn.Linear"},
    "Activation": {"_target_": "torch.nn.GELU"},
}
EDGE_ATTRIBUTES = {"edge_length": {"_target_": "anemoi.graphs.edges.attributes.EdgeLength", "norm": "unit-max"}}
ALL_FEATURES = ["forcings", "target_forcings", "prognostics", "coordinates", "trainable_parameters", "encoded_data"]


# --------------------------------------------------------------------------- the model builder


def _grid_latlons() -> tuple[np.ndarray, np.ndarray]:
    lats, lons = np.meshgrid(np.linspace(-60.0, 60.0, N_LAT), np.linspace(0.0, 300.0, N_LON), indexing="ij")
    return lats.ravel().astype(np.float32), lons.ravel().astype(np.float32)


def _edge(src: str, dst: str, k: int) -> dict:
    return {
        "source_name": src,
        "target_name": dst,
        "edge_builders": [{"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": k}],
        "attributes": dict(EDGE_ATTRIBUTES),
    }


def _graph_config(datasets: tuple[str, ...]) -> dict:
    lats, lons = _grid_latlons()
    nodes = {
        name: {
            "node_builder": {
                "_target_": "anemoi.graphs.nodes.LatLonNodes",
                "latitudes": lats.tolist(),
                "longitudes": lons.tolist(),
            },
            "attributes": {},
        }
        for name in datasets
    }
    nodes[HIDDEN] = {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 1}, "attributes": {}}
    edges = [_edge(name, HIDDEN, 3) for name in datasets]
    edges += [_edge(HIDDEN, name, 4) for name in datasets]
    edges.append(_edge(HIDDEN, HIDDEN, 6))
    return {"overwrite": True, "nodes": nodes, "edges": edges, "post_processors": []}


def _graph_transformer_mapper(target: str) -> dict:
    """A graph-transformer data mapper (plain linear embeddings) on the ``pyg`` backend, which runs without triton."""
    config = {
        "_target_": f"anemoi.models.layers.mapper.{target}",
        "num_channels": CHANNELS,
        "trainable_size": 2,
        "sub_graph_edge_attributes": list(EDGE_ATTRIBUTES),
        "num_chunks": 1,
        "mlp_hidden_ratio": 1,
        "mlp_implementation": "mlp",
        "num_heads": 2,
        "qk_norm": False,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": dict(LAYER_KERNELS),
        "shard_strategy": "edges",
        "graph_attention_backend": "pyg",
        "edge_pre_mlp": False,
    }
    if target == "GraphTransformerBackwardMapper":
        config["initialise_data_extractor_zero"] = False
    return config


def _gnn_mapper(target: str) -> dict:
    """A GNN data mapper, which embeds through an MLP: not supported by the modifier."""
    return {
        "_target_": f"anemoi.models.layers.mapper.{target}",
        "num_channels": CHANNELS,
        "trainable_size": 2,
        "sub_graph_edge_attributes": list(EDGE_ATTRIBUTES),
        "num_chunks": 1,
        "mlp_extra_layers": 0,
        "mlp_hidden_ratio": 1.0,
        "mlp_implementation": "mlp",
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": dict(LAYER_KERNELS),
    }


def _model_config(
    datasets: tuple[str, ...],
    strategy: str,
    features: list[str],
    *,
    shared_decoder: bool,
    gnn: bool,
) -> dict:
    """One encoder for all the datasets, fused by ``strategy``; one decoder each, or a shared one."""
    encoder = {
        "source_datasets": list(datasets),
        "dataset_fusing_strategy": strategy,
        "mapper": _gnn_mapper("GNNForwardMapper")
        if gnn
        else _graph_transformer_mapper("GraphTransformerForwardMapper"),
    }
    if strategy == "sequential":
        encoder["node_embedder"] = {
            "_target_": "anemoi.models.layers.node_embedder.LinearNodeEmbedder",
            "num_channels": EMBEDDED,
        }
    decoder_mapper = (
        _gnn_mapper("GNNBackwardMapper") if gnn else _graph_transformer_mapper("GraphTransformerBackwardMapper")
    )
    groups = {"decoder": list(datasets)} if shared_decoder else {name: [name] for name in datasets}
    return {
        "num_channels": CHANNELS,
        "cpu_offload": False,
        "keep_batch_sharded": False,
        "model": {
            "_target_": "anemoi.models.models.AnemoiModelEncProcDec",
            "hidden_nodes_name": HIDDEN,
            "latent_skip": True,
        },
        "layer_kernels": dict(LAYER_KERNELS),
        "processor": {
            "_target_": "anemoi.models.layers.processor.GNNProcessor",
            "num_channels": CHANNELS,
            "trainable_size": 2,
            "sub_graph_edge_attributes": list(EDGE_ATTRIBUTES),
            "num_layers": 1,
            "num_chunks": 1,
            "mlp_extra_layers": 0,
            "mlp_hidden_ratio": 1.0,
            "mlp_implementation": "mlp",
            "cpu_offload": False,
            "gradient_checkpointing": False,
            "layer_kernels": dict(LAYER_KERNELS),
        },
        "encoders": {"encoder": encoder},
        "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
        "decoders": {
            name: {"target_datasets": group, "target_node_features": list(features), "mapper": decoder_mapper}
            for name, group in groups.items()
        },
        "residual": {
            "datasets": {
                name: {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1} for name in datasets
            },
        },
        "node_trainable_parameters": {**dict.fromkeys(datasets, 2), HIDDEN: 2},
        "attributes": {"edges": list(EDGE_ATTRIBUTES), "nodes": []},
        "bounding": {"datasets": {}},
    }


def _data_config(datasets: tuple[str, ...]) -> dict:
    return {
        "datasets": {
            name: {
                "forcing": list(FORCING),
                "diagnostic": list(DIAGNOSTIC),
                "processors": {
                    "normalizer": {
                        "_target_": "anemoi.models.preprocessing.normalizer.InputNormalizer",
                        "config": {"default": "mean-std"},
                    },
                },
            }
            for name in datasets
        },
    }


def _statistics() -> dict:
    rng = np.random.default_rng(0)
    stdev = rng.uniform(0.5, 2.0, len(VARIABLES)).astype(np.float32)
    mean = rng.uniform(-1.0, 1.0, len(VARIABLES)).astype(np.float32)
    return {"mean": mean, "stdev": stdev, "minimum": mean - 3 * stdev, "maximum": mean + 3 * stdev}


def build_interface(
    n_in: int,
    n_out: int,
    *,
    strategy: str = "sequential",
    datasets: tuple[str, ...] = (MAIN,),
    features: list[str] | None = None,
    shared_decoder: bool = False,
    gnn: bool = False,
    seed: int = 0,
) -> AnemoiModelInterface:
    """A real model with ``n_in`` input and ``n_out`` output steps, built on the CPU."""
    torch.manual_seed(seed)
    config = OmegaConf.create(
        {
            "data": _data_config(datasets),
            "model": _model_config(
                datasets,
                strategy,
                ["encoded_data"] if features is None else features,
                shared_decoder=shared_decoder,
                gnn=gnn,
            ),
            "graph": _graph_config(datasets),
        },
    )
    name_to_index = {name: i for i, name in enumerate(VARIABLES)}
    data_indices = {name: IndexCollection(config.data.datasets[name], name_to_index=name_to_index) for name in datasets}

    previous = os.environ.get("ANEMOI_GRAPHS_FORCE_CPU")
    os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = "1"
    try:
        return AnemoiModelInterface(
            config=config,
            n_step_input=dict.fromkeys(datasets, n_in),
            n_step_output=dict.fromkeys(datasets, n_out),
            statistics={name: _statistics() for name in datasets},
            data_indices=data_indices,
            metadata={"metadata_inference": {name: {} for name in datasets}},
            data_types=dict.fromkeys(datasets, "gridded"),
        )
    finally:
        if previous is None:
            os.environ.pop("ANEMOI_GRAPHS_FORCE_CPU", None)
        else:
            os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = previous


def _hours(*values: int) -> list[datetime.timedelta]:
    return [datetime.timedelta(hours=v) for v in values]


class Holder(torch.nn.Module):
    """What the training task holds: the interface at ``model``, so the graph model is at ``model.model``.

    The task is a ``Forecaster`` with a timestep of 6H unless the offsets are given.
    """

    def __init__(
        self,
        interface: AnemoiModelInterface,
        input_offsets: list[int] | None = None,
        output_offsets: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.model = interface
        n_in = interface.n_step_input[MAIN]
        n_out = interface.n_step_output[MAIN]
        if input_offsets is None and output_offsets is None:
            self.task_config = {"multistep_input": n_in, "multistep_output": n_out, "timestep": "6H"}
            input_offsets = [-6 * (n_in - 1 - i) for i in range(n_in)]
            output_offsets = [6 * (i + 1) for i in range(n_out)]
        else:
            self.task_config = {
                "input_offsets": [f"{o}H" for o in input_offsets],
                "output_offsets": [f"{o}H" for o in output_offsets],
            }
        self.task = SimpleNamespace(
            get_input_offsets=lambda: _hours(*input_offsets),
            get_output_offsets=lambda: _hours(*output_offsets),
        )


# --------------------------------------------------------------------------- inputs


def _names(interface: AnemoiModelInterface, dataset: str, kind: str) -> list[str]:
    return getattr(interface.data_indices[dataset].model, kind).ordered_names


def _payload(values: torch.Tensor, variables: list[str]) -> dict:
    lats, lons = _grid_latlons()
    return {
        "data_type": "gridded",
        "values": values,
        "variables": list(variables),
        "latitudes": lats,
        "longitudes": lons,
        "layout": LAYOUT,
    }


def _stats(interface: AnemoiModelInterface, dataset: str, variables: list[str]) -> dict:
    positions = [interface.data_indices[dataset].name_to_index[v] for v in variables]
    return {key: values[positions] for key, values in interface.statistics[dataset].items()}


def make_inputs(
    interface: AnemoiModelInterface,
    n_in: int,
    n_out: int,
    *,
    seed: int = 1,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Random values per dataset: the input steps (time, 1, grid, variables) and the target forcings."""
    generator = torch.Generator().manual_seed(seed)
    values = {}
    for dataset in interface.data_indices:
        n_vars_in = len(_names(interface, dataset, "input"))
        n_forcing = sum(v in FORCING for v in _names(interface, dataset, "input"))
        values[dataset] = (
            torch.randn(n_in, 1, N_GRID, n_vars_in, generator=generator),
            torch.randn(n_out, 1, N_GRID, n_forcing, generator=generator),
        )
    return values


def forward(
    interface: AnemoiModelInterface,
    values: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """The model's output values (batch of one) of each dataset."""
    inputs, forcings, geometry = {}, {}, {}
    for dataset, (steps, target_forcing) in values.items():
        in_names = _names(interface, dataset, "input")
        forcing_names = [v for v in in_names if v in FORCING]
        inputs[dataset] = create_batched_struct(
            statistics=_stats(interface, dataset, in_names),
            **_payload(steps, in_names),
        )
        forcings[dataset] = create_batched_struct(
            statistics=_stats(interface, dataset, forcing_names),
            **_payload(target_forcing, forcing_names),
        )
        geometry[dataset] = {
            key: value
            for key, value in _payload(target_forcing, _names(interface, dataset, "output")).items()
            if key != "values"
        }
    batch = Batch.collate([inputs])
    templates = interface._get_template(geometry, ensemble_size=1, batch_size=1, device=batch.device)
    with torch.no_grad():
        out = interface.model(batch, Batch.collate([forcings]), templates)
    return {dataset: out[dataset].values for dataset in values}


# --------------------------------------------------------------------------- helpers


def _checkpoint(model: Holder, path: Path) -> Path:
    torch.save(
        {"state_dict": model.state_dict(), "hyper_parameters": {"config": {"task": model.task_config}}},
        path,
    )
    return path


def _transfer(old: Holder, new: Holder, tmp_path: Path, **modifier) -> CheckpointContext:
    """Old checkpoint -> ``TransferLearningLoader`` -> ``TemporalModifier`` on the new model."""
    path = _checkpoint(old, tmp_path / "old.ckpt")
    context = CheckpointContext(model=new, checkpoint_path=path, checkpoint_data=torch.load(path, weights_only=False))
    context = TransferLearningLoader().process(context)
    return TemporalModifier(**modifier).process(context)


def _add_oldest(values: dict, extra: int = 1, seed: int = 7) -> dict:
    """The input of a model with ``extra`` more (older) input steps, of any content."""
    generator = torch.Generator().manual_seed(seed)
    return {
        dataset: (torch.cat([torch.randn(extra, *steps.shape[1:], generator=generator), steps]), forcing)
        for dataset, (steps, forcing) in values.items()
    }


# --------------------------------------------------------------------------- the transfer on the real model


@pytest.mark.parametrize("strategy", ["sequential", "none"])
@pytest.mark.parametrize(
    "features",
    [["encoded_data"], ALL_FEATURES],
    ids=["decode-encoded-data", "decode-all-features"],
)
def test_an_added_input_step_leaves_the_forward_pass_unchanged(
    strategy: str,
    features: list[str],
    tmp_path: Path,
) -> None:
    old = Holder(build_interface(2, 1, strategy=strategy, features=features, seed=0))
    new = Holder(build_interface(3, 1, strategy=strategy, features=features, seed=1))
    old_values = make_inputs(old.model, 2, 1)
    expected = forward(old.model, old_values)

    context = _transfer(old, new, tmp_path)

    result = forward(new.model, _add_oldest(old_values))
    for dataset, values in expected.items():
        torch.testing.assert_close(result[dataset], values)
    assert not [key for key in context.metadata["skipped_params"] if "emb_nodes_" in key or "projection" in key]


def test_the_added_input_step_matters_to_a_fresh_model() -> None:
    """Guard of the tests above: a model that ignored the extra step would pass them for the wrong reason."""
    old = Holder(build_interface(2, 1, seed=0))
    new = Holder(build_interface(3, 1, seed=1))
    old_values = make_inputs(old.model, 2, 1)

    base = forward(new.model, _add_oldest(old_values, seed=7))
    other = forward(new.model, _add_oldest(old_values, seed=8))
    assert not torch.allclose(base[MAIN], other[MAIN])


def _add_later_output(values: dict, extra: int = 1, seed: int = 9) -> dict:
    """The target forcings of a model with ``extra`` more (later) output steps, of any content."""
    generator = torch.Generator().manual_seed(seed)
    return {
        dataset: (steps, torch.cat([forcing, torch.randn(extra, *forcing.shape[1:], generator=generator)]))
        for dataset, (steps, forcing) in values.items()
    }


@pytest.mark.parametrize(
    "features",
    [["encoded_data"], ALL_FEATURES],
    ids=["decode-encoded-data", "decode-all-features"],
)
def test_an_added_output_step_leaves_the_kept_step_unchanged(features: list[str], tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, features=features, seed=0))
    new = Holder(build_interface(2, 2, features=features, seed=1))
    old_values = make_inputs(old.model, 2, 1)
    expected = forward(old.model, old_values)

    _transfer(old, new, tmp_path)

    result = forward(new.model, _add_later_output(old_values))
    # the values are (batch, time, ensemble, grid, variables): two output steps
    assert result[MAIN].shape[1] == 2
    torch.testing.assert_close(result[MAIN][:, :1], expected[MAIN])


def test_input_and_output_steps_can_change_together(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, features=ALL_FEATURES, seed=0))
    new = Holder(build_interface(3, 2, features=ALL_FEATURES, seed=1))
    old_values = make_inputs(old.model, 2, 1)
    expected = forward(old.model, old_values)

    _transfer(old, new, tmp_path)

    result = forward(new.model, _add_later_output(_add_oldest(old_values)))
    torch.testing.assert_close(result[MAIN][:, :1], expected[MAIN])


def test_an_axis_with_the_same_offsets_keeps_the_other_one(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 2, seed=0))
    new = Holder(build_interface(3, 2, seed=1))
    old_values = make_inputs(old.model, 2, 2)
    expected = forward(old.model, old_values)

    _transfer(old, new, tmp_path)

    torch.testing.assert_close(forward(new.model, _add_oldest(old_values))[MAIN], expected[MAIN])


def _add_earlier_output(values: dict, seed: int = 11) -> dict:
    """The target forcings of a model with one more, earlier output step (prepended), of any content."""
    generator = torch.Generator().manual_seed(seed)
    return {
        dataset: (steps, torch.cat([torch.randn(1, *forcing.shape[1:], generator=generator), forcing]))
        for dataset, (steps, forcing) in values.items()
    }


def test_the_steps_are_matched_by_time_and_not_by_position(tmp_path: Path) -> None:
    # the old model predicts +6h, the new one +3h and +6h: the kept step is the second new one
    old = Holder(build_interface(2, 1, features=ALL_FEATURES, seed=0))
    new = Holder(build_interface(2, 2, features=ALL_FEATURES, seed=1), input_offsets=[-6, 0], output_offsets=[3, 6])
    old_values = make_inputs(old.model, 2, 1)
    expected = forward(old.model, old_values)

    _transfer(old, new, tmp_path)

    result = forward(new.model, _add_earlier_output(old_values))
    torch.testing.assert_close(result[MAIN][:, 1:], expected[MAIN])


def test_new_lead_times_start_from_t0_for_prognostic_variables(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, features=ALL_FEATURES, seed=0))
    offsets = {"input_offsets": [-6, 0], "output_offsets": [3, 6]}
    zero_model = Holder(build_interface(2, 2, features=ALL_FEATURES, seed=1), **offsets)
    interp_model = Holder(build_interface(2, 2, features=ALL_FEATURES, seed=1), **offsets)
    values = _add_earlier_output(make_inputs(old.model, 2, 1))
    expected = forward(old.model, {d: (steps, forcing[1:]) for d, (steps, forcing) in values.items()})[MAIN]

    _transfer(old, zero_model, tmp_path, init="zero")
    _transfer(old, interp_model, tmp_path, init="interpolate")

    # zero rows: the +3h forecast is the residual alone, x(t0)
    persistence = forward(zero_model.model, values)[MAIN][:, :1]
    result = forward(interp_model.model, values)[MAIN]
    names = _names(interp_model.model, MAIN, "output")
    prognostic = [i for i, name in enumerate(names) if name not in DIAGNOSTIC]
    diagnostic = [i for i, name in enumerate(names) if name in DIAGNOSTIC]

    torch.testing.assert_close(result[:, 1:], expected)
    torch.testing.assert_close(
        result[:, :1][..., prognostic],
        0.5 * (persistence[..., prognostic] + expected[..., prognostic]),
    )
    torch.testing.assert_close(result[:, :1][..., diagnostic], expected[..., diagnostic])


def test_every_other_weight_is_the_checkpoints(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, seed=0))
    new = Holder(build_interface(3, 2, seed=1))

    context = _transfer(old, new, tmp_path)

    (entry,) = context.metadata["modifiers_applied"]
    rebuilt = set(entry["layers"])
    new_state = new.state_dict()
    for key, value in old.state_dict().items():
        stem = key.rsplit(".", 1)[0]
        if stem in rebuilt and key.endswith(".weight"):
            assert new_state[key].shape != value.shape or not torch.equal(new_state[key], value)
        elif stem in rebuilt:  # a bias: the output layer's has the kept step first and the added one (zero) after
            assert torch.equal(new_state[key][: value.shape[0]], value)
            assert not new_state[key][value.shape[0] :].any()
        elif value.is_floating_point():
            assert torch.equal(new_state[key], value), key
    # nothing that the modifier recovered is still reported as skipped
    assert not rebuilt & {key.rsplit(".", 1)[0] for key in context.metadata["skipped_params"]}


@pytest.mark.parametrize("init", ["interpolate", "nearest", "random"])
def test_the_other_init_modes_give_a_finite_model_of_the_new_shape(init: str, tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, seed=0))
    new = Holder(build_interface(3, 2, seed=1))
    old_values = make_inputs(old.model, 2, 1)

    _transfer(old, new, tmp_path, init=init)

    result = forward(new.model, _add_later_output(_add_oldest(old_values)))
    assert result[MAIN].shape[1] == 2
    assert torch.isfinite(result[MAIN]).all()


# --------------------------------------------------------------------------- several datasets


@pytest.mark.parametrize(
    ("strategy", "shared_decoder"),
    [("sequential", False), ("sequential", True), ("concat_channels", False)],
    ids=["sequential-own-decoders", "sequential-shared-decoder", "concat-channels"],
)
def test_datasets_sharing_an_encoder_are_transferred_together(
    strategy: str,
    shared_decoder: bool,
    tmp_path: Path,
) -> None:
    datasets = (MAIN, AUX)
    kwargs = {"strategy": strategy, "datasets": datasets, "features": ALL_FEATURES, "shared_decoder": shared_decoder}
    old = Holder(build_interface(2, 1, seed=0, **kwargs))
    new = Holder(build_interface(3, 2, seed=1, **kwargs))
    old_values = make_inputs(old.model, 2, 1)
    expected = forward(old.model, old_values)

    _transfer(old, new, tmp_path)

    result = forward(new.model, _add_later_output(_add_oldest(old_values)))
    for dataset in datasets:
        torch.testing.assert_close(result[dataset][:, :1], expected[dataset])


# --------------------------------------------------------------------------- the whole pipeline from a config


def _pipeline_config(path: Path, modifiers: list[dict]) -> OmegaConf:
    return OmegaConf.create(
        {
            "training": {
                "checkpoint": {
                    "source": {"_target_": "anemoi.training.checkpoint.sources.local.LocalSource", "path": str(path)},
                    "loading": {"_target_": "anemoi.training.checkpoint.loading.strategies.TransferLearningLoader"},
                    "modifiers": modifiers,
                },
            },
        },
    )


_TEMPORAL = "anemoi.training.checkpoint.modifiers.temporal.TemporalModifier"
_FREEZING = "anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage"


def test_the_pipeline_built_from_a_config_transfers_and_then_freezes(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, features=ALL_FEATURES, seed=0))
    new = Holder(build_interface(3, 1, features=ALL_FEATURES, seed=1))
    path = _checkpoint(old, tmp_path / "old.ckpt")
    old_values = make_inputs(old.model, 2, 1)
    expected = forward(old.model, old_values)
    cfg = _pipeline_config(
        path,
        [
            {"_target_": _TEMPORAL, "init": "zero"},
            {"_target_": _FREEZING, "submodules_to_freeze": ["model.model.processor"]},
        ],
    )

    pipeline = build_checkpoint_pipeline(cfg)
    assert [type(stage).__name__ for stage in pipeline.stages] == [
        "LocalSource",
        "TransferLearningLoader",
        "TemporalModifier",
        "FreezingModifierStage",
    ]
    result = run_checkpoint_pipeline(new, cfg)

    assert result.model is new
    torch.testing.assert_close(forward(new.model, _add_oldest(old_values))[MAIN], expected[MAIN])
    assert not any(p.requires_grad for p in new.model.model.processor.parameters())
    assert all(p.requires_grad for p in new.model.model.decoder.parameters())


def test_the_catalog_name_builds_the_modifier() -> None:
    cfg = OmegaConf.create({"training": {"checkpoint": {"modifiers": [{"_target_": _TEMPORAL}]}}})
    (stage,) = build_checkpoint_pipeline(cfg).stages
    assert isinstance(stage, TemporalModifier)


# --------------------------------------------------------------------------- refusals on the real model


def test_a_model_with_gnn_mappers_is_refused_and_left_untouched(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, gnn=True, seed=0))
    new = Holder(build_interface(3, 1, gnn=True, seed=1))
    before = {key: value.clone() for key, value in new.state_dict().items()}

    with pytest.raises(CheckpointConfigError, match="not a linear layer"):
        _transfer(old, new, tmp_path)

    # the loader ran before the refusal: only the weights of the right shape were loaded, the rest is unchanged
    after = new.state_dict()
    assert all(
        torch.equal(after[key], value)
        for key, value in before.items()
        if after[key].shape != old.state_dict()[key].shape
    )


def test_wrong_offsets_of_the_checkpoint_are_refused_by_its_shapes(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, seed=0))
    new = Holder(build_interface(3, 1, seed=1))
    # three offsets say that the checkpoint has three input steps
    with pytest.raises(CheckpointError, match="plan implies"):
        _transfer(old, new, tmp_path, old_input_offsets=["-12H", "-6H", "0H"], old_output_offsets=["6H"])


def test_a_resume_has_no_checkpoint_data_and_is_refused(tmp_path: Path) -> None:
    old = Holder(build_interface(2, 1, seed=0))
    new = Holder(build_interface(3, 1, seed=1))
    path = _checkpoint(old, tmp_path / "old.ckpt")
    cfg = _pipeline_config(path, [{"_target_": _TEMPORAL}])
    cfg.training.checkpoint.loading = {"_target_": "anemoi.training.checkpoint.loading.strategies.WarmStartLoader"}

    with pytest.raises(CheckpointConfigError, match="no checkpoint data"):
        run_checkpoint_pipeline(new, cfg)
