# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from anemoi.models.data import TensorLayout
from anemoi.models.layers.aggregator import PointwiseCrossAttentionAggregator
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec
from anemoi.models.utils.config import COORDS_DIM
from tests.batch_builders import build_batch
from tests.models.test_hierarchical_model import N_LAT
from tests.models.test_hierarchical_model import N_LON
from tests.models.test_hierarchical_model import N_STEP_OUTPUT
from tests.models.test_hierarchical_model import build_interface
from tests.models.test_hierarchical_model import forward_inputs


class _AggregationReached(RuntimeError):
    pass


class _GraphProvider(nn.Module):
    def get_edges(self, **kwargs):
        return torch.zeros(1, 1), torch.zeros(2, 1, dtype=torch.long), None


class _HiddenAttributes(nn.Module):
    def forward(self, node_name: str, batch_size: int) -> torch.Tensor:
        return torch.zeros(1, 4)


class _SharedEncoder(nn.Module):
    hidden_dim = 4

    def forward(self, x, **kwargs):
        return x[0], x[0]


class _CaptureAggregator(nn.Module):
    def forward(self, hidden_latent: torch.Tensor, latents: dict[str, torch.Tensor]) -> torch.Tensor:
        self.latents = dict(latents)
        raise _AggregationReached


class _SharedEncoderModel(AnemoiModelEncProcDec):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.input_datasets = ["dataset_a", "dataset_b"]
        self.dataset2encoder = {"dataset_a": "shared", "dataset_b": "shared"}
        self.encoder2datasets = {"shared": self.input_datasets}
        self.encoder_fusing_strategy = {"shared": "sequential"}
        self.dataset2hidden = {"dataset_a": "hidden", "dataset_b": "hidden"}
        self.is_dataset_static = {"dataset_a": True, "dataset_b": True}
        self.input_dim_latent = 4
        self.node_attributes = _HiddenAttributes()
        self.encoder_graph_provider = nn.ModuleDict(
            {dataset_name: _GraphProvider() for dataset_name in self.input_datasets},
        )
        self.encoder = nn.ModuleDict({"shared": _SharedEncoder()})
        self.encoder_src_projection = nn.ModuleDict()
        self.latent_aggregator = _CaptureAggregator()

    def _hidden_coordinates(self, hidden_name: str | None = None) -> torch.Tensor:
        return torch.zeros(1, 2)

    def _build_networks(self, model_config) -> None:
        raise NotImplementedError

    def _assemble_input(
        self,
        x: torch.Tensor,
        batch_size: int,
        grid_shard_sizes=None,
        model_comm_group=None,
        dataset_name: str | None = None,
    ):
        del x, batch_size, grid_shard_sizes, model_comm_group
        value = float(self.input_datasets.index(dataset_name) + 1)
        return torch.zeros(1, 2), torch.full((1, 4), value), None, None, None, None

    def _assemble_output(self, *args, **kwargs):
        raise NotImplementedError


def test_shared_encoder_preserves_each_dataset_latent() -> None:
    model = _SharedEncoderModel()
    inputs = build_batch(
        values={name: torch.zeros(1, 1, 1, 1, 1) for name in model.input_datasets},
        coordinates={name: torch.zeros(1, 2) for name in model.input_datasets},
        layouts={name: TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4) for name in model.input_datasets},
        variables={name: ["a"] for name in model.input_datasets},
        statistics={name: {} for name in model.input_datasets},
    )

    with pytest.raises(_AggregationReached):
        model(inputs, target_forcings=inputs, target_template=inputs.template())

    assert list(model.latent_aggregator.latents) == ["dataset_a", "dataset_b"]
    torch.testing.assert_close(model.latent_aggregator.latents["dataset_a"], torch.full((1, 4), 1.0))
    torch.testing.assert_close(model.latent_aggregator.latents["dataset_b"], torch.full((1, 4), 2.0))


def test_build_latent_aggregator_passes_layer_kernels_to_aggregator() -> None:
    model = _SharedEncoderModel()
    aggregator_config = OmegaConf.create(
        {
            "_target_": "anemoi.models.layers.aggregator.PointwiseCrossAttentionAggregator",
            "num_channels": 8,
            "num_heads": 2,
            "layer_kernels": {
                "Linear": {"_target_": "torch.nn.Linear", "bias": False},
            },
        },
    )

    model._build_latent_aggregator(aggregator_config)

    assert isinstance(model.latent_aggregator, PointwiseCrossAttentionAggregator)
    assert model.latent_aggregator.input_channels == 4
    assert model.latent_aggregator.source_channels == {"dataset_a": 4, "dataset_b": 4}
    assert model.latent_aggregator.hidden_projection.bias is None


# --- Encoder fusion ("none" / "sequential" + node_embedder) -------------------------------------------

LINEAR_NODE_EMBEDDER = {"_target_": "anemoi.models.layers.node_embedder.LinearNodeEmbedder", "num_channels": 6}
NOOP_NODE_EMBEDDER = {"_target_": "anemoi.models.layers.node_embedder.NoOpNodeEmbedder"}


class _RecordingMapper(nn.Module):
    """Stand-in encoder mapper that records the channel counts it was built with."""

    def __init__(self, in_channels_src: int, in_channels_dst: int, edge_dim: int, **kwargs) -> None:
        super().__init__()
        self.in_channels_src = in_channels_src
        self.in_channels_dst = in_channels_dst
        self.edge_dim = edge_dim


def _encoder_config(strategy: str, source_datasets: list[str], node_embedder: dict | None = None):
    return OmegaConf.create(
        {
            "shared": {
                "source_datasets": source_datasets,
                "dataset_fusing_strategy": strategy,
                "node_embedder": node_embedder,
                "mapper": {
                    "_target_": "tests.models.test_encoder_processor_decoder._RecordingMapper",
                    "layer_kernels": {"Linear": {"_target_": "torch.nn.Linear", "bias": False}},
                },
            },
        },
    )


def _model_for_encoder_build(strategy: str, in_dims: dict[str, int]) -> _SharedEncoderModel:
    model = _SharedEncoderModel()
    model.input_datasets = list(in_dims)
    model.encoder2datasets = {"shared": list(in_dims)}
    model.encoder_fusing_strategy = {"shared": strategy}
    model.input_dim = dict(in_dims)
    for provider in model.encoder_graph_provider.values():
        provider.edge_dim = 3
    return model


@pytest.mark.parametrize(
    ("strategy", "node_embedder", "match"),
    [
        ("concat", None, "unsupported dataset_fusing_strategy"),
        ("sequential", None, "needs a projecting node embedder"),
        ("sequential", NOOP_NODE_EMBEDDER, "needs a projecting node embedder"),
    ],
)
def test_validate_fusing_strategy_rejects_invalid_settings(
    strategy: str, node_embedder: dict | None, match: str
) -> None:
    config = _encoder_config(strategy, ["dataset_a"], node_embedder)["shared"]

    with pytest.raises(ValueError, match=match):
        AnemoiModelEncProcDec._validate_fusing_strategy("shared", config)


@pytest.mark.parametrize("strategy", ["none", "concat_channels"])
def test_validate_fusing_strategy_ignores_node_embedder_for_none_and_concat_channels(
    strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    config = _encoder_config(strategy, ["dataset_a"], LINEAR_NODE_EMBEDDER)["shared"]

    assert AnemoiModelEncProcDec._validate_fusing_strategy("shared", config) == strategy
    assert "LinearNodeEmbedder is ignored and NoOpNodeEmbedder is used instead" in caplog.text


@pytest.mark.parametrize("node_embedder", [NOOP_NODE_EMBEDDER, None])
def test_validate_fusing_strategy_accepts_noop_or_null_for_none(
    node_embedder: dict | None, caplog: pytest.LogCaptureFixture
) -> None:
    config = _encoder_config("none", ["dataset_a"], node_embedder)["shared"]

    assert AnemoiModelEncProcDec._validate_fusing_strategy("shared", config) == "none"
    assert "ignored" not in caplog.text


@pytest.mark.parametrize("in_dims", [{"dataset_a": 3, "dataset_b": 5}, {"dataset_a": 3}])
def test_sequential_builds_linear_node_embedder_feeding_the_mapper(in_dims: dict[str, int]) -> None:
    from anemoi.models.layers.node_embedder import LinearNodeEmbedder

    model = _model_for_encoder_build("sequential", in_dims)

    model._build_encoding_networks(_encoder_config("sequential", list(in_dims), LINEAR_NODE_EMBEDDER))

    node_embedder = model.encoder_src_projection["shared"]
    assert isinstance(node_embedder, LinearNodeEmbedder)
    assert model.encoder["shared"].in_channels_src == 6  # node_embedder.num_channels, also for a single source
    assert model._encoder_projects_sources("shared")
    # The node embedder falls back to the mapper's layer_kernels (bias=False here).
    assert all(projection.bias is None for projection in node_embedder.values())
    # State-dict keys are unchanged from the pre-node-embedder per-dataset projections: no checkpoint migration.
    assert sorted(k for k in model.state_dict() if k.startswith("encoder_src_projection.")) == sorted(
        f"encoder_src_projection.shared.{d}.weight" for d in in_dims
    )


@pytest.mark.parametrize("node_embedder", [NOOP_NODE_EMBEDDER, None, LINEAR_NODE_EMBEDDER])
def test_none_builds_a_noop_node_embedder_and_feeds_the_assembled_input_channels(node_embedder: dict | None) -> None:
    from anemoi.models.layers.node_embedder import NoOpNodeEmbedder

    model = _model_for_encoder_build("none", {"dataset_a": 4, "dataset_b": 4})

    # null and a (ignored) LinearNodeEmbedder fall back to the pass-through node embedder too.
    model._build_encoding_networks(_encoder_config("none", ["dataset_a", "dataset_b"], node_embedder))

    assert isinstance(model.encoder_src_projection["shared"], NoOpNodeEmbedder)
    assert model.encoder["shared"].in_channels_src == 4
    assert not model._encoder_projects_sources("shared")
    assert not [k for k in model.state_dict() if k.startswith("encoder_src_projection.")]


def test_none_rejects_source_datasets_of_differing_widths() -> None:
    model = _model_for_encoder_build("none", {"dataset_a": 3, "dataset_b": 5})

    with pytest.raises(ValueError, match="same number of input channels"):
        model._build_encoding_networks(_encoder_config("none", ["dataset_a", "dataset_b"]))


def _forward_until_aggregation(model: _SharedEncoderModel, dataset_names: list[str]) -> None:
    inputs = build_batch(
        values={name: torch.zeros(1, 1, 1, 1, 1) for name in dataset_names},
        coordinates={name: torch.zeros(1, 2) for name in dataset_names},
        layouts={name: TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4) for name in dataset_names},
        variables={name: ["a"] for name in dataset_names},
        statistics={name: {} for name in dataset_names},
    )
    model(inputs, target_forcings=inputs, target_template=inputs.template())


def test_none_encodes_the_one_source_dataset_present_in_the_batch() -> None:
    model = _SharedEncoderModel()
    model.encoder_fusing_strategy = {"shared": "none"}

    with pytest.raises(_AggregationReached):
        _forward_until_aggregation(model, ["dataset_b"])

    assert list(model.latent_aggregator.latents) == ["dataset_b"]


def test_none_passes_the_source_through_its_noop_node_embedder() -> None:
    from anemoi.models.layers.node_embedder import NoOpNodeEmbedder

    model = _SharedEncoderModel()
    model.encoder_fusing_strategy = {"shared": "none"}
    model.encoder_src_projection = nn.ModuleDict({"shared": NoOpNodeEmbedder({"dataset_a": 4, "dataset_b": 4})})

    with pytest.raises(_AggregationReached):
        _forward_until_aggregation(model, ["dataset_b"])

    # _SharedEncoder returns its source input as the latent: dataset_b is the second source, filled with 2.
    torch.testing.assert_close(model.latent_aggregator.latents["dataset_b"], torch.full((1, 4), 2.0))


def test_none_rejects_several_source_datasets_in_one_batch() -> None:
    model = _SharedEncoderModel()
    model.encoder_fusing_strategy = {"shared": "none"}

    with pytest.raises(ValueError, match=r"batch holds 2 of its source datasets"):
        _forward_until_aggregation(model, ["dataset_a", "dataset_b"])


@pytest.mark.parametrize("legacy_module_dict", [False, True])
def test_sequential_projects_each_source_through_its_node_embedder(legacy_module_dict: bool) -> None:
    from anemoi.models.layers.node_embedder import LinearNodeEmbedder

    model = _SharedEncoderModel()
    node_embedder = LinearNodeEmbedder(num_channels=4, in_channels={"dataset_a": 4, "dataset_b": 4})
    if legacy_module_dict:
        # Models pickled before LinearNodeEmbedder hold a plain ModuleDict of per-dataset projections.
        node_embedder = nn.ModuleDict(dict(node_embedder.items()))
    model.encoder_src_projection = nn.ModuleDict({"shared": node_embedder})

    with pytest.raises(_AggregationReached):
        _forward_until_aggregation(model, ["dataset_a", "dataset_b"])

    # _SharedEncoder returns its source input as the latent, so the latent is the node embedder output.
    with torch.no_grad():
        for value, name in enumerate(["dataset_a", "dataset_b"], start=1):
            expected = node_embedder[name](torch.full((1, 4), float(value)))
            torch.testing.assert_close(model.latent_aggregator.latents[name], expected)


def test_concat_channels_encoder_joins_datasets_on_the_same_grid() -> None:
    """A real model with two gridded datasets on the same nodes and one 'concat_channels' encoder: only the
    first dataset adds the node coordinates, and the forward pass decodes both.
    """
    datasets = {"era5": True, "aux": True}
    model_interface = build_interface(
        ["hidden_1"],
        datasets,
        concat_channels=("era5", "aux"),
        model_target="anemoi.models.models.AnemoiModelEncProcDec",
    )
    model = model_interface.model
    assert type(model) is AnemoiModelEncProcDec
    assert list(model.encoder_graph_provider) == ["era5"]
    assert model.input_dim["aux"] == model.input_dim["era5"] - COORDS_DIM
    assert model.encoder["concat_channels"].in_channels_src == model.input_dim["era5"] + model.input_dim["aux"]

    batch, forcings, templates = forward_inputs(model_interface, datasets, batch_size=2)
    with torch.no_grad():
        out = model(batch, forcings, templates)

    assert set(out.keys()) == set(datasets)
    for name in datasets:
        assert out[name].values.shape == (2, N_STEP_OUTPUT, 1, N_LAT * N_LON, len(out[name].variables))
        assert torch.all(torch.isfinite(out[name].values))
