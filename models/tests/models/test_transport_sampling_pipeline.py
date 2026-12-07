# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import inspect
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import HeteroData

import anemoi.models.models.transport_encoder_processor_decoder as transport_model_module
from anemoi.graphs.nodes.attributes import Timedeltas
from anemoi.models.data import Batch
from anemoi.models.data.layout import TensorLayout
from anemoi.models.data.sources import BaseTemplate
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import GriddedTemplate
from anemoi.models.data.sources import TabularSource
from anemoi.models.layers.aggregator import SumAggregator
from anemoi.models.layers.diffusion import SinusoidalEmbeddings
from anemoi.models.layers.graph import StaticGraphGeometry
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportModelEncProcDec
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportTendModelEncProcDec
from anemoi.models.samplers import transport_samplers
from anemoi.models.transport import EDMDiffusionModelObjective
from anemoi.models.transport import EdmSettings
from anemoi.models.transport import FlowMatchingModelObjective
from anemoi.models.transport import schedules
from anemoi.models.transport.objectives import condition_batch_shape
from anemoi.models.transport.paths import flow_matching_noisy_target
from tests.batch_builders import build_batch
from tests.graph_stubs import stub_graph_geometry


class IdentityProcessor(torch.nn.Module):
    def forward(self, x: torch.Tensor, in_place: bool = True, inverse: bool = False, **kwargs):
        del inverse, kwargs
        if not in_place:
            x = x.clone()
        return x


def _transport_model_stub() -> AnemoiTransportModelEncProcDec:
    model = AnemoiTransportModelEncProcDec.__new__(AnemoiTransportModelEncProcDec)
    torch.nn.Module.__init__(model)
    model.dynamic_node_attributes = {}
    model.residual = torch.nn.ModuleDict()  # no residual connection
    # Single hidden mesh: every dataset routes to "hidden".
    model.hidden_names = ["hidden"]
    model.dataset2hidden = defaultdict(lambda: "hidden")
    model.dataset2encoder = {}  # no concat_channels encoder: every dataset carries its coordinates
    return model


class _EmptyNodeAttributes:
    num_nodes = {"hidden": 5}

    def __contains__(self, _dataset_name: str) -> bool:
        return False

    def __call__(self, _dataset_name: str, batch_size: int) -> torch.Tensor | None:
        del batch_size
        return None


class _GraphProvider:
    def get_edges(self, **_kwargs):
        return torch.zeros(1, 1), torch.zeros(2, 1, dtype=torch.long), None


class _EmptyGraphProvider:
    def get_edges(self, *, src_coords, **_kwargs):
        assert src_coords.shape[0] == 0
        return torch.zeros(0, 1), torch.zeros(2, 0, dtype=torch.long), None


def _data_indices(input_names: tuple[str, ...], output_names: tuple[str, ...]) -> SimpleNamespace:
    input_positions = {name: idx for idx, name in enumerate(input_names)}
    all_names = tuple(dict.fromkeys((*input_names, *output_names)))

    def positions_for_names(names: tuple[str, ...]) -> list[int]:
        try:
            return [input_positions[name] for name in names]
        except KeyError as exc:
            raise ValueError(f"missing variables: {names}") from exc

    return SimpleNamespace(
        name_to_index={name: idx for idx, name in enumerate(all_names)},
        model=SimpleNamespace(
            input=SimpleNamespace(ordered_names=input_names, positions_for_names=positions_for_names),
            output=SimpleNamespace(ordered_names=output_names),
        ),
    )


def _configure_sampling_model(
    model: AnemoiTransportModelEncProcDec,
    specs: dict[str, tuple[int, int, int]],
) -> None:
    """Attach the metadata needed by ``_sampling_templates`` to a lightweight model stub.

    ``specs`` maps dataset name to ``(num_input_channels, num_output_channels, grid_size)``.
    """
    model.data_indices = {}
    model.statistics = {}
    model.is_dataset_static = {}
    model.target_datasets = list(specs)
    # Grid coordinates of the synthetic batches (the model itself does not keep the graph).
    model.test_coordinates = {}
    for dataset_name, (num_inputs, num_outputs, grid_size) in specs.items():
        input_names = tuple(f"in_{idx}" for idx in range(num_inputs))
        output_names = tuple(f"out_{idx}" for idx in range(num_outputs))
        model.data_indices[dataset_name] = _data_indices(input_names, output_names)
        model.statistics[dataset_name] = {
            "mean": torch.zeros(num_inputs + num_outputs),
            "stdev": torch.ones(num_inputs + num_outputs),
        }
        model.is_dataset_static[dataset_name] = True
        model.test_coordinates[dataset_name] = torch.zeros(grid_size, 2)


GRIDDED_LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)


def _model_batch(
    model: AnemoiTransportModelEncProcDec,
    data: dict[str, torch.Tensor],
    variable_space: str,
) -> Batch:
    """Gridded batch on the graph's grid nodes, described with the model's ``"input"`` or ``"output"`` variables."""
    sources = {}
    for name, tensor in data.items():
        indices = model.data_indices[name]
        variables = list(getattr(indices.model, variable_space).ordered_names)
        positions = [indices.name_to_index[variable] for variable in variables]
        sources[name] = GriddedSource(
            name=name,
            variables=variables,
            layout=GRIDDED_LAYOUT,
            statistics={key: values[positions] for key, values in model.statistics[name].items()},
            values=tensor,
            coordinates=model.test_coordinates[name],
        )
    return Batch(sources)


def _sampling_batch(model: AnemoiTransportModelEncProcDec, data: dict[str, torch.Tensor]) -> Batch:
    return _model_batch(model, data, "input")


def _templates(batch: Batch) -> dict[str, BaseTemplate]:
    """The batch's sources without their data, as the interface and ``get_targets`` provide them."""
    return {name: source.template() for name, source in batch.items()}


def _target_template(model: AnemoiTransportModelEncProcDec, data: dict[str, torch.Tensor]) -> dict[str, BaseTemplate]:
    template_data = {
        name: torch.empty(
            sample.shape[0],
            model.n_step_output[name],
            sample.shape[2],
            sample.shape[-2],
            len(model.data_indices[name].model.output.ordered_names),
            device=sample.device,
            dtype=sample.dtype,
        )
        for name, sample in data.items()
    }
    return _templates(_model_batch(model, template_data, "output"))


def _sparse_batch(
    *,
    name: str,
    data_shapes: list[tuple[int, int]],
    variables: list[str],
) -> Batch:
    data = [torch.zeros(shape, dtype=torch.float32) for shape in data_shapes]
    coordinates = [torch.full((shape[0], 2), float(index)) for index, shape in enumerate(data_shapes)]
    return build_batch(
        values={name: data},
        coordinates={name: coordinates},
        timedeltas={name: [torch.zeros(shape[0]) for shape in data_shapes]},
        boundaries={name: [(slice(0, shape[0]),) for shape in data_shapes]},
        layouts={name: TensorLayout(grid=0, variables=1)},
        variables={name: variables},
        statistics={name: {}},
    )


def _sparse_target_template(
    *,
    name: str,
    node_counts: list[int],
    variables: list[str],
) -> dict[str, BaseTemplate]:
    return _templates(
        _sparse_batch(
            name=name,
            data_shapes=[(node_count, len(variables)) for node_count in node_counts],
            variables=variables,
        ),
    )


def test_transport_conditioning_embedding_uses_compact_condition_width() -> None:
    model = _transport_model_stub()
    model.dataset2hidden = {"data": "hidden"}
    model.static_graph_geometry = stub_graph_geometry(data=4, hidden=5)
    cond_dim = 8
    model._embed_noise_conditioning = lambda sigma: torch.ones(
        (*sigma.shape[:-1], cond_dim),
        device=sigma.device,
        dtype=sigma.dtype,
    )

    x = build_batch(
        values={"data": torch.empty(2, 2, 3, 4, 1)},
        coordinates={"data": torch.zeros(4, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": ["a"]},
        statistics={"data": {}},
    )
    condition = {"data": torch.zeros(2, 1, 3, 1, 1)}

    fwd_mapper_kwargs, processor_kwargs, bwd_mapper_kwargs, _ = model._build_conditioning_kwargs(x, x, condition)

    data_cond, hidden_cond = fwd_mapper_kwargs["data"]["cond"]
    hidden_back_cond, data_back_cond = bwd_mapper_kwargs["data"]["cond"]
    assert data_cond.shape == data_back_cond.shape == (2 * 3 * 4, cond_dim)
    assert hidden_cond.shape == hidden_back_cond.shape == processor_kwargs["cond"].shape == (2 * 3 * 5, cond_dim)


@pytest.mark.parametrize(
    ("local_grid", "shard_sizes"),
    [
        pytest.param(4, None, id="whole_view"),
        pytest.param(2, [2, 2], id="sharded_view"),
    ],
)
def test_transport_conditioning_is_split_like_the_nodes_it_conditions(
    monkeypatch: pytest.MonkeyPatch,
    local_grid: int,
    shard_sizes: list[int] | None,
) -> None:
    """Both mappers receive conditioning in the same layout as their input node features."""
    model = _transport_model_stub()
    model._graph_name_hidden = "hidden"
    model.static_graph_geometry = stub_graph_geometry(data=4, hidden=6)
    model._embed_noise_conditioning = lambda sigma: torch.ones((*sigma.shape[:-1], 2), dtype=sigma.dtype)
    # A model group of two ranks, seen from rank 0: every sharded tensor keeps its first shard.
    sharded_row_counts = []

    def shard_first(tensor, dim, sizes, model_comm_group):
        sharded_row_counts.append(tensor.shape[dim])
        return tensor.narrow(dim, 0, sizes[0])

    monkeypatch.setattr(
        transport_model_module,
        "get_shard_sizes",
        lambda tensor, dim, model_comm_group=None: [tensor.shape[dim] // 2] * 2,
    )
    monkeypatch.setattr(transport_model_module, "shard_tensor", shard_first)

    x = build_batch(
        values={"data": torch.empty(1, 1, 1, local_grid, 1)},
        coordinates={"data": torch.zeros(local_grid, 2)},
        metadata={"static_coords": frozenset({"data"})},
        shard_sizes={"data": shard_sizes},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": ["a"]},
        statistics={"data": {}},
    )
    condition = {"data": torch.zeros(1, 1, 1, 1, 1)}

    fwd_mapper_kwargs, processor_kwargs, bwd_mapper_kwargs, _ = model._build_conditioning_kwargs(
        x,
        x,
        condition,
        model_comm_group=object(),
    )

    encoder_data_cond, encoder_hidden_cond = fwd_mapper_kwargs["data"]["cond"]
    decoder_hidden_cond, decoder_data_cond = bwd_mapper_kwargs["data"]["cond"]
    assert encoder_data_cond.shape[0] == decoder_data_cond.shape[0] == local_grid
    assert encoder_hidden_cond.shape[0] == decoder_hidden_cond.shape[0] == processor_kwargs["cond"].shape[0] == 3
    assert set(sharded_row_counts) == ({6} if shard_sizes is None else {6, 4})


def _obs_source(node_counts: list[int], n_variables: int, value: float, coordinate_offset: float) -> TabularSource:
    """A one-window tabular source with ``node_counts[s]`` points in sample ``s``, all set to ``value``."""
    return TabularSource(
        name="obs",
        values=[torch.full((count, n_variables), value) for count in node_counts],
        coordinates=[
            coordinate_offset + 0.01 * torch.arange(count, dtype=torch.float32)[:, None].expand(count, 2)
            for count in node_counts
        ],
        variables=[f"v{i}" for i in range(n_variables)],
        statistics={},
        layout=TensorLayout(grid=0, variables=1),
        boundaries=[(slice(0, count),) for count in node_counts],
        timedeltas=[torch.full((count,), coordinate_offset) for count in node_counts],
    )


def test_transport_conditioning_covers_history_and_target_nodes_of_sparse_data() -> None:
    """The encoder is conditioned on each sample's history and target nodes; the decoder on the target nodes."""
    model = _transport_model_stub()
    model._graph_name_hidden = "hidden"
    model.static_graph_geometry = stub_graph_geometry(hidden=5)
    cond_dim = 6
    model._embed_noise_conditioning = lambda sigma: (
        torch.arange(sigma.shape[0], dtype=sigma.dtype).view(-1, 1, 1).expand(*sigma.shape[:-1], cond_dim)
    )
    x = Batch({"obs": _obs_source([3, 1], n_variables=1, value=0.0, coordinate_offset=-1.0)})
    target = Batch({"obs": _obs_source([2, 4], n_variables=1, value=0.0, coordinate_offset=1.0)})
    condition = {"obs": torch.zeros(2, 1, 1, 1, 1)}

    fwd_mapper_kwargs, processor_kwargs, bwd_mapper_kwargs, _ = model._build_conditioning_kwargs(x, target, condition)

    encoder_cond, hidden_cond = fwd_mapper_kwargs["obs"]["cond"]
    hidden_back_cond, decoder_cond = bwd_mapper_kwargs["obs"]["cond"]
    # Sample 0: 3 history and 2 target nodes; sample 1: 1 history and 4 target nodes.
    torch.testing.assert_close(encoder_cond[:, 0], torch.tensor([0.0] * 5 + [1.0] * 5))
    torch.testing.assert_close(decoder_cond[:, 0], torch.tensor([0.0] * 2 + [1.0] * 4))
    assert hidden_cond.shape == hidden_back_cond.shape == processor_kwargs["cond"].shape == (2 * 5, cond_dim)


def test_transport_assemble_input_stacks_history_and_noisy_target_rows_of_sparse_data() -> None:
    """Each sample's history rows come first, then its noisy-target rows, with a flag on the target rows."""
    model = _transport_model_stub()
    model.node_attributes = _EmptyNodeAttributes()
    x = _obs_source([2, 1], n_variables=2, value=1.0, coordinate_offset=-1.0)
    noisy_target = _obs_source([3, 2], n_variables=1, value=5.0, coordinate_offset=1.0)

    data_coords, x_data_latent, x_skip, shard_sizes, batch_sizes, timedeltas = model._assemble_transport_input(
        x, noisy_target, batch_size=2, dataset_name="obs"
    )

    history_row = torch.tensor([1.0, 1.0, 0.0])
    target_row = torch.tensor([0.0, 0.0, 5.0])
    expected_values = torch.stack([history_row] * 2 + [target_row] * 3 + [history_row] + [target_row] * 2)
    expected_flag = torch.tensor([0.0] * 2 + [1.0] * 3 + [0.0] + [1.0] * 2)
    expected_coords = torch.cat(
        [x.coordinates[0], noisy_target.coordinates[0], x.coordinates[1], noisy_target.coordinates[1]],
    )
    assert x_skip is None
    assert shard_sizes is None
    assert batch_sizes == (5, 3)
    assert x_data_latent.shape == (8, 2 + 1 + 4 + 1)
    torch.testing.assert_close(x_data_latent[:, :3], expected_values)
    torch.testing.assert_close(x_data_latent[:, -1], expected_flag)
    torch.testing.assert_close(data_coords, expected_coords)
    torch.testing.assert_close(timedeltas, torch.tensor([-1.0] * 2 + [1.0] * 3 + [-1.0] + [1.0] * 2))


def test_transport_encodes_a_sparse_dataset_without_points_in_the_batch() -> None:
    """As in the deterministic model, a dataset with no history and no target points is still encoded.

    It has no rows and no edges, so the encoder only updates the hidden nodes; skipping it would leave a
    model whose only source is that dataset without a latent.
    """
    model = _transport_model_stub()
    model.node_attributes = _EmptyNodeAttributes()
    model.encoder_graph_provider = {"obs": _EmptyGraphProvider()}
    model.dataset2encoder = {"obs": "obs"}
    model.encoder_fusing_strategy = {"obs": "none"}
    x = _obs_source([0], n_variables=2, value=1.0, coordinate_offset=-1.0)
    noisy_target = _obs_source([0], n_variables=1, value=5.0, coordinate_offset=1.0)

    assembled = model._assemble_transport_input(x, noisy_target, batch_size=1, dataset_name="obs")
    source = model._encoder_source_from_rows(
        "obs",
        assembled,
        batch_size=1,
        hidden_coordinates=torch.zeros(5, 2),
        hidden_coordinates_batched=torch.zeros(5, 2),
        hidden_batch_sizes=(5,),
        shard_sizes_hidden=None,
    )

    assert source is not None
    assert source.x_data_latent.shape[0] == 0
    assert source.edge_index.shape == (2, 0)
    assert source.edge_attr.shape[0] == 0


def test_transport_assemble_input_adds_timedelta_features_to_sparse_rows() -> None:
    """Configured timedelta node attributes are encoded for the history and the noisy-target rows."""
    model = _transport_model_stub()
    model.node_attributes = _EmptyNodeAttributes()
    model.dynamic_node_attributes = {"obs": {"timedeltas": Timedeltas(scale_seconds=1.0)}}
    x = _obs_source([2], n_variables=1, value=1.0, coordinate_offset=-3.0)
    noisy_target = _obs_source([1], n_variables=1, value=5.0, coordinate_offset=4.0)

    _, x_data_latent, _, _, _, _ = model._assemble_transport_input(x, noisy_target, batch_size=1, dataset_name="obs")

    # [history | noisy target | sin/cos coordinates | scaled timedelta | flag]
    assert x_data_latent.shape == (3, 1 + 1 + 4 + 1 + 1)
    torch.testing.assert_close(x_data_latent[:, -2], torch.tensor([-3.0, -3.0, 4.0]))


def test_transport_input_width_counts_the_flag_of_sparse_data() -> None:
    model = _transport_model_stub()
    model.is_dataset_static = {"grid": True, "obs": False}
    model.dataset2decoder = {"grid": "grid", "obs": "obs"}

    widths = {}
    for name in ("grid", "obs"):
        model.n_step_input = {name: 2}
        model.n_step_output = {name: 1}
        model.num_input_channels = {name: 3}
        model.num_output_channels = {name: 2}
        model.node_attributes = SimpleNamespace(num_trainable_parameters={})
        model.dynamic_node_attribute_dims = {}
        widths[name] = model._calculate_input_dim(name)

    coords_dim = 4
    assert widths["grid"] == 2 * 3 + coords_dim + 1 * 2
    assert widths["obs"] == 1 * 3 + coords_dim + 1 * 2 + 1


def test_second_blocks_recovers_the_rows_joined_second() -> None:
    first = torch.arange(4.0)[:, None]
    second = torch.arange(10.0, 15.0)[:, None]

    joined = transport_model_module._join_blocks(first, [3, 1], second, [2, 3])

    torch.testing.assert_close(joined[:, 0], torch.tensor([0.0, 1.0, 2.0, 10.0, 11.0, 3.0, 12.0, 13.0, 14.0]))
    torch.testing.assert_close(transport_model_module._second_blocks(joined, [3, 1], [2, 3]), second)


def test_tendency_transport_assemble_input_uses_dense_source_views_with_residual_conditioning() -> None:
    model = AnemoiTransportTendModelEncProcDec.__new__(AnemoiTransportTendModelEncProcDec)
    model.dataset2encoder = {}
    model.hidden_names = ["hidden"]
    model.dataset2hidden = defaultdict(lambda: "hidden")
    model.node_attributes = _EmptyNodeAttributes()
    model.dynamic_node_attributes = {}
    model.condition_on_residual = True
    model.n_step_output = {"data": 1}
    model._internal_input_idx = {"data": torch.tensor([0, 2])}

    class _Residual:
        def __init__(self) -> None:
            self.grid_shard_sizes = object()

        def __call__(self, x, grid_shard_sizes, model_comm_group, n_step_output):
            del model_comm_group
            self.grid_shard_sizes = grid_shard_sizes
            assert n_step_output == 1
            return x

    residual = _Residual()
    model.residual = {"data": residual}

    layout = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
    coordinates = torch.zeros(3, 2)
    x_data = torch.arange(1 * 2 * 1 * 3 * 4, dtype=torch.float32).reshape(1, 2, 1, 3, 4)
    y_noised_data = torch.full((1, 1, 1, 3, 2), 100.0)
    x = GriddedSource(
        name="data",
        values=x_data,
        coordinates=coordinates,
        variables=["a", "b", "c", "d"],
        statistics={},
        layout=layout,
    )
    noisy_target = GriddedSource(
        name="data",
        values=y_noised_data,
        coordinates=coordinates,
        variables=["a", "c"],
        statistics={},
        layout=layout,
    )

    data_coords, x_data_latent, x_skip, shard_sizes, batch_sizes, timedeltas = model._assemble_transport_input(
        x,
        noisy_target,
        batch_size=1,
        dataset_name="data",
    )

    expected_x_features = x_data.permute(0, 2, 3, 1, 4).reshape(3, 8)
    expected_target_features = y_noised_data.permute(0, 2, 3, 1, 4).reshape(3, 2)
    expected_residual_features = x_data[..., [0, 2]].permute(0, 2, 3, 1, 4).reshape(3, 4)

    assert shard_sizes is None
    assert residual.grid_shard_sizes is None
    torch.testing.assert_close(data_coords, coordinates)
    assert x_skip.shape == (1, 3, 4)
    assert x_data_latent.shape == (3, 8 + 2 + 4 + 4)
    torch.testing.assert_close(x_data_latent[:, :8], expected_x_features)
    torch.testing.assert_close(x_data_latent[:, 8:10], expected_target_features)
    torch.testing.assert_close(x_data_latent[:, -4:], expected_residual_features)


def test_tendency_transport_assemble_input_rejects_sparse_obs() -> None:
    model = AnemoiTransportTendModelEncProcDec.__new__(AnemoiTransportTendModelEncProcDec)
    model.hidden_names = ["hidden"]
    model.dataset2hidden = defaultdict(lambda: "hidden")
    model.node_attributes = _EmptyNodeAttributes()
    model.condition_on_residual = False

    layout = TensorLayout(grid=0, variables=1)
    sparse_view = TabularSource(
        name="obs",
        values=[torch.ones(2, 1)],
        coordinates=[torch.zeros(2, 2)],
        variables=["a"],
        statistics={},
        layout=layout,
        boundaries=[(slice(0, 2),)],
        timedeltas=[torch.zeros(2)],
    )

    with pytest.raises(NotImplementedError, match="Tendency transport.*sparse"):
        model._assemble_transport_input(sparse_view, sparse_view, batch_size=1, dataset_name="obs")


def test_tendency_transport_forward_network_uses_dense_source_view_override() -> None:
    """The forward pass encodes through the base model's steps, with the transport inputs and conditioning.

    The encoder rows hold the history and the noisy target, and each mapper receives its own conditioning.
    """
    model = AnemoiTransportTendModelEncProcDec.__new__(AnemoiTransportTendModelEncProcDec)
    model.hidden_names = ["hidden"]
    model.dataset2hidden = defaultdict(lambda: "hidden")
    torch.nn.Module.__init__(model)
    model._graph_name_hidden = "hidden"
    model.node_attributes = _EmptyNodeAttributes()
    model.dynamic_node_attributes = {}
    model.condition_on_residual = True
    model.n_step_output = {"data": 1}
    model._internal_input_idx = {"data": torch.tensor([0, 1])}
    model.latent_skip = False
    model.input_datasets = ["data"]
    model.target_datasets = ["data"]
    model.dataset2encoder = {"data": "data"}
    model.encoder2datasets = {"data": ["data"]}
    model.encoder_fusing_strategy = {"data": "none"}
    model.encoder_src_projection = torch.nn.ModuleDict()
    model.dataset2decoder = {"data": "data"}
    model.decoders_target_input = {
        "data": SimpleNamespace(features=[SimpleNamespace(name="encoded_data")]),
    }
    model._hidden_coordinates = lambda hidden_name=None: torch.zeros(5, 2)
    encoder_cond, processor_cond, decoder_cond = object(), object(), object()
    model._build_conditioning_kwargs = lambda *_args, **_kwargs: (
        {"data": {"cond": encoder_cond}},
        {"cond": processor_cond},
        {"data": {"cond": decoder_cond}},
        None,
    )
    model._assemble_target = lambda _input, encoded, target, _target_template, **_kwargs: (
        target.flatten().coordinates,
        encoded,
        None,
        None,
        None,
    )

    class _Residual:
        def __init__(self) -> None:
            self.called = False

        def __call__(self, x, grid_shard_sizes, model_comm_group, n_step_output):
            del grid_shard_sizes, model_comm_group
            self.called = True
            assert n_step_output == 1
            return x

    residual = _Residual()
    model.residual = {"data": residual}

    received = {}

    class _Encoder:
        def __init__(self) -> None:
            self.source_width = None

        def __call__(self, x, **kwargs):
            self.source_width = x[0].shape[-1]
            received["encoder_rows"] = x[0]
            received["encoder"] = kwargs.get("cond")
            return x[0], torch.ones_like(x[1])

    class _Processor:
        def __call__(self, x, **kwargs):
            received["processor"] = kwargs.get("cond")
            return x

    class _Decoder:
        def __call__(self, x, **kwargs):
            received["decoder"] = kwargs.get("cond")
            target_features = x[1]
            return torch.zeros(target_features.shape[0], 2)

    encoder = _Encoder()
    model.encoder = {"data": encoder}
    model.processor = _Processor()
    model.latent_aggregator = SumAggregator(input_channels=4, source_channels={"data": 4})
    model.decoder = {"data": _Decoder()}
    model.decoder_stage_graph_provider = {}
    model.decoder_node_sets = {}
    model.encoder_graph_provider = {"data": _GraphProvider()}
    model.processor_graph_provider = {"hidden": _GraphProvider()}
    model.decoder_graph_provider = {"data": _GraphProvider()}

    layout = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
    batch = build_batch(
        values={"data": torch.randn(1, 2, 1, 3, 2)},
        coordinates={"data": torch.zeros(3, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": layout},
        variables={"data": ["a", "b"]},
        statistics={"data": {}},
    )
    noisy_target = batch.with_data({"data": torch.randn(1, 1, 1, 3, 2)})

    out = model._forward_transport_network(
        batch,
        noisy_target,
        {"data": torch.zeros(1, 1, 1, 1, 1)},
    )

    assert residual.called
    assert encoder.source_width == 14
    # Rows: [history (2 steps x 2 variables) | noisy target (2) | coordinates (4) | residual (4)].
    history = batch["data"].values[0, :, 0].permute(1, 0, 2).reshape(3, 4)
    torch.testing.assert_close(received["encoder_rows"][:, :4], history)
    torch.testing.assert_close(received["encoder_rows"][:, 4:6], noisy_target["data"].values[0, 0, 0])
    assert received["encoder"] is encoder_cond
    assert received["processor"] is processor_cond
    assert received["decoder"] is decoder_cond
    assert isinstance(out, Batch)
    assert out["data"].values.shape == (1, 1, 1, 3, 2)


def test_transport_target_dim_combines_corrupted_target_and_decoding_forcings() -> None:
    """The obs transport decoder consumes outputs + decoding forcings + coordinates."""
    model = _transport_model_stub()
    model.dataset2decoder = {"obs": "obs_decoder"}
    model.decoders_target_input = {
        "obs_decoder": SimpleNamespace(
            dim=16,
            features=[SimpleNamespace(name="coordinates"), SimpleNamespace(name="target_forcings")],
        ),
    }
    model.n_step_output = {"obs": 1}
    model.num_output_channels = {"obs": 3}

    coords_dim = 4
    assert model._calculate_target_dim("obs") == 3 + 12 + coords_dim


@pytest.mark.parametrize("shared_encoder", [False, True])
def test_transport_decoder_combines_corrupted_target_with_explicit_target_features(shared_encoder: bool) -> None:
    model = _transport_model_stub()
    model._graph_name_hidden = "hidden"
    model.node_attributes = _EmptyNodeAttributes()
    model.latent_skip = False
    model.input_datasets = ["obs"]
    model.target_datasets = ["obs"]
    model.dataset2encoder = {"obs": "obs"}
    if shared_encoder:
        # An encoder shared with another dataset projects each dataset's rows to a common width.
        model.encoder2datasets = {"obs": ["obs", "grid"]}
        model.encoder_fusing_strategy = {"obs": "sequential"}
        model.encoder_src_projection = torch.nn.ModuleDict(
            {"obs": torch.nn.ModuleDict({"obs": torch.nn.Linear(22, 4), "grid": torch.nn.Linear(8, 4)})},
        )
    else:
        model.encoder2datasets = {"obs": ["obs"]}
        model.encoder_fusing_strategy = {"obs": "none"}
        model.encoder_src_projection = torch.nn.ModuleDict()
    model.dataset2decoder = {"obs": "obs"}
    model.decoders_target_input = {
        "obs": SimpleNamespace(
            features=[SimpleNamespace(name="coordinates"), SimpleNamespace(name="target_forcings")],
        ),
    }
    model._get_consistent_dim = lambda _batch, dim: 1
    model._resolve_in_out_sharded = lambda batch: {dataset_name: False for dataset_name in batch.keys()}
    model._assert_valid_sharding = lambda *_args, **_kwargs: None
    model._build_conditioning_kwargs = lambda *_args, **_kwargs: ({"obs": {}}, {}, {"obs": {}}, None)
    model._hidden_coordinates = lambda hidden_name=None: torch.zeros(5, 2)
    # The encoder rows are the 3 history nodes followed by the 3 noisy-target nodes.
    model._assemble_transport_input = lambda *_args, **_kwargs: (
        torch.zeros(6, 2),
        torch.zeros(6, 22),
        None,
        None,
        (6,),
        None,
    )

    expected_target_features = torch.zeros(3, 4)
    assembled_views = {}

    def _assemble_target_stub(_input_view, _encoded_data, target_view, _target_template, **_kwargs):
        assembled_views["obs"] = target_view
        return (
            torch.zeros(3, 2),
            expected_target_features,
            None,
            None,
            None,
        )

    model._assemble_target = _assemble_target_stub
    model._assemble_output = lambda _x_out, _x_skip, target, _dtype, _dataset_name: target.clone(
        values=[torch.zeros(3, 1)],
    )

    class _Encoder:
        def __init__(self) -> None:
            self.source_width = None

        def __call__(self, x, **_kwargs):
            self.source_width = x[0].shape[-1]
            return torch.zeros(6, x[0].shape[-1]), torch.ones_like(x[1])

    class _Processor:
        def __call__(self, x, **_kwargs):
            return x

    class _Decoder:
        def __init__(self) -> None:
            self.destination_features = None

        def __call__(self, x, **_kwargs):
            self.destination_features = x[1]
            return torch.zeros(3, 1)

    decoder = _Decoder()
    encoder = _Encoder()
    model.encoder = {"obs": encoder}
    model.processor = _Processor()
    model.latent_aggregator = SumAggregator(input_channels=4, source_channels={"obs": 4})
    model.decoder = {"obs": decoder}
    model.decoder_stage_graph_provider = {}
    model.decoder_node_sets = {}
    model.encoder_graph_provider = {"obs": _GraphProvider()}
    model.processor_graph_provider = {"hidden": _GraphProvider()}
    model.decoder_graph_provider = {"obs": _GraphProvider()}

    layout = TensorLayout(grid=0, variables=1)
    batch = build_batch(
        values={"obs": [torch.ones(3, 1)]},
        coordinates={"obs": [torch.zeros(3, 2)]},
        timedeltas={"obs": [torch.zeros(3)]},
        boundaries={"obs": [(slice(0, 3),)]},
        layouts={"obs": layout},
        variables={"obs": ["a"]},
        statistics={"obs": {}},
    )

    target_forcing = batch.replace(
        "obs",
        batch["obs"].clone(
            values=[torch.full((3, 2), 5.0)],
            variables=["forcing_a", "forcing_b"],
        ),
    )
    model._forward_transport_network(
        batch,
        batch,
        {"obs": torch.zeros(1, 1, 1, 1, 1)},
        target_forcings=target_forcing,
    )

    assert encoder.source_width == (4 if shared_encoder else 22)
    assert decoder.destination_features.shape == (3, 5)
    torch.testing.assert_close(decoder.destination_features[:, 0], torch.ones(3))
    # Explicit target features receive the forcing view; the noisy target is prepended separately.
    assembled_data = assembled_views["obs"].values[0]
    assert assembled_data.shape == (3, 2)
    torch.testing.assert_close(assembled_data, torch.full((3, 2), 5.0))


def test_transport_conditioning_rejects_expanded_condition_shape() -> None:
    """The condition holds one value per sample and member, not one per output step or grid point."""
    expanded_condition = {"data": torch.zeros(2, 4, 3, 7, 1)}

    with pytest.raises(AssertionError, match="Expected condition to have shape"):
        condition_batch_shape(expanded_condition)


class AddOneProcessor(torch.nn.Module):
    """Stands in for a processor: adds one to every value of the source it is given."""

    def forward(self, view, in_place: bool = True, **_kwargs):
        assert in_place is False
        return view.clone(values=view.values + 1)


def test_predict_step_samples_onto_the_target_and_postprocesses() -> None:
    """predict_step samples onto the target templates, conditioned on the normalised forcings, and post-processes."""
    model = _transport_model_stub()
    _configure_sampling_model(model, {"ds_a": (2, 3, 4)})
    model.n_step_output = {"ds_a": 1}

    x = _sampling_batch(model, {"ds_a": torch.zeros(1, 2, 1, 4, 2)})
    target_template = _target_template(model, {"ds_a": torch.zeros(1, 2, 1, 4, 2)})
    target_forcing = _sampling_batch(model, {"ds_a": torch.zeros(1, 1, 1, 4, 2)})
    captured = {}

    def _sample(x_sampled, **kwargs):
        captured["x"] = x_sampled
        captured.update(kwargs)
        return Batch({"ds_a": kwargs["target_template"]["ds_a"].unflatten(torch.full((4, 3), 5.0))})

    model.sample = _sample

    out = model.predict_step(
        x=x,
        target_template=target_template,
        target_forcing=target_forcing,
        pre_processors=torch.nn.ModuleDict({"ds_a": AddOneProcessor()}),
        post_processors=torch.nn.ModuleDict({"ds_a": AddOneProcessor()}),
        model_comm_group=None,
        gather_out=True,
        sampler_params={"sampler": "heun"},
    )

    # Inputs and target forcings are normalised before sampling.
    torch.testing.assert_close(captured["x"]["ds_a"].values, torch.ones(1, 2, 1, 4, 2))
    torch.testing.assert_close(captured["target_forcings"]["ds_a"].values, torch.ones(1, 1, 1, 4, 2))
    # The templates give the nodes to sample onto.
    assert captured["target_template"] is target_template
    assert captured["sampler_params"] == {"sampler": "heun"}
    # The sample is post-processed and returned as a Batch on the target nodes.
    assert isinstance(out, Batch)
    torch.testing.assert_close(out["ds_a"].values, torch.full((1, 1, 1, 4, 3), 6.0))
    assert out["ds_a"].variables == list(model.data_indices["ds_a"].model.output.ordered_names)


def test_predict_step_passes_pre_processors_to_sampled_to_physical() -> None:
    """Tendency models need the pre-processors to apply output constraints to the rebuilt states."""
    model = _transport_model_stub()
    _configure_sampling_model(model, {"ds_a": (2, 3, 4)})
    model.n_step_output = {"ds_a": 1}
    x = _sampling_batch(model, {"ds_a": torch.zeros(1, 2, 1, 4, 2)})
    target_template = _target_template(model, {"ds_a": torch.zeros(1, 2, 1, 4, 2)})
    model.sample = lambda _x, **kwargs: Batch({"ds_a": kwargs["target_template"]["ds_a"].unflatten(torch.zeros(4, 3))})
    captured = {}

    def _sampled_to_physical(sampled, _x, _post_processors, **kwargs):
        captured.update(kwargs)
        return sampled

    model._sampled_to_physical = _sampled_to_physical
    pre_processors = torch.nn.ModuleDict({"ds_a": AddOneProcessor()})

    model.predict_step(
        x=x,
        target_template=target_template,
        pre_processors=pre_processors,
        post_processors=torch.nn.ModuleDict({"ds_a": AddOneProcessor()}),
        model_comm_group=None,
        gather_out=False,
    )

    assert captured["pre_processors"] is pre_processors


def test_predict_step_runs_without_target_forcings() -> None:
    """Without forcings, predict_step samples with an empty decoder conditioning."""
    model = _transport_model_stub()
    _configure_sampling_model(model, {"ds_a": (2, 3, 4)})
    model.n_step_output = {"ds_a": 1}
    captured = {}

    def _sample(_x, **kwargs):
        captured.update(kwargs)
        return Batch({"ds_a": kwargs["target_template"]["ds_a"].unflatten(torch.zeros(4, 3))})

    model.sample = _sample

    model.predict_step(
        x=_sampling_batch(model, {"ds_a": torch.zeros(1, 2, 1, 4, 2)}),
        target_template=_target_template(model, {"ds_a": torch.zeros(1, 2, 1, 4, 2)}),
        pre_processors=torch.nn.ModuleDict({"ds_a": AddOneProcessor()}),
        post_processors=torch.nn.ModuleDict({"ds_a": AddOneProcessor()}),
    )

    assert list(captured["target_forcings"].keys()) == []


def test_transport_models_reject_configured_boundings() -> None:
    model = _transport_model_stub()
    model.boundings = torch.nn.ModuleDict(
        {"grid": torch.nn.Sequential(), "obs": torch.nn.Sequential(torch.nn.ReLU())},
    )

    with pytest.raises(ValueError, match=r"not supported for transport models.*'obs'"):
        model._assert_no_boundings()


def test_transport_models_accept_empty_boundings() -> None:
    model = _transport_model_stub()
    model.boundings = torch.nn.ModuleDict({"grid": torch.nn.Sequential()})

    model._assert_no_boundings()


def test_predict_step_accepts_the_interface_arguments() -> None:
    """Every argument the model interface passes to predict_step has a matching parameter."""
    parameters = inspect.signature(AnemoiTransportModelEncProcDec.predict_step).parameters
    interface_arguments = {
        "x",
        "target_template",
        "target_forcing",
        "pre_processors",
        "post_processors",
        "model_comm_group",
        "gather_out",
        "statistics_tendencies",
        "spatial_pre_processors",
    }
    assert interface_arguments <= set(parameters)


def test_sample_passes_zero_terminated_schedule_to_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummySchedule(schedules.SigmaSchedule):
        def __init__(self, sigma_max: float, sigma_min: float, num_steps: int):
            super().__init__(sigma_max=sigma_max, sigma_min=sigma_min, num_steps=num_steps)

        def _build_schedule(self, device=None, dtype_compute: torch.dtype = torch.float64):
            return torch.linspace(1.0, 0.1, self.num_steps, device=device, dtype=dtype_compute)

    class DummySampler:
        def __init__(self, dtype: torch.dtype = torch.float64, **kwargs):
            del kwargs
            self.dtype = dtype

        def sample(
            self,
            x: Batch,
            y: Batch,
            sigmas: torch.Tensor,
            denoising_fn,
            model_comm_group=None,
            **kwargs,
        ):
            del denoising_fn, model_comm_group, kwargs
            assert isinstance(sigmas, torch.Tensor)
            assert sigmas.shape == (5,)
            assert sigmas[-1] == 0.0
            for dataset_name, y_data in ((n, s.values) for n, s in y.items()):
                assert y_data.dtype == sigmas.dtype
                assert y_data.shape[:4] == (
                    x[dataset_name].values.shape[0],
                    2,
                    x[dataset_name].values.shape[2],
                    x[dataset_name].values.shape[-2],
                )
            return y

    model = _transport_model_stub()
    model.inference_defaults = {
        "sampling_schedule": {
            "schedule_type": "dummy",
            "sigma_max": 1.0,
            "sigma_min": 0.1,
            "num_steps": 4,
        },
        "sampler": {"sampler": "dummy"},
    }
    model.n_step_output = {"ds_a": 2, "ds_b": 2}
    model.num_output_channels = {"ds_a": 3, "ds_b": 4}
    model.transport_model_objective = EDMDiffusionModelObjective()
    model.edm = EdmSettings(sigma_data=1.0)
    model._forward_transport_network = lambda *_args, **_kwargs: None
    _configure_sampling_model(model, {"ds_a": (6, 3, 5), "ds_b": (5, 4, 7)})

    monkeypatch.setitem(schedules.SIGMA_SCHEDULES, "dummy", DummySchedule)
    monkeypatch.setitem(transport_samplers.DIFFUSION_SAMPLERS, "dummy", DummySampler)

    x = {
        "ds_a": torch.randn(1, 3, 1, 5, 6, dtype=torch.float32),
        "ds_b": torch.randn(1, 3, 1, 7, 5, dtype=torch.float32),
    }

    out = model.sample(_sampling_batch(model, x), target_template=_target_template(model, x))
    assert set(out.keys()) == {"ds_a", "ds_b"}


def test_edm_sparse_sampling_uses_target_template_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    class SpySampler:
        def __init__(self, dtype: torch.dtype = torch.float64, **kwargs):
            del kwargs
            self.dtype = dtype

        def sample(
            self,
            x: Batch,
            y: Batch,
            sigmas: torch.Tensor,
            denoising_fn,
            model_comm_group=None,
            **kwargs,
        ):
            del x, sigmas, denoising_fn, model_comm_group, kwargs
            assert [tuple(sample.shape) for sample in y["obs"].values] == [(3, 1), (1, 1)]
            assert [tuple(coords.shape) for coords in y["obs"].coordinates] == [(3, 2), (1, 2)]
            return y

    model = _transport_model_stub()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "linear", "sigma_max": 1.0, "sigma_min": 0.1, "num_steps": 2},
        "sampler": {"sampler": "spy"},
    }
    model.n_step_output = {"obs": 1}
    model.num_output_channels = {"obs": 1}
    model.transport_model_objective = EDMDiffusionModelObjective()
    model.edm = EdmSettings(sigma_data=1.0)
    _configure_sampling_model(model, {"obs": (2, 1, 1)})

    monkeypatch.setitem(transport_samplers.DIFFUSION_SAMPLERS, "spy", SpySampler)

    x = _sparse_batch(name="obs", data_shapes=[(2, 2), (4, 2)], variables=["in_0", "in_1"])
    target_template = _sparse_target_template(name="obs", node_counts=[3, 1], variables=["out_0"])

    out = model.sample(x, target_template=target_template)

    assert [tuple(sample.shape) for sample in out["obs"].values] == [(3, 1), (1, 1)]


def test_flow_matching_sparse_sampling_uses_target_template_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SpyVectorFieldSampler:
        def __init__(self, dtype: torch.dtype = torch.float64, **kwargs):
            del kwargs
            self.dtype = dtype

        def sample(
            self,
            x: Batch,
            y: Batch,
            times: torch.Tensor,
            vector_field_fn,
            model_comm_group=None,
            **kwargs,
        ):
            del x, times, vector_field_fn, model_comm_group, kwargs
            assert [tuple(sample.shape) for sample in y["obs"].values] == [(5, 1), (2, 1)]
            assert [tuple(coords.shape) for coords in y["obs"].coordinates] == [(5, 2), (2, 2)]
            return y

    model = _transport_model_stub()
    model.transport_model_objective = FlowMatchingModelObjective()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "unit_time", "num_steps": 2},
        "sampler": {"sampler": "spy_vector"},
    }
    model.n_step_output = {"obs": 1}
    model.num_output_channels = {"obs": 1}
    _configure_sampling_model(model, {"obs": (2, 1, 1)})

    monkeypatch.setitem(transport_samplers.VECTOR_FIELD_SAMPLERS, "spy_vector", SpyVectorFieldSampler)

    x = _sparse_batch(name="obs", data_shapes=[(2, 2), (4, 2)], variables=["in_0", "in_1"])
    target_template = _sparse_target_template(name="obs", node_counts=[5, 2], variables=["out_0"])

    out = model.sample(x, target_template=target_template)

    assert [tuple(sample.shape) for sample in out["obs"].values] == [(5, 1), (2, 1)]


def test_transport_sampling_requires_target_template() -> None:
    model = _transport_model_stub()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "linear", "sigma_max": 1.0, "sigma_min": 0.1, "num_steps": 2},
        "sampler": {"sampler": "heun"},
    }
    model.n_step_output = {"data": 1}
    model.num_output_channels = {"data": 1}
    model.transport_model_objective = EDMDiffusionModelObjective()
    model.edm = EdmSettings(sigma_data=1.0)
    _configure_sampling_model(model, {"data": (1, 1, 2)})

    x = _sampling_batch(model, {"data": torch.randn(1, 1, 1, 2, 1)})

    with pytest.raises(TypeError, match="target_template"):
        model.sample(x)


def test_tendency_sparse_sampling_rejects_sparse_obs(monkeypatch: pytest.MonkeyPatch) -> None:
    class CallingSampler:
        def __init__(self, dtype: torch.dtype = torch.float64, **kwargs):
            del kwargs
            self.dtype = dtype

        def sample(
            self,
            x: Batch,
            y: Batch,
            sigmas: torch.Tensor,
            denoising_fn,
            model_comm_group=None,
            **kwargs,
        ):
            del sigmas, kwargs
            return denoising_fn(
                x,
                y,
                {"obs": torch.ones(2, 1, 1, 1, 1)},
                model_comm_group,
            )

    model = AnemoiTransportTendModelEncProcDec.__new__(AnemoiTransportTendModelEncProcDec)
    model.hidden_names = ["hidden"]
    model.dataset2hidden = defaultdict(lambda: "hidden")
    model.transport_model_objective = EDMDiffusionModelObjective()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "linear", "sigma_max": 1.0, "sigma_min": 0.1, "num_steps": 2},
        "sampler": {"sampler": "calling"},
    }
    model.edm = EdmSettings(sigma_data=1.0)
    model.n_step_output = {"obs": 1}
    model.num_output_channels = {"obs": 1}
    model._graph_name_hidden = "hidden"
    model.node_attributes = _EmptyNodeAttributes()
    model._hidden_coordinates = lambda hidden_name=None: torch.zeros(5, 2)
    model._get_consistent_dim = lambda _batch, dim: 2 if dim == 0 else 1
    model._resolve_in_out_sharded = lambda batch: {dataset_name: False for dataset_name in batch.keys()}
    model._assert_valid_sharding = lambda *_args, **_kwargs: None
    model._build_conditioning_kwargs = lambda *_args, **_kwargs: ({"obs": {}}, {}, {"obs": {}}, None)
    model.input_datasets = ["obs"]
    model.encoder2datasets = {"obs": ["obs"]}
    model.encoder_fusing_strategy = {"obs": "none"}
    model.encoder_src_projection = {}
    _configure_sampling_model(model, {"obs": (2, 1, 1)})

    monkeypatch.setitem(transport_samplers.DIFFUSION_SAMPLERS, "calling", CallingSampler)

    x = _sparse_batch(name="obs", data_shapes=[(2, 2), (4, 2)], variables=["in_0", "in_1"])
    target_template = _sparse_target_template(name="obs", node_counts=[3, 1], variables=["out_0"])

    with pytest.raises(NotImplementedError, match="Tendency transport.*sparse"):
        model.sample(x, target_template=target_template)


def test_sample_dispatches_flow_matching_to_default_heun_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyVectorFieldSampler:
        def __init__(self, dtype: torch.dtype = torch.float64, **kwargs):
            del kwargs
            self.dtype = dtype

        def sample(
            self,
            x: Batch,
            y: Batch,
            times: torch.Tensor,
            vector_field_fn,
            model_comm_group=None,
            **kwargs,
        ):
            del kwargs
            assert times.shape == (4,)
            assert times[0] == 0.0
            assert times[-1] == 1.0
            torch.testing.assert_close(y["ds_a"].data, torch.zeros_like(y["ds_a"].data))
            return vector_field_fn(
                x,
                y,
                {"ds_a": torch.zeros(1, 1, 1, 1, 1)},
                model_comm_group,
            )

    model = _transport_model_stub()
    model.transport_model_objective = FlowMatchingModelObjective()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "unit_time", "num_steps": 3},
        "sampler": {"sampler": "heun"},
    }
    model.n_step_output = {"ds_a": 2}
    model.num_output_channels = {"ds_a": 3}
    model._forward_transport_network = lambda _x, y, *_args, **_kwargs: y
    _configure_sampling_model(model, {"ds_a": (6, 3, 5)})
    model.draw_sampling_noise = lambda x, **_kwargs: {
        "ds_a": torch.zeros(
            x["ds_a"].values.shape[0],
            model.n_step_output["ds_a"],
            x["ds_a"].values.shape[2],
            x["ds_a"].values.shape[-2],
            model.num_output_channels["ds_a"],
            device=x["ds_a"].values.device,
            dtype=x["ds_a"].values.dtype,
        )
    }

    monkeypatch.setitem(transport_samplers.VECTOR_FIELD_SAMPLERS, "heun", DummyVectorFieldSampler)

    x = {"ds_a": torch.randn(1, 3, 1, 5, 6, dtype=torch.float32)}

    out = model.sample(_sampling_batch(model, x), target_template=_target_template(model, x))

    assert set(out.keys()) == {"ds_a"}
    assert out["ds_a"].data.shape == (1, 2, 1, 5, 3)


def test_sample_can_use_vector_field_sampler_for_flow_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyVectorFieldSampler:
        def __init__(self, dtype: torch.dtype = torch.float64, **kwargs):
            del kwargs
            self.dtype = dtype

        def sample(
            self,
            x: Batch,
            y: Batch,
            times: torch.Tensor,
            vector_field_fn,
            model_comm_group=None,
            **kwargs,
        ):
            del kwargs
            assert times.shape == (4,)
            assert times[0] == 0.0
            assert times[-1] == 1.0
            torch.testing.assert_close(y["ds_a"].data, torch.zeros_like(y["ds_a"].data))
            return vector_field_fn(
                x,
                y,
                {"ds_a": torch.zeros(1, 1, 1, 1, 1)},
                model_comm_group,
            )

    model = _transport_model_stub()
    model.transport_model_objective = FlowMatchingModelObjective()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "unit_time", "num_steps": 3},
        "sampler": {"sampler": "heun"},
    }
    model.n_step_output = {"ds_a": 2}
    model.num_output_channels = {"ds_a": 3}
    model._forward_transport_network = lambda _x, y, *_args, **_kwargs: y
    _configure_sampling_model(model, {"ds_a": (6, 3, 5)})
    model.draw_sampling_noise = lambda x, **_kwargs: {
        "ds_a": torch.zeros(
            x["ds_a"].values.shape[0],
            model.n_step_output["ds_a"],
            x["ds_a"].values.shape[2],
            x["ds_a"].values.shape[-2],
            model.num_output_channels["ds_a"],
            device=x["ds_a"].values.device,
            dtype=x["ds_a"].values.dtype,
        )
    }

    monkeypatch.setitem(transport_samplers.VECTOR_FIELD_SAMPLERS, "dummy_vector", DummyVectorFieldSampler)

    x = {"ds_a": torch.randn(1, 3, 1, 5, 6, dtype=torch.float32)}

    out = model.sample(
        _sampling_batch(model, x),
        target_template=_target_template(model, x),
        sampler_params={"sampler": "dummy_vector"},
    )

    assert set(out.keys()) == {"ds_a"}
    assert out["ds_a"].data.shape == (1, 2, 1, 5, 3)


def test_flow_matching_objective_returns_raw_velocity_prediction() -> None:
    """The flow-matching model objective leaves velocity predictions in model-output space.

    The model hands the objective its network with the further forward arguments already bound.
    """
    given_target = build_batch(
        values={"data": torch.full((1, 1, 1, 2, 1), 2.0)},
        coordinates={"data": torch.zeros(2, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": ["x"]},
        statistics={"data": {}},
    )
    time = {"data": torch.full_like(given_target["data"].values, 0.25)}
    velocity = given_target.with_data({"data": torch.full_like(given_target["data"].values, 0.5)})
    marker = object()

    def _forward_transport_network(
        _x: Batch,
        noisy_target: Batch,
        condition: dict[str, torch.Tensor],
        **_kwargs,
    ) -> Batch:
        assert noisy_target is given_target
        assert condition is time
        assert _kwargs["marker"] is marker
        return velocity

    model = _transport_model_stub()
    model._forward_transport_network = _forward_transport_network
    model.transport_model_objective = FlowMatchingModelObjective()

    out = model.forward(
        given_target.with_data({"data": torch.zeros_like(given_target["data"].values)}),
        given_target,
        time,
        marker=marker,
    )

    assert out is velocity


def test_flow_matching_samples_differ_because_the_source_is_random() -> None:
    """Every sample starts from new Gaussian noise, so the same input gives different members."""
    model = _transport_model_stub()
    model.transport_model_objective = FlowMatchingModelObjective()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "unit_time", "num_steps": 3},
        "sampler": {"sampler": "heun"},
    }
    model.n_step_output = {"ds_a": 1}
    model.num_output_channels = {"ds_a": 3}
    # A velocity that depends only on the noisy target: all randomness comes from the starting noise.
    model._forward_transport_network = lambda _x, y, *_args, **_kwargs: y.map_data(torch.zeros_like)
    _configure_sampling_model(model, {"ds_a": (3, 3, 5)})
    x = {"ds_a": torch.randn(1, 2, 1, 5, 3, dtype=torch.float32)}
    batch = _sampling_batch(model, x)
    template = _target_template(model, x)

    first = model.sample(batch, target_template=template)["ds_a"].values
    second = model.sample(batch, target_template=template)["ds_a"].values

    assert first.shape == (1, 1, 1, 5, 3)
    assert not torch.equal(first, second)


def test_noise_embedding_is_computed_in_float32_under_bfloat16_autocast() -> None:
    """The embedding and its MLP run in float32; the result is handed on in the autocast dtype."""
    model = _transport_model_stub()
    model.noise_channels = 32
    model.noise_cond_dim = 16
    model.noise_embedder = SinusoidalEmbeddings(num_channels=32, max_period=1000, scale=1000.0)
    model.noise_cond_mlp = model._create_noise_conditioning_mlp()
    time = torch.rand(2, 3, 1)
    in_float32 = model.noise_cond_mlp(model.noise_embedder(time))

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        under_autocast = model._embed_noise_conditioning(time)
        all_bfloat16 = model.noise_cond_mlp(model.noise_embedder(time))

    assert under_autocast.dtype == torch.bfloat16
    assert torch.equal(under_autocast, in_float32.to(torch.bfloat16))
    assert not torch.equal(all_bfloat16, under_autocast)
    torch.testing.assert_close(model._embed_noise_conditioning(time), in_float32)


@pytest.mark.parametrize("sampler", ["euler", "heun"])
def test_flow_matching_sampling_retraces_the_training_path(sampler: str) -> None:
    """With the exact velocity, sampling visits the training states and ends on the target.

    The network is replaced by the velocity that ``flow_matching_clean`` follows from the current
    state at time ``t`` to the target at time 1. Every noisy target the sampler passes to the network must
    then be the training noisy target ``flow_matching_noisy_target`` between the starting noise and the target,
    and the last noisy target must be the target. A reversed time grid, or a network given ``1 - t``,
    leaves that path.
    """
    model = _transport_model_stub()
    model.transport_model_objective = FlowMatchingModelObjective()
    model.inference_defaults = {
        "sampling_schedule": {"schedule_type": "unit_time", "num_steps": 4},
        "sampler": {"sampler": sampler},
    }
    model.n_step_output = {"ds_a": 1}
    model.num_output_channels = {"ds_a": 3}
    target = torch.randn(1, 1, 1, 5, 3, dtype=torch.float64)
    visited = []

    def _exact_velocity(_x: Batch, noisy_target: Batch, time: dict[str, torch.Tensor], *_args, **_kwargs) -> Batch:
        t = time["ds_a"].to(torch.float64)
        visited.append((t, noisy_target["ds_a"].values.to(torch.float64)))
        return noisy_target.map_data(lambda data: ((target - data.to(torch.float64)) / (1.0 - t)).to(data.dtype))

    model._forward_transport_network = _exact_velocity
    _configure_sampling_model(model, {"ds_a": (3, 3, 5)})
    x = {"ds_a": torch.randn(1, 2, 1, 5, 3, dtype=torch.float32)}
    batch = _sampling_batch(model, x)
    template = _target_template(model, x)

    sampled = model.sample(batch, target_template=template)["ds_a"].values

    first_time, noise = visited[0]
    assert first_time.flatten()[0].item() == 0.0
    assert len(visited) == (4 if sampler == "euler" else 7)
    for t, noisy_target in visited:
        torch.testing.assert_close(noisy_target, flow_matching_noisy_target(noise, target, t), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sampled.to(torch.float64), target, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("sampler_name", "sampler_config"),
    [
        ("heun", {"S_churn": 0.0, "S_min": 0.0, "S_max": float("inf"), "S_noise": 1.0}),
        ("dpmpp_2m", {}),
    ],
)
def test_sample_end_to_end_multi_dataset_real_sampler(
    sampler_name: str,
    sampler_config: dict[str, float],
) -> None:
    model = _transport_model_stub()
    model.inference_defaults = {
        "sampling_schedule": {
            "schedule_type": "linear",
            "sigma_max": 1.0,
            "sigma_min": 0.02,
            "num_steps": 6,
        },
        "sampler": {"sampler": sampler_name, **sampler_config},
    }
    model.n_step_output = {"dataset_a": 2, "dataset_b": 2}
    model.num_output_channels = {"dataset_a": 3, "dataset_b": 2}
    model.transport_model_objective = EDMDiffusionModelObjective()
    model.edm = EdmSettings(sigma_data=1.0)
    _configure_sampling_model(model, {"dataset_a": (4, 3, 5), "dataset_b": (6, 2, 7)})

    def _network(
        x: Batch,
        noisy_target: Batch,
        condition: dict[str, torch.Tensor],
        model_comm_group=None,
        target_forcings=None,
    ) -> Batch:
        del model_comm_group, target_forcings
        out = {}
        for dataset_name, target_data in ((n, s.values) for n, s in noisy_target.items()):
            condition_data = condition[dataset_name]
            assert condition_data.shape == (
                target_data.shape[0],
                1,
                target_data.shape[2],
                1,
                1,
            )
            # The noise level keeps at least float32, and the noised target follows it.
            assert condition_data.dtype == torch.promote_types(x[dataset_name].values.dtype, torch.float32)
            assert target_data.dtype == condition_data.dtype
            out[dataset_name] = 0.8 * target_data + 0.02 * condition_data
        return noisy_target.with_data(out)

    model._forward_transport_network = _network

    x = {
        "dataset_a": torch.randn(2, 3, 1, 5, 4, dtype=torch.float32),
        "dataset_b": torch.randn(2, 2, 1, 7, 6, dtype=torch.bfloat16),
    }

    out = model.sample(_sampling_batch(model, x), target_template=_target_template(model, x))

    assert set(out.keys()) == set(x.keys())
    assert out["dataset_a"].values.shape == (2, 2, 1, 5, 3)
    assert out["dataset_b"].values.shape == (2, 2, 1, 7, 2)
    assert out["dataset_a"].values.dtype == x["dataset_a"].dtype
    assert out["dataset_b"].values.dtype == x["dataset_b"].dtype
    assert torch.isfinite(out["dataset_a"].values).all()
    assert torch.isfinite(out["dataset_b"].values).all()


def test_sampling_statistics_follow_output_variable_order() -> None:
    model = _transport_model_stub()
    _configure_sampling_model(model, {"data": (2, 2, 3)})
    model.n_step_output = {"data": 1}
    template = _target_template(model, {"data": torch.zeros(1, 1, 1, 3, 2)})
    model.data_indices["data"].model.output.ordered_names = ("out_1", "in_0")
    model.statistics["data"] = {
        "mean": torch.tensor([10.0, 20.0, 30.0, 40.0]),
        "stdev": torch.tensor([1.0, 2.0, 3.0, 4.0]),
    }
    model.num_output_channels = {"data": 2}
    templates = model._sampling_templates(template, _sampling_batch(model, {"data": torch.zeros(1, 1, 1, 3, 2)}))
    assert templates["data"].variables == ["out_1", "in_0"]
    torch.testing.assert_close(templates["data"].statistics["mean"], torch.tensor([40.0, 10.0]))
    torch.testing.assert_close(templates["data"].statistics["stdev"], torch.tensor([4.0, 1.0]))


def test_sampling_allows_empty_statistics_for_unprocessed_data() -> None:
    model = _transport_model_stub()
    _configure_sampling_model(model, {"data": (1, 1, 3)})
    model.n_step_output = {"data": 1}
    model.statistics["data"] = {}
    template = _target_template(model, {"data": torch.zeros(1, 1, 1, 3, 1)})
    model.num_output_channels = {"data": 1}
    noise = model.draw_sampling_noise(
        _sampling_batch(model, {"data": torch.zeros(1, 1, 1, 3, 1)}),
        target_template=template,
    )
    assert noise["data"].statistics == {}
    assert noise["data"].values.shape == (1, 1, 1, 3, 1)


def test_sampling_batch_preserves_sparse_ensemble_template_layout() -> None:
    model = _transport_model_stub()
    _configure_sampling_model(model, {"obs": (1, 1, 3)})
    model.is_dataset_static["obs"] = False
    layout = TensorLayout(ensemble=0, grid=1, variables=2)
    coordinates = [torch.zeros(3, 2), torch.ones(2, 2)]
    obs = build_batch(
        values={"obs": [torch.empty(2, 3, 0), torch.empty(2, 2, 0)]},
        layouts={"obs": layout},
        coordinates={"obs": coordinates},
        timedeltas={"obs": [torch.zeros(3), torch.zeros(2)]},
        boundaries={"obs": [(slice(0, 3),), (slice(0, 2),)]},
        variables={"obs": []},
    )
    model.num_output_channels = {"obs": 1}
    model.n_step_output = {"obs": 1}

    batch = model.draw_sampling_noise(obs, target_template=_templates(obs))

    assert batch["obs"].layout == layout
    assert batch["obs"].ensemble_size == 2
    assert [coords.shape[0] for coords in batch["obs"].coordinates] == [3, 2]
    assert [sample.shape for sample in batch["obs"].values] == [(2, 3, 1), (2, 2, 1)]


def test_sampling_noise_describes_interface_templates_in_output_variables() -> None:
    """Templates as the inference interface builds them give noise in the model's output variables."""
    model = _transport_model_stub()
    _configure_sampling_model(model, {"ds": (2, 3, 4)})
    model.n_step_output = {"ds": 2}
    model.num_output_channels = {"ds": 3}
    # Per-sample layout, no data, input-side variables; templates of datasets that are not decoded are skipped.
    template = GriddedTemplate(
        name="ds",
        variables=["in_0"],
        layout=TensorLayout(time=0, ensemble=1, grid=2, variables=3),
        coordinates=torch.zeros(4, 2),
        batch_size=1,
        ensemble_size=1,
        time_size=2,
    )
    x = _sampling_batch(model, {"ds": torch.zeros(1, 2, 1, 4, 2)})

    batch = model.draw_sampling_noise(x, target_template={"ds": template, "input_only": template})

    assert list(batch.keys()) == ["ds"]
    noise = batch["ds"]
    assert noise.variables == ["out_0", "out_1", "out_2"]
    assert noise.layout == TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
    assert noise.values.shape == (1, 2, 1, 4, 3)


def test_sampling_noise_rejects_a_template_with_the_wrong_number_of_steps() -> None:
    model = _transport_model_stub()
    _configure_sampling_model(model, {"ds": (2, 3, 4)})
    model.n_step_output = {"ds": 2}
    model.num_output_channels = {"ds": 3}
    template = GriddedTemplate(
        name="ds",
        variables=["in_0"],
        layout=TensorLayout(time=0, ensemble=1, grid=2, variables=3),
        coordinates=torch.zeros(4, 2),
        batch_size=1,
        ensemble_size=1,
        time_size=1,
    )
    x = _sampling_batch(model, {"ds": torch.zeros(1, 2, 1, 4, 2)})

    with pytest.raises(ValueError, match="describes 1 step"):
        model.draw_sampling_noise(x, target_template={"ds": template})


def test_sample_rejects_unknown_keyword_arguments() -> None:
    """Sampler and schedule settings go in sampler_params and schedule_params; a stray keyword is an error."""
    model = _transport_model_stub()
    model.transport_model_objective = FlowMatchingModelObjective()

    with pytest.raises(TypeError, match="num_steps"):
        model.sample(None, target_template={}, num_steps=20)


def _residual_case(model: AnemoiTransportModelEncProcDec) -> tuple[torch.Tensor, object]:
    """Zero network output for 2 prognostic variables and 1 diagnostic, and a residual on the prognostic ones."""
    model._internal_output_idx = {"data": [0, 1]}
    model._internal_input_idx = {"data": [0, 1]}
    target = build_batch(
        values={"data": torch.zeros(1, 1, 1, 4, 3)},
        coordinates={"data": torch.zeros(4, 2)},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": ["prog_a", "prog_b", "diag"]},
    )["data"]
    x_skip = torch.arange(8, dtype=torch.float32).reshape(1, 1, 1, 4, 2) + 1.0
    return x_skip, target


def test_state_transport_output_adds_the_residual_to_the_prognostic_variables() -> None:
    model = _transport_model_stub()
    x_skip, target = _residual_case(model)

    pred = model._assemble_output(torch.zeros(4, 3), x_skip, target, torch.float32, "data")

    torch.testing.assert_close(pred.values[..., :2], x_skip)
    torch.testing.assert_close(pred.values[..., 2], torch.zeros(1, 1, 1, 4))


def test_tendency_transport_output_leaves_the_residual_out() -> None:
    """The tendency model uses the residual for conditioning and the reference state only."""
    model = AnemoiTransportTendModelEncProcDec.__new__(AnemoiTransportTendModelEncProcDec)
    torch.nn.Module.__init__(model)
    x_skip, target = _residual_case(model)

    pred = model._assemble_output(torch.zeros(4, 3), x_skip, target, torch.float32, "data")

    torch.testing.assert_close(pred.values, torch.zeros(1, 1, 1, 4, 3))


def _gridded_batch(name: str, batch: int, members: int, grid: int) -> Batch:
    return build_batch(
        values={name: torch.empty(batch, 1, members, grid, 1)},
        coordinates={name: torch.zeros(grid, 2)},
        metadata={"static_coords": frozenset({name})},
        layouts={name: TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={name: ["a"]},
        statistics={name: {}},
    )


def test_transport_conditioning_of_an_input_only_dataset() -> None:
    """A dataset the model only reads is conditioned on its own nodes and shares the hidden-node conditioning."""
    model = _transport_model_stub()
    model.static_graph_geometry = stub_graph_geometry(data=4, extra=3, hidden=5)
    model._embed_noise_conditioning = lambda sigma: (
        torch.arange(sigma.shape[0], dtype=sigma.dtype).view(-1, 1, 1).expand(*sigma.shape[:-1], 2)
    )
    x = Batch({**_gridded_batch("data", 2, 1, 4), **_gridded_batch("extra", 2, 1, 3)})
    target = _gridded_batch("data", 2, 1, 4)
    condition = {"data": torch.zeros(2, 1, 1, 1, 1)}

    fwd_mapper_kwargs, processor_kwargs, bwd_mapper_kwargs, _ = model._build_conditioning_kwargs(x, target, condition)

    extra_cond, extra_hidden_cond = fwd_mapper_kwargs["extra"]["cond"]
    torch.testing.assert_close(extra_cond[:, 0], torch.tensor([0.0] * 3 + [1.0] * 3))
    assert "extra" not in bwd_mapper_kwargs
    # The hidden-node conditioning is built once and handed to every mapper and the processor.
    assert extra_hidden_cond is fwd_mapper_kwargs["data"]["cond"][1] is processor_kwargs["cond"]
    torch.testing.assert_close(processor_kwargs["cond"][:, 0], torch.tensor([0.0] * 5 + [1.0] * 5))


def test_transport_edge_conditioning_covers_every_edge() -> None:
    graph = HeteroData()
    graph["data"].num_nodes = 4
    graph["hidden"].num_nodes = 3
    for edges, num_edges in [
        (("data", "to", "hidden"), 6),
        (("hidden", "to", "data"), 5),
        (("hidden", "to", "hidden"), 7),
    ]:
        graph[edges].edge_index = torch.zeros(2, num_edges, dtype=torch.long)
    model = _transport_model_stub()
    model.static_graph_geometry = StaticGraphGeometry(graph, coordinate_node_names=[])
    rows = torch.arange(4.0).reshape(4, 1)  # 2 samples x 2 members

    conditioning = model._edge_conditioning(rows, "data", "hidden")

    assert {edges: cond.shape for edges, cond in conditioning.items()} == {
        ("data", "to", "hidden"): (4 * 6, 1),
        ("hidden", "to", "data"): (4 * 5, 1),
        ("hidden", "to", "hidden"): (4 * 7, 1),
    }
    torch.testing.assert_close(conditioning[("hidden", "to", "data")][:, 0], torch.arange(4.0).repeat_interleave(5))
