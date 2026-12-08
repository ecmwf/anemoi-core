# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from unittest.mock import MagicMock

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf
from scipy import sparse
from torch_geometric.data import HeteroData

from anemoi.models.data import Source
from anemoi.models.data.batch import Batch
from anemoi.models.data.layout import TensorLayout
from anemoi.models.data.sources import BaseTemplate
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.models.data.utils import apply_pairwise
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.interface import AnemoiModelInterface
from anemoi.models.layers.graph import StaticGraphGeometry
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportModelEncProcDec
from anemoi.models.models.transport_encoder_processor_decoder import AnemoiTransportTendModelEncProcDec
from anemoi.models.preprocessing import Processors
from anemoi.models.preprocessing.imputer import InputImputer
from anemoi.models.preprocessing.normalizer import InputNormalizer
from anemoi.models.transport import EdmSettings
from anemoi.models.transport.objectives import EDMDiffusionModelObjective
from anemoi.models.transport.objectives import FlowMatchingModelObjective
from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import LossGradientScaler
from anemoi.training.losses import MAELoss
from anemoi.training.losses import MSELoss
from anemoi.training.losses import RMSELoss
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.multiscale import MultiscaleLossWrapper
from anemoi.training.losses.scalers.base_scaler import BaseUpdatingScaler
from anemoi.training.tasks import Autoencoder
from anemoi.training.tasks import Forecaster
from anemoi.training.tasks import TemporalDownscaler
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.train.methods.edm_diffusion import EDMDiffusionTransportObjective
from anemoi.training.train.methods.ensemble import EnsembleTraining
from anemoi.training.train.methods.flow_matching import FlowMatchingTransportObjective
from anemoi.training.train.methods.single import SingleTraining
from anemoi.training.train.methods.transport import StatePredictionMode
from anemoi.training.train.methods.transport import TendencyPredictionMode
from anemoi.training.train.methods.transport import TransportTraining
from anemoi.training.train.methods.transport_base import PreparedPredictionTarget
from anemoi.training.train.methods.transport_base import PreparedTransportObjective
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace
from anemoi.training.utils.masks import NoOutputMask
from anemoi.training.utils.target_smoothing import build_target_smoothers
from tests.batch_builders import build_batch

if TYPE_CHECKING:
    from pathlib import Path

    from anemoi.training.train.step_output import TrainingStepOutput


class DummyLoss(torch.nn.Module):
    def forward(self, y_pred: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        if isinstance(y_pred, Source):
            return apply_pairwise(y_pred, y, lambda pred, target, **_kwargs: torch.mean((pred - target) ** 2))
        return torch.mean((y_pred - y) ** 2)


class DummyUpdatingScaler(BaseUpdatingScaler):
    """Minimal updating scaler used to exercise generic runtime storage."""

    scale_dims = (TensorDim.GRID,)


class CaptureLoss(BaseLoss):
    """Loss that records every call for inspection."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    def forward(self, pred: torch.Tensor, target: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.calls.append({"pred": pred, "target": target, "kwargs": kwargs})
        return torch.tensor(0.0)


class ShardingAwareCaptureLoss(CaptureLoss):
    @property
    def needs_shard_layout_info(self) -> bool:
        return True


class AcrossTimeCaptureLoss(CaptureLoss):
    @property
    def scores_across_time(self) -> bool:
        return True


def assert_metric_kwargs(
    kwargs: dict[str, Any],
    *,
    expected_indices: list[int],
    grid_shard_slice: slice | None,
    group: object,
    grid_dim: int | None = None,
    grid_shard_sizes: list[int] | None = None,
) -> None:
    assert kwargs["scaler_indices"][0] is Ellipsis
    torch.testing.assert_close(kwargs["scaler_indices"][1], torch.tensor(expected_indices, dtype=torch.long))
    assert kwargs["grid_shard_slice"] == grid_shard_slice
    assert kwargs["group"] is group
    if grid_dim is not None:
        assert kwargs["grid_dim"] == grid_dim
        assert kwargs["grid_shard_sizes"] == grid_shard_sizes


class FakeGroup:
    def __init__(self, size: int) -> None:
        self._size = size

    def size(self) -> int:
        return self._size


def _random_prediction(template: BaseTemplate, dtype: torch.dtype) -> Source:
    """Random values on the nodes, time steps and variables of a gridded ``template``."""
    rows = template.flatten().coordinates.shape[0]
    return template.unflatten(torch.randn(rows, template.time_size * template.n_variables, dtype=dtype))


class DummyModel:
    """Lightweight stand-in for AnemoiModelInterface: predicts random values on the target template."""

    def __init__(self) -> None:
        self.pre_processors = {"data": Processors([])}
        self.post_processors = {"data": Processors([], inverse=True)}
        self.metrics: dict = {}

    def __call__(
        self,
        x: Batch,
        target_forcings: Batch | None = None,
        target_template: dict[str, BaseTemplate] | None = None,
        model_comm_group: Any | None = None,
        **kwargs: Any,
    ) -> Batch:
        del target_forcings, model_comm_group, kwargs
        assert isinstance(x, Batch), f"the model takes a Batch, got {type(x).__name__}"
        return Batch({name: _random_prediction(template, x[name].dtype) for name, template in target_template.items()})


class DummyTransportModel(DummyModel):
    """Stand-in for a transport model: returns the conditioned target with a small random change."""

    def __init__(self) -> None:
        super().__init__()
        self.edm = EdmSettings(sigma_data=0.5)
        self.target_datasets = ["data"]

    def __call__(
        self,
        x: Batch,
        noisy_target: Batch,
        condition: dict[str, torch.Tensor],
        model_comm_group: Any | None = None,
        **kwargs: Any,
    ) -> Batch:
        del model_comm_group, kwargs
        assert isinstance(x, Batch), f"the model takes a Batch, got {type(x).__name__}"
        for dataset_name, target in noisy_target.items():
            # One noise level or time per sample and member, as the transport objectives build it.
            assert condition[dataset_name].shape == (target.batch_size, 1, target.ensemble_size, 1, 1)
        return noisy_target.map_data(lambda data: data + 0.1 * torch.randn_like(data))


def _make_minimal_index_collection(
    name_to_index: dict[str, int],
    *,
    forcing: list[str] | None = None,
    diagnostic: list[str] | None = None,
    target: list[str] | None = None,
) -> IndexCollection:
    cfg = DictConfig(
        {
            "forcing": forcing or [],
            "diagnostic": diagnostic or [],
            "target": target or [],
        },
    )
    return IndexCollection(cfg, name_to_index)


_NAME_TO_INDEX: dict[str, int] = {"A": 0, "B": 1}


def _data_indices_single() -> dict[str, IndexCollection]:
    return {"data": _make_minimal_index_collection(_NAME_TO_INDEX)}


def _assert_step_return_format(
    output: TrainingStepOutput,
    expected_len: int,
    dataset_name: str = "data",
) -> None:
    """Assert the structured output contract of _step."""
    assert isinstance(output.loss, torch.Tensor)
    y_preds = output.predictions
    assert isinstance(y_preds, list)
    assert len(y_preds) == expected_len
    for pred in y_preds:
        assert isinstance(pred, Batch)
        assert dataset_name in pred
        payload = pred[dataset_name].values if isinstance(pred[dataset_name], Source) else pred[dataset_name]
        assert isinstance(payload, torch.Tensor)


def _wire_training_module(
    obj: BaseTrainingModule,
    *,
    data_indices: dict[str, IndexCollection],
    config: DictConfig,
    n_step_input: int = 1,
    n_step_output: int = 1,
    task: Any = None,
) -> None:
    """Wire the minimal set of attributes needed by ``__new__``-built test modules."""
    obj.data_indices = data_indices
    obj.dataset_names = list(data_indices.keys())
    obj.config = config
    obj.n_step_input = dict.fromkeys(data_indices, n_step_input)
    obj.n_step_output = dict.fromkeys(data_indices, n_step_output)
    obj.grid_dim = -2
    obj.model_comm_group = None
    obj.loss_gradient_scaler = None
    obj.model_comm_group_size = 1
    obj.grid_shard_sizes = {"data": None}
    obj.grid_shard_slice = {"data": None}
    obj.output_mask = {name: NoOutputMask() for name in data_indices}
    if task is not None:
        obj.task = task


def test_initialise_updating_scalers_updates_losses_and_metrics() -> None:
    updating_scaler = DummyUpdatingScaler()
    updating_spec = updating_scaler.get_scaling()
    initialised_spec = (updating_spec[0], torch.full_like(updating_spec[1], 2.0))
    fixed_spec = (0, torch.ones(1))
    loss = MSELoss()
    metric = MSELoss()

    for loss_or_metric in (loss, metric):
        loss_or_metric.add_scaler(*updating_spec, name="updating")
        loss_or_metric.add_scaler(*fixed_spec, name="fixed")
        assert "updating" in loss_or_metric.scaler.tensors

    BaseTrainingModule._initialise_updating_scalers(
        scalers={"updating": initialised_spec, "fixed": fixed_spec},
        updating_scalers={"updating": updating_scaler},
        loss_obj=loss,
        metrics_dict={"metric": metric},
    )

    for loss_or_metric in (loss, metric):
        tensors = loss_or_metric.scaler.tensors
        assert "updating" in tensors
        assert "fixed" in tensors
        torch.testing.assert_close(
            tensors["updating"][1],
            initialised_spec[1],
        )


@pytest.mark.parametrize("keep_batch_sharded", [False, True])
def test_after_batch_transfer_gathers_then_projects(keep_batch_sharded: bool) -> None:
    """The batch is gathered unless it stays sharded, then projected by the model's spatial preprocessors.

    Each projected source carries the shard sizes of its new grid, so no shard layout is kept on the module.
    """
    batch = _make_gridded_batch(torch.zeros(1, 1, 1, 4, 1))
    gathered = _make_gridded_batch(torch.ones(1, 1, 1, 4, 1))
    projected = _make_gridded_batch(torch.full((1, 1, 1, 2, 1), 2.0))
    comm_group = object()
    calls = []

    def allgather_batch(received: Batch) -> Batch:
        calls.append(("gather", received))
        return gathered

    def apply_spatial_pre_processors(received: Batch, model_comm_group: object | None = None) -> Batch:
        calls.append(("project", received, model_comm_group))
        return projected

    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.keep_batch_sharded = keep_batch_sharded
    module.model_comm_group = comm_group
    module.model = SimpleNamespace(apply_spatial_pre_processors=apply_spatial_pre_processors)
    module.allgather_batch = allgather_batch

    result = module.on_after_batch_transfer(batch, 0)

    assert result is projected
    if keep_batch_sharded:
        assert calls == [("project", batch, comm_group)]
    else:
        assert calls == [("gather", batch), ("project", gathered, comm_group)]


_SMOOTHING_NAME_TO_INDEX = {"t": 0, "mask": 1, "other": 2}
_SMOOTHING_MATRIX = np.array(
    [[1.0, 0.5, 0.0, 0.0], [0.5, 1.0, 0.5, 0.0], [0.0, 0.5, 1.0, 0.5], [0.0, 0.0, 0.5, 1.0]],
    dtype=np.float32,
)


def _smoothing_module(tmp_path: Path, *, clamp_max: float | None, smooth: bool = True) -> SingleTraining:
    """A module whose batch hook smooths the diagnostic ``mask`` and whose pre-processors normalise (mean-std)."""
    path = tmp_path / "smoothing.npz"
    sparse.save_npz(path, sparse.csr_matrix(_SMOOTHING_MATRIX))
    data_indices = {
        "data": IndexCollection(
            DictConfig({"forcing": [], "diagnostic": ["mask"], "target": []}),
            _SMOOTHING_NAME_TO_INDEX,
        ),
    }
    smoothing = {"variables": ["mask"], "matrix_path": str(path), "clamp_max": clamp_max}
    normaliser = InputNormalizer(config=DictConfig({"default": "mean-std"}))
    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.keep_batch_sharded = True
    module.model_comm_group = None
    module.target_smoothers = (
        build_target_smoothers({"data": {"target_smoothing": smoothing}}, data_indices, grid_sizes={"data": 4})
        if smooth
        else {}
    )
    module.model = SimpleNamespace(
        apply_spatial_pre_processors=lambda batch, **_: batch,
        pre_processors={"data": Processors([("normalizer", normaliser)])},
    )
    return module


def _smoothing_batch(raw: torch.Tensor) -> Batch:
    statistics = {
        "mean": torch.tensor([1.0, 0.3, -2.0]),
        "stdev": torch.tensor([2.0, 0.4, 4.0]),
        "minimum": torch.zeros(3),
        "maximum": torch.ones(3),
    }
    return build_batch(
        values={"data": raw},
        coordinates={"data": torch.zeros(4, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": list(_SMOOTHING_NAME_TO_INDEX)},
        statistics={"data": statistics},
    )


@pytest.mark.parametrize("clamp_max", [None, 1.0])
def test_target_smoothing_runs_on_raw_values_before_target_normalisation(
    tmp_path: Path,
    clamp_max: float | None,
) -> None:
    """The normalised target is normalise(clamp(smooth(raw))), NaN stays NaN, inputs are unchanged.

    The smoother and ``clamp_max`` work in physical units, so smoothing must see raw values. Normalising first
    would give a different result (checked below). The mean-std normaliser is not the identity.
    """
    raw = torch.rand(2, 2, 1, 4, 3)
    raw[..., 1] = torch.tensor([0.0, 1.0, 1.0, 0.0])  # a mask whose blobs overlap, so clamp_max matters
    raw[0, 1, 0, 2, 1] = torch.nan  # missing point in the smoothed variable
    raw[1, 0, 0, :, 2] = torch.nan  # missing field in a variable that is not smoothed
    original = raw.clone()
    mean, stdev = torch.tensor(0.3), torch.tensor(0.4)  # statistics of ``mask``

    module = _smoothing_module(tmp_path, clamp_max=clamp_max)
    transferred = module.on_after_batch_transfer(_smoothing_batch(raw), 0)
    targets = module.preprocess_targets(transferred)["data"].values

    # Expected: smooth the raw values (NaN ignored, restored afterwards), clamp, then normalise.
    matrix = torch.from_numpy(_SMOOTHING_MATRIX)
    mask = original[..., 1]
    smoothed = torch.einsum("ij,btej->btei", matrix, mask.nan_to_num(0.0))
    if clamp_max is not None:
        assert smoothed.max() > clamp_max  # the clamp is active
        smoothed = smoothed.clamp(max=clamp_max)
    smoothed = smoothed.masked_fill(mask.isnan(), torch.nan)
    torch.testing.assert_close(targets[..., 1], (smoothed - mean) / stdev, equal_nan=True)
    assert torch.isnan(targets[0, 1, 0, 2, 1])

    # Normalising first and smoothing afterwards would give a different result.
    wrong = torch.einsum("ij,btej->btei", matrix, ((mask - mean) / stdev).nan_to_num(0.0))
    assert not torch.allclose(wrong, targets[..., 1].nan_to_num(0.0))

    # Inputs are unchanged: the other variables hold the raw values (NaN included) in the batch and normalise
    # exactly as in a module without smoothing, and the tensor of the incoming batch was not modified.
    reference_module = _smoothing_module(tmp_path, clamp_max=clamp_max, smooth=False)
    reference = reference_module.on_after_batch_transfer(_smoothing_batch(original.clone()), 0)
    others = [_SMOOTHING_NAME_TO_INDEX["t"], _SMOOTHING_NAME_TO_INDEX["other"]]
    torch.testing.assert_close(transferred["data"].values[..., others], original[..., others], equal_nan=True)
    torch.testing.assert_close(
        targets[..., others],
        reference_module.preprocess_targets(reference)["data"].values[..., others],
        equal_nan=True,
    )
    torch.testing.assert_close(raw, original, equal_nan=True)


def test_target_smoothing_hook_follows_the_spatial_preprocessors() -> None:
    """The smoother sees the batch the spatial pre-processors return, on the model communication group."""
    calls = []
    projected = _make_gridded_batch(torch.full((1, 1, 1, 2, 1), 2.0))

    class Smoother:
        def __call__(self, source: Source, model_comm_group: object | None = None) -> Source:
            calls.append(("smooth", source.values.shape[-2], model_comm_group))
            return source.map_data(lambda values: values + 10)

    def apply_spatial_pre_processors(batch: Batch, model_comm_group: object | None = None) -> Batch:
        del batch, model_comm_group
        calls.append(("project",))
        return projected

    comm_group = object()
    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.keep_batch_sharded = True
    module.model_comm_group = comm_group
    module.model = SimpleNamespace(apply_spatial_pre_processors=apply_spatial_pre_processors)
    module.target_smoothers = {"data": Smoother(), "absent": Smoother()}

    result = module.on_after_batch_transfer(_make_gridded_batch(torch.zeros(1, 1, 1, 4, 1)), 0)

    assert calls == [("project",), ("smooth", 2, comm_group)]
    assert torch.all(result["data"].values == 12.0)
    # Plain objects, not submodules: nothing enters the state dict or the inference model.
    assert "target_smoothers" not in dict(module.named_modules())
    assert not module.state_dict()


def _projection_graph() -> HeteroData:
    """A source grid of two points projected onto one point."""
    graph = HeteroData()
    graph["source"].num_nodes = 2
    graph["projected"].x = torch.tensor([[0.1, 0.2]])
    graph["source", "to", "projected"].edge_index = torch.tensor([[0, 1], [0, 0]])
    return graph


class _ProjectionGraphModel(torch.nn.Module):
    """Stand-in model that receives the static graph from the interface, and keeps its geometry like the real ones."""

    def __init__(self, *, static_graph_data: HeteroData, **_kwargs: Any) -> None:
        super().__init__()
        self.graph_geometry = StaticGraphGeometry(static_graph_data, coordinate_node_names=["projected"])


def _projecting_interface() -> AnemoiModelInterface:
    """A real model interface whose ``projected`` dataset has a real CrossGridProjector."""
    config = OmegaConf.create(
        {
            "data": {
                "datasets": {
                    "projected": {
                        "processors": {},
                        "spatial_processor": {
                            "_target_": "anemoi.models.preprocessing.cross_grid_projector.CrossGridProjector",
                            "edges_name": ["source", "to", "projected"],
                        },
                    },
                },
            },
            "graph": {"nodes": {}, "edges": []},
            "model": {"model": {"_target_": f"{__name__}._ProjectionGraphModel"}},
        },
    )
    interface = AnemoiModelInterface.__new__(AnemoiModelInterface)
    torch.nn.Module.__init__(interface)
    interface.config = config
    interface.statistics = {}
    interface.statistics_tendencies = None
    interface.data_indices = {}
    interface.data_types = {}
    interface.n_step_input = {}
    interface.n_step_output = {}
    interface._build_graph = lambda: (_projection_graph(), {"nodes": {}, "edges": {}})
    interface._build_model()
    return interface


@pytest.mark.parametrize(
    ("keep_batch_sharded", "source_shard_sizes", "expected_shard_sizes"),
    [(False, None, None), (True, [2], [1])],
    ids=["gathered", "kept_sharded"],
)
def test_after_batch_transfer_projects_through_the_model_interface(
    keep_batch_sharded: bool,
    source_shard_sizes: list[int] | None,
    expected_shard_sizes: list[int] | None,
) -> None:
    """The real interface projects the batch: projected data, target coordinates and target-grid shard sizes."""
    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.model = _projecting_interface()
    module.model_comm_group = None
    module.keep_batch_sharded = keep_batch_sharded
    module.reader_groups = None
    module.reader_group_id = 0
    batch = Batch(
        {
            "projected": GriddedSource(
                name="projected",
                variables=["value"],
                layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
                statistics={},
                values=torch.tensor([1.0, 3.0]).reshape(1, 1, 1, 2, 1),
                coordinates=torch.tensor([[0.0, 0.0], [0.5, 0.5]]),
                shard_sizes=source_shard_sizes,
            ),
        },
    )

    projected = module.on_after_batch_transfer(batch, 0)["projected"]

    # The projector averages the two source points onto the projected point.
    torch.testing.assert_close(projected.values, torch.tensor([2.0]).reshape(1, 1, 1, 1, 1))
    torch.testing.assert_close(projected.coordinates, torch.tensor([[0.1, 0.2]]))
    assert projected.shard_sizes == expected_shard_sizes


@pytest.mark.parametrize(
    ("reader_groups", "expected_group"),
    [(None, None), (["reader_group_0", "reader_group_1"], "reader_group_1")],
    ids=["single_reader", "reader_groups"],
)
def test_allgather_batch_gathers_over_the_reader_group(
    reader_groups: list[str] | None,
    expected_group: str | None,
) -> None:
    """Every source gathers itself over this rank's reader group; without reader groups there is one reader.

    The shard sizes come from the sources; see the ``Source.allgather`` tests in anemoi-models.
    """
    module = SingleTraining.__new__(SingleTraining)
    module.reader_groups = reader_groups
    module.reader_group_id = 1
    groups = []
    gathered = object()

    def allgather(group: str | None) -> object:
        groups.append(group)
        return gathered

    batch = SimpleNamespace(allgather=allgather)

    assert module.allgather_batch(batch) is gathered
    assert groups == [expected_group]


def _spatial_grid_module(input_grid_size: int, reader_grid_sizes: dict[str, int] | None) -> SingleTraining:
    class Projector(torch.nn.Module):
        @property
        def input_grid_size(self) -> int:
            return input_grid_size

    class ModelWithProjector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spatial_pre_processors = torch.nn.ModuleDict({"in_lres": Projector()})

    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.model = ModelWithProjector()
    if reader_grid_sizes is None:
        module._trainer = SimpleNamespace(datamodule=None)
    else:
        readers = {
            name: SimpleNamespace(data_type="gridded", grid_size=size) for name, size in reader_grid_sizes.items()
        }
        module._trainer = SimpleNamespace(
            datamodule=SimpleNamespace(ds_train=SimpleNamespace(data_readers=readers)),
        )
    return module


def test_spatial_processor_grid_sizes_accepts_matching_source_grid() -> None:
    module = _spatial_grid_module(input_grid_size=8, reader_grid_sizes={"in_lres": 8})

    module._validate_spatial_processor_grid_sizes()


def test_spatial_processor_grid_sizes_rejects_mismatched_source_grid() -> None:
    """A projector shorter than the zarr grid would silently truncate every rank's read."""
    module = _spatial_grid_module(input_grid_size=8, reader_grid_sizes={"in_lres": 10})

    with pytest.raises(ValueError, match=r"in_lres.*8.*10"):
        module._validate_spatial_processor_grid_sizes()


def test_spatial_processor_grid_sizes_skips_without_datamodule() -> None:
    module = _spatial_grid_module(input_grid_size=8, reader_grid_sizes=None)

    module._validate_spatial_processor_grid_sizes()


def test_spatial_processor_grid_sizes_rejects_unknown_dataset() -> None:
    module = _spatial_grid_module(input_grid_size=8, reader_grid_sizes={"other": 10})

    with pytest.raises(ValueError, match=r"in_lres.*no corresponding training data reader"):
        module._validate_spatial_processor_grid_sizes()


def _target_grid_module(output_grid_size: int | None) -> SingleTraining:
    class Projector(torch.nn.Module):
        @property
        def output_grid_size(self) -> int:
            return output_grid_size

    class ModelWithProjector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            processors = {} if output_grid_size is None else {"in_lres": Projector()}
            self.spatial_pre_processors = torch.nn.ModuleDict(processors)

    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.model = ModelWithProjector()
    return module


def _graph_with_nodes(**node_counts: int) -> HeteroData:
    graph = HeteroData()
    for name, count in node_counts.items():
        graph[name].num_nodes = count
    return graph


def test_spatial_processor_target_grid_accepts_matching_dataset_nodes() -> None:
    module = _target_grid_module(output_grid_size=4)

    module._validate_spatial_processor_target_grid(_graph_with_nodes(in_lres=4))


def test_spatial_processor_target_grid_rejects_mismatched_dataset_nodes() -> None:
    """The encoder concatenates node attributes, so a mismatch dies mid-forward instead."""
    module = _target_grid_module(output_grid_size=4)

    with pytest.raises(ValueError, match=r"in_lres.*4.*6"):
        module._validate_spatial_processor_target_grid(_graph_with_nodes(in_lres=6))


def test_spatial_processor_target_grid_uses_each_datasets_nodes() -> None:
    module = _target_grid_module(output_grid_size=4)
    other_projector = torch.nn.Module()
    other_projector.output_grid_size = 6
    module.model.spatial_pre_processors["other"] = other_projector

    module._validate_spatial_processor_target_grid(_graph_with_nodes(in_lres=4, other=6))

    with pytest.raises(ValueError, match=r"other.*6.*4"):
        module._validate_spatial_processor_target_grid(_graph_with_nodes(in_lres=4, other=4))


def test_spatial_processor_target_grid_skips_without_processors() -> None:
    module = _target_grid_module(output_grid_size=None)

    module._validate_spatial_processor_target_grid(_graph_with_nodes(in_lres=6))


# Shared minimal configs
_CFG_EMPTY = DictConfig(
    {"training": {"transport": {"training_condition": {"distribution": "uniform_time"}}}},
)
_CFG_DIFFUSION = DictConfig(
    {
        "training": {
            "transport": {
                "training_condition": {"distribution": "karras", "sigma_max": 4.0, "sigma_min": 1.0, "rho": 7.0},
            },
        },
    },
)


# ── BaseTrainingModule: _compute_loss ──────────────────────────────────────────


def test_base_compute_loss_forwards_standard_loss_kwargs() -> None:
    """_compute_loss passes grid_shard_slice and model_comm_group to the loss function."""
    module = MagicMock(spec=BaseTrainingModule)
    loss = CaptureLoss()
    group = object()
    shard_sizes = [1, 1]

    module._evaluate_loss = BaseTrainingModule._evaluate_loss
    module.loss_gradient_scaler = None
    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    y = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    grid_shard_slice = slice(0, 2)

    result = BaseTrainingModule._compute_loss(
        module,
        y_pred=y_pred,
        y=y,
        grid_shard_slice=grid_shard_slice,
        dataset_name="data",
    )

    assert torch.equal(result, torch.tensor(0.0))
    assert len(loss.calls) == 1
    assert loss.calls[0]["pred"].values is y_pred.values
    assert loss.calls[0]["target"].values is y.values
    assert loss.calls[0]["kwargs"] == {
        "grid_shard_slice": grid_shard_slice,
        "group": group,
    }


def test_base_compute_loss_forwards_sharding_metadata_when_requested() -> None:
    """_compute_loss adds grid_dim and grid_shard_sizes when loss.needs_shard_layout_info."""
    module = MagicMock(spec=BaseTrainingModule)
    loss = ShardingAwareCaptureLoss()
    group = object()
    shard_sizes = [1, 1]

    module._evaluate_loss = BaseTrainingModule._evaluate_loss
    module.loss_gradient_scaler = None
    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}
    module._grid_shard_sizes.return_value = shard_sizes

    y_pred = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    y = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    grid_shard_slice = slice(0, 2)

    result = BaseTrainingModule._compute_loss(
        module,
        y_pred=y_pred,
        y=y,
        grid_shard_slice=grid_shard_slice,
        dataset_name="data",
    )

    assert torch.equal(result, torch.tensor(0.0))
    assert loss.calls[0]["kwargs"] == {
        "grid_shard_slice": grid_shard_slice,
        "group": group,
        "grid_dim": -2,
        "grid_shard_sizes": shard_sizes,
    }


def test_base_compute_loss_passes_none_shard_sizes_when_gathered() -> None:
    """Gathered tensors (grid_shard_slice=None) must report grid_shard_sizes=None to the loss.

    Even though self.grid_shard_sizes still holds per-shard sizes, a gathered (full-grid) tensor
    must be reported as unsharded.

    Regression: a CombinedLoss containing a non-sharding loss makes _prepare_tensors_for_loss gather
    to the full grid and return grid_shard_slice=None. A stale, non-None grid_shard_sizes leaking
    through here makes a MultiscaleLossWrapper re-shard an already-full tensor (see scaler size mismatch).
    """
    module = MagicMock(spec=BaseTrainingModule)
    loss = ShardingAwareCaptureLoss()
    group = object()
    shard_sizes = [1, 1]

    module._evaluate_loss = BaseTrainingModule._evaluate_loss
    module.loss_gradient_scaler = None
    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}
    module._grid_shard_sizes.return_value = None

    y_pred = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    y = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})

    BaseTrainingModule._compute_loss(
        module,
        y_pred=y_pred,
        y=y,
        grid_shard_slice=None,
        dataset_name="data",
    )

    assert loss.calls[0]["kwargs"] == {
        "grid_shard_slice": None,
        "group": group,
        "grid_dim": -2,
        "grid_shard_sizes": None,
    }


# ── BaseTrainingModule: loss gradient scaling ─────────────────────────────────


class WeightedSumLoss(BaseLoss):
    """Linear loss ``sum(weights * pred)``: its gradient w.r.t. the prediction is ``weights``."""

    def __init__(self, weights: torch.Tensor) -> None:
        super().__init__()
        self.weights = weights

    def forward(self, pred: Source, target: Source, **_kwargs: Any) -> torch.Tensor:
        del target
        return (pred.values * self.weights).sum()


def _scaling_module(scaler: object, group: object = None) -> MagicMock:
    module = MagicMock(spec=BaseTrainingModule)
    module._evaluate_loss = BaseTrainingModule._evaluate_loss
    module._requires_grad = BaseTrainingModule._requires_grad
    module._is_sharded = BaseTrainingModule._is_sharded
    module.loss_gradient_scaler = scaler
    module.model_comm_group = group
    return module


def _variable_norms(grad: torch.Tensor) -> torch.Tensor:
    """Per-variable gradient norms over (ensemble, grid) of a (batch, time, ensemble, grid, variable) tensor."""
    return grad.square().sum(dim=(2, 3)).sqrt()


@pytest.mark.parametrize("enabled", [True, False])
def test_base_compute_loss_applies_loss_gradient_scaler(enabled: bool) -> None:
    """With the scaler enabled, every output variable reaches the model with the same gradient norm."""
    weights = torch.rand(2, 1, 1, 6, 3) * torch.tensor([1.0, 100.0, 0.01])
    module = _scaling_module(LossGradientScaler() if enabled else None)
    module.loss = {"data": WeightedSumLoss(weights)}

    x = torch.zeros(2, 1, 1, 6, 3, requires_grad=True)
    y = _gridded_view(torch.zeros(2, 1, 1, 6, 3), ["a", "b", "c"], {})
    y_pred = _gridded_view(x, ["a", "b", "c"], {})
    loss = BaseTrainingModule._compute_loss(module, y_pred=y_pred, y=y, dataset_name="data")

    assert loss.item() == 0.0  # the reported loss value is unchanged
    loss.backward()
    if enabled:
        norms = _variable_norms(x.grad)
        torch.testing.assert_close(norms, norms[..., :1].expand_as(norms))
    else:
        torch.testing.assert_close(x.grad, weights)


def test_base_compute_loss_skips_scaler_without_grad() -> None:
    """Validation (no grad) and predictions that do not require grad bypass the scaler."""
    scaler = MagicMock()
    module = _scaling_module(scaler)
    module.loss = {"data": CaptureLoss()}
    y = _gridded_view(torch.zeros(1, 1, 1, 2, 3), ["a", "b", "c"], {})

    BaseTrainingModule._compute_loss(module, y_pred=y, y=y, dataset_name="data")
    with torch.no_grad():
        x = torch.zeros(1, 1, 1, 2, 3, requires_grad=True)
        BaseTrainingModule._compute_loss(module, y_pred=_gridded_view(x, ["a", "b", "c"], {}), y=y, dataset_name="data")

    scaler.assert_not_called()


@pytest.mark.parametrize(("shard_sizes", "expect_group"), [(None, False), ([2, 2], True)])
def test_base_compute_loss_passes_group_to_scaler_only_when_sharded(
    shard_sizes: list[int] | None,
    expect_group: bool,
) -> None:
    group = object()
    scaler = MagicMock(side_effect=lambda source, **_: source)
    module = _scaling_module(scaler, group=group)
    module.loss = {"data": CaptureLoss()}

    x = torch.zeros(1, 1, 1, 2, 3, requires_grad=True)
    y_pred = _gridded_view(x, ["a", "b", "c"], {}).clone(shard_sizes=shard_sizes)
    BaseTrainingModule._compute_loss(module, y_pred=y_pred, y=y_pred, dataset_name="data")

    scaler.assert_called_once()
    assert scaler.call_args.kwargs["group"] is (group if expect_group else None)


@pytest.mark.parametrize(
    ("shard_sizes", "expected"),
    [(None, False), ([None, None], False), ([None, [[2, 2]]], True)],
)
def test_is_sharded_for_tabular_sources(shard_sizes: list | None, expected: bool) -> None:
    source = _tabular_view([torch.zeros(4, 2), torch.zeros(3, 2)], ["a", "b"], {}).clone(shard_sizes=shard_sizes)
    assert BaseTrainingModule._is_sharded(source) is expected


def test_requires_grad_checks_every_tabular_sample() -> None:
    samples = [torch.zeros(4, 2), torch.zeros(3, 2, requires_grad=True)]
    assert BaseTrainingModule._requires_grad(_tabular_view(samples, ["a", "b"], {}))
    assert not BaseTrainingModule._requires_grad(_tabular_view([s.detach() for s in samples], ["a", "b"], {}))


def test_base_compute_loss_forwards_shard_layout_to_combined_multiscale_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_compute_loss correctly routes shard layout to a CombinedLoss wrapping MultiscaleLossWrapper."""
    module = MagicMock(spec=BaseTrainingModule)
    group = FakeGroup(size=2)
    grid_shard_sizes = [1, 1]
    channel_shard_sizes_pred = [1, 1]
    channel_shard_sizes_y = [1, 1]
    pred = torch.randn(1, 1, 1, 2, 1)
    target = torch.randn(1, 1, 1, 2, 1)
    grid_shard_slice = slice(0, 1)

    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=MSELoss(),
        weights=[1.0],
    )
    prepare_for_smoothing = MagicMock(return_value=(pred, target, channel_shard_sizes_pred, channel_shard_sizes_y))
    monkeypatch.setattr(multiscale_loss, "_prepare_for_smoothing", prepare_for_smoothing)
    monkeypatch.setattr("anemoi.training.losses.multiscale.all_to_all_transpose", lambda x, *_args, **_kw: x)
    monkeypatch.setattr("anemoi.training.losses.base.reduce_tensor", lambda x, *_args: x)

    combined_loss = CombinedLoss(multiscale_loss)

    module._evaluate_loss = BaseTrainingModule._evaluate_loss
    module.loss_gradient_scaler = None
    module.loss = {"data": combined_loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": grid_shard_sizes}
    module._grid_shard_sizes.return_value = grid_shard_sizes

    result = BaseTrainingModule._compute_loss(
        module,
        y_pred=_gridded_view(pred, ["a"], {}),
        y=_gridded_view(target, ["a"], {}),
        grid_shard_slice=grid_shard_slice,
        dataset_name="data",
    )

    assert result.shape == ()
    prepare_for_smoothing.assert_called_once_with(pred, target, group, grid_shard_sizes)


def test_validation_step_logs_loss_and_metrics() -> None:
    module = MagicMock(spec=BaseTrainingModule)
    module.logger_enabled = True
    module._get_loss_name.return_value = "mse"
    module._step.return_value = SimpleNamespace(
        loss=torch.tensor(3.0),
        metrics={"data_mse_loss": torch.tensor(2.0)},
    )

    BaseTrainingModule.validation_step(
        module,
        _make_gridded_batch(torch.zeros((2, 1, 1, 1, 1))),
        batch_idx=0,
    )

    assert [call.args[0] for call in module.log.call_args_list] == [
        "val_mse_loss",
        "val_data_mse_loss",
    ]


# ── EDMDiffusionTransportObjective: compute_loss ─────────────────────────────────


def test_edm_transport_compute_loss_forwards_standard_loss_kwargs() -> None:
    """TransportTraining._compute_loss passes the EDM noise weights to the loss function."""
    module = MagicMock(spec=TransportTraining)
    loss = CaptureLoss()
    loss.applies_weights = True
    group = object()
    shard_sizes = [1, 1]
    weights = {"data": torch.tensor([0.25])}

    module._evaluate_loss = BaseTrainingModule._evaluate_loss
    module.loss_gradient_scaler = None
    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    y = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    grid_shard_slice = slice(0, 2)

    module.transport_objective = EDMDiffusionTransportObjective(module)
    result = TransportTraining._compute_loss(
        module,
        y_pred=y_pred,
        y=y,
        dataset_name="data",
        weights=weights,
        grid_shard_slice=grid_shard_slice,
    )

    assert torch.equal(result, torch.tensor(0.0))
    assert loss.calls[0]["kwargs"] == {
        "weights": weights["data"],
        "grid_shard_slice": grid_shard_slice,
        "group": group,
    }
    module._check_nan_targets.assert_called_once_with(y, "data", {"training_loss": loss})


def test_edm_transport_compute_loss_forwards_sharding_metadata_when_requested() -> None:
    """TransportTraining._compute_loss adds shard layout when loss.needs_shard_layout_info."""
    module = MagicMock(spec=TransportTraining)
    loss = ShardingAwareCaptureLoss()
    loss.applies_weights = True
    group = object()
    shard_sizes = [1, 1]
    weights = {"data": torch.tensor([0.25])}

    module._evaluate_loss = BaseTrainingModule._evaluate_loss
    module.loss_gradient_scaler = None
    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}
    module._grid_shard_sizes.return_value = shard_sizes

    y_pred = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    y = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {})
    grid_shard_slice = slice(0, 2)

    module.transport_objective = EDMDiffusionTransportObjective(module)
    TransportTraining._compute_loss(
        module,
        y_pred=y_pred,
        y=y,
        dataset_name="data",
        weights=weights,
        grid_shard_slice=grid_shard_slice,
    )

    assert loss.calls[0]["kwargs"] == {
        "weights": weights["data"],
        "grid_shard_slice": grid_shard_slice,
        "group": group,
        "grid_dim": -2,
        "grid_shard_sizes": shard_sizes,
    }


# ── FlowMatchingTransportObjective: prepare ─────────────────────────


def _value_batch(data: dict[str, torch.Tensor | list[torch.Tensor]]) -> Batch:
    """A batch of one-variable datasets in model-output space.

    A tensor is a gridded dataset, ``(batch, time, ensemble, grid, variables)``. A list holds the
    observations of each sample, ``(ensemble, observations, variables)``, all in one output window.
    """
    gridded_layout = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
    tabular_layout = TensorLayout(ensemble=0, grid=1, variables=2)
    return build_batch(
        values=data,
        coordinates={
            name: [torch.zeros(t.shape[1], 2) for t in d] if isinstance(d, list) else torch.zeros(d.shape[3], 2)
            for name, d in data.items()
        },
        timedeltas={name: [torch.zeros(t.shape[1]) for t in d] for name, d in data.items() if isinstance(d, list)},
        metadata={
            name: {"boundaries": [(slice(0, t.shape[1]),) for t in d]}
            for name, d in data.items()
            if isinstance(d, list)
        },
        layouts={name: tabular_layout if isinstance(d, list) else gridded_layout for name, d in data.items()},
        variables={name: ["value"] for name in data},
        statistics={name: {} for name in data},
    )


def _flow_matching_module() -> SimpleNamespace:
    return SimpleNamespace(config=_CFG_EMPTY)


def test_flow_matching_prepare_builds_state_and_velocity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flow matching trains the velocity in MODEL_OUTPUT space, starting from Gaussian noise."""
    clean = {"data": torch.full((1, 1, 1, 2, 1), 5.0)}
    clean_batch = _value_batch(clean)
    prepared = PreparedPredictionTarget(
        model_target=clean_batch,
        loss_target=clean_batch,
        loss_target_layout=IndexSpace.MODEL_OUTPUT,
        metric_target=clean_batch,
        model_target_missing=clean_batch,
    )

    monkeypatch.setattr(
        torch,
        "rand",
        lambda shape, device=None, dtype=None: torch.full(shape, 0.25, device=device, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "randn",
        lambda shape, device=None, dtype=None: torch.full(shape, 3.0, device=device, dtype=dtype),
    )

    module = _flow_matching_module()
    objective = FlowMatchingTransportObjective(module).prepare(prepared)

    torch.testing.assert_close(objective.condition["data"], torch.full((1, 1, 1, 1, 1), 0.25))
    torch.testing.assert_close(objective.noisy_target["data"].values, 0.75 * 3.0 + 0.25 * clean["data"])
    torch.testing.assert_close(objective.loss_target["data"].values, clean["data"] - 3.0)
    assert objective.loss_target_layout == IndexSpace.MODEL_OUTPUT
    assert objective.pred_layout == IndexSpace.MODEL_OUTPUT
    assert objective.weights is None

    reconstructed = FlowMatchingTransportObjective(module).reconstruct_endpoint(objective.loss_target, objective)
    torch.testing.assert_close(reconstructed["data"].values, clean["data"])


@pytest.mark.parametrize("sparse", [False, True])
def test_flow_matching_prepare_remasks_missing_observations(
    monkeypatch: pytest.MonkeyPatch,
    sparse: bool,
) -> None:
    """Velocity loss targets carry NaNs at missing observations while the network input stays clean."""
    module = _flow_matching_module()

    clean = {"data": torch.full((1, 1, 1, 2, 1), 5.0)}  # imputed, NaN-free
    missing = {"data": clean["data"].clone()}
    missing["data"][0, 0, 0, 1, 0] = float("nan")  # the observation was missing
    if sparse:
        clean = {"data": [clean["data"][0, 0]]}
        missing = {"data": [missing["data"][0, 0]]}
    prepared = PreparedPredictionTarget(
        model_target=_value_batch(clean),
        loss_target=_value_batch(clean),
        loss_target_layout=IndexSpace.MODEL_OUTPUT,
        metric_target=_value_batch(clean),
        model_target_missing=_value_batch(missing),
    )

    monkeypatch.setattr(
        torch,
        "rand",
        lambda shape, device=None, dtype=None: torch.full(shape, 0.25, device=device, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "randn",
        lambda shape, device=None, dtype=None: torch.ones(shape, device=device, dtype=dtype),
    )

    objective = FlowMatchingTransportObjective(module).prepare(prepared)

    loss_data = objective.loss_target["data"].values
    target = loss_data[0] if sparse else loss_data
    network_input = objective.noisy_target["data"].values
    network_input = network_input[0] if sparse else network_input
    torch.testing.assert_close(target.flatten(), torch.tensor([4.0, float("nan")]), equal_nan=True)
    assert torch.isfinite(network_input).all()

    target_view = _value_batch({"data": loss_data})["data"]
    prediction = torch.full_like(target, 5.0, requires_grad=True)
    prediction_view = target_view.clone(values=[prediction] if sparse else prediction)
    loss = MSELoss(ignore_nans=True)(prediction_view, target_view)
    # Dense reduction sums grid nodes; sparse reduction averages over the observations that exist.
    # Either way the one present value, off by 1, gives 1.0, and the missing one gets no gradient.
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    torch.testing.assert_close(prediction.grad.flatten(), torch.tensor([2.0, 0.0]))


class _FakeImputingProcessors:
    """Processor stub: fills NaNs unless imputation is skipped (loss targets)."""

    def __call__(
        self,
        view: Source,
        in_place: bool = False,
        skip_imputation: bool = False,
        **_kwargs: Any,
    ) -> Source:
        del in_place
        if skip_imputation:
            return view
        data = view.values
        filled = [torch.nan_to_num(t) for t in data] if isinstance(data, list) else torch.nan_to_num(data)
        return view.clone(values=filled)


def test_state_prepare_target_imputes_model_target_and_keeps_loss_nans() -> None:
    """The corrupted-target path is imputed while loss targets keep their NaNs."""
    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    forecaster.model = SimpleNamespace(
        model=SimpleNamespace(target_datasets=["data"]),
        pre_processors={"data": _FakeImputingProcessors()},
        post_processors={"data": Processors([], inverse=True)},
    )
    mode = StatePredictionMode(forecaster)

    data = torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))
    data[0, 1, 0, 2, 0] = float("nan")  # missing observation at the output step
    batch = _make_gridded_batch(data)

    prepared = mode.prepare_target(batch, x=None)

    assert not torch.isnan(prepared.model_target["data"].values).any()
    assert torch.isnan(prepared.loss_target["data"].values).any()
    assert torch.isnan(prepared.model_target_missing["data"].values).any()


def test_state_model_target_and_missing_stay_consistent_with_real_processors() -> None:
    """model_target and model_target_missing differ only at missing observations.

    Both variants run through the exact same normalizer; only the imputer is
    skipped for the NaN-preserving variant. Observed values must therefore be
    identical, NaNs must sit exactly where the raw target had missing
    observations, and imputed positions must hold the normalized fill value.
    """
    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    processors = Processors(
        [
            ("imputer", InputImputer(config=DictConfig({"default": "mean"}))),
            ("normalizer", InputNormalizer(config=DictConfig({"default": "mean-std"}))),
        ],
    )
    forecaster.model = SimpleNamespace(
        model=SimpleNamespace(target_datasets=["data"]),
        pre_processors={"data": processors},
        post_processors={"data": Processors([], inverse=True)},
    )
    mode = StatePredictionMode(forecaster)

    statistics = {
        "mean": torch.tensor([1.0, 2.0]),
        "stdev": torch.tensor([2.0, 4.0]),
        "minimum": torch.tensor([-10.0, -10.0]),
        "maximum": torch.tensor([10.0, 10.0]),
    }
    data = torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))
    data[0, 1, 0, 2, 0] = float("nan")  # missing observation at the output step
    batch = build_batch(
        values={"data": data},
        coordinates={"data": torch.zeros(4, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": list(_NAME_TO_INDEX)},
        statistics={"data": statistics},
    )

    prepared = mode.prepare_target(batch, x=None)

    model_target = prepared.model_target["data"].values
    missing = prepared.model_target_missing["data"].values
    assert model_target.shape == missing.shape

    # NaNs sit exactly where the raw output-step target had missing values.
    raw_output_step = data[:, 1:2]
    assert torch.equal(torch.isnan(missing), torch.isnan(raw_output_step))
    assert not torch.isnan(model_target).any()

    # Identical normalization at observed positions.
    observed = ~torch.isnan(missing)
    torch.testing.assert_close(model_target[observed], missing[observed])

    # Imputed positions hold the normalized mean fill value ((mean-mean)/std == 0).
    torch.testing.assert_close(model_target[~observed], torch.zeros_like(model_target[~observed]))

    # The loss target is the same NaN-preserving normalized target (full == model
    # output space for this index collection).
    torch.testing.assert_close(prepared.loss_target["data"].values, missing, equal_nan=True)


def test_state_model_target_and_missing_stay_consistent_for_sparse_obs() -> None:
    """Same consistency contract on the sparse/tabular (observation) view path."""
    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    processors = Processors(
        [
            ("imputer", InputImputer(config=DictConfig({"default": "mean"}))),
            ("normalizer", InputNormalizer(config=DictConfig({"default": "mean-std"}))),
        ],
    )
    forecaster.model = SimpleNamespace(
        model=SimpleNamespace(target_datasets=["data"]),
        pre_processors={"data": processors},
        post_processors={"data": Processors([], inverse=True)},
    )
    mode = StatePredictionMode(forecaster)

    statistics = {
        "mean": torch.tensor([1.0, 2.0]),
        "stdev": torch.tensor([2.0, 4.0]),
        "minimum": torch.tensor([-10.0, -10.0]),
        "maximum": torch.tensor([10.0, 10.0]),
    }
    layout = TensorLayout(grid=0, variables=1)
    data = [torch.randn(5, len(_NAME_TO_INDEX))]
    data[0][3, 0] = float("nan")  # missing observation at the output step
    batch = build_batch(
        values={"data": data},
        coordinates={"data": [torch.zeros(5, 2)]},
        # Seconds from the forecast time: two observations in the input window, three 6 h later.
        timedeltas={"data": [torch.tensor([0.0, 0.0, 21600.0, 21600.0, 21600.0])]},
        metadata={"data": {"boundaries": [(slice(0, 2), slice(2, 5))]}},
        layouts={"data": layout},
        variables={"data": list(_NAME_TO_INDEX)},
        statistics={"data": statistics},
    )

    prepared = mode.prepare_target(batch, x=None)

    model_target = prepared.model_target["data"].values[0]
    missing = prepared.model_target_missing["data"].values[0]
    assert model_target.shape == missing.shape == (3, len(_NAME_TO_INDEX))

    # NaNs sit exactly where the raw output-step rows had missing values.
    raw_output_rows = data[0][2:5]
    assert torch.equal(torch.isnan(missing), torch.isnan(raw_output_rows))
    assert not torch.isnan(model_target).any()

    # Identical normalization at observed positions; normalized fill elsewhere.
    observed = ~torch.isnan(missing)
    torch.testing.assert_close(model_target[observed], missing[observed])
    torch.testing.assert_close(model_target[~observed], torch.zeros_like(model_target[~observed]))
    torch.testing.assert_close(prepared.loss_target["data"].values[0], missing, equal_nan=True)


# ── BaseTrainingModule: calculate_val_metrics ──────────────────────────────────


def test_calculate_val_metrics_forwards_standard_metric_kwargs() -> None:
    """calculate_val_metrics passes scaler_indices, grid_shard_slice, group to each metric."""
    module = MagicMock(spec=BaseTrainingModule)
    module._postprocess_dataset_view = lambda view, *_args, **_kwargs: view
    metric = CaptureLoss()
    post_processor = MagicMock(side_effect=lambda x, **_: x)
    group = object()
    shard_sizes = [1, 1]

    module.model = MagicMock()
    module.model.post_processors = {"data": post_processor}
    module.metrics = {"data": {"multiscale": metric}}
    module.val_metric_ranges = {"data": {"z_500": [1]}}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = torch.randn(1, 1, 1, 2, 3)
    y = torch.randn(1, 1, 2, 3)
    grid_shard_slice = slice(0, 2)

    metrics = BaseTrainingModule.calculate_val_metrics(
        module,
        y_pred=y_pred,
        y=y,
        grid_shard_slice=grid_shard_slice,
        dataset_name="data",
        step=0,
    )

    assert "multiscale_metric/data/z_500/1" in metrics
    assert len(metric.calls) == 1
    assert metric.calls[0]["pred"] is y_pred
    assert metric.calls[0]["target"] is y
    assert_metric_kwargs(
        metric.calls[0]["kwargs"],
        expected_indices=[1],
        grid_shard_slice=grid_shard_slice,
        group=group,
    )


def test_calculate_val_metrics_forwards_dataset_shard_sizes_when_requested() -> None:
    """calculate_val_metrics adds the target's shard layout when metric.needs_shard_layout_info."""
    module = MagicMock(spec=BaseTrainingModule)
    module._postprocess_dataset_view = lambda view, *_args, **_kwargs: view
    module._grid_shard_sizes = lambda source: BaseTrainingModule._grid_shard_sizes(module, source)
    metric = ShardingAwareCaptureLoss()
    group = object()
    shard_sizes = [2, 2]

    module.metrics = {"data": {"multiscale": metric}}
    module.val_metric_ranges = {"data": {"z_500": [1]}}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2

    # This rank's half of a 4-point grid.
    y_pred = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {}).clone(shard_sizes=shard_sizes)
    y = _gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {}).clone(shard_sizes=shard_sizes)
    grid_shard_slice = slice(0, 2)

    metrics = BaseTrainingModule.calculate_val_metrics(
        module,
        y_pred=y_pred,
        y=y,
        grid_shard_slice=grid_shard_slice,
        dataset_name="data",
        step=0,
    )

    assert "multiscale_metric/data/z_500/1" in metrics
    assert_metric_kwargs(
        metric.calls[0]["kwargs"],
        expected_indices=[1],
        grid_shard_slice=grid_shard_slice,
        group=group,
        grid_dim=-2,
        grid_shard_sizes=shard_sizes,
    )


@pytest.mark.parametrize("skip_metrics_across_time", [False, True])
def test_calculate_val_metrics_can_skip_metrics_across_time(skip_metrics_across_time: bool) -> None:
    """Metrics that span output steps are left out when the caller passes one step at a time."""
    module = MagicMock(spec=BaseTrainingModule)
    module._postprocess_dataset_view = lambda view, *_args, **_kwargs: view
    module._grid_shard_sizes = lambda source: BaseTrainingModule._grid_shard_sizes(module, source)
    pointwise = CaptureLoss()
    across_time = AcrossTimeCaptureLoss()

    module.metrics = {"data": {"pointwise": pointwise, "across_time": CombinedLoss(losses=[across_time])}}
    module.val_metric_ranges = {"data": {"z_500": [1]}}
    module.model_comm_group = None
    module.model_comm_group_size = 1
    module.grid_dim = -2

    metrics = BaseTrainingModule.calculate_val_metrics(
        module,
        y_pred=_gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {}),
        y=_gridded_view(torch.randn(1, 1, 1, 2, 3), ["a", "b", "c"], {}),
        grid_shard_slice=None,
        dataset_name="data",
        step=0,
        skip_metrics_across_time=skip_metrics_across_time,
    )

    assert "pointwise_metric/data/z_500/1" in metrics
    assert ("across_time_metric/data/z_500/1" in metrics) is not skip_metrics_across_time
    assert len(across_time.calls) == (0 if skip_metrics_across_time else 1)


def test_calculate_val_metrics_passes_none_shard_sizes_when_gathered() -> None:
    """Gathered tensors (grid_shard_slice=None) must report grid_shard_sizes=None to the metric.

    Regression: with a non-sharding loss in a CombinedLoss, the validation tensors are gathered and
    grid_shard_slice is None. A MultiscaleLossWrapper metric keys is_model_sharded off grid_shard_sizes,
    so reporting shard sizes for a gathered tensor makes it re-shard the full tensor and then scale a
    sharded tensor with a full-grid scaler -> expand_as size mismatch.
    """
    module = MagicMock(spec=BaseTrainingModule)
    module._postprocess_dataset_view = lambda view, *_args, **_kwargs: view
    module._grid_shard_sizes = lambda source: BaseTrainingModule._grid_shard_sizes(module, source)
    metric = ShardingAwareCaptureLoss()
    group = object()

    module.metrics = {"data": {"multiscale": metric}}
    module.val_metric_ranges = {"data": {"z_500": [1]}}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2

    # Gathered to the full grid: the views carry no shard sizes.
    y_pred = _gridded_view(torch.randn(1, 1, 1, 4, 3), ["a", "b", "c"], {})
    y = _gridded_view(torch.randn(1, 1, 1, 4, 3), ["a", "b", "c"], {})

    metrics = BaseTrainingModule.calculate_val_metrics(
        module,
        y_pred=y_pred,
        y=y,
        grid_shard_slice=None,
        dataset_name="data",
        step=0,
    )

    assert "multiscale_metric/data/z_500/1" in metrics
    assert_metric_kwargs(
        metric.calls[0]["kwargs"],
        expected_indices=[1],
        grid_shard_slice=None,
        group=group,
        grid_dim=-2,
        grid_shard_sizes=None,
    )


# ── BaseTrainingModule: _align_view_to_layout ──────────────────────────────────


def _gridded_view(
    data: torch.Tensor,
    variables: list[str],
    statistics: dict[str, torch.Tensor],
) -> Source:
    """Wrap a ``(batch, time, ensemble, grid, variables)`` tensor in a GriddedSource."""
    layout = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
    return GriddedSource(
        name="data",
        values=data,
        variables=list(variables),
        statistics=statistics,
        coordinates=torch.zeros(data.shape[layout.grid], 2),
        layout=layout,
    )


def test_align_view_to_layout_matches_model_output_tensor() -> None:
    """A full source is selected into model-output space with matching metadata."""
    name_to_index = {"x": 0, "y": 1, "z": 2, "f": 3}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, forcing=["f"])}
    full_stats = {
        "mean": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "stdev": torch.tensor([0.5, 1.0, 2.0, 4.0]),
        "minimum": torch.tensor([0.0, 0.0, 0.0, 0.0]),
        "maximum": torch.tensor([10.0, 10.0, 10.0, 10.0]),
    }
    # Selecting model-output space excludes the forcing variable "f".
    pred_tensor = torch.randn(1, 1, 1, 2, 4)
    y_pred = _gridded_view(pred_tensor, list(name_to_index), full_stats)

    module = SimpleNamespace(data_indices=data_indices)
    aligned = BaseTrainingModule._align_view_to_layout(module, y_pred, IndexSpace.MODEL_OUTPUT, "data")

    expected_names = list(data_indices["data"].model.output.ordered_names)
    assert list(aligned.variables) == expected_names
    assert len(aligned.name_to_index) == 3
    expected_positions = [name_to_index[n] for n in expected_names]
    for key, value in aligned.statistics.items():
        assert len(value) == 3
        torch.testing.assert_close(value, full_stats[key][expected_positions])
    torch.testing.assert_close(aligned.values, pred_tensor[..., :3])


def test_align_view_to_layout_is_noop_when_metadata_matches_tensor() -> None:
    """A full data-space view (metadata equals the layout variable set) is returned unchanged."""
    name_to_index = {"x": 0, "y": 1, "z": 2, "f": 3}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, forcing=["f"])}
    full_stats = {"stdev": torch.tensor([0.5, 1.0, 2.0, 4.0])}
    y = _gridded_view(torch.randn(1, 1, 1, 2, 4), list(name_to_index), full_stats)

    module = SimpleNamespace(data_indices=data_indices)
    aligned = BaseTrainingModule._align_view_to_layout(module, y, IndexSpace.DATA_FULL, "data")
    assert aligned is y


def test_align_view_to_layout_enables_postprocessing_of_model_output() -> None:
    """Selected model-output data and statistics can be denormalised together."""
    name_to_index = {"x": 0, "y": 1, "z": 2, "f": 3}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, forcing=["f"])}
    full_stats = {
        "mean": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "stdev": torch.tensor([0.5, 1.0, 2.0, 4.0]),
        "minimum": torch.tensor([0.0, 0.0, 0.0, 0.0]),
        "maximum": torch.tensor([10.0, 10.0, 10.0, 10.0]),
    }
    pred_tensor = torch.zeros(1, 1, 1, 2, 4)
    y_pred = _gridded_view(pred_tensor, list(name_to_index), full_stats)

    normalizer = InputNormalizer(config=DictConfig({"default": "mean-std"}))
    module = SimpleNamespace(data_indices=data_indices)
    aligned = BaseTrainingModule._align_view_to_layout(module, y_pred, IndexSpace.MODEL_OUTPUT, "data")

    denormalised = normalizer(aligned, in_place=False, inverse=True)
    torch.testing.assert_close(denormalised.values, full_stats["mean"][:3].expand(1, 1, 1, 2, 3))


def _tabular_view(
    data: list[torch.Tensor],
    variables: list[str],
    statistics: dict[str, torch.Tensor],
) -> Source:
    """Wrap a list of ``(grid, variables)`` tensors in a TabularSource (sparse obs)."""
    layout = TensorLayout(grid=0, variables=1)
    return TabularSource(
        name="data",
        values=data,
        variables=list(variables),
        statistics=statistics,
        coordinates=[torch.zeros(t.shape[0], 2) for t in data],
        layout=layout,
        timedeltas=[torch.zeros(t.shape[0]) for t in data],
        boundaries=[(slice(0, t.shape[0]),) for t in data],
    )


def test_align_view_to_layout_handles_tabular_list_data() -> None:
    """Sparse-obs views wrap a list of tensors; alignment must not introspect ``view.values``."""
    name_to_index = {"x": 0, "y": 1, "z": 2, "f": 3}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, forcing=["f"])}
    full_stats = {
        "mean": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "stdev": torch.tensor([0.5, 1.0, 2.0, 4.0]),
        "minimum": torch.tensor([0.0, 0.0, 0.0, 0.0]),
        "maximum": torch.tensor([10.0, 10.0, 10.0, 10.0]),
    }
    module = SimpleNamespace(data_indices=data_indices)

    # Full data-space target: list data, metadata already matches DATA_FULL -> no-op.
    y = _tabular_view([torch.zeros(5, 4)], list(name_to_index), full_stats)
    assert BaseTrainingModule._align_view_to_layout(module, y, IndexSpace.DATA_FULL, "data") is y

    # Select model-output variables from a valid full-data source.
    y_pred = _tabular_view([torch.zeros(5, 4)], list(name_to_index), full_stats)
    aligned = BaseTrainingModule._align_view_to_layout(module, y_pred, IndexSpace.MODEL_OUTPUT, "data")

    expected_names = list(data_indices["data"].model.output.ordered_names)
    assert list(aligned.variables) == expected_names
    for value in aligned.statistics.values():
        assert len(value) == len(expected_names)

    # Realigned metadata lets the post-processor denormalise the list data.
    normalizer = InputNormalizer(config=DictConfig({"default": "mean-std"}))
    denormalised = normalizer(aligned, in_place=False, inverse=True)
    assert denormalised.values[0].shape == (5, 3)


# ── plot_adapter delegation ────────────────────────────────────────────────────


def test_training_module_plot_adapter_delegates_to_task() -> None:
    """BaseTrainingModule.plot_adapter is a transparent proxy to task._plot_adapter."""
    task = Autoencoder()
    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.task = task
    assert module.plot_adapter is task._plot_adapter


def test_training_module_plot_adapter_reflects_forecaster_task() -> None:
    """When the task is a Forecaster, plot_adapter reports the correct output_times."""
    task = Forecaster(multistep_input=1, multistep_output=2, timestep="6h")
    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.task = task
    assert module.plot_adapter is task._plot_adapter


# ── SingleTraining._step integration ──────────────────────────────────────────


def _make_single_training(task: Any, data_indices: dict[str, IndexCollection]) -> SingleTraining:
    """Build a SingleTraining module wired for unit tests."""
    return _make_training_module(SingleTraining, task, data_indices)


def _make_training_module(
    module_cls: type[BaseTrainingModule],
    task: Any,
    data_indices: dict[str, IndexCollection],
) -> BaseTrainingModule:
    """Build a SingleTraining or EnsembleTraining module wired for unit tests."""
    module = module_cls.__new__(module_cls)
    pl.LightningModule.__init__(module)
    if issubclass(module_cls, EnsembleTraining):
        module.nens_per_device = 1
    _wire_training_module(
        module,
        data_indices=data_indices,
        config=_CFG_EMPTY,
        n_step_input=task.num_input_timesteps,
        n_step_output=task.num_output_timesteps,
        task=task,
    )
    module.model = DummyModel()
    module.is_first_step = False
    module.updating_scalars = {}
    module.target_dataset_names = module.dataset_names
    module.loss = {"data": DummyLoss()}
    module.loss_supports_sharding = False
    module.metrics_support_sharding = True
    return module


def _make_gridded_batch(data: torch.Tensor, variables: list[str] | None = None) -> Batch:
    variables = list(_NAME_TO_INDEX)[: data.shape[-1]] if variables is None else variables
    return build_batch(
        values={"data": data},
        coordinates={"data": torch.zeros(data.shape[-2], 2, dtype=data.dtype, device=data.device)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": variables},
        statistics={"data": {}},
    )


def _make_target_pair(
    data: torch.Tensor,
    variables: list[str] | None = None,
) -> tuple[Batch, dict[str, BaseTemplate], Batch]:
    target = _make_gridded_batch(data, variables=variables)
    return target, target.template(), target.select(variables=[])


def test_single_training_step_with_forecaster(monkeypatch: pytest.MonkeyPatch) -> None:
    """SingleTraining._step with Forecaster returns one y_pred per rollout step."""
    data_indices = _data_indices_single()
    # Rollout=1: steps = ({"rollout_step": 0},), offsets = [0h, +6h]
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    module = _make_single_training(task, data_indices)

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    # batch time-steps correspond to offsets [0h, +6h]
    batch = _make_gridded_batch(torch.randn(b, 2, e, g, v))
    output = module._step(batch, validation_mode=False)

    _assert_step_return_format(output, expected_len=1)
    assert output.predictions[0]["data"].values.shape == (b, 1, e, g, v)


def test_single_training_step_with_autoencoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """SingleTraining._step with Autoencoder returns one y_pred for the single step."""
    data_indices = _data_indices_single()
    task = Autoencoder()
    module = _make_single_training(task, data_indices)

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    # Autoencoder: single time step at t=0
    batch = _make_gridded_batch(torch.randn(b, 1, e, g, v))
    output = module._step(batch, validation_mode=False)

    _assert_step_return_format(output, expected_len=1)


def test_single_training_step_with_temporal_downscaler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SingleTraining._step with TemporalDownscaler returns one y_pred (single step)."""
    data_indices = _data_indices_single()
    # 18h → 6h without boundaries: interior offsets [6h, 12h], inputs [0h, 18h]
    task = TemporalDownscaler(
        input_timestep="18h",
        output_timestep="6h",
        output_left_boundary=False,
        output_right_boundary=False,
    )
    module = _make_single_training(task, data_indices)

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    # offsets = [0h, 6h, 12h, 18h] → 4 time steps
    batch = _make_gridded_batch(torch.randn(b, 4, e, g, v))
    output = module._step(batch, validation_mode=False)

    _assert_step_return_format(output, expected_len=1)


# ── SingleTraining: loss averaging ────────────────────────────────────────────


def test_single_training_loss_is_averaged_over_num_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_step returns loss / num_steps (average over all rollout iterations)."""
    data_indices = _data_indices_single()
    # 2 steps at construction time so the loop runs twice
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
    )
    module = _make_single_training(task, data_indices)

    per_step_losses = iter([torch.tensor(2.0), torch.tensor(4.0)])
    dummy_target = _make_target_pair(torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX)))

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_target)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (next(per_step_losses), {}, dummy_target[0]),
    )

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = _make_gridded_batch(torch.randn(b, 2, e, g, v))
    output = module._step(batch, validation_mode=False)

    # Expected average: 3.0 = (2.0 + 4.0) / 2
    assert torch.isclose(output.loss, torch.tensor(3.0)), f"Expected 3.0, got {output.loss.item()}"


def _make_scripted_rollout_module(
    monkeypatch: pytest.MonkeyPatch,
    module_cls: type[BaseTrainingModule],
    *,
    rollout: dict[str, int],
    validation_rollout: int | None,
    per_step_losses: list[float],
) -> BaseTrainingModule:
    """Build a module with a real Forecaster whose per-step dataset losses are scripted.

    Only ``compute_dataset_loss_metrics`` is stubbed: each step returns its scripted value both as the dataset loss
    and as the metric ``metric/<step>``, so the real ``compute_loss_metrics`` builds the metric keys.
    """
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout=rollout,
        validation_rollout=validation_rollout,
    )
    module = _make_training_module(module_cls, task, _data_indices_single())

    losses = iter([torch.tensor(value) for value in per_step_losses])
    dummy_target = _make_target_pair(torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX)))

    def scripted_loss_metrics(
        y_pred: Source,
        *_args: Any,
        rollout_step: int,
        validation_mode: bool = False,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], Source]:
        value = next(losses)
        metrics = {f"metric/{rollout_step + 1}": value} if validation_mode else {}
        return value, metrics, y_pred

    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_target)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    # compute_loss_metrics requires a Batch prediction; its contents are irrelevant here.
    monkeypatch.setattr(module, "forward", lambda *_a, **_kw: dummy_target[0])
    monkeypatch.setattr(module, "compute_dataset_loss_metrics", scripted_loss_metrics)
    monkeypatch.setattr(module_cls, "logger_enabled", False)
    monkeypatch.setattr(module, "log", MagicMock())
    return module


def _rollout_batch() -> Batch:
    return _make_gridded_batch(torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX)))


def _assert_metrics(metrics: dict[str, torch.Tensor], expected: dict[str, float]) -> None:
    assert sorted(metrics) == sorted(expected)
    for name, value in expected.items():
        assert torch.isclose(metrics[name], torch.tensor(value)), f"{name}: expected {value}, got {metrics[name]}"


@pytest.mark.parametrize("module_cls", [SingleTraining, EnsembleTraining])
def test_validation_step_longer_validation_rollout(
    monkeypatch: pytest.MonkeyPatch,
    module_cls: type[BaseTrainingModule],
) -> None:
    """validation_rollout > training rollout: losses average the training rollout, metrics cover every step."""
    module = _make_scripted_rollout_module(
        monkeypatch,
        module_cls,
        rollout={"start": 2, "maximum": 2},
        validation_rollout=4,
        per_step_losses=[2.0, 4.0, 100.0, 200.0],
    )

    output = module.validation_step(_rollout_batch(), batch_idx=0)

    # Steps 3 and 4 are unrolled but excluded from the losses: (2.0 + 4.0) / 2 = 3.0
    assert torch.isclose(output.loss, torch.tensor(3.0)), f"Expected 3.0, got {output.loss.item()}"
    _assert_metrics(
        output.metrics,
        {
            "data_dummyloss_loss": 3.0,
            "data_metric/1": 2.0,
            "data_metric/2": 4.0,
            "data_metric/3": 100.0,
            "data_metric/4": 200.0,
        },
    )


@pytest.mark.parametrize("module_cls", [SingleTraining, EnsembleTraining])
def test_validation_step_shorter_validation_rollout(
    monkeypatch: pytest.MonkeyPatch,
    module_cls: type[BaseTrainingModule],
) -> None:
    """validation_rollout < training rollout: all training steps are unrolled, losses and metrics cover them."""
    module = _make_scripted_rollout_module(
        monkeypatch,
        module_cls,
        rollout={"start": 3, "maximum": 3},
        validation_rollout=2,
        per_step_losses=[1.0, 2.0, 6.0],
    )

    output = module.validation_step(_rollout_batch(), batch_idx=0)

    # All three training steps enter the losses: (1.0 + 2.0 + 6.0) / 3 = 3.0
    assert torch.isclose(output.loss, torch.tensor(3.0)), f"Expected 3.0, got {output.loss.item()}"
    _assert_metrics(
        output.metrics,
        {"data_dummyloss_loss": 3.0, "data_metric/1": 1.0, "data_metric/2": 2.0, "data_metric/3": 6.0},
    )


@pytest.mark.parametrize("module_cls", [SingleTraining, EnsembleTraining])
def test_validation_step_unset_validation_rollout_follows_training_rollout(
    monkeypatch: pytest.MonkeyPatch,
    module_cls: type[BaseTrainingModule],
) -> None:
    """validation_rollout unset: validation unrolls exactly the current training rollout."""
    module = _make_scripted_rollout_module(
        monkeypatch,
        module_cls,
        rollout={"start": 1, "epoch_increment": 1, "maximum": 3},
        validation_rollout=None,
        per_step_losses=[2.0],
    )

    output = module.validation_step(_rollout_batch(), batch_idx=0)

    assert torch.isclose(output.loss, torch.tensor(2.0)), f"Expected 2.0, got {output.loss.item()}"
    _assert_metrics(output.metrics, {"data_dummyloss_loss": 2.0, "data_metric/1": 2.0})


@pytest.mark.parametrize("module_cls", [SingleTraining, EnsembleTraining])
def test_training_step_averages_all_rollout_steps_without_metrics(
    monkeypatch: pytest.MonkeyPatch,
    module_cls: type[BaseTrainingModule],
) -> None:
    """In training mode every rollout step enters the loss and no metrics are produced."""
    module = _make_scripted_rollout_module(
        monkeypatch,
        module_cls,
        rollout={"start": 2, "maximum": 2},
        validation_rollout=4,
        per_step_losses=[2.0, 4.0],
    )

    output = module._step(_rollout_batch())

    assert torch.isclose(output.loss, torch.tensor(3.0)), f"Expected 3.0, got {output.loss.item()}"
    assert output.metrics == {}
    assert len(output.predictions) == 2


def test_single_training_advance_input_called_between_rollout_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """advance_input is invoked once for each rollout step except the last."""
    data_indices = _data_indices_single()
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
    )
    module = _make_single_training(task, data_indices)
    module.output_mask = {"data": NoOutputMask()}

    advance_calls: list[dict[str, Any]] = []
    dummy_target = _make_target_pair(torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX)))

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_target)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_target[0]),
    )

    def _advance_input(x: Batch, *_args: Any, **kwargs: Any) -> Batch:
        advance_calls.append(kwargs.copy())
        return x

    monkeypatch.setattr(task, "advance_input", _advance_input)

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = _make_gridded_batch(torch.randn(b, 2, e, g, v))
    module._step(batch, validation_mode=False)

    assert len(advance_calls) == task.num_steps - 1
    for kwargs in advance_calls:
        assert kwargs["output_mask"] is module.output_mask


def test_single_training_forcing_advances_across_rollout_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each forcing variables in input are refreshed from the batch before each rollout step."""
    name_to_index = {"prog": 0, "force": 1}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, forcing=["force"])}

    task = Forecaster(
        multistep_input=2,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 3, "maximum": 3},
    )
    module = _make_single_training(task, data_indices)

    # Capture the model input tensor at each rollout step by wrapping forward.
    captured: list[torch.Tensor] = []
    real_forward = module.forward

    def spy_forward(x: Batch, *args: Any, **kwargs: Any) -> Batch:
        captured.append(x["data"].values.clone())
        return real_forward(x, *args, **kwargs)

    monkeypatch.setattr(module, "forward", spy_forward)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    # Full training offsets are [-6h, 0h, 6h, 12h, 18h] -> batch time dim of 5.
    # Forcing (variable index 1) carries a distinctive value per time step so we can
    # verify which batch time each advanced input pulled its forcing from.
    force_col = name_to_index["force"]
    b, e, g, v = 1, 1, 3, len(name_to_index)
    batch_data = torch.zeros(b, 5, e, g, v)
    for t in range(5):
        batch_data[:, t, ..., force_col] = 100.0 + 10.0 * t
    batch = _make_gridded_batch(batch_data, variables=list(name_to_index))

    module._step(batch, validation_mode=False)

    assert len(captured) == 3
    expected_forcing = [110.0, 120.0, 130.0]
    for step, (x_in, expected) in enumerate(zip(captured, expected_forcing, strict=True)):
        got = x_in[:, -1, ..., force_col]
        assert torch.all(got == expected), (
            f"rollout step {step}: newest input forcing should be {expected} "
            f"(refreshed from batch), got {got.unique().tolist()}."
        )


# ── TransportTraining EDM transport _step integration ─────────────────────────────


def test_edm_transport_training_step_with_forecaster() -> None:
    """TransportTraining._step returns a single transport prediction for a one-step forecaster."""

    class _DummyTransportWrapper:
        """Wraps DummyTransportModel to match the training module's nested model API."""

        def __init__(self, inner: DummyTransportModel) -> None:
            self.model = inner
            self.pre_processors = {"data": Processors([])}
            self.post_processors = {"data": Processors([], inverse=True)}

    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_DIFFUSION, task=task)
    forecaster.model = _DummyTransportWrapper(
        DummyTransportModel(),
    )
    forecaster._prediction_mode = StatePredictionMode(forecaster)
    forecaster._transport_objective = EDMDiffusionTransportObjective(forecaster)
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": MSELoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    # offsets=[0h, +6h] → 2 time steps
    batch = _make_gridded_batch(torch.randn(b, 2, e, g, v))
    output = forecaster._step(batch=batch, validation_mode=False)

    _assert_step_return_format(output, expected_len=1)
    assert output.predictions[0]["data"].values.shape == (b, 1, e, g, v)


# ── EnsembleTraining: expand helper ────────────────────────────────────────────


def test_ensemble_expand_ens_dim_tiles_ensemble_dimension() -> None:
    """_expand_ens_dim tiles the ensemble (dim=2) by nens_per_device."""
    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    forecaster.nens_per_device = 3

    b, t, e, g, v = 2, 1, 1, 4, 2
    batch = _make_gridded_batch(torch.randn(b, t, e, g, v))
    expanded = forecaster._expand_ens_dim(batch)
    assert expanded["data"].values.shape == (b, t, 3, g, v)


def test_ensemble_expand_ens_dim_tiles_tabular_members() -> None:
    """_expand_ens_dim tiles each (1, N, V) observation sample along its ensemble axis."""
    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    forecaster.nens_per_device = 3

    # the layout and per-sample shape TabularDataReader emits
    batch = build_batch(
        values={"obs": [torch.randn(1, 5, 2), torch.randn(1, 4, 2)]},
        coordinates={"obs": [torch.zeros(5, 2), torch.zeros(4, 2)]},
        timedeltas={"obs": [torch.zeros(5), torch.zeros(4)]},
        metadata={"obs": {"boundaries": [(slice(0, 5),), (slice(0, 4),)]}},
        layouts={"obs": TensorLayout(ensemble=0, grid=1, variables=2)},
        variables={"obs": ["a", "b"]},
    )

    expanded = forecaster._expand_ens_dim(batch)
    assert [tuple(sample.shape) for sample in expanded["obs"].values] == [(3, 5, 2), (3, 4, 2)]
    for original, tiled in zip(batch["obs"].values, expanded["obs"].values, strict=True):
        torch.testing.assert_close(tiled, original.expand_as(tiled))


def test_ensemble_member_template_describes_tiled_members() -> None:
    """The output template carries nens_per_device members without copying the single-member targets."""
    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    forecaster.nens_per_device = 3

    b, t, g, v = 2, 1, 4, 2
    targets = _make_gridded_batch(torch.randn(b, t, 1, g, v))
    template = forecaster._member_template(targets.template())["data"]
    assert not hasattr(template, "data")
    assert template.ensemble_size == 3
    # the decoder's target node count comes from the flattened template
    assert template.flatten().coordinates.shape[0] == b * 3 * g
    # the loss target keeps its single member
    assert targets["data"].ensemble_size == 1

    obs = build_batch(
        values={"obs": [torch.randn(1, 5, 2), torch.randn(1, 4, 2)]},
        coordinates={"obs": [torch.zeros(5, 2), torch.zeros(4, 2)]},
        timedeltas={"obs": [torch.zeros(5), torch.zeros(4)]},
        metadata={"obs": {"boundaries": [(slice(0, 5),), (slice(0, 4),)]}},
        layouts={"obs": TensorLayout(ensemble=0, grid=1, variables=2)},
        variables={"obs": ["a", "b"]},
    )
    flat = forecaster._member_template(obs.template())["obs"].flatten()
    assert flat.coordinates.shape[0] == 3 * (5 + 4)
    assert flat.batch_sizes == (5, 5, 5, 4, 4, 4)


# ── EnsembleTraining._step integration ────────────────────────────────────────


def test_ensemble_training_step_with_forecaster(monkeypatch: pytest.MonkeyPatch) -> None:
    """EnsembleTraining._step expands inputs and keeps target ensemble dimension for loss."""
    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    forecaster.n_step_input = {"data": 1}
    forecaster.n_step_output = {"data": 1}
    forecaster.nens_per_device = 2
    forecaster.model = DummyModel()
    forecaster.output_mask = {"data": NoOutputMask()}
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    target_shapes = []

    def _stub_compute_loss_metrics(
        y_pred: dict[str, torch.Tensor],
        y: Batch,
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        ref = next(iter(y_pred.values()))
        target_shapes.append(next(iter(y.values())).values.shape)
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _stub_compute_loss_metrics)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, e_orig, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    # offsets=[0h, +6h] → 2 time steps; ensemble dim=1 (will be expanded to nens_per_device=2)
    batch = _make_gridded_batch(torch.randn(b, 2, e_orig, g, v))
    output = forecaster._step(batch=batch, validation_mode=False)

    assert isinstance(output.loss, torch.Tensor)
    assert isinstance(output.predictions, list)
    assert len(output.predictions) == task.num_steps  # 1 rollout step
    # y_pred shape: (b, n_step_output, nens_per_device, g, v)
    assert output.predictions[0]["data"].values.shape == (b, 1, forecaster.nens_per_device, g, v)
    assert target_shapes == [torch.Size((b, 1, 1, g, v))]


# ── Multi-step rollout correctness ────────────────────────────────────────────


class _RecordingModel:
    """Wraps DummyModel and records a clone of every input payload it receives."""

    def __init__(self, inner: DummyModel) -> None:
        self._inner = inner
        self.recorded_x: list[dict[str, torch.Tensor]] = []

    def __call__(self, x: Batch, **kw: Any) -> Batch:
        self.recorded_x.append({name: source.values.clone() for name, source in x.items()})
        return self._inner(x, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_single_training_multi_rollout_accumulates_one_pred_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The y_preds list returned by _step has exactly one entry per rollout step."""
    data_indices = _data_indices_single()
    # offsets for rollout=3: [0h, 6h, 12h, 18h] → 4 time steps in batch
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 3, "maximum": 3},
        data_frequency="6h",
    )
    module = _make_single_training(task, data_indices)

    dummy_target = _make_target_pair(torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX)))

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_target)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = _make_gridded_batch(torch.randn(b, 4, e, g, v))
    output = module._step(batch, validation_mode=False)

    assert len(output.predictions) == 3, f"Expected 3 y_pred entries for rollout=3, got {len(output.predictions)}"
    for pred in output.predictions:
        assert pred["data"].values.shape == (b, 1, e, g, v)


def test_single_training_rollout_step_kwarg_propagated_to_get_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """task.get_targets is called with rollout_step=0 then rollout_step=1 in order.

    This ensures each rollout step fetches the correct target time slice from the batch,
    not the same slice repeated.
    """
    data_indices = _data_indices_single()
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        data_frequency="6h",
    )
    module = _make_single_training(task, data_indices)

    captured_kwargs: list[dict] = []
    dummy_target = _make_target_pair(torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX)))

    def spy_get_targets(*_args: Any, **kwargs: Any) -> tuple[Batch, dict[str, BaseTemplate], Batch]:
        captured_kwargs.append(kwargs.copy())
        return dummy_target

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", spy_get_targets)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    # offsets for rollout=2: [0h, +6h, +12h] → 3 time steps
    batch = _make_gridded_batch(torch.randn(b, 3, e, g, v))
    module._step(batch, validation_mode=False)

    assert len(captured_kwargs) == 2, "get_targets must be called once per rollout step"
    assert captured_kwargs[0].get("rollout_step") == 0
    assert captured_kwargs[1].get("rollout_step") == 1


def test_single_training_rollout_step_kwarg_propagated_to_compute_loss_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compute_loss_metrics receives rollout_step=0 then rollout_step=1 in order.

    rollout_step is used inside compute_loss_metrics for per-step metric naming
    (e.g. _rstep0, _rstep1); wrong values would mis-name or collide metrics.
    """
    data_indices = _data_indices_single()
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        data_frequency="6h",
    )
    module = _make_single_training(task, data_indices)

    captured_kwargs: list[dict] = []
    dummy_target = _make_target_pair(torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX)))

    def spy_compute_loss_metrics(
        y_pred: dict[str, torch.Tensor],
        _y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured_kwargs.append(kwargs.copy())
        return torch.tensor(0.0), {}, y_pred

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_target)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(module, "compute_loss_metrics", spy_compute_loss_metrics)

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = _make_gridded_batch(torch.randn(b, 3, e, g, v))
    module._step(batch, validation_mode=False)

    assert len(captured_kwargs) == 2, "compute_loss_metrics must be called once per rollout step"
    assert captured_kwargs[0].get("rollout_step") == 0
    assert captured_kwargs[1].get("rollout_step") == 1


def test_single_training_model_receives_updated_input_at_each_rollout_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second rollout step's forward pass receives the x returned by advance_input.

    This is the core plumbing test for the autoregressive loop: the output of
    ``advance_input`` at step N must become the model input at step N+1.
    We verify this by patching ``advance_input`` to add 1.0 to every element
    (a deterministic marker) and checking that recorded_x[1] == recorded_x[0] + 1.
    """
    data_indices = _data_indices_single()
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        data_frequency="6h",
    )
    module = _make_single_training(task, data_indices)

    recorder = _RecordingModel(module.model)
    module.model = recorder

    dummy_target = _make_target_pair(torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX)))

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_target)
    # advance_input adds 1.0 so we can detect its result in the next input.
    monkeypatch.setattr(
        task,
        "advance_input",
        lambda x, *_a, **_kw: x.with_data({dataset_name: view.values + 1.0 for dataset_name, view in x.items()}),
    )
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = _make_gridded_batch(torch.randn(b, 2, e, g, v))
    module._step(batch, validation_mode=False)

    assert len(recorder.recorded_x) == 2, "Model should be called exactly once per rollout step"
    # The second input must be exactly (first input + 1.0) — i.e., the value that
    # advance_input returned — proving _step threads advance_input's output forward.
    assert torch.allclose(
        recorder.recorded_x[1]["data"],
        recorder.recorded_x[0]["data"] + 1.0,
    ), "Second forward pass must receive the x returned by advance_input, not the original"


def test_ensemble_training_multi_rollout_accumulates_one_pred_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EnsembleTraining._step with rollout=2 appends one y_pred entry per rollout step."""
    data_indices = _data_indices_single()
    task = Forecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        data_frequency="6h",
    )

    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    forecaster.n_step_input = {"data": 1}
    forecaster.n_step_output = {"data": 1}
    forecaster.nens_per_device = 2
    forecaster.model = DummyModel()
    forecaster.output_mask = {"data": NoOutputMask()}
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    def _stub_compute_loss_metrics(
        y_pred: dict[str, torch.Tensor],
        _y: dict[str, torch.Tensor],
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        ref = next(iter(y_pred.values()))
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _stub_compute_loss_metrics)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    dummy_target = _make_target_pair(torch.zeros(b, 1, 1, g, v))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_target)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    batch = _make_gridded_batch(torch.randn(b, 2, e, g, v))
    output = forecaster._step(batch=batch, validation_mode=False)

    assert len(output.predictions) == 2, f"Expected 2 y_pred entries for rollout=2, got {len(output.predictions)}"
    for pred in output.predictions:
        assert pred["data"].values.shape == (b, 1, forecaster.nens_per_device, g, v)


# ── DATA_FULL target layout correctness ───────────────────────────────────────


def test_single_training_uses_data_full_target_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SingleTraining._step must pass target_layout=DATA_FULL and the full (unfiltered) batch slice as y.

    When forcing variables are present the DATA_FULL variable count is larger than the
    DATA_OUTPUT count. Passing the already-filtered batch with DATA_FULL layout indices
    would cause an out-of-bounds CUDA assert.  This test verifies that get_targets()
    returns the full batch slice and that target_layout=DATA_FULL is declared.
    """
    # Include a forcing variable so DATA_FULL (3) > DATA_OUTPUT (2).
    name_to_index = {"prog_0": 0, "forcing_0": 1, "prog_1": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, forcing=["forcing_0"])}
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    forecaster.model = DummyModel()
    forecaster.output_mask = {"data": NoOutputMask()}
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    captured: dict[str, Any] = {}

    def _compute_loss_metrics_stub(
        y_pred: dict[str, torch.Tensor],
        y: Batch,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["pred_vars"] = y_pred["data"].values.shape[-1]
        captured["target_vars"] = y["data"].values.shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        ref = next(iter(y_pred.values()))
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = _make_gridded_batch(torch.randn(b, 2, e, g, full_v), variables=list(name_to_index))
    forecaster._step(batch=batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.DATA_FULL
    # Target must contain ALL variables (DATA_FULL), not just output vars (DATA_OUTPUT).
    assert captured["target_vars"] == full_v, (
        f"Expected target to have {full_v} (DATA_FULL) vars, got {captured['target_vars']}. "
        "get_targets() must not pre-filter to data.output.full."
    )


def test_ensemble_training_uses_data_full_target_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EnsembleTraining._step must pass target_layout=DATA_FULL with the full batch slice as y."""
    name_to_index = {"prog_0": 0, "forcing_0": 1, "prog_1": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, forcing=["forcing_0"])}
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    forecaster.n_step_input = {"data": 1}
    forecaster.n_step_output = {"data": 1}
    forecaster.nens_per_device = 2
    forecaster.model = DummyModel()
    forecaster.output_mask = {"data": NoOutputMask()}
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    captured: dict[str, Any] = {}

    def _compute_loss_metrics_stub(
        y_pred: dict[str, torch.Tensor],
        y: Batch,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["target_vars"] = y["data"].values.shape[-1]
        captured["target_layout"] = kwargs["target_layout"]
        ref = next(iter(y_pred.values()))
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = _make_gridded_batch(torch.randn(b, 2, e, g, full_v), variables=list(name_to_index))
    forecaster._step(batch=batch, validation_mode=False)

    assert captured["target_layout"] == IndexSpace.DATA_FULL
    assert captured["target_vars"] == full_v, (
        f"Expected target to have {full_v} (DATA_FULL) vars, got {captured['target_vars']}."
    )


def test_edm_transport_training_uses_data_full_target_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining EDM transport _step must pass target_layout=DATA_FULL with the full batch slice as y."""

    class _DummyTransportWrapper:
        def __init__(self, inner: DummyTransportModel) -> None:
            self.model = inner
            self.pre_processors = {"data": Processors([])}
            self.post_processors = {"data": Processors([], inverse=True)}

    # Include an extra target (observation) variable to exercise the target-variable path.
    name_to_index = {"A": 0, "B": 1, "obs_A": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, target=["obs_A"])}
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_DIFFUSION, task=task)
    forecaster.model = _DummyTransportWrapper(
        DummyTransportModel(),
    )
    forecaster._prediction_mode = StatePredictionMode(forecaster)
    forecaster._transport_objective = EDMDiffusionTransportObjective(forecaster)
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    captured: dict[str, Any] = {}

    def _compute_loss_metrics_stub(
        y_pred: Batch,
        y: Batch,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, Batch]:
        captured["pred_vars"] = y_pred["data"].values.shape[-1]
        captured["target_vars"] = y["data"].values.shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        pred = y_pred["data"].values
        return torch.zeros(1, dtype=pred.dtype, device=pred.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = build_batch(
        values={"data": torch.randn(b, 2, e, g, full_v)},
        coordinates={"data": torch.zeros(g, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": list(name_to_index)},
        statistics={"data": {}},
    )
    forecaster._step(batch=batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.DATA_FULL
    assert captured["pred_vars"] == len(data_indices["data"].model.output.full)
    assert captured["target_vars"] == full_v, (
        f"Expected target to have {full_v} (DATA_FULL) vars, got {captured['target_vars']}."
    )


def test_transport_training_target_reduction_fast_paths() -> None:
    """reduce_data_output_target_to_model_output keeps the payload when every variable is kept in order."""
    module = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(module)

    # Identity: model.output == data.output (no target/forcing/diagnostic), so no selection needed.
    data_indices_identity = {"data": _make_minimal_index_collection({"A": 0, "B": 1})}
    _wire_training_module(module, data_indices=data_indices_identity, config=_CFG_DIFFUSION)
    y_identity = _make_gridded_batch(torch.randn((2, 1, 1, 4, 2), dtype=torch.float32), variables=["A", "B"])
    y_model_identity = module.reduce_data_output_target_to_model_output(y_identity)
    assert y_model_identity["data"].values is y_identity["data"].values

    # Non-contiguous: obs_A sits between A and B in the original variable ordering
    # (name_to_index = {A:0, obs_A:1, B:2}) so data.output is [A, obs_A, B] (sorted by index).
    # model.output = [A, B] → positions [0, 2] in data.output, which is non-contiguous.
    data_indices_non_contiguous = {
        "data": _make_minimal_index_collection(
            {"A": 0, "obs_A": 1, "B": 2},
            target=["obs_A"],
        ),
    }
    _wire_training_module(module, data_indices=data_indices_non_contiguous, config=_CFG_DIFFUSION)
    y_non_contiguous = _make_gridded_batch(
        torch.randn((2, 1, 1, 4, 3), dtype=torch.float32),
        variables=["A", "obs_A", "B"],
    )
    y_model_non_contiguous = module.reduce_data_output_target_to_model_output(y_non_contiguous)
    expected_non_contiguous = y_non_contiguous["data"].values.index_select(
        -1,
        torch.tensor([0, 2], dtype=torch.long),
    )
    torch.testing.assert_close(y_model_non_contiguous["data"].values, expected_non_contiguous)
    assert (
        y_model_non_contiguous["data"].values.untyped_storage().data_ptr()
        != y_non_contiguous["data"].values.untyped_storage().data_ptr()
    )


def test_flow_matching_training_uses_model_output_target_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining flow matching _step must pass target_layout=MODEL_OUTPUT for the velocity target."""

    class _DummyTransportWrapper:
        def __init__(self, inner: DummyTransportModel) -> None:
            self.model = inner
            self.pre_processors = {"data": Processors([])}
            self.post_processors = {"data": Processors([], inverse=True)}

    name_to_index = {"A": 0, "B": 1, "obs_A": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, target=["obs_A"])}
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    transport_model = DummyTransportModel()
    forecaster.model = _DummyTransportWrapper(transport_model)
    forecaster._prediction_mode = StatePredictionMode(forecaster)
    forecaster._transport_objective = FlowMatchingTransportObjective(forecaster)
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    captured: dict[str, Any] = {}

    def _compute_loss_metrics_stub(
        y_pred: Batch,
        y: Batch,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, Batch]:
        captured["pred_vars"] = y_pred["data"].values.shape[-1]
        captured["target_vars"] = y["data"].values.shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        pred = y_pred["data"].values
        return torch.zeros(1, dtype=pred.dtype, device=pred.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = build_batch(
        values={"data": torch.randn(b, 2, e, g, full_v)},
        coordinates={"data": torch.zeros(g, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": list(name_to_index)},
        statistics={"data": {}},
    )
    forecaster._step(batch=batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["pred_vars"] == len(data_indices["data"].model.output.full)
    assert captured["target_vars"] == len(data_indices["data"].model.output.full)


class _ReferencePredictionMode(StatePredictionMode):
    """State targets with a reference, as the tendency prediction mode gives them."""

    def prepare_target(self, batch: Batch, x: Batch) -> PreparedPredictionTarget:
        prepared = super().prepare_target(batch, x)
        return dataclasses.replace(prepared, reference=prepared.metric_target.map_data(lambda data: data + 1.0))


@pytest.mark.parametrize("prediction_mode", [StatePredictionMode, _ReferencePredictionMode], ids=["state", "reference"])
def test_transport_validation_returns_conditioned_target_for_plotting(
    monkeypatch: pytest.MonkeyPatch,
    prediction_mode: type[StatePredictionMode],
) -> None:
    """TransportTraining returns the validation conditioned target, and the reference if any, for the plots."""

    class _DummyTransportObjective:
        def __init__(self) -> None:
            self.noisy_target: Batch | None = None

        def prepare(self, prepared: PreparedPredictionTarget) -> PreparedTransportObjective:
            self.noisy_target = prepared.model_target.map_data(lambda data: data + 3.0)
            condition = {
                dataset_name: torch.zeros(target.condition_shape) for dataset_name, target in self.noisy_target.items()
            }
            return PreparedTransportObjective(
                noisy_target=self.noisy_target,
                condition=condition,
                loss_target=prepared.model_target,
                loss_target_layout=IndexSpace.MODEL_OUTPUT,
                pred_layout=IndexSpace.MODEL_OUTPUT,
                weights=None,
            )

        def reconstruct_endpoint(
            self,
            prediction: Batch,
            objective: PreparedTransportObjective,
        ) -> Batch:
            del objective
            return prediction

        def prepare_loss_prediction(
            self,
            prediction: Batch,
            objective: PreparedTransportObjective,
        ) -> Batch:
            del objective
            return prediction

    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)

    class _EchoTransportModel:
        """Predicts the conditioned target it is given."""

        target_datasets: ClassVar[list[str]] = ["data"]

        def __call__(self, x: Batch, noisy_target: Batch, condition: dict, **_kwargs: Any) -> Batch:
            del x, condition
            return noisy_target

    forecaster.model = SimpleNamespace(
        model=_EchoTransportModel(),
        pre_processors={"data": Processors([])},
        post_processors={"data": Processors([], inverse=True)},
    )
    objective = _DummyTransportObjective()
    forecaster._prediction_mode = prediction_mode(forecaster)
    forecaster._transport_objective = objective
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    prepare_target = forecaster._prediction_mode.prepare_target
    prepared_targets = []

    def _record_prepare_target(batch: Batch, x: Batch) -> PreparedPredictionTarget:
        prepared_targets.append(prepare_target(batch, x))
        return prepared_targets[-1]

    monkeypatch.setattr(forecaster._prediction_mode, "prepare_target", _record_prepare_target)

    def _compute_loss_metrics_stub(
        y_pred: Batch,
        y: Batch,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, Batch]:
        del y, kwargs
        return torch.zeros(1, dtype=y_pred["data"].values.dtype), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    batch = build_batch(
        values={"data": torch.randn(2, 2, 1, 4, len(_NAME_TO_INDEX))},
        coordinates={"data": torch.zeros(4, 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": list(_NAME_TO_INDEX)},
        statistics={"data": {}},
    )
    output = forecaster._step(batch=batch, validation_mode=True)

    assert objective.noisy_target is not None
    auxiliary_output = output.plot_kwargs["auxiliary_output"]
    torch.testing.assert_close(
        auxiliary_output["data"].values,
        objective.noisy_target["data"].values,
    )
    assert auxiliary_output["data"].values.requires_grad is False
    reference = prepared_targets[-1].reference
    if reference is None:
        assert "plot_input" not in output.plot_kwargs
    else:
        torch.testing.assert_close(output.plot_kwargs["plot_input"]["data"].values, reference["data"].values)


def test_flow_matching_tendency_training_step_uses_model_output_velocity_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining flow matching can train the velocity in MODEL_OUTPUT tendency space."""

    class _DummyTransportWrapper:
        def __init__(self, inner: DummyTransportModel) -> None:
            self.model = inner
            self.pre_processors = {"data": Processors([])}
            self.post_processors = {"data": Processors([], inverse=True)}

    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    transport_model = DummyTransportModel()
    forecaster.model = _DummyTransportWrapper(transport_model)
    forecaster._transport_objective = FlowMatchingTransportObjective(forecaster)
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    n_model = len(data_indices["data"].model.output.full)

    def _batch(data: torch.Tensor) -> Batch:
        return build_batch(
            values={"data": data},
            coordinates={"data": torch.zeros(g, 2)},
            metadata={"static_coords": frozenset({"data"})},
            layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
            variables={"data": list(_NAME_TO_INDEX)[: data.shape[-1]]},
            statistics={"data": {}},
        )

    state_target = _batch(torch.randn(b, 1, e, g, v))
    tendency_target = _batch(torch.randn(b, 1, e, g, n_model))

    class _DummyPredictionMode:
        def prepare_target(
            self,
            batch: dict[str, torch.Tensor],
            x: dict[str, torch.Tensor],
        ) -> PreparedPredictionTarget:
            del batch, x
            return PreparedPredictionTarget(
                model_target=tendency_target,
                loss_target=tendency_target,
                loss_target_layout=IndexSpace.MODEL_OUTPUT,
                metric_target=state_target,
                model_target_missing=tendency_target,
            )

        def reconstruct_prediction(
            self,
            prediction: dict[str, torch.Tensor],
            prepared: PreparedPredictionTarget,
        ) -> dict[str, torch.Tensor]:
            del prepared
            return prediction

        def prepare_metric_target(self, prepared: PreparedPredictionTarget) -> dict[str, torch.Tensor]:
            return prepared.metric_target

    forecaster._prediction_mode = _DummyPredictionMode()

    captured: dict[str, Any] = {}

    def _compute_loss_metrics_stub(
        y_pred: Batch,
        y: Batch,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, Batch]:
        captured["pred_vars"] = y_pred["data"].values.shape[-1]
        captured["target_vars"] = y["data"].values.shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        pred = y_pred["data"].values
        return torch.zeros(1, dtype=pred.dtype, device=pred.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)

    batch = _batch(torch.randn(b, 2, e, g, v))
    forecaster._step(batch=batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["pred_vars"] == n_model
    assert captured["target_vars"] == n_model


def test_edm_transport_tendency_training_compute_dataset_loss_metrics_uses_metric_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining EDM transport tendency metrics must use DATA_FULL for validation metrics."""
    name_to_index = {"A": 0, "B": 1, "obs_A": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, target=["obs_A"])}

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_DIFFUSION)

    captured: dict[str, Any] = {}

    def _prepare_tensors_stub(
        self: TransportTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        validation_mode: bool = False,
        dataset_name: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, slice]:
        del self, validation_mode, dataset_name
        return y_pred, y, slice(0, 1)

    def _compute_loss_stub(
        self: TransportTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del self, y_pred, y
        captured["loss_kwargs"] = kwargs
        return torch.tensor(0.0)

    def _compute_metrics_stub(
        self: TransportTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del self, y_pred
        captured["metric_target"] = y
        captured["metric_kwargs"] = kwargs
        return {"dummy": torch.tensor(1.0)}

    monkeypatch.setattr(
        TransportTraining,
        "_prepare_tensors_for_loss",
        _prepare_tensors_stub,
        raising=True,
    )
    monkeypatch.setattr(TransportTraining, "_compute_loss", _compute_loss_stub, raising=True)
    monkeypatch.setattr(TransportTraining, "_compute_metrics", _compute_metrics_stub, raising=True)

    b, e, g = 2, 1, 4
    n_model = len(data_indices["data"].model.output.full)
    n_full = len(name_to_index)
    y_pred = torch.randn(b, 1, e, g, n_model, dtype=torch.float32)
    y = torch.randn(b, 1, e, g, len(data_indices["data"].data.output.full), dtype=torch.float32)
    metric_prediction = _make_gridded_batch(
        torch.randn(b, 1, e, g, n_model, dtype=torch.float32),
        variables=["A", "B"],
    )
    metric_target = _make_gridded_batch(
        torch.randn(b, 1, e, g, n_full, dtype=torch.float32),
        variables=list(name_to_index),
    )
    weights = {"data": torch.ones(b, 1, 1, 1, 1, dtype=torch.float32)}

    loss, metrics, _ = forecaster.compute_dataset_loss_metrics(
        y_pred=y_pred,
        y=y,
        dataset_name="data",
        validation_mode=True,
        metric_prediction=metric_prediction,
        metric_target=metric_target,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_OUTPUT,
        weights=weights,
    )

    assert isinstance(loss, torch.Tensor)
    assert isinstance(metrics["dummy"], torch.Tensor)
    # Loss kwargs keep the originally-passed layouts (DATA_OUTPUT for tendency targets)
    assert captured["loss_kwargs"]["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["loss_kwargs"]["target_layout"] == IndexSpace.DATA_OUTPUT
    # Metrics use DATA_FULL because state targets come from get_targets() in DATA_FULL space
    assert captured["metric_kwargs"]["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["metric_kwargs"]["target_layout"] == IndexSpace.DATA_FULL
    torch.testing.assert_close(captured["metric_target"].values, metric_target["data"].values)


def test_tendency_prediction_mode_prepare_target_rejects_predicted_sparse_obs() -> None:
    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode.module = SimpleNamespace(predicted_targets=lambda batch: (batch, batch))
    sparse_batch = build_batch(
        values={"obs": [torch.zeros(2, 1)]},
        coordinates={"obs": [torch.zeros(2, 2)]},
        metadata={"obs": {"boundaries": [(slice(0, 2),)]}},
        timedeltas={"obs": [torch.zeros(2)]},
        layouts={"obs": TensorLayout(grid=0, variables=1)},
        variables={"obs": ["a"]},
        statistics={"obs": {}},
    )

    with pytest.raises(NotImplementedError, match=r"Tendency prediction mode.*sparse"):
        mode.prepare_target(sparse_batch, sparse_batch)


def _grid_and_input_only_obs_batch() -> Batch:
    """A gridded dataset ``data`` and a sparse observation dataset ``obs``."""
    grid = _gridded_tendency_batch(torch.randn(1, 1, 1, 3, 1))
    obs = build_batch(
        values={"obs": [torch.zeros(2, 1)]},
        coordinates={"obs": [torch.zeros(2, 2)]},
        metadata={"obs": {"boundaries": [(slice(0, 2),)]}},
        timedeltas={"obs": [torch.zeros(2)]},
        layouts={"obs": TensorLayout(grid=0, variables=1)},
        variables={"obs": ["a"]},
        statistics={"obs": {}},
    )
    return Batch({**grid.sources, **obs.sources})


def test_transport_training_targets_cover_predicted_datasets_only() -> None:
    """A dataset the model only reads gets no target and needs no output-time window."""
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=_data_indices_single(), config=_CFG_EMPTY, task=task)
    forecaster.model = SimpleNamespace(model=SimpleNamespace(target_datasets=["data"]))
    # The grid holds its input and output steps; the observations hold their input window only.
    grid = _make_gridded_batch(torch.randn(1, 2, 1, 3, len(_NAME_TO_INDEX)))
    obs = build_batch(
        values={"obs": [torch.zeros(2, 1)]},
        coordinates={"obs": [torch.zeros(2, 2)]},
        metadata={"obs": {"boundaries": [(slice(0, 2),)]}},
        timedeltas={"obs": [torch.zeros(2)]},
        layouts={"obs": TensorLayout(grid=0, variables=1)},
        variables={"obs": ["a"]},
        statistics={"obs": {}},
    )

    target, target_forcings = forecaster.predicted_targets(Batch({**grid.sources, **obs.sources}))

    assert list(target.keys()) == ["data"]
    assert list(target_forcings.keys()) == ["data"]
    torch.testing.assert_close(target["data"].values, grid["data"].values[:, 1:])


def test_tendency_prediction_mode_reads_input_only_sparse_obs() -> None:
    """Observations the model only reads do not block gridded tendency targets."""
    batch = _grid_and_input_only_obs_batch()
    grid_only = Batch({"data": batch["data"]})

    class _TendencyModel:
        def reference_state(self, x: Batch, *_args: Any) -> Batch:
            return Batch({"data": x["data"]})

        def compute_tendency(self, _dataset_name: str, state: Source, *_args: Any) -> Source:
            return state.map_data(lambda data: data - 1.0)

        def check_reference_alignment(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode._tendency_statistics = {"data": [{"mean": 1.0}]}
    mode.module = SimpleNamespace(
        model=SimpleNamespace(
            model=_TendencyModel(),
            pre_processors={"data": object()},
            post_processors={"data": object()},
        ),
        predicted_targets=lambda _batch: (grid_only, grid_only),
        preprocess_inputs=lambda batch: batch,
        preprocess_targets=lambda batch: batch,
        get_data_output_target=lambda batch: batch,
        reduce_data_output_target_to_model_output=lambda batch: batch,
        _grid_shard_sizes=lambda _source: None,
        model_comm_group=None,
        n_step_output={"data": 1},
    )

    prepared = mode.prepare_target(batch, batch)

    assert list(prepared.model_target.keys()) == ["data"]
    assert list(prepared.metric_target.keys()) == ["data"]
    assert list(prepared.reference.keys()) == ["data"]
    torch.testing.assert_close(prepared.model_target["data"].values, batch["data"].values - 1.0)


def test_tendency_prediction_mode_only_the_network_target_is_imputed() -> None:
    """The tendency fed through the network comes from imputed states; loss, metric and re-masking targets keep NaNs."""
    raw_target = _gridded_tendency_batch(torch.tensor([1.0, float("nan"), 3.0]).reshape(1, 1, 1, 3, 1))
    imputed = raw_target.with_data({"data": torch.nan_to_num(raw_target["data"].values, nan=0.0)})

    class _TendencyModel:
        def reference_state(self, x: Batch, *_args: Any) -> Batch:
            return x

        def compute_tendency(self, _dataset_name: str, state: Source, *_args: Any) -> Source:
            return state.map_data(lambda data: data - 1.0)

        def check_reference_alignment(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode._tendency_statistics = {"data": [{"mean": 1.0}]}
    mode.module = SimpleNamespace(
        model=SimpleNamespace(
            model=_TendencyModel(),
            pre_processors={"data": object()},
            post_processors={"data": object()},
        ),
        predicted_targets=lambda _batch: (raw_target, raw_target),
        preprocess_inputs=lambda _batch: imputed,
        preprocess_targets=lambda batch: batch,
        get_data_output_target=lambda batch: batch,
        reduce_data_output_target_to_model_output=lambda batch: batch,
        _grid_shard_sizes=lambda _source: None,
        model_comm_group=None,
        n_step_output={"data": 1},
    )

    prepared = mode.prepare_target(raw_target, raw_target)

    torch.testing.assert_close(prepared.model_target["data"].values, imputed["data"].values - 1.0)
    expected_full = raw_target["data"].values - 1.0
    torch.testing.assert_close(prepared.loss_target["data"].values, expected_full, equal_nan=True)
    torch.testing.assert_close(prepared.model_target_missing["data"].values, expected_full, equal_nan=True)
    torch.testing.assert_close(prepared.metric_target["data"].values, raw_target["data"].values, equal_nan=True)


def _tendency_mode_with_spy_model() -> tuple[TendencyPredictionMode, list[dict[str, Any]], SimpleNamespace]:
    """TendencyPredictionMode wired to a tendency model that records its calls."""
    calls: list[dict[str, Any]] = []

    class _SpyTendencyModel:
        def add_tendency_to_state(
            self,
            dataset_name: str,
            reference: Source,
            tendency: Source,
            tendency_statistics: list[dict[str, Any]],
            post_processors: object,
            pre_processors: object | None = None,
        ) -> Source:
            calls.append(
                {
                    "dataset_name": dataset_name,
                    "reference": reference,
                    "statistics": tendency_statistics,
                    "post_processors": post_processors,
                    "pre_processors": pre_processors,
                },
            )
            return tendency.map_data(lambda data: data + 100.0)

    processors = SimpleNamespace(pre={"data": object()}, post={"data": object()})
    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode.module = SimpleNamespace(
        model=SimpleNamespace(
            model=_SpyTendencyModel(),
            pre_processors=processors.pre,
            post_processors=processors.post,
        ),
    )
    mode._tendency_statistics = {"data": [{"mean": 1.0}, {"mean": 2.0}]}
    return mode, calls, processors


def _gridded_tendency_batch(data: torch.Tensor) -> Batch:
    return build_batch(
        values={"data": data},
        coordinates={"data": torch.zeros(data.shape[3], 2)},
        metadata={"static_coords": frozenset({"data"})},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": [f"v{i}" for i in range(data.shape[-1])]},
        statistics={"data": {}},
    )


def test_tendency_prediction_mode_reconstruct_prediction_uses_step_statistics() -> None:
    """Predicted tendencies become normalised states with the per-step statistics."""
    mode, calls, processors = _tendency_mode_with_spy_model()
    reference = _gridded_tendency_batch(torch.zeros(1, 1, 1, 2, 3))
    prediction = _gridded_tendency_batch(torch.ones(1, 2, 1, 2, 3))
    prepared = PreparedPredictionTarget(
        model_target=prediction,
        loss_target=prediction,
        loss_target_layout=IndexSpace.DATA_OUTPUT,
        metric_target=prediction,
        model_target_missing=prediction,
        reference=reference,
    )

    state = mode.reconstruct_prediction(prediction, prepared)

    torch.testing.assert_close(state["data"].values, prediction["data"].values + 100.0)
    assert state["data"].variables == prediction["data"].variables
    (call,) = calls
    assert call["dataset_name"] == "data"
    assert call["reference"] is reference["data"]
    assert call["statistics"] == [{"mean": 1.0}, {"mean": 2.0}]
    assert call["post_processors"] is processors.post["data"]
    assert call["pre_processors"] is processors.pre["data"]


def test_tendency_prediction_mode_requires_tendency_model() -> None:
    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode.module = SimpleNamespace(model=SimpleNamespace(model=object()), statistics_tendencies={})

    with pytest.raises(TypeError, match="needs a tendency transport model"):
        mode._resolve_tendency_statistics()


def _downscaler_tend_model(hres_forcing: list[str]) -> AnemoiTransportTendModelEncProcDec:
    """A tendency model predicting ``hres`` as tendencies against ``lres``."""
    model = AnemoiTransportTendModelEncProcDec.__new__(AnemoiTransportTendModelEncProcDec)
    torch.nn.Module.__init__(model)
    model.tendency_reference = {"hres": "lres"}
    model.data_indices = {
        "lres": _make_minimal_index_collection({"2t": 0}, forcing=["2t"]),
        "hres": _make_minimal_index_collection(
            {name: index for index, name in enumerate([*hres_forcing, "2t"])},
            forcing=hres_forcing,
            diagnostic=["2t"],
        ),
    }
    return model


def test_tendency_prediction_mode_reference_from_another_dataset_needs_tendency_statistics_file() -> None:
    """Without the file the reader's own tendency statistics (changes over time) would be used silently."""
    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    reader_statistics = {"6h": {"mean": [0.0]}, "lead_times": ["6h"]}
    mode.module = SimpleNamespace(
        model=SimpleNamespace(model=_downscaler_tend_model(hres_forcing=["lsm"])),
        statistics_tendencies={"lres": reader_statistics, "hres": reader_statistics},
    )

    with pytest.raises(ValueError, match=r"\['hres'\] take their tendency reference.*tendency_statistics_file"):
        mode._resolve_tendency_statistics()


def test_transport_training_rejects_a_reference_from_another_dataset_without_inputs() -> None:
    """A limitation of anemoi-inference, checked by the training module, so also without config validation."""
    model = _downscaler_tend_model(hres_forcing=[])
    module = TransportTraining.__new__(TransportTraining)
    module.__dict__.update(model=SimpleNamespace(model=model), data_indices=model.data_indices)

    with pytest.raises(NotImplementedError, match=r"\['hres'\] .*no input variables.*anemoi-inference"):
        module._check_inference_support()


def test_flow_matching_training_compute_dataset_loss_metrics_uses_data_full_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining flow matching must score validation metrics in DATA_FULL space."""
    name_to_index = {"A": 0, "B": 1, "obs_A": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, target=["obs_A"])}

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY)

    captured: dict[str, Any] = {}

    def _prepare_tensors_stub(
        self: TransportTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        validation_mode: bool = False,
        dataset_name: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, slice]:
        del self, validation_mode, dataset_name
        return y_pred, y, slice(0, 1)

    def _compute_loss_stub(
        self: TransportTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del self, y_pred, y
        captured["loss_kwargs"] = kwargs
        return torch.tensor(0.0)

    def _compute_metrics_stub(
        self: TransportTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del self, y_pred
        captured["metric_target"] = y
        captured["metric_kwargs"] = kwargs
        return {"dummy": torch.tensor(1.0)}

    monkeypatch.setattr(
        TransportTraining,
        "_prepare_tensors_for_loss",
        _prepare_tensors_stub,
        raising=True,
    )
    monkeypatch.setattr(TransportTraining, "_compute_loss", _compute_loss_stub, raising=True)
    monkeypatch.setattr(TransportTraining, "_compute_metrics", _compute_metrics_stub, raising=True)

    b, e, g = 2, 1, 4
    n_model = len(data_indices["data"].model.output.full)
    n_full = len(name_to_index)
    y_pred = torch.randn(b, 1, e, g, n_model, dtype=torch.float32)
    y = torch.randn(b, 1, e, g, n_model, dtype=torch.float32)
    metric_prediction = _make_gridded_batch(
        torch.randn(b, 1, e, g, n_model, dtype=torch.float32),
        variables=["A", "B"],
    )
    metric_target = _make_gridded_batch(
        torch.randn(b, 1, e, g, n_full, dtype=torch.float32),
        variables=list(name_to_index),
    )

    loss, metrics, _ = forecaster.compute_dataset_loss_metrics(
        y_pred=y_pred,
        y=y,
        dataset_name="data",
        validation_mode=True,
        metric_prediction=metric_prediction,
        metric_target=metric_target,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.MODEL_OUTPUT,
    )

    assert isinstance(loss, torch.Tensor)
    assert isinstance(metrics["dummy"], torch.Tensor)
    assert captured["loss_kwargs"]["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["loss_kwargs"]["target_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["metric_kwargs"]["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["metric_kwargs"]["target_layout"] == IndexSpace.DATA_FULL
    torch.testing.assert_close(captured["metric_target"].values, metric_target["data"].values)


def test_ensemble_compute_dataset_loss_metrics_forwards_data_full_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EnsembleTraining.compute_dataset_loss_metrics must forward target_layout=DATA_FULL."""
    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)

    forecaster.ens_comm_subgroup_size = 2
    forecaster.ens_comm_subgroup = None
    forecaster.grid_shard_slice = {"data": None}
    forecaster.grid_dim = -2
    forecaster.grid_shard_sizes = {"data": None}

    captured: dict[str, Any] = {}

    def gather(input_: torch.Tensor, *, dim: int, sizes: list[int], mgroup: object) -> torch.Tensor:
        assert sizes == [2, 2]
        assert mgroup is None
        captured["gather_dim"] = dim
        return torch.cat([input_, input_], dim=dim)

    monkeypatch.setattr("anemoi.training.train.methods.ensemble.gather_tensor", gather)

    def _prepare_tensors_stub(
        self: EnsembleTraining,
        y_pred: Source,
        y: Source,
        validation_mode: bool = False,
        dataset_name: str | None = None,
    ) -> tuple[Source, Source, slice]:
        del self, validation_mode, dataset_name
        return y_pred, y, slice(0, 1)

    def _compute_loss_stub(
        self: EnsembleTraining,
        y_pred: Source,
        y: Source,
        **kwargs: Any,
    ) -> torch.Tensor:
        del self, y_pred
        captured["loss_target_shape"] = y.values.shape
        captured["loss_kwargs"] = kwargs
        return torch.tensor(0.0)

    def _compute_metrics_stub(
        self: EnsembleTraining,
        y_pred: Source,
        y: Source,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del self, y_pred
        captured["metric_target_shape"] = y.values.shape
        captured["metric_kwargs"] = kwargs
        return {"dummy": torch.tensor(1.0)}

    monkeypatch.setattr(EnsembleTraining, "_prepare_tensors_for_loss", _prepare_tensors_stub, raising=True)
    monkeypatch.setattr(EnsembleTraining, "_compute_loss", _compute_loss_stub, raising=True)
    monkeypatch.setattr(EnsembleTraining, "_compute_metrics", _compute_metrics_stub, raising=True)

    y_pred = _gridded_view(torch.randn(2, 1, 2, 4, 3), ["a", "b", "c"], {})
    y = _gridded_view(torch.randn(2, 1, 1, 4, 3), ["a", "b", "c"], {})
    loss, metrics, y_pred_ens = forecaster.compute_dataset_loss_metrics(
        y_pred=y_pred,
        y=y,
        dataset_name="data",
        rollout_step=3,
        validation_mode=True,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_FULL,
    )

    assert captured["gather_dim"] == 2
    assert y_pred_ens.layout == y_pred.layout
    assert isinstance(loss, torch.Tensor)
    assert isinstance(metrics["dummy"], torch.Tensor)
    assert y_pred_ens.values.shape == (2, 1, 4, 4, 3)
    assert captured["loss_target_shape"] == y.values.shape
    assert captured["metric_target_shape"] == y.values.shape
    assert captured["loss_kwargs"]["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["loss_kwargs"]["target_layout"] == IndexSpace.DATA_FULL
    assert captured["metric_kwargs"]["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["metric_kwargs"]["target_layout"] == IndexSpace.DATA_FULL
    assert captured["metric_kwargs"]["rollout_step"] == 3


# ── per-step metric key suffixes ──────────────────────────────────────────────


def test_single_compute_metrics_produces_per_step_key_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SingleTraining._compute_metrics passes rollout_step as 'step' to calculate_val_metrics.

    Produces distinct metric key suffixes (/1, /2, ...) for each rollout step.
    """
    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    module = _make_single_training(task, data_indices)

    # Capture the 'step' kwarg that reaches calculate_val_metrics
    captured_steps: list[int | None] = []

    def _stub_calculate_val_metrics(
        _self: SingleTraining,
        _y_pred: torch.Tensor,
        _y: torch.Tensor,
        step: int | None = None,
        **_kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        captured_steps.append(step)
        suffix = "" if step is None else f"/{step + 1}"
        return {f"rmse_metric/data/z500{suffix}": torch.tensor(1.0)}

    monkeypatch.setattr(
        SingleTraining,
        "calculate_val_metrics",
        _stub_calculate_val_metrics,
        raising=True,
    )

    b, g, v = 2, 4, len(_NAME_TO_INDEX)
    y_pred = y = torch.zeros(b, g, v)

    metrics_step0 = module._compute_metrics(y_pred, y, dataset_name="data", rollout_step=0)
    metrics_step1 = module._compute_metrics(y_pred, y, dataset_name="data", rollout_step=1)

    assert captured_steps == [0, 1]
    assert "rmse_metric/data/z500/1" in metrics_step0
    assert "rmse_metric/data/z500/2" in metrics_step1
    # Keys must be distinct across steps
    assert set(metrics_step0.keys()).isdisjoint(set(metrics_step1.keys()))


@pytest.mark.parametrize(
    "loss",
    [
        pytest.param(RMSELoss(), id="rmse"),
        pytest.param(CombinedLoss(MSELoss(), RMSELoss()), id="combined_with_rmse"),
    ],
)
def test_edm_transport_rejects_a_loss_that_leaves_the_weights_unused(loss: RMSELoss | CombinedLoss) -> None:
    """A loss that drops the EDM noise weights would train another objective, so EDM refuses it at set-up."""
    objective = EDMDiffusionTransportObjective(MagicMock(spec=TransportTraining))

    with pytest.raises(ValueError, match="leaves the weights unused"):
        objective.check_losses({"data": loss})


def test_edm_transport_accepts_pointwise_losses() -> None:
    objective = EDMDiffusionTransportObjective(MagicMock(spec=TransportTraining))

    objective.check_losses({"data": MSELoss(), "obs": CombinedLoss(MSELoss(), MAELoss())})


@pytest.mark.parametrize(
    ("model_cls", "mode_cls"),
    [
        pytest.param(AnemoiTransportModelEncProcDec, StatePredictionMode, id="state_model"),
        pytest.param(AnemoiTransportTendModelEncProcDec, TendencyPredictionMode, id="tendency_model"),
    ],
)
def test_transport_training_takes_the_prediction_mode_from_the_model_class(
    model_cls: type[AnemoiTransportModelEncProcDec],
    mode_cls: type[StatePredictionMode | TendencyPredictionMode],
) -> None:
    module = TransportTraining.__new__(TransportTraining)
    module.model = SimpleNamespace(model=model_cls.__new__(model_cls))

    assert module._get_prediction_mode_cls() is mode_cls


def test_transport_training_rejects_a_model_with_an_unknown_prediction_mode() -> None:
    module = TransportTraining.__new__(TransportTraining)
    module.model = SimpleNamespace(model=SimpleNamespace(prediction_mode="residual"))

    with pytest.raises(ValueError, match="declares the prediction mode 'residual'"):
        module._get_prediction_mode_cls()


@pytest.mark.parametrize(
    ("model_objective", "objective_cls"),
    [
        pytest.param(EDMDiffusionModelObjective(), EDMDiffusionTransportObjective, id="edm_diffusion"),
        pytest.param(FlowMatchingModelObjective(), FlowMatchingTransportObjective, id="flow_matching"),
    ],
)
def test_transport_training_takes_the_objective_from_the_model(
    model_objective: EDMDiffusionModelObjective | FlowMatchingModelObjective,
    objective_cls: type[EDMDiffusionTransportObjective | FlowMatchingTransportObjective],
) -> None:
    module = TransportTraining.__new__(TransportTraining)
    module.model = SimpleNamespace(model=SimpleNamespace(transport_model_objective=model_objective))

    assert module._get_transport_objective_cls() is objective_cls
