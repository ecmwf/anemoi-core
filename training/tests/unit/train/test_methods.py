# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import MagicMock

import einops
import pytest
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.preprocessing import Processors
from anemoi.models.transport import EdmSettings
from anemoi.models.transport import StochasticInterpolantSettings
from anemoi.models.transport import TransportSourceBuilder
from anemoi.models.transport import TransportSourceSettings
from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import MSELoss
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.multiscale import MultiscaleLossWrapper
from anemoi.training.losses.scalers import NaNMaskScaler
from anemoi.training.tasks import Autoencoder
from anemoi.training.tasks import DAForecaster
from anemoi.training.tasks import Forecaster
from anemoi.training.tasks import TemporalDownscaler
from anemoi.training.train.methods import da_mixin as da_mixin_module
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.train.methods.corrector import InstrumentCorrectors
from anemoi.training.train.methods.da_ensemble import DAEnsembleTraining
from anemoi.training.train.methods.da_single import DASingleTraining
from anemoi.training.train.methods.edm_diffusion import EDMDiffusionTransportObjective
from anemoi.training.train.methods.ensemble import EnsembleTraining
from anemoi.training.train.methods.single import SingleTraining
from anemoi.training.train.methods.stochastic_interpolant import StochasticInterpolantTransportObjective
from anemoi.training.train.methods.transport import StatePredictionMode
from anemoi.training.train.methods.transport import TendencyPredictionMode
from anemoi.training.train.methods.transport import TransportTraining
from anemoi.training.train.methods.transport_base import PreparedPredictionTarget
from anemoi.training.train.methods.transport_base import PreparedTransportObjective
from anemoi.training.train.methods.transport_base import TransportObjective
from anemoi.training.utils.index_space import IndexSpace
from anemoi.training.utils.masks import NoOutputMask

if TYPE_CHECKING:
    from anemoi.training.train.step_output import TrainingStepOutput


class DummyLoss(torch.nn.Module):
    def forward(self, y_pred: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        return torch.mean((y_pred - y) ** 2)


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


class DummyModel:
    """Lightweight stub for AnemoiModelInterface that echoes tensor shapes."""

    def __init__(self, num_output_variables: int | None = None, output_times: int = 1) -> None:
        self.called_with: dict[str, Any] | None = None
        self.pre_processors = Processors([])
        self.post_processors = Processors([], inverse=True)
        self.output_times = output_times
        self.num_output_variables = num_output_variables
        self.metrics: dict = {}
        self.transport_source = TransportSourceBuilder()

    def _forward_tensor(
        self,
        x: torch.Tensor,
        model_comm_group: Any | None = None,
        grid_shard_slice: Any | None = None,
        grid_shard_sizes: Any | None = None,
    ) -> torch.Tensor:
        x_input = einops.rearrange(x, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)")
        self.called_with = {
            "x_shape": tuple(x_input.shape),
            "model_comm_group": model_comm_group,
            "grid_shard_slice": grid_shard_slice,
            "grid_shard_sizes": grid_shard_sizes,
        }
        bs, _, e, g, v = x.shape
        output_vars = self.num_output_variables or v
        y_shape = (bs, self.output_times, e, g, output_vars)
        return torch.randn(y_shape, dtype=x.dtype, device=x.device)

    def __call__(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        model_comm_group: Any | None = None,
        grid_shard_slice: Any | None = None,
        grid_shard_sizes: Any | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        del kwargs
        if isinstance(x, dict):
            return {
                name: self._forward_tensor(
                    t,
                    model_comm_group=model_comm_group,
                    grid_shard_slice=grid_shard_slice,
                    grid_shard_sizes=grid_shard_sizes,
                )
                for name, t in x.items()
            }
        return self._forward_tensor(
            x,
            model_comm_group=model_comm_group,
            grid_shard_slice=grid_shard_slice,
            grid_shard_sizes=grid_shard_sizes,
        )


class DummyTransportModel(DummyModel):
    """Stub for a transport model wrapping DummyModel."""

    def __init__(self, num_output_variables: int | None = None) -> None:
        super().__init__(num_output_variables=num_output_variables, output_times=1)
        self.edm = EdmSettings(sigma_max=4.0, sigma_min=1.0, sigma_data=0.5)
        self.training_condition = {
            "distribution": "karras",
            "sigma_max": self.edm.sigma_max,
            "sigma_min": self.edm.sigma_min,
            "rho": self.edm.rho,
        }
        self.stochastic_interpolant = StochasticInterpolantSettings(noise_scale=0.0)

    def __call__(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        conditioned_target: torch.Tensor | dict[str, torch.Tensor] | None = None,
        condition: torch.Tensor | dict[str, torch.Tensor] | None = None,
        model_comm_group: Any | None = None,
        grid_shard_slice: Any | None = None,
        grid_shard_sizes: Any | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        pred = super().__call__(
            x,
            model_comm_group=model_comm_group,
            grid_shard_slice=grid_shard_slice,
            grid_shard_sizes=grid_shard_sizes,
            **kwargs,
        )
        if conditioned_target is None or condition is None:
            return pred

        if isinstance(pred, dict):
            out: dict[str, torch.Tensor] = {}
            for dataset_name, pred_tensor in pred.items():
                condition_tensor = condition[dataset_name]
                conditioned_target_tensor = conditioned_target[dataset_name]
                assert condition_tensor.shape[0] == pred_tensor.shape[0]
                if not all(condition_tensor.shape[i] == 1 for i in range(1, condition_tensor.ndim)):
                    return pred
                if conditioned_target_tensor.ndim == 4:
                    conditioned_target_tensor = conditioned_target_tensor.unsqueeze(1)
                out[dataset_name] = conditioned_target_tensor + 0.1 * pred_tensor
            return out
        return pred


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
        assert isinstance(pred, dict)
        assert dataset_name in pred
        assert isinstance(pred[dataset_name], torch.Tensor)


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
    obj.n_step_input = n_step_input
    obj.n_step_output = n_step_output
    obj.grid_dim = -2
    obj.model_comm_group = None
    obj.model_comm_group_size = 1
    obj.grid_shard_sizes = {"data": None}
    obj.grid_shard_slice = {"data": None}
    obj.output_mask = {name: NoOutputMask() for name in data_indices}
    if task is not None:
        obj.task = task


def test_initialise_updating_scalers_uses_runtime_storage() -> None:
    updating_scaler = NaNMaskScaler()
    updating_spec = updating_scaler.get_scaling()
    fixed_spec = (0, torch.ones(1))
    loss = MSELoss()
    metric = MSELoss()

    for loss_or_metric in (loss, metric):
        loss_or_metric.add_scaler(*updating_spec, name="nan_mask_weights")
        loss_or_metric.add_scaler(*fixed_spec, name="fixed")
        assert "nan_mask_weights" in dict(loss_or_metric.scaler.named_buffers())

    BaseTrainingModule._initialise_updating_scalers(
        scalers={"nan_mask_weights": updating_spec, "fixed": fixed_spec},
        updating_scalers={"nan_mask_weights": updating_scaler},
        loss_obj=loss,
        metrics_dict={"metric": metric},
    )

    for loss_or_metric in (loss, metric):
        assert "nan_mask_weights" not in dict(loss_or_metric.scaler.named_buffers())
        assert "fixed" in dict(loss_or_metric.scaler.named_buffers())
        torch.testing.assert_close(
            loss_or_metric.scaler.get_scaler_tensor("nan_mask_weights"),
            updating_spec[1],
        )


def test_after_batch_transfer_replaces_source_grid_shard_metadata() -> None:
    source_grid_shard_sizes = [4, 4]
    target_grid_shard_sizes = [2, 2]

    class RegriddingSpatialProcessor(torch.nn.Module):
        def forward(
            self,
            x: torch.Tensor,
            model_comm_group: object | None = None,
            grid_shard_sizes: list[int] | None = None,
        ) -> tuple[torch.Tensor, list[int]]:
            assert model_comm_group is comm_group
            assert grid_shard_sizes == source_grid_shard_sizes
            return x[..., :2, :], target_grid_shard_sizes

    class ModelWithSpatialPreprocessor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spatial_pre_processors = torch.nn.ModuleDict({"data": RegriddingSpatialProcessor()})
            self.pre_processors = torch.nn.ModuleDict({"data": Processors([])})

    comm_group = object()
    module = SingleTraining.__new__(SingleTraining)
    pl.LightningModule.__init__(module)
    module.model = ModelWithSpatialPreprocessor()
    module.model_comm_group = comm_group
    module.model_comm_group_rank = 1
    module.grid_shard_sizes = {"data": source_grid_shard_sizes}
    module.grid_shard_slice = {"data": slice(4, 8)}
    module._setup_batch_sharding = lambda batch: batch
    module._prepare_loss_scalers = lambda: None

    result = module.on_after_batch_transfer({"data": torch.zeros(1, 1, 1, 4, 1)}, 0)

    assert result["data"].shape[-2] == 2
    assert module.grid_shard_sizes == {"data": target_grid_shard_sizes}
    assert module.grid_shard_slice == {"data": slice(2, 4)}


def _allgather_module(reader_group_size: int = 2) -> SingleTraining:
    module = SingleTraining.__new__(SingleTraining)
    module.grid_dim = -2
    module.reader_group_size = reader_group_size
    module.reader_group_rank = 1
    module.reader_group_id = 0
    module.reader_groups = ["reader_group"]
    return module


def test_allgather_batch_returns_input_when_not_sharded() -> None:
    module = _allgather_module()
    batch = torch.zeros(1, 1, 1, 8, 1)

    assert module.allgather_batch(batch, None) is batch


def test_allgather_batch_returns_input_for_single_reader() -> None:
    module = _allgather_module(reader_group_size=1)
    batch = torch.zeros(1, 1, 1, 8, 1)

    assert module.allgather_batch(batch, [4, 4]) is batch


def test_allgather_batch_gathers_with_supplied_shard_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shard sizes come from the caller, so post-projection grids gather correctly."""
    gathered = torch.zeros(1, 1, 1, 4, 1)
    calls = []

    def fake_gather_tensor(tensor: torch.Tensor, dim: int, shard_sizes: list[int], group: object) -> torch.Tensor:
        calls.append((tensor, dim, shard_sizes, group))
        return gathered

    monkeypatch.setattr("anemoi.training.train.methods.base.gather_tensor", fake_gather_tensor)

    module = _allgather_module()
    batch = torch.zeros(1, 1, 1, 2, 1)

    assert module.allgather_batch(batch, [2, 2]) is gathered
    assert calls == [(batch, -2, [2, 2], "reader_group")]


def test_allgather_batch_rejects_mismatched_shard_size() -> None:
    module = _allgather_module()
    # Source-grid shard sizes against a post-projection shard: previously gathered silently.
    batch = torch.zeros(1, 1, 1, 2, 1)

    with pytest.raises(ValueError, match="grid shard of size 4"):
        module.allgather_batch(batch, [4, 4])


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
        readers = {name: SimpleNamespace(grid_size=size) for name, size in reader_grid_sizes.items()}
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
    {"training": {"transport": {"prediction_mode": "state", "objective": "stochastic_interpolant"}}},
)
_CFG_DIFFUSION = DictConfig(
    {
        "training": {"transport": {"prediction_mode": "state", "objective": "edm_diffusion"}},
        "model": {"model": {"transport": {"rho": 7.0}}},
    },
)


# ── BaseTrainingModule: _compute_loss ──────────────────────────────────────────


def test_base_compute_loss_forwards_standard_loss_kwargs() -> None:
    """_compute_loss passes grid_shard_slice and model_comm_group to the loss function."""
    module = MagicMock(spec=BaseTrainingModule)
    module.loss_gradient_scaler = None
    loss = CaptureLoss()
    group = object()
    shard_sizes = [1, 1]

    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = torch.randn(1, 1, 1, 2, 3)
    y = torch.randn(1, 1, 2, 3)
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
    assert loss.calls[0]["pred"] is y_pred
    assert loss.calls[0]["target"] is y
    assert loss.calls[0]["kwargs"] == {
        "grid_shard_slice": grid_shard_slice,
        "group": group,
    }


def test_base_compute_loss_forwards_sharding_metadata_when_requested() -> None:
    """_compute_loss adds grid_dim and grid_shard_sizes when loss.needs_shard_layout_info."""
    module = MagicMock(spec=BaseTrainingModule)
    module.loss_gradient_scaler = None
    loss = ShardingAwareCaptureLoss()
    group = object()
    shard_sizes = [1, 1]

    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = torch.randn(1, 1, 1, 2, 3)
    y = torch.randn(1, 1, 2, 3)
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
    module.loss_gradient_scaler = None
    loss = ShardingAwareCaptureLoss()
    group = object()
    shard_sizes = [1, 1]

    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = torch.randn(1, 1, 1, 2, 3)
    y = torch.randn(1, 1, 2, 3)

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


def test_base_compute_loss_forwards_shard_layout_to_combined_multiscale_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_compute_loss correctly routes shard layout to a CombinedLoss wrapping MultiscaleLossWrapper."""
    module = MagicMock(spec=BaseTrainingModule)
    module.loss_gradient_scaler = None
    group = FakeGroup(size=2)
    grid_shard_sizes = [1, 1]
    channel_shard_sizes_pred = [1, 1]
    channel_shard_sizes_y = [1, 1]
    pred = torch.randn(1, 1, 1, 2, 1)
    target = torch.randn(1, 1, 2, 1)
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

    module.loss = {"data": combined_loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": grid_shard_sizes}

    result = BaseTrainingModule._compute_loss(
        module,
        y_pred=pred,
        y=target,
        grid_shard_slice=grid_shard_slice,
        dataset_name="data",
    )

    assert result.shape == ()
    prepare_for_smoothing.assert_called_once()
    called_pred, called_target, called_group, called_sizes = prepare_for_smoothing.call_args.args
    torch.testing.assert_close(called_pred, pred)
    torch.testing.assert_close(called_target, target)
    assert called_group is group
    assert called_sizes == grid_shard_sizes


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
        {"data": torch.zeros((2, 1, 1, 1, 1))},
        batch_idx=0,
    )

    assert [call.args[0] for call in module.log.call_args_list] == [
        "val_mse_loss",
        "val_data_mse_loss",
    ]


# ── EDMDiffusionTransportObjective: compute_loss ─────────────────────────────────


def test_edm_transport_compute_loss_forwards_standard_loss_kwargs() -> None:
    """EDMDiffusionTransportObjective.compute_loss passes noise weights to the loss function."""
    module = MagicMock(spec=TransportTraining)
    loss = CaptureLoss()
    group = object()
    shard_sizes = [1, 1]
    weights = {"data": torch.tensor([0.25])}

    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = torch.randn(1, 1, 1, 2, 3)
    y = torch.randn(1, 1, 2, 3)
    grid_shard_slice = slice(0, 2)

    result = EDMDiffusionTransportObjective(module).compute_loss(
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


def test_edm_transport_compute_loss_forwards_sharding_metadata_when_requested() -> None:
    """EDMDiffusionTransportObjective.compute_loss adds shard layout when loss.needs_shard_layout_info."""
    module = MagicMock(spec=TransportTraining)
    loss = ShardingAwareCaptureLoss()
    group = object()
    shard_sizes = [1, 1]
    weights = {"data": torch.tensor([0.25])}

    module.loss = {"data": loss}
    module.model_comm_group = group
    module.model_comm_group_size = 2
    module.grid_dim = -2
    module.grid_shard_sizes = {"data": shard_sizes}

    y_pred = torch.randn(1, 1, 1, 2, 3)
    y = torch.randn(1, 1, 2, 3)
    grid_shard_slice = slice(0, 2)

    EDMDiffusionTransportObjective(module).compute_loss(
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


# ── StochasticInterpolantTransportObjective: prepare ─────────────────────────


def _transport_objective_with_source(
    kind: str,
    scale: float = 1.0,
    noise_scale: float = 0.0,
) -> TransportObjective:
    module = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(
                transport_source=TransportSourceBuilder(
                    TransportSourceSettings(kind=kind, scale=scale, noise_scale=noise_scale),
                ),
            ),
        ),
    )
    return TransportObjective(module)


def _prepared_target_with_reference_source() -> PreparedPredictionTarget:
    clean = {"data": torch.full((1, 1, 1, 2, 1), 3.0)}
    reference = {"data": torch.full_like(clean["data"], 2.0)}
    return PreparedPredictionTarget(
        model_target=clean,
        loss_target=clean,
        loss_target_layout=IndexSpace.MODEL_OUTPUT,
        metric_target=clean,
        aux={"transport_reference_source": reference},
    )


def test_transport_source_default_is_gaussian(monkeypatch: pytest.MonkeyPatch) -> None:
    objective = _transport_objective_with_source("default")
    prepared = _prepared_target_with_reference_source()

    monkeypatch.setattr(
        torch,
        "randn",
        lambda shape, device=None, dtype=None: torch.full(shape, 7.0, device=device, dtype=dtype),
    )

    source = objective.build_transport_source(prepared)

    torch.testing.assert_close(source["data"], torch.full_like(prepared.model_target["data"], 7.0))


def test_transport_source_rejects_missing_reference_state_source() -> None:
    objective = _transport_objective_with_source("reference_state")
    clean = {"data": torch.zeros(1, 1, 1, 2, 1)}
    prepared = PreparedPredictionTarget(
        model_target=clean,
        loss_target=clean,
        loss_target_layout=IndexSpace.MODEL_OUTPUT,
        metric_target=clean,
        aux={},
    )

    with pytest.raises(ValueError, match="requires a reference source"):
        objective.build_transport_source(prepared, default_kind="gaussian")


def test_stochastic_interpolant_prepare_builds_bridge_and_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stochastic interpolants train drift in MODEL_OUTPUT space."""
    module = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(
                stochastic_interpolant=StochasticInterpolantSettings(
                    alpha_schedule="linear",
                    beta_schedule="quadratic",
                    sigma_schedule="quadratic_bridge",
                    noise_scale=1.0,
                ),
                training_condition={"distribution": "uniform_time"},
                transport_source=TransportSourceBuilder(
                    TransportSourceSettings(kind="reference_state", noise_scale=0.25),
                ),
            ),
        ),
    )

    anchor = {"data": torch.full((1, 1, 1, 2, 1), 3.0)}
    clean = {"data": torch.full((1, 1, 1, 2, 1), 5.0)}
    prepared = PreparedPredictionTarget(
        model_target=clean,
        loss_target=clean,
        loss_target_layout=IndexSpace.MODEL_OUTPUT,
        metric_target=clean,
        aux={
            "transport_reference_source": anchor,
        },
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

    objective = StochasticInterpolantTransportObjective(module).prepare(prepared)

    time_level = torch.full((1, 1, 1, 1, 1), 0.25)
    expected_anchor = anchor["data"] + 0.25
    expected_interpolant = 0.75 * expected_anchor + 0.25**2 * clean["data"] + 0.25 * 0.75
    expected_drift = -expected_anchor + 0.5 * clean["data"] + 0.5

    torch.testing.assert_close(objective.condition["data"], time_level)
    torch.testing.assert_close(objective.conditioned_target["data"], expected_interpolant)
    torch.testing.assert_close(objective.loss_target["data"], expected_drift)
    torch.testing.assert_close(objective.aux["source"]["data"], expected_anchor)
    assert objective.loss_target_layout == IndexSpace.MODEL_OUTPUT
    assert objective.pred_layout == IndexSpace.MODEL_OUTPUT
    assert objective.weights is None

    reconstructed = StochasticInterpolantTransportObjective(module).reconstruct_endpoint(
        objective.loss_target,
        objective,
    )
    torch.testing.assert_close(reconstructed["data"], clean["data"])


# ── BaseTrainingModule: calculate_val_metrics ──────────────────────────────────


def test_calculate_val_metrics_forwards_standard_metric_kwargs() -> None:
    """calculate_val_metrics passes scaler_indices, grid_shard_slice, group to each metric."""
    module = MagicMock(spec=BaseTrainingModule)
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
    """calculate_val_metrics adds shard layout when metric.needs_shard_layout_info."""
    module = MagicMock(spec=BaseTrainingModule)
    metric = ShardingAwareCaptureLoss()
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
    pointwise = CaptureLoss()
    across_time = AcrossTimeCaptureLoss()

    module.model = MagicMock()
    module.model.post_processors = {"data": MagicMock(side_effect=lambda x, **_: x)}
    module.metrics = {"data": {"pointwise": pointwise, "across_time": CombinedLoss(losses=[across_time])}}
    module.val_metric_ranges = {"data": {"z_500": [1]}}
    module.model_comm_group = None

    metrics = BaseTrainingModule.calculate_val_metrics(
        module,
        y_pred=torch.randn(1, 1, 1, 2, 3),
        y=torch.randn(1, 1, 2, 3),
        dataset_name="data",
        skip_metrics_across_time=skip_metrics_across_time,
    )

    assert "pointwise_metric/data/z_500" in metrics
    assert ("across_time_metric/data/z_500" in metrics) is not skip_metrics_across_time
    assert len(across_time.calls) == (0 if skip_metrics_across_time else 1)


def test_calculate_val_metrics_passes_none_shard_sizes_when_gathered() -> None:
    """Gathered tensors (grid_shard_slice=None) must report grid_shard_sizes=None to the metric.

    Even though self.grid_shard_sizes still holds per-shard sizes, a gathered (full-grid) tensor
    must be reported as unsharded.

    Regression: with a non-sharding loss in a CombinedLoss, the validation tensors are gathered and
    grid_shard_slice is None, but self.grid_shard_sizes stays non-None. A MultiscaleLossWrapper metric
    keys is_model_sharded off grid_shard_sizes, so a stale value makes it re-shard the full tensor and
    then scale a sharded tensor with a full-grid scaler -> expand_as size mismatch.
    """
    module = MagicMock(spec=BaseTrainingModule)
    metric = ShardingAwareCaptureLoss()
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
    module.model = DummyModel(
        num_output_variables=len(next(iter(data_indices.values())).model.output),
        output_times=task.num_output_timesteps,
    )
    module.is_first_step = False
    module.updating_scalars = {}
    module.target_dataset_names = module.dataset_names
    module.loss = {"data": DummyLoss()}
    module.loss_supports_sharding = False
    module.metrics_support_sharding = True
    return module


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
    batch = {"data": torch.randn(b, 2, e, g, v)}
    output = module._step(batch, validation_mode=False)

    _assert_step_return_format(output, expected_len=1)
    assert output.predictions[0]["data"].shape == (b, 1, e, g, v)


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
    batch = {"data": torch.randn(b, 1, e, g, v)}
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
    batch = {"data": torch.randn(b, 4, e, g, v)}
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
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (next(per_step_losses), {}, dummy_y),
    )

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = {"data": torch.randn(b, 2, e, g, v)}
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
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    def scripted_loss_metrics(
        y_pred: torch.Tensor,
        *_args: Any,
        rollout_step: int,
        validation_mode: bool = False,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        value = next(losses)
        metrics = {f"metric/{rollout_step + 1}": value} if validation_mode else {}
        return value, metrics, y_pred

    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(module, "compute_dataset_loss_metrics", scripted_loss_metrics)
    monkeypatch.setattr(module_cls, "logger_enabled", False)
    monkeypatch.setattr(module, "log", MagicMock())
    return module


def _rollout_batch() -> dict[str, torch.Tensor]:
    return {"data": torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))}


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
    module.grid_shard_slice = {"data": slice(1, 3)}
    module.output_mask = {"data": NoOutputMask()}

    advance_calls: list[dict[str, Any]] = []
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y),
    )

    def _advance_input(x: dict[str, torch.Tensor], *_args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        advance_calls.append(kwargs.copy())
        return x

    monkeypatch.setattr(task, "advance_input", _advance_input)

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = {"data": torch.randn(b, 2, e, g, v)}
    module._step(batch, validation_mode=False)

    assert len(advance_calls) == task.num_steps - 1
    for kwargs in advance_calls:
        assert kwargs["output_mask"] is module.output_mask
        assert kwargs["grid_shard_slice"] is module.grid_shard_slice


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

    def spy_forward(x: dict[str, torch.Tensor], *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        captured.append(x["data"].clone())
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
    batch = {"data": batch_data}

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

    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_DIFFUSION, task=task)
    forecaster.model = _DummyTransportWrapper(
        DummyTransportModel(num_output_variables=len(next(iter(data_indices.values())).model.output)),
    )
    forecaster._prediction_mode = StatePredictionMode(forecaster)
    forecaster._transport_objective = EDMDiffusionTransportObjective(forecaster)
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    # offsets=[0h, +6h] → 2 time steps
    batch = {"data": torch.randn(b, 2, e, g, v)}
    output = forecaster._step(batch={"data": batch["data"]}, validation_mode=False)

    _assert_step_return_format(output, expected_len=1)
    assert output.predictions[0]["data"].shape == (b, 1, e, g, v)


# ── EnsembleTraining: expand helper ────────────────────────────────────────────


def test_ensemble_expand_ens_dim_tiles_ensemble_dimension() -> None:
    """_expand_ens_dim tiles the ensemble (dim=2) by nens_per_device."""
    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    forecaster.nens_per_device = 3

    b, t, e, g, v = 2, 1, 1, 4, 2
    batch = {"data": torch.randn(b, t, e, g, v)}
    expanded = forecaster._expand_ens_dim(batch)
    assert expanded["data"].shape == (b, t, 3, g, v)


# ── EnsembleTraining._step integration ────────────────────────────────────────


def test_ensemble_training_step_with_forecaster(monkeypatch: pytest.MonkeyPatch) -> None:
    """EnsembleTraining._step expands inputs and keeps target ensemble dimension for loss."""
    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    forecaster.n_step_input = 1
    forecaster.n_step_output = 1
    forecaster.nens_per_device = 2
    forecaster.model = DummyModel(
        num_output_variables=len(next(iter(data_indices.values())).model.output),
        output_times=1,
    )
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
        y: dict[str, torch.Tensor],
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        ref = next(iter(y_pred.values()))
        target_shapes.append(next(iter(y.values())).shape)
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _stub_compute_loss_metrics)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, e_orig, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    # offsets=[0h, +6h] → 2 time steps; ensemble dim=1 (will be expanded to nens_per_device=2)
    batch = {"data": torch.randn(b, 2, e_orig, g, v)}
    output = forecaster._step(batch=batch, validation_mode=False)

    assert isinstance(output.loss, torch.Tensor)
    assert isinstance(output.predictions, list)
    assert len(output.predictions) == task.num_steps  # 1 rollout step
    # y_pred shape: (b, n_step_output, nens_per_device, g, v)
    assert output.predictions[0]["data"].shape == (b, 1, forecaster.nens_per_device, g, v)
    assert target_shapes == [torch.Size((b, 1, 1, g, v))]


# ── Multi-step rollout correctness ────────────────────────────────────────────


class _RecordingModel:
    """Wraps DummyModel and records a clone of every dict input it receives."""

    def __init__(self, inner: DummyModel) -> None:
        self._inner = inner
        self.recorded_x: list[dict[str, torch.Tensor]] = []

    def __call__(self, x: dict[str, torch.Tensor] | torch.Tensor, **kw: Any) -> Any:
        if isinstance(x, dict):
            self.recorded_x.append({k: v.clone() for k, v in x.items()})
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

    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = {"data": torch.randn(b, 4, e, g, v)}
    output = module._step(batch, validation_mode=False)

    assert len(output.predictions) == 3, f"Expected 3 y_pred entries for rollout=3, got {len(output.predictions)}"
    for pred in output.predictions:
        assert pred["data"].shape == (b, 1, e, g, v)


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
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    def spy_get_targets(*_args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        captured_kwargs.append(kwargs.copy())
        return dummy_y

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
    batch = {"data": torch.randn(b, 3, e, g, v)}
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
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    def spy_compute_loss_metrics(
        y_pred: dict[str, torch.Tensor],
        _y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured_kwargs.append(kwargs.copy())
        return torch.tensor(0.0), {}, y_pred

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)
    monkeypatch.setattr(module, "compute_loss_metrics", spy_compute_loss_metrics)

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = {"data": torch.randn(b, 3, e, g, v)}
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

    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    # advance_input adds 1.0 so we can detect its result in the next input.
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: {k: v + 1.0 for k, v in x.items()})
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda y_pred, _y, **_kw: (torch.tensor(0.0), {}, y_pred),
    )

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = {"data": torch.randn(b, 2, e, g, v)}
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
    forecaster.n_step_input = 1
    forecaster.n_step_output = 1
    forecaster.nens_per_device = 2
    forecaster.model = DummyModel(
        num_output_variables=len(next(iter(data_indices.values())).model.output),
        output_times=1,
    )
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
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(b, 1, 1, g, v)}
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    batch = {"data": torch.randn(b, 2, e, g, v)}
    output = forecaster._step(batch=batch, validation_mode=False)

    assert len(output.predictions) == 2, f"Expected 2 y_pred entries for rollout=2, got {len(output.predictions)}"
    for pred in output.predictions:
        assert pred["data"].shape == (b, 1, forecaster.nens_per_device, g, v)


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
    forecaster.model = DummyModel(
        num_output_variables=len(next(iter(data_indices.values())).model.output),
        output_times=1,
    )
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
        y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["pred_vars"] = y_pred["data"].shape[-1]
        captured["target_vars"] = y["data"].shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        ref = next(iter(y_pred.values()))
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = {"data": torch.randn(b, 2, e, g, full_v)}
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
    forecaster.n_step_input = 1
    forecaster.n_step_output = 1
    forecaster.nens_per_device = 2
    forecaster.model = DummyModel(
        num_output_variables=len(next(iter(data_indices.values())).model.output),
        output_times=1,
    )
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
        y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["target_vars"] = y["data"].shape[-1]
        captured["target_layout"] = kwargs["target_layout"]
        ref = next(iter(y_pred.values()))
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = {"data": torch.randn(b, 2, e, g, full_v)}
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

    # Include an extra target (observation) variable to exercise the target-variable path.
    name_to_index = {"A": 0, "B": 1, "obs_A": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, target=["obs_A"])}
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_DIFFUSION, task=task)
    forecaster.model = _DummyTransportWrapper(
        DummyTransportModel(num_output_variables=len(next(iter(data_indices.values())).model.output)),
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
        y_pred: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["pred_vars"] = y_pred["data"].shape[-1]
        captured["target_vars"] = y["data"].shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        pred = y_pred["data"]
        return torch.zeros(1, dtype=pred.dtype, device=pred.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = {"data": torch.randn(b, 2, e, g, full_v)}
    forecaster._step(batch=batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.DATA_FULL
    assert captured["pred_vars"] == len(data_indices["data"].model.output.full)
    assert captured["target_vars"] == full_v, (
        f"Expected target to have {full_v} (DATA_FULL) vars, got {captured['target_vars']}."
    )


def test_transport_training_target_reduction_fast_paths() -> None:
    """BaseTransportTraining.reduce_data_output_target_to_model_output uses fast paths when possible."""
    module = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(module)

    # Identity: model.output == data.output (no target/forcing/diagnostic), so no selection needed.
    data_indices_identity = {"data": _make_minimal_index_collection({"A": 0, "B": 1})}
    _wire_training_module(module, data_indices=data_indices_identity, config=_CFG_DIFFUSION)
    y_identity = {"data": torch.randn((2, 1, 1, 4, 2), dtype=torch.float32)}
    y_model_identity = module.reduce_data_output_target_to_model_output(y_identity)
    assert y_model_identity["data"] is y_identity["data"]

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
    y_non_contiguous = {"data": torch.randn((2, 1, 1, 4, 3), dtype=torch.float32)}
    y_model_non_contiguous = module.reduce_data_output_target_to_model_output(y_non_contiguous)
    expected_non_contiguous = y_non_contiguous["data"].index_select(
        -1,
        torch.tensor([0, 2], dtype=torch.long),
    )
    torch.testing.assert_close(y_model_non_contiguous["data"], expected_non_contiguous)
    assert (
        y_model_non_contiguous["data"].untyped_storage().data_ptr()
        != y_non_contiguous["data"].untyped_storage().data_ptr()
    )


def test_stochastic_interpolant_training_uses_model_output_target_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining SI _step must pass target_layout=MODEL_OUTPUT for the drift target."""

    class _DummyTransportWrapper:
        def __init__(self, inner: DummyTransportModel) -> None:
            self.model = inner

    name_to_index = {"A": 0, "B": 1, "obs_A": 2}
    data_indices = {"data": _make_minimal_index_collection(name_to_index, target=["obs_A"])}
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    transport_model = DummyTransportModel(num_output_variables=len(next(iter(data_indices.values())).model.output))
    transport_model.training_condition = {"distribution": "uniform_time"}
    forecaster.model = _DummyTransportWrapper(transport_model)
    forecaster._prediction_mode = StatePredictionMode(forecaster)
    forecaster._transport_objective = StochasticInterpolantTransportObjective(forecaster)
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    captured: dict[str, Any] = {}

    def _compute_loss_metrics_stub(
        y_pred: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["pred_vars"] = y_pred["data"].shape[-1]
        captured["target_vars"] = y["data"].shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        pred = y_pred["data"]
        return torch.zeros(1, dtype=pred.dtype, device=pred.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, e, g = 2, 1, 4
    full_v = len(name_to_index)
    batch = {"data": torch.randn(b, 2, e, g, full_v)}
    forecaster._step(batch=batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["pred_vars"] == len(data_indices["data"].model.output.full)
    assert captured["target_vars"] == len(data_indices["data"].model.output.full)


def test_transport_validation_returns_conditioned_target_for_plotting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining returns the validation conditioned target consumed by PlotSample."""

    class _DummyTransportObjective:
        def __init__(self) -> None:
            self.conditioned_target: dict[str, torch.Tensor] | None = None

        def prepare(self, prepared: PreparedPredictionTarget) -> PreparedTransportObjective:
            self.conditioned_target = {
                dataset_name: target + 3.0 for dataset_name, target in prepared.model_target.items()
            }
            condition = {
                dataset_name: torch.zeros_like(target[..., :1])
                for dataset_name, target in self.conditioned_target.items()
            }
            return PreparedTransportObjective(
                conditioned_target=self.conditioned_target,
                condition=condition,
                loss_target=prepared.model_target,
                loss_target_layout=IndexSpace.MODEL_OUTPUT,
                pred_layout=IndexSpace.MODEL_OUTPUT,
                weights=None,
                aux={},
            )

        def forward(
            self,
            x: dict[str, torch.Tensor],
            conditioned_target: dict[str, torch.Tensor],
            condition: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            del x, condition
            return conditioned_target

        def reconstruct_endpoint(
            self,
            prediction: dict[str, torch.Tensor],
            objective: PreparedTransportObjective,
        ) -> dict[str, torch.Tensor]:
            del objective
            return prediction

        def prepare_loss_prediction(
            self,
            prediction: dict[str, torch.Tensor],
            objective: PreparedTransportObjective,
        ) -> dict[str, torch.Tensor]:
            del objective
            return prediction

    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")
    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    objective = _DummyTransportObjective()
    forecaster._prediction_mode = StatePredictionMode(forecaster)
    forecaster._transport_objective = objective
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names

    def _compute_loss_metrics_stub(
        y_pred: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        del y, kwargs
        return torch.zeros(1, dtype=y_pred["data"].dtype), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    batch = {"data": torch.randn(2, 2, 1, 4, len(_NAME_TO_INDEX))}
    output = forecaster._step(batch=batch, validation_mode=True)

    assert objective.conditioned_target is not None
    auxiliary_output = output.plot_kwargs["auxiliary_output"]
    torch.testing.assert_close(
        auxiliary_output["data"],
        objective.conditioned_target["data"],
    )
    assert auxiliary_output["data"].requires_grad is False


def test_stochastic_interpolant_tendency_training_step_uses_model_output_drift_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining SI can train drift in MODEL_OUTPUT tendency space."""

    class _DummyTransportWrapper:
        def __init__(self, inner: DummyTransportModel) -> None:
            self.model = inner

    data_indices = _data_indices_single()
    task = Forecaster(multistep_input=1, multistep_output=1, timestep="6h")

    forecaster = TransportTraining.__new__(TransportTraining)
    pl.LightningModule.__init__(forecaster)
    _wire_training_module(forecaster, data_indices=data_indices, config=_CFG_EMPTY, task=task)
    transport_model = DummyTransportModel(num_output_variables=len(next(iter(data_indices.values())).model.output))
    transport_model.training_condition = {"distribution": "uniform_time"}
    forecaster.model = _DummyTransportWrapper(transport_model)
    forecaster._transport_objective = StochasticInterpolantTransportObjective(forecaster)
    forecaster.is_first_step = False
    forecaster.updating_scalars = {}
    forecaster.target_dataset_names = forecaster.dataset_names
    forecaster.loss = {"data": DummyLoss()}
    forecaster.loss_supports_sharding = False
    forecaster.metrics_support_sharding = True

    b, e, g, v = 2, 1, 4, len(_NAME_TO_INDEX)
    n_model = len(data_indices["data"].model.output.full)
    state_target = {"data": torch.randn(b, 1, e, g, v)}
    tendency_target = {"data": torch.randn(b, 1, e, g, n_model)}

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
                aux={},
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
        y_pred: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["pred_vars"] = y_pred["data"].shape[-1]
        captured["target_vars"] = y["data"].shape[-1]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        pred = y_pred["data"]
        return torch.zeros(1, dtype=pred.dtype, device=pred.device), {}, y_pred

    monkeypatch.setattr(forecaster, "compute_loss_metrics", _compute_loss_metrics_stub)

    batch = {"data": torch.randn(b, 2, e, g, v)}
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
    metric_prediction = {"data": torch.randn(b, 1, e, g, n_model, dtype=torch.float32)}
    metric_target = {"data": torch.randn(b, 1, e, g, n_full, dtype=torch.float32)}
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
    torch.testing.assert_close(captured["metric_target"], metric_target["data"])


def test_tendency_prediction_mode_prepare_metric_target_applies_imputer_inverse() -> None:
    """TendencyPredictionMode prepares DATA_FULL metric targets through the model imputer inverse."""
    captured: dict[str, Any] = {}

    class _DummyInner:
        def _apply_imputer_inverse(
            self,
            post_processors: dict[str, Any],
            dataset_name: str,
            x: torch.Tensor,
        ) -> torch.Tensor:
            captured["post_processors"] = post_processors
            captured["dataset_name"] = dataset_name
            return x + 7.0

    class _DummyOuter:
        def __init__(self) -> None:
            self.model = _DummyInner()
            self.post_processors = {"data": object()}

    class _DummyModule:
        def __init__(self) -> None:
            self.model = _DummyOuter()

    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode.module = _DummyModule()

    metric_target = {"data": torch.randn(2, 1, 1, 4, 3, dtype=torch.float32)}
    prepared = PreparedPredictionTarget(
        model_target={},
        loss_target={},
        loss_target_layout=IndexSpace.DATA_OUTPUT,
        metric_target=metric_target,
        aux={},
    )

    prepared_metric_target = mode.prepare_metric_target(prepared)

    assert captured["dataset_name"] == "data"
    assert captured["post_processors"] == mode.module.model.post_processors
    torch.testing.assert_close(prepared_metric_target["data"], metric_target["data"] + 7.0)


def test_tendency_prediction_mode_compute_tendency_target_uses_step_processors() -> None:
    """TendencyPredictionMode builds each tendency step with the matching step processor."""
    calls: list[dict[str, Any]] = []
    state_pre_processor = object()
    state_post_processor = object()
    tendency_pre_processors = [object(), object()]

    class _DummyInner:
        def compute_tendency(
            self,
            y: dict[str, torch.Tensor],
            x_ref: dict[str, torch.Tensor],
            pre_processors: dict[str, Any],
            pre_processors_tendencies: dict[str, Any],
            *,
            input_post_processor: dict[str, Any],
            skip_imputation: bool,
        ) -> dict[str, torch.Tensor]:
            calls.append(
                {
                    "y": y["data"],
                    "x_ref": x_ref["data"],
                    "pre_processor": pre_processors["data"],
                    "tendency_pre_processor": pre_processors_tendencies["data"],
                    "input_post_processor": input_post_processor["data"],
                    "skip_imputation": skip_imputation,
                },
            )
            return {"data": torch.full_like(y["data"], 10.0 * len(calls))}

    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode.module = SimpleNamespace(
        model=SimpleNamespace(
            model=_DummyInner(),
            pre_processors={"data": state_pre_processor},
            post_processors={"data": state_post_processor},
        ),
    )
    mode._tendency_pre_processors = {"data": tendency_pre_processors}

    y = {"data": torch.tensor([[[[[3.0]]], [[[4.0]]]]])}
    x_ref = {"data": torch.tensor([[[[9.0]]]])}

    tendency = mode._compute_tendency_target(y, x_ref)

    expected = torch.tensor([[[[[10.0]]], [[[20.0]]]]])
    torch.testing.assert_close(tendency["data"], expected)
    assert len(calls) == 2
    torch.testing.assert_close(calls[0]["y"], y["data"][:, 0:1])
    torch.testing.assert_close(calls[1]["y"], y["data"][:, 1:2])
    torch.testing.assert_close(calls[0]["x_ref"], x_ref["data"].unsqueeze(1))
    assert calls[0]["pre_processor"] is state_pre_processor
    assert calls[0]["input_post_processor"] is state_post_processor
    assert calls[0]["tendency_pre_processor"] is tendency_pre_processors[0]
    assert calls[1]["tendency_pre_processor"] is tendency_pre_processors[1]
    assert calls[0]["skip_imputation"] is True
    assert calls[1]["skip_imputation"] is True


def test_tendency_prediction_mode_reconstruct_state_uses_step_processors_and_imputer_inverse() -> None:
    """TendencyPredictionMode reconstructs each state step and applies imputer inverse once."""
    calls: list[dict[str, Any]] = []
    captured: dict[str, Any] = {}
    state_pre_processor = object()
    state_post_processor = object()
    tendency_post_processors = [object(), object()]

    class _DummyInner:
        def add_tendency_to_state(
            self,
            x_ref: dict[str, torch.Tensor],
            tendency: dict[str, torch.Tensor],
            post_processors: dict[str, Any],
            post_processors_tendencies: dict[str, Any],
            *,
            output_pre_processor: dict[str, Any],
            skip_imputation: bool,
        ) -> dict[str, torch.Tensor]:
            calls.append(
                {
                    "x_ref": x_ref["data"],
                    "tendency": tendency["data"],
                    "post_processor": post_processors["data"],
                    "tendency_post_processor": post_processors_tendencies["data"],
                    "output_pre_processor": output_pre_processor["data"],
                    "skip_imputation": skip_imputation,
                },
            )
            return {"data": torch.full_like(tendency["data"], 100.0 * len(calls))}

        def _apply_imputer_inverse(
            self,
            post_processors: dict[str, Any],
            dataset_name: str,
            x: torch.Tensor,
        ) -> torch.Tensor:
            captured["post_processors"] = post_processors
            captured["dataset_name"] = dataset_name
            captured["before_imputer_inverse"] = x
            return x + 1.0

    mode = TendencyPredictionMode.__new__(TendencyPredictionMode)
    mode.module = SimpleNamespace(
        model=SimpleNamespace(
            model=_DummyInner(),
            pre_processors={"data": state_pre_processor},
            post_processors={"data": state_post_processor},
        ),
    )
    mode._tendency_post_processors = {"data": tendency_post_processors}

    x_ref = {"data": torch.tensor([[[[9.0]]]])}
    tendency = {"data": torch.tensor([[[[[3.0]]], [[[4.0]]]]])}

    state = mode._reconstruct_state(x_ref, tendency)

    expected_before_imputer = torch.tensor([[[[[100.0]]], [[[200.0]]]]])
    torch.testing.assert_close(captured["before_imputer_inverse"], expected_before_imputer)
    torch.testing.assert_close(state["data"], expected_before_imputer + 1.0)
    assert captured["dataset_name"] == "data"
    assert captured["post_processors"] == mode.module.model.post_processors
    assert len(calls) == 2
    torch.testing.assert_close(calls[0]["x_ref"], x_ref["data"].unsqueeze(1))
    torch.testing.assert_close(calls[0]["tendency"], tendency["data"][:, 0:1])
    torch.testing.assert_close(calls[1]["tendency"], tendency["data"][:, 1:2])
    assert calls[0]["post_processor"] is state_post_processor
    assert calls[0]["output_pre_processor"] is state_pre_processor
    assert calls[0]["tendency_post_processor"] is tendency_post_processors[0]
    assert calls[1]["tendency_post_processor"] is tendency_post_processors[1]
    assert calls[0]["skip_imputation"] is True
    assert calls[1]["skip_imputation"] is True


def test_stochastic_interpolant_training_compute_dataset_loss_metrics_uses_data_full_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransportTraining SI metrics must score validation metrics in DATA_FULL space."""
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
    metric_prediction = {"data": torch.randn(b, 1, e, g, n_model, dtype=torch.float32)}
    metric_target = {"data": torch.randn(b, 1, e, g, n_full, dtype=torch.float32)}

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
    torch.testing.assert_close(captured["metric_target"], metric_target["data"])


def test_ensemble_compute_dataset_loss_metrics_forwards_data_full_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EnsembleTraining.compute_dataset_loss_metrics must forward target_layout=DATA_FULL."""
    forecaster = EnsembleTraining.__new__(EnsembleTraining)
    pl.LightningModule.__init__(forecaster)

    forecaster.ens_comm_subgroup_size = 1
    forecaster.ens_comm_subgroup = None
    forecaster.grid_shard_slice = {"data": None}
    forecaster.grid_dim = -2
    forecaster.grid_shard_sizes = {"data": None}

    monkeypatch.setattr(
        "anemoi.training.train.methods.ensemble.gather_tensor",
        lambda input_, *_args, **_kwargs: input_,
        raising=True,
    )

    captured: dict[str, Any] = {}

    def _prepare_tensors_stub(
        self: EnsembleTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        validation_mode: bool = False,
        dataset_name: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, slice]:
        del self, validation_mode, dataset_name
        return y_pred, y, slice(0, 1)

    def _compute_loss_stub(
        self: EnsembleTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del self, y_pred
        captured["loss_target_shape"] = y.shape
        captured["loss_kwargs"] = kwargs
        return torch.tensor(0.0)

    def _compute_metrics_stub(
        self: EnsembleTraining,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del self, y_pred
        captured["metric_target_shape"] = y.shape
        captured["metric_kwargs"] = kwargs
        return {"dummy": torch.tensor(1.0)}

    monkeypatch.setattr(EnsembleTraining, "_prepare_tensors_for_loss", _prepare_tensors_stub, raising=True)
    monkeypatch.setattr(EnsembleTraining, "_compute_loss", _compute_loss_stub, raising=True)
    monkeypatch.setattr(EnsembleTraining, "_compute_metrics", _compute_metrics_stub, raising=True)

    y_pred = torch.randn(2, 1, 2, 4, 3)
    y = torch.randn(2, 1, 1, 4, 3)
    loss, metrics, y_pred_ens = forecaster.compute_dataset_loss_metrics(
        y_pred=y_pred,
        y=y,
        dataset_name="data",
        rollout_step=3,
        validation_mode=True,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_FULL,
    )

    assert isinstance(loss, torch.Tensor)
    assert isinstance(metrics["dummy"], torch.Tensor)
    assert y_pred_ens.shape == y_pred.shape
    assert captured["loss_target_shape"] == y.shape
    assert captured["metric_target_shape"] == y.shape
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


def _make_da_single_training(task: Any, data_indices: dict[str, IndexCollection]) -> DASingleTraining:
    """Build a DASingleTraining module wired for unit tests (no correctors)."""
    module = DASingleTraining.__new__(DASingleTraining)
    pl.LightningModule.__init__(module)
    _wire_training_module(
        module,
        data_indices=data_indices,
        config=_CFG_EMPTY,
        n_step_input=task.num_input_timesteps,
        n_step_output=task.num_output_timesteps,
        task=task,
    )
    module.model = DummyModel(
        num_output_variables=len(next(iter(data_indices.values())).model.output),
        output_times=task.num_output_timesteps,
    )
    module.is_first_step = False
    module.updating_scalars = {}
    module.target_dataset_names = module.dataset_names
    module.loss = {"data": DummyLoss()}
    module.loss_supports_sharding = False
    module.metrics_support_sharding = True
    module.corrector = torch.nn.ModuleDict()
    module._loss_target_idx_cache = {}
    return module


def test_da_single_training_advance_input_called_between_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """advance_input is invoked once per DA + rollout step except the last."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=2,
        da_loss_weight=0.5,
    )
    module = _make_da_single_training(task, data_indices)
    module.grid_shard_slice = {"data": slice(1, 3)}
    module.output_mask = {"data": NoOutputMask()}

    task_steps = task.steps("training")
    # 2 DA cycles + 2 rollout steps; the final step's advanced state is never read.
    assert len(task_steps) == 4

    advance_calls: list[dict[str, Any]] = []
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y),
    )

    def _advance_input(x: dict[str, torch.Tensor], *_args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        advance_calls.append(kwargs.copy())
        return x

    monkeypatch.setattr(task, "advance_input", _advance_input)

    b, e, g, v = 1, 1, 4, len(_NAME_TO_INDEX)
    batch = {"data": torch.randn(b, 2, e, g, v)}
    output = module._step(batch, validation_mode=False)

    assert len(advance_calls) == len(task_steps) - 1
    for kwargs in advance_calls:
        assert kwargs["output_mask"] is module.output_mask
        assert kwargs["grid_shard_slice"] is module.grid_shard_slice
    # Every step still contributes a prediction, so callback indexing stays aligned.
    assert len(output.predictions) == len(task_steps)


def _run_da_step_recording_forward_kwargs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    da_flow_dependent_skip: bool,
) -> list[dict[str, Any]]:
    """Run one DA _step, returning the kwargs passed to forward at each step."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=2,
        da_loss_weight=0.5,
        da_flow_dependent_skip=da_flow_dependent_skip,
    )
    module = _make_da_single_training(task, data_indices)
    module.grid_shard_slice = {"data": slice(1, 3)}
    module.output_mask = {"data": NoOutputMask()}

    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y),
    )
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    forward_calls: list[dict[str, Any]] = []
    original_forward = module.forward

    def _recording_forward(x: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        forward_calls.append(kwargs)
        return original_forward(x, **kwargs)

    monkeypatch.setattr(module, "forward", _recording_forward)

    batch = {"data": torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))}
    module._step(batch, validation_mode=False)
    return forward_calls


def test_da_single_training_skip_input_covers_da_fed_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """skip_input is supplied for every step whose input came from a DA blend."""
    forward_calls = _run_da_step_recording_forward_kwargs(monkeypatch, da_flow_dependent_skip=True)

    # da_cycles=2 + rollout=2: steps 0,1 are DA and step 2 is the first forecast step,
    # whose input is the last DA analysis. Step 3 autoregresses, so it needs no override.
    assert len(forward_calls) == 4
    assert [("skip_input" in kwargs) for kwargs in forward_calls] == [True, True, True, False]

    # Step 0 has no background yet, so its base is the all-zero "missing" sentinel.
    assert torch.all(forward_calls[0]["skip_input"]["data"] == 0.0)
    # Later steps carry a real background, which is not the zero sentinel.
    assert not torch.all(forward_calls[1]["skip_input"]["data"] == 0.0)


def test_da_single_training_no_skip_input_when_flag_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the flag off the forward call is byte-for-byte the V1 call."""
    forward_calls = _run_da_step_recording_forward_kwargs(monkeypatch, da_flow_dependent_skip=False)

    assert len(forward_calls) == 4
    assert all("skip_input" not in kwargs for kwargs in forward_calls)


def _run_da_step_recording_grad_mode(
    monkeypatch: pytest.MonkeyPatch,
    *,
    da_grad_cycles: int | None,
    validation_mode: bool = False,
) -> tuple[list[bool], Any]:
    """Run one DA _step, returning grad mode at each forward call and the step output."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=3,
        da_loss_weight=0.0,
        da_grad_cycles=da_grad_cycles,
    )
    module = _make_da_single_training(task, data_indices)
    module.grid_shard_slice = {"data": slice(1, 3)}
    module.output_mask = {"data": NoOutputMask()}

    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y),
    )
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    grad_modes: list[bool] = []
    original_forward = module.forward

    def _recording_forward(x: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        grad_modes.append(torch.is_grad_enabled())
        return original_forward(x, **kwargs)

    monkeypatch.setattr(module, "forward", _recording_forward)

    batch = {"data": torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))}
    output = module._step(batch, validation_mode=validation_mode)
    return grad_modes, output


@pytest.mark.parametrize(
    ("da_grad_cycles", "expected"),
    [
        (None, [True, True, True, True, True]),
        (3, [True, True, True, True, True]),
        (1, [False, False, True, True, True]),
        (0, [False, False, False, True, True]),
    ],
)
def test_da_single_training_truncates_grad_through_early_da_cycles(
    monkeypatch: pytest.MonkeyPatch,
    da_grad_cycles: int | None,
    expected: list[bool],
) -> None:
    """Only the trailing da_grad_cycles DA cycles and the forecast steps track gradients."""
    grad_modes, output = _run_da_step_recording_grad_mode(monkeypatch, da_grad_cycles=da_grad_cycles)

    # da_cycles=3 + rollout=2.
    assert grad_modes == expected
    # Every step still contributes a prediction, so callback indexing stays aligned.
    assert len(output.predictions) == len(expected)


@pytest.mark.parametrize(
    ("checkpoint_steps", "validation_mode", "expected"),
    [
        (0, False, [False, False, False, False, False]),
        (3, False, [True, True, True, False, False]),
        (4, False, [True, True, True, True, False]),
        # Validation runs without gradients, so nothing is checkpointed.
        (3, True, [False, False, False, False, False]),
    ],
)
def test_da_single_training_checkpoints_leading_model_calls(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_steps: int,
    validation_mode: bool,
    expected: list[bool],
) -> None:
    """Only the first checkpoint_steps grad-tracked model calls run inside a checkpoint."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=3,
        da_loss_weight=0.0,
        checkpoint_steps=checkpoint_steps,
    )
    module = _make_da_single_training(task, data_indices)
    module.grid_shard_slice = {"data": slice(1, 3)}
    module.output_mask = {"data": NoOutputMask()}

    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y),
    )
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    in_checkpoint = False
    real_checkpoint = da_mixin_module.checkpoint

    def _recording_checkpoint(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal in_checkpoint
        in_checkpoint = True
        try:
            return real_checkpoint(fn, *args, **kwargs)
        finally:
            in_checkpoint = False

    monkeypatch.setattr(da_mixin_module, "checkpoint", _recording_checkpoint)

    forward_in_checkpoint: list[bool] = []
    original_forward = module.forward

    def _recording_forward(x: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        forward_in_checkpoint.append(in_checkpoint)
        return original_forward(x, **kwargs)

    monkeypatch.setattr(module, "forward", _recording_forward)

    batch = {"data": torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))}
    module._step(batch, validation_mode=validation_mode)

    assert forward_in_checkpoint == expected


class _LinearDictModel(torch.nn.Module):
    """Tiny differentiable model mapping each dataset tensor through a shared Linear."""

    def __init__(self, num_vars: int) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(num_vars, num_vars)

    def forward(self, x: dict[str, torch.Tensor], **_kwargs: Any) -> dict[str, torch.Tensor]:
        return {name: torch.tanh(self.lin(t)) for name, t in x.items()}


def _da_step_loss_and_grads(checkpoint_steps: int, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list]:
    """Run one DA training _step on a tiny real model and backpropagate the loss."""
    torch.manual_seed(0)
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=3,
        da_loss_weight=0.0,
        checkpoint_steps=checkpoint_steps,
    )
    module = _make_da_single_training(task, data_indices)
    module.model = _LinearDictModel(len(_NAME_TO_INDEX))
    target = {"data": torch.ones(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    task.get_targets = lambda *_a, **_kw: target

    # Autoregress on the raw prediction so gradients flow back through every DA cycle.
    # Rebind the entry of the same dict in place, as the real advance_input does.
    def _advance_input(x: dict[str, torch.Tensor], y_pred: dict[str, torch.Tensor], *_a: Any, **_kw: Any) -> dict:
        x["data"] = y_pred["data"]
        return x

    task.advance_input = _advance_input
    module.compute_loss_metrics = lambda y_for_loss, y_target, **_kw: (
        (y_for_loss["data"] - y_target["data"]).pow(2).mean(),
        {},
        None,
    )

    output = module._step(batch, validation_mode=False)
    output.loss.sum().backward()
    return output.loss.detach(), [p.grad.clone() for p in module.model.parameters()]


def test_da_single_training_checkpointing_preserves_gradients() -> None:
    """Checkpointing DA-cycle model calls leaves the loss and gradients unchanged."""
    batch = {"data": torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))}
    loss_ref, grads_ref = _da_step_loss_and_grads(0, batch)
    loss_ckpt, grads_ckpt = _da_step_loss_and_grads(3, batch)

    torch.testing.assert_close(loss_ckpt, loss_ref)
    assert all(torch.any(g != 0) for g in grads_ref)
    for g_ckpt, g_ref in zip(grads_ckpt, grads_ref, strict=True):
        torch.testing.assert_close(g_ckpt, g_ref)


def test_da_single_training_skips_targets_for_unweighted_da_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """With da_loss_weight=0, targets are only extracted for the forecast steps."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=2,
        da_loss_weight=0.0,
    )
    module = _make_da_single_training(task, data_indices)
    module.grid_shard_slice = {"data": slice(1, 3)}
    module.output_mask = {"data": NoOutputMask()}

    target_steps: list[int] = []
    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}

    def _get_targets(*_a: Any, rollout_step: int = 0, **_kw: Any) -> dict[str, torch.Tensor]:
        target_steps.append(rollout_step)
        return dummy_y

    monkeypatch.setattr(task, "get_targets", _get_targets)
    monkeypatch.setattr(
        module,
        "compute_loss_metrics",
        lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y),
    )
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    batch = {"data": torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))}
    module._step(batch, validation_mode=False)

    assert target_steps == [2, 3]


@pytest.mark.parametrize(
    ("validation_mode", "scored_steps", "expected_loss"),
    [(True, [4], 4.0), (False, [2, 3], 2.5)],
)
def test_da_single_training_validation_last_step_only(
    monkeypatch: pytest.MonkeyPatch,
    validation_mode: bool,
    scored_steps: list[int],
    expected_loss: float,
) -> None:
    """validation_last_step_only scores just the final validation step; training is unchanged."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        validation_rollout=3,
        da_cycles=2,
        validation_last_step_only=True,
    )
    module = _make_da_single_training(task, data_indices)
    module.grid_shard_slice = {"data": slice(1, 3)}
    module.output_mask = {"data": NoOutputMask()}

    dummy_y: dict[str, torch.Tensor] = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    loss_steps: list[int] = []

    def _compute_loss_metrics(*_a: Any, rollout_step: int = 0, **_kw: Any) -> tuple:
        loss_steps.append(rollout_step)
        return torch.tensor(float(rollout_step)), {f"metric/{rollout_step + 1}": torch.tensor(0.0)}, dummy_y

    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(module, "compute_loss_metrics", _compute_loss_metrics)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    batch = {"data": torch.randn(1, 2, 1, 4, len(_NAME_TO_INDEX))}
    output = module._step(batch, validation_mode=validation_mode)

    assert loss_steps == scored_steps
    assert output.loss.item() == pytest.approx(expected_loss)
    assert sorted(output.metrics) == [f"metric/{step + 1}" for step in scored_steps]
    # Every step still yields a prediction, so plot callbacks stay index-aligned.
    assert len(output.predictions) == len(task.steps("validation" if validation_mode else "training"))


def test_da_single_training_corrector_runs_without_outer_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """_apply_corrector calls the corrector directly and gradients reach its parameters."""
    name_to_index = {"hirs_1": 0, "hirs_sza": 1, "t": 2}
    data_indices = {
        "data": IndexCollection(
            DictConfig({"forcing": [], "diagnostic": [], "target": [], "corrector": ["hirs_sza"]}),
            name_to_index,
        ),
    }
    task = DAForecaster(multistep_input=1, multistep_output=1, timestep="6h", rollout={"start": 1, "maximum": 1})
    module = _make_da_single_training(task, data_indices)
    module.corrector["data"] = InstrumentCorrectors(
        instrument_groups={"hirs": {"corrector_variables": ["hirs_sza"], "channels": None}},
        all_corrector_names=["hirs_sza"],
        output_name_to_index=data_indices["data"].model.output.name_to_index,
        hidden_dim=8,
    )

    def _fail_checkpoint(*_a: Any, **_kw: Any) -> None:
        msg = "corrector must not be wrapped in an outer checkpoint"
        raise AssertionError(msg)

    monkeypatch.setattr("anemoi.training.train.methods.da_mixin.checkpoint", _fail_checkpoint)

    n_out = len(data_indices["data"].model.output.name_to_index)
    y_pred = {"data": torch.randn(1, 1, 1, 4, n_out, requires_grad=True)}
    y = {"data": torch.randn(1, 1, 1, 4, len(name_to_index))}

    y_for_loss = module._apply_corrector(y_pred, y)
    # Zero-initialised output head: no correction yet.
    torch.testing.assert_close(y_for_loss["data"], y_pred["data"])

    y_for_loss["data"].sum().backward()
    head = module.corrector["data"].correctors["hirs"].out
    assert head.weight.grad is not None
    assert torch.any(head.weight.grad != 0)


def test_da_single_training_target_layout_is_data_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DASingleTraining._step slices targets to DATA_OUTPUT and declares that layout.

    With a ``target``-category variable (observation column used only by the loss)
    the sliced target must keep it, drop forcing columns, and preserve data order,
    so observation-operator losses can resolve their columns while the model-output
    variables still align one-to-one with the prediction.
    """
    name_to_index = {"prog_0": 0, "forcing_0": 1, "obs_0": 2, "prog_1": 3}
    data_indices = {
        "data": _make_minimal_index_collection(name_to_index, forcing=["forcing_0"], target=["obs_0"]),
    }
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 1, "maximum": 1},
        da_cycles=1,
        da_loss_weight=0.0,
    )
    module = _make_da_single_training(task, data_indices)
    module.grid_shard_slice = {"data": None}
    module.output_mask = {"data": NoOutputMask()}

    captured: dict[str, Any] = {}

    def _compute_loss_metrics_stub(
        y_pred: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict, dict[str, torch.Tensor]]:
        captured["target"] = y["data"]
        captured["pred_layout"] = kwargs["pred_layout"]
        captured["target_layout"] = kwargs["target_layout"]
        ref = next(iter(y_pred.values()))
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(module, "compute_loss_metrics", _compute_loss_metrics_stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    b, e, g = 1, 1, 3
    batch = {"data": torch.randn(b, 3, e, g, len(name_to_index))}
    module._step(batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.DATA_OUTPUT
    target = captured["target"]
    # DATA_OUTPUT = prognostic + diagnostic + target, in data order: prog_0, obs_0, prog_1.
    assert target.shape[-1] == 3
    # The forecast step (rollout_step=1, after one DA cycle) targets batch time index 2.
    expected = batch["data"][:, 2:3][..., [0, 2, 3]]
    torch.testing.assert_close(target, expected)


def test_check_bounding_normalisers_detects_mismatch() -> None:
    """A bounding restating a normaliser method must match the dataset normaliser."""
    normalizer = SimpleNamespace(
        methods={"z_500": "min-max", "t_500": "mean-std"},
        default="mean-std",
        _norm_mul=None,
        _norm_add=None,
    )
    bounding_ok = SimpleNamespace(normalizer_methods={"z_500": "min-max", "t_500": "mean-std", "q_500": "mean-std"})
    bounding_bad = SimpleNamespace(normalizer_methods={"z_500": "mean-std"})
    module = SingleTraining.__new__(SingleTraining)
    module._dataset_normalizer = lambda name: normalizer  # noqa: ARG005
    module.model = SimpleNamespace(model=SimpleNamespace(boundings={"data": [bounding_ok]}))
    module._check_bounding_normalisers()
    module.model = SimpleNamespace(model=SimpleNamespace(boundings={"data": [bounding_ok, bounding_bad]}))
    with pytest.raises(ValueError, match="z_500"):
        module._check_bounding_normalisers()


# ── DAEnsembleTraining ────────────────────────────────────────────────────────


def _make_da_ensemble_training(
    task: Any,
    data_indices: dict[str, IndexCollection],
    nens_per_device: int = 2,
) -> DAEnsembleTraining:
    """Build a DAEnsembleTraining module wired for unit tests (no correctors)."""
    module = DAEnsembleTraining.__new__(DAEnsembleTraining)
    pl.LightningModule.__init__(module)
    _wire_training_module(
        module,
        data_indices=data_indices,
        config=_CFG_EMPTY,
        n_step_input=task.num_input_timesteps,
        n_step_output=task.num_output_timesteps,
        task=task,
    )
    module.model = DummyModel(
        num_output_variables=len(next(iter(data_indices.values())).model.output),
        output_times=task.num_output_timesteps,
    )
    module.is_first_step = False
    module.updating_scalars = {}
    module.target_dataset_names = module.dataset_names
    module.loss = {"data": DummyLoss()}
    module.loss_supports_sharding = False
    module.metrics_support_sharding = True
    module.corrector = torch.nn.ModuleDict()
    module._loss_target_idx_cache = {}
    # Set by EnsembleTraining.__init__ / DDPEnsGroupStrategy in a real run.
    module.nens_per_device = nens_per_device
    module.ens_comm_subgroup = None
    module.ens_comm_subgroup_size = 1
    return module


def test_da_ensemble_training_mirrors_da_single_but_for_members() -> None:
    """The two DA methods share one implementation and differ only in the two hooks."""
    assert DAEnsembleTraining._step is DASingleTraining._step
    assert DAEnsembleTraining._apply_corrector is DASingleTraining._apply_corrector
    # Neither may define __init__: an extra frame changes what save_hyperparameters
    # records, and the corrector must be registered after super().__init__().
    assert "__init__" not in DAEnsembleTraining.__dict__
    assert "__init__" not in DASingleTraining.__dict__


def test_da_ensemble_training_step_tiles_members(monkeypatch: pytest.MonkeyPatch) -> None:
    """_step expands the state to nens_per_device and leaves the target at one member."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 1, "maximum": 1},
        da_cycles=1,
        da_loss_weight=0.5,
    )
    module = _make_da_ensemble_training(task, data_indices, nens_per_device=3)
    module.output_mask = {"data": NoOutputMask()}

    target_shapes: list[torch.Size] = []

    def _stub(y_pred: dict[str, torch.Tensor], y: dict[str, torch.Tensor], **_kw: Any) -> tuple:
        target_shapes.append(next(iter(y.values())).shape)
        ref = next(iter(y_pred.values()))
        return torch.zeros(1, dtype=ref.dtype, device=ref.device), {}, y_pred

    monkeypatch.setattr(module, "compute_loss_metrics", _stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    b, g, v = 2, 4, len(_NAME_TO_INDEX)
    batch = {"data": torch.randn(b, 3, 1, g, v)}
    output = module._step(batch, validation_mode=False)

    # 1 DA cycle + 1 forecast step, each predicting nens_per_device members.
    assert len(output.predictions) == 2
    for pred in output.predictions:
        assert pred["data"].shape == (b, 1, 3, g, len(data_indices["data"].model.output))
    # The target keeps a single member: kernel CRPS requires target ensemble dim == 1.
    assert all(shape[2] == 1 for shape in target_shapes)


def test_da_ensemble_training_skip_input_matches_tiled_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """The step-0 residual base is built after tiling, so it matches x member for member.

    build_skip_input returns zeros_like(x) at step 0 and the model asserts the two
    shapes match, so tiling has to happen first.
    """
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 1, "maximum": 1},
        da_cycles=2,
        da_loss_weight=0.5,
        da_flow_dependent_skip=True,
    )
    module = _make_da_ensemble_training(task, data_indices, nens_per_device=3)
    module.output_mask = {"data": NoOutputMask()}

    dummy_y = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(module, "compute_loss_metrics", lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    forward_calls: list[dict[str, Any]] = []
    original_forward = module.forward

    def _recording_forward(x: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        forward_calls.append({"x": x, **kwargs})
        return original_forward(x, **kwargs)

    monkeypatch.setattr(module, "forward", _recording_forward)

    batch = {"data": torch.randn(1, 3, 1, 4, len(_NAME_TO_INDEX))}
    module._step(batch, validation_mode=False)

    assert forward_calls[0]["x"]["data"].shape[2] == 3
    assert forward_calls[0]["skip_input"]["data"].shape == forward_calls[0]["x"]["data"].shape
    assert torch.all(forward_calls[0]["skip_input"]["data"] == 0.0)


def test_da_ensemble_training_forwards_rollout_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every forward carries rollout_step, which EnsembleTraining.forward turns into fcstep."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=2,
        da_loss_weight=0.5,
    )
    module = _make_da_ensemble_training(task, data_indices)
    module.output_mask = {"data": NoOutputMask()}

    dummy_y = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(module, "compute_loss_metrics", lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    fcsteps: list[int] = []

    class _FcstepRecorder:
        """Wraps the stub model. __call__ must live on the class to be dispatched."""

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def __call__(self, x: Any, **kwargs: Any) -> Any:
            fcsteps.append(kwargs.get("fcstep"))
            return self.inner(x, **kwargs)

    module.model = _FcstepRecorder(module.model)

    batch = {"data": torch.randn(1, 3, 1, 4, len(_NAME_TO_INDEX))}
    module._step(batch, validation_mode=False)

    # rollout_step is continuous over the 2 DA cycles and the 2 forecast steps.
    assert fcsteps == [0, 1, 2, 3]
    # DASingleTraining must NOT gain the kwarg: the deterministic model does not take it.
    single = _make_da_single_training(task, data_indices)
    assert single._step_forward_kwargs({"rollout_step": 3}) == {}


@pytest.mark.parametrize("da_inject_noise", [True, False])
def test_da_ensemble_training_noise_only_in_forecast_steps(
    monkeypatch: pytest.MonkeyPatch,
    da_inject_noise: bool,
) -> None:
    """With da_inject_noise False the DA cycles call the model with inject_noise=False."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=2,
        da_loss_weight=0.5,
        da_inject_noise=da_inject_noise,
    )
    module = _make_da_ensemble_training(task, data_indices)
    module.output_mask = {"data": NoOutputMask()}

    dummy_y = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(module, "compute_loss_metrics", lambda *_a, **_kw: (torch.tensor(0.0), {}, dummy_y))
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    inject: list[bool] = []

    class _NoiseRecorder:
        """Wraps the stub model. __call__ must live on the class to be dispatched."""

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def __call__(self, x: Any, **kwargs: Any) -> Any:
            inject.append(kwargs.pop("inject_noise", True))
            return self.inner(x, **kwargs)

    module.model = _NoiseRecorder(module.model)

    batch = {"data": torch.randn(1, 3, 1, 4, len(_NAME_TO_INDEX))}
    module._step(batch, validation_mode=False)

    # 2 DA cycles, then 2 forecast steps; the forecast steps always draw noise.
    assert inject == ([True] * 4 if da_inject_noise else [False, False, True, True])


def test_da_ensemble_training_da_weight_zero_normalises_by_forecast_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DA cycles are skipped at weight 0 and the mean is taken over forecast steps only."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 2, "maximum": 2},
        da_cycles=2,
        da_loss_weight=0.0,
    )
    module = _make_da_ensemble_training(task, data_indices)
    module.output_mask = {"data": NoOutputMask()}

    dummy_y = {"data": torch.zeros(1, 1, 1, 4, len(_NAME_TO_INDEX))}
    calls: list[int] = []

    def _stub(y_pred: dict[str, torch.Tensor], _y: dict[str, torch.Tensor], **kwargs: Any) -> tuple:
        calls.append(kwargs["rollout_step"])
        return torch.ones(1), {}, y_pred

    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(task, "get_targets", lambda *_a, **_kw: dummy_y)
    monkeypatch.setattr(module, "compute_loss_metrics", _stub)
    monkeypatch.setattr(task, "advance_input", lambda x, *_a, **_kw: x)

    batch = {"data": torch.randn(1, 3, 1, 4, len(_NAME_TO_INDEX))}
    output = module._step(batch, validation_mode=False)

    # Only the 2 forecast steps (rollout_step 2 and 3) contribute.
    assert calls == [2, 3]
    # 2 steps x 1.0, averaged over n_forecast = 2.
    assert torch.allclose(output.loss, torch.ones(1))


def test_da_ensemble_training_target_layout_is_data_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ensemble binding keeps the DA layout contract: MODEL_OUTPUT vs DATA_OUTPUT."""
    data_indices = _data_indices_single()
    task = DAForecaster(
        multistep_input=1,
        multistep_output=1,
        timestep="6h",
        rollout={"start": 1, "maximum": 1},
        da_cycles=1,
        da_loss_weight=0.5,
    )
    module = _make_da_ensemble_training(task, data_indices)
    module.output_mask = {"data": NoOutputMask()}

    captured: dict[str, Any] = {}

    def _stub(y_pred: dict[str, torch.Tensor], _y: dict[str, torch.Tensor], **kwargs: Any) -> tuple:
        captured.update(kwargs)
        return torch.zeros(1), {}, y_pred

    monkeypatch.setattr(module, "compute_loss_metrics", _stub)
    monkeypatch.setattr("torch.utils.checkpoint.checkpoint", lambda fn, *a, **kw: fn(*a, **kw))

    batch = {"data": torch.randn(1, 3, 1, 4, len(_NAME_TO_INDEX))}
    module._step(batch, validation_mode=False)

    assert captured["pred_layout"] == IndexSpace.MODEL_OUTPUT
    assert captured["target_layout"] == IndexSpace.DATA_OUTPUT
