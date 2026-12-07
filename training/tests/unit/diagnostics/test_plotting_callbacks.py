# (C) Copyright 2024- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# ruff: noqa: ANN001, ANN201

import itertools
from collections.abc import Callable
from functools import partial
from types import MethodType
from typing import Any
from typing import ClassVar
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from anemoi.models.data import Source
from anemoi.models.data import TensorLayout
from anemoi.models.data.batch import Batch
from anemoi.models.layers.graph_provider import DynamicGraphProvider
from anemoi.models.layers.stage_layout import DecoderStage
from anemoi.training.diagnostics.callbacks.mapper_graph import MapperGraphExport
from anemoi.training.diagnostics.callbacks.plot import BatchOutputPlot
from anemoi.training.diagnostics.callbacks.plot import LossCurvePlot
from anemoi.training.diagnostics.callbacks.plot_adapter import EnsemblePlotAdapterWrapper
from anemoi.training.diagnostics.callbacks.plot_adapter import ForecasterPlotAdapter
from anemoi.training.diagnostics.evaluation.plotting.batch_output import ensemble_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.batch_output import histogram_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.batch_output import sample_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.batch_output import spectrum_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.graph import get_edge_trainable_modules
from anemoi.training.diagnostics.evaluation.plotting.loss import loss_plot_fn
from anemoi.training.tasks import Forecaster
from anemoi.training.tasks import SpatialDownscaler
from anemoi.training.tasks import TemporalDownscaler
from anemoi.training.train.methods.base import BaseTrainingModule
from anemoi.training.train.step_output import TrainingStepOutput
from anemoi.training.utils.masks import NoOutputMask
from tests.batch_builders import build_batch


# --- BatchOutputPlot builders used by this test module ----------------------
#
# The single ``BatchOutputPlot`` callback serves the sample / spectrum /
# histogram / ensemble map plots via a pluggable ``plot_fn``. These thin
# builders construct it with the right ``plot_fn`` and route the plot-specific
# kwargs (accumulation levels, log-scale, ...) into the function via
# ``functools.partial``. ``sample_idx`` / ``parameters`` / ``dataset_names`` /
# ``members`` are forwarded straight to the callback constructor.
def _sample_plot(*, accumulation_levels_plot=None, **kwargs) -> BatchOutputPlot:
    plot_fn = (
        sample_plot_fn
        if accumulation_levels_plot is None
        else partial(
            sample_plot_fn,
            accumulation_levels_plot=accumulation_levels_plot,
        )
    )
    return BatchOutputPlot(plot_fn=plot_fn, tag_infix="sample", with_auxiliary=True, **kwargs)


def _ens_sample_plot(*, accumulation_levels_plot=None, **kwargs) -> BatchOutputPlot:
    plot_fn = partial(ensemble_plot_fn, accumulation_levels_plot=accumulation_levels_plot)
    return BatchOutputPlot(plot_fn=plot_fn, tag_infix="ens_sample", **kwargs)


def _histogram_plot(*, log_scale=False, precip_and_related_fields=None, **kwargs) -> BatchOutputPlot:
    plot_fn = partial(histogram_plot_fn, log_scale=log_scale, precip_and_related_fields=precip_and_related_fields)
    return BatchOutputPlot(plot_fn=plot_fn, tag_infix="histo", **kwargs)


def _spectrum_plot(*, min_delta=None, **kwargs) -> BatchOutputPlot:
    plot_fn = partial(spectrum_plot_fn, min_delta=min_delta)
    return BatchOutputPlot(plot_fn=plot_fn, tag_infix="spec", **kwargs)


# Suite of Unit Tests for Plotting Callbacks
# ------------------------------------------
# Tests to check BatchOutputPlot (sample/spectrum/histogram plot_fns) + LossCurvePlot instantiation
# Tests to check BatchOutputPlot + LossCurvePlot plot methods
# Tests to check plot_loss, plot_histogram, plot_spectrum, plot_predicted_multilevel_flat_sample return a figure


def test_plot_histogram_instantiation():
    """BatchOutputPlot with the histogram plot_fn can be instantiated with parameters."""
    callback = _histogram_plot(
        sample_idx=0,
        parameters=["t2m", "tp", "u10"],
        dataset_names=["data"],
    )
    assert callback.sample_idx == 0
    assert callback.parameters == ["t2m", "tp", "u10"]
    assert callback.tag_infix == "histo"
    assert callback.plot_fn.keywords["log_scale"] is False


def test_plot_spectrum_instantiation():
    """BatchOutputPlot with the spectrum plot_fn can be instantiated with parameters."""
    callback = _spectrum_plot(
        sample_idx=0,
        parameters=["t2m", "tp"],
        dataset_names=["data"],
    )
    assert callback.sample_idx == 0
    assert callback.parameters == ["t2m", "tp"]
    assert callback.tag_infix == "spec"
    assert callback.plot_fn.keywords["min_delta"] is None


def test_plot_loss_instantiation():
    """LossCurvePlot can be instantiated with optional parameter_groups."""
    callback = LossCurvePlot(parameter_groups={})
    assert callback.parameter_groups == {}
    assert callback.dataset_names == ["data"]

    callback2 = LossCurvePlot(
        parameter_groups={"group_a": ["t2m", "tp"], "group_b": ["u10", "v10"]},
        dataset_names=["data"],
    )
    assert len(callback2.parameter_groups) == 2
    assert callback2.parameter_groups["group_a"] == ["t2m", "tp"]


def test_batch_output_plot_rejects_loss_plot_fn() -> None:
    """BatchOutputPlot must reject loss_plot_fn at init, not silently fail at runtime."""
    with pytest.raises(TypeError, match="never supply"):
        BatchOutputPlot(
            tag_infix="test",
            sample_idx=0,
            parameters=["t2m"],
            dataset_names=["data"],
            plot_fn=loss_plot_fn,
        )


def test_loss_curve_plot_rejects_batch_output_plot_fn() -> None:
    """LossCurvePlot must reject a BatchOutputPlotFn (e.g. sample_plot_fn) at init."""
    with pytest.raises(TypeError, match="never supply"):
        LossCurvePlot(parameter_groups={}, plot_fn=sample_plot_fn)


def test_graph_trainable_features_plot_handles_noop_processor_graph_provider():
    class DummyModel:
        pass

    class NoOpGraphProvider:
        trainable = None

    model = DummyModel()
    model._graph_name_data = "data"
    model.dataset2hidden = {"data": "hidden"}
    model.decoder_source_nodes = model.dataset2hidden.__getitem__
    model.encoder_graph_provider = None
    model.decoder_graph_provider = None
    model.processor_graph_provider = NoOpGraphProvider()

    edge_modules = get_edge_trainable_modules(model, dataset_name="data")

    assert edge_modules == {}


def test_graph_trainable_features_plot_handles_noop_mapper_graph_providers():
    class NoOpGraphProvider:
        trainable = None

    class DummyModel:
        pass

    model = DummyModel()
    model._graph_name_data = "data"
    model.dataset2hidden = {"data": "hidden"}
    model.decoder_source_nodes = model.dataset2hidden.__getitem__
    model.encoder_graph_provider = NoOpGraphProvider()
    model.decoder_graph_provider = NoOpGraphProvider()
    model.processor_graph_provider = NoOpGraphProvider()

    edge_modules = get_edge_trainable_modules(model, dataset_name="data")

    assert edge_modules == {}


def test_graph_trainable_features_plot_handles_missing_dataset_key_in_provider_map():
    class TrainableTensor:
        trainable = object()

    class TrainableProvider:
        trainable = TrainableTensor()

    class DummyModel:
        pass

    model = DummyModel()
    model._graph_name_data = "data"
    model.dataset2hidden = {"data": "hidden"}
    model.decoder_source_nodes = model.dataset2hidden.__getitem__
    model.encoder_graph_provider = {"other": TrainableProvider()}
    model.decoder_graph_provider = {"other": TrainableProvider()}
    model.processor_graph_provider = None

    edge_modules = get_edge_trainable_modules(model, dataset_name="data")

    assert edge_modules == {}


class _StageEdges(dict):
    """Stand-in for a staged decoder's edges: providers by stage index and node sets, and the routes."""

    def __init__(self, providers: dict, routes: dict[str, list[DecoderStage]]) -> None:
        super().__init__(providers)
        self.routes = routes


def _staged_routes(*dataset_names: str) -> dict[str, list[DecoderStage]]:
    """A processor on the hidden mesh, a mapper onto a mesh, the mapper onto the dataset and a processor on it."""
    return {
        name: [
            DecoderStage(0, "processor", "hidden", "hidden"),
            DecoderStage(1, "mapper", "hidden", "mesh"),
            DecoderStage(2, "mapper", "mesh", name, maps_onto_target=True),
            DecoderStage(3, "processor", name, name),
        ]
        for name in dataset_names
    }


def test_graph_trainable_features_plot_includes_decoder_stage_edges():
    class TrainableTensor:
        trainable = object()

    class TrainableProvider:
        trainable = TrainableTensor()

    class DummyModel:
        pass

    model = DummyModel()
    model.dataset2hidden = {"data": "hidden"}
    model.dataset2decoder = {"data": "0"}
    model.decoder_source_nodes = lambda _: "mesh"
    model.encoder_graph_provider = None
    model.decoder_graph_provider = {"data": TrainableProvider()}
    model.processor_graph_provider = {"hidden": TrainableProvider()}
    providers = {
        "0": {"hidden": TrainableProvider()},
        "1": {"hidden_to_mesh": None},
        "3": {"data": TrainableProvider()},
    }
    model.decoder_stage_graph_provider = {"0": _StageEdges(providers, _staged_routes("data"))}

    edge_modules = get_edge_trainable_modules(model, dataset_name="data")

    assert edge_modules == {
        ("mesh", "data"): model.decoder_graph_provider["data"],
        ("hidden", "hidden"): model.processor_graph_provider["hidden"],
        ("hidden", "hidden", "decoder stage 0"): providers["0"]["hidden"],
        ("data", "data", "decoder stage 3"): providers["3"]["data"],
    }


def test_mapper_graph_export_arms_each_decoder_stage_provider_once():
    shared = MagicMock(spec=DynamicGraphProvider)
    own = {name: MagicMock(spec=DynamicGraphProvider) for name in ("a", "b")}
    providers = {"0": {"hidden": MagicMock()}, "1": {"hidden_to_mesh": shared}, "3": own}
    model = MagicMock()
    model.decoder_stage_graph_provider = {"0": _StageEdges(providers, _staged_routes("a", "b"))}
    callback = MapperGraphExport(output_dir="unused")

    callback._arm_decoder_stages(model)

    shared.capture_next_graph.assert_called_once_with("hidden", "mesh")
    for name, provider in own.items():
        provider.capture_next_graph.assert_called_once_with(f"{name}_output", f"{name}_output")
    assert [(dataset, role) for dataset, role, _ in callback._armed_providers] == [
        ("a", "decoder_stage1"),
        ("a", "decoder_stage3"),
        ("b", "decoder_stage3"),
    ]


def test_graph_trainable_features_plot_handles_a_dataset_without_decoder():
    class TrainableTensor:
        trainable = object()

    class TrainableProvider:
        trainable = TrainableTensor()

    class DummyModel:
        pass

    def no_decoder(dataset_name: str) -> str:
        raise KeyError(dataset_name)

    encoder_provider = TrainableProvider()
    model = DummyModel()
    model.dataset2hidden = {"data": "hidden"}
    model.decoder_source_nodes = no_decoder
    model.encoder_graph_provider = {"data": encoder_provider}
    model.decoder_graph_provider = {"other": TrainableProvider()}
    model.processor_graph_provider = None

    edge_modules = get_edge_trainable_modules(model, dataset_name="data")

    assert edge_modules == {("data", "hidden"): encoder_provider}


def test_graph_trainable_features_plot_finds_processor_provider_by_hidden_mesh():
    class TrainableTensor:
        trainable = object()

    class TrainableProvider:
        trainable = TrainableTensor()

    class DummyModel:
        pass

    data_provider = TrainableProvider()
    other_provider = TrainableProvider()

    model = DummyModel()
    model.dataset2hidden = {"data": "hidden_a", "other": "hidden_b"}
    model.decoder_source_nodes = model.dataset2hidden.__getitem__
    model.encoder_graph_provider = None
    model.decoder_graph_provider = None
    model.processor_graph_provider = {"hidden_a": data_provider, "hidden_b": other_provider}

    edge_modules = get_edge_trainable_modules(model, dataset_name="data")

    assert edge_modules == {("hidden_a", "hidden_a"): data_provider}


# ---- Mocks for BasePlotAdditionalMetrics.process and task-type tests ----


def _make_pl_module_forecaster(
    *,
    n_step_input: int = 1,
    n_step_output: int = 1,
    validation_rollout: int = 2,
    nlatlon: int = 50,
) -> MagicMock:
    """Mock pl_module for forecaster task: output_times as given."""
    pl_module = MagicMock()
    pl_module.local_rank = 0
    pl_module.grid_dim = 3  # latlon dim=2

    # Use Forecaster task
    pl_module.task = Forecaster(
        multistep_input=n_step_input,
        multistep_output=n_step_output,
        timestep="6H",
        validation_rollout=validation_rollout,
        rollout={"start": 1, "epoch_increment": 1, "maximum": validation_rollout},
    )
    pl_module.n_step_input = pl_module.task.num_input_timesteps
    pl_module.n_step_output = pl_module.task.num_output_timesteps
    pl_module.plot_adapter = pl_module.task._plot_adapter

    # Single-process gather is a no-op (grid-shard metadata lives on the Source).
    pl_module.model_comm_group = None
    # Targets are consumed as a Batch of Sources; keep them unchanged in tests.
    pl_module.preprocess_targets = lambda batch: batch
    # Bind the real ``_grid_shard_sizes``: it is a *method* taking a SourceView, not a
    # per-dataset mapping. Leaving it as a plain MagicMock lets callbacks subscript it
    # and hides a TypeError that only surfaces in a real run.
    pl_module._grid_shard_sizes = MethodType(BaseTrainingModule._grid_shard_sizes, pl_module)

    # Mock data_indices: data.output.full (view-var subset), model.output.name_to_index
    # (loss/spatial parameter lookup) and data.input.todict() (diagnostic flags).
    data_indices = MagicMock()
    data_indices.data.output.full = slice(None)
    data_indices.model.output.name_to_index = {"a": 0, "b": 1, "c": 2}
    data_indices.data.input.todict.return_value = {"name_to_index": {"a": 0, "b": 1, "c": 2}, "diagnostic": []}
    pl_module.data_indices = {"data": data_indices}

    # Mock graph latlons (radians), converted to deg in process
    pl_module.model.graph_data = {"data": MagicMock()}
    pl_module.model.graph_data["data"].__getitem__ = lambda _self, _k: MagicMock()
    graph_data = pl_module.model.graph_data["data"]
    graph_data.__getitem__ = lambda k: torch.zeros(nlatlon, 2) if k == pl_module.model.model._graph_name_data else None

    # Use no-op output_mask
    pl_module.output_mask = {"data": NoOutputMask()}

    return pl_module


def _make_pl_module_temporal_downscaler(*, nlatlon=50) -> MagicMock:
    """Mock pl_module for temporal downscaler."""
    pl_module = MagicMock()
    pl_module.local_rank = 0
    pl_module.grid_dim = 3

    # Use TemporalDownscaler task
    pl_module.task = TemporalDownscaler(input_timestep="6H", output_timestep="3H", output_left_boundary=True)
    pl_module.n_step_input = pl_module.task.num_input_timesteps
    pl_module.n_step_output = pl_module.task.num_output_timesteps
    pl_module.plot_adapter = pl_module.task._plot_adapter

    # Single-process gather is a no-op; targets pass through unchanged.
    pl_module.model_comm_group = None
    pl_module.preprocess_targets = lambda batch: batch
    pl_module._grid_shard_sizes = MethodType(BaseTrainingModule._grid_shard_sizes, pl_module)

    # Mock data_indices
    data_indices = MagicMock()
    data_indices.data.output.full = slice(None)
    data_indices.model.output.name_to_index = {"a": 0, "b": 1, "c": 2}
    data_indices.data.input.todict.return_value = {"name_to_index": {"a": 0, "b": 1, "c": 2}, "diagnostic": []}
    pl_module.data_indices = {"data": data_indices}

    # Mock graph data
    pl_module.model.graph_data = {"data": MagicMock()}
    pl_module.model.graph_data["data"].__getitem__ = lambda _k: torch.zeros(nlatlon, 2)

    # Use no-op output_mask
    pl_module.output_mask = {"data": NoOutputMask()}

    return pl_module


def _identity_post_processor() -> Callable[[torch.Tensor | Any], torch.Tensor | Any]:
    """Return a callable that returns the input tensor (for shape-preserving mock)."""

    def _call(x, in_place=False, **_kwargs) -> torch.Tensor | Any:
        del in_place
        return x.clone() if isinstance(x, torch.Tensor) else x

    return _call


class _BoundingProcessor:
    """Post-processor that bounds predicted states at 0, unless asked to skip the output constraints."""

    def __call__(self, x, in_place=False, skip_output_constraints=False, **_kwargs) -> Any:
        del in_place
        if skip_output_constraints:
            return x
        return x.map_data(torch.relu)


class _IdentityProcessor:
    """Shape-preserving processor with the small API used by plotting callbacks."""

    processors: ClassVar[dict] = {}

    def __call__(self, x, in_place=False, **_kwargs) -> torch.Tensor | Any:
        del in_place
        return x.clone() if isinstance(x, torch.Tensor) else x

    def cpu(self) -> "_IdentityProcessor":
        return self


def _step_output(
    predictions: list[dict[str, torch.Tensor]],
    plot_kwargs: dict[str, Any] | None = None,
) -> TrainingStepOutput:
    # The callbacks consume predictions as per-dataset Sources; wrap any raw
    # prediction tensors so tests can keep declaring them as plain tensors.
    wrapped = [
        {
            name: (pred if not isinstance(pred, torch.Tensor) else _pred_view(pred, dataset_name=name))
            for name, pred in step.items()
        }
        for step in predictions
    ]
    return TrainingStepOutput(
        loss=torch.tensor(0.0),
        metrics={},
        predictions=wrapped,
        plot_kwargs={} if plot_kwargs is None else plot_kwargs,
    )


def _make_gridded_batch(tensor: torch.Tensor, *, dataset_name: str = "data") -> Batch:
    """Wrap a ``(batch, time, ensemble, grid, vars)`` tensor in a gridded :class:`Batch`.

    Carries per-grid-point coordinates (radians) so plotting callbacks can read
    lat/lon directly from the per-dataset :class:`Source`.
    """
    grid = tensor.shape[3]
    num_vars = tensor.shape[4]
    coordinates = torch.zeros(grid, 2)
    return build_batch(
        values={dataset_name: tensor},
        coordinates={dataset_name: coordinates},
        layouts={dataset_name: TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={dataset_name: [f"v{i}" for i in range(num_vars)]},
        statistics={dataset_name: {}},
    )


def _make_sparse_batch(
    *,
    dataset_name: str = "obs",
    input_nodes: int = 2,
    output_nodes: int = 3,
    num_vars: int = 2,
) -> Batch:
    """Wrap one sparse sample with one input and one output observation time."""
    data = torch.arange((input_nodes + output_nodes) * num_vars, dtype=torch.float32).reshape(-1, num_vars)
    coordinates = torch.stack(
        [
            torch.linspace(0.0, 0.4, input_nodes + output_nodes),
            torch.linspace(1.0, 1.4, input_nodes + output_nodes),
        ],
        dim=-1,
    )
    boundaries = [(slice(0, input_nodes), slice(input_nodes, input_nodes + output_nodes))]
    return build_batch(
        values={dataset_name: [data]},
        coordinates={dataset_name: [coordinates]},
        boundaries={dataset_name: boundaries},
        timedeltas={dataset_name: [torch.arange(input_nodes + output_nodes, dtype=torch.float32)]},
        layouts={dataset_name: TensorLayout(grid=0, variables=1)},
        variables={dataset_name: [chr(ord("a") + i) for i in range(num_vars)]},
        statistics={dataset_name: {}},
    )


def _pred_view(tensor: torch.Tensor, *, dataset_name: str = "data") -> Source:
    """Wrap a prediction tensor as a per-dataset Source.

    BatchOutputPlot / LossCurvePlot consume outputs.predictions as a
    list of {dataset_name: Source} dicts (grid-shard metadata lives on
    the view), so tests build predictions with this helper.
    """
    return _make_gridded_batch(tensor, dataset_name=dataset_name)[dataset_name]


# ---- BasePlotAdditionalMetrics.process: input/output shapes ----


def test_process_forecaster_output_shapes():
    """BasePlotAdditionalMetrics.process: forecaster task yields expected data and output_tensor shapes."""
    callback = _sample_plot(
        sample_idx=0,
        parameters=["a", "b", "c"],
        accumulation_levels_plot=[0.5],
        dataset_names=["data"],
    )
    batch_size, n_ens, nlatlon, nvar = 2, 1, 50, 3
    n_step_input = 1
    n_step_output = 1
    output_times = 2
    total_targets = output_times * n_step_output  # 2
    n_time = 1 + total_targets + 1  # 4 time steps in the batch
    pl_module = _make_pl_module_forecaster(
        n_step_input=n_step_input,
        n_step_output=n_step_output,
        validation_rollout=output_times,
        nlatlon=nlatlon,
    )
    batch = _make_gridded_batch(torch.randn(batch_size, n_time, n_ens, nlatlon, nvar))
    # each pred[dataset] shape is (bs, n_step_output, ens, latlon, nvar)
    outputs = _step_output(
        [
            {"data": torch.randn(batch_size, n_step_output, n_ens, nlatlon, nvar)},
            {"data": torch.randn(batch_size, n_step_output, n_ens, nlatlon, nvar)},
        ],
    )
    callback.post_processors = {"data": _identity_post_processor()}

    _, data, output_tensor = callback.process(pl_module, "data", outputs, batch)

    # data: one sample from input_tensor (4 time steps); shape (time_steps, n_ens, nlatlon, nvar)
    assert data.shape == (1 + total_targets + 1, n_ens, nlatlon, nvar), data.shape
    # output_tensor: (output_times, n_step_output, n_ens, nlatlon, nvar) after mask
    assert output_tensor.shape == (output_times, n_step_output, n_ens, nlatlon, nvar), output_tensor.shape


def test_batch_output_plot_forwards_auxiliary_from_validation_output():
    """BatchOutputPlot forwards the auxiliary output (Source) from validation metadata."""
    callback = _sample_plot(
        sample_idx=0,
        parameters=["a", "b"],
        accumulation_levels_plot=[0.5],
        dataset_names=["data"],
    )

    batch_size, n_ens, nlatlon, nvar = 2, 1, 20, 2
    pl_module = _make_pl_module_forecaster(validation_rollout=1, nlatlon=nlatlon)
    pl_module.allgather_batch = lambda tensor, _grid_shard_sizes: tensor
    pl_module.model.post_processors = {"data": _IdentityProcessor()}
    noisy_target = {"data": _pred_view(torch.full((batch_size, 1, n_ens, nlatlon, nvar), 3.0))}

    batch = _make_gridded_batch(torch.randn(batch_size, 3, n_ens, nlatlon, nvar))
    output = _step_output(
        [{"data": torch.zeros(batch_size, 1, n_ens, nlatlon, nvar)}],
        plot_kwargs={"auxiliary_output": noisy_target},
    )
    trainer = MagicMock()
    trainer.current_epoch = 0

    callback.plot = MagicMock()
    callback.on_validation_batch_end(trainer, pl_module, output, batch, batch_idx=0)

    plotted_output = callback.plot.call_args.args[3]
    plotted_auxiliary = callback.plot.call_args.kwargs["auxiliary_output"]
    # predictions / auxiliary are per-dataset Sources (single-process allgather is a no-op).
    torch.testing.assert_close(plotted_output.predictions[0]["data"].values, output.predictions[0]["data"].values)
    torch.testing.assert_close(plotted_auxiliary["data"].values, noisy_target["data"].values)
    assert plotted_output.plot_kwargs == {}


def test_batch_output_plot_sparse_forwards_auxiliary_output() -> None:
    """Sparse sample plots forward the conditioned target to the plot function."""
    callback = _sample_plot(
        sample_idx=0,
        parameters=["a", "b"],
        accumulation_levels_plot=[0.5],
        dataset_names=["obs"],
    )
    callback.post_processors = {"obs": _IdentityProcessor()}
    callback.plot_fn = MagicMock(return_value=MagicMock())
    callback._output_figure = MagicMock()

    pl_module = _make_pl_module_forecaster(validation_rollout=1)
    data_indices = MagicMock()
    data_indices.data.output.full = slice(None)
    data_indices.data.input.todict.return_value = {"name_to_index": {"a": 0, "b": 1}, "diagnostic": []}
    data_indices.model.output.name_to_index = {"a": 0, "b": 1}
    pl_module.data_indices = {"obs": data_indices}

    batch = _make_sparse_batch()
    output_view = batch["obs"].select_time(1)
    prediction = output_view.clone(values=[torch.full_like(output_view.values[0], 2.0)])
    auxiliary = output_view.clone(values=[torch.full_like(output_view.values[0], 3.0)])
    output = _step_output([{"obs": prediction}])
    trainer = MagicMock()
    trainer.logger = MagicMock()

    callback._plot(
        trainer,
        pl_module,
        ["obs"],
        output,
        batch,
        batch_idx=0,
        epoch=0,
        auxiliary_output={"obs": auxiliary},
    )

    callback.plot_fn.assert_called_once()
    kwargs = callback.plot_fn.call_args.kwargs
    torch.testing.assert_close(torch.as_tensor(kwargs["y_pred"]), torch.full((3, 2), 2.0))
    torch.testing.assert_close(torch.as_tensor(kwargs["auxiliary"]), torch.full((3, 2), 3.0))
    assert kwargs["sparse"] is True
    assert kwargs["output_latlons"].shape == (3, 2)


def test_sparse_auxiliary_output_is_not_bounded_like_a_prediction() -> None:
    """The noised target is shown as it is; only the prediction is bounded."""
    callback = _sample_plot(sample_idx=0, parameters=["a", "b"], accumulation_levels_plot=[0.5], dataset_names=["obs"])
    callback.post_processors = {"obs": _BoundingProcessor()}
    callback.plot_fn = MagicMock(return_value=MagicMock())
    callback._output_figure = MagicMock()
    pl_module = _make_pl_module_forecaster(validation_rollout=1)
    data_indices = MagicMock()
    data_indices.data.output.full = slice(None)
    data_indices.data.input.todict.return_value = {"name_to_index": {"a": 0, "b": 1}, "diagnostic": []}
    data_indices.model.output.name_to_index = {"a": 0, "b": 1}
    pl_module.data_indices = {"obs": data_indices}
    batch = _make_sparse_batch()
    output_view = batch["obs"].select_time(1)
    prediction = output_view.clone(values=[torch.full_like(output_view.values[0], -2.0)])
    auxiliary = output_view.clone(values=[torch.full_like(output_view.values[0], -3.0)])

    callback._plot(
        MagicMock(),
        pl_module,
        ["obs"],
        _step_output([{"obs": prediction}]),
        batch,
        batch_idx=0,
        epoch=0,
        auxiliary_output={"obs": auxiliary},
    )

    kwargs = callback.plot_fn.call_args.kwargs
    torch.testing.assert_close(torch.as_tensor(kwargs["y_pred"]), torch.zeros(3, 2))
    torch.testing.assert_close(torch.as_tensor(kwargs["auxiliary"]), torch.full((3, 2), -3.0))


# ---- Reference input of the spatial downscaler ----


def _make_pl_module_spatial_downscaler() -> MagicMock:
    """Mock pl_module for a spatial downscaler that predicts the diagnostics a and b of dataset ``data``."""
    pl_module = MagicMock()
    pl_module.local_rank = 0
    pl_module.grid_dim = -2
    pl_module.task = SpatialDownscaler(offsets=["0H", "6H"])
    pl_module.plot_adapter = pl_module.task._plot_adapter
    pl_module.model_comm_group = None
    pl_module.preprocess_targets = lambda batch: batch
    pl_module._grid_shard_sizes = MethodType(BaseTrainingModule._grid_shard_sizes, pl_module)
    pl_module.model.model.target_datasets = ["data"]

    data_indices = MagicMock()
    data_indices.data.output.full = slice(None)
    data_indices.model.output.name_to_index = {"a": 0, "b": 1}
    # a and b are outputs only: no input panel unless the model has a reference for them.
    data_indices.data.input.todict.return_value = {"name_to_index": {"f": 0, "a": 1, "b": 2}, "diagnostic": [1, 2]}
    pl_module.data_indices = {"data": data_indices}
    pl_module.model.graph_data = {"data": MagicMock()}
    pl_module.output_mask = {"data": NoOutputMask()}
    return pl_module


def _reference_view(tensor: torch.Tensor, variables: list[str]) -> Source:
    """A ``(batch, time, ensemble, grid, variables)`` reference with the given variable names."""
    return build_batch(
        values={"data": tensor},
        coordinates={"data": torch.zeros(tensor.shape[3], 2)},
        layouts={"data": TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)},
        variables={"data": variables},
        statistics={"data": {}},
    )["data"]


def test_process_plot_input_lays_out_the_reference_like_the_outputs() -> None:
    callback = _sample_plot(sample_idx=1, parameters=["a", "b"], dataset_names=["data"])
    pl_module = _make_pl_module_spatial_downscaler()
    # The reference names its variables in its own order and may hold variables that are no outputs.
    reference = torch.randn(2, 2, 3, 20, 3)
    view = _reference_view(reference, ["z", "a", "q"])

    plot_input, with_reference = callback.process_plot_input(pl_module, "data", view)

    assert with_reference == {"a"}
    assert plot_input.shape == (2, 1, 20, 2)
    # Sample 1, first ensemble member; b has no reference.
    np.testing.assert_array_equal(plot_input[..., 0], reference[1, :, :1, :, 1].numpy())
    assert np.isnan(plot_input[..., 1]).all()


def test_batch_output_plot_shows_the_reference_as_input_of_each_snapshot() -> None:
    callback = _sample_plot(sample_idx=0, parameters=["a", "b"], dataset_names=["data"])
    callback.plot_fn = MagicMock(return_value=None)
    callback.post_processors = {"data": _identity_post_processor()}
    pl_module = _make_pl_module_spatial_downscaler()

    batch_size, nlatlon = 2, 20
    batch = _make_gridded_batch(torch.randn(batch_size, 2, 1, nlatlon, 2))
    outputs = _step_output([{"data": torch.randn(batch_size, 2, 1, nlatlon, 2)}])
    reference = torch.randn(batch_size, 2, 1, nlatlon, 1)

    callback._plot(
        MagicMock(),
        pl_module,
        ["data"],
        outputs,
        batch,
        batch_idx=0,
        epoch=0,
        plot_input={"data": _reference_view(reference, ["a"])},
    )

    calls = callback.plot_fn.call_args_list
    assert len(calls) == 2
    for step, call in enumerate(calls):
        np.testing.assert_array_equal(call.kwargs["x"][:, 0], reference[0, step, 0, :, 0].numpy())
        np.testing.assert_array_equal(call.kwargs["y_true"], batch["data"].values[0, step, 0].numpy())
        # a has a reference, so it gets the input and tendency panels; b stays an output only.
        assert call.kwargs["parameters"] == {0: ("a", False), 1: ("b", True)}


def test_gridded_auxiliary_output_is_not_bounded_like_a_prediction() -> None:
    """The noised target is shown as it is; only the prediction is bounded."""
    callback = _sample_plot(sample_idx=0, parameters=["a", "b"], dataset_names=["data"])
    callback.plot_fn = MagicMock(return_value=None)
    callback.post_processors = {"data": _BoundingProcessor()}
    pl_module = _make_pl_module_spatial_downscaler()
    batch_size, nlatlon = 2, 20
    batch = _make_gridded_batch(torch.randn(batch_size, 2, 1, nlatlon, 2))
    outputs = _step_output([{"data": torch.full((batch_size, 2, 1, nlatlon, 2), -2.0)}])
    auxiliary = _pred_view(torch.full((batch_size, 2, 1, nlatlon, 2), -3.0))

    callback._plot(
        MagicMock(),
        pl_module,
        ["data"],
        outputs,
        batch,
        batch_idx=0,
        epoch=0,
        auxiliary_output={"data": auxiliary},
    )

    calls = callback.plot_fn.call_args_list
    assert len(calls) == 2
    for call in calls:
        np.testing.assert_array_equal(call.kwargs["y_pred"], np.zeros((nlatlon, 2)))
        np.testing.assert_array_equal(call.kwargs["auxiliary"], np.full((nlatlon, 2), -3.0))


def test_batch_output_plot_gathers_the_reference_without_auxiliary_output() -> None:
    """Histogram and spectrum plots take no auxiliary output but do take the reference."""
    callback = _histogram_plot(sample_idx=0, parameters=["a", "b"], dataset_names=["data"])
    pl_module = _make_pl_module_spatial_downscaler()
    pl_module.model.post_processors = {"data": _IdentityProcessor()}
    reference = {"data": _reference_view(torch.randn(2, 2, 1, 20, 1), ["a"])}
    output = _step_output(
        [{"data": torch.zeros(2, 2, 1, 20, 2)}],
        plot_kwargs={"plot_input": reference, "auxiliary_output": {"data": _pred_view(torch.ones(2, 2, 1, 20, 2))}},
    )
    trainer = MagicMock()
    trainer.current_epoch = 0
    callback.plot = MagicMock()

    callback.on_validation_batch_end(trainer, pl_module, output, _make_gridded_batch(torch.randn(2, 2, 1, 20, 2)), 0)

    kwargs = callback.plot.call_args.kwargs
    assert "auxiliary_output" not in kwargs
    torch.testing.assert_close(kwargs["plot_input"]["data"].values, reference["data"].values)


def test_batch_output_plot_leaves_out_the_reference_its_adapter_does_not_show() -> None:
    """A forecaster plots its own inputs, so the reference of a tendency model is not gathered for it."""
    callback = _histogram_plot(sample_idx=0, parameters=["a"], dataset_names=["data"])
    pl_module = _make_pl_module_forecaster(validation_rollout=1, nlatlon=20)
    pl_module.model.post_processors = {"data": _IdentityProcessor()}
    reference = MagicMock(spec=Source)
    output = _step_output([{"data": torch.zeros(2, 1, 1, 20, 3)}], plot_kwargs={"plot_input": {"data": reference}})
    trainer = MagicMock()
    trainer.current_epoch = 0
    callback.plot = MagicMock()

    callback.on_validation_batch_end(trainer, pl_module, output, _make_gridded_batch(torch.randn(2, 3, 1, 20, 3)), 0)

    assert "plot_input" not in callback.plot.call_args.kwargs
    reference.allgather.assert_not_called()


def test_per_batch_plot_rejects_datasets_the_model_does_not_predict() -> None:
    callback = _sample_plot(sample_idx=0, parameters=["a"], dataset_names=["lres", "data"])
    pl_module = _make_pl_module_spatial_downscaler()
    trainer = MagicMock()
    trainer.strategy.read_group_size = 1

    with pytest.raises(ValueError, match=r"set to plot \['lres'\], which the model does not predict"):
        callback.on_fit_start(trainer, pl_module)


def _make_sparse_window_batch(window_sizes: list[int], *, dataset_name: str = "obs", num_vars: int = 2) -> Batch:
    """Wrap one sparse sample whose observations hold the position of their time window."""
    data = torch.cat(
        [torch.full((size, num_vars), float(window)) for window, size in enumerate(window_sizes)],
    )
    num_points = sum(window_sizes)
    coordinates = torch.stack([torch.linspace(0.0, 0.4, num_points), torch.linspace(1.0, 1.4, num_points)], dim=-1)
    starts = np.cumsum([0, *window_sizes]).tolist()
    boundaries = [tuple(slice(start, stop) for start, stop in itertools.pairwise(starts))]
    return build_batch(
        values={dataset_name: [data]},
        coordinates={dataset_name: [coordinates]},
        boundaries={dataset_name: boundaries},
        timedeltas={dataset_name: [torch.zeros(num_points)]},
        layouts={dataset_name: TensorLayout(grid=0, variables=1)},
        variables={dataset_name: [chr(ord("a") + i) for i in range(num_vars)]},
        statistics={dataset_name: {}},
    )


def test_batch_output_plot_sparse_temporal_downscaler_one_figure_per_output_time() -> None:
    """Temporal downscaler obs figures each show one output time, next to the first input window."""
    callback = _sample_plot(
        sample_idx=0,
        parameters=["a", "b"],
        accumulation_levels_plot=[0.5],
        dataset_names=["obs"],
    )
    callback.post_processors = {"obs": _IdentityProcessor()}
    callback.plot_fn = MagicMock(return_value=MagicMock())
    callback._output_figure = MagicMock()

    pl_module = _make_pl_module_temporal_downscaler()
    # Batch times 0H, 2H, 4H, 6H: inputs at 0H and 6H, outputs at 2H and 4H.
    pl_module.task = TemporalDownscaler(input_timestep="6H", output_timestep="2H")
    pl_module.plot_adapter = pl_module.task._plot_adapter
    data_indices = MagicMock()
    data_indices.data.output.full = slice(None)
    data_indices.data.input.todict.return_value = {"name_to_index": {"a": 0, "b": 1}, "diagnostic": []}
    data_indices.model.output.name_to_index = {"a": 0, "b": 1}
    pl_module.data_indices = {"obs": data_indices}

    window_sizes = [2, 3, 4, 5]
    batch = _make_sparse_window_batch(window_sizes)
    # The prediction sits at the target observations; each output time holds 100 plus its output step.
    target_view = batch["obs"].select_time([1, 2])
    pred_values = torch.cat([torch.full((3, 2), 100.0), torch.full((4, 2), 101.0)])
    prediction = target_view.clone(values=[pred_values])
    output = _step_output([{"obs": prediction}])
    trainer = MagicMock()
    trainer.logger = MagicMock()

    callback._plot(trainer, pl_module, ["obs"], output, batch, batch_idx=0, epoch=0)

    assert callback.plot_fn.call_count == 2
    for output_step, call in enumerate(callback.plot_fn.call_args_list):
        kwargs = call.kwargs
        target_window = output_step + 1
        np.testing.assert_array_equal(kwargs["x"], np.zeros((window_sizes[0], 2)))
        np.testing.assert_array_equal(kwargs["y_true"], np.full((window_sizes[target_window], 2), target_window))
        np.testing.assert_array_equal(kwargs["y_pred"], np.full((window_sizes[target_window], 2), 100 + output_step))
        assert kwargs["output_latlons"].shape == (window_sizes[target_window], 2)
    tags = [call.kwargs["tag"] for call in callback._output_figure.call_args_list]
    assert tags == ["pred_val_sample_obs_istep01_batch0000_rank0", "pred_val_sample_obs_istep02_batch0000_rank0"]


def test_per_batch_plot_skips_datasets_missing_from_batch():
    """A domain-homogeneous batch only plots the configured datasets it contains."""
    callback = _sample_plot(
        sample_idx=0,
        parameters=["a", "b"],
        accumulation_levels_plot=[0.5],
        dataset_names=["data", "data_2"],
    )

    batch_size, n_ens, nlatlon, nvar = 2, 1, 20, 2
    pl_module = _make_pl_module_forecaster(validation_rollout=1, nlatlon=nlatlon)
    pl_module.allgather_batch = lambda tensor, _grid_shard_sizes: tensor
    # Like the module, only know the shard sizes of the datasets in the batch.
    pl_module.grid_shard_sizes = {"data_2": None}
    pl_module.model.post_processors = {"data": _IdentityProcessor(), "data_2": _IdentityProcessor()}

    batch = _make_gridded_batch(torch.randn(batch_size, 3, n_ens, nlatlon, nvar), dataset_name="data_2")
    output = _step_output([{"data_2": torch.zeros(batch_size, 1, n_ens, nlatlon, nvar)}])
    trainer = MagicMock()
    trainer.current_epoch = 0

    callback.plot = MagicMock()
    callback.on_validation_batch_end(trainer, pl_module, output, batch, batch_idx=0)

    assert callback.plot.call_args.args[2] == ["data_2"]


def test_process_time_interpolator_output_shapes():
    """BasePlotAdditionalMetrics.process: time-interpolator task yields expected shapes."""
    callback = _sample_plot(
        sample_idx=0,
        parameters=["a", "b"],
        accumulation_levels_plot=[0.5],
        dataset_names=["data"],
    )
    batch_size, n_ens, nlatlon, nvar = 2, 1, 50, 3

    pl_module = _make_pl_module_temporal_downscaler(nlatlon=nlatlon)

    total_targets = pl_module.task.num_output_timesteps  # no n_step_output factor for temporal downscaler
    n_time = 1 + total_targets + 1  # 4 time steps in the batch

    batch = _make_gridded_batch(torch.randn(batch_size, n_time, n_ens, nlatlon, nvar))
    outputs = _step_output(
        [
            {"data": torch.randn(batch_size, 1, n_ens, nlatlon, nvar)},
            {"data": torch.randn(batch_size, 1, n_ens, nlatlon, nvar)},
        ],
    )
    callback.post_processors = {"data": _identity_post_processor()}

    _, data, output_tensor = callback.process(pl_module, "data", outputs, batch)

    assert data.shape == (1 + total_targets + 1, n_ens, nlatlon, nvar), data.shape
    assert output_tensor.shape == (pl_module.task.num_output_timesteps, 1, n_ens, nlatlon, nvar), output_tensor.shape


def test_process_temporal_downscaler_multi_out_squeeze():
    """BasePlotAdditionalMetrics.process: temporal downscaler multi-out (ndim=5, shape[0]=1) squeezes to 4D."""
    callback = _sample_plot(
        sample_idx=0,
        parameters=["a"],
        accumulation_levels_plot=[0.5],
        dataset_names=["data"],
    )
    batch_size, nlatlon, nvar = 2, 50, 3

    pl_module = _make_pl_module_temporal_downscaler(nlatlon=nlatlon)

    sample_idx = 10
    batch = _make_gridded_batch(torch.randn(batch_size, sample_idx, 1, nlatlon, nvar))
    # Simulate multi-out: each output (1, 1, 1, nlatlon, nvar) so cat gives (2, 1, 1, nlatlon, nvar);
    # after squeeze(0) we get (2, 1, nlatlon, nvar)
    outputs = _step_output(
        [
            {"data": torch.randn(batch_size, 1, 1, nlatlon, nvar)},
            {"data": torch.randn(batch_size, 1, 1, nlatlon, nvar)},
        ],
    )
    callback.post_processors = {"data": _identity_post_processor()}

    _, _, output_tensor = callback.process(pl_module, "data", outputs, batch)

    # output_tensor: (num_output_timesteps, 1, n_ens, nlatlon, nvar) - 5D
    assert output_tensor.ndim == 5, output_tensor.shape
    assert output_tensor.shape == (pl_module.task.num_output_timesteps, 1, 1, nlatlon, nvar), output_tensor.shape


# ---- LossCurvePlot ----


def test_plot_loss_sort_and_color_by_parameter_group_small_list():
    """sort_and_color_by_parameter_group: <=15 params returns identity sort and correct output shapes."""
    from anemoi.training.diagnostics.evaluation.plotting.loss import sort_and_color_by_parameter_group

    parameter_names = ["t2m", "tp", "u10", "v10"]
    sort_idx, colors, xticks, legend_patches = sort_and_color_by_parameter_group(parameter_names, {})

    assert sort_idx.shape == (len(parameter_names),)
    assert np.array_equal(sort_idx, np.arange(len(parameter_names)))
    assert len(colors) == len(parameter_names)
    assert isinstance(xticks, dict)
    assert len(legend_patches) >= 1
    # One patch per unique "group" (here each param is its own group for <=15)
    assert len(legend_patches) == len(parameter_names)


def test_plot_loss_sort_and_color_by_parameter_group_with_groups():
    """sort_and_color_by_parameter_group: with parameter_groups and >15 params returns grouped sort."""
    from anemoi.training.diagnostics.evaluation.plotting.loss import sort_and_color_by_parameter_group

    parameter_groups = {
        "pressure": ["tp", "sp"] + [f"p{i}" for i in range(6)],
        "wind": ["u10", "v10"] + [f"w{i}" for i in range(6)],
    }
    # >15 parameters to trigger the grouping branch (<=15 keeps each param as its own group)
    parameter_names = ["tp", "sp", "p0", "p1", "p2", "p3", "p4", "p5", "u10", "v10", "w0", "w1", "w2", "w3", "w4", "w5"]
    sort_idx, colors, xticks, legend_patches = sort_and_color_by_parameter_group(parameter_names, parameter_groups)

    assert sort_idx.shape == (len(parameter_names),)
    assert len(colors) == len(parameter_names)
    assert isinstance(xticks, dict)
    assert len(legend_patches) == 2  # pressure and wind


def test_plot_loss_temporal_downscaler():
    """LossCurvePlot._plot uses output_times=1 only one figure is produced."""
    from unittest.mock import patch

    callback = LossCurvePlot(parameter_groups={}, dataset_names=["data"])
    callback.latlons = {}

    nvar = 3
    trainer = MagicMock()
    trainer.logger = MagicMock()
    pl_module = MagicMock()
    pl_module.task = TemporalDownscaler(input_timestep="6H", output_timestep="3H", output_left_boundary=True)
    pl_module.n_step_input = pl_module.task.num_input_timesteps
    pl_module.n_step_output = pl_module.task.num_output_timesteps
    pl_module.plot_adapter = pl_module.task._plot_adapter
    pl_module.local_rank = 0
    pl_module.preprocess_targets = lambda batch: batch
    pl_module.data_indices = {"data": MagicMock()}
    pl_module.data_indices["data"].model.output.name_to_index = {"a": 0, "b": 1, "c": 2}
    pl_module.data_indices["data"].data.output.full = torch.arange(nvar)
    pl_module.model.metadata = {"dataset": {"variables_metadata": None}}
    batch_size, nlatlon = 2, 10
    n_time = 4
    batch = _make_gridded_batch(torch.randn(batch_size, n_time, 1, nlatlon, nvar))
    outputs = _step_output(
        [{"data": torch.randn(batch_size, 1, 1, nlatlon, nvar)}],
    )
    # get_targets returns (target, target_template, target_forcing); the callback keeps the target Source.
    target_batch = _make_gridded_batch(torch.randn(batch_size, 1, 1, nlatlon, nvar))
    pl_module.task.get_targets = MagicMock(return_value=(target_batch, None, None))
    pl_module.task.get_metric_name = MagicMock(return_value="")
    # The loss value is irrelevant here (we assert on the figure count); return a plain tensor
    # so ``reduce_to_last_dim`` yields a per-variable vector.
    callback.loss = {"data": MagicMock(return_value=torch.randn(batch_size, 1, 1, nlatlon, nvar))}

    with (
        patch.object(callback, "_output_figure") as mock_output_figure,
        patch(
            "anemoi.training.diagnostics.evaluation.plotting.loss.argsort_variablename_variablelevel",
            return_value=np.arange(nvar),
        ),
        patch("anemoi.training.diagnostics.evaluation.plotting.loss.plot_loss", return_value=MagicMock()),
    ):
        callback._plot(
            trainer,
            pl_module,
            ["data"],
            outputs,
            batch,
            batch_idx=0,
            epoch=0,
        )
        # Non-forecaster forces output_times=1, so only one rollout step -> one figure
        assert mock_output_figure.call_count == 1


def test_plot_loss_single_step_transport():
    """LossCurvePlot._plot with a one-step transport model produces one figure."""
    from unittest.mock import patch

    callback = LossCurvePlot(parameter_groups={}, dataset_names=["data"])
    callback.latlons = {}

    nvar = 3
    n_step_input = 1
    n_step_output = 1
    trainer = MagicMock()
    trainer.logger = MagicMock()
    pl_module = MagicMock()
    pl_module.n_step_input = n_step_input
    pl_module.n_step_output = n_step_output
    pl_module.local_rank = 0
    pl_module.preprocess_targets = lambda batch: batch
    pl_module.plot_adapter = MagicMock()
    pl_module.plot_adapter.loss_plot_times = 1
    pl_module.plot_adapter.get_loss_plot_batch_start = lambda r: n_step_input + r * n_step_output
    pl_module.data_indices = {"data": MagicMock()}
    pl_module.data_indices["data"].model.output.name_to_index = {"a": 0, "b": 1, "c": 2}
    pl_module.data_indices["data"].data.output.full = torch.arange(nvar)
    pl_module.model.metadata = {"dataset": {"variables_metadata": None}}
    batch_size, nlatlon = 2, 10
    n_time = n_step_input + n_step_output + 1
    batch = _make_gridded_batch(torch.randn(batch_size, n_time, 1, nlatlon, nvar))
    # Single output (no rollout)
    outputs = _step_output(
        [{"data": torch.randn(batch_size, n_step_output, 1, nlatlon, nvar)}],
    )
    target_batch = _make_gridded_batch(torch.randn(batch_size, n_step_output, 1, nlatlon, nvar))
    callback.loss = {"data": MagicMock(return_value=torch.randn(batch_size, n_step_output, 1, nlatlon, nvar))}
    pl_module.task.steps.return_value = [{}]
    pl_module.task.get_targets.return_value = (target_batch, None, None)
    pl_module.task.get_metric_name.return_value = ""

    with (
        patch.object(callback, "_output_figure") as mock_output_figure,
        patch(
            "anemoi.training.diagnostics.evaluation.plotting.loss.argsort_variablename_variablelevel",
            return_value=np.arange(nvar),
        ),
        patch("anemoi.training.diagnostics.evaluation.plotting.loss.plot_loss", return_value=MagicMock()),
    ):
        callback._plot(
            trainer,
            pl_module,
            ["data"],
            outputs,
            batch,
            batch_idx=0,
            epoch=0,
        )
        # One-step transport models have output_times=1, so one figure.
        assert mock_output_figure.call_count == 1


def test_plot_loss_forecaster():
    """LossCurvePlot._plot uses one figure per rollout step."""
    from unittest.mock import patch

    callback = LossCurvePlot(parameter_groups={}, dataset_names=["data"])
    callback.latlons = {}

    nvar = 3
    output_times = 3
    n_step_input = 1
    n_step_output = 1
    trainer = MagicMock()
    trainer.logger = MagicMock()
    pl_module = MagicMock()
    pl_module.n_step_input = n_step_input
    pl_module.n_step_output = n_step_output
    pl_module.local_rank = 0
    pl_module.preprocess_targets = lambda batch: batch
    pl_module.plot_adapter = MagicMock()
    pl_module.plot_adapter.loss_plot_times = output_times
    pl_module.plot_adapter.get_loss_plot_batch_start = lambda r: n_step_input + r * n_step_output
    pl_module.data_indices = {"data": MagicMock()}
    pl_module.data_indices["data"].model.output.name_to_index = {"a": 0, "b": 1, "c": 2}
    pl_module.data_indices["data"].data.output.full = torch.arange(nvar)
    pl_module.model.metadata = {"dataset": {"variables_metadata": None}}
    batch_size, nlatlon = 2, 10
    # Batch needs at least n_step_input + output_times * n_step_output time steps
    n_time = n_step_input + output_times * n_step_output + 1
    batch = _make_gridded_batch(torch.randn(batch_size, n_time, 1, nlatlon, nvar))
    # One prediction per rollout step
    outputs = _step_output(
        [{"data": torch.randn(batch_size, n_step_output, 1, nlatlon, nvar)} for _ in range(output_times)],
    )
    target_batch = _make_gridded_batch(torch.randn(batch_size, n_step_output, 1, nlatlon, nvar))
    callback.loss = {"data": MagicMock(return_value=torch.randn(batch_size, n_step_output, 1, nlatlon, nvar))}
    pl_module.task.steps.return_value = [{"rollout_step": i} for i in range(output_times)]
    pl_module.task.get_targets.return_value = (target_batch, None, None)
    pl_module.task.get_metric_name.return_value = ""

    with (
        patch.object(callback, "_output_figure") as mock_output_figure,
        patch(
            "anemoi.training.diagnostics.evaluation.plotting.loss.argsort_variablename_variablelevel",
            return_value=np.arange(nvar),
        ),
        patch("anemoi.training.diagnostics.evaluation.plotting.loss.plot_loss", return_value=MagicMock()),
    ):
        callback._plot(
            trainer,
            pl_module,
            ["data"],
            outputs,
            batch,
            batch_idx=0,
            epoch=0,
        )
        # Forecaster keeps output_times, so one figure per rollout step
        assert mock_output_figure.call_count == output_times


# ---- PlotSpectrum ----


def test_plot_spectrum_temporal_downscaler():
    """PlotSpectrum._plot produces one figure per output_times for temporal downscaler."""
    from unittest.mock import patch

    callback = _spectrum_plot(
        sample_idx=0,
        parameters=["a", "b"],
        dataset_names=["data"],
    )
    nvar = 2
    nlatlon = 20
    pl_module = _make_pl_module_temporal_downscaler(nlatlon=nlatlon)

    callback.post_processors = {"data": _identity_post_processor()}
    callback.latlons = {"data": np.zeros((nlatlon, 2))}
    batch = _make_gridded_batch(torch.randn(2, 10, 1, nlatlon, nvar))
    outputs = _step_output(
        [
            {"data": torch.randn(2, 1, 1, nlatlon, nvar)},
            {"data": torch.randn(2, 1, 1, nlatlon, nvar)},
        ],
    )
    trainer = MagicMock()
    trainer.logger = MagicMock()

    with (
        patch.object(callback, "_output_figure") as mock_output_figure,
        patch("anemoi.training.diagnostics.evaluation.plotting.spectrum.plot_power_spectrum", return_value=MagicMock()),
    ):
        callback._plot(
            trainer,
            pl_module,
            ["data"],
            outputs,
            batch,
            batch_idx=0,
            epoch=0,
        )
        assert mock_output_figure.call_count == pl_module.task.num_output_timesteps


def test_plot_spectrum_forecaster():
    """PlotSpectrum._plot produces one figure per (rollout_step, out_step) for forecaster."""
    from unittest.mock import patch

    callback = _spectrum_plot(
        sample_idx=0,
        parameters=["a", "b"],
        dataset_names=["data"],
    )
    rollout_steps = 2
    n_step_output = 1
    nvar = 2
    nlatlon = 20
    pl_module = _make_pl_module_forecaster(
        n_step_output=n_step_output,
        validation_rollout=rollout_steps,
        nlatlon=nlatlon,
    )
    callback.post_processors = {"data": _identity_post_processor()}
    callback.latlons = {"data": np.zeros((nlatlon, 2))}
    sample_idx = 10
    batch = _make_gridded_batch(torch.randn(2, sample_idx, 1, nlatlon, nvar))
    outputs = _step_output(
        [{"data": torch.randn(2, n_step_output, 1, nlatlon, nvar)} for _ in range(rollout_steps)],
    )
    trainer = MagicMock()
    trainer.logger = MagicMock()

    with (
        patch.object(callback, "_output_figure") as mock_output_figure,
        patch("anemoi.training.diagnostics.evaluation.plotting.spectrum.plot_power_spectrum", return_value=MagicMock()),
    ):
        callback._plot(
            trainer,
            pl_module,
            ["data"],
            outputs,
            batch,
            batch_idx=0,
            epoch=0,
        )
        # Forecaster branch: rollout_steps * n_step_output figures
        assert mock_output_figure.call_count == rollout_steps * n_step_output


# ---- PlotHistogram ----


def test_plot_histogram_temporal_downscaler():
    """PlotHistogram._plot produces one figure per output_times for temporal downscaler."""
    from unittest.mock import patch

    callback = _histogram_plot(
        sample_idx=0,
        parameters=["a", "b"],
        dataset_names=["data"],
    )
    nvar = 2
    nlatlon = 20
    pl_module = _make_pl_module_temporal_downscaler(nlatlon=nlatlon)

    callback.post_processors = {"data": _identity_post_processor()}
    callback.latlons = {"data": np.zeros((nlatlon, 2))}
    batch = _make_gridded_batch(torch.randn(2, 10, 1, nlatlon, nvar))
    outputs = _step_output(
        [
            {"data": torch.randn(2, 1, 1, nlatlon, nvar)},
            {"data": torch.randn(2, 1, 1, nlatlon, nvar)},
        ],
    )
    trainer = MagicMock()
    trainer.logger = MagicMock()

    with (
        patch.object(callback, "_output_figure") as mock_output_figure,
        patch("anemoi.training.diagnostics.evaluation.plotting.histogram.plot_histogram", return_value=MagicMock()),
    ):
        callback._plot(
            trainer,
            pl_module,
            ["data"],
            outputs,
            batch,
            batch_idx=0,
            epoch=0,
        )
        assert mock_output_figure.call_count == pl_module.task.num_output_timesteps


def test_plot_histogram_forecaster():
    """PlotHistogram._plot produces one figure per (rollout_step, out_step) for forecaster."""
    from unittest.mock import patch

    callback = _histogram_plot(
        sample_idx=0,
        parameters=["a", "b"],
        dataset_names=["data"],
    )
    validation_rollout = 2
    n_step_output = 1
    nvar = 2
    nlatlon = 20
    pl_module = _make_pl_module_forecaster(
        validation_rollout=validation_rollout,
        n_step_output=n_step_output,
        nlatlon=nlatlon,
    )
    callback.post_processors = {"data": _identity_post_processor()}
    callback.latlons = {"data": np.zeros((nlatlon, 2))}
    sample_idx = 10
    batch = _make_gridded_batch(torch.randn(2, sample_idx, 1, nlatlon, nvar))
    outputs = _step_output(
        [{"data": torch.randn(2, n_step_output, 1, nlatlon, nvar)} for _ in range(validation_rollout)],
    )
    trainer = MagicMock()
    trainer.logger = MagicMock()

    with (
        patch.object(callback, "_output_figure") as mock_output_figure,
        patch("anemoi.training.diagnostics.evaluation.plotting.histogram.plot_histogram", return_value=MagicMock()),
    ):
        callback._plot(
            trainer,
            pl_module,
            ["data"],
            outputs,
            batch,
            batch_idx=0,
            epoch=0,
        )
        assert mock_output_figure.call_count == validation_rollout * n_step_output


# ---- Plot functions (diagnostics.plots) return a figure ----


def skip_missing_pyshtools():
    """Skip tests if pyshtools is not installed (required for power spectrum plots)."""
    try:
        import pyshtools  # noqa: F401
    except ImportError:
        return pytest.mark.skip(reason="pyshtools not installed")
    else:
        return lambda f: f


def test_plots_plot_loss_returns_figure():
    """plot_loss returns a Figure and runs without error."""
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    from anemoi.training.diagnostics.evaluation.plotting.loss import plot_loss

    x = np.array([0.1, 0.2, 0.15, 0.25])
    colors = np.array(["C0", "C1", "C2", "C3"])
    xticks = {"a": 0, "b": 1, "c": 2, "d": 3}
    legend_patches = [mpatches.Patch(color="C0", label="a"), mpatches.Patch(color="C1", label="b")]

    fig = plot_loss(x, colors, xticks=xticks, legend_patches=legend_patches)

    assert fig is not None
    assert hasattr(fig, "savefig")
    fig.clear()
    plt.close(fig)


def test_plots_plot_histogram_returns_figure():
    """plot_histogram returns a Figure and runs without error."""
    import matplotlib.pyplot as plt

    from anemoi.training.diagnostics.evaluation.plotting.histogram import plot_histogram

    # parameters: variable_idx -> (variable_name, diagnostic_only)
    parameters = {0: ("t2m", False), 1: ("tp", True)}
    nlatlon, nvar = 12, 2
    rng = np.random.default_rng()
    x = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_true = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_pred = rng.standard_normal((nlatlon, nvar)).astype(np.float64)

    fig = plot_histogram(
        parameters,
        x,
        y_true,
        y_pred,
        precip_and_related_fields=["tp"],
        log_scale=False,
    )

    assert fig is not None
    assert hasattr(fig, "savefig")
    fig.clear()
    plt.close(fig)


@skip_missing_pyshtools()
def test_plots_plot_power_spectrum_returns_figure():
    """plot_power_spectrum returns a Figure and runs without error."""
    import matplotlib.pyplot as plt

    from anemoi.training.diagnostics.evaluation.plotting.spectrum import plot_power_spectrum

    # parameters: variable_idx -> (variable_name, diagnostic_only)
    parameters = {0: ("t2m", False), 1: ("tp", True)}
    nvar = 2
    # Use a 2D grid of points
    lat = np.linspace(50, 55, 4)
    lon = np.linspace(0, 5, 4)
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    latlons = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=1)
    nlatlon = latlons.shape[0]
    rng = np.random.default_rng()
    x = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_true = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_pred = rng.standard_normal((nlatlon, nvar)).astype(np.float64)

    fig = plot_power_spectrum(parameters, latlons, x, y_true, y_pred, min_delta=0.01)

    assert fig is not None
    assert hasattr(fig, "savefig")
    fig.clear()
    plt.close(fig)


def test_plots_plot_predicted_multilevel_flat_sample_returns_figure():
    """plot_predicted_multilevel_flat_sample returns a Figure and runs without error."""
    import matplotlib.pyplot as plt

    from anemoi.training.diagnostics.evaluation.plotting.sample import plot_predicted_multilevel_flat_sample

    parameters = {0: ("t2m", True), 1: ("tp", False)}
    n_plots_per_sample = 6
    nlatlon, nvar = 12, 2
    latlons = np.stack(
        [np.linspace(50, 55, nlatlon), np.linspace(0, 5, nlatlon)],
        axis=1,
    )
    rng = np.random.default_rng()
    x = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_true = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_pred = rng.standard_normal((nlatlon, nvar)).astype(np.float64)

    fig = plot_predicted_multilevel_flat_sample(
        parameters,
        n_plots_per_sample,
        latlons,
        0.5,
        x,
        y_true,
        y_pred,
        datashader=False,
    )

    assert fig is not None
    assert hasattr(fig, "savefig")
    fig.clear()
    plt.close(fig)


def test_plots_plot_predicted_multilevel_flat_sample_accepts_auxiliary_panel():
    """plot_predicted_multilevel_flat_sample can add the corrupted-target panel."""
    import matplotlib.pyplot as plt

    from anemoi.training.diagnostics.evaluation.plotting.sample import plot_predicted_multilevel_flat_sample

    parameters = {0: ("t2m", False), 1: ("tp", True)}
    nlatlon, nvar = 12, 2
    latlons = np.stack(
        [np.linspace(50, 55, nlatlon), np.linspace(0, 5, nlatlon)],
        axis=1,
    )
    rng = np.random.default_rng()
    x = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_true = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_pred = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    auxiliary = rng.standard_normal((nlatlon, nvar)).astype(np.float64)

    fig = plot_predicted_multilevel_flat_sample(
        parameters,
        7,
        latlons,
        0.5,
        x,
        y_true,
        y_pred,
        auxiliary=auxiliary,
        auxiliary_label="noisy targets",
        datashader=False,
    )

    assert fig is not None
    plot_titles = [ax.get_title() for ax in fig.axes]
    assert any(title == "t2m noisy targets" for title in plot_titles)
    assert any(title == "tp noisy targets" for title in plot_titles)
    assert "tp increment [pred - input]" not in plot_titles
    assert "tp persist err" not in plot_titles
    fig.clear()
    plt.close(fig)


@pytest.mark.parametrize("nens", [1, 4])
def test_plots_plot_predicted_ensemble_allocates_four_fixed_panels_plus_members(nens):
    """plot_predicted_ensemble gives each variable 4 fixed panels plus one per member."""
    import matplotlib.pyplot as plt

    from anemoi.training.diagnostics.evaluation.plotting.ensemble import plot_predicted_ensemble

    parameters = {0: ("t2m", False), 1: ("tp", True)}
    nlatlon, nvar = 12, 2
    latlons = np.stack(
        [np.linspace(50, 55, nlatlon), np.linspace(0, 5, nlatlon)],
        axis=1,
    )
    rng = np.random.default_rng(0)
    y_true = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_pred = rng.standard_normal((nens, nlatlon, nvar)).astype(np.float64)

    fig = plot_predicted_ensemble(
        parameters,
        latlons,
        [0.5],
        y_true,
        y_pred,
        datashader=False,
    )

    # colorbar axes carry no title, so titled axes == plotted panels
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert len(titles) == nvar * (nens + 4)
    for vname in ("t2m", "tp"):
        for suffix in ("target", "pred mean", "ens mean err", "ens sd"):
            assert f"{vname} {suffix}" in titles
        for i_ens in range(nens):
            assert f"{vname}_{i_ens + 1} - mean" in titles
    fig.clear()
    plt.close(fig)


# Ensemble plot tests


NUM_FIXED_CALLBACKS = 3  # ParentUUIDCallback, CheckVariableOrder, RegisterMigrations

default_config = """
diagnostics:
  callbacks: []

  plot:
    enabled: False
    callbacks: []

  debug:
    # this will detect and trace back NaNs / Infs etc. but will slow down training
    anomaly_detection: False

  enable_checkpointing: False
  checkpoint:

  log: {}
"""


# Ensemble adapter tests
def test_ensemble_plot_adapter_is_ensemble():
    """Test EnsemblePlotAdapterWrapper.is_ensemble property."""
    task = MagicMock()
    inner = ForecasterPlotAdapter(task)
    adapter = EnsemblePlotAdapterWrapper(inner)
    assert adapter.is_ensemble is True
    assert inner.is_ensemble is False


def test_ensemble_plot_adapter_select_members():
    """Test EnsemblePlotAdapterWrapper.select_members method."""
    task = MagicMock()
    inner = ForecasterPlotAdapter(task)
    adapter = EnsemblePlotAdapterWrapper(inner)

    tensor = torch.randn(2, 3, 4, 100, 5)  # (batch, steps, members, grid, vars)

    # Select single member
    result = adapter.select_members(tensor, members=0)
    assert result.shape == (2, 3, 1, 100, 5)

    # Select multiple members
    result = adapter.select_members(tensor, members=[0, 2])
    assert result.shape == (2, 3, 2, 100, 5)

    # Select all members (None)
    result = adapter.select_members(tensor, members=None)
    assert result.shape == (2, 3, 4, 100, 5)
    assert torch.equal(result, tensor)


def test_ensemble_plot_adapter_prepare_loss_batch():
    """Test EnsemblePlotAdapterWrapper.prepare_loss_batch keeps ensemble shape."""
    task = MagicMock()
    inner = ForecasterPlotAdapter(task)
    adapter = EnsemblePlotAdapterWrapper(inner)

    batch = {"data": torch.randn(2, 5, 3, 100, 5)}  # (batch, time, members, grid, vars)
    result = adapter.prepare_loss_batch(batch)

    assert result["data"].shape == (2, 5, 3, 100, 5)
    assert torch.equal(result["data"], batch["data"])


def test_ensemble_plot_adapter_delegates_to_inner():
    """Test that EnsemblePlotAdapterWrapper delegates iter_plot_samples and other methods to inner."""
    task = MagicMock()
    inner = MagicMock()
    inner._task = task
    inner.get_loss_plot_batch_start.return_value = 42
    inner.prepare_plot_output_tensor.side_effect = lambda x: x

    adapter = EnsemblePlotAdapterWrapper(inner)

    assert adapter.get_loss_plot_batch_start(rollout_step=1) == 42
    inner.get_loss_plot_batch_start.assert_called_once_with(rollout_step=1)

    tensor = torch.randn(3, 4)
    adapter.prepare_plot_output_tensor(tensor)
    inner.prepare_plot_output_tensor.assert_called_once_with(tensor)

    data = np.zeros((5, 100, 10))
    output = np.zeros((3, 100, 10))
    reference = np.zeros((1, 100, 10))
    list(adapter.iter_plot_samples(data, output, input_data=reference))
    inner.iter_plot_samples.assert_called_once_with(data, output, input_data=reference)

    inner.plots_reference_input = True
    assert adapter.plots_reference_input


def test_base_adapter_select_members_is_noop():
    """Test that BasePlotAdapter.select_members is a no-op."""
    task = MagicMock()
    inner = ForecasterPlotAdapter(task)
    tensor = torch.randn(2, 3, 100, 5)

    result = inner.select_members(tensor, members=0)
    assert torch.equal(result, tensor)


def test_base_adapter_prepare_loss_batch_is_noop():
    """Test that BasePlotAdapter.prepare_loss_batch is a no-op."""
    task = MagicMock()
    inner = ForecasterPlotAdapter(task)
    batch = {"data": torch.randn(2, 5, 100, 5)}

    result = inner.prepare_loss_batch(batch)
    assert torch.equal(result["data"], batch["data"])


def test_ensemble_plot_ens_sample_instantiation():
    """Test that BatchOutputPlot with the ensemble plot_fn can be instantiated with members=None."""
    plot_ens_sample = _ens_sample_plot(
        sample_idx=0,
        parameters=["temperature", "pressure"],
        accumulation_levels_plot=[0.1, 0.5, 0.9],
        members=None,
    )
    assert plot_ens_sample is not None
    assert plot_ens_sample._members is None


@pytest.mark.parametrize("projection_kind", ["robinson", "mollweide"])
def test_sample_plot_fn_global_non_equirectangular_projection_does_not_crash(projection_kind):
    """Global data with non-equirectangular Cartopy projections must not raise.

    ValueError from set_extent (regression test for Robinson/Mollweide extent clamp).
    """
    pytest.importorskip("cartopy")
    import matplotlib.pyplot as plt

    parameters = {0: ("t2m", False)}
    nlatlon, nvar = 100, 1
    latlons = np.stack(
        [np.linspace(-90, 90, nlatlon), np.linspace(-180, 180, nlatlon)],
        axis=1,
    )
    rng = np.random.default_rng(0)
    x = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_true = rng.standard_normal((nlatlon, nvar)).astype(np.float64)
    y_pred = rng.standard_normal((nlatlon, nvar)).astype(np.float64)

    settings = MagicMock()
    settings.datashader = False
    settings.projection_kind = projection_kind
    settings.precip_and_related_fields = None
    settings.colormaps = None

    fig = sample_plot_fn(
        parameters,
        x=x,
        y_true=y_true,
        y_pred=y_pred,
        latlons=latlons,
        settings=settings,
        per_sample=6,
        accumulation_levels_plot=[0.5],
    )

    assert fig is not None
    fig.clear()
    plt.close(fig)


def test_graph_feature_plots_handle_different_feature_counts():
    # Node and edge sets can carry different numbers of learned features, e.g. two meshes with different
    # trainable sizes.
    import matplotlib as mpl

    mpl.use("Agg")
    from types import SimpleNamespace

    import torch

    from anemoi.training.diagnostics.evaluation.plotting.graph import plot_graph_edge_features
    from anemoi.training.diagnostics.evaluation.plotting.graph import plot_graph_node_features

    generator = torch.Generator().manual_seed(0)
    coordinates = {
        "hidden": torch.rand(6, 2, generator=generator),
        "mesh": torch.rand(4, 2, generator=generator),
    }
    node_figure = plot_graph_node_features(
        None,
        {"hidden": torch.rand(6, 3, generator=generator), "mesh": torch.rand(4, 1, generator=generator)},
        node_coordinates=coordinates,
    )
    titles = [ax.get_title() for ax in node_figure.axes if ax.get_title()]
    assert titles == [f"hidden trainable feature #{i}" for i in (1, 2, 3)] + ["mesh trainable feature #1"]

    def edges(num_features: int) -> SimpleNamespace:
        return SimpleNamespace(
            edge_index_base=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
            trainable=SimpleNamespace(trainable=torch.rand(4, num_features, generator=generator)),
        )

    edge_figure = plot_graph_edge_features(
        None,
        {("hidden", "mesh"): edges(2), ("mesh", "mesh"): edges(1)},
        node_coordinates=coordinates,
    )
    titles = [ax.get_title() for ax in edge_figure.axes if ax.get_title()]
    assert titles == [
        "hidden -> mesh trainable feature #1",
        "hidden -> mesh trainable feature #2",
        "mesh -> mesh trainable feature #1",
    ]
