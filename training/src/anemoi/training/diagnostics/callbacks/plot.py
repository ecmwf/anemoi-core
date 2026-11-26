# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import asyncio
import copy
import functools
import logging
import threading
import traceback
from abc import ABC
from abc import abstractmethod
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf
from pydantic import BaseModel as PydanticBaseModel
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities import rank_zero_only

from anemoi.models.data import Batch
from anemoi.models.data import Source
from anemoi.training.diagnostics.callbacks.plot_adapter import PlotStep
from anemoi.training.diagnostics.evaluation.geospatial.focus_area import build_spatial_mask
from anemoi.training.diagnostics.evaluation.plotting.graph import graph_plot_fn as _default_graph_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.loss import loss_contribution_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.loss import loss_plot_fn as _default_loss_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.model_introspection import extract_graph_inputs
from anemoi.training.diagnostics.evaluation.plotting.model_introspection import extract_loss_inputs
from anemoi.training.diagnostics.evaluation.plotting.model_introspection import extract_node_coordinates
from anemoi.training.diagnostics.evaluation.plotting.model_introspection import extract_spatial_inputs
from anemoi.training.diagnostics.evaluation.plotting.protocols import BatchOutputPlotFn
from anemoi.training.diagnostics.evaluation.plotting.protocols import GraphPlotFn
from anemoi.training.diagnostics.evaluation.plotting.protocols import LossPlotFn
from anemoi.training.diagnostics.evaluation.plotting.protocols import validate_plot_fn
from anemoi.training.diagnostics.evaluation.plotting.settings import init_plot_settings
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.utils import reduce_to_last_dim
from anemoi.training.train.corrector import apply_correctors
from anemoi.training.train.step_output import TrainingStepOutput
from anemoi.training.utils.index_space import IndexSpace

LOGGER = logging.getLogger(__name__)


class _Unset:
    """Typed sentinel for kwargs that must distinguish "not specified" from ``None``."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return "UNSET"


# Sentinel distinguishing "members not specified, use the default" from an explicit
# ``members=None`` ("select all members").
_UNSET_MEMBERS: Any = _Unset()


def _unwrap_plot_fn(plot_fn: Any) -> Any:
    """Return the underlying function of a (possibly functools.partial) plot_fn."""
    # isinstance, not hasattr(plot_fn, "func"): objects with dynamic attributes (e.g. mocks) would loop forever
    while isinstance(plot_fn, functools.partial):
        plot_fn = plot_fn.func
    return plot_fn


def _allgather_view(
    pl_module: pl.LightningModule,
    prediction: Source,
) -> Source:
    """All-gather a per-dataset prediction :class:`Source`.

    Grid-shard metadata now lives on the :class:`Source`, so the view gathers
    itself given the model communication group.
    """
    if not isinstance(prediction, Source):
        msg = (
            f"Prediction for dataset {prediction.name!r} is a raw {type(prediction).__name__}, "
            "not a Source. Grid-shard metadata now lives on the Batch/Source, "
            "so a bare tensor cannot be all-gathered. Produce a Source prediction."
        )
        raise TypeError(msg)

    return prediction.allgather(pl_module.model_comm_group)


def _is_sparse_dataset(batch: "Batch | dict", dataset_name: str) -> bool:
    """Return whether ``dataset_name`` is a tabular (observation) source.

    The gridded sample / spectrum / histogram plots assume a single lat/lon grid
    shared by the input, target and prediction panels. That does not hold for
    scattered observation datasets — each timestep has a different set of points
    and coordinates — so those datasets are skipped by the gridded plot callbacks.

    Parameters
    ----------
    batch : Batch | dict
        The (gathered) validation batch.
    dataset_name : str
        Name of the dataset to inspect.

    Returns
    -------
    bool
        ``True`` for sparse/observation datasets, ``False`` otherwise.
    """
    if isinstance(batch, Batch):
        return dataset_name in batch and batch[dataset_name].is_tabular
    return False


class PlottingSettings(PydanticBaseModel):
    """Settings for plotting callbacks, shared across all plot callbacks in a run."""

    datashader: bool = True
    projection_kind: str = "equirectangular"
    asynchronous: bool = True
    save_basedir: str | Path | None = None
    colormaps: dict | None = None
    precip_and_related_fields: list[str] | None = None
    focus_areas: dict | None = None
    dataset_names: list[str] | None = None

    @classmethod
    def from_plot_config(cls, plot_cfg: DictConfig, save_basedir: str | Path | None) -> "PlottingSettings":
        """Construct from a validated ``diagnostics.plot`` config node.

        Rendering settings live under the ``settings`` sub-node (new pluggable
        callback structure); ``focus_areas`` / ``datasets_to_plot`` remain at the
        ``diagnostics.plot`` top level.
        """
        from hydra.utils import instantiate

        settings_cfg = OmegaConf.select(plot_cfg, "settings", default=None)
        settings_cfg = settings_cfg if settings_cfg is not None else plot_cfg
        raw_colormaps = OmegaConf.select(settings_cfg, "colormaps", default=None)
        colormaps = instantiate(raw_colormaps) if raw_colormaps is not None else None
        return cls(
            datashader=OmegaConf.select(settings_cfg, "datashader", default=True),
            projection_kind=OmegaConf.select(settings_cfg, "projection_kind", default="equirectangular"),
            asynchronous=OmegaConf.select(settings_cfg, "asynchronous", default=True),
            save_basedir=save_basedir,
            colormaps=colormaps,
            precip_and_related_fields=OmegaConf.select(settings_cfg, "precip_and_related_fields", default=None),
            focus_areas=OmegaConf.select(plot_cfg, "focus_areas", default=None),
            dataset_names=OmegaConf.select(plot_cfg, "datasets_to_plot", default=None),
        )


class BasePlotExecutor(ABC):
    """Abstract base class for plot executors.

    Defines the interface for scheduling plot function calls and shutting down.
    """

    def _run(self, fn: Any, trainer: pl.Trainer, *args: Any, **kwargs: Any) -> None:
        """Call *fn* and force-exit the process on any unhandled exception.

        Logging is done before the exit so the error is visible in the training
        log. ``os._exit`` is used (rather than ``raise``) to guarantee the
        process terminates even when sanity-validation steps are in progress.
        """
        try:
            fn(trainer, *args, **kwargs)
        except BaseException:
            import os

            LOGGER.exception(traceback.format_exc())
            self.shutdown(wait=False)
            os._exit(1)

    @abstractmethod
    def schedule(self, fn: Any, trainer: pl.Trainer, *args: Any, **kwargs: Any) -> None:
        """Schedule *fn(trainer, *args, **kwargs)* for execution."""

    @abstractmethod
    def shutdown(self, wait: bool = True) -> None:
        """Release any resources held by the executor."""


class SyncPlotExecutor(BasePlotExecutor):
    """Executes plot functions synchronously on the calling thread."""

    def schedule(self, fn: Any, trainer: pl.Trainer, *args: Any, **kwargs: Any) -> None:
        self._run(fn, trainer, *args, **kwargs)

    def shutdown(self, wait: bool = True) -> None:
        pass


class AsyncPlotExecutor(BasePlotExecutor):
    """Manages asynchronous plot execution in a background thread with an event loop.

    Runs a single-threaded executor backed by a dedicated asyncio event loop,
    allowing plot functions to be submitted from the main thread without blocking it.
    """

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_ready = threading.Event()
        self._loop_thread = threading.Thread(target=self._start_event_loop, daemon=True)
        self._loop_thread.start()
        self._loop_ready.wait()  # block until the loop is running before returning

    def _start_event_loop(self) -> None:
        """Start the event loop in the background thread."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.call_soon(self._loop_ready.set)  # signal after the loop is running
        self._loop.run_forever()

    async def _submit(self, fn: Any, trainer: pl.Trainer, args: tuple, kwargs: dict) -> None:
        """Coroutine that runs *fn* via _run in the thread-pool executor."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, lambda: self._run(fn, trainer, *args, **kwargs))

    def schedule(self, fn: Any, trainer: pl.Trainer, *args: Any, **kwargs: Any) -> None:
        """Schedule *fn(trainer, *args, **kwargs)* to run asynchronously."""
        asyncio.run_coroutine_threadsafe(self._submit(fn, trainer, args, kwargs), self._loop)

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the executor and stop the event loop.

        Parameters
        ----------
        wait : bool
            If True (default), block until all pending plot tasks finish before
            stopping the loop — prevents "Task was destroyed but it is pending!"
            warnings on normal teardown.  Set to False when called from an error
            handler running on the background thread itself (to avoid deadlock).
        """
        self._executor.shutdown(wait=wait, cancel_futures=not wait)
        self._loop.call_soon_threadsafe(self._loop.stop)
        if wait:
            self._loop_thread.join()


class BasePlotCallback(Callback, ABC):
    """Factory for creating a callback that plots data to Experiment Logging."""

    def __init__(
        self,
        dataset_names: list[str] | None = None,
        plotting_settings: PlottingSettings | None = None,
    ) -> None:
        """Initialise the BasePlotCallback abstract base class.

        Parameters
        ----------
        dataset_names : list[str] | None, optional
            Dataset names, by default None (uses ["data"])
        plotting_settings : PlottingSettings, optional
            Plotting configuration settings, by default None (uses defaults)

        """
        super().__init__()
        if plotting_settings is None:
            plotting_settings = PlottingSettings()
        self.plotting_settings = plotting_settings

        self.save_basedir = plotting_settings.save_basedir
        self.dataset_names = dataset_names if dataset_names is not None else ["data"]

        self.post_processors = None

        init_plot_settings()

        self.datashader_plotting = plotting_settings.datashader
        self.projection_kind = plotting_settings.projection_kind
        self.asynchronous = plotting_settings.asynchronous

        if self.asynchronous:
            LOGGER.info("Setting up asynchronous plotting ...")
            self._executor: BasePlotExecutor = AsyncPlotExecutor()
        else:
            self._executor = SyncPlotExecutor()

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Check for NCCL timeout risk with asynchronous plotting."""
        del pl_module
        if self.asynchronous:
            read_group_size = trainer.strategy.read_group_size
            if read_group_size > 1:
                LOGGER.warning("Asynchronous plotting can result in NCCL timeouts with reader_group_size > 1.")

    @property
    def artifact_subfolder(self) -> str:
        """Return the artifact subfolder name for experiment logging.

        Used by MLflow to organize artifacts into per-callback folders.
        Derived automatically from the concrete callback class name.
        """
        return type(self).__name__

    @rank_zero_only
    def _output_figure(
        self,
        logger: pl.loggers.logger.Logger,
        fig: plt.Figure,
        epoch: int,
        tag: str = "gnn",
        exp_log_tag: str = "val_pred_sample",
    ) -> None:
        """Figure output: save to file and/or display in notebook."""
        if self.save_basedir is not None and fig is not None:
            save_path = Path(
                self.save_basedir,
                "plots",
                f"{tag}_epoch{epoch:03d}.jpg",
            )

            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.canvas.draw()
            image_array = np.array(fig.canvas.renderer.buffer_rgba())
            plt.imsave(save_path, image_array, dpi=100)
            if logger and logger.logger_name == "wandb":
                import wandb

                logger.experiment.log({exp_log_tag: wandb.Image(fig)})
            elif logger and logger.logger_name == "mlflow":
                run_id = logger.run_id
                logger.experiment.log_artifact(run_id, str(save_path), artifact_path=self.artifact_subfolder)

        plt.close(fig)  # cleanup

    @rank_zero_only
    def _output_gif(
        self,
        logger: pl.loggers.logger.Logger,
        fig: plt.Figure,
        anim: animation.ArtistAnimation,
        epoch: int,
        tag: str = "gnn",
    ) -> None:
        """Animation output: save to file and/or display in notebook."""
        if self.save_basedir is not None:
            save_path = Path(
                self.save_basedir,
                "plots",
                f"{tag}_epoch{epoch:03d}.gif",
            )

            save_path.parent.mkdir(parents=True, exist_ok=True)
            anim.save(save_path, writer="pillow", fps=8)

            if logger and logger.logger_name == "wandb":
                LOGGER.warning("Saving gif animations not tested for wandb.")

            if logger and logger.logger_name == "mlflow":
                run_id = logger.run_id
                logger.experiment.log_artifact(run_id, str(save_path), artifact_path=self.artifact_subfolder)

        plt.close(fig)  # cleanup

    def teardown(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        """Teardown the callback."""
        del trainer, pl_module, stage  # unused
        LOGGER.info("Teardown of the Plot Callback ...")

        LOGGER.info("waiting and shutting down the executor ...")
        self._executor.shutdown()

    def apply_output_mask(self, pl_module: pl.LightningModule, data: torch.Tensor) -> torch.Tensor:
        if hasattr(pl_module, "output_mask") and pl_module.output_mask is not None:
            # Fill with NaNs values where the mask is False
            data[:, :, :, ~pl_module.output_mask, :] = np.nan
        return data

    @abstractmethod
    def _plot(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        dataset_names: list[str],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Plotting function to be implemented by subclasses."""

    @rank_zero_only
    def plot(
        self,
        trainer: pl.Trainer,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Schedule the plot function via the executor (sync or async)."""
        self._executor.schedule(self._plot, trainer, *args, **kwargs)


class BasePerBatchPlotCallback(BasePlotCallback):
    """Base Callback for plotting at the end of each batch."""

    def __init__(
        self,
        every_n_batches: int | None = None,
        dataset_names: list[str] | None = None,
        plotting_settings: PlottingSettings | None = None,
    ):
        """Initialise the BasePerBatchPlotCallback.

        Parameters
        ----------
        every_n_batches : int, optional
            Batch Frequency to plot at, by default None (uses 750)
        dataset_names : list[str] | None, optional
            Dataset names, by default None
        plotting_settings : PlottingSettings, optional
            Plotting configuration settings, by default None (uses defaults)

        """
        super().__init__(dataset_names=dataset_names, plotting_settings=plotting_settings)
        self.every_n_batches = every_n_batches or 750

    def _plot_kwargs_from_output(
        self,
        pl_module: pl.LightningModule,
        output: TrainingStepOutput,
    ) -> dict[str, Any]:
        """Extra plot keyword arguments from step output."""
        del pl_module, output
        return {}

    def _plot_kwargs_from_batch(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, Source]],
        batch: Batch,
    ) -> dict[str, Any]:
        """Extra plot keyword arguments computed on the training thread from the gathered batch.

        Called after :meth:`_adjust_predictions`. Like that hook, it is the place for anything that
        calls a ``torch.compile``'d module (e.g. a compiled loss), which must not run on the plot thread.
        """
        del pl_module, predictions, batch
        return {}

    def _adjust_predictions(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, Source]],
        batch: Batch,
    ) -> list[dict[str, Source]]:
        """Hook to transform the gathered predictions before plotting. Identity by default.

        Runs on the training thread, before the plot is handed to the executor: anything that
        calls into the model (e.g. a corrector forward) must happen here rather than in
        :meth:`_plot`, which may run asynchronously.
        """
        del pl_module, batch
        return predictions

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        output: TrainingStepOutput,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
        **kwargs,
    ) -> None:
        if batch_idx % self.every_n_batches == 0:
            # Gather grid-sharded tensors while preserving the Batch envelope
            # (layouts / statistics / coordinates) so downstream view-based access
            # (Batch.__getitem__ / task.get_targets) keeps working. Shard metadata
            # lives on the Batch / Sources, so the batch gathers itself given
            # the model communication group. Idempotent by contract: Source.allgather
            # returns the view unchanged when it is replicated (shard_sizes is None, which
            # is the case whenever ``on_after_batch_transfer`` already gathered the batch)
            # and raises if the shard metadata does not match the group.
            if isinstance(batch, Batch):
                batch = batch.allgather(pl_module.model_comm_group)
            else:
                # A bare dict of tensors carries no grid-shard metadata, which now
                # lives exclusively on the Batch / Source. Scream loudly rather
                # than silently mis-gathering.
                msg = (
                    "PlotCallback received a raw dict of tensors instead of a Batch. "
                    "Grid-shard metadata now lives on the Batch/Source, so a bare "
                    "tensor cannot be all-gathered - pass a Batch instead."
                )
                raise TypeError(msg)
            preds = output.predictions
            if not isinstance(preds, list):
                raise TypeError(preds)
            gathered_predictions = [
                {dataset_name: _allgather_view(pl_module, dataset_pred) for dataset_name, dataset_pred in pred.items()}
                for pred in preds
            ]
            gathered_predictions = self._adjust_predictions(pl_module, gathered_predictions, batch)
            # When running in Async mode, it might happen that in the last epoch these tensors
            # have been moved to the cpu (and then the denormalising would fail as the 'input_tensor' would be on CUDA
            # but internal ones would be on the cpu), The lines below allow to address this problem.
            # The refactored preprocessors are stateless (no per-instance ``nan_locations`` buffer to gather),
            # so only the device move is required here.
            self.post_processors = copy.deepcopy(pl_module.model.post_processors)
            for dataset_name in batch:
                for post_processor in self.post_processors[dataset_name].processors.values():
                    if isinstance(getattr(post_processor, "nan_locations", None), torch.Tensor):
                        post_processor.nan_locations = pl_module.allgather_batch(
                            post_processor.nan_locations,
                            pl_module.grid_shard_sizes[dataset_name],
                        )
                self.post_processors[dataset_name] = self.post_processors[dataset_name].cpu()

            plot_kwargs = {
                **self._plot_kwargs_from_output(pl_module, output),
                **self._plot_kwargs_from_batch(pl_module, gathered_predictions, batch),
            }
            output = TrainingStepOutput(
                loss=output.loss,
                metrics=output.metrics,
                predictions=gathered_predictions,
            )
            # A batch may hold only some datasets (e.g. one domain with MultiDomainLoadingPolicy).
            self.plot(
                trainer,
                pl_module,
                [dataset_name for dataset_name in self.dataset_names if dataset_name in batch],
                output,
                batch,
                batch_idx,
                epoch=trainer.current_epoch,
                **plot_kwargs,
                **kwargs,
            )


class BasePerEpochPlotCallback(BasePlotCallback):
    """Base Callback for plotting at the end of each epoch."""

    def __init__(
        self,
        every_n_epochs: int | None = None,
        dataset_names: list[str] | None = None,
        plotting_settings: PlottingSettings | None = None,
    ):
        """Initialise the BasePerEpochPlotCallback.

        Parameters
        ----------
        every_n_epochs : int, optional
            Epoch frequency to plot at, by default None (uses 1)
        dataset_names : list[str] | None, optional
            Dataset names, by default None
        plotting_settings : PlottingSettings, optional
            Plotting configuration settings, by default None (uses defaults)
        """
        super().__init__(dataset_names=dataset_names, plotting_settings=plotting_settings)
        self.every_n_epochs = every_n_epochs or 1

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_fit_start(trainer, pl_module)

    @rank_zero_only
    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        **kwargs,
    ) -> None:
        if trainer.current_epoch % self.every_n_epochs == 0:
            self.plot(
                trainer,
                pl_module,
                self.dataset_names,
                epoch=trainer.current_epoch,
                **kwargs,
            )


class BasePlotAdditionalMetrics(BasePerBatchPlotCallback):
    """Base processing class for additional metrics."""

    def __init__(
        self,
        every_n_batches: int | None = None,
        dataset_names: list[str] | None = None,
        focus_area: list[dict] | None = None,
        plotting_settings: PlottingSettings | None = None,
    ) -> None:
        """Initialise the BasePlotAdditionalMetrics callback.

        Parameters
        ----------
        every_n_batches : int | None, optional
            Override for batch frequency, by default None
        dataset_names : list[str] | None, optional
            Dataset names, by default None
        focus_area : list[dict] | None, optional
            Focus area configuration, by default None
        plotting_settings : PlottingSettings, optional
            Plotting configuration settings, by default None (uses defaults)
        """
        super().__init__(
            every_n_batches=every_n_batches,
            dataset_names=dataset_names,
            plotting_settings=plotting_settings,
        )

        # Build focus mask
        self.focus_mask = build_spatial_mask(
            node_attribute_name=focus_area.get("mask_attr_name", None) if focus_area is not None else None,
            latlon_bbox=focus_area.get("latlon_bbox", None) if focus_area is not None else None,
            name=focus_area.get("name", None) if focus_area is not None else None,
        )

    def process(
        self,
        pl_module: pl.LightningModule,
        dataset_name: str,
        outputs: TrainingStepOutput,
        batch: Batch,
        members: int | list[int] | None = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Process the data and output tensors for plotting one dataset specified by dataset_name.

        Parameters
        ----------
        pl_module : pl.LightningModule
            The LightningModule instance.
        dataset_name : str
            The name of the dataset to process.
        outputs : TrainingStepOutput
            The outputs from the model. The predictions must be a list of dicts
            (one per outer step).
        batch : Batch
            The batch of data.
        members : int | list[int] | None, optional
            Ensemble members to select. Only used when the plot adapter is ensemble-aware.
            None returns all members. Default is 0 (first member).

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            The lat/lon coordinates, the (post-processed) data tensor and the
            output tensor for plotting.
        """
        assert isinstance(
            outputs.predictions,
            list,
        ), "outputs.predictions must be a list of per-step dicts."

        view = batch[dataset_name]

        # lat/lon coordinates come from the Source (radians -> degrees).
        if isinstance(view.coordinates, torch.Tensor):
            latlons = np.rad2deg(view.coordinates.detach().cpu().numpy())
        else:
            assert isinstance(view.coordinates, list) and len(view.coordinates) > self.sample_idx, (
                "Expected view.coordinates to be a list of tensors when plotting per-sample"
                f" with length greater than {self.sample_idx}."
            )
            latlons = np.rad2deg(view.coordinates[self.sample_idx].detach().cpu().numpy())

        # Restrict to the output variables, normalize without imputation, then
        # convert back to physical space for plotting.
        feature_indices = pl_module.data_indices[dataset_name].data.output.full
        selected = batch.select(variables={dataset_name: feature_indices})
        input_view = pl_module.preprocess_targets(selected)[dataset_name].map_data(lambda t: t.detach().cpu())
        data = self.post_processors[dataset_name](input_view, in_place=False).values[self.sample_idx]

        output_tensor = self.process_output_tensor(pl_module, dataset_name, outputs.predictions, members=members)

        data[1:, ...] = pl_module.output_mask[dataset_name].apply(
            data[1:, ...],
            dim=pl_module.grid_dim,
            fill_value=np.nan,
        )
        data = data.numpy()

        return latlons, data, output_tensor

    def process_output_tensor(
        self,
        pl_module: pl.LightningModule,
        dataset_name: str,
        outputs: list[dict[str, Source]],
        members: int | list[int] | None = 0,
    ) -> np.ndarray:
        """Post-process and mask per-step output Sources for plotting."""
        post_processor = self.post_processors[dataset_name]
        output_indices_full = pl_module.data_indices[dataset_name].data.output.full

        def _post_process(prediction: Source) -> torch.Tensor:
            assert isinstance(
                prediction,
                Source,
            ), f"Expected a prediction of type Source, got {type(prediction)}."
            aligned = self._align_output_metadata(prediction, output_indices_full)
            processed = post_processor(aligned.map_data(lambda t: t.detach().cpu()), in_place=False).values
            # Gridded views wrap a single ``(batch, ...)`` tensor; tabular/obs views wrap a
            # list of per-sample tensors. Select the requested sample, keeping a leading
            # size-1 axis so per-step outputs can be concatenated along dim 0.
            if isinstance(processed, list):
                return processed[self.sample_idx].unsqueeze(0)
            return processed[self.sample_idx : self.sample_idx + 1]

        def _ensemble_axis(view: Source, tensor: torch.Tensor) -> int | None:
            """Ensemble axis of the tensor, or None."""
            if not view.layout.has_axis("ensemble"):
                return None
            if view.is_tabular:
                # Tabular samples are stacked along a new leading axis by _post_process.
                return view.layout.axis("ensemble", ndim=tensor.ndim - 1) + 1
            return view.layout.axis("ensemble", ndim=tensor.ndim)

        def _select_members(view: Source) -> torch.Tensor:
            tensor = _post_process(view)
            ensemble_axis = _ensemble_axis(view, tensor)
            if ensemble_axis is None:
                # No ensemble axis to slice
                return tensor
            return pl_module.plot_adapter.select_members(tensor, members, ensemble_axis=ensemble_axis)

        output_tensor = torch.cat(tuple(_select_members(x[dataset_name]) for x in outputs))

        output_tensor = pl_module.plot_adapter.prepare_plot_output_tensor(output_tensor)
        return (
            pl_module.output_mask[dataset_name].apply(output_tensor, dim=pl_module.grid_dim, fill_value=np.nan).numpy()
        )

    @staticmethod
    def _align_output_metadata(view: Source, output_indices_full: Any) -> Source:
        """Re-slice a prediction view's metadata to its (model-output) variables."""
        data0 = view.values[0] if view.is_tabular else view.values
        var_width = data0.shape[view.layout.variables]
        if len(view.variables) == var_width:
            return view
        if isinstance(output_indices_full, slice):
            output_indices = list(range(len(view.variables)))[output_indices_full]
        else:
            output_indices = [int(i) for i in output_indices_full]
        # Narrow variables and statistics together; the data already has this width.
        return view.clone(**view._select_variable_metadata(output_indices))

    def _sparse_sample(
        self,
        pl_module: pl.LightningModule,
        dataset_name: str,
        outputs: TrainingStepOutput,
        batch: Batch,
        plot_step: PlotStep,
        auxiliary_output: dict[str, Any] | None = None,
        members: int | list[int] | None = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Build the plotting fields and coordinates of one figure for a tabular observation dataset.

        Each panel holds the observations of a single time window: the input window,
        the target window and the matching prediction, as chosen by ``plot_step``.

        Parameters
        ----------
        pl_module : pl.LightningModule
            Training module providing task, data-index, and processor metadata.
        dataset_name : str
            Sparse dataset to extract.
        outputs : TrainingStepOutput
            Validation output containing prediction views.
        batch : Batch
            Validation batch containing sparse inputs and targets.
        plot_step : PlotStep
            Input time, target time and prediction to show, from the task's plot adapter.
        auxiliary_output : dict[str, Any] | None, optional
            Optional conditioned-target views to include in the plot. They belong to the
            first prediction step, so they are shown only in its figures.
        members : int | list[int] | None, optional
            Prediction members to show; None retains all members. Inputs and targets show member zero.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
            Shape: (input_latlons, output_latlons, x, y_true, y_pred, auxiliary).
        """
        feature_indices = pl_module.data_indices[dataset_name].data.output.full

        def _select_member(field: torch.Tensor, view: Source) -> torch.Tensor:
            """Reduce a sparse-obs sample to (grid, vars) by taking one ensemble member (index-0)."""
            if view.layout.ensemble is None:
                return field
            return field.select(view.layout.axis("ensemble", ndim=field.ndim), 0)  # member 0

        def _select_pred_members(field: torch.Tensor, view: Source) -> torch.Tensor:
            """Select the requested member(s) from a sparse-obs predicted ensemble."""
            if view.layout.ensemble is None:
                return field
            axis = view.layout.axis("ensemble", ndim=field.ndim)
            if members is not None:
                index = members if isinstance(members, list) else [members]
                field = field.index_select(axis, torch.tensor(index, device=field.device))
            return field.squeeze(axis) if field.shape[axis] == 1 else field.movedim(axis, 0)

        def _field_and_coords(sub_view: Source) -> tuple[np.ndarray, np.ndarray]:
            field = _select_member(sub_view.values[self.sample_idx], sub_view)  # (grid, vars)
            coords = sub_view.coordinates[self.sample_idx]
            return field.detach().cpu().numpy(), np.rad2deg(coords.detach().cpu().numpy())

        input_batch = batch.select(
            time={dataset_name: plot_step.input_index},
            variables={dataset_name: feature_indices},
        )
        x, input_latlons = _field_and_coords(input_batch[dataset_name])

        target_batch = batch.select(
            time={dataset_name: plot_step.target_index},
            variables={dataset_name: feature_indices},
        )
        y_true, output_latlons = _field_and_coords(target_batch[dataset_name])

        def _output_field(output: Batch | Source) -> np.ndarray:
            output_view = output[dataset_name] if isinstance(output, Batch) else output
            # The prediction holds every output time; keep the one this figure shows,
            # which sits at the same observation locations as the target window.
            output_view = output_view.select_time(plot_step.output_step)
            output_view = self._align_output_metadata(output_view, feature_indices)
            output_view = self.post_processors[dataset_name](
                output_view.map_data(lambda t: t.detach().cpu()),
                in_place=False,
            )
            return _select_pred_members(output_view.values[self.sample_idx], output_view).numpy()

        y_pred = _output_field(outputs.predictions[plot_step.prediction_step][dataset_name])

        auxiliary = None
        if auxiliary_output is not None and dataset_name in auxiliary_output and plot_step.prediction_step == 0:
            auxiliary = _output_field(auxiliary_output[dataset_name])

        return input_latlons, output_latlons, x, y_true, y_pred, auxiliary


def selected_step_labels(task: Any, steps: list[str] | None) -> set[str] | None:
    """Plot-tag labels (``task.get_step_label``) of the validation steps listed in ``steps``.

    A step is listed by its metric name without the leading underscore (``rstep7``, from
    ``task.get_metric_name``) or by its plot label (``rstep07``). None selects every step.
    """
    if steps is None:
        return None
    wanted = {str(step).lstrip("_") for step in steps}
    get_label = getattr(task, "get_step_label", None)
    labels = set()
    for step_kwargs in task.steps("validation"):
        label = get_label(**step_kwargs) if get_label is not None else None
        if task.get_metric_name(**step_kwargs).lstrip("_") in wanted or label in wanted:
            labels.add(label)
    return labels


def _step_selected(task: Any, step_kwargs: dict, steps: list[str] | None) -> bool:
    """Whether a validation step is among ``steps`` (all when None)."""
    if steps is None:
        return True
    get_label = getattr(task, "get_step_label", None)
    label = get_label(**step_kwargs) if get_label is not None else None
    wanted = {str(step).lstrip("_") for step in steps}
    return task.get_metric_name(**step_kwargs).lstrip("_") in wanted or label in wanted


class LossCurvePlot(BasePerBatchPlotCallback):
    """Plot the per-variable validation loss.

    Computes the loss from ``Batch`` / ``Source`` targets (via ``task.get_targets``)
    and delegates the figure rendering to a pluggable ``plot_fn``, following the same
    pattern as :class:`BatchOutputPlot`. ``plot_fn`` receives the raw per-variable loss
    array plus the parameter naming/grouping and per-step context, and is free to decide
    how (or whether) to sort, group, colour and render::

        fn(loss, *, parameter_names, parameter_groups, metadata_variables,
           step_index, metric_name, task_kwargs, settings, **kwargs)
            -> matplotlib.figure.Figure

    All keyword arguments except ``loss`` and ``parameter_names`` are optional context:
    plug-in functions are expected to accept ``**kwargs`` and only bind what they need
    (e.g. a per-variable bar chart uses ``parameter_groups``; a per-step title uses
    ``step_index`` / ``metric_name``).

    The default is
    :func:`anemoi.training.diagnostics.evaluation.plotting.loss.loss_plot_fn`.
    """

    #: Prefix of the logged figure tags.
    tag_prefix = "loss"
    #: Plot function used when the configuration gives none.
    default_plot_fn = staticmethod(_default_loss_plot_fn)

    def __init__(
        self,
        parameter_groups: dict[str, list[str]],
        every_n_batches: int | None = None,
        dataset_names: list[str] | None = None,
        plot_fn: Any = None,
        plotting_settings: PlottingSettings | None = None,
        steps: list[str] | None = None,
    ) -> None:
        """Initialise the LossCurvePlot callback.

        Parameters
        ----------
        parameter_groups : dict
            Dictionary with parameter groups with parameter names as keys.
        every_n_batches : int, optional
            Override for batch frequency, by default None.
        dataset_names : list[str] | None, optional
            Dataset names, by default None.
        plot_fn : callable, optional
            Plug-in figure function; defaults to :func:`loss_plot_fn`.
        plotting_settings : PlottingSettings, optional
            Plotting configuration settings, by default None (uses defaults).
        steps : list[str] | None, optional
            Validation steps to plot, by metric name without the leading underscore (``rstep7``)
            or plot label (``rstep07``). None plots every step.
        """
        super().__init__(
            every_n_batches=every_n_batches,
            dataset_names=dataset_names,
            plotting_settings=plotting_settings,
        )
        self.steps = list(steps) if steps is not None else None
        self.parameter_groups = parameter_groups if parameter_groups is not None else {}
        self.dataset_names = dataset_names if dataset_names is not None else ["data"]
        self.plot_fn = plot_fn if plot_fn is not None else type(self).default_plot_fn
        validate_plot_fn(self.plot_fn, LossPlotFn, type(self).__name__)

    def _plot(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        dataset_names: list[str],
        outputs: TrainingStepOutput,
        batch: Batch,
        batch_idx: int,
        epoch: int,
        losses: dict[tuple[int, str], np.ndarray] | None = None,
    ) -> None:
        logger = trainer.logger
        _ = batch_idx
        if losses is None:
            # Not evaluated on the training thread (e.g. when called directly).
            losses = self._evaluate_losses(pl_module, outputs.predictions, batch, dataset_names)

        for dataset_name in dataset_names:
            loss_inputs = extract_loss_inputs(pl_module, dataset_name, self.parameter_groups)

            for i, task_kwargs in self._plotted_steps(pl_module):
                loss = losses[i, dataset_name]
                metric_name = pl_module.task.get_metric_name(**task_kwargs)
                fig = self.plot_fn(
                    loss,
                    **loss_inputs,
                    step_index=i,
                    metric_name=metric_name,
                    task_kwargs=task_kwargs,
                    settings=self.plotting_settings,
                )

                self._output_figure(
                    logger,
                    fig,
                    epoch=epoch,
                    tag=f"{self.tag_prefix}_{dataset_name}{metric_name}_rank{pl_module.local_rank:01d}",
                    exp_log_tag=(
                        f"{self.tag_prefix}_sample_{dataset_name}{metric_name}_rank{pl_module.local_rank:01d}"
                    ),
                )

    def _evaluate_losses(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, Source]],
        batch: Batch,
        dataset_names: list[str],
    ) -> dict[tuple[int, str], np.ndarray]:
        """The per-variable losses of the plotted steps, keyed by (step index, dataset name)."""
        losses: dict[tuple[int, str], np.ndarray] = {}
        for dataset_name in dataset_names:
            if not isinstance(self.loss[dataset_name], BaseLoss):
                LOGGER.warning("Loss function must be a subclass of BaseLoss, or provide `squash`.")
            # The residual base is not available here, so increment losses (needs_reference) get
            # reference=None and contribute zero: the plot shows the data-fit terms only.
            reference_kwargs = (
                {"reference": None}
                if any(getattr(leaf, "needs_reference", False) for leaf in self.loss[dataset_name].iter_leaf_losses())
                else {}
            )
            for i, task_kwargs in self._plotted_steps(pl_module):
                # Pass the full target batch; index the per-dataset Source afterwards.
                y_true_batch, _, _ = pl_module.task.get_targets(batch, pl_module.data_indices, **task_kwargs)
                y_true = pl_module.preprocess_targets(y_true_batch)[dataset_name]
                with torch.no_grad():
                    loss = self.loss[dataset_name](
                        predictions[i][dataset_name],
                        y_true,
                        pred_layout=IndexSpace.MODEL_OUTPUT,
                        target_layout=IndexSpace.DATA_FULL,
                        squash=False,
                        **reference_kwargs,
                    )
                losses[i, dataset_name] = reduce_to_last_dim(loss.detach().cpu().numpy())
        return losses

    def _plot_kwargs_from_batch(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, Source]],
        batch: Batch,
    ) -> dict[str, Any]:
        """Evaluate the per-variable losses on the training thread.

        The loss may hold ``torch.compile``'d leaves (e.g. ``GraphEdgeCRPSLoss``); evaluated on the
        asynchronous plot thread, their tracing patches ``nn.Module.__call__`` process-wide and breaks
        the concurrent training forward ("Detected that you are using FX to symbolically trace a
        dynamo-optimized function"). Only the resulting arrays go to the plot thread.
        """
        # Only rank 0 plots, so skip the loss evaluation elsewhere.
        if rank_zero_only.rank != 0:
            return {}
        names = [name for name in self.dataset_names if name in batch]
        return {"losses": self._evaluate_losses(pl_module, predictions, batch, names)}

    def _plotted_steps(self, pl_module: pl.LightningModule) -> list[tuple[int, dict]]:
        """The validation steps to plot, with their index in the predictions."""
        steps = getattr(self, "steps", None)
        return [
            (i, kw)
            for i, kw in enumerate(pl_module.task.steps("validation"))
            if _step_selected(pl_module.task, kw, steps)
        ]

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        output: TrainingStepOutput,
        batch: Batch,
        batch_idx: int,
    ) -> None:
        if batch_idx % self.every_n_batches == 0:
            self.loss = copy.deepcopy(pl_module.loss)
            super().on_validation_batch_end(
                trainer,
                pl_module,
                output,
                pl_module.plot_adapter.prepare_loss_batch(batch),
                batch_idx,
            )


class PlotLossCorrected(LossCurvePlot):
    """Per-variable loss plot with the training-time correctors applied to the predictions.

    Identical to :class:`LossCurvePlot`, except that for the datasets with a corrector
    (``pl_module.corrector``, see ``training.corrector``) the raw prediction is corrected before the
    per-variable loss, which matches the loss the model trains against. Without a corrector it
    behaves like :class:`LossCurvePlot`. Steps of a DA forecaster's assimilation cycles are not
    plotted.

    Defaults to
    :func:`anemoi.training.diagnostics.evaluation.plotting.loss.loss_contribution_plot_fn`,
    which shows each group's and variable's share of the total loss.
    """

    tag_prefix = "loss_corrected"
    default_plot_fn = staticmethod(loss_contribution_plot_fn)

    def _adjust_predictions(
        self,
        pl_module: pl.LightningModule,
        predictions: list[dict[str, Source]],
        batch: Batch,
    ) -> list[dict[str, Source]]:
        """Apply the correctors to the gathered predictions, on the training thread of rank 0."""
        correctors = getattr(pl_module, "corrector", None)
        # Only rank 0 plots, so skip the corrector forward elsewhere.
        if not correctors or rank_zero_only.rank != 0:
            return predictions

        adjusted = [dict(pred) for pred in predictions]
        for i, task_kwargs in self._plotted_steps(pl_module):
            targets, _, _ = pl_module.task.get_targets(batch, data_indices=pl_module.data_indices, **task_kwargs)
            targets = pl_module.preprocess_targets(targets)
            # Gathered full-grid sources: no communication group. Plot-only: no autograd graph.
            with torch.no_grad():
                corrected = apply_correctors(correctors, Batch(predictions[i]), targets, pl_module.data_indices)
            adjusted[i].update({name: corrected[name] for name in predictions[i]})
        return adjusted

    def _plotted_steps(self, pl_module: pl.LightningModule) -> list[tuple[int, dict]]:
        """The forecast steps only: a DA forecaster's assimilation cycles are not plotted."""
        return [(i, kw) for i, kw in super()._plotted_steps(pl_module) if not kw.get("is_da", False)]


class BatchOutputPlot(BasePlotAdditionalMetrics):
    """Generic per-batch spatial-output plot driven by a pluggable plot_fn.

    One callback class serves the sample / spectrum / histogram map plots; the
    concrete figure is produced by the injected plot_fn. When a
    plot_fn does not support unstructured data (e.g. spectrum / histogram), it
    returns None for such datasets and the callback skips them.
    """

    def __init__(
        self,
        plot_fn: Any,
        tag_infix: str,
        sample_idx: int,
        parameters: list[str],
        *,
        with_auxiliary: bool = False,
        members: Any = _UNSET_MEMBERS,
        every_n_batches: int | None = None,
        dataset_names: list[str] | None = None,
        focus_area: dict | None = None,
        plotting_settings: PlottingSettings | None = None,
        steps: list[str] | None = None,
    ) -> None:
        """Initialise the BatchOutputPlot callback.

        Parameters
        ----------
        plot_fn : callable
            Plug-in figure function conforming to :class:`BatchOutputPlotFn`.
        tag_infix : str
            Short label (e.g. ``sample`` / ``spec`` / ``histo``) placed in the
            artifact tag to disambiguate multiple BatchOutputPlot callbacks.
        sample_idx : int
            Sample to plot.
        parameters : list[str]
            Parameters to plot.
        with_auxiliary : bool, optional
            Forward the optional auxiliary tensor (e.g. noisy targets) to
            ``plot_fn``, by default False.
        members : int | list[int] | None, optional
            Ensemble members to select. None selects all of them. Left unset,
            ensemble-aware plot functions get the plot adapter's default (i.e., all members),
            and every other plot function (sample, spectrum, histogram) gets the first member only.
        every_n_batches : int, optional
            Batch frequency to plot at, by default None.
        dataset_names : list[str] | None, optional
            Dataset names, by default None.
        focus_area : dict | None, optional
            Focus area configuration, by default None.
        plotting_settings : PlottingSettings, optional
            Plotting configuration settings, by default None (uses defaults).
        steps : list[str] | None, optional
            Rollout steps to plot, by metric name without the leading underscore (``rstep7``) or
            plot label (``rstep07``). None plots every step.
        """
        super().__init__(
            every_n_batches=every_n_batches,
            dataset_names=dataset_names,
            focus_area=focus_area,
            plotting_settings=plotting_settings,
        )
        self.steps = list(steps) if steps is not None else None
        validate_plot_fn(plot_fn, BatchOutputPlotFn, "BatchOutputPlot")
        self.plot_fn = plot_fn
        self.tag_infix = tag_infix
        self.sample_idx = sample_idx
        self.parameters = parameters
        self.with_auxiliary = with_auxiliary
        self._members = members

    @property
    def artifact_subfolder(self) -> str:
        """Derive the artifact subfolder from the plot function name."""
        return getattr(_unwrap_plot_fn(self.plot_fn), "__name__", type(self).__name__)

    @property
    def _plot_fn_is_ensemble_aware(self) -> bool:
        """Whether ``plot_fn`` can consume an ensemble axis in ``y_pred``."""
        return getattr(_unwrap_plot_fn(self.plot_fn), "ensemble_aware", False)

    def _step_tag_selected(self, pl_module: pl.LightningModule, tag: str) -> bool:
        """Whether a plot tag (``{step label}_outNN``) belongs to one of the configured ``steps``."""
        labels = selected_step_labels(pl_module.task, getattr(self, "steps", None))
        return labels is None or tag.rsplit("_out", 1)[0] in labels

    def _selected_plot_steps(self, pl_module: pl.LightningModule) -> list:
        """The plot adapter's input/target pairs of the configured ``steps``."""
        return [step for step in pl_module.plot_adapter.plot_steps() if self._step_tag_selected(pl_module, step.tag)]

    def _selected_plot_samples(self, pl_module: pl.LightningModule, data: Any, output_tensor: Any) -> Iterator:
        """The plot adapter's (x, y_true, y_pred, tag) samples of the configured ``steps``."""
        for sample in pl_module.plot_adapter.iter_plot_samples(data, output_tensor):
            if self._step_tag_selected(pl_module, sample[-1]):
                yield sample

    def _get_process_members(self, pl_module: pl.LightningModule) -> int | list[int] | None:
        """Return the `members` argument passed to process()."""
        if isinstance(self._members, _Unset):
            if self._plot_fn_is_ensemble_aware:
                return pl_module.plot_adapter.default_plot_members
            return 0
        return self._members

    def _figure_tags(self, dataset_name: str, tag_suffix: str, batch_idx: int, local_rank: int) -> tuple[str, str]:
        focus_tag = self.focus_mask.tag
        tag = (
            f"pred_val_{self.tag_infix}_{dataset_name}_{tag_suffix}_"
            f"batch{batch_idx:04d}_rank{local_rank:01d}{focus_tag}"
        )
        exp_log_tag = f"pred_val_{self.tag_infix}_{dataset_name}_{tag_suffix}_rank{local_rank:01d}{focus_tag}"
        return tag, exp_log_tag

    def _plot_kwargs_from_output(
        self,
        pl_module: pl.LightningModule,
        output: TrainingStepOutput,
    ) -> dict[str, Any]:
        """Return the optional corrupted-target field for sample plots."""
        if not self.with_auxiliary:
            return {}
        auxiliary_output = output.plot_kwargs.get("auxiliary_output")
        if auxiliary_output is None:
            return {}
        if any(not isinstance(value, (Batch, Source)) for value in auxiliary_output.values()):
            msg = (
                "auxiliary_output is a dict of raw tensors without shard metadata; "
                "cannot all-gather. Grid-shard info now lives on the Batch/Source - "
                "have the step output carry a Source/Batch for auxiliary_output "
                "instead of detached tensors."
            )
            raise TypeError(msg)
        auxiliary_output = {
            dataset_name: value.allgather(pl_module.model_comm_group)
            for dataset_name, value in auxiliary_output.items()
        }
        return {"auxiliary_output": auxiliary_output}

    @rank_zero_only
    def _plot(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        dataset_names: list[str],
        outputs: TrainingStepOutput,
        batch: Batch,
        batch_idx: int,
        epoch: int,
        auxiliary_output: dict[str, Any] | None = None,
        processed_cache: dict | None = None,
    ) -> None:
        _ = processed_cache
        logger = trainer.logger

        for dataset_name in dataset_names:
            spatial_inputs = extract_spatial_inputs(pl_module, dataset_name, self.parameters)
            local_rank = pl_module.local_rank

            if _is_sparse_dataset(batch, dataset_name):
                # One figure per input/target pair the task plots, tagged like the gridded figures.
                for plot_step in self._selected_plot_steps(pl_module):
                    input_latlons, output_latlons, x, y_true, y_pred, auxiliary = self._sparse_sample(
                        pl_module,
                        dataset_name,
                        outputs,
                        batch,
                        plot_step,
                        auxiliary_output=auxiliary_output,
                        members=self._get_process_members(pl_module),
                    )
                    fig = self.plot_fn(
                        **spatial_inputs,
                        x=x,
                        y_true=y_true,
                        y_pred=y_pred,
                        latlons=input_latlons,
                        auxiliary=auxiliary,
                        sparse=True,
                        output_latlons=output_latlons,
                        settings=self.plotting_settings,
                    )
                    if fig is None:
                        # plot_fn does not support sparse observations (e.g. spectrum / histogram).
                        LOGGER.warning(
                            "%s: skipping sparse dataset %r (plot_fn does not support scattered observations).",
                            type(self).__name__,
                            dataset_name,
                        )
                        break
                    tag, exp_log_tag = self._figure_tags(dataset_name, plot_step.tag, batch_idx, local_rank)
                    self._output_figure(logger, fig, epoch=epoch, tag=tag, exp_log_tag=exp_log_tag)
                continue

            data_latlons, data, output_tensor = self.process(
                pl_module,
                dataset_name,
                outputs,
                batch,
                members=self._get_process_members(pl_module),
            )
            auxiliary_tensor = (
                None
                if auxiliary_output is None
                else self.process_output_tensor(
                    pl_module,
                    dataset_name,
                    [auxiliary_output],
                    members=self._get_process_members(pl_module),
                )
            )

            if auxiliary_tensor is not None:
                latlons, data, output_tensor, auxiliary_tensor = self.focus_mask.apply(
                    pl_module.model.graph_data,
                    data_latlons,
                    data,
                    output_tensor,
                    auxiliary_tensor,
                )
            else:
                latlons, data, output_tensor = self.focus_mask.apply(
                    pl_module.model.graph_data,
                    data_latlons,
                    data,
                    output_tensor,
                )

            auxiliary_by_suffix = {}
            if auxiliary_tensor is not None:
                auxiliary_by_suffix = {
                    auxiliary_suffix: auxiliary
                    for _, _, auxiliary, auxiliary_suffix in pl_module.plot_adapter.iter_plot_samples(
                        data,
                        auxiliary_tensor,
                    )
                }

            for x, y_true, y_pred, tag_suffix in self._selected_plot_samples(pl_module, data, output_tensor):
                fig = self.plot_fn(
                    **spatial_inputs,
                    x=x,
                    y_true=y_true,
                    y_pred=y_pred,
                    latlons=latlons,
                    auxiliary=auxiliary_by_suffix.get(tag_suffix),
                    sparse=False,
                    output_latlons=None,
                    settings=self.plotting_settings,
                )
                if fig is None:
                    continue
                tag, exp_log_tag = self._figure_tags(dataset_name, tag_suffix, batch_idx, local_rank)
                self._output_figure(logger, fig, epoch=epoch, tag=tag, exp_log_tag=exp_log_tag)


class GraphFeaturePlot(BasePerEpochPlotCallback):
    """Visualise the node & edge trainable features defined.

    The visualization function is supplied via ``plot_fn`` and follows the
    same pluggable pattern as :class:`BatchOutputPlot` and :class:`LossCurvePlot`.
    ``plot_fn`` must yield ``(figure, tag)`` pairs.

    The callback resolves the underlying model and forwards **only**
    already-extracted graph artifacts to ``plot_fn`` (never the raw model
    object)::

        fn(*, dataset_name, node_attributes, node_trainable_tensors,
           edge_trainable_modules, q_extreme_limit, settings, **kwargs)
            -> Iterable[tuple[Figure, str]]

    Hierarchical models are handled here (``edge_trainable_modules={}``);
    the plot function does not need to check the model type.

    The default is
    :func:`anemoi.training.diagnostics.evaluation.plotting.graph.graph_plot_fn`.
    """

    def __init__(
        self,
        dataset_names: list[str] | None = None,
        every_n_epochs: int | None = None,
        q_extreme_limit: float = 0.05,
        plot_fn: Any = None,
        plotting_settings: PlottingSettings | None = None,
    ) -> None:
        """Initialise the GraphFeaturePlot callback.

        Parameters
        ----------
        dataset_names : list[str] | None, optional
            Dataset names, by default None.
        every_n_epochs : int | None, optional
            Override for frequency to plot at, by default None.
        q_extreme_limit : float, optional
            Quantile edges to represent, by default 0.05.
        plot_fn : callable, optional
            Plug-in generator function; defaults to :func:`graph_plot_fn`.
        plotting_settings : PlottingSettings, optional
            Plotting configuration settings, by default None (uses defaults).
        """
        super().__init__(
            dataset_names=dataset_names,
            every_n_epochs=every_n_epochs,
            plotting_settings=plotting_settings,
        )
        self.q_extreme_limit = q_extreme_limit
        self.plot_fn = plot_fn if plot_fn is not None else _default_graph_plot_fn
        validate_plot_fn(self.plot_fn, GraphPlotFn, "GraphFeaturePlot")
        self._node_coordinates: dict[str, torch.Tensor] | None = None

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_fit_start(trainer, pl_module)
        # The graph is static. Read it here on the main thread, because the asynchronous
        # plot thread can see it as None while the checkpoint callback saves a checkpoint.
        self._node_coordinates = extract_node_coordinates(pl_module)

    def _plot(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        dataset_names: list[str],
        epoch: int,
    ) -> None:
        _ = epoch
        for dataset_name in dataset_names:
            graph_inputs = extract_graph_inputs(pl_module, dataset_name, self._node_coordinates)
            for fig, tag in self.plot_fn(
                **graph_inputs,
                q_extreme_limit=self.q_extreme_limit,
                settings=self.plotting_settings,
            ):
                self._output_figure(
                    trainer.logger,
                    fig,
                    epoch=trainer.current_epoch,
                    tag=tag,
                    exp_log_tag=tag,
                )
