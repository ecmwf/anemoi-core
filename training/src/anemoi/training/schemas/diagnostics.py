# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#


import logging
from typing import Annotated
from typing import Any
from typing import Literal

from omegaconf import OmegaConf
from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field
from pydantic import NonNegativeInt
from pydantic import PositiveInt
from pydantic import field_validator
from pydantic import model_validator
from pydantic import root_validator

from anemoi.training.diagnostics.mlflow import MAX_PARAMS_LENGTH
from anemoi.training.schemas.training import GenericSchema
from anemoi.training.utils.hyperparameters import HYPERPARAMETERS_FOR_RESUME
from anemoi.training.utils.hyperparameters import INIT_HYPERPARAMETERS
from anemoi.training.utils.hyperparameters import OPTIONAL_HYPERPARAMETERS_FOR_INFERENCE_CONVERSION
from anemoi.training.utils.hyperparameters import REQUIRED_HYPERPARAMETERS_FOR_INFERENCE_CONVERSION
from anemoi.utils.schemas import BaseModel

LOGGER = logging.getLogger(__name__)


class GraphPlotFnSchema(GenericSchema):
    """Hydra config for a :class:`GraphFeaturePlot` plot function.

    The ``_target_`` must resolve to a callable that accepts at minimum:
    ``dataset_name``, ``node_attributes``, ``node_trainable_tensors``,
    ``edge_trainable_modules``. See :class:`GraphPlotFn` for the full contract.

    Built-in graph plot options
    ---------------------------
    - ``anemoi.training.diagnostics.evaluation.plotting.graph.graph_plot_fn``

    Custom functions are accepted — pass any dotted import path and bind
    extra kwargs via ``_partial_: true``.
    """

    partial_: bool = Field(default=True, alias="_partial_")
    "Must be true — the callback binds the remaining arguments at call time."


class LossPlotFnSchema(GenericSchema):
    """Hydra config for a :class:`LossCurvePlot` plot function.

    The ``_target_`` must resolve to a callable that accepts at minimum:
    ``loss`` and ``parameter_names``. See :class:`LossPlotFn` for the full contract.

    Built-in loss plot options
    --------------------------
    - ``anemoi.training.diagnostics.evaluation.plotting.loss.loss_plot_fn``

    Custom functions are accepted — pass any dotted import path and bind
    extra kwargs via ``_partial_: true``.
    """

    partial_: bool = Field(default=True, alias="_partial_")
    "Must be true — the callback binds the remaining arguments at call time."


class GraphFeaturePlotSchema(PydanticBaseModel):
    """Config schema for :class:`GraphFeaturePlot`.

    Users may plug in a custom ``plot_fn`` (matching the pluggable pattern
    shared with :class:`BatchOutputPlot` and :class:`LossCurvePlot`) without
    extending this schema (``extra='allow'`` on the nested ``plot_fn``).
    """

    model_config = {"extra": "allow", "populate_by_name": True}

    target_: Literal["anemoi.training.diagnostics.callbacks.plot.GraphFeaturePlot"] = Field(alias="_target_")
    "GraphFeaturePlot object from anemoi training diagnostics callbacks."
    dataset_names: list[str] = Field(default_factory=lambda: ["data"], examples=["data"])
    "List of dataset names to plot. Defaults to ``['data']``."
    every_n_epochs: int | None
    "Epoch frequency to plot at."
    q_extreme_limit: float = Field(default=0.05)
    "Quantile edges to represent (used by default plot_fn)."
    plot_fn: GraphPlotFnSchema | None = Field(default=None)
    "Hydra-instantiable plot function (use ``_partial_: true``). ``None`` uses the default."


class FocusAreaSchema(BaseModel):
    name: str | None = Field(default=None)
    "Name of the focus_area, will be used for plot naming."
    mask_attr_name: str | None = Field(default=None)
    "Name of the node attribute to use as masking. eg. cutout_mask"
    latlon_bbox: list[float] | None = Field(default=None, min_items=4, max_items=4)
    "Latitude and longitude bounds as [lat_min, lon_min, lat_max, lon_max]."

    @model_validator(mode="after")
    def exactly_one_present(self) -> "FocusAreaSchema":
        if (self.mask_attr_name is None) == (self.latlon_bbox is None):
            msg = "Provide exactly one of 'mask_attr_name' or 'latlon_bbox' (not both)."
            raise ValueError(msg)
        return self


class LossCurvePlotSchema(PydanticBaseModel):
    """Config schema for :class:`LossCurvePlot`.

    Users may plug in a custom ``plot_fn`` (matching the pluggable pattern
    shared with :class:`BatchOutputPlot`) without extending this schema
    (``extra='allow'`` on the nested ``plot_fn``).
    """

    model_config = {"extra": "allow", "populate_by_name": True}

    target_: Literal["anemoi.training.diagnostics.callbacks.plot.LossCurvePlot"] = Field(alias="_target_")
    "LossCurvePlot object from anemoi training diagnostics callbacks."
    dataset_names: list[str] = Field(default_factory=lambda: ["data"], examples=["data"])
    "List of dataset names to plot. Defaults to ``['data']``."
    parameter_groups: dict[str, list[str]]
    "Dictionary with parameter groups with parameter names as key."
    every_n_batches: int | None = Field(default=None)
    "Batch frequency to plot at."
    plot_fn: LossPlotFnSchema | None = Field(default=None)
    "Hydra-instantiable plot function (use ``_partial_: true``). ``None`` uses the default."
    steps: list[str] | None = Field(default=None, examples=[["rstep7"]])
    "Validation steps to plot (metric name, e.g. ``rstep7``, or plot label ``rstep07``). ``None`` plots every step."


class PlotLossCorrectedSchema(LossCurvePlotSchema):
    """Config schema for :class:`PlotLossCorrected`.

    Mirrors :class:`LossCurvePlotSchema`: the callback subclasses ``LossCurvePlot`` and only
    changes how the prediction is scored (with the training-time correctors).
    """

    target_: Literal["anemoi.training.diagnostics.callbacks.plot.PlotLossCorrected"] = Field(alias="_target_")
    "PlotLossCorrected object from anemoi training diagnostics callbacks."


class MatplotlibColormapSchema(BaseModel):
    target_: Literal["anemoi.training.utils.custom_colormaps.MatplotlibColormap"] = Field(..., alias="_target_")
    "CustomColormap object from anemoi training utils."
    name: str
    "Name of the Matplotlib colormap."
    variables: list[str] | None = Field(default=None)
    "A list of strings representing the variables for which the colormap is used, by default None."


class MatplotlibColormapClevelsSchema(BaseModel):
    target_: Literal["anemoi.training.utils.custom_colormaps.MatplotlibColormapClevels"] = Field(..., alias="_target_")
    "CustomColormap object from anemoi training utils."
    clevels: list
    "The custom color levels for the colormap."
    variables: list[str] | None = Field(default=None)
    "A list of strings representing the variables for which the colormap is used, by default None."


class DistinctipyColormapSchema(BaseModel):
    target_: Literal["anemoi.training.utils.custom_colormaps.DistinctipyColormap"] = Field(..., alias="_target_")
    "CustomColormap object from anemoi training utils."
    n_colors: int
    "The number of colors in the colormap."
    variables: list[str] | None = Field(default=None)
    "A list of strings representing the variables for which the colormap is used, by default None."
    colorblind_type: str | None = Field(default=None)
    "The type of colorblindness to simulate. If None, the default colorblindness from distinctipy is applied."


ColormapSchema = Annotated[
    MatplotlibColormapSchema | MatplotlibColormapClevelsSchema | DistinctipyColormapSchema,
    Field(discriminator="target_"),
]


class BatchOutputPlotFnSchema(GenericSchema):
    """Hydra config for a :class:`BatchOutputPlot` plot function.

    The ``_target_`` must resolve to a callable that accepts at minimum:
    ``parameters``, ``x``, ``y_true``, ``y_pred``, ``latlons``.
    See :class:`BatchOutputPlotFn` for the full contract.

    Built-in batch output plot options
    ----------------------------------
    - ``anemoi.training.diagnostics.evaluation.plotting.batch_output.sample_plot_fn``
    - ``anemoi.training.diagnostics.evaluation.plotting.batch_output.spectrum_plot_fn``
    - ``anemoi.training.diagnostics.evaluation.plotting.batch_output.histogram_plot_fn``
    - ``anemoi.training.diagnostics.evaluation.plotting.batch_output.ensemble_plot_fn``

    Custom functions are accepted — pass any dotted import path and bind
    extra kwargs via ``_partial_: true``.
    """

    partial_: bool = Field(default=True, alias="_partial_")
    "Must be true — the callback binds the remaining arguments at call time."


class BatchOutputPlotSchema(PydanticBaseModel):
    """Config-driven batch-output plot callback.

    Users may subclass or supply a custom ``plot_fn`` by pointing ``_target_``
    to their own function. Signature validation happens at runtime in
    :meth:`BatchOutputPlot.__init__`.
    """

    model_config = {"extra": "allow", "populate_by_name": True}

    target_: Literal["anemoi.training.diagnostics.callbacks.plot.BatchOutputPlot"] = Field(alias="_target_")
    "BatchOutputPlot object from anemoi training diagnostics callbacks."
    tag_infix: str
    "Short tag inserted into logged artifact names."
    sample_idx: int
    "Index of sample within the batch to plot."
    parameters: list[str]
    "Model output parameters to include in the plot."
    plot_fn: BatchOutputPlotFnSchema
    "Hydra-instantiable plot function (use ``_partial_: true``)."
    with_auxiliary: bool = Field(default=False)
    "Forward the auxiliary tensor (e.g. noisy targets) to ``plot_fn``."
    members: list[int] | int | None = Field(default=None)
    "Ensemble members to select; None means adapter default (all for ensembles)."
    dataset_names: list[str] = Field(default_factory=lambda: ["data"], examples=["data"])
    "List of dataset names to plot. Defaults to ``['data']``."
    every_n_batches: int | None = Field(default=None)
    "Batch frequency to plot at, by default None."
    focus_area: FocusAreaSchema | None = Field(default=None)
    "Region of interest to restrict plots to."
    steps: list[str] | None = Field(default=None, examples=[["rstep7"]])
    "Rollout steps to plot (metric name, e.g. ``rstep7``, or plot label ``rstep07``). ``None`` plots every step."


class ReferenceZonalSchema(PydanticBaseModel):
    """Zonal-mean dynamics options of :class:`ReferenceComparisonPlot`."""

    model_config = {"extra": "forbid"}

    sections: bool = True
    "Latitude-pressure sections of [u] and [T], jet scalars."
    rmse_sections: bool = True
    "Zonal mean of the point-wise RMSE of u, v and T per level."
    thermal_wind: bool = True
    "Shear across ``tw_layer`` against thermal-wind balance."
    streamfunction: bool = True
    "Mean meridional mass streamfunction and Hadley-cell scalars."
    eddy_fluxes: bool = True
    "[v'T'] at ``vt_level`` and [u'v'] at ``uv_level``."
    mask_below_ground: bool = True
    "Drop points where the level pressure exceeds the reference surface pressure."
    log_scores: bool = False
    "Also log the zonal scalars as ``val_ref_zonal/*`` metrics."
    tw_layer: tuple[int, int] = (850, 250)
    "Pressure levels (hPa) bounding the thermal-wind layer."
    vt_level: int = 850
    "Pressure level (hPa) of the [v'T'] eddy flux."
    uv_level: int = 250
    "Pressure level (hPa) of the [u'v'] eddy flux and the jet."


class ReferenceComparisonPlotSchema(PydanticBaseModel):
    """Config schema for :class:`ReferenceComparisonPlot` (gridded datasets only)."""

    model_config = {"populate_by_name": True}

    target_: Literal["anemoi.training.diagnostics.callbacks.reference.ReferenceComparisonPlot"] = Field(
        alias="_target_",
    )
    "ReferenceComparisonPlot object from anemoi training diagnostics callbacks."
    reference_dataset: str | dict
    "Reference anemoi dataset on the model grid: a path or an ``open_dataset`` config."
    variables: list[str] | dict[str, str]
    "Model output variables to compare, or a mapping of model output name to reference name."
    dates: list[str]
    "Validation anchor dates to plot and score."
    steps: list[str] | None = None
    "Task step labels (from ``task.get_metric_name``) to compare; None takes the last step."
    every_n_epochs: int | None = None
    "Epoch frequency to run at, by default every epoch."
    dataset_name: str = "data"
    "Gridded dataset to compare."
    high_k: int = Field(default=60, ge=1)
    "Total wavenumber above which ``highk_ratio`` is computed."
    grid_tolerance_deg: float = Field(default=1e-3, gt=0)
    "Tolerance (degrees) when matching the reference grid to the model grid."
    score_dates: list[str] | None = None
    "Extra anchor dates that are scored but not plotted."
    bands: bool = False
    "Also log RMSE and bias per latitude band (NH / Tropics / SH)."
    band_variables: list[str] | None = None
    "Variables scored per band; None scores every variable."
    scores: list[Literal["rmse", "bias", "highk_ratio"]] | None = None
    "Scores to log; None logs ``rmse`` only."
    zonal: ReferenceZonalSchema | None = None
    "Zonal-mean dynamics diagnostics; None turns them off."
    mean_maps: bool = False
    "Plot bias and RMSE maps over all dates."
    surface_pressure_variable: str = "sp"
    "Reference surface pressure (Pa) used to mask levels below ground."
    level_pattern: str = r"^([uvt])_(\d+)$"
    "Regular expression of pressure-level names: group 1 the parameter, group 2 the level in hPa."
    zonal_parameters: dict[Literal["u", "v", "t"], str] | None = None
    "Parameter names of the u, v and t roles, when they differ from ``u``, ``v`` and ``t``."


PlotCallbacks = Annotated[
    GraphFeaturePlotSchema
    | LossCurvePlotSchema
    | PlotLossCorrectedSchema
    | BatchOutputPlotSchema
    | ReferenceComparisonPlotSchema,
    Field(discriminator="target_"),
]


class PlottingFrequency(BaseModel):
    batch: PositiveInt = Field(example=750)
    "Frequency of the plotting in number of batches."
    epoch: PositiveInt = Field(example=5)
    "Frequency of the plotting in number of epochs."


class PlotSettingsSchema(PydanticBaseModel):
    """Rendering settings shared across all plot callbacks in a run.

    These map 1:1 to :class:`PlottingSettings` in ``plot.py`` and are read
    from the ``diagnostics.plot.settings`` config sub-node.
    """

    asynchronous: bool = True
    "Handle plotting tasks without blocking the model training."
    datashader: bool = True
    "Use Datashader to plot."
    projection_kind: str = Field(
        default="equirectangular",
        examples=["equirectangular", "lambert_conformal", "robinson", "mollweide"],
    )
    """Map projection for diagnostics plots.

    Built-in options: ``'equirectangular'`` (no cartopy required) and
    ``'lambert_conformal'`` (auto-fitted to the data domain; requires cartopy).
    Any ``cartopy.crs`` class name in snake_case is also accepted
    (e.g. ``'robinson'``, ``'mollweide'``, ``'orthographic'``); these require
    cartopy and are instantiated with **default constructor arguments** (e.g.
    ``'orthographic'`` centres on longitude/latitude 0). If you need non-default
    parameters, use ``'lambert_conformal'`` (auto-fitted to the data domain) or
    subclass ``MapProjection``.
    Must be ``'equirectangular'`` when ``datashader`` is ``True``.
    """
    colormaps: dict | None = None
    "Variable-specific colormaps keyed by 'default', 'error', or variable name group."
    precip_and_related_fields: list[str] | None = None
    "Names of precipitation and related fields that use a special colormap."


class PlotSchema(PydanticBaseModel):
    settings: PlotSettingsSchema = Field(default_factory=PlotSettingsSchema)
    "Rendering settings (datashader, projection, colormaps, etc.)."
    callbacks: list[PlotCallbacks] = Field(example=[])
    "List of plotting functions to call."
    focus_areas: dict | None = None
    "Named spatial focus areas (lat/lon bounding boxes or node attribute masks)."
    datasets_to_plot: list[str] | None = None
    "Dataset names to include in plots."

    @model_validator(mode="after")
    def _unique_batch_output_tag_infix(self) -> "PlotSchema":
        """Ensure every :class:`BatchOutputPlot` entry produces a unique artifact tag.

        The runtime tag has the form
        ``pred_val_{tag_infix}_{dataset_name}_..._{focus_mask.tag}``, so the
        uniqueness key is ``(tag_infix, tuple(dataset_names), focus_area)``.
        Two callbacks that share this triple would silently overwrite each
        other's logged artifacts.
        """
        from collections import Counter

        keys = [
            (
                cb.tag_infix,
                tuple(cb.dataset_names or []),
                cb.focus_area.model_dump() if cb.focus_area is not None else None,
            )
            for cb in (self.callbacks or [])
            if isinstance(cb, BatchOutputPlotSchema)
        ]
        # dicts are unhashable -> compare as sorted repr for the last element
        hashable = [(k[0], k[1], repr(sorted(k[2].items())) if k[2] else None) for k in keys]
        duplicates = sorted({k for k, n in Counter(hashable).items() if n > 1})
        if duplicates:
            msg = (
                "Every BatchOutputPlot callback must produce a unique artifact tag "
                "(tag_infix, dataset_names, focus_area); duplicates: "
                f"{duplicates}"
            )
            raise ValueError(msg)
        return self


class TimeLimitSchema(BaseModel):
    target_: Literal["anemoi.training.diagnostics.callbacks.stopping.TimeLimit"] = Field(alias="_target_")
    "TimeLimit object from anemoi training diagnostics callbacks."
    limit: int | str
    "Time limit, if int, assumed to be hours, otherwise must be a string with units (e.g. '1h', '30m')."
    record_file: str | None = Field(default=None)
    "File to record the last checkpoint to on exit, if set."


class EarlyStoppingSchema(BaseModel):
    target_: Literal["anemoi.training.diagnostics.callbacks.stopping.EarlyStopping"] = Field(alias="_target_")
    monitor: str = Field(examples=["val_wmse_epoch", "val_wmse/sfc_2t/1"])
    "Metric to monitor"
    min_delta: float = 0.0
    "Minimum change in the monitored quantity to qualify as an improvement."
    patience: int = 3
    "Number of epochs with no improvement after which training will be stopped."
    verbose: bool = False
    "If True, prints a message for each improvement."
    mode: Literal["min", "max"] = "min"
    "One of {'min', 'max'}, changes if minimisation or maximimisation of the metric is 'good'."
    strict: bool = True
    "Whether to crash the training if the monitored quantity is not found."
    check_finite: bool = True
    "Whether to check for NaNs and Infs in the monitored quantity."
    stopping_threshold: float | None = None
    "Stop training immediately once the monitored quantity reaches this threshold."
    divergence_threshold: float | None = None
    "Stop training as soon as the monitored quantity becomes worse than this threshold.."
    check_on_train_epoch_end: bool | None = None
    "Whether to check the stopping criteria at the end of each training epoch."


class Debug(BaseModel):
    anomaly_detection: bool
    "Activate anomaly detection. This will detect and trace back NaNs/Infs, but slow down training."


class CheckpointingSchema(BaseModel):
    save_frequency: int | None
    "Frequency at which to save the checkpoints."
    num_models_saved: int
    "Number of model checkpoint to save. Only the last num_models_saved checkpoints will be kept. \
            If set to -1, all checkpoints are kept"


class CheckpointSchema(BaseModel):
    every_n_minutes: CheckpointingSchema | None = None
    "Checkpointing by time interval."
    every_n_epochs: CheckpointingSchema | None = None
    "Checkpointing by epoch frequency."
    every_n_train_steps: CheckpointingSchema | None = None
    "Checkpointing by training step frequency."
    exclude_hyperparameters: list[str] = Field(default_factory=list)
    "Init arguments of the training module not to store as hyperparameters in the checkpoint. \
            Only those in OPTIONAL_HYPERPARAMETERS_FOR_INFERENCE_CONVERSION can be excluded; none at present. \
            The graph is not a hyperparameter: the model builds it from the config."

    @field_validator("exclude_hyperparameters")
    @classmethod
    def check_exclude_hyperparameters(cls, names: list[str]) -> list[str]:
        unknown = sorted(set(names) - INIT_HYPERPARAMETERS)
        if unknown:
            excludable = sorted(OPTIONAL_HYPERPARAMETERS_FOR_INFERENCE_CONVERSION)
            msg = f"Unknown hyperparameters {unknown} in exclude_hyperparameters. " + (
                f"Choose from {excludable}." if excludable else "No hyperparameter can be excluded at present."
            )
            raise ValueError(msg)

        needed_for_resume = sorted(set(names) & HYPERPARAMETERS_FOR_RESUME)
        if needed_for_resume:
            msg = f"Hyperparameters {needed_for_resume} are needed to resume training and cannot be excluded."
            raise ValueError(msg)

        needed_for_conversion = sorted(set(names) & REQUIRED_HYPERPARAMETERS_FOR_INFERENCE_CONVERSION)
        if needed_for_conversion:
            msg = (
                f"Hyperparameters {needed_for_conversion} are needed by `anemoi-training checkpoint inference` "
                "and cannot be excluded."
            )
            raise ValueError(msg)

        optional_for_conversion = sorted(set(names) & set(OPTIONAL_HYPERPARAMETERS_FOR_INFERENCE_CONVERSION))
        for name in optional_for_conversion:
            LOGGER.warning(
                "Excluding '%s' from the checkpoint hyperparameters: conversion of the training checkpoint through "
                "`anemoi-training checkpoint inference` will require '%s' to be supplied separately. "
                "This can be done through the %s flag.",
                name,
                name,
                OPTIONAL_HYPERPARAMETERS_FOR_INFERENCE_CONVERSION[name],
            )
        return names


class WandbSchema(BaseModel):
    target_: Literal["pytorch_lightning.loggers.wandb.WandbLogger"] = Field(
        default="pytorch_lightning.loggers.wandb.WandbLogger",
        alias="_target_",
    )
    enabled: bool
    "Use Weights & Biases logger."
    offline: bool
    "Run W&B offline."
    log_model: bool | Literal["all"]
    "Log checkpoints created by ModelCheckpoint as W&B artifacts. \
            If True, checkpoints are logged at the end of training. If 'all', checkpoints are logged during training."
    project: str
    "The name of the project to which this run will belong."
    gradients: bool
    "Whether to log the gradients."
    parameters: bool
    "Whether to log the hyper parameters."
    entity: str | None = None
    "Username or team name where to send runs. This entity must exist before you can send runs there."
    interval: PositiveInt | None = Field(default=100)
    "Logging frequency in batches."

    @root_validator(pre=True)
    def clean_entity(cls: type["WandbSchema"], values: dict[str, Any]) -> dict[str, Any]:  # noqa: N805
        if values["enabled"] is False:
            values["entity"] = None
        return values


class MlflowSchema(BaseModel):
    target_: Literal["anemoi.training.diagnostics.mlflow.logger.AnemoiMLflowLogger"] = Field(
        default="anemoi.training.diagnostics.mlflow.logger.AnemoiMLflowLogger",
        alias="_target_",
    )
    enabled: bool
    "Use MLflow logger."
    offline: bool
    "Run MLflow offline. Necessary if no internet access available."
    authentication: bool
    "Whether to authenticate with server or not"
    log_model: bool | Literal["all"] | None = None
    "Log checkpoints created by ModelCheckpoint as MLFlow artifacts. \
            If True, checkpoints are logged at the end of training. If 'all', checkpoints are logged during training."
    tracking_uri: str | None = None
    "Address of local or remote tracking server."
    experiment_name: str
    "Name of experiment."
    project_name: str
    "Name of project."
    system: bool
    "Activate system metrics."
    terminal: bool
    "Log terminal logs to MLflow."
    run_name: str | None
    "Name of run."
    prefix: str = ""
    "Prefix for metric keys logged to MLflow."
    log_hyperparams: bool = True
    "Whether to log hyperparameters."
    on_resume_create_child: bool
    "Whether to create a child run when resuming a run."
    expand_hyperparams: list[str] = Field(default_factory=lambda: ["config"])
    "Keys to expand within params. Any key being expanded will have lists converted according to `expand_iterables`."
    http_max_retries: PositiveInt = Field(example=35)
    "Specifies the maximum number of retries for MLflow HTTP requests, default 35."
    max_params_length: int = MAX_PARAMS_LENGTH
    "Maximum number of hpParams to be logged with mlflow"
    save_dir: str | None = None
    "Directory to save logs to when offline=True, default={system.output.root}/{system.output.logs.mlflow}"

    @root_validator(pre=True)
    def clean_entity(cls: type["MlflowSchema"], values: dict[str, Any]) -> dict[str, Any]:  # noqa: N805
        if values["enabled"] is False:
            values["tracking_uri"] = None
        return values


class AzureMlflowSchema(MlflowSchema):
    target_: Literal["anemoi.training.diagnostics.mlflow.azureml.AnemoiAzureMLflowLogger"] = Field(
        ...,
        alias="_target_",
    )

    # These options are inherited, but either don't't make sense or don't work for Azure
    # so we enforce the required value
    offline: Literal[False]
    terminal: Literal[False]
    # These are specific to Azure
    identity: str | None = None
    "Type of identity to use for logging in with Azure ML."
    resource_group: str | None = None
    "Name of the AzureML resource group"
    workspace_name: str | None = None
    "Name of the AzureML workspace"
    subscription_id: str | None = None
    "AzureML subscription ID"
    azure_log_level: str = "WARNING"
    "Log level for all azure packages (azure-identity, azure-core, etc)"


class LoggingSchema(BaseModel):
    wandb: WandbSchema | None = None
    "W&B logging schema."

    mlflow: Annotated[
        MlflowSchema | AzureMlflowSchema | None,
        Field(discriminator="target_"),
    ] = None
    "MLflow logging schema."

    interval: PositiveInt
    "Logging frequency in batches."

    @model_validator(mode="before")
    def inject_default_targets(cls, values: dict[str, Any]) -> dict[str, Any]:  # noqa: N805

        # ---- MLflow ----
        mlflow_val = values.get("mlflow")
        if mlflow_val is not None:
            mlflow_cfg = OmegaConf.to_container(mlflow_val, resolve=True)
            if isinstance(mlflow_cfg, dict) and "_target_" not in mlflow_cfg:
                mlflow_cfg["_target_"] = "anemoi.training.diagnostics.mlflow.logger.AnemoiMLflowLogger"
                values["mlflow"] = mlflow_cfg

        # ---- W&B ----
        wandb_val = values.get("wandb")
        if wandb_val is not None:
            wandb_cfg = OmegaConf.to_container(wandb_val, resolve=True)
            if isinstance(wandb_cfg, dict) and "_target_" not in wandb_cfg:
                wandb_cfg["_target_"] = "anemoi.training.diagnostics.wandb.logger.AnemoiWandbLogger"
                values["wandb"] = wandb_cfg

        return values


class MemorySchema(BaseModel):
    enabled: bool = Field(example=False)
    "Enable memory report. Default to false."
    steps: PositiveInt = Field(example=5)
    "Frequency of memory profiling. Default to 5."
    warmup: NonNegativeInt = Field(example=2)
    "Number of step to discard before the profiler starts to record traces. Default to 2."
    extra_plots: bool = Field(example=False)
    "Save plots produced with torch.cuda._memory_viz.profile_plot if available. Default to false."
    trace_rank0_only: bool = Field(example=False)
    "Trace only rank 0 from SLURM_PROC_ID. Default to false."


class Snapshot(BaseModel):
    enabled: bool = Field(example=False)
    "Enable memory snapshot recording. Default to false."
    steps: PositiveInt = Field(example=4)
    "Frequency of snapshot. Default to 4."
    warmup: NonNegativeInt = Field(example=0)
    "Number of step to discard before the profiler starts to record traces. Default to 0."


class Profiling(BaseModel):
    enabled: bool = Field(example=False)
    "Enable component profiler. Default to false."
    verbose: bool | None = None
    "Set to true to include the full list of profiled action or false to keep it concise."


class BenchmarkProfilerSchema(BaseModel):
    memory: MemorySchema = Field(default_factory=lambda: MemorySchema())
    "Schema for memory report containing metrics associated with CPU and GPU memory allocation."
    time: Profiling = Field(default_factory=lambda: Profiling(True))
    "Report with metrics of execution time for certain steps across the code."
    speed: Profiling = Field(default_factory=lambda: Profiling(True))
    "Report with metrics of execution speed at training and validation time."
    system: Profiling = Field(default_factory=lambda: Profiling())
    "Report with metrics of GPU/CPU usage, memory and disk usage and total execution time."
    model_summary: Profiling = Field(default_factory=lambda: Profiling())
    "Table summary of layers and parameters of the model."
    snapshot: Snapshot = Field(default_factory=lambda: Snapshot())
    "Memory snapshot if torch.cuda._record_memory_history is available."


class ProgressBarSchema(BaseModel):
    target_: Literal[
        "pytorch_lightning.callbacks.TQDMProgressBar",
        "pytorch_lightning.callbacks.RichProgressBar",
        "anemoi.training.diagnostics.profilers.ProfilerProgressBar",
    ] = Field(alias="_target_")
    "TQDMProgressBar object from pytorch lightning."
    refresh_rate: PositiveInt = Field(default=1)
    "Refresh rate of the progress bar."


class DiagnosticsSchema(BaseModel):
    plot: PlotSchema | None = None
    "Plot schema."
    callbacks: list = Field(default_factory=list, example=[])
    "Callbacks schema."
    benchmark_profiler: BenchmarkProfilerSchema
    "Benchmark profiler schema for `profile` command."
    debug: Debug
    "Debug schema."
    log: LoggingSchema
    "Log schema."
    enable_progress_bar: bool
    "Activate progress bar."
    progress_bar: ProgressBarSchema | None = Field(default=None)
    "Progress bar schema."
    print_memory_summary: bool
    "Print the memory summary."
    enable_checkpointing: bool
    "Allow model to save checkpoints."
    checkpoint: CheckpointSchema = Field(default_factory=CheckpointSchema)
    "Checkpoint settings: save frequencies (every_n_minutes, every_n_epochs, ...) and exclude_hyperparameters."
    check_val_every_n_epoch: PositiveInt = Field(default=1, example=1)
    "Run validation every n epochs."
