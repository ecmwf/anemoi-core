# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import math
from enum import StrEnum
from functools import partial
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    ConfigDict,
    Discriminator,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    Tag,
    field_validator,
    model_validator,
)

from anemoi.models.schemas.schema_utils import DatasetDict
from anemoi.training.utils.enums import EnergyScoreDimension
from anemoi.utils.schemas import BaseModel
from anemoi.utils.schemas.errors import allowed_values


class GenericSchema(BaseModel):
    """Generic Hydra instantiation schema with a required _target_ and arbitrary extra fields."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    target_: str = Field(alias="_target_")
    """Hydra target class or function to instantiate."""


class OptimizerSchema(GenericSchema):
    """Hydra instantiation config for a PyTorch optimizer."""


class LRSchedulerSchema(GenericSchema):
    """Hydra instantiation config for a learning rate scheduler."""


class PLSchedulerSchema(BaseModel):
    """PyTorch Lightning LRSchedulerConfig wrapper fields (interval, monitor, etc.)."""

    model_config = ConfigDict(extra="allow")

    interval: str = "step"
    """Interval at which Lightning calls lr_scheduler_step ('step' or 'epoch'). Defaults to 'step'."""


class GradientClip(BaseModel):
    """Gradient clipping configuration."""

    val: float = 32.0
    "Gradient clipping value."
    algorithm: Annotated[str, AfterValidator(partial(allowed_values, values=["value", "norm"]))] = Field(
        example="value",
    )
    "The gradient clipping algorithm to use"


class WeightAveragingSchema(GenericSchema):
    """Hydra instantiation config for a weight averaging callback (EMA or SWA).

    Example:
        weight_averaging:
          _target_: anemoi.training.diagnostics.callbacks.weight_averaging.EMAWeightAveraging
          decay: 0.999
          update_starting_at_step: 1000

    Stock ``pytorch_lightning.callbacks.*WeightAveraging`` classes can also be used.
    Set ``use_buffers=False`` when the model contains non-floating-point buffers.
    """


class ParameterGroupSchema(BaseModel):
    """Rule that gives optimizer options to the parameters it matches.

    Any extra key is an option of the optimizer, for example ``weight_decay``.
    """

    model_config = ConfigDict(extra="allow")

    name: str = Field(example="no_decay", pattern=r"^[A-Za-z0-9_-]+$")
    """Name of the rule in the logs: letters, digits, ``_`` and ``-``, which MLflow keeps in metric names."""
    match: list[str] | None = None
    """Patterns of parameter names, with the wildcards of ``fnmatch``. One of them must match."""
    ndim: list[NonNegativeInt] | None = None
    """Numbers of dimensions of the parameters. Without ``match``, parameters are selected by this alone."""
    lr_scale: PositiveFloat | None = None
    """Factor on the learning rate of the run."""
    optimizer: str | None = None
    """Name of the child optimizer. Needs ``anemoi.training.optimizers.CompositeOptimizer``."""

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        if not self.match and not self.ndim:
            msg = f"Parameter group '{self.name}' needs 'match' or 'ndim'."
            raise ValueError(msg)
        if reserved := {"lr", "params", "param_names"} & self.model_extra.keys():
            msg = f"Parameter group '{self.name}' cannot set {sorted(reserved)}. Set the learning rate with 'lr_scale'."
            raise ValueError(msg)
        return self

    @property
    def options(self) -> dict[str, Any]:
        """Options that the rule sets."""
        own = {"lr_scale": self.lr_scale, "optimizer": self.optimizer}
        return {key: value for key, value in own.items() if value is not None} | self.model_extra


class OptimizationSchema(BaseModel):
    """Optimizer and LR scheduler configuration."""

    learning_rate: NonNegativeFloat | None = Field(default=None, example=1.0e-3)
    "Peak learning rate for the whole run. Set this or learning_rate_per_replica."
    learning_rate_per_replica: NonNegativeFloat | None = Field(default=None, example=6.25e-5)
    """Peak learning rate per model replica, multiplied by the number of model replicas.
    Set this or learning_rate."""
    learning_rate_minimum: NonNegativeFloat | None = Field(default=None, example=3.0e-7)
    """Minimum learning rate for the whole run, passed to the scheduler as lr_min.
    Set this, learning_rate_per_replica_minimum or neither."""
    learning_rate_per_replica_minimum: NonNegativeFloat | None = Field(default=None, example=3.0e-7)
    """Minimum learning rate per model replica, multiplied by the number of model replicas and
    passed to the scheduler as lr_min. Set this, learning_rate_minimum or neither."""
    optimizer: OptimizerSchema
    """Hydra instantiation config for the optimizer."""
    parameter_groups: list[ParameterGroupSchema] = Field(default_factory=list)
    """Optimizer options for parts of the model. All matching rules apply, later ones override earlier ones."""
    lr_scheduler: LRSchedulerSchema | None = None
    """Hydra instantiation config for the LR scheduler. If None, no scheduler is used."""
    pl_lr_scheduler: PLSchedulerSchema = Field(default_factory=PLSchedulerSchema)
    """PyTorch Lightning LRSchedulerConfig wrapper fields (interval, monitor, etc.)."""


class ExplicitTimes(BaseModel):
    """Time indices for input and output.

    Starts at index 0. Input and output can overlap.
    """

    input: list[NonNegativeInt] = Field(examples=[0, 1])
    "Input time indices."
    target: list[NonNegativeInt] = Field(examples=[2])
    "Target time indices."


class TargetForcing(BaseModel):
    """Forcing parameters for target output times.

    Extra forcing parameters to use as input to distinguish between different target times.
    """

    data: list[str] = Field(examples=["insolation"])
    "List of forcing parameters to use as input to the model at the interpolated step."
    time_fraction: bool = Field(example=True)
    "Use target time as a fraction between input boundary times as input."


class LossScalingSchema(BaseModel):
    default: int = 1
    "Default scaling value applied to the variables loss. Default to 1."
    pl: dict[str, NonNegativeFloat]
    "Scaling value associated to each pressure level variable loss."
    sfc: dict[str, NonNegativeFloat]
    "Scaling value associated to each surface variable loss."


class GeneralVariableLossScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.GeneralVariableLossScaler"] = Field(..., alias="_target_")
    weights: dict[str, float]
    "Weight of each variable."  # Check keys (variables) are read ???


class VariableMaskingScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.VariableMaskingLossScaler"] = Field(..., alias="_target_")
    variables: list[str] = Field(defaultexample=["tp"])
    "Variables to compute the loss over."
    invert: bool = Field(examples=False)
    "Flag to invert the variable mask."


class TendencyScalerTargets(StrEnum):
    stdev = "anemoi.training.losses.scalers.StdevTendencyScaler"
    var = "anemoi.training.losses.scalers.VarTendencyScaler"


class TendencyScalerSchema(BaseModel):
    target_: TendencyScalerTargets = Field(
        example="anemoi.training.losses.scalers.StdevTendencyScaler",
        alias="_target_",
    )
    timestep: str | None = Field(default=None, example="6h")
    "Timestep key used to select tendency statistics for scalers."


class VariableLevelScalerTargets(StrEnum):
    relu_scaler = "anemoi.training.losses.scalers.ReluVariableLevelScaler"
    linear_scaler = "anemoi.training.losses.scalers.LinearVariableLevelScaler"
    polynomial_sclaer = "anemoi.training.losses.scalers.PolynomialVariableLevelScaler"
    no_scaler = "anemoi.training.losses.scalers.NoVariableLevelScaler"


class VariableLevelScalerSchema(BaseModel):
    target_: VariableLevelScalerTargets = Field(
        example="anemoi.training.losses.scalers.ReluVariableLevelScaler",
        alias="_target_",
    )
    group: str = Field(example="pl")
    "Group of variables to scale."
    slope: float = Field(example=1.0)
    "Slope of scaling function."
    y_intercept: float = Field(example=0.001)
    "Y-axis shift of scaling function."


class GraphNodeAttributeScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.GraphNodeAttributeScaler"] = Field(..., alias="_target_")
    nodes_attribute_name: str = Field(example="area_weight")
    "Name of the node attribute to return."
    norm: Literal["unit-max", "unit-sum"] | None = Field(example="unit-sum")
    "Normalisation method applied to the node attribute."


class TimeStepScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.TimeStepScaler"] = Field(..., alias="_target_")
    norm: Literal["unit-max", "unit-sum"] | None = Field(default="unit-sum", example="unit-sum")
    "Normalisation method applied to the weights."
    weights: list[float] = Field(example=[1.0, 1.0])
    "Weights for each time step."


class UniformTimeStepScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.UniformTimeStepScaler"] = Field(..., alias="_target_")


class LeadTimeDecayScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.LeadTimeDecayScaler"] = Field(..., alias="_target_")
    output_lead_times: list[int] = Field(example=[0, 6, 12, 18, 24])
    "Lead times corresponding to each output step."
    decay_factor: float = Field(example=0.1)
    "Decay factor for the lead time weights."
    max_lead_time: int = Field(example=24)
    "Maximum lead time for decay calculation."
    decay_type: Literal["linear", "exponential"] | None = Field(default="linear", example="linear")
    "Type of decay to apply."
    inverse: bool | None = Field(default=False, example=False)
    "If true, weights increase with lead time."
    norm: Literal["unit-max", "unit-sum"] | None = Field(default="unit-sum", example="unit-sum")
    "Normalisation method applied to the weights."


class ReweightedGraphNodeAttributeScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.ReweightedGraphNodeAttributeScaler"] = Field(
        ...,
        alias="_target_",
    )
    nodes_attribute_name: str = Field(example="area_weight")
    "Name of the node attribute to return."
    scaling_mask_attribute_name: str = Field(example="cutout_mask")
    "Name of the node attribute to use as a mask to reweight the reference values."
    weight_frac_of_total: float = Field(example=0.5)
    "Fraction of total weight to assign to nodes within the scaling mask. The remaining weight is distributed among "
    "nodes outside the mask."
    norm: Literal["unit-max", "unit-sum"] | None = Field(example="unit-sum")
    "Normalisation method applied to the node attribute."


class SpectralDimensionScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.SpectralDimensionScaler"] = Field(..., alias="_target_")
    n_spectral_modes: PositiveInt = Field(example=192)
    "Number of modes to average over. For SHT-based losses this is ``truncation + 1`` for PowerSpectrumLoss and "
    "SpectralAMSELoss, and ``(truncation + 1)**2`` for SpectralCRPSLoss, LogSpectralDistance and "
    "FourierCorrelationLoss."
    spectral_dims: PositiveInt | None = Field(default=None, example=192)
    "Length of the spectral dimension as seen by the loss. Defaults to ``n_spectral_modes``. "
    "Set explicitly for losses that keep the full (L, M) dimension flattened."
    norm: Literal["unit-sum", "unit-mean", "l1"] | None = Field(default=None, example=None)
    "Normalisation method applied to the scaler values."


ScalerSchema = (
    GeneralVariableLossScalerSchema
    | VariableLevelScalerSchema
    | VariableMaskingScalerSchema
    | TendencyScalerSchema
    | GraphNodeAttributeScalerSchema
    | TimeStepScalerSchema
    | UniformTimeStepScalerSchema
    | LeadTimeDecayScalerSchema
    | ReweightedGraphNodeAttributeScalerSchema
    | SpectralDimensionScalerSchema
)


class ImplementedLossesUsingBaseLossSchema(StrEnum):
    crps = "anemoi.training.losses.CRPS"
    rmse = "anemoi.training.losses.RMSELoss"
    mse = "anemoi.training.losses.MSELoss"
    mae = "anemoi.training.losses.MAELoss"
    logcosh = "anemoi.training.losses.LogCoshLoss"
    huber = "anemoi.training.losses.HuberLoss"
    bce = "anemoi.training.losses.BinaryCrossEntropyLoss"
    cross_entropy = "anemoi.training.losses.CrossEntropyLoss"
    fcl = "anemoi.training.losses.FourierCorrelationLoss"
    lsd = "anemoi.training.losses.LogSpectralDistance"
    logfft2d = "anemoi.training.losses.LogFFT2Distance"
    spectral_crps = "anemoi.training.losses.SpectralCRPSLoss"
    power_spectrum = "anemoi.training.losses.PowerSpectrumLoss"
    spectral_amse = "anemoi.training.losses.SpectralAMSELoss"
    dtcwt_2d = "anemoi.training.losses.DTCWT2DLoss"


class CheckVariablesCompatibilitySchema(BaseModel):
    """Options forwarded to ``Variable.check_compatibility`` / ``Variable.compatible``.

    Each field may be set to ``True`` to skip the check for all variables, or to a list
    of variable names to skip only those specific variables.
    """

    ignore_units: bool | list[str] = False
    """Ignore unit mismatches.  ``True`` skips all unit checks; a list of variable names
    skips only those variables."""
    ignore_processing_period: bool | list[str] = False
    """Ignore accumulation-period mismatches.  ``True`` skips all period checks; a list of
    variable names skips only those variables."""
    ignore_time_processing: bool | list[str] = False
    """Ignore time-processing type mismatches.  ``True`` skips all time-processing checks;
    a list of variable names skips only those variables."""
    ignore_type_of_level: bool | list[str] = False
    """Ignore mismatches in pressure level status.  ``True`` skips all type-of-level checks;
    a list of variable names skips only those variables."""


class BaseLossSchema(BaseModel):
    target_: ImplementedLossesUsingBaseLossSchema = Field(..., alias="_target_")
    "Loss function object from anemoi.training.losses."
    scalers: list[str] = Field(example=["variable"])  # TODO(Mario): Validate scalers are defined
    "Scalers to include in loss calculation"
    ignore_nans: bool = False
    "Allow nans in the loss and apply methods ignoring nans for measuring the loss."
    gradient_checkpointing: bool = False
    "Recompute this loss in the backward pass instead of keeping its intermediate results."
    predicted_variables: list[str] | None = None
    target_variables: list[str] | None = None
    check_variables_compatibility: CheckVariablesCompatibilitySchema = Field(
        default_factory=CheckVariablesCompatibilitySchema,
    )
    "Options forwarded to ``Variable.check_compatibility`` when checking predicted vs. target variable units."


class CRPSSchema(BaseLossSchema):
    alpha: float = Field(default=0.95, ge=0.0, le=1.0)
    """Factor for linear combination of fair CRPS and standard CRPS.
    Values between 0 and 1 give the almost fair CRPS formulation."""
    backend: Literal["naive", "stable"] = "stable"
    "Backend used for the point-wise CRPS calculation."
    no_autocast: bool = True
    "Deactivate autocast for the kernel CRPS calculation"


class GraphLossMatrixSchema(BaseModel):
    """One graph-backed smoothing matrix definition for multiscale loss."""

    edges_name: tuple[str, str, str]
    edge_weight_attribute: str | None = None
    src_node_weight_attribute: str | None = None
    row_normalize: bool = False


class GraphScoreGraphSchema(BaseModel):
    """Graph edge definition used by graph score losses."""

    model_config = ConfigDict(extra="forbid")

    edges_name: tuple[str, str, str]
    edge_weight_attribute: str | None = None
    src_node_weight_attribute: str | None = None
    row_normalize: bool = False
    validate_row_sums: bool = False


class EnsembleScoreLossSchema(BaseModel):
    """Configuration shared by ensemble score losses."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    scalers: list[str] = Field(default_factory=list, example=["variable"])
    ignore_nans: bool = False
    gradient_checkpointing: bool = False
    "Recompute this loss in the backward pass instead of keeping its intermediate results."
    predicted_variables: list[str] | None = None
    target_variables: list[str] | None = None
    check_variables_compatibility: CheckVariablesCompatibilitySchema = Field(
        default_factory=CheckVariablesCompatibilitySchema,
    )
    no_autocast: bool = True


class GraphScoreLossSchema(EnsembleScoreLossSchema):
    """Configuration shared by graph score losses."""


class GraphEnergyScoreLossSchema(GraphScoreLossSchema):
    target_: Literal["anemoi.training.losses.GraphEnergyScoreLoss"] = Field(..., alias="_target_")
    fair: bool = True
    loss_graph: GraphScoreGraphSchema | None = None


class EnergyScoreLossSchema(EnsembleScoreLossSchema):
    target_: Literal["anemoi.training.losses.EnergyScoreLoss"] = Field(..., alias="_target_")
    fair: bool = True
    norm_over: list[EnergyScoreDimension] = Field(default=["grid"], min_length=1)


class GraphVariogramScoreLossSchema(GraphScoreLossSchema):
    target_: Literal["anemoi.training.losses.GraphVariogramScoreLoss"] = Field(..., alias="_target_")
    loss_graph: GraphScoreGraphSchema
    p: float = Field(default=1.0, gt=0.0)
    fair: bool = True


class GraphEdgeCRPSLossSchema(GraphScoreLossSchema):
    target_: Literal["anemoi.training.losses.GraphEdgeCRPSLoss"] = Field(..., alias="_target_")
    loss_graph: GraphScoreGraphSchema
    alpha: float = Field(default=1.0, ge=0.0, le=1.0)


class GraphEdgeEnergyScoreLossSchema(GraphScoreLossSchema):
    target_: Literal["anemoi.training.losses.GraphEdgeEnergyScoreLoss"] = Field(..., alias="_target_")
    loss_graph: GraphScoreGraphSchema
    fair: bool = True


class GraphLaplacianSmoothnessLossSchema(GraphScoreLossSchema):
    target_: Literal["anemoi.training.losses.GraphLaplacianSmoothnessLoss"] = Field(..., alias="_target_")
    loss_graph: GraphScoreGraphSchema


class MultiscaleConfigDiskSchema(BaseModel):
    """File-based multiscale config: smoothing matrices loaded from .npz files."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    loss_matrices_path: str | None = None
    loss_matrices: list[str | None]
    scalers: list[str] | None = None
    "Scalers to apply to the wrapped loss (delegated to inner per_scale_loss)."


class MultiscaleConfigOnTheFlySchema(BaseModel):
    """On-the-fly multiscale config: smoothing subgraphs built from the main graph."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    num_scales: int | None = None
    base_num_nearest_neighbours: int | None = None
    base_sigma: float | None = None
    scale_factor: int | None = None
    smoothers: dict[str, dict] | None = None

    @model_validator(mode="after")
    def check_num_scales_or_smoothers(self) -> Self:
        if self.smoothers is not None:
            return self

        if self.num_scales is None:
            msg = "MultiscaleConfigOnTheFlySchema requires either 'num_scales' or 'smoothers'."
            raise ValueError(msg)

        missing = [name for name in ("base_num_nearest_neighbours", "base_sigma") if getattr(self, name) is None]
        if missing:
            msg = (
                "MultiscaleConfigOnTheFlySchema with 'num_scales' requires "
                f"{', '.join(repr(name) for name in missing)}."
            )
            raise ValueError(msg)
        return self


def _check_wrapper_ignore_nans(wrapper: str, ignore_nans: bool, inner: BaseModel) -> None:
    """Reject ``ignore_nans`` on a loss wrapper whose inner loss does not ignore NaNs.

    Mirrors ``BaseLossWrapper``: the wrapper's effective ``ignore_nans`` is its own value or-ed with
    the inner loss's, and a wrapper that ignores NaNs around an inner loss that does not is an error.
    The flag is not passed down, so set it on the inner loss.
    """
    if ignore_nans and not inner.ignore_nans:
        msg = (
            f"{wrapper} sets 'ignore_nans: true' but its inner loss does not. "
            "Set 'ignore_nans: true' on the inner loss too (the wrapper does not pass it down)."
        )
        raise ValueError(msg)


class TimeAggregateLossWrapperSchema(BaseModel):
    """Schema for TimeAggregateLossWrapper used inside CombinedLoss."""

    target_: Literal["anemoi.training.losses.aggregate.TimeAggregateLossWrapper"] = Field(..., alias="_target_")
    time_aggregation_types: list[Literal["diff", "mean", "min", "max"]] = Field(min_length=1)
    "Time aggregation operations to apply over the time dimension before computing the loss."
    loss_fn: BaseLossSchema | CRPSSchema
    "Inner loss function applied to each time-aggregated output."
    scalers: list[str] | None = None
    "Scalers to apply to the wrapped loss (delegated to inner loss_fn)."
    ignore_nans: bool = False
    "Allow nans in the loss. Or-ed with ``loss_fn.ignore_nans``; ``true`` requires it on ``loss_fn`` too."
    gradient_checkpointing: bool = False
    "Recompute this loss in the backward pass instead of keeping its intermediate results."

    @field_validator("loss_fn", mode="before")
    @classmethod
    def add_empty_scalers_to_inner(cls, v: Any) -> Any:
        """Inject empty scalers for inner loss if missing; scalers flow through the wrapper.

        This is needed to avoid validation errors on the inner loss when scalers are only defined at the wrapper level.
        """
        if isinstance(v, dict) and "scalers" not in v:
            v["scalers"] = []
        else:
            from omegaconf import DictConfig
            from omegaconf.omegaconf import open_dict

            if isinstance(v, DictConfig) and "scalers" not in v:
                with open_dict(v):
                    v["scalers"] = []
        return v

    @model_validator(mode="after")
    def check_ignore_nans_matches_inner(self) -> Self:
        _check_wrapper_ignore_nans("TimeAggregateLossWrapper", self.ignore_nans, self.loss_fn)
        return self


class MultiScaleLossSchema(BaseModel):
    target_: Literal["anemoi.training.losses.MultiscaleLossWrapper"] = Field(..., alias="_target_")
    per_scale_loss: (
        CRPSSchema
        | TimeAggregateLossWrapperSchema
        | GraphEnergyScoreLossSchema
        | EnergyScoreLossSchema
        | GraphVariogramScoreLossSchema
        | GraphEdgeCRPSLossSchema
        | GraphEdgeEnergyScoreLossSchema
        | BaseLossSchema
    )
    weights: list[float]
    multiscale_config: MultiscaleConfigDiskSchema | MultiscaleConfigOnTheFlySchema | None = None
    sparse_projector_num_chunks: PositiveInt = 1
    ignore_nans: bool = False
    "Allow nans in the loss. Or-ed with ``per_scale_loss.ignore_nans``; ``true`` requires it there too."
    gradient_checkpointing: bool = False
    "Recompute this loss in the backward pass instead of keeping its intermediate results."
    # Deprecated: pass inside multiscale_config instead.
    loss_matrices_path: str | None = None
    loss_matrices: list[str | None] | None = None

    @field_validator("per_scale_loss", mode="before")
    @classmethod
    def add_empty_scalers_to_inner(cls, v: Any) -> Any:
        """Inject empty scalers for inner loss if missing; scalers flow through the wrapper.

        This is needed to avoid validation errors on the inner loss when scalers are only defined at the wrapper level.
        """
        if isinstance(v, dict) and "scalers" not in v:
            v["scalers"] = []
        else:
            from omegaconf import DictConfig
            from omegaconf.omegaconf import open_dict

            if isinstance(v, DictConfig) and "scalers" not in v:
                with open_dict(v):
                    v["scalers"] = []
        return v

    @model_validator(mode="after")
    def check_ignore_nans_matches_inner(self) -> Self:
        _check_wrapper_ignore_nans("MultiscaleLossWrapper", self.ignore_nans, self.per_scale_loss)
        return self

    @model_validator(mode="after")
    def check_no_deprecated_mixed_with_on_the_fly(self) -> Self:
        if isinstance(self.multiscale_config, MultiscaleConfigOnTheFlySchema) and (
            self.loss_matrices is not None or self.loss_matrices_path is not None
        ):
            msg = (
                "Deprecated top-level 'loss_matrices'/'loss_matrices_path' must not be combined "
                "with an on-the-fly 'multiscale_config'. Move file-based keys inside a disk-mode "
                "multiscale_config, or remove the deprecated fields."
            )
            raise ValueError(msg)
        return self


class HuberLossSchema(BaseLossSchema):
    delta: float = 1.0
    "Threshold for Huber loss."


class BinaryCrossEntropyLossSchema(BaseLossSchema):
    focal_gamma: float = Field(default=0.0, ge=0.0)
    "Focusing parameter of the focal term, 0 gives the plain binary cross-entropy."
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    "Weight alpha on positives and 1 - alpha on negatives, no class balancing if not set."
    pos_weight: float = Field(default=1.0, gt=0.0)
    "Extra factor on the positive term."
    eps: float = Field(default=1e-6, gt=0.0, lt=0.5)
    "Predictions are clamped to [eps, 1 - eps]."
    ensemble_mean: bool = False
    "Score the mean of the ensemble members' probabilities instead of each member on its own."


class CrossEntropyLossSchema(BaseLossSchema):
    eps: float = Field(default=1e-6, gt=0.0, lt=1.0)
    "Predicted probabilities are clamped to at least eps."
    ensemble_mean: bool = False
    "Score the mean of the ensemble members' probabilities instead of each member on its own."


class SpectralProjectionConfigSchema(BaseModel):
    """Configuration for sparse projection applied before the spectral transform.

    Exactly one mode must be configured:

    - **File mode**: provide ``matrix_path``.
    - **Edge mode**: provide ``edges_name``.
    - **Target-grid mode**: provide ``num_nearest_neighbours`` and ``sigma``
      together with either ``grid`` or ``node_builder``.
    """

    model_config = ConfigDict(extra="forbid")

    # --- file mode ---
    matrix_path: str | None = None

    # --- edge mode ---
    edges_name: tuple[str, str, str] | None = None

    # --- target-grid mode ---
    num_nearest_neighbours: int | None = None
    sigma: float | None = None
    grid: str | None = None
    node_builder: dict | None = None
    target_node_name: str = "target_grid"

    # --- shared (edge and target-grid modes) ---
    edge_weight_attribute: str | None = None
    src_node_weight_attribute: str | None = None
    row_normalize: bool = False

    @model_validator(mode="after")
    def check_mode(self) -> Self:
        has_matrix = self.matrix_path is not None
        has_edges = self.edges_name is not None
        has_target_grid = self.num_nearest_neighbours is not None

        if has_matrix and has_edges:
            msg = "projection_config: 'matrix_path' and 'edges_name' are mutually exclusive"
            raise ValueError(msg)
        if has_matrix and has_target_grid:
            msg = "projection_config: 'matrix_path' and target-grid keys are mutually exclusive"
            raise ValueError(msg)
        if has_edges and has_target_grid:
            msg = "projection_config: 'edges_name' and target-grid keys are mutually exclusive"
            raise ValueError(msg)
        if not (has_matrix or has_edges or has_target_grid):
            msg = "projection_config must specify 'matrix_path', 'edges_name', or target-grid keys"
            raise ValueError(msg)
        if has_target_grid and self.sigma is None:
            msg = "projection_config: target-grid mode requires 'sigma'"
            raise ValueError(msg)
        if has_target_grid and self.grid is None and self.node_builder is None:
            msg = "projection_config: target-grid mode requires 'grid' or 'node_builder'"
            raise ValueError(msg)
        return self


class SpectralLossSchema(BaseLossSchema):
    """Spectral loss class."""

    transform: Literal["fft2d", "dct2d", "regular_sht", "reduced_sht", "octahedral_sht"] = Field(..., example="fft2d")
    """Type of spectral transform to use."""
    subgrid: tuple[int, int | None] | Literal["output_mask"] | None = None
    """Optional slice or string to select a subgrid before the transform."""
    projection_config: SpectralProjectionConfigSchema | None = None
    """Optional sparse projection applied to the data before the spectral transform."""
    coefficient_magnitude: bool = False
    """For spectral CRPS, compare the moduli of the coefficients rather than their complex values."""

    @model_validator(mode="after")
    def check_subgrid_transform(self) -> Self:
        if self.subgrid is not None and self.transform in ("regular_sht", "reduced_sht", "octahedral_sht"):
            msg = (
                f"subgrid is not supported for the '{self.transform}' transform: "
                "spherical harmonic transforms require the full grid"
            )
            raise ValueError(msg)
        return self

    class Config(BaseModel.Config):
        """Override to allow extra parameters for spectral transforms."""

        extra = "allow"


class WaveletProjectionConfigSchema(SpectralProjectionConfigSchema):
    """Reuse projection modes with constant-preserving wavelet defaults."""

    row_normalize: bool = True
    num_nearest_neighbours: Annotated[int, Field(gt=0, strict=True)] | None = None
    sigma: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_wavelet_mode(self) -> Self:
        """Reject conflicting or unused target-grid options."""
        if self.node_builder is not None and self.grid is not None:
            msg = "projection_config: 'grid' and 'node_builder' are mutually exclusive"
            raise ValueError(msg)
        if (self.matrix_path is not None or self.edges_name is not None) and any(
            value is not None for value in (self.sigma, self.grid, self.node_builder)
        ):
            msg = "projection_config: file/edge and target-grid options are mutually exclusive"
            raise ValueError(msg)
        if self.matrix_path is not None and (
            self.edge_weight_attribute is not None or self.src_node_weight_attribute is not None
        ):
            msg = "projection_config: weight attributes are not supported in matrix-file mode"
            raise ValueError(msg)
        return self


class WaveletTransformSchema(BaseModel):
    """Backend configuration for a two-dimensional DTCWT."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["pytorch_wavelets"] = "pytorch_wavelets"
    biort: str = "near_sym_b"
    qshift: str = "qshift_b"


class DTCWT2DLossSchema(BaseLossSchema):
    """2D DTCWT loss with optional projection and NaN handling."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    target_: Literal["anemoi.training.losses.DTCWT2DLoss"] = Field(..., alias="_target_")
    scalers: list[str] = Field(default_factory=list)
    grid_shape: tuple[Annotated[int, Field(ge=2)], Annotated[int, Field(ge=2)]]
    J: PositiveInt | None = None
    "Number of wavelet decomposition levels; at most ceil(log2(min(grid_shape)))."
    transform: WaveletTransformSchema = Field(default_factory=WaveletTransformSchema)
    scale_weights: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = None
    eps: float = Field(default=1e-8, gt=0, allow_inf_nan=False)
    nan_handling: Literal["strict", "pooled"] | None = None
    "NaN handling strategy; setting it enables NaN handling."
    subgrid: tuple[NonNegativeInt, int | None] | Literal["output_mask"] | None = None
    projection_config: WaveletProjectionConfigSchema | None = None
    transform_prediction_and_target_separately: bool | None = None
    separate_transform_gridpoint_threshold: PositiveInt = 1_000_000
    transform_field_chunk_size: PositiveInt | None = None

    @model_validator(mode="after")
    def check_decomposition_depth(self) -> Self:
        """Reject decompositions beyond the shorter grid dimension's natural depth."""
        max_levels = (min(self.grid_shape) - 1).bit_length()
        if self.J is not None and max_levels < self.J:
            recommended_levels = max(1, int(math.log2(min(self.grid_shape))) - 3)
            msg = (
                f"J must not exceed {max_levels} for grid_shape={self.grid_shape}; got J={self.J}. "
                f"The recommended default is J={recommended_levels} for grid_shape={self.grid_shape}, "
                "which preserves more spatial resolution at the coarsest level."
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def check_projection_options(self) -> Self:
        """Validate subgrid and projection options."""
        if isinstance(self.subgrid, tuple) and self.subgrid[1] is not None and self.subgrid[1] <= self.subgrid[0]:
            msg = "subgrid end must be greater than its start"
            raise ValueError(msg)
        return self


_LOSS_DISCRIMINATOR_TAGS = {
    "anemoi.training.losses.combined.CombinedLoss": "combined",
    "anemoi.training.losses.MultiscaleLossWrapper": "multiscale",
    "anemoi.training.losses.CRPS": "crps",
    "anemoi.training.losses.GraphEnergyScoreLoss": "graph_energy_score",
    "anemoi.training.losses.EnergyScoreLoss": "energy_score",
    "anemoi.training.losses.GraphVariogramScoreLoss": "graph_variogram_score",
    "anemoi.training.losses.GraphEdgeCRPSLoss": "graph_edge_crps",
    "anemoi.training.losses.GraphEdgeEnergyScoreLoss": "graph_edge_energy_score",
    "anemoi.training.losses.GraphLaplacianSmoothnessLoss": "graph_laplacian_smoothness",
    "anemoi.training.losses.FourierCorrelationLoss": "spectral",
    "anemoi.training.losses.LogSpectralDistance": "spectral",
    "anemoi.training.losses.LogFFT2Distance": "spectral",
    "anemoi.training.losses.SpectralCRPSLoss": "spectral",
    "anemoi.training.losses.PowerSpectrumLoss": "spectral",
    "anemoi.training.losses.SpectralAMSELoss": "spectral",
    "anemoi.training.losses.DTCWT2DLoss": "wavelet",
    "anemoi.training.losses.HuberLoss": "huber",
    "anemoi.training.losses.BinaryCrossEntropyLoss": "bce",
    "anemoi.training.losses.CrossEntropyLoss": "cross_entropy",
    "anemoi.training.losses.aggregate.TimeAggregateLossWrapper": "time_aggregate",
}


def _loss_discriminator(v: Any) -> str:
    target = v.get("_target_", "") if hasattr(v, "get") else getattr(v, "target_", "")
    return _LOSS_DISCRIMINATOR_TAGS.get(target, "base")


class CombinedLossSchema(BaseLossSchema):
    """Schema for CombinedLoss.

    Top-level ``scalers`` act as defaults for sub-losses that don't specify their own.
    Sub-losses that explicitly set ``scalers`` override the parent value.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    target_: Literal["anemoi.training.losses.combined.CombinedLoss"] = Field(..., alias="_target_")
    "CombinedLoss target."
    scalers: list[str] = Field(default_factory=list, example=["variable"])
    "Optional top-level scalers propagated to sub-losses that don't define their own."
    losses: list[
        Annotated[
            Annotated[BaseLossSchema, Tag("base")]
            | Annotated[HuberLossSchema, Tag("huber")]
            | Annotated[BinaryCrossEntropyLossSchema, Tag("bce")]
            | Annotated[CrossEntropyLossSchema, Tag("cross_entropy")]
            | Annotated[CRPSSchema, Tag("crps")]
            | Annotated[GraphEnergyScoreLossSchema, Tag("graph_energy_score")]
            | Annotated[EnergyScoreLossSchema, Tag("energy_score")]
            | Annotated[GraphVariogramScoreLossSchema, Tag("graph_variogram_score")]
            | Annotated[GraphEdgeCRPSLossSchema, Tag("graph_edge_crps")]
            | Annotated[GraphEdgeEnergyScoreLossSchema, Tag("graph_edge_energy_score")]
            | Annotated[GraphLaplacianSmoothnessLossSchema, Tag("graph_laplacian_smoothness")]
            | Annotated[SpectralLossSchema, Tag("spectral")]
            | Annotated[DTCWT2DLossSchema, Tag("wavelet")]
            | Annotated[MultiScaleLossSchema, Tag("multiscale")]
            | Annotated[TimeAggregateLossWrapperSchema, Tag("time_aggregate")],
            Discriminator(_loss_discriminator),
        ]
    ] = Field(min_length=1)
    "Losses to combine, can be any of the normal losses."
    loss_weights: list[int | float] | None = None
    "Weightings of losses, if not set, all losses are weighted equally."

    @model_validator(mode="before")
    @classmethod
    def propagate_scalers_to_children(cls, data: Any) -> Any:
        """Propagate parent scalers to sub-losses that don't specify their own.

        MultiscaleLossWrapper is skipped because it manages scalers via per_scale_loss.
        """
        from omegaconf import DictConfig
        from omegaconf.omegaconf import open_dict

        parent_scalers = data.get("scalers", []) if hasattr(data, "get") else []
        if not parent_scalers:
            return data

        losses = data.get("losses", []) if hasattr(data, "get") else []
        for loss in losses:
            if not hasattr(loss, "get"):
                continue
            target = loss.get("_target_", "")
            # MultiscaleLossWrapper manages scalers on per_scale_loss, not at top level
            if "MultiscaleLossWrapper" in str(target):
                continue
            if "scalers" not in loss:
                if isinstance(loss, DictConfig):
                    with open_dict(loss):
                        loss["scalers"] = list(parent_scalers)
                elif isinstance(loss, dict):
                    loss["scalers"] = list(parent_scalers)
        return data

    @model_validator(mode="after")
    def check_length_of_weights_and_losses(self) -> Self:
        """Check that the number of losses and weights match, or if not set, skip."""
        losses, loss_weights = self.losses, self.loss_weights
        if loss_weights is not None and len(losses) != len(loss_weights):
            error_msg = "Number of losses and weights must match"
            raise ValueError(error_msg)
        return self


LossSchemas = Annotated[
    Annotated[BaseLossSchema, Tag("base")]
    | Annotated[HuberLossSchema, Tag("huber")]
    | Annotated[BinaryCrossEntropyLossSchema, Tag("bce")]
    | Annotated[CrossEntropyLossSchema, Tag("cross_entropy")]
    | Annotated[CombinedLossSchema, Tag("combined")]
    | Annotated[CRPSSchema, Tag("crps")]
    | Annotated[GraphEnergyScoreLossSchema, Tag("graph_energy_score")]
    | Annotated[EnergyScoreLossSchema, Tag("energy_score")]
    | Annotated[GraphVariogramScoreLossSchema, Tag("graph_variogram_score")]
    | Annotated[GraphEdgeCRPSLossSchema, Tag("graph_edge_crps")]
    | Annotated[GraphEdgeEnergyScoreLossSchema, Tag("graph_edge_energy_score")]
    | Annotated[GraphLaplacianSmoothnessLossSchema, Tag("graph_laplacian_smoothness")]
    | Annotated[SpectralLossSchema, Tag("spectral")]
    | Annotated[DTCWT2DLossSchema, Tag("wavelet")]
    | Annotated[TimeAggregateLossWrapperSchema, Tag("time_aggregate")]
    | Annotated[MultiScaleLossSchema, Tag("multiscale")],
    Discriminator(_loss_discriminator),
]


class ImplementedStrategiesUsingBaseDDPStrategySchema(StrEnum):
    ddp_ens = "anemoi.training.distributed.strategy.DDPEnsGroupStrategy"
    ddp = "anemoi.training.distributed.strategy.DDPGroupStrategy"


class SingleDeviceStrategySchema(BaseModel):
    target_: Literal["anemoi.training.distributed.single.SingleDeviceStrategy"] = Field(..., alias="_target_")
    "Hydra target for the single device strategy."
    device: str = "auto"
    "Device to use for training."
    model_config = ConfigDict(extra="ignore")


class BaseDDPStrategySchema(BaseModel):
    """Strategy configuration."""

    target_: ImplementedStrategiesUsingBaseDDPStrategySchema = Field(..., alias="_target_")
    num_gpus_per_model: PositiveInt = Field(example=2)
    "Number of GPUs per model."
    read_group_size: PositiveInt = Field(example=1)
    "Number of GPUs per reader group. Defaults to number of GPUs."
    use_local_synchronization: bool = Field(default=True, example=True)
    "Use synchronization local to the group when creating process groups."
    broadcast_buffers: bool = Field(default=False, example=False)
    "Broadcast model buffers at the start of each iteration. Defaults to False."
    static_graph: bool = Field(default=False, example=False)
    """Tell DDP that the same parameters are trained in every step. Can be faster for large models, but must be
    false when training.accum_grad_batches > 1."""
    find_unused_parameters: bool = Field(default=True, example=True)
    """Let DDP check every step for parameters that receive no gradient. Together with static_graph: false,
    DDP sums the gradients in the same groups in every step, so a resumed run continues bitwise identically."""


class DDPEnsGroupStrategyStrategySchema(BaseDDPStrategySchema):
    """Strategy object from anemoi.training.strategy."""

    num_gpus_per_ensemble: PositiveInt = Field(example=2)
    "Number of GPUs per ensemble."


StrategySchemas = BaseDDPStrategySchema | DDPEnsGroupStrategyStrategySchema | SingleDeviceStrategySchema

VariableGroupType = dict[str, str | list[str] | dict[str, str | bool | list[str | int]]] | None


class CheckpointPipelineSchema(BaseModel):
    """Declarative checkpoint pipeline consumed by ``build_checkpoint_pipeline``.

    Each block is a Hydra ``_target_`` config: at most one acquisition ``source`` and
    one ``loading`` strategy, plus an ordered list of ``modifiers`` applied after
    loading. A ``None`` field configures no checkpoint pipeline (a fresh run).
    """

    source: GenericSchema | None = Field(default=None)
    "Acquisition source stage (LocalSource / RunIdSource / S3Source / HTTPSource)."
    loading: GenericSchema | None = Field(default=None)
    "Loading strategy stage (WeightsOnlyLoader / TransferLearningLoader / WarmStartLoader / ColdStartLoader)."
    modifiers: list[GenericSchema] | None = Field(default=None)
    "Ordered model-modifier stages applied after loading (e.g. FreezingModifierStage)."


class LossGradientScalingSchema(BaseModel):
    enabled: bool = False
    "Rescale the loss gradient so that every active output variable gets the same gradient norm."
    power: NonNegativeFloat = 1.0
    "Exponent of the inverse per-variable gradient norm: 1 equalises the norms, 0 leaves the gradient unchanged."
    max_gain: float | None = Field(default=None, ge=1.0)
    "Upper bound on the weight of the weakest variable relative to the strongest one. Null for no bound."


class BaseTrainingSchema(BaseModel):
    """Training configuration."""

    seed: NonNegativeInt | None = Field(default=None, example=None)
    """Base seed of all random number generators. If null, a run continuing from a checkpoint takes the
    checkpoint's seed and a new run draws one. A seed that differs from the checkpoint's changes the rest of the
    interrupted epoch."""
    check_variables_compatibility: CheckVariablesCompatibilitySchema = Field(
        default_factory=CheckVariablesCompatibilitySchema,
    )
    "Options forwarded to ``Variable.check_compatibility`` when checking checkpoint vs. current dataset (fine-tuning)."
    allow_variable_subset: bool = Field(default=False)
    "Allow fine-tuning into a model with FEWER variables (issue #838). When True, a checkpoint"
    " whose variable set is a superset of the current dataset's is accepted instead of raising,"
    " provided the shared variables keep the same relative order; the variable-dependent layers"
    " are re-initialised for the reduced set. Default False keeps the strict variable-order check."
    checkpoint: CheckpointPipelineSchema | None = Field(default=None)
    "Checkpoint pipeline configuration consumed by build_checkpoint_pipeline: an"
    " acquisition source under `source`, a loading strategy under `loading`, and/or an"
    " ordered list of model `modifiers`, each a Hydra `_target_` block. None configures"
    " no checkpoint pipeline (a fresh run)."
    deterministic: bool = Field(default=False)
    "This flag sets torch.backends.cudnn.deterministic. It may reduce nondeterminism, but does not guarantee exact"
    " reproducibility."
    precision: str = Field(default="16-mixed")
    "Precision"
    preferred_blas_backend: str | None = Field(default=None)
    "Optionally override PyTorch's default BLAS backend."
    float32_matmul_precision: Literal["highest", "high", "medium"] = Field(default="high")
    "Precision of float32 matrix products, passed to torch.set_float32_matmul_precision. With 'high', the products"
    " may use TF32."
    accum_grad_batches: PositiveInt = Field(default=1)
    """Accumulates gradients over k batches before stepping the optimizer.
    K >= 1 (if K == 1 then no accumulation). The effective bacthsize becomes num-device * k."""
    num_sanity_val_steps: NonNegativeInt = Field(example=6)
    "Sanity check runs n batches of val before starting the training routine."
    gradient_clip: GradientClip
    "Config for gradient clipping."
    strategy: StrategySchemas
    "Strategy to use."
    training_loss: DatasetDict[LossSchemas]
    "Training loss configuration."
    loss_gradient_checkpointing: bool = True
    "Recompute the whole loss and metric computation in the backward pass instead of keeping its intermediate"
    " results. Single losses can be recomputed on their own with ``gradient_checkpointing: true`` in their config."
    weight_averaging: WeightAveragingSchema | None = Field(default=None)
    "Config for weight averaging (SWA or EMA). Set to null to disable."
    loss_gradient_scaling: LossGradientScalingSchema = Field(default_factory=LossGradientScalingSchema)
    "Dynamic rescaling of the loss gradient per output variable. A bare bool sets `enabled`."
    scalers: DatasetDict[dict[str, ScalerSchema]]
    "Scalers to use in the computation of the loss and validation scores."
    validation_metrics: DatasetDict[dict[str, LossSchemas] | None]
    "List of validation metrics configurations."
    variable_groups: DatasetDict[VariableGroupType]
    "Groups for variable loss scaling"
    max_epochs: PositiveInt | None = None
    "Maximum number of epochs, stops earlier if max_steps is reached first."
    max_steps: PositiveInt = 150000
    "Maximum number of steps, stops earlier if max_epochs is reached first."
    optimization: OptimizationSchema
    "Optimizer and LR scheduler configuration."
    metrics: DatasetDict[list[str]]
    "List of metrics"
    ensemble_size_per_device: PositiveInt = 1
    "Number of ensemble members per device. Default is 1 for non-ensemble forecasting."

    @model_validator(mode="after")
    def check_static_graph_without_accumulation(self) -> Self:
        """DDP's static graph does not support accumulating gradients over several batches."""
        if self.accum_grad_batches > 1 and getattr(self.strategy, "static_graph", False):
            error_msg = "training.strategy.static_graph must be false when training.accum_grad_batches > 1."
            raise ValueError(error_msg)
        return self

    @field_validator("loss_gradient_scaling", mode="before")
    @classmethod
    def coerce_loss_gradient_scaling(cls, v: Any) -> Any:
        """Accept the legacy bool form of `loss_gradient_scaling`."""
        return {"enabled": v} if isinstance(v, bool) else v


class SingleTrainingMethodSchema(BaseModel):
    target_: Literal["anemoi.training.train.methods.SingleTraining"] = Field(..., alias="_target_")
    "Hydra target for the single training method."


class EnsembleTrainingMethodSchema(BaseModel):
    target_: Literal["anemoi.training.train.methods.EnsembleTraining"] = Field(..., alias="_target_")
    "Hydra target for the ensemble training method."


class TransportTrainingMethodSchema(BaseModel):
    target_: Literal["anemoi.training.train.methods.TransportTraining"] = Field(..., alias="_target_")
    "Hydra target for the transport training method."


def _training_method_discriminator(v: Any) -> str:
    method = v.get("method", {}) if hasattr(v, "get") else getattr(v, "method", None)
    return method.get("_target_", "") if hasattr(method, "get") else getattr(method, "target_", "")


class SingleTrainingSchema(BaseTrainingSchema):
    method: SingleTrainingMethodSchema
    "Training method."


class EnsembleTrainingSchema(BaseTrainingSchema):
    method: EnsembleTrainingMethodSchema
    "Training method."


class TransportTrainingConfigSchema(BaseModel):
    training_condition: dict = Field(..., examples=[{"distribution": "karras", "sigma_max": 100.0}])
    """Distribution of the noise level (EDM) or time (flow matching) drawn once per sample and member during
    training: ``distribution`` names a registered distribution, the other keys are its settings. The objective
    and the prediction mode come from the model."""


class TransportTrainingSchema(BaseTrainingSchema):
    method: TransportTrainingMethodSchema
    "Training method."
    transport: TransportTrainingConfigSchema
    "Transport training configuration."


TrainingSchema = Annotated[
    Annotated[SingleTrainingSchema, Tag("anemoi.training.train.methods.SingleTraining")]
    | Annotated[EnsembleTrainingSchema, Tag("anemoi.training.train.methods.EnsembleTraining")]
    | Annotated[TransportTrainingSchema, Tag("anemoi.training.train.methods.TransportTraining")],
    Discriminator(_training_method_discriminator),
]
