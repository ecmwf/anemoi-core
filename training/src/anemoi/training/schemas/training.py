# (C) Copyright 2024-2025 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from enum import Enum
from functools import partial
from typing import Annotated
from typing import Any
from typing import Literal
from typing import Self

from pydantic import AfterValidator
from pydantic import BaseModel as PydanticBaseModel
from pydantic import Discriminator
from pydantic import Field
from pydantic import NonNegativeFloat
from pydantic import NonNegativeInt
from pydantic import PositiveFloat
from pydantic import PositiveInt
from pydantic import field_validator
from pydantic import model_validator

from anemoi.training.schemas.schema_utils import DatasetDict
from anemoi.utils.schemas import BaseModel
from anemoi.utils.schemas.errors import allowed_values


class GradientClip(BaseModel):
    """Gradient clipping configuration."""

    val: float = 32.0
    "Gradient clipping value."
    algorithm: Annotated[str, AfterValidator(partial(allowed_values, values=["value", "norm"]))] = Field(
        example="value",
    )
    "The gradient clipping algorithm to use"


class SWA(BaseModel):
    """Stochastic weight averaging configuration.

    See https://pytorch.org/blog/stochastic-weight-averaging-in-pytorch/
    """

    enabled: bool = Field(example=False)
    "Enable stochastic weight averaging."
    lr: NonNegativeFloat = Field(example=1.0e-4)
    "Learning rate for SWA."


class EMA(BaseModel):
    """Exponential moving average of the model weights.

    When enabled, one shadow copy of the model weights is kept per half-life and updated at every
    optimiser step. Each saved inference checkpoint then gets one EMA sibling per half-life, named
    `inference-ema<halflife>-<lightning name>`, so evaluation can compare the smoothed weights
    against the raw ones. Disabled by default, and a no-op when disabled.
    """

    enabled: bool = False
    "Enable the exponential moving average of the model weights."
    halflife_steps: list[PositiveInt] = Field(default_factory=lambda: [2000, 10000])
    "Half-lives in optimiser steps; one shadow copy of the weights is kept per entry."
    warmup: bool = True
    "Ramp the half-life up as min(H, warmup_ratio * step) so the average is not anchored to a stale initial copy."
    warmup_ratio: PositiveFloat = 0.2
    "Fraction of the optimiser steps taken so far that the effective half-life may reach back to during warmup."
    device: Literal["cuda", "cpu"] = "cuda"
    "Where the shadow copies live. 'cpu' saves GPU memory and costs a transfer per update."
    update_every: PositiveInt = 1
    "Update the shadow copies every k optimiser steps; the decay is raised to k so the half-life is unchanged."
    log_every: NonNegativeInt = 1000
    "Log the RMS relative distance between the EMA and the raw weights every k optimiser steps; 0 disables."
    export_keep_every: NonNegativeInt = 0
    "Keep EMA inference exports only at steps that are multiples of k, plus the newest; 0 keeps every export."
    skip_raw_export: bool = False
    "Do not write the raw-weights inference export at each save (the EMA exports and the training checkpoint remain)."


class Rollout(BaseModel):
    """Rollout configuration."""

    start: NonNegativeInt = Field(example=1)
    "Number of rollouts to start with."
    epoch_increment: NonNegativeInt = Field(example=0)
    "Number of epochs to increment the rollout."
    max: NonNegativeInt = Field(example=1)
    "Maximum number of rollouts."


class LR(BaseModel):
    """Learning rate configuration.

    Changes in per-gpu batch_size should come with a rescaling of the local_lr,
    in order to keep a constant global_lr global_lr = local_lr * num_gpus_per_node * num_nodes / gpus_per_model.
    """

    rate: NonNegativeFloat = Field(example=0.625e-4)  # TODO(Helen): Could be computed by pydantic
    "Initial learning rate. Is adjusteed according to the hardware configuration"
    iterations: NonNegativeInt = Field(example=300000)
    "Number of iterations."
    min: NonNegativeFloat = Field(example=3e-7)
    "Minimum learning rate."
    warmup: NonNegativeInt = Field(example=1000)
    "Number of warm up iteration. Default to 1000."


class OptimizerSchema(PydanticBaseModel):
    """Choosing the PydanticBaseModel to allow extra inputs."""

    target_: str = Field(..., alias="_target_")
    """Full path to the optimizer class, e.g. `torch.optim.AdamW`."""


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


class NaNMaskScalerSchema(BaseModel):
    target_: Literal["anemoi.training.losses.scalers.NaNMaskScaler"] = Field(..., alias="_target_")
    use_processors_tendencies: bool = Field(default=False)
    "Flag to include processors for tendencies when building the loss mask."


class TendencyScalerTargets(str, Enum):
    stdev = "anemoi.training.losses.scalers.StdevTendencyScaler"
    var = "anemoi.training.losses.scalers.VarTendencyScaler"


class TendencyScalerSchema(BaseModel):
    target_: TendencyScalerTargets = Field(
        example="anemoi.training.losses.scalers.StdevTendencyScaler",
        alias="_target_",
    )
    timestep: str | None = Field(default=None, example="6h")
    "Timestep key used to select tendency statistics for scalers."


class VariableLevelScalerTargets(str, Enum):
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
    nodes_name: str = Field(example="data")
    "Name of the nodes to take the attribute from."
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
    multistep_output: PositiveInt = Field(example=5)
    "Number of output time steps."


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
    nodes_name: str = Field(example="data")
    "Name of the nodes to take the attribute from."
    nodes_attribute_name: str = Field(example="area_weight")
    "Name of the node attribute to return."
    scaling_mask_attribute_name: str = Field(example="cutout_mask")
    "Name of the node attribute to use as a mask to reweight the reference values."
    weight_frac_of_total: float = Field(example=0.5)
    "Fraction of total weight to assign to nodes within the scaling mask. The remaining weight is distributed among "
    "nodes outside the mask."
    norm: Literal["unit-max", "unit-sum"] | None = Field(example="unit-sum")
    "Normalisation method applied to the node attribute."


ScalerSchema = (
    GeneralVariableLossScalerSchema
    | VariableLevelScalerSchema
    | VariableMaskingScalerSchema
    | TendencyScalerSchema
    | NaNMaskScalerSchema
    | GraphNodeAttributeScalerSchema
    | TimeStepScalerSchema
    | UniformTimeStepScalerSchema
    | LeadTimeDecayScalerSchema
    | ReweightedGraphNodeAttributeScalerSchema
)


class ImplementedLossesUsingBaseLossSchema(str, Enum):
    kcrps = "anemoi.training.losses.kcrps.KernelCRPS"
    afkcrps = "anemoi.training.losses.kcrps.AlmostFairKernelCRPS"
    rmse = "anemoi.training.losses.RMSELoss"
    mse = "anemoi.training.losses.MSELoss"
    weighted_mse = "anemoi.training.losses.WeightedMSELoss"
    mae = "anemoi.training.losses.MAELoss"
    logcosh = "anemoi.training.losses.LogCoshLoss"
    huber = "anemoi.training.losses.HuberLoss"
    combined = "anemoi.training.losses.combined.CombinedLoss"
    fcl = "anemoi.training.losses.spectral.FourierCorrelationLoss"
    lsd = "anemoi.training.losses.spectral.LogSpectralDistance"


class BaseLossSchema(BaseModel):
    target_: ImplementedLossesUsingBaseLossSchema = Field(..., alias="_target_")
    "Loss function object from anemoi.training.losses."
    scalers: list[str] = Field(example=["variable"])  # TODO(Mario): Validate scalers are defined
    "Scalars to include in loss calculation"
    ignore_nans: bool = False
    "Allow nans in the loss and apply methods ignoring nans for measuring the loss."


class KernelCRPSSchema(BaseLossSchema):
    fair: bool = True
    "Calculate a 'fair' (unbiased) score - ensemble variance component weighted by (ens-size-1)^-1"


class AlmostFairKernelCRPSSchema(BaseLossSchema):
    alpha: float = 1.0
    """Factor for linear combination of fair (unbiased, ensemble variance component
    weighted by (ens-size-1)^-1) and standard CRPS (1.0 = fully fair, 0.0 = fully unfair)"""
    no_autocast: bool = True
    "Deactivate autocast for the kernel CRPS calculation"


class MultiScaleLossSchema(BaseModel):
    target_: Literal["anemoi.training.losses.MultiscaleLossWrapper"] = Field(..., alias="_target_")
    per_scale_loss: AlmostFairKernelCRPSSchema | KernelCRPSSchema
    weights: list[float]
    loss_matrices_path: str
    loss_matrices: list[str | None]

    @field_validator("weights")
    @classmethod
    def validate_weights_length(cls, v: list[float], info: Any) -> list[float]:
        if "loss_matrices" in info.data:
            assert len(v) == len(info.data["loss_matrices"]), "weights must have same length as loss_matrices"
        return v


class HuberLossSchema(BaseLossSchema):
    delta: float = 1.0
    "Threshold for Huber loss."


class SpectralLossSchema(BaseLossSchema):
    """Spectral loss class."""

    transform: Literal["fft2d", "sht"] = Field(..., example="fft2d")
    """Type of spectral transform to use."""

    class Config(BaseModel.Config):
        """Override to allow extra parameters for spectral transforms."""

        extra = "allow"


class CombinedLossSchema(BaseLossSchema):
    losses: list[BaseLossSchema | SpectralLossSchema] = Field(min_length=1)
    "Losses to combine, can be any of the normal losses."
    loss_weights: list[int | float] | None = None
    "Weightings of losses, if not set, all losses are weighted equally."

    @field_validator("losses", mode="before")
    @classmethod
    def add_empty_scalers(cls, losses: Any) -> Any:
        """Add empty scalers to loss functions, as scalers can be set at top level."""
        from omegaconf.omegaconf import open_dict

        for loss in losses:
            if "scalers" not in loss:
                with open_dict(loss):
                    loss["scalers"] = []
        return losses

    @model_validator(mode="after")
    def check_length_of_weights_and_losses(self) -> Self:
        """Check that the number of losses and weights match, or if not set, skip."""
        losses, loss_weights = self.losses, self.loss_weights
        if loss_weights is not None and len(losses) != len(loss_weights):
            error_msg = "Number of losses and weights must match"
            raise ValueError(error_msg)
        return self


LossSchemas = (
    BaseLossSchema
    | HuberLossSchema
    | CombinedLossSchema
    | AlmostFairKernelCRPSSchema
    | KernelCRPSSchema
    | SpectralLossSchema
    | MultiScaleLossSchema
    | None
    | None
)


class ImplementedStrategiesUsingBaseDDPStrategySchema(str, Enum):
    ddp_ens = "anemoi.training.distributed.strategy.DDPEnsGroupStrategy"
    ddp = "anemoi.training.distributed.strategy.DDPGroupStrategy"


class BaseDDPStrategySchema(BaseModel):
    """Strategy configuration."""

    target_: ImplementedStrategiesUsingBaseDDPStrategySchema = Field(..., alias="_target_")
    num_gpus_per_model: PositiveInt = Field(example=2)
    "Number of GPUs per model."
    read_group_size: PositiveInt = Field(example=1)
    "Number of GPUs per reader group. Defaults to number of GPUs."


class DDPEnsGroupStrategyStrategySchema(BaseDDPStrategySchema):
    """Strategy object from anemoi.training.strategy."""

    num_gpus_per_ensemble: PositiveInt = Field(example=2)
    "Number of GPUs per ensemble."


StrategySchemas = BaseDDPStrategySchema | DDPEnsGroupStrategyStrategySchema

VariableGroupType = dict[str, str | list[str] | dict[str, str | bool | list[str | int]]] | None


class UpdateDsStatsOnCkptLoadSchema(BaseModel):
    """Configuration for updating processor statistics on checkpoint load."""

    states: bool = Field(default=False, example=False)
    "Rebuild state pre/post-processing statistics from the current dataset."
    tendencies: bool = Field(default=True, example=True)
    "Rebuild tendency pre/post-processing statistics from the current dataset."


class BaseTrainingSchema(BaseModel):
    """Training configuration."""

    "This flag picks a task to train for, examples: forecaster, autoencoder, interpolator.."
    run_id: str | None = Field(example=None)
    "Run ID: used to resume a run from a checkpoint, either last.ckpt or specified in system.input.warm_start."
    fork_run_id: str | None = Field(example=None)
    "Run ID to fork from, either last.ckpt or specified in system.input.warm_start."
    load_weights_only: bool = Field(example=False)
    "Load only the weights from the checkpoint, not the optimiser state."
    transfer_learning: bool = Field(example=False)
    "Flag to activate transfer learning mode when loading a checkpoint."
    update_ds_stats_on_ckpt_load: UpdateDsStatsOnCkptLoadSchema = Field(default_factory=UpdateDsStatsOnCkptLoadSchema)
    "Rebuild pre/post-processing statistics from the current dataset when loading a checkpoint."
    submodules_to_freeze: list[str] = Field(example=["processor"])
    "List of submodules to freeze during transfer learning."
    deterministic: bool = Field(default=False)
    "This flag sets the torch.backends.cudnn.deterministic flag. Might be slower, but ensures reproducibility."
    precision: str = Field(default="16-mixed")
    "Precision"
    multistep_input: PositiveInt = Field(example=2)
    """Number of input steps for the model.
    E.g. 1 = single step scheme, X(t-1) used to predict X(t) and possible later steps,
    k > 1: multistep scheme, uses [X(t-k), X(t-k+1), ... X(t-1)] to make prediction."""
    multistep_output: PositiveInt = Field(example=1, default=1)
    """Number of output steps for the model. E.g. 1 = single step scheme, model predicts X(t),
    k > 1: multistep scheme, predicts [X(t), X(t+1), ... X(t+k)].
    During rollout, if multistep_output > multistep_input, only the latest multistep_input outputs
    are fed into the next step."""
    accum_grad_batches: PositiveInt = Field(default=1)
    """Accumulates gradients over k batches before stepping the optimizer.
    K >= 1 (if K == 1 then no accumulation). The effective bacthsize becomes num-device * k."""
    num_sanity_val_steps: NonNegativeInt = Field(example=6)
    "Sanity check runs n batches of val before starting the training routine."
    gradient_clip: GradientClip
    "Config for gradient clipping."
    strategy: StrategySchemas
    "Strategy to use."
    swa: SWA = Field(default_factory=SWA)
    "Config for stochastic weight averaging."
    ema: EMA = Field(default_factory=EMA)
    "Config for the exponential moving average of the model weights."
    training_loss: DatasetDict[LossSchemas]
    "Training loss configuration."
    loss_gradient_scaling: bool = False
    "Dynamic rescaling of the loss gradient. Not yet tested."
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
    lr: LR = Field(default_factory=LR)
    "Learning rate configuration."
    optimizer: OptimizerSchema = Field(default_factory=OptimizerSchema)
    "Optimizer configuration."
    recompile_limit: PositiveInt = 32
    "How many times torch.compile will recompile a function for a given input shape."
    metrics: DatasetDict[list[str]]
    "List of metrics"
    ensemble_size_per_device: PositiveInt = 1
    "Number of ensemble members per device. Default is 1 for non-ensemble forecasting."


class ForecasterSchema(BaseTrainingSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphForecaster",] = Field(..., alias="model_task")
    "Training objective."
    rollout: Rollout = Field(default_factory=Rollout)
    "Rollout configuration."


class ForecasterEnsSchema(ForecasterSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphEnsForecaster",] = Field(..., alias="model_task")
    "Training objective."


class DiffusionForecasterSchema(ForecasterSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphDiffusionForecaster"] = Field(..., alias="model_task")
    "Training objective."


class DiffusionTendForecasterSchema(ForecasterSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphDiffusionTendForecaster"] = Field(
        ...,
        alias="model_task",
    )
    "Training objective."


class InterpolationSchema(BaseTrainingSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphInterpolator"] = Field(..., alias="model_task")
    "Training objective."
    explicit_times: ExplicitTimes
    "Time indices for input and output."
    target_forcing: DatasetDict[TargetForcing]
    "Forcing parameters for target output times."


class AutoencoderSchema(ForecasterSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphAutoEncoder",] = Field(..., alias="model_task")
    "Training objective."


class CropSchema(BaseModel):
    """Crop training of the diffusion downscaler (anemoi.models.layers.crop): each training step runs on a
    random spherical cap of the grid grown by a halo; inference runs the full grid. Disabled by default.
    """

    enabled: bool = Field(default=False)
    "Train on crops. One GPU per model only, trainable edge/node sizes 0."
    seed: int | None = Field(default=None)
    "Base seed of the model-side centre draw; None = the run's base seed. Unused with loader_read."
    radius_km: PositiveFloat = Field(default=1800.0)
    "Radius of the inner cap (the loss is taken there)."
    halo_km: NonNegativeFloat = Field(default=800.0)
    "Halo around the inner cap (zero loss weight); exact inside when larger than the receptive field."
    centre_spacing_km: PositiveFloat = Field(default=25.0)
    "Spacing of the Fibonacci lattice of cap centres."
    centre_margin_km: NonNegativeFloat = Field(default=0.0)
    "Regional grids: centres up to this distance outside the data domain."
    capacity_probes: PositiveInt = Field(default=256)
    "Crops measured at start-up to fix the padded node and edge counts (one compiled shape)."
    capacity_margin: NonNegativeFloat = Field(default=0.02)
    "Fixed capacities = max over the probes x (1 + margin)."
    pad_multiple: PositiveInt = Field(default=8)
    "Padded sizes are multiples of this."
    loader_read: bool = Field(default=False)
    "Global grids: the dataloader draws the centre and reads only its latitude band."
    loader_margin_km: NonNegativeFloat = Field(default=300.0)
    "Band half-width beyond radius + halo, for the encoder and decoder sources at the cap edge."
    loader_grids: dict[str, str] = Field(
        default_factory=lambda: {"in_lres": "lres", "in_hres": "hres", "out_hres": "hres"},
    )
    "Grid of each dataset (datasets on one grid share a band)."
    validation_caps: NonNegativeInt = Field(default=0)
    "loader_read only: validate on this many fixed caps (sample i -> cap i mod K); 0 = the full grid."
    validation_radius_km: PositiveFloat | None = Field(default=None)
    "Inner radius of the validation caps; None = radius_km."


class DownscalingSchema(ForecasterSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphDownscaler"] = Field(..., alias="model_task")
    "Training objective."
    multistep_input: PositiveInt = Field(example=1)
    "Number of input steps for the model. E.g. 1 = single step scheme, X(t) used to predict Y(t)."
    crop: CropSchema = Field(default_factory=CropSchema)
    "Crop training (diffusion downscaler)."


class InterpolationMultiSchema(BaseTrainingSchema):
    model_task: Literal["anemoi.training.train.tasks.GraphMultiOutInterpolator"] = Field(..., alias="model_task")
    "Training objective."
    explicit_times: ExplicitTimes
    "Time indices for input and output."
    target_forcing: None
    "Forcing parameters not applied for multi-outputs."


TrainingSchema = Annotated[
    ForecasterSchema
    | ForecasterEnsSchema
    | InterpolationSchema
    | InterpolationMultiSchema
    | DiffusionForecasterSchema
    | DiffusionTendForecasterSchema
    | AutoencoderSchema
    | DownscalingSchema,
    Discriminator("model_task"),
]
