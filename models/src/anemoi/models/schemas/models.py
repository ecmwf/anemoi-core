# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

import logging
from enum import Enum
from typing import Annotated
from typing import Any
from typing import Literal
from typing import Optional
from typing import Union

from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field
from pydantic import NonNegativeFloat
from pydantic import NonNegativeInt
from pydantic import PositiveFloat
from pydantic import PositiveInt
from pydantic import model_validator

from anemoi.utils.schemas import BaseModel

from .decoder import GNNDecoderSchema  # noqa: TC001
from .decoder import GraphTransformerDecoderSchema  # noqa: TC001
from .decoder import PointWiseBackwardMapperSchema  # noqa: TC001
from .decoder import TransformerDecoderSchema  # noqa: TC001
from .encoder import GNNEncoderSchema  # noqa: TC001
from .encoder import GraphTransformerEncoderSchema  # noqa: TC001
from .encoder import PointWiseForwardMapperSchema  # noqa: TC001
from .encoder import TransformerEncoderSchema  # noqa: TC001
from .processor import GNNProcessorSchema  # noqa: TC001
from .processor import GraphTransformerProcessorSchema  # noqa: TC001
from .processor import NoOpProcessorSchema  # noqa: TC001
from .processor import PointWiseMLPProcessorSchema  # noqa: TC001
from .processor import TransformerProcessorSchema  # noqa: TC001
from .residual import ResidualConnectionSchema

LOGGER = logging.getLogger(__name__)


class DefinedModels(str, Enum):
    ANEMOI_MODEL_ENC_PROC_DEC = "anemoi.models.models.encoder_processor_decoder.AnemoiModelEncProcDec"
    ANEMOI_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiModelEncProcDec"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC = "anemoi.models.models.ens_encoder_processor_decoder.AnemoiEnsModelEncProcDec"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiEnsModelEncProcDec"
    ANEMOI_MODEL_HIER_ENC_PROC_DEC = "anemoi.models.models.hierarchical.AnemoiModelEncProcDecHierarchical"
    ANEMOI_MODEL_HIER_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiModelEncProcDecHierarchical"
    ANEMOI_TRANSPORT_MODEL_ENC_PROC_DEC = (
        "anemoi.models.models.transport_encoder_processor_decoder.AnemoiTransportModelEncProcDec"
    )
    ANEMOI_TRANSPORT_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiTransportModelEncProcDec"
    ANEMOI_TRANSPORT_TEND_MODEL_ENC_PROC_DEC = (
        "anemoi.models.models.transport_encoder_processor_decoder.AnemoiTransportTendModelEncProcDec"
    )
    ANEMOI_TRANSPORT_TEND_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiTransportTendModelEncProcDec"
    ANEMOI_MODEL_AUTOENCODER = "anemoi.models.models.autoencoder.AnemoiModelAutoEncoder"
    ANEMOI_MODEL_AUTOENCODER_SHORT = "anemoi.models.models.AnemoiModelAutoEncoder"
    ANEMOI_MODEL_HIER_AUTOENCODER = "anemoi.models.models.autoencoder.AnemoiModelHierarchicalAutoEncoder"
    ANEMOI_MODEL_HIER_AUTOENCODER_SHORT = "anemoi.models.models.AnemoiModelHierarchicalAutoEncoder"


class Model(BaseModel):
    target_: DefinedModels = Field(..., alias="_target_")
    "Model object defined in anemoi.models.model."
    hidden_nodes_name: str | list[str] = Field(examples=["hidden", ["hidden1", "hidden2"]])
    "Name of the hidden nodes. If the model is hierarchical, it can be a list of names for each level."
    latent_skip: bool = Field(default=True)
    "Add skip connection in latent space before/after processor."
    convert_: str = Field("none", alias="_convert_")
    "Keep OmegaConf containers when instantiating — model code uses attribute-style access throughout."


class SparseProjectorSchema(BaseModel):
    num_chunks: PositiveInt = Field(default=1, examples=[1])
    "Number of chunks to use for sparse projection matmuls."


class TransportSourceConfig(BaseModel):
    """Configuration of the starting/source field for transport objectives.

    The defaults map 1:1 to :class:`TransportSourceSettings` in
    ``anemoi.models.transport.settings`` and are restated here so that importing
    the schemas does not pull in the model code.
    """

    kind: Literal["default", "zero", "gaussian", "reference_state"] = "default"
    "Starting field used before the transport objective moves toward the target."
    scale: NonNegativeFloat = Field(default=1.0, examples=[1.0])
    "Multiplier applied to the starting/source field."
    noise_scale: NonNegativeFloat = Field(default=0.0, examples=[0.1])
    "Additional additive Gaussian noise applied to the starting/source field."


class TransportConfig(BaseModel):
    """Configuration of the transport objective, path, conditioning and inference.

    The defaults map 1:1 to :class:`EdmSettings`, :class:`NoiseConditioningSettings`
    and :class:`StochasticInterpolantSettings` in ``anemoi.models.transport.settings``
    and are restated here so that importing the schemas does not pull in the model code.
    """

    objective: Literal["edm_diffusion", "stochastic_interpolant"] = "edm_diffusion"
    "Training and sampling objective used by the transport model."
    sigma_data: PositiveFloat = Field(default=1.0, examples=[1.0])
    "Typical data scale used by EDM diffusion."
    noise_channels: PositiveInt = Field(default=32, examples=[32])
    "Number of channels in the noise or bridge-time embedding."
    noise_cond_dim: PositiveInt = Field(default=16, examples=[16])
    "Size of the conditioning vector passed to conditional layers."
    sigma_max: PositiveFloat = Field(default=100.0, examples=[100.0])
    "Maximum EDM diffusion noise level used during training."
    sigma_min: PositiveFloat = Field(default=0.02, examples=[0.02])
    "Minimum EDM diffusion noise level used during training."
    rho: PositiveFloat = Field(default=7.0, examples=[7.0])
    "Shape parameter for the Karras EDM noise schedule."
    si_alpha_schedule: Literal["linear"] = "linear"
    "Schedule for how strongly the SI bridge keeps the source field."
    si_beta_schedule: Literal["linear", "quadratic"] = "linear"
    "Schedule for how strongly the SI bridge moves toward the target field."
    si_sigma_schedule: Literal["brownian_bridge", "quadratic_bridge"] = "brownian_bridge"
    "Schedule for the SI bridge-noise amplitude."
    source: TransportSourceConfig = Field(default_factory=TransportSourceConfig)
    "Configuration for the starting/source field."
    si_noise_scale: NonNegativeFloat = Field(default=1.0, examples=[1.0])
    "Overall scale of the stochastic-interpolant bridge noise."
    training_condition: dict = Field(default_factory=dict)
    "Distribution used to sample one training noise level or bridge time per sample."
    noise_embedder: dict = Field(default_factory=dict)
    "Hydra configuration for embedding the current noise level or bridge time."
    inference_defaults: dict = Field(default_factory=dict)
    "Default sampler parameters used during inference."


class TransportModel(Model):
    transport: TransportConfig = Field(default_factory=TransportConfig)
    "Transport model objective, path, conditioning, and inference configuration."


class TrainableParameters(PydanticBaseModel):
    data: NonNegativeInt = Field(example=8)
    "Size of the learnable data node tensor. Default to 8."
    hidden: NonNegativeInt = Field(example=8)
    "Size of the learnable hidden node tensor. Default to 8."


class ReluBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.ReluBounding"] = Field(..., alias="_target_")
    "Relu bounding object defined in anemoi.models.layers.bounding."
    variables: list[str]
    "List of variables to bound using the Relu method."


class LeakyReluBoundingSchema(ReluBoundingSchema):
    target_: Literal["anemoi.models.layers.bounding.LeakyReluBounding"] = Field(..., alias="_target_")
    "Leaky Relu bounding object defined in anemoi.models.layers.bounding."


class FractionBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.FractionBounding"] = Field(..., alias="_target_")
    "Fraction bounding object defined in anemoi.models.layers.bounding."
    variables: list[str]
    "List of variables to bound using the hard tanh fraction method."
    min_val: float
    "The minimum value for the HardTanh activation. Correspond to the minimum fraction of the total_var."
    max_val: float
    "The maximum value for the HardTanh activation. Correspond to the maximum fraction of the total_var."
    total_var: str
    "Variable from which the secondary variables are derived. \
    For example, convective precipitation should be a fraction of total precipitation."


class LeakyFractionBoundingSchema(FractionBoundingSchema):
    target_: Literal["anemoi.models.layers.bounding.LeakyFractionBounding"] = Field(..., alias="_target_")
    "Leaky fraction bounding object defined in anemoi.models.layers.bounding."


class HardtanhBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.HardtanhBounding"] = Field(..., alias="_target_")
    "Hard tanh bounding method function from anemoi.models.layers.bounding."
    variables: list[str]
    "List of variables to bound using the hard tanh method."
    min_val: float
    "The minimum value for the HardTanh activation."
    max_val: float
    "The maximum value for the HardTanh activation."


class LeakyHardtanhBoundingSchema(HardtanhBoundingSchema):
    target_: Literal["anemoi.models.layers.bounding.LeakyHardtanhBounding"] = Field(..., alias="_target_")
    "Leaky hard tanh bounding method function from anemoi.models.layers.bounding."


class NormalizedReluBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.NormalizedReluBounding"] = Field(..., alias="_target_")
    variables: list[str]
    min_val: list[float]
    normalizer: list[str]

    @model_validator(mode="after")
    def check_num_normalizers_and_min_val_matches_num_variables(
        self,
    ) -> NormalizedReluBoundingSchema:
        error_msg = f"""{self.__class__} requires that number of normalizers ({len(self.normalizer)}) or
        match the number of variables ({len(self.variables)})"""
        assert len(self.normalizer) == len(self.variables), error_msg
        error_msg = f"""{self.__class__} requires that number of min_val ({len(self.min_val)}) or  match
        the number of variables ({len(self.variables)})"""
        assert len(self.min_val) == len(self.variables), error_msg
        return self


class NormalizedLeakyReluBoundingSchema(NormalizedReluBoundingSchema):
    target_: Literal["anemoi.models.layers.bounding.NormalizedLeakyReluBounding"] = Field(..., alias="_target_")
    "Leaky normalized Relu bounding object defined in anemoi.models.layers.bounding."


class HydrostaticGeopotentialSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.HydrostaticGeopotential"] = Field(..., alias="_target_")
    "Hydrostatic geopotential layer defined in anemoi.models.layers.bounding."
    levels: list[PositiveInt]
    "Pressure levels in hPa, anchor first and strictly decreasing (e.g. [1000, 925, ..., 50])."
    normalizer: dict[str, Literal["none", "mean-std", "std", "min-max", "max"]]
    "Normalisation method per variable prefix, e.g. {z: min-max, t: mean-std, q: mean-std}."
    geopotential_prefix: str = "z"
    temperature_prefix: str = "t"
    humidity_prefix: str = "q"
    humidity_levels: Optional[list[PositiveInt]] = None
    "Levels that read q (default all); the others are integrated dry (stratospheric levels without humidity data)."
    geopotential_units: Literal["m2/s2", "m"] = "m2/s2"
    msl_anchor: Optional[str] = None
    "Mean-sea-level pressure variable to diagnose the anchor from; None keeps z_<levels[0]> as a free anchor."
    msl_units: Literal["Pa", "hPa"] = "Pa"
    sp_anchor: Optional[str] = None
    "Surface-pressure variable to anchor the column on the surface (exclusive with msl_anchor); needs orography."
    sp_units: Literal["Pa", "hPa"] = "Pa"
    orography: Optional[str] = None
    "Decoder-forcing variable with the surface height the sp targets refer to (required with sp_anchor)."
    orography_normalizer: Optional[Literal["none", "mean-std", "std", "min-max", "max"]] = None
    "Normalisation method of the orography variable (required with sp_anchor)."
    orography_units: Literal["m", "m2/s2"] = "m"
    check_finite: bool = False
    "Raise if the integrated column is non-finite (adds a device sync; debug only)."
    variables: Optional[list[str]] = None
    "Unused; the ladder is derived from levels."

    @model_validator(mode="after")
    def check_levels_and_normalizer(self) -> HydrostaticGeopotentialSchema:
        assert len(self.levels) >= 2, f"levels needs at least two entries, got {self.levels}"
        assert all(
            a > b for a, b in zip(self.levels[:-1], self.levels[1:])
        ), f"levels must be strictly decreasing, got {self.levels}"
        if self.humidity_levels is not None:
            assert self.humidity_levels and set(self.humidity_levels) <= set(
                self.levels
            ), f"humidity_levels must be a non-empty subset of levels, got {self.humidity_levels}"
        prefixes = (self.geopotential_prefix, self.temperature_prefix, self.humidity_prefix)
        assert self.msl_anchor is None or self.sp_anchor is None, "msl_anchor and sp_anchor are exclusive"
        if self.msl_anchor is not None:
            prefixes += (self.msl_anchor,)
        if self.sp_anchor is not None:
            assert (
                self.orography is not None and self.orography_normalizer is not None
            ), "sp_anchor needs orography and orography_normalizer"
            prefixes += (self.sp_anchor,)
        missing = [p for p in prefixes if p not in self.normalizer]
        assert not missing, f"normalizer must give a method for each of {prefixes}; missing {missing}"
        return self


Bounding = Annotated[
    Union[
        ReluBoundingSchema,
        LeakyReluBoundingSchema,
        FractionBoundingSchema,
        LeakyFractionBoundingSchema,
        HardtanhBoundingSchema,
        LeakyHardtanhBoundingSchema,
        NormalizedReluBoundingSchema,
        NormalizedLeakyReluBoundingSchema,
        HydrostaticGeopotentialSchema,
    ],
    Field(discriminator="target_"),
]


class NoOutputMaskSchema(BaseModel):
    target_: Literal["anemoi.training.utils.masks.NoOutputMask"] = Field(..., alias="_target_")


class Boolean1DSchema(BaseModel):
    target_: Literal["anemoi.training.utils.masks.Boolean1DMask"] = Field(..., alias="_target_")
    attribute_name: str = Field(example="cutout_mask")


OutputMaskSchemas = Union[NoOutputMaskSchema, Boolean1DSchema]


class CategoricalEmbeddingSchema(BaseModel):
    codes: list[int] = Field(min_length=1)
    "Known codes. List order defines the embedding rows: append new codes, never reorder."
    embedding_dim: PositiveInt = 8
    "Width of each embedding vector."
    unknown_prob: float = Field(default=0.0, ge=0.0, lt=1.0)
    "Training-only probability of replacing a known code with UNKNOWN, per sample and code."
    aliases: dict[int, int] = Field(default_factory=dict)
    "Unseen code -> known code whose row it uses (e.g. a successor satellite -> its predecessor)."

    @model_validator(mode="after")
    def check_codes(self) -> CategoricalEmbeddingSchema:
        # Lazy import keeps the schemas importable without torch.
        from anemoi.models.layers.categorical import validate_aliases
        from anemoi.models.layers.categorical import validate_codes

        validate_aliases(self.aliases, validate_codes(self.codes))
        return self


class InputGroupsSchema(BaseModel):
    embed_dim: PositiveInt = 256
    "Width of every group embedding and of the fused (summed, 1/sqrt(n_groups)-scaled) output."
    hidden_dim: Optional[PositiveInt] = None
    "Hidden width of each group MLP; defaults to embed_dim."
    checkpoint: bool = True
    "Recompute the group MLPs in backward instead of storing their activations."
    variable_mask: bool = False
    "Give each group MLP a validity flag per continuous variable and time step (1 observed, 0 missing)."
    groups: dict[str, list[str]] = Field(min_length=1)
    "Group name -> glob patterns over model-input variable names. Groups must not overlap."


class BaseModelSchema(PydanticBaseModel):
    num_channels: NonNegativeInt = Field(example=512)
    "Feature tensor size in the hidden space."
    keep_batch_sharded: bool = Field(default=True)
    "Keep the input batch and the output of the model sharded"
    sparse_projector: SparseProjectorSchema = Field(default_factory=SparseProjectorSchema)
    "Sparse projection settings."
    model: Model = Field(default_factory=Model)
    "Model schema."
    trainable_parameters: TrainableParameters = Field(default_factory=TrainableParameters)
    "Learnable node and edge parameters."
    bounding: list[Bounding]
    "List of bounding configuration applied in order to the specified variables."
    output_mask: OutputMaskSchemas  # !TODO CHECK!
    "Output mask"
    latent_skip: bool = True
    "Add skip connection in latent space before/after processor."
    processor: Union[
        NoOpProcessorSchema,
        GNNProcessorSchema,
        GraphTransformerProcessorSchema,
        TransformerProcessorSchema,
        PointWiseMLPProcessorSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "GNN processor schema."
    encoder: Union[
        GNNEncoderSchema,
        GraphTransformerEncoderSchema,
        TransformerEncoderSchema,
        PointWiseForwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "GNN encoder schema."
    decoder: Union[
        GNNDecoderSchema,
        GraphTransformerDecoderSchema,
        TransformerDecoderSchema,
        PointWiseBackwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "GNN decoder schema.",
    residual: Union[ResidualConnectionSchema, dict[str, ResidualConnectionSchema]] = Field(...)
    "Residual connection schema: one config shared by every dataset, or a mapping {dataset_name: config}."
    compile: Optional[list[dict[str, Any]]] = Field(None)
    "Modules to be compiled"
    recompile_limit: PositiveInt = 8
    "How many times torch.compile will recompile a function for a given input shape."
    categorical_embeddings: Optional[dict[str, dict[str, CategoricalEmbeddingSchema]]] = None
    "Learned embeddings for integer-coded inputs, keyed by dataset then variable. Variables need the `none` normaliser."
    input_groups: Optional[dict[str, InputGroupsSchema]] = None
    "Per-dataset pointwise group embeddings of the encoder input (e.g. one per observing system)."


class NoOpNoiseInjectorSchema(BaseModel):
    """Schema for NoOpNoiseInjector - passes input through unchanged."""

    target_: Literal["anemoi.models.layers.ensemble.NoOpNoiseInjector"] = Field(..., alias="_target_")
    "No-op noise injector class"


class NoiseConditioningSchema(BaseModel):
    """Schema for NoiseConditioning - generates noise for conditioning."""

    target_: Literal["anemoi.models.layers.ensemble.NoiseConditioning"] = Field(..., alias="_target_")
    "Noise conditioning layer class"
    noise_std: NonNegativeInt = Field(example=1)
    "Standard deviation of the noise to be injected."
    noise_channels_dim: NonNegativeInt = Field(example=4)
    "Number of channels in the noise tensor."
    noise_mlp_hidden_dim: NonNegativeInt = Field(example=8)
    "Hidden dimension of the MLP used to process the noise."
    layer_kernels: Union[dict[str, dict], None] = Field(default_factory=dict)
    "Settings related to custom kernels for encoder processor and decoder blocks"
    noise_matrix: Optional[str] = Field(default=None)
    "Path to the noise projection matrix file (.npz). If None, no projection is applied."
    noise_edges_name: Optional[tuple[str, str, str]] = Field(default=None)
    "Edge type identifier (src, relation, dst) for graph-based noise projection."
    edge_weight_attribute: Optional[str] = Field(default=None)
    "Optional edge attribute name for graph-based noise projection weights."
    row_normalize_noise_matrix: bool = Field(default=False)
    "Whether to row-normalize the noise projection matrix weights."
    autocast: bool = Field(default=False)
    "Whether to use autocast for the noise projection matrix operations."


class NoiseInjectorSchema(BaseModel):
    """Schema for NoiseInjector - injects noise directly into input tensor."""

    target_: Literal["anemoi.models.layers.ensemble.NoiseInjector"] = Field(..., alias="_target_")
    "Noise injector layer class"
    noise_std: NonNegativeInt = Field(example=1)
    "Standard deviation of the noise to be injected."
    noise_channels_dim: NonNegativeInt = Field(example=4)
    "Number of channels in the noise tensor."
    noise_mlp_hidden_dim: NonNegativeInt = Field(example=8)
    "Hidden dimension of the MLP used to process the noise."
    layer_kernels: Union[dict[str, dict], None] = Field(default_factory=dict)
    "Settings related to custom kernels for encoder processor and decoder blocks"


NoiseInjectorUnion = Annotated[
    Union[NoOpNoiseInjectorSchema, NoiseConditioningSchema, NoiseInjectorSchema],
    Field(discriminator="target_"),
]


class EnsModelSchema(BaseModelSchema):
    noise_injector: NoiseInjectorUnion = Field(...)
    "Noise injection configuration. Use NoOpNoiseInjector to disable, NoiseConditioning for conditioning, or NoiseInjector for direct injection."
    condition_on_residual: bool = Field(default=False)
    "Whether to condition the noise injection on the residual connection."


class TransportModelSchema(BaseModelSchema):
    model: TransportModel = Field(default_factory=TransportModel)
    "Transport model schema."

    @model_validator(mode="after")
    def validate_no_bounding_for_transport(self) -> "TransportModelSchema":
        if self.bounding:
            msg = (
                "Transport models do not support bounding layers. "
                f"Found {len(self.bounding)} bounding configuration(s). "
                "Please remove all bounding configurations for transport models."
            )
            raise ValueError(msg)
        return self


class TransportTendModelSchema(TransportModelSchema):
    condition_on_residual: bool = Field(default=False)
    "Whether to condition the noise injection on the residual connection."


class HierarchicalModelSchema(BaseModelSchema):
    enable_hierarchical_level_processing: bool = Field(default=False)
    "Toggle to do message passing at every downscaling and upscaling step"
    level_process_num_layers: NonNegativeInt = Field(default=1)
    "Number of message passing steps at each level"


ModelSchema = Union[
    BaseModelSchema,
    EnsModelSchema,
    HierarchicalModelSchema,
    TransportModelSchema,
    TransportTendModelSchema,
]
