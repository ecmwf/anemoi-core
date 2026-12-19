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
from typing import Annotated, Any, ClassVar, Literal, Optional, Union

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt, model_validator

from anemoi.models.models.base import DatasetFusingStrategy
from anemoi.models.models.target_features import VALID_TARGET_FEATURES
from anemoi.models.schemas.schema_utils import DatasetDict
from anemoi.utils.schemas import BaseModel

from .aggregator import AggregatorSchema  # noqa: TC001
from .bounding import BoundingSchema
from .decoder import (
    GNNDecoderSchema,  # noqa: TC001
    GraphTransformerDecoderSchema,  # noqa: TC001
    PointWiseBackwardMapperSchema,  # noqa: TC001
    TransformerDecoderSchema,  # noqa: TC001
)
from .encoder import (
    GNNEncoderSchema,  # noqa: TC001
    GraphTransformerEncoderSchema,  # noqa: TC001
    PointWiseForwardMapperSchema,  # noqa: TC001
    TransformerEncoderSchema,  # noqa: TC001
)
from .processor import (
    GNNProcessorSchema,  # noqa: TC001
    GraphTransformerProcessorSchema,  # noqa: TC001
    NoOpProcessorSchema,  # noqa: TC001
    PointWiseMLPProcessorSchema,  # noqa: TC001
    TransformerProcessorSchema,  # noqa: TC001
)
from .residual import ResidualConnectionSchema

LOGGER = logging.getLogger(__name__)


class DefinedModels(str, Enum):
    ANEMOI_MODEL_ENC_PROC_DEC = "anemoi.models.models.encoder_processor_decoder.AnemoiModelEncProcDec"
    ANEMOI_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiModelEncProcDec"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC = "anemoi.models.models.ens_encoder_processor_decoder.AnemoiEnsModelEncProcDec"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiEnsModelEncProcDec"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC_NESTED = "anemoi.models.models.ens_nested.AnemoiEnsModelEncProcDecNested"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC_NESTED_SHORT = "anemoi.models.models.AnemoiEnsModelEncProcDecNested"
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


class Model(BaseModel):
    target_: DefinedModels = Field(..., alias="_target_")
    "Model object defined in anemoi.models.model."
    hidden_nodes_name: str | list[str] | dict[str, str] = Field(
        examples=["hidden", ["hidden1", "hidden2"], {"dataset1": "hidden1", "dataset2": "hidden2"}]
    )
    "Name of the hidden nodes, per-dataset names, or names for each level of a hierarchical model."
    latent_skip: bool = Field(default=True)
    "Add skip connection in latent space before/after processor."
    convert_: str = Field("none", alias="_convert_")
    "Keep OmegaConf containers when instantiating — model code uses attribute-style access throughout."


class SparseProjectorSchema(BaseModel):
    num_chunks: PositiveInt = Field(default=1, examples=[1])
    "Number of chunks to use for sparse projection matmuls."


class TransportConfig(BaseModel):
    """Configuration of the transport objective, conditioning and inference.

    The defaults of ``sigma_data`` and of the noise conditioning map 1:1 to :class:`EdmSettings`
    and :class:`NoiseConditioningSettings` in ``anemoi.models.transport.settings`` and are restated
    here so that importing the schemas does not pull in the model code. The distribution of the noise
    level or time drawn during training is a training setting, ``training.transport.training_condition``.
    """

    objective: Literal["edm_diffusion", "flow_matching"] = "edm_diffusion"
    "Training and sampling objective used by the transport model."
    sigma_data: PositiveFloat = Field(default=1.0, examples=[1.0])
    "Typical data scale used by EDM diffusion."
    noise_channels: PositiveInt = Field(default=32, examples=[32])
    "Number of channels in the noise-level or time embedding."
    noise_cond_dim: PositiveInt = Field(default=16, examples=[16])
    "Size of the conditioning vector passed to conditional layers."
    noise_embedder: dict = Field(default_factory=dict)
    "Hydra configuration for embedding the current noise level or time."
    inference_defaults: dict = Field(default_factory=dict)
    "Default sampler parameters used during inference."


class TransportModel(Model):
    transport: TransportConfig = Field(default_factory=TransportConfig)
    "Transport model objective, path, conditioning, and inference configuration."


class NoOutputMaskSchema(BaseModel):
    target_: Literal["anemoi.training.utils.masks.NoOutputMask"] = Field(..., alias="_target_")


class Boolean1DSchema(BaseModel):
    target_: Literal["anemoi.training.utils.masks.Boolean1DMask"] = Field(..., alias="_target_")
    attribute_name: str = Field(example="cutout_mask")


OutputMaskSchemas = Union[NoOutputMaskSchema, Boolean1DSchema]


class NoOpNodeEmbedderSchema(BaseModel):
    """Pass-through node embedder: the encoder mapper takes each source dataset's input as is."""

    target_: Literal["anemoi.models.layers.node_embedder.NoOpNodeEmbedder"] = Field(..., alias="_target_")


class LinearNodeEmbedderSchema(BaseModel):
    """Linear node embedder: one linear projection per source dataset onto ``num_channels``."""

    target_: Literal["anemoi.models.layers.node_embedder.LinearNodeEmbedder"] = Field(..., alias="_target_")
    num_channels: PositiveInt = Field(example=512)
    "Number of channels the source datasets are projected to; the input channels of the encoder mapper."
    layer_kernels: Union[dict[str, dict], None] = Field(default=None)
    "Layer implementations for the projections. Defaults to the encoder mapper's layer_kernels."


NodeEmbedderSchemas = Annotated[Union[NoOpNodeEmbedderSchema, LinearNodeEmbedderSchema], Field(discriminator="target_")]


class EncodersSchema(BaseModel):
    """Encoder schema"""

    source_datasets: list[str] = Field(..., example=["dataset1", "dataset2"])
    "List of datasets for which the encoder is applicable."
    dataset_fusing_strategy: DatasetFusingStrategy = Field(default=DatasetFusingStrategy.NONE)
    """How the source datasets of this encoder are combined.

    - 'none' (default): no fusion; the node embedder is a ``NoOpNodeEmbedder``, so the mapper takes the
      assembled input of one source dataset directly. Normally ``source_datasets`` lists one dataset; several are
      allowed only if they have the same number of input channels and at most one of them is present in
      any batch (e.g. multi-domain training with one domain per batch).
    - 'sequential': each source dataset is projected by a projecting ``node_embedder`` (e.g.
      ``LinearNodeEmbedder``) onto
      ``node_embedder.num_channels`` and encoded in its own pass with the shared mapper weights, in
      the order listed in ``source_datasets``. The latents are combined by the latent
      aggregator. Source datasets may differ in their number of input channels.
    - 'concat_channels': all source datasets sit on the same grid nodes (e.g. a dataset projected onto another's
      grid by its spatial processor). Their assembled inputs are concatenated along the channels, node by node,
      and encoded in one pass with the encoder edges of the first source dataset, which gives one latent. Every
      source dataset must be in every batch. Only the first source dataset needs encoder edges in the graph.
    """
    node_embedder: Optional[NodeEmbedderSchemas] = Field(
        default_factory=lambda: NoOpNodeEmbedderSchema(_target_="anemoi.models.layers.node_embedder.NoOpNodeEmbedder")
    )
    """Per-dataset embedding onto the mapper input channels.

    'none' and 'concat_channels' use ``NoOpNodeEmbedder`` (the default; ``null`` is read as it too, and any other
    node embedder is ignored). 'sequential' needs a projecting one such as ``LinearNodeEmbedder``. A node embedder embeds node
    features only: the encoder edges of all source datasets must still carry the same number of edge features."""
    mapper: Union[
        GNNEncoderSchema,
        GraphTransformerEncoderSchema,
        TransformerEncoderSchema,
        PointWiseForwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )

    @model_validator(mode="after")
    def check_fusing_strategy(self) -> EncodersSchema:
        """Reject a 'sequential' encoder without a projecting node embedder."""
        pass_through = self.node_embedder is None or isinstance(self.node_embedder, NoOpNodeEmbedderSchema)
        if self.dataset_fusing_strategy == DatasetFusingStrategy.SEQUENTIAL and pass_through:
            msg = (
                "dataset_fusing_strategy 'sequential' needs a projecting node embedder (not NoOpNodeEmbedder), e.g. "
                "node_embedder: {_target_: anemoi.models.layers.node_embedder.LinearNodeEmbedder, num_channels: 512}."
            )
            raise ValueError(msg)
        if (
            self.dataset_fusing_strategy in (DatasetFusingStrategy.NONE, DatasetFusingStrategy.CONCAT_CHANNELS)
            and not pass_through
        ):
            LOGGER.warning(
                "Encoder with source_datasets %s has dataset_fusing_strategy '%s'; its node embedder %s is ignored "
                "and NoOpNodeEmbedder is used instead.",
                self.source_datasets,
                self.dataset_fusing_strategy,
                self.node_embedder.target_,
            )
        return self


class DecodersSchema(BaseModel):
    """Decoder schema"""

    target_datasets: list[str] = Field(..., example=["dataset1", "dataset2"])
    "List of datasets for which the decoder is applicable."
    target_node_features: list[Literal[tuple(sorted(VALID_TARGET_FEATURES))]] = Field(
        default_factory=lambda: ["encoded_data"]
    )
    "Whether to use the encoded latents from the encoder."
    mapper: Union[
        GNNDecoderSchema,
        GraphTransformerDecoderSchema,
        TransformerDecoderSchema,
        PointWiseBackwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )


class BaseModelSchema(PydanticBaseModel):
    validates_fine_level: ClassVar[bool] = False

    keep_batch_sharded: bool = Field(default=True)
    "Keep the input batch and the output of the model sharded"
    sparse_projector: SparseProjectorSchema = Field(default_factory=SparseProjectorSchema)
    "Sparse projection settings."
    model: Model = Field(default_factory=Model)
    "Model schema."
    node_trainable_parameters: dict[str, NonNegativeInt] = Field(examples=[{"data": 8, "hidden": 8}])
    "Learnable node and edge parameters."
    bounding: DatasetDict[list[BoundingSchema]]
    "List of bounding configuration applied in order to the specified variables."
    output_mask: DatasetDict[OutputMaskSchemas]  # !TODO CHECK!
    "Output mask"
    latent_skip: bool = True
    "Add skip connection in latent space before/after processor."
    latent_aggregator: AggregatorSchema
    "Latent aggregator schema."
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
    "Model processor schema."
    encoders: dict[str, EncodersSchema]
    "Model encoders schemas."
    decoders: dict[str, DecodersSchema]
    "Model decoders schemas."
    residual: dict[Literal["datasets"], dict[str, Optional[ResidualConnectionSchema]]] | ResidualConnectionSchema
    "Residual connection schema. A dataset set to null under ``datasets`` has no residual connection."
    compile: Optional[list[dict[str, Any]]] = Field(None)
    "Modules to be compiled"
    recompile_limit: PositiveInt = 8
    "How many times torch.compile will recompile a function for a given input shape."

    @model_validator(mode="before")
    @classmethod
    def cast_encoder_decoder_keys_to_str(cls, data: Any) -> Any:
        """Cast encoder/decoder dict keys to str (YAML may parse them as int)."""
        for field in ("encoders", "decoders"):
            if field in data:
                if isinstance(data[field], dict):
                    data[field] = {str(k): v for k, v in data[field].items()}
                elif isinstance(data[field], DictConfig):
                    data[field] = OmegaConf.create({str(k): v for k, v in data[field].items()})
        return data

    # Checked on the raw data in every member of the ModelSchema union, which would otherwise pick another member.
    @model_validator(mode="before")
    @classmethod
    def validate_fine_level_target(cls, data: Any) -> Any:
        """``fine_level`` goes with the nested ensemble model, and that model needs it."""
        nested_models = {
            DefinedModels.ANEMOI_ENS_MODEL_ENC_PROC_DEC_NESTED.value,
            DefinedModels.ANEMOI_ENS_MODEL_ENC_PROC_DEC_NESTED_SHORT.value,
        }
        target = (data.get("model") or {}).get("_target_")
        has_fine_level = data.get("fine_level") is not None
        if (target in nested_models) != has_fine_level:
            msg = (
                f"model.fine_level must be set exactly when the model is AnemoiEnsModelEncProcDecNested, got {target}."
            )
            raise ValueError(msg)
        # Other members ignore fine_level, so they would accept a config whose fine_level is invalid.
        if has_fine_level and not cls.validates_fine_level:
            msg = "A model with fine_level is validated as NestedEnsModelSchema only."
            raise ValueError(msg)
        return data

    # Checked here rather than in HierarchicalModelSchema: a hierarchical config also validates as
    # BaseModelSchema, so a check that only HierarchicalModelSchema runs would be skipped.
    @model_validator(mode="after")
    def validate_hidden_nodes_name(self) -> "BaseModelSchema":
        hierarchical_models = {
            DefinedModels.ANEMOI_MODEL_HIER_ENC_PROC_DEC,
            DefinedModels.ANEMOI_MODEL_HIER_ENC_PROC_DEC_SHORT,
        }
        hidden_nodes_name = self.model.hidden_nodes_name
        if self.model.target_ in hierarchical_models:
            if not isinstance(hidden_nodes_name, list) or not hidden_nodes_name:
                msg = "Hierarchical models need a non-empty list of hidden node names, one per level."
                raise ValueError(msg)
        elif isinstance(hidden_nodes_name, list):
            msg = (
                "Only hierarchical models take a list of hidden node names. "
                "Use a single name, or a mapping from dataset to hidden node name."
            )
            raise ValueError(msg)
        return self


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


class FineLevelDecoderSchema(BaseModel):
    target_node_features: list[Literal[tuple(sorted(VALID_TARGET_FEATURES))]] = Field(
        default_factory=lambda: ["encoded_data"]
    )
    "Decoder target node features of the fine-level dataset."
    mapper: GraphTransformerDecoderSchema
    "Mapper from the fine mesh to the fine-level dataset."


class CoarseToFineSchema(GraphTransformerDecoderSchema):
    # Also listed in COARSE_TO_FINE_SOURCES (anemoi.models.models.ens_nested): add a new source to both.
    source: Literal["latent", "decoded", "latent_shuffled"] = Field(default="latent")
    """What the fine mesh reads from the global model: its processed latent (edges from the global hidden mesh), the
    same member's decoded forecast (edges from source_dataset's nodes), or the latent of the previous sample (a
    control for latent)."""
    source_dataset: Optional[str] = Field(default=None)
    "Global dataset whose forecast is read with source decoded. Default: the only dataset the global model decodes."

    @model_validator(mode="after")
    def check_source_dataset(self) -> CoarseToFineSchema:
        if self.source_dataset is not None and self.source != "decoded":
            msg = f"coarse_to_fine.source_dataset is only read with source: decoded, got source: {self.source}."
            raise ValueError(msg)
        return self


class FineLevelSchema(BaseModel):
    """A regional fine stream: its dataset is encoded on a regional mesh that reads the global model."""

    enabled: bool = Field(default=True)
    "Run the fine stream. When off, the forward is the parent's; the fine graph and modules are still built."
    dataset: str = Field(example="lam")
    "Regional dataset encoded and decoded by the fine stream; not listed under encoders or decoders."
    hidden_nodes_name: str = Field(example="hidden_fine")
    "Regional hidden mesh of the fine stream."
    num_channels: PositiveInt = Field(example=512)
    "Width of the fine latent."
    noise_edge_weight_attribute: Optional[str] = Field(default=None)
    "Edge attribute weighting the projection of the global noise conditioning onto the fine mesh (uniform if None)."
    node_trainable_parameters: dict[str, NonNegativeInt] = Field(
        default_factory=dict, examples=[{"lam": 8, "hidden_fine": 8}]
    )
    "Trainable node parameters of the fine dataset and fine mesh (the parent's node_trainable_parameters must be 0)."
    encoder: GraphTransformerEncoderSchema
    "Mapper from the dataset to the fine mesh."
    coarse_to_fine: CoarseToFineSchema
    "Mapper from the global model to the fine mesh; its output is added to the fine latent."
    processor: GraphTransformerProcessorSchema
    "Processor of the fine mesh."
    decoder: FineLevelDecoderSchema
    "Decoder from the fine mesh to the dataset."

    @model_validator(mode="after")
    def check_num_channels(self) -> FineLevelSchema:
        widths = {"encoder": self.encoder.num_channels, "processor": self.processor.num_channels}
        if any(width != self.num_channels for width in widths.values()):
            msg = f"fine_level num_channels ({self.num_channels}) must match the encoder and processor ones {widths}."
            raise ValueError(msg)
        return self


class NestedEnsModelSchema(EnsModelSchema):
    validates_fine_level: ClassVar[bool] = True

    fine_level: FineLevelSchema
    "Regional fine stream of AnemoiEnsModelEncProcDecNested."

    @model_validator(mode="after")
    def check_decoded_source(self) -> NestedEnsModelSchema:
        """With source decoded, the fine level reads a dataset the global model decodes (the graph needs its edges)."""
        coarse_to_fine = self.fine_level.coarse_to_fine
        if coarse_to_fine.source != "decoded":
            return self
        decoded = {name for decoder in self.decoders.values() for name in decoder.target_datasets}
        decoded.discard(self.fine_level.dataset)
        source = coarse_to_fine.source_dataset
        if (source is None and len(decoded) != 1) or (source is not None and source not in decoded):
            msg = (
                f"coarse_to_fine.source_dataset ({source}) must name one of the datasets the global model decodes, "
                f"{sorted(decoded)}, and may be left out only when there is one."
            )
            raise ValueError(msg)
        return self


class TransportModelSchema(BaseModelSchema):
    model: TransportModel = Field(default_factory=TransportModel)
    "Transport model schema."

    @model_validator(mode="after")
    def validate_no_bounding_for_transport(self) -> "TransportModelSchema":
        if self.bounding:
            if "datasets" in self.bounding:
                for dataset_name, bounding_list in self.bounding["datasets"].items():
                    if (bounding_list is not None) and len(bounding_list) > 0:
                        msg = (
                            "Transport models do not support bounding layers. "
                            f"Found {len(bounding_list)} bounding configuration(s) for dataset '{dataset_name}'. "
                            f"Please remove all bounding configurations for transport models."
                        )
                        raise ValueError(msg)
            elif len(self.bounding) > 0:
                msg = (
                    "Transport models do not support bounding layers. "
                    f"Found {len(self.bounding)} bounding configuration(s). "
                    f"Please remove all bounding configurations for transport models."
                )
                raise ValueError(msg)
        return self


class TransportTendModelSchema(TransportModelSchema):
    condition_on_residual: bool = Field(default=False)
    "Whether the encoder also reads the residual connection's reference state next to the noisy tendency."
    tendency_reference: dict[str, str] = Field(default_factory=dict)
    (
        "Reference dataset of each predicted dataset, {predicted: reference}; by default a dataset is its own "
        "reference. Outputs that the reference dataset has as inputs under the same name are learned as "
        "tendencies against its latest input, built by the reference dataset's residual connection."
    )
    state_variables: dict[str, list[str]] = Field(default_factory=dict)
    (
        "Outputs of each predicted dataset learned as states instead of tendencies, {predicted: [variables]}. "
        "A dataset that is its own reference may list only prognostic variables. Every output of a dataset with a "
        "reference from another dataset must be an input of the reference dataset or listed here."
    )


class HierarchicalModelSchema(BaseModelSchema):
    enable_hierarchical_level_processing: bool = Field(default=False)
    "Toggle to do message passing at every downscaling and upscaling step"
    level_process_num_layers: NonNegativeInt = Field(default=1)
    "Number of message passing steps at each level"
    upscale_mapper: Union[
        GNNEncoderSchema,
        GraphTransformerEncoderSchema,
        TransformerEncoderSchema,
        PointWiseForwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "Mapper used to upscale from a lower level to a higher level in the hierarchy."
    downscale_mapper: Union[
        GNNDecoderSchema,
        GraphTransformerDecoderSchema,
        TransformerDecoderSchema,
        PointWiseBackwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "Mapper used to downscale from a higher level to a lower level in the hierarchy."

    @model_validator(mode="before")
    @classmethod
    def default_num_channels_in_hierarchical_mapper(cls, data: Any) -> Any:
        """Allow num_channels to be omitted.

        It will be set at model build time.
        """
        for mapper_field in ("upscale_mapper", "downscale_mapper"):
            if mapper_field in data:
                mapper = data[mapper_field]
                if isinstance(data, dict):
                    mapper["num_channels"] = 1
                elif isinstance(data, DictConfig):
                    OmegaConf.update(mapper, "num_channels", 1, force_add=True)
        return data


ModelSchema = Union[
    BaseModelSchema,
    EnsModelSchema,
    NestedEnsModelSchema,
    HierarchicalModelSchema,
    TransportModelSchema,
    TransportTendModelSchema,
]
