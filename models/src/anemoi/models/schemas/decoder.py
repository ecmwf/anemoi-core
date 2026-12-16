# (C) Copyright 2024- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from collections.abc import Mapping
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import ConfigDict, Discriminator, Field, NonNegativeFloat, NonNegativeInt, Tag, model_validator

from anemoi.models.layers.stage_layout import StageLayout
from anemoi.utils.schemas import BaseModel

from .common_components import (
    GNNModelComponent,
    NeighbourhoodSchema,
    PointWiseMapperComponent,
    RotaryEmbeddingsSchema,
    TransformerModelComponent,
    check_neighbourhood_attention,
)
from .processor import (
    GNNProcessorSchema,
    GraphTransformerProcessorSchema,
    PointWiseMLPProcessorSchema,
    TransformerProcessorSchema,
)

ComputePrecision = Literal["autocast", "float64", "float32", "bfloat16", "float16"]


class GNNDecoderSchema(GNNModelComponent):
    target_: Literal["anemoi.models.layers.mapper.GNNBackwardMapper"] = Field(..., alias="_target_")
    "GNN decoder object from anemoi.models.layers.mapper."
    num_channels: NonNegativeInt = Field(example=512)
    "Hidden dimension of the GNN decoder. Default to 512."
    trainable_size: NonNegativeInt = Field(default=0, example=8)
    "Size of trainable parameters vector. Default to 0."
    sub_graph_edge_attributes: list[str] = Field(default_factory=list)
    "Edge attributes to consider in the model component features."
    data_extractor_precision: ComputePrecision = Field(default="autocast")
    "Precision the data extractor runs in. 'autocast' follows the training precision; a dtype name runs it in that dtype with autocast switched off. Default to 'autocast'."


class GraphTransformerDecoderSchema(TransformerModelComponent):
    target_: Literal["anemoi.models.layers.mapper.GraphTransformerBackwardMapper"] = Field(..., alias="_target_")
    "Graph Transformer Decoder object from anemoi.models.layers.mapper."
    num_channels: NonNegativeInt = Field(example=512)
    "Hidden dimension of the Graph Transformer decoder. Default to 512."
    trainable_size: NonNegativeInt = Field(default=0, example=8)
    "Size of trainable parameters vector. Default to 0."
    sub_graph_edge_attributes: list[str] = Field(default_factory=list)
    "Edge attributes to consider in the model component features."
    qk_norm: bool = Field(example=False)
    "Normalize the query and key vectors. Default to False."
    initialise_data_extractor_zero: bool = Field(example=False)
    "Initialise the data extractor with zeros. Default to False."
    data_extractor_precision: ComputePrecision = Field(default="autocast")
    "Precision the data extractor runs in. 'autocast' follows the training precision; a dtype name runs it in that dtype with autocast switched off. Default to 'autocast'."

    @model_validator(mode="after")
    def check_valid_extras(self) -> Any:
        # This is a check to allow backwards compatibilty of the configs, as the extra fields are not required.
        allowed_extras = {
            "shard_strategy": str,
            "graph_attention_backend": str,
            "edge_pre_mlp": bool,
            "gradient_checkpointing": bool,
        }
        extras = getattr(self, "__pydantic_extra__", {}) or {}
        for extra_field, value in extras.items():
            if extra_field not in allowed_extras:
                msg = f"Extra field '{extra_field}' is not allowed. Allowed fields are: {list(allowed_extras.keys())}."
                raise ValueError(msg)
            if not isinstance(value, allowed_extras[extra_field]):
                msg = f"Extra field '{extra_field}' must be of type {allowed_extras[extra_field].__name__}."
                raise TypeError(msg)

        return self


class TransformerDecoderSchema(TransformerModelComponent):
    model_config = ConfigDict(extra="forbid")

    target_: Literal["anemoi.models.layers.mapper.TransformerBackwardMapper"] = Field(..., alias="_target_")
    "Transformer Decoder object from anemoi.models.layers.mapper."
    num_channels: NonNegativeInt = Field(example=512)
    "Hidden dimension of the Transformer decoder. Default to 512."
    window_size: Union[NonNegativeInt, None] = Field(example=512)
    "Attention window size along the longitude axis. Default to 512."
    dropout_p: NonNegativeFloat = Field(example=0.0)
    "Dropout probability used for multi-head self attention, default 0.0"
    qk_norm: bool = Field(default=False)
    "Normalize the query and key vectors. Default to False."
    attention_implementation: str = Field(example="scaled_dot_product_attention")
    "Attention implementation to use. Default to 'scaled_dot_product_attention'."
    neighbourhood: Optional[NeighbourhoodSchema] = Field(default=None)
    "Grid and neighbourhood size for attention_implementation 'neighbourhood'. Default to None."
    rotary_embeddings: Optional[RotaryEmbeddingsSchema] = Field(default=None)
    "Rotary position embeddings from the positions of the nodes on the sphere; off when None. Default to None."
    data_extractor_precision: ComputePrecision = Field(default="autocast")
    "Precision the data extractor runs in. 'autocast' follows the training precision; a dtype name runs it in that dtype with autocast switched off. Default to 'autocast'."

    @model_validator(mode="after")
    def check_neighbourhood(self) -> Any:
        return check_neighbourhood_attention(self)


class PointWiseBackwardMapperSchema(PointWiseMapperComponent):
    target_: Literal["anemoi.models.layers.mapper.PointWiseBackwardMapper"] = Field(..., alias="_target_")
    "Point-wise decoder object from anemoi.models.layers.mapper."
    num_channels: NonNegativeInt = Field(example=512)
    "Hidden dimension of the Point-wise decoder. Default to 512."
    initialise_data_extractor_zero: bool = Field(default=False)
    "Initialise the data extractor with zeros. Default to False."
    data_extractor_precision: ComputePrecision = Field(default="autocast")
    "Precision the data extractor runs in. 'autocast' follows the training precision; a dtype name runs it in that dtype with autocast switched off. Default to 'autocast'."


DecoderProcessorSchemas = Annotated[
    Union[
        GNNProcessorSchema,
        GraphTransformerProcessorSchema,
        TransformerProcessorSchema,
        PointWiseMLPProcessorSchema,
    ],
    Field(discriminator="target_"),
]


DecoderStageMapperSchemas = Annotated[
    Union[
        GNNDecoderSchema,
        GraphTransformerDecoderSchema,
        TransformerDecoderSchema,
        PointWiseBackwardMapperSchema,
    ],
    Field(discriminator="target_"),
]


class ProcessorStageSchema(BaseModel):
    """A stage that runs a processor on the nodes the features are on."""

    processor: DecoderProcessorSchemas
    """The processor. Its ``num_channels`` must match the width of the features it receives.

    A GNNProcessor or GraphTransformerProcessor needs edges between the nodes it runs on."""


class MapperStageSchema(BaseModel):
    """A stage that maps the features onto another node set, or changes their width on the same nodes."""

    mapper: DecoderStageMapperSchemas
    """The mapper. A GNN or graph transformer mapper needs edges from the current nodes to ``nodes``, and a
    PointWiseBackwardMapper keeps the nodes it is given."""
    nodes: str = Field(..., min_length=1)
    "A node set of the graph, or ``target`` for the dataset being decoded."


def _stage_tag(stage: Any) -> str | None:
    """Tell a processor stage from a mapper stage by its key, so a bad stage reports the errors of its own kind."""
    if isinstance(stage, ProcessorStageSchema):
        return "processor"
    if isinstance(stage, MapperStageSchema):
        return "mapper"
    if isinstance(stage, Mapping):
        return "processor" if "processor" in stage else "mapper" if "mapper" in stage else None
    return None


DecoderStageSchemas = Annotated[
    Union[Annotated[ProcessorStageSchema, Tag("processor")], Annotated[MapperStageSchema, Tag("mapper")]],
    Discriminator(_stage_tag),
]


class StagedBackwardMapperSchema(BaseModel):
    """Settings for a decoder made of an ordered list of processor and mapper stages."""

    target_: Literal["anemoi.models.layers.mapper.StagedBackwardMapper"] = Field(..., alias="_target_")
    "The decoder class to create."
    stages: list[DecoderStageSchemas] = Field(..., min_length=1)
    """The stages in order. The chain starts on the hidden mesh, must reach ``target`` through a mapper, and
    stays on the target nodes from then on. A mapper produces the width of the processor after it, or its own
    ``num_channels`` when a mapper follows. If the last stage is a processor, a LayerNorm and a linear layer turn
    its features into predictions. ``initialise_data_extractor_zero`` may only be set on the last mapper, where it
    sets the layer that makes the predictions to zero. The last mapper's ``data_extractor_precision`` also sets the
    precision that layer runs in."""

    def layout(self) -> StageLayout:
        """The stages as the layer reads them."""
        return StageLayout.from_config([stage.model_dump(by_alias=True) for stage in self.stages])

    @model_validator(mode="after")
    def check_stages(self) -> "StagedBackwardMapperSchema":
        self.layout()
        for index, (stage, next_stage) in enumerate(zip(self.stages, self.stages[1:])):
            if isinstance(stage, ProcessorStageSchema) and isinstance(next_stage, ProcessorStageSchema):
                if stage.processor.num_channels != next_stage.processor.num_channels:
                    raise ValueError(
                        f"Stages {index} and {index + 1} are processors with {stage.processor.num_channels} and "
                        f"{next_stage.processor.num_channels} channels; a processor keeps the width it is given."
                    )
        return self
