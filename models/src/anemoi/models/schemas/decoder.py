# (C) Copyright 2024- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, model_validator

from anemoi.utils.schemas import BaseModel

from .common_components import (
    GNNModelComponent,
    NeighbourhoodSchema,
    PointWiseMapperComponent,
    RotaryEmbeddingsSchema,
    TransformerModelComponent,
    check_neighbourhood_attention,
)

ComputePrecision = Literal["autocast", "float64", "float32", "bfloat16", "float16"]


class LinearDataExtractorSchema(BaseModel):
    """The default decoder head applies LayerNorm then Linear."""

    target_: Literal["anemoi.models.layers.data_extractor.LinearDataExtractor"] = Field(..., alias="_target_")


class GainDataExtractorSchema(BaseModel):
    """A linear decoder head with a learned gain for each node and output variable."""

    target_: Literal["anemoi.models.layers.data_extractor.GainDataExtractor"] = Field(..., alias="_target_")
    max_log_gain: PositiveFloat = Field(default=2.0)
    "Maximum absolute log gain. Default to 2.0."


DataExtractorSchemas = Annotated[
    Union[LinearDataExtractorSchema, GainDataExtractorSchema], Field(discriminator="target_")
]


def _default_data_extractor() -> LinearDataExtractorSchema:
    return LinearDataExtractorSchema(_target_="anemoi.models.layers.data_extractor.LinearDataExtractor")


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
    qk_norm: Union[bool, Literal["off", "unfused", "fused"]] = Field(example=False)
    """Normalize the query and key vectors: "off" (or False), "unfused" (or True; QueryNorm/KeyNorm layers before
    the attention, torch.compile'd on GPU) or "fused" (LayerNorm inside the triton attention kernels). Default to False."""
    initialise_data_extractor_zero: bool = Field(example=False)
    "Initialise the data extractor with zeros. Default to False."
    data_extractor: DataExtractorSchemas = Field(default_factory=_default_data_extractor)
    "Layer that maps hidden channels to output variables. Default to LinearDataExtractor."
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
    data_extractor: DataExtractorSchemas = Field(default_factory=_default_data_extractor)
    "Layer that maps hidden channels to output variables. Default to LinearDataExtractor."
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
    data_extractor: DataExtractorSchemas = Field(default_factory=_default_data_extractor)
    "Layer that maps hidden channels to output variables. Default to LinearDataExtractor."
    data_extractor_precision: ComputePrecision = Field(default="autocast")
    "Precision the data extractor runs in. 'autocast' follows the training precision; a dtype name runs it in that dtype with autocast switched off. Default to 'autocast'."
