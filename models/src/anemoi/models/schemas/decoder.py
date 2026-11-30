# (C) Copyright 2024- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from typing import Annotated
from typing import Any
from typing import Literal
from typing import Optional
from typing import Union

from pydantic import Field
from pydantic import NonNegativeFloat
from pydantic import NonNegativeInt
from pydantic import model_validator

from anemoi.utils.schemas import BaseModel

from .common_components import GNNModelComponent
from .common_components import PointWiseMapperComponent
from .common_components import TransformerModelComponent
from .processor import GNNProcessorSchema
from .processor import GraphTransformerProcessorSchema
from .processor import PointWiseMLPProcessorSchema
from .processor import TransformerProcessorSchema


class GNNDecoderSchema(GNNModelComponent):
    target_: Literal["anemoi.models.layers.mapper.GNNBackwardMapper"] = Field(..., alias="_target_")
    "GNN decoder object from anemoi.models.layers.mapper."
    num_channels: NonNegativeInt = Field(example=512)
    "Hidden dimension of the GNN decoder. Default to 512."
    trainable_size: NonNegativeInt = Field(default=0, example=8)
    "Size of trainable parameters vector. Default to 0."
    sub_graph_edge_attributes: list[str] = Field(default_factory=list)
    "Edge attributes to consider in the model component features."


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
    target_: Literal["anemoi.models.layers.mapper.TransformerBackwardMapper"] = Field(..., alias="_target_")
    "Transformer Decoder object from anemoi.models.layers.mapper."
    num_channels: NonNegativeInt = Field(example=512)
    "Hidden dimension of the Transformer decoder. Default to 512."
    window_size: Union[NonNegativeInt, None] = Field(example=512)
    "Attention window size along the longitude axis. Default to 512."
    dropout_p: NonNegativeFloat = Field(example=0.0)
    "Dropout probability used for multi-head self attention, default 0.0"
    attention_implementation: str = Field(example="scaled_dot_product_attention")
    "Attention implementation to use. Default to 'scaled_dot_product_attention'."
    softcap: NonNegativeFloat = Field(example=0.0)
    "Softcap value for attention. Default to 0.0."
    use_alibi_slopes: bool = Field(example=False)
    "Use alibi slopes for attention implementation. Default to False."
    use_rotary_embeddings: bool = Field(example=False)
    "Use rotary embeddings for attention implementation. Default to False."


class PointWiseBackwardMapperSchema(PointWiseMapperComponent):
    target_: Literal["anemoi.models.layers.mapper.PointWiseBackwardMapper"] = Field(..., alias="_target_")
    "Point-wise decoder object from anemoi.models.layers.mapper."
    num_channels: NonNegativeInt = Field(example=512)
    "Hidden dimension of the Point-wise decoder. Default to 512."
    initialise_data_extractor_zero: bool = Field(default=False)
    "Initialise the data extractor with zeros. Default to False."


DecoderProcessorSchemas = Annotated[
    Union[
        GNNProcessorSchema,
        GraphTransformerProcessorSchema,
        TransformerProcessorSchema,
        PointWiseMLPProcessorSchema,
    ],
    Field(discriminator="target_"),
]


class BackwardMapperWithProcessorsSchema(BaseModel):
    """Settings for a backward mapper with optional processing before and after it."""

    target_: Literal["anemoi.models.layers.mapper.BackwardMapperWithProcessors"] = Field(..., alias="_target_")
    "The decoder class to create."
    hidden_processor: Optional[DecoderProcessorSchemas] = Field(default=None)
    """Run on the hidden mesh before mapping. Its channel count must match the hidden features.

    A GNNProcessor or GraphTransformerProcessor needs edges between nodes on that mesh."""
    mapper: Union[
        GNNDecoderSchema,
        GraphTransformerDecoderSchema,
        TransformerDecoderSchema,
        PointWiseBackwardMapperSchema,
    ] = Field(..., discriminator="target_")
    "Mapper from the hidden mesh to the target nodes."
    output_processor: Optional[DecoderProcessorSchemas] = Field(default=None)
    """Run on the target nodes after mapping.

    The mapper produces ``num_channels`` features per node for this processor. A LayerNorm and a linear layer
    turn the processed features into predictions. The mapper's ``initialise_data_extractor_zero`` option sets
    the final linear layer's weights and bias to zero. A GNNProcessor or GraphTransformerProcessor needs
    edges between nodes in the target dataset."""
