# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#


from enum import Enum
from typing import Literal

from pydantic import Field

from anemoi.graphs.schemas.normalise import ImplementedNormalisationSchema
from anemoi.utils.schemas import BaseModel


class ImplementedEdgeAttributeSchema(str, Enum):
    edge_length = "anemoi.graphs.edges.attributes.EdgeLength"
    azimuth = "anemoi.graphs.edges.attributes.Azimuth"
    gaussian_weights = "anemoi.graphs.edges.attributes.GaussianDistanceWeights"
    radial_basis_features = "anemoi.graphs.edges.attributes.RadialBasisFeatures"


class BaseEdgeAttributeSchema(BaseModel):
    target_: ImplementedEdgeAttributeSchema = Field(..., alias="_target_")
    "Edge attribute builder object from anemoi.graphs.edges.attributes"
    norm: ImplementedNormalisationSchema = Field(example="unit-std")
    "Normalisation method applied to the edge attribute."


class EdgeAttributeFromNodeSchema(BaseModel):
    target_: Literal[
        "anemoi.graphs.edges.attributes.AttributeFromSourceNode",
        "anemoi.graphs.edges.attributes.AttributeFromTargetNode",
    ] = Field(..., alias="_target_")
    "Edge attributes from node attribute"
    norm: ImplementedNormalisationSchema = Field(example="unit-std")
    "Normalisation method applied to the edge attribute."


class EdgeDirectionSchema(BaseModel):
    target_: Literal["anemoi.graphs.edges.attributes.EdgeDirection"] = Field(..., alias="_target_")
    "Edge direction as a 2D unit vector at the target node"
    legacy: bool = Field(
        default=True,
        description="True uses the old behaviour, where the vector turns with target longitude. "
        "False uses the new behaviour, with east and north at the target.",
    )
    norm: ImplementedNormalisationSchema = Field(example="unit-std")
    "Normalisation method applied to the edge attribute."


class DirectionalHarmonicsSchema(BaseModel):
    target_: Literal["anemoi.graphs.edges.attributes.DirectionalHarmonics"] = Field(..., alias="_target_")
    "Directional harmonics from edge directions"
    order: int = Field(default=3, description="Maximum order of harmonics to compute")
    legacy: bool = Field(
        default=True,
        description="True uses the old behaviour, based on the old edge direction. "
        "False uses the new behaviour, with the compass bearing as the angle.",
    )
    norm: ImplementedNormalisationSchema | None = Field(default=None, description="Normalization method")
    dtype: str = Field(default="float32", description="Data type for computations")


class RadialBasisFeaturesSchema(BaseModel):
    target_: Literal["anemoi.graphs.edges.attributes.RadialBasisFeatures"] = Field(..., alias="_target_")
    "Radial basis function features from edge distances"
    r_scale: float | None = Field(default=None, description="Global scale factor (None for adaptive per-node scaling)")
    centers: list[float] | None = Field(default=None, description="RBF center positions [0, 1]")
    sigma: float = Field(default=0.2, description="Width of Gaussian RBF functions")
    epsilon: float = Field(default=1e-10, description="Small constant to avoid division by zero")
    dtype: str = Field(default="float32", description="Data type for computations")


class TimedeltasSchema(BaseModel):
    target_: Literal["anemoi.graphs.edges.attributes.Timedeltas"] = Field(..., alias="_target_")
    "Runtime timedelta edge attribute."
    node_axis: Literal["source", "target"]
    "Endpoint from which timedeltas are propagated."
    scale_seconds: float = Field(default=3600.0, gt=0, allow_inf_nan=False)
    "Number of input seconds per scaled unit."
    dtype: str = Field(default="float32")
    "Torch floating-point output dtype."


class AttributeFromNodeToEdgeSchema(BaseModel):
    target_: Literal["anemoi.graphs.edges.attributes.AttributeFromNodeToEdge"] = Field(..., alias="_target_")
    "Runtime node feature edge attribute."
    node_axis: Literal["source", "target"]
    "Endpoint from which node features are propagated."
    num_features: int = Field(gt=0)
    "Number of node feature columns propagated to each edge."
    dtype: str = Field(default="float32")
    "Torch floating-point output dtype."


EdgeAttributeSchema = (
    BaseEdgeAttributeSchema
    | EdgeAttributeFromNodeSchema
    | EdgeDirectionSchema
    | DirectionalHarmonicsSchema
    | RadialBasisFeaturesSchema
    | TimedeltasSchema
    | AttributeFromNodeToEdgeSchema
)
