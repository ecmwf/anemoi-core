# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#


import logging
from typing import Annotated, Literal

from pydantic import Field

from anemoi.graphs.schemas.normalise import ImplementedNormalisationSchema
from anemoi.utils.schemas import BaseModel

LOGGER = logging.getLogger(__name__)


class PlanarAreaWeightSchema(BaseModel):
    target_: Literal[
        "anemoi.graphs.nodes.attributes.PlanarAreaWeights",
        "anemoi.graphs.nodes.attributes.UniformWeights",
        "anemoi.graphs.nodes.attributes.CosineLatWeightedAttribute",
        "anemoi.graphs.nodes.attributes.IsolatitudeAreaWeights",
    ] = Field(..., alias="_target_")
    "Implementation of the area of the nodes as the weights from anemoi.graphs.nodes.attributes."
    norm: ImplementedNormalisationSchema | None = Field(default=None, examples=["unit-max"])
    "Normalisation of the weights. Defaults to no normalisation."


class MaskedPlanarAreaWeightsSchema(BaseModel):
    target_: Literal["anemoi.graphs.nodes.attributes.MaskedPlanarAreaWeights"] = Field(..., alias="_target_")
    "Implementation of the area of the nodes as the weights from anemoi.graphs.nodes.attributes."
    mask_node_attr_name: str = Field(examples="cutout_mask")
    "Attribute name to mask the area weights."
    norm: ImplementedNormalisationSchema | None = Field(default=None, examples=["unit-max"])
    "Normalisation of the weights. Defaults to no normalisation."


class SphericalAreaWeightSchema(BaseModel):
    target_: Literal["anemoi.graphs.nodes.attributes.SphericalAreaWeights"] = Field(..., alias="_target_")
    "Implementation of the 3D area of the nodes as the weights from anemoi.graphs.nades.attributes."
    norm: ImplementedNormalisationSchema | None = Field(default=None, examples=["unit-max"])
    "Normalisation of the weights. Defaults to no normalisation."
    fill_value: float = Field(default=0.0, examples=[0])
    "Value to fill the empty regions."


class CutOutMaskSchema(BaseModel):
    target_: Literal["anemoi.graphs.nodes.attributes.CutOutMask", "anemoi.graphs.nodes.attributes.LimitedAreaMask"] = (
        Field(..., alias="_target_")
    )
    "Implementation of the area masks from anemoi.graphs.nodes.attributes."


class GridsMaskSchema(BaseModel):
    target_: Literal["anemoi.graphs.nodes.attributes.GridsMask"] = Field(..., alias="_target_")
    "Implementation of the grids mask from anemoi.graphs.nodes.attributes."
    grids: list[int] | int = Field(examples=[0, [0]])
    "Position of the grids to consider as True."


class AnemoiDatasetVariableMaskSchema(BaseModel):
    target_: Literal[
        "anemoi.graphs.nodes.attributes.NonmissingAnemoiDatasetVariable",
        "anemoi.graphs.nodes.attributes.NonzeroAnemoiDatasetVariable",
    ] = Field(..., alias="_target_")
    "Mask from the non-missing or non-zero values of an anemoi-datasets variable, from anemoi.graphs.nodes.attributes."
    variable: str
    "The anemoi-datasets variable to use."


class AnemoiDatasetVariableWeightsSchema(BaseModel):
    target_: Literal["anemoi.graphs.nodes.attributes.AnemoiDatasetVariableWeights"] = Field(..., alias="_target_")
    "Weights read from an anemoi-datasets variable, from anemoi.graphs.nodes.attributes."
    variable: str
    "The anemoi-datasets variable to use as weights."
    norm: ImplementedNormalisationSchema | None = Field(default=None, examples=["unit-max"])
    "Normalisation of the weights. Defaults to no normalisation."


class TimedeltasSchema(BaseModel):
    target_: Literal["anemoi.graphs.nodes.attributes.Timedeltas"] = Field(..., alias="_target_")
    "Runtime timedelta node encoder."
    scale_seconds: float = Field(default=3600.0, gt=0, allow_inf_nan=False)
    "Number of input seconds per scaled unit."
    periods: list[Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(default_factory=list)
    "Fourier periods expressed in scaled units."
    dtype: str = Field(default="float32")
    "Torch floating-point output dtype."


SingleAttributeSchema = (
    PlanarAreaWeightSchema
    | MaskedPlanarAreaWeightsSchema
    | SphericalAreaWeightSchema
    | CutOutMaskSchema
    | GridsMaskSchema
    | AnemoiDatasetVariableMaskSchema
    | AnemoiDatasetVariableWeightsSchema
    | TimedeltasSchema
)


class BooleanOperationSchema(BaseModel):
    target_: Literal[
        "anemoi.graphs.nodes.attributes.BooleanNot",
        "anemoi.graphs.nodes.attributes.BooleanAndMask",
        "anemoi.graphs.nodes.attributes.BooleanOrMask",
    ] = Field(..., alias="_target_")
    "Implementation of boolean masks from anemoi.graphs.nodes.attributes"
    masks: str | SingleAttributeSchema | list[str | SingleAttributeSchema]


NodeAttributeSchemas = SingleAttributeSchema | BooleanOperationSchema
