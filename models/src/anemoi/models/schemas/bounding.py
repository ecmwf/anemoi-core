# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from anemoi.utils.schemas import BaseModel


class ReluBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.ReluBounding"] = Field(..., alias="_target_")
    "Relu bounding object defined in anemoi.models.layers.bounding."
    variables: list[str]
    "List of variables to bound using the Relu method."


class LeakyReluBoundingSchema(ReluBoundingSchema):
    target_: Literal["anemoi.models.layers.bounding.LeakyReluBounding"] = Field(..., alias="_target_")
    "Leaky Relu bounding object defined in anemoi.models.layers.bounding."


class SigmoidBoundingSchema(ReluBoundingSchema):
    target_: Literal["anemoi.models.layers.bounding.SigmoidBounding"] = Field(..., alias="_target_")
    "Sigmoid bounding object defined in anemoi.models.layers.bounding. Maps the variables to (min_val, max_val)."
    min_val: float = 0.0
    "The lower limit of the output range of the sigmoid."
    max_val: float = 1.0
    "The upper limit of the output range of the sigmoid."


class SoftmaxBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.SoftmaxBounding"] = Field(..., alias="_target_")
    "Softmax bounding object defined in anemoi.models.layers.bounding. Turns the class variables into probabilities."
    variables: list[str] = Field(..., min_length=2)
    "The class variables of one categorical variable, at least two."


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


class NormalizedHardtanhBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.NormalizedHardtanhBounding"] = Field(..., alias="_target_")
    "Normalized hard tanh bounding object defined in anemoi.models.layers.bounding."
    variables: list[str]
    "List of variables to bound using the normalized hard tanh method."
    min_val: list[float]
    "Minimum values in physical units, one per variable."
    max_val: list[float]
    "Maximum values in physical units, one per variable."
    normalizer: list[str]
    "Normalization method per variable, as configured for that variable in the input normalizer."

    @model_validator(mode="after")
    def check_limits_match_variables(self) -> NormalizedHardtanhBoundingSchema:
        assert len(self.normalizer) == len(self.variables), f"{self.__class__} needs one normalizer per variable."
        assert len(self.min_val) == len(self.variables), f"{self.__class__} needs one min_val per variable."
        assert len(self.max_val) == len(self.variables), f"{self.__class__} needs one max_val per variable."
        assert all(lower <= upper for lower, upper in zip(self.min_val, self.max_val)), (
            f"{self.__class__} requires each min_val to be at or below the corresponding max_val."
        )
        return self


class NormalizedLeakyHardtanhBoundingSchema(NormalizedHardtanhBoundingSchema):
    target_: Literal["anemoi.models.layers.bounding.NormalizedLeakyHardtanhBounding"] = Field(..., alias="_target_")
    "Leaky normalized hard tanh bounding object defined in anemoi.models.layers.bounding."


class ForcingMaskBoundingSchema(BaseModel):
    target_: Literal["anemoi.models.layers.bounding.ForcingMaskBounding"] = Field(..., alias="_target_")
    variables: list[str]
    normalizer: list[str]
    "Normalisation method of each variable, to normalise the fill value."
    mask: dict
    "Config (with a _target_) of a callable returning a boolean mask from the target forcings."
    fill_value: float = 0.0
    "Fill value in physical units."

    @model_validator(mode="after")
    def check_normalizers_match_variables(self) -> ForcingMaskBoundingSchema:
        assert len(self.normalizer) == len(self.variables), f"{self.__class__} needs one normalizer per variable."
        return self


BoundingSchema = Annotated[
    Union[
        ReluBoundingSchema,
        LeakyReluBoundingSchema,
        SigmoidBoundingSchema,
        SoftmaxBoundingSchema,
        FractionBoundingSchema,
        LeakyFractionBoundingSchema,
        HardtanhBoundingSchema,
        LeakyHardtanhBoundingSchema,
        NormalizedReluBoundingSchema,
        NormalizedLeakyReluBoundingSchema,
        NormalizedHardtanhBoundingSchema,
        NormalizedLeakyHardtanhBoundingSchema,
        ForcingMaskBoundingSchema,
    ],
    Field(discriminator="target_"),
]
