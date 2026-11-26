# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from collections.abc import Iterable
from enum import Enum
from typing import Any
from typing import Union

from pydantic import Field
from pydantic import RootModel
from pydantic import TypeAdapter
from pydantic import ValidationError
from pydantic import field_validator
from pydantic import model_validator

from anemoi.models.preprocessing.normalization import NORMALIZATION_STATISTICS
from anemoi.utils.schemas import BaseModel


class NormalizerSchema(BaseModel):
    default: Union[str, None] = Field(literals=list(NORMALIZATION_STATISTICS))
    """Normalizer default method to apply"""
    remap: Union[dict[str, str], None] = Field(default_factory=dict)
    """Dictionary for remapping variables"""
    std: Union[list[str], None] = Field(default_factory=list)
    """Variables to normalise with std"""
    mean_std: Union[list[str], None] = Field(default_factory=list, alias="mean-std")
    """Variables to mormalize with mean-std"""
    min_max: Union[list[str], None] = Field(default_factory=list, alias="min-max")
    """Variables to normalize with min-max."""
    max: Union[list[str], None] = Field(default_factory=list)
    """Variables to normalize with max."""
    none: Union[list[str], None] = Field(default_factory=list)
    """Variables not to be normalized."""


class ImputerSchema(BaseModel):
    default: str = Field(literals=["none", "mean", "stdev"])
    "Imputer default method to apply."
    maximum: Union[list[str], None] = Field(default_factory=list)
    minimum: Union[list[str], None] = Field(default_factory=list)
    mean: Union[list[str], None] = Field(default_factory=list)
    none: Union[list[str], None] = Field(default_factory=list)
    "Variables not to be imputed."


class ConstantImputerSchema(RootModel[dict[Any, Any]]):
    """Schema for ConstantImputer.

    Expects the config to have keys corresponding to available statistics
    and values as lists of variables to impute.:
    ```
    default: "none"
    1:
        - y
    5.0:
        - x
    3.14:
        - q
    none:
        - z
        - other
    ```
    """

    @field_validator("root")
    @classmethod
    def validate_entries(cls, values: dict[Union[int, float, str], Union[str, list[str]]]) -> dict[Any, Any]:

        for k, v in values.items():
            if k == "default":
                if not isinstance(v, (int, float)):
                    if v is None or v == "none" or v == "None":
                        continue
                    msg = f'"default" must map to a float or None, got {type(v).__name__}'
                    raise TypeError(msg)
            elif k == "none":
                if not isinstance(v, list) or not all(isinstance(i, str) for i in v):
                    msg = f'"none" must map to a list of strings, got {v}'
                    raise TypeError(msg)

            # Accept numeric keys as int or float
            elif isinstance(k, (int, float)):
                if not isinstance(v, Iterable) or isinstance(v, (str, bytes)):
                    msg = f'Key "{k}" must map to a list of strings, got {v}'
                    raise TypeError(msg)
                if not all(isinstance(i, str) for i in v):
                    msg = f'Key "{k}" must map to a list of strings, got {v}'
                    raise TypeError(msg)

            # Reject all other keys
            else:
                msg = f'Key "{k}" must be either a number, "none" or "default", got {type(k).__name__}'
                raise TypeError(msg)

        return values


class PostprocessorSchema(BaseModel):
    default: str = Field(literals=["none", "relu", "hardtanh", "hardtanh_0_1"])
    "Postprocessor default method to apply."
    relu: Union[list[str], None] = Field(default_factory=list)
    "Variables to postprocess with relu."
    hardtanh: Union[list[str], None] = Field(default_factory=list)
    "Variables to postprocess with hardtanh."
    hardtanh_0_1: Union[list[str], None] = Field(default_factory=list)
    "Variables to postprocess with hardtanh in range [0, 1]."
    none: Union[list[str], None] = Field(default_factory=list)
    "Variables not to be postprocessed."


class NormalizedReluPostprocessorSchema(RootModel[dict[Any, Any]]):
    """Schema for the NormalizedReluPostProcessor.

    Expects the config to have keys corresponding to customizable thresholds and lists of variables
    to postprocess and a normalizer to apply to thresholds.:
    ```
    normalizer: 'mean-std'
    1:
        - y
    0:
        - x
    3.14:
        - q
    ```
    """

    @field_validator("root")
    @classmethod
    def validate_entries(cls, values: dict[Union[int, float, str], Union[str, list[str]]]) -> dict[Any, Any]:

        for k, v in values.items():
            if k == "normalizer":
                if not isinstance(v, str):  #
                    msg = f'"normalizer" must map to a string, got {v}'
                    raise TypeError(msg)
                if v not in NORMALIZATION_STATISTICS:
                    msg = f'"normalizer" must be one of {list(NORMALIZATION_STATISTICS)}, got {v}'
                    raise ValueError(msg)

            # Accept numeric keys as int or float
            elif isinstance(k, (int, float)):
                if not isinstance(v, Iterable) or isinstance(v, (str, bytes)):
                    msg = f'Key "{k}" must map to a list of strings, got {v}'
                    raise TypeError(msg)
                if not all(isinstance(i, str) for i in v):
                    msg = f'Key "{k}" must map to a list of strings, got {v}'
                    raise TypeError(msg)

            # Reject all other keys
            else:
                msg = f'Key "{k}" must be either a number, "normalizer", got {type(k).__name__}'
                raise TypeError(msg)

        return values


class ConditionalZeroPostprocessorSchema(RootModel[dict[Any, Any]]):
    """Schema for ConditionalZeroPostProcessor.

    Expects the config to have keys corresponding to customizable values and lists of variables
    to postprocess and a variable to use for postprocessing.:

    ```
    default: "none"
    remap: "x"
    0:
        - y
    5.0:
        - x
    3.14:
        - q
    ```

    If "x" is zero, "y" will be postprocessed with 0, "x" with 5.0 and "q" with 3.14.
    """

    @field_validator("root")
    @classmethod
    def validate_entries(cls, values: dict[Union[int, float, str], Union[str, list[str]]]) -> dict[Any, Any]:

        for k, v in values.items():
            if k == "default":
                if not isinstance(v, (int, float)):
                    if v is None or v == "none" or v == "None":
                        continue
                    msg = f'"default" must map to a float or None, got {type(v).__name__}'
                    raise TypeError(msg)
            elif k == "remap":
                if not isinstance(v, str):
                    msg = f'"remap" must map to a strings, got {v}'
                    raise TypeError(msg)

            # Accept numeric keys as int or float
            elif isinstance(k, (int, float)):
                if not isinstance(v, Iterable) or isinstance(v, (str, bytes)):
                    msg = f'Key "{k}" must map to a list of strings, got {v}'
                    raise TypeError(msg)
                if not all(isinstance(i, str) for i in v):
                    msg = f'Key "{k}" must map to a list of strings, got {v}'
                    raise TypeError(msg)

            # Reject all other keys
            else:
                msg = f'Key "{k}" must be either a number, "none" or "default", got {type(k).__name__}'
                raise TypeError(msg)

        return values


class ConditionalNaNPostprocessorSchema(BaseModel):
    default: str = Field(literals=["none", "nan"], default="none")
    "Postprocessor default method to apply."
    remap: str
    "Name of conditional variable."
    nan: Union[list[str], None] = Field(default_factory=list)
    "Variables to postprocess with NaNs."
    none: Union[list[str], None] = Field(default_factory=list)
    "Variables not to be postprocessed."


class RemapperSchema(BaseModel):
    default: str = Field(literals=["none", "log1p", "sqrt", "boxcox"])
    "Remapper default method to apply."
    none: Union[list[str], None] = Field(default_factory=list)
    "Variables not to be remapped."


class InputOnlyImputerSchema(RootModel[dict[Any, Any]]):
    """Schema for InputOnlyImputer.

    Expects keys corresponding to available statistics or constant values,
    mapping to lists of variables to impute, plus the optional special keys
    `default` (statistic name, constant or "none") and `multi_step` (int):
    ```
    default: "none"
    multi_step: 2
    mean:
        - y
    0.0:
        - x
    none:
        - z
    ```
    """

    @field_validator("root")
    @classmethod
    def validate_entries(cls, values: dict[Union[int, float, str], Any]) -> dict[Any, Any]:
        statistic_keys = {"mean", "stdev", "minimum", "maximum"}

        def _is_variable_list(v: Any) -> bool:
            return isinstance(v, Iterable) and not isinstance(v, (str, bytes)) and all(isinstance(i, str) for i in v)

        for k, v in values.items():
            if k == "default":
                if isinstance(v, (int, float)) or v in statistic_keys or v is None or v in ("none", "None"):
                    continue
                msg = f'"default" must be a number, a statistic name or "none", got {v!r}'
                raise TypeError(msg)
            elif k == "multi_step":
                if not isinstance(v, int) or v < 1:
                    msg = f'"multi_step" must be a positive integer, got {v!r}'
                    raise TypeError(msg)
            elif k == "none" or k in statistic_keys or isinstance(k, (int, float)):
                if not _is_variable_list(v):
                    msg = f'Key "{k}" must map to a list of strings, got {v}'
                    raise TypeError(msg)
            else:
                msg = f'Key "{k}" must be a number, a statistic name, "none", "default" or "multi_step", got {k!r}'
                raise TypeError(msg)

        return values


class RandomSpatialDropoutSchema(BaseModel):
    """Schema for RandomSpatialDropout."""

    dropout_prob: float = Field(0.0, ge=0.0, le=1.0)
    "Probability of dropping each valid input value."
    dropout_variables: Union[list[str], None] = None
    "Variables to apply dropout to; defaults to all non-forcing variables."
    multi_step: Union[int, None] = Field(None, ge=1)
    "Number of leading time steps of a gridded view dropout is applied to; None for all."


class StructuredDropoutGroupSchema(BaseModel):
    """Schema for one observing-system group of StructuredObsDropout."""

    variables: list[str] = Field(..., min_length=1)
    "fnmatch patterns of the group's input variables."
    stream_prob: float = Field(0.0, ge=0.0, le=1.0)
    "Per-sample probability of dropping the whole group."
    cell_prob: float = Field(0.0, ge=0.0, le=1.0)
    "Per-cell probability of dropping the group's whole column."
    n_blocks: int = Field(0, ge=0)
    "Number of random discs per sample in which the group is dropped."
    block_radius_km: float = Field(0.0, ge=0.0)
    "Radius of each disc in km."
    allow_forcing: bool = False
    "Allow the group to match forcing variables."


class StructuredObsDropoutSchema(BaseModel):
    """Schema for StructuredObsDropout."""

    groups: dict[str, StructuredDropoutGroupSchema]
    "Observing-system groups to drop."
    multi_step: Union[int, None] = Field(None, ge=1)
    "Number of leading time steps of a gridded view dropout is applied to; None for all."
    max_streams_dropped: Union[int, None] = Field(None, ge=0)
    "Maximum number of whole groups dropped per sample."
    dropout_prob: float = Field(1.0, ge=0.0)
    "Global multiplier on every group probability (scheduled by DropoutScheduler)."
    coordinate_variables: Union[dict[str, str], None] = None
    "Override names of the sin/cos latitude/longitude input columns used for block dropout."
    shared_masks: bool = False
    "Draw the masks once per training batch and reuse them for every gridded view of it (inputs and DA observations)."
    per_step_masks: bool = False
    "Draw cell and block masks independently per dropped time step (stream outages stay shared)."
    clean_sample_prob: float = Field(0.0, ge=0.0, le=1.0)
    "Per-sample probability of dropping nothing (fully observed inputs); not scaled by dropout_prob."

    @model_validator(mode="after")
    def check_mask_sharing(self) -> "StructuredObsDropoutSchema":
        """Masks shared across views cannot also be drawn per time step."""
        if self.shared_masks and self.per_step_masks:
            msg = "shared_masks and per_step_masks cannot both be set."
            raise ValueError(msg)
        return self


class PreprocessorTarget(str, Enum):
    normalizer = "anemoi.models.preprocessing.normalizer.InputNormalizer"
    imputer = "anemoi.models.preprocessing.imputer.InputImputer"
    const_imputer = "anemoi.models.preprocessing.imputer.ConstantImputer"
    input_only_imputer = "anemoi.models.preprocessing.imputer.InputOnlyImputer"
    spatial_dropout = "anemoi.models.preprocessing.spatial_dropout.RandomSpatialDropout"
    structured_dropout = "anemoi.models.preprocessing.structured_dropout.StructuredObsDropout"
    remapper = "anemoi.models.preprocessing.remapper.Remapper"
    postprocessor = "anemoi.models.preprocessing.postprocessor.Postprocessor"
    conditional_zero_postprocessor = "anemoi.models.preprocessing.postprocessor.ConditionalZeroPostprocessor"
    conditional_nan_postprocessor = "anemoi.models.preprocessing.postprocessor.ConditionalNaNPostprocessor"
    normalized_relu_postprocessor = "anemoi.models.preprocessing.postprocessor.NormalizedReluPostprocessor"


target_to_schema = {
    PreprocessorTarget.normalizer: NormalizerSchema,
    PreprocessorTarget.imputer: ImputerSchema,
    PreprocessorTarget.const_imputer: ConstantImputerSchema,
    PreprocessorTarget.input_only_imputer: InputOnlyImputerSchema,
    PreprocessorTarget.spatial_dropout: RandomSpatialDropoutSchema,
    PreprocessorTarget.structured_dropout: StructuredObsDropoutSchema,
    PreprocessorTarget.remapper: RemapperSchema,
    PreprocessorTarget.postprocessor: PostprocessorSchema,
    PreprocessorTarget.conditional_zero_postprocessor: ConditionalZeroPostprocessorSchema,
    PreprocessorTarget.conditional_nan_postprocessor: ConditionalNaNPostprocessorSchema,
    PreprocessorTarget.normalized_relu_postprocessor: NormalizedReluPostprocessorSchema,
}


class PreprocessorSchema(BaseModel, validate_assignment=False):
    target_: PreprocessorTarget = Field(..., alias="_target_")
    "Processor object from anemoi.models.preprocessing.[normalizer|imputer|remapper]."
    config: Union[dict, NormalizerSchema, ImputerSchema, PostprocessorSchema, RemapperSchema]
    "Target schema containing processor methods."

    @model_validator(mode="after")
    def schema_consistent_with_target(self) -> type["PreprocessorSchema"]:
        schema_cls = target_to_schema.get(self.target_)
        if schema_cls is None:
            error_msg = f"Unknown target: {self.target_}"
            raise ValidationError(error_msg)

        validated = TypeAdapter(schema_cls).validate_python(self.config)
        # If it's a RootModel (like ConstantImputerSchema), extract the root dict
        if hasattr(validated, "root"):
            self.config = validated.root

        return self
