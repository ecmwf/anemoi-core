# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

from anemoi.models.preprocessing.normalization import NORMALIZATION_STATISTICS
from anemoi.models.schemas.data_processor import (
    ImputerSchema,
    NormalizerSchema,
    PostprocessorSchema,
    PreprocessorSchema,
    PreprocessorTarget,
    RemapperSchema,
)


def test_preprocessor_with_raw_dict():
    raw_config = {"default": "mean-std", "min-max": ["x"], "max": ["y"], "none": ["z"], "mean-std": ["q"]}
    schema = PreprocessorSchema(_target_="anemoi.models.preprocessing.normalizer.InputNormalizer", config=raw_config)

    assert schema.target_ == "anemoi.models.preprocessing.normalizer.InputNormalizer"
    assert schema.config == raw_config


def test_preprocessor_with_normalizer_instance():
    normalizer_instance = NormalizerSchema(default="std", remap={"x": "z", "y": "x"})
    schema = PreprocessorSchema(
        _target_="anemoi.models.preprocessing.normalizer.InputNormalizer", config=normalizer_instance
    )

    assert schema.target_ == "anemoi.models.preprocessing.normalizer.InputNormalizer"
    assert isinstance(schema.config, NormalizerSchema)
    assert schema.config.default == "std"
    assert schema.config.remap == {"x": "z", "y": "x"}


def test_preprocessor_with_imputer_dict():
    raw_config = {"default": "none", "maximum": ["x"], "none": ["z"], "minimum": ["q"]}
    schema = PreprocessorSchema(_target_=PreprocessorTarget.imputer, config=raw_config)
    assert schema.target_ == PreprocessorTarget.imputer
    assert schema.config["default"] == "none"


def test_preprocessor_with_imputer_instance():
    instance = ImputerSchema(default="none", maximum=["x"], minimum=["q"], none=["z"])
    schema = PreprocessorSchema(_target_=PreprocessorTarget.imputer, config=instance)
    assert isinstance(schema.config, ImputerSchema)
    assert schema.config.maximum == ["x"]


def test_preprocessor_with_constant_imputer_dict():
    raw_config = {"default": 1.0, 1.0: ["x"], 5.0: ["y"], "none": ["z"]}
    schema = PreprocessorSchema(_target_=PreprocessorTarget.const_imputer, config=raw_config)
    assert schema.target_ == PreprocessorTarget.const_imputer
    assert schema.config["default"] == 1.0
    assert schema.config[1.0] == ["x"]


def test_preprocessor_with_postprocessor_dict():
    raw_config = {"default": "hardtanh_0_1", "hardtanh_0_1": ["x"], "none": ["y"]}
    schema = PreprocessorSchema(_target_=PreprocessorTarget.postprocessor, config=raw_config)
    assert schema.config["default"] == "hardtanh_0_1"


def test_preprocessor_with_postprocessor_instance():
    instance = PostprocessorSchema(default="relu", relu=["x"], none=["z"])
    schema = PreprocessorSchema(_target_=PreprocessorTarget.postprocessor, config=instance)
    assert isinstance(schema.config, PostprocessorSchema)
    assert schema.config.relu == ["x"]


def test_preprocessor_with_conditional_zero_postprocessor_dict():
    raw_config = {"default": 0.0, "remap": "ref_var", 0: ["x"], 1: ["y"]}
    schema = PreprocessorSchema(_target_=PreprocessorTarget.conditional_zero_postprocessor, config=raw_config)
    assert schema.config["remap"] == "ref_var"


def test_preprocessor_with_normalized_relu_postprocessor_dict():
    raw_config = {"normalizer": "mean-std", 1.0: ["x"], 0: ["y"]}
    schema = PreprocessorSchema(_target_=PreprocessorTarget.normalized_relu_postprocessor, config=raw_config)
    print(schema)
    assert schema.config["normalizer"] == "mean-std"


def test_preprocessor_with_remapper_instance():
    instance = RemapperSchema(default="log1p", none=["d", "q"])
    schema = PreprocessorSchema(_target_=PreprocessorTarget.remapper, config=instance)
    assert isinstance(schema.config, RemapperSchema)
    assert "d" in schema.config.none


VALID_DEFAULTS = [
    *((PreprocessorTarget.normalizer, {}, method) for method in NORMALIZATION_STATISTICS),
    *((PreprocessorTarget.imputer, {}, method) for method in ("none", "mean", "stdev", "minimum", "maximum")),
    *((PreprocessorTarget.postprocessor, {}, method) for method in ("none", "relu", "hardtanh", "hardtanh_0_1")),
    *((PreprocessorTarget.conditional_nan_postprocessor, {"remap": "x"}, method) for method in ("none", "nan")),
]

INVALID_DEFAULTS = [
    (PreprocessorTarget.normalizer, {}, "meanstd"),
    (PreprocessorTarget.imputer, {}, "median"),
    (PreprocessorTarget.postprocessor, {}, "sigmoid"),
    (PreprocessorTarget.conditional_nan_postprocessor, {"remap": "x"}, "zero"),
]


@pytest.mark.parametrize(("target", "config", "default"), VALID_DEFAULTS)
def test_preprocessor_accepts_default_method(target: PreprocessorTarget, config: dict, default: str) -> None:
    PreprocessorSchema(_target_=target, config={**config, "default": default})


@pytest.mark.parametrize(("target", "config", "default"), INVALID_DEFAULTS)
def test_preprocessor_rejects_unknown_default_method(target: PreprocessorTarget, config: dict, default: str) -> None:
    with pytest.raises(ValidationError, match="default"):
        PreprocessorSchema(_target_=target, config={**config, "default": default})


VALID_REMAPPER_CONFIGS = {
    "one method, default none": {"default": "none", "log1p": ["x"]},
    "default omitted": {"log1p": ["x"]},
    "default method, exceptions under none": {"default": "log1p", "none": ["y", "z"]},
    "several methods with kwargs": {
        "power": ["x"],
        "atanh": ["y"],
        "method_kwargs": {"power": {"lambd": 0.1}, "atanh": {"rho": 3.0}},
    },
}

INVALID_REMAPPER_CONFIGS = {
    "unknown method": ({"lop1p": ["x"]}, "Unknown remapper method"),
    "unknown default": ({"default": "log"}, "Unknown remapper method"),
    "kwargs for unknown method": ({"method_kwargs": {"powr": {"lambd": 0.1}}}, "Unknown remapper method"),
    "unknown kwarg": ({"power": ["x"], "method_kwargs": {"power": {"lamda": 0.1}}}, "Unknown argument"),
    "variables not a list": ({"log1p": "x"}, "must map to a list of variable names"),
    "variables not names": ({"log1p": [1, 2]}, "must map to a list of variable names"),
    "variable under two methods": ({"log1p": ["tp"], "sqrt": ["tp"]}, "listed under several remapper methods"),
    "variable under a method and none": ({"log1p": ["tp"], "none": ["tp"]}, "listed under several remapper methods"),
}


@pytest.mark.parametrize("config", VALID_REMAPPER_CONFIGS.values(), ids=VALID_REMAPPER_CONFIGS.keys())
def test_remapper_schema_accepts_valid_config(config: dict) -> None:
    RemapperSchema.model_validate(config)


@pytest.mark.parametrize(("config", "error"), INVALID_REMAPPER_CONFIGS.values(), ids=INVALID_REMAPPER_CONFIGS.keys())
def test_remapper_schema_rejects_invalid_config(config: dict, error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        RemapperSchema.model_validate(config)


def test_remapper_schema_accepts_omegaconf_lists() -> None:
    # Configs loaded by Hydra hold ListConfig, not list.
    config = OmegaConf.create({"default": "none", "log1p": ["x"]})
    schema = PreprocessorSchema(_target_=PreprocessorTarget.remapper, config=config)
    assert list(schema.config["log1p"]) == ["x"]
