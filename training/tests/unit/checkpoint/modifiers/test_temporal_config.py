# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The shipped ``temporal.yaml`` preset and its place in the checkpoint pipeline."""

from importlib.resources import files

import pytest
from omegaconf import OmegaConf

from anemoi.training.checkpoint.builder import build_checkpoint_pipeline
from anemoi.training.checkpoint.loading.strategies import TransferLearningLoader
from anemoi.training.checkpoint.modifiers import FreezingModifierStage, TemporalModifier
from anemoi.training.checkpoint.pipeline import CheckpointPipeline

_TRANSFER = "anemoi.training.checkpoint.loading.strategies.TransferLearningLoader"
_FREEZING = "anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage"


def _preset() -> list:
    path = files("anemoi.training") / "config" / "training" / "checkpoint" / "modifiers" / "temporal.yaml"
    return OmegaConf.create(path.read_text())


def test_preset_has_the_documented_keys_and_is_inert_until_given_tokens() -> None:
    (stage_cfg,) = _preset()
    assert set(stage_cfg) == {"_target_", "input_times", "output_times", "init", "datasets", "strict"}

    (stage,) = CheckpointPipeline(stages=[stage_cfg]).stages
    assert stage.input_times is None
    assert stage.output_times is None


def test_preset_instantiates_with_tokens() -> None:
    (stage_cfg,) = _preset()
    stage_cfg.input_times = ["a", "k", "k"]
    stage_cfg.output_times = ["keep", "add"]

    (stage,) = CheckpointPipeline(stages=[stage_cfg]).stages

    assert isinstance(stage, TemporalModifier)
    assert stage.input_times == ["a", "k", "k"]
    assert stage.output_times == ["keep", "add"]
    assert stage.init == "zero"
    assert stage.datasets is None
    assert stage.strict is True


@pytest.mark.parametrize("order", ["temporal_first", "freezing_first"])
def test_builder_places_the_temporal_modifier_after_the_loader_next_to_freezing(order: str) -> None:
    (temporal,) = _preset()
    temporal.input_times = ["a", "k", "k"]
    freezing = OmegaConf.create({"_target_": _FREEZING, "submodules_to_freeze": ["model.model.processor"]})
    modifiers = [temporal, freezing] if order == "temporal_first" else [freezing, temporal]
    cfg = OmegaConf.create(
        {"training": {"checkpoint": {"loading": {"_target_": _TRANSFER}, "modifiers": modifiers}}},
    )

    stages = build_checkpoint_pipeline(cfg).stages

    expected = [TemporalModifier, FreezingModifierStage]
    assert [type(s) for s in stages] == [
        TransferLearningLoader,
        *(expected if order == "temporal_first" else expected[::-1]),
    ]
