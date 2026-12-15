# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The shipped ``temporal.yaml`` preset and its place in the checkpoint pipeline."""

import re
from importlib.resources import files
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from anemoi.training.checkpoint.builder import build_checkpoint_pipeline
from anemoi.training.checkpoint.loading.strategies import TransferLearningLoader
from anemoi.training.checkpoint.modifiers import FreezingModifierStage, TemporalModifier
from anemoi.training.checkpoint.pipeline import CheckpointPipeline
from anemoi.training.schemas.training import CheckpointPipelineSchema

_TRANSFER = "anemoi.training.checkpoint.loading.strategies.TransferLearningLoader"
_FREEZING = "anemoi.training.checkpoint.modifiers.freezing.FreezingModifierStage"


def _preset() -> list:
    path = files("anemoi.training") / "config" / "training" / "checkpoint" / "modifiers" / "temporal.yaml"
    return OmegaConf.create(path.read_text())


def test_preset_has_the_documented_keys_and_needs_no_options() -> None:
    (stage_cfg,) = _preset()
    assert set(stage_cfg) == {"_target_", "init", "old_input_offsets", "old_output_offsets", "datasets", "strict"}

    (stage,) = CheckpointPipeline(stages=[stage_cfg]).stages
    assert isinstance(stage, TemporalModifier)
    assert stage.old_input_offsets is None
    assert stage.old_output_offsets is None
    assert stage.init == "zero"
    assert stage.datasets is None
    assert stage.strict is True


def test_preset_instantiates_with_offsets_of_the_checkpoint() -> None:
    (stage_cfg,) = _preset()
    stage_cfg.old_input_offsets = ["-6H", "0H"]
    stage_cfg.old_output_offsets = ["6H"]
    stage_cfg.init = "nearest"

    (stage,) = CheckpointPipeline(stages=[stage_cfg]).stages

    assert stage.old_input_offsets == ["-6H", "0H"]
    assert stage.old_output_offsets == ["6H"]
    assert stage.init == "nearest"


def test_preset_validates_with_the_pipeline_schema() -> None:
    (stage_cfg,) = _preset()
    schema = CheckpointPipelineSchema(modifiers=[OmegaConf.to_container(stage_cfg)])
    assert len(schema.modifiers) == 1


@pytest.mark.parametrize("order", ["temporal_first", "freezing_first"])
def test_builder_places_the_temporal_modifier_after_the_loader_next_to_freezing(order: str) -> None:
    (temporal,) = _preset()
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


_DOCS = Path(__file__).parents[4] / "docs" / "checkpoint_temporal_transfer.rst"


def _documented_examples() -> list[dict]:
    """The yaml code blocks of the docs page that configure a ``TemporalModifier``."""
    blocks = re.findall(r"^\.\. code:: yaml\n\n((?:(?:   .*)?\n)+)", _DOCS.read_text(), flags=re.MULTILINE)
    texts = ["\n".join(line[3:] for line in block.splitlines()) for block in blocks]
    return [yaml.safe_load(text) for text in texts if "TemporalModifier" in text]


@pytest.mark.skipif(not _DOCS.exists(), reason="the docs are not part of the installed package")
def test_the_examples_of_the_docs_are_valid_configs() -> None:
    examples = _documented_examples()
    assert len(examples) >= 5

    for example in examples:
        checkpoint = example["training"]["checkpoint"]
        CheckpointPipelineSchema(**checkpoint)
        stages = build_checkpoint_pipeline(OmegaConf.create(example)).stages
        assert any(isinstance(stage, TemporalModifier) for stage in stages)
