# (C) Copyright 2026 Anemoi contributors.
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

from anemoi.models.schemas.decoder import MapperStageSchema
from anemoi.models.schemas.decoder import ProcessorStageSchema
from anemoi.models.schemas.decoder import StagedBackwardMapperSchema
from anemoi.models.schemas.models import DecodersSchema

MAPPER = {
    "_target_": "anemoi.models.layers.mapper.PointWiseBackwardMapper",
    "num_channels": 64,
    "initialise_data_extractor_zero": False,
    "cpu_offload": False,
    "gradient_checkpointing": True,
    "layer_kernels": {},
}
STAGED_TARGET = "anemoi.models.layers.mapper.StagedBackwardMapper"


def _pointwise_processor(num_channels: int) -> dict:
    return {
        "_target_": "anemoi.models.layers.processor.PointWiseMLPProcessor",
        "num_channels": num_channels,
        "num_layers": 2,
        "num_chunks": 1,
        "mlp_hidden_ratio": 4,
        "cpu_offload": False,
        "gradient_checkpointing": True,
        "layer_kernels": {},
    }


def test_decoder_accepts_staged_mapper() -> None:
    schema = DecodersSchema(
        target_datasets=["data"],
        mapper={
            "_target_": STAGED_TARGET,
            "stages": [
                {"processor": _pointwise_processor(64)},
                {"mapper": MAPPER, "nodes": "mesh"},
                {"processor": _pointwise_processor(16)},
                {"mapper": MAPPER, "nodes": "target"},
            ],
        },
    )

    assert isinstance(schema.mapper, StagedBackwardMapperSchema)
    kinds = [type(stage) for stage in schema.mapper.stages]
    assert kinds == [ProcessorStageSchema, MapperStageSchema, ProcessorStageSchema, MapperStageSchema]
    assert [getattr(stage, "nodes", None) for stage in schema.mapper.stages] == [None, "mesh", None, "target"]


@pytest.mark.parametrize(
    "stages",
    [
        pytest.param([], id="no_stages"),
        pytest.param([{"processor": _pointwise_processor(64)}], id="never_reaches_target"),
        pytest.param([{"mapper": MAPPER, "nodes": "target"}, {"mapper": MAPPER, "nodes": "mesh"}], id="leaves_target"),
        pytest.param([{"mapper": MAPPER}], id="mapper_without_nodes"),
        pytest.param([{"processor": _pointwise_processor(64), "nodes": "target"}], id="processor_with_nodes"),
        pytest.param(
            [
                {"mapper": MAPPER, "nodes": "target"},
                {"processor": {"_target_": "anemoi.models.layers.processor.NoOpProcessor"}},
            ],
            id="noop_processor",
        ),
    ],
)
def test_staged_mapper_rejects_bad_stages(stages: list) -> None:
    with pytest.raises(ValidationError):
        StagedBackwardMapperSchema(_target_=STAGED_TARGET, stages=stages)


def test_consecutive_processors_must_keep_the_width() -> None:
    with pytest.raises(ValidationError, match="a processor keeps the width it is given"):
        StagedBackwardMapperSchema(
            _target_=STAGED_TARGET,
            stages=[
                {"processor": _pointwise_processor(64)},
                {"processor": _pointwise_processor(32)},
                {"mapper": MAPPER, "nodes": "target"},
            ],
        )


def test_zero_initialisation_only_on_the_last_mapper() -> None:
    with pytest.raises(ValidationError, match="only the last mapper may set"):
        StagedBackwardMapperSchema(
            _target_=STAGED_TARGET,
            stages=[
                {"mapper": {**MAPPER, "initialise_data_extractor_zero": True}, "nodes": "mesh"},
                {"mapper": MAPPER, "nodes": "target"},
            ],
        )


def test_bad_stage_reports_errors_of_its_own_kind() -> None:
    with pytest.raises(ValidationError) as raised:
        StagedBackwardMapperSchema(
            _target_=STAGED_TARGET, stages=[{"mapper": {**MAPPER, "num_channels": -1}, "nodes": "target"}]
        )
    locations = {error["loc"][2] for error in raised.value.errors() if len(error["loc"]) > 2}
    assert locations == {"mapper"}


def test_decoder_refuses_its_own_dataset_as_a_node_set() -> None:
    with pytest.raises(ValidationError, match="use nodes: target"):
        DecodersSchema(
            target_datasets=["data"],
            mapper={
                "_target_": STAGED_TARGET,
                "stages": [{"mapper": MAPPER, "nodes": "data"}, {"mapper": MAPPER, "nodes": "target"}],
            },
        )


def test_stages_from_a_hydra_config_are_read() -> None:
    # Training passes the decoder settings as an OmegaConf DictConfig, not plain dicts.
    stages = OmegaConf.create([{"processor": _pointwise_processor(64)}, {"mapper": MAPPER, "nodes": "target"}])
    schema = StagedBackwardMapperSchema(_target_=STAGED_TARGET, stages=stages)

    assert [type(stage) for stage in schema.stages] == [ProcessorStageSchema, MapperStageSchema]
