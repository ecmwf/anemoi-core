# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from pydantic import ValidationError

from anemoi.models.schemas.decoder import BackwardMapperWithProcessorsSchema
from anemoi.models.schemas.models import DecodersSchema

MAPPER = {
    "_target_": "anemoi.models.layers.mapper.PointWiseBackwardMapper",
    "num_channels": 64,
    "initialise_data_extractor_zero": False,
    "cpu_offload": False,
    "gradient_checkpointing": True,
    "layer_kernels": {},
}
MAPPER_WITH_PROCESSORS_TARGET = "anemoi.models.layers.mapper.BackwardMapperWithProcessors"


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


def test_processors_default_to_none() -> None:
    schema = BackwardMapperWithProcessorsSchema(_target_=MAPPER_WITH_PROCESSORS_TARGET, mapper=MAPPER)

    assert schema.hidden_processor is None
    assert schema.output_processor is None


def test_decoder_accepts_a_mapper_with_processors() -> None:
    schema = DecodersSchema(
        target_datasets=["data"],
        mapper={
            "_target_": MAPPER_WITH_PROCESSORS_TARGET,
            "hidden_processor": _pointwise_processor(64),
            "mapper": MAPPER,
            "output_processor": _pointwise_processor(16),
        },
    )

    assert isinstance(schema.mapper, BackwardMapperWithProcessorsSchema)
    assert schema.mapper.hidden_processor.num_channels == 64
    assert schema.mapper.output_processor.num_channels == 16


def test_output_processor_rejects_the_noop_processor() -> None:
    with pytest.raises(ValidationError):
        BackwardMapperWithProcessorsSchema(
            _target_=MAPPER_WITH_PROCESSORS_TARGET,
            mapper=MAPPER,
            output_processor={"_target_": "anemoi.models.layers.processor.NoOpProcessor"},
        )
