# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from pydantic import ValidationError

from anemoi.models.schemas.decoder import GNNDecoderSchema
from anemoi.models.schemas.decoder import GraphTransformerDecoderSchema
from anemoi.models.schemas.decoder import PointWiseBackwardMapperSchema
from anemoi.models.schemas.decoder import TransformerDecoderSchema


@pytest.mark.parametrize(
    "schema",
    [GNNDecoderSchema, GraphTransformerDecoderSchema, TransformerDecoderSchema, PointWiseBackwardMapperSchema],
)
def test_decoder_schemas_default_data_extractor_precision_to_autocast(schema):
    assert schema.model_fields["data_extractor_precision"].default == "autocast"


def _pointwise_decoder(**overrides):
    config = {
        "_target_": "anemoi.models.layers.mapper.PointWiseBackwardMapper",
        "num_channels": 64,
        "cpu_offload": False,
        "gradient_checkpointing": True,
        "layer_kernels": {},
    }
    return PointWiseBackwardMapperSchema(**config, **overrides)


@pytest.mark.parametrize("precision", ["autocast", "float64", "float32", "bfloat16", "float16"])
def test_decoder_schema_accepts_data_extractor_precision(precision):
    assert _pointwise_decoder(data_extractor_precision=precision).data_extractor_precision == precision


def test_decoder_schema_rejects_unknown_data_extractor_precision():
    with pytest.raises(ValidationError):
        _pointwise_decoder(data_extractor_precision="int8")
