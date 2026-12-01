# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from pydantic import TypeAdapter

from anemoi.models.schemas.aggregator import AggregatorSchema
from anemoi.models.schemas.aggregator import ConcatAggregatorSchema
from anemoi.models.schemas.aggregator import GatedFusionAggregatorSchema
from anemoi.models.schemas.aggregator import MeanAggregatorSchema
from anemoi.models.schemas.aggregator import PointwiseCrossAttentionAggregatorSchema
from anemoi.models.schemas.aggregator import SumAggregatorSchema


@pytest.mark.parametrize(
    ("config", "schema_type"),
    [
        ({"_target_": "anemoi.models.layers.aggregator.SumAggregator"}, SumAggregatorSchema),
        ({"_target_": "anemoi.models.layers.aggregator.MeanAggregator"}, MeanAggregatorSchema),
        ({"_target_": "anemoi.models.layers.aggregator.ConcatAggregator"}, ConcatAggregatorSchema),
        (
            {
                "_target_": "anemoi.models.layers.aggregator.PointwiseCrossAttentionAggregator",
                "num_channels": 64,
                "num_heads": 4,
            },
            PointwiseCrossAttentionAggregatorSchema,
        ),
        ({"_target_": "anemoi.models.layers.aggregator.GatedFusionAggregator"}, GatedFusionAggregatorSchema),
        (
            {
                "_target_": "anemoi.models.layers.aggregator.GatedFusionAggregator",
                "principal_source": "era5",
                "value_init_scale": 0.0,
                "mask_uncovered": True,
            },
            GatedFusionAggregatorSchema,
        ),
        (
            {"_target_": "anemoi.models.layers.aggregator.GatedFusionAggregator", "value_init_scale": 1e-3},
            GatedFusionAggregatorSchema,
        ),
    ],
)
def test_aggregator_schema(config: dict, schema_type: type) -> None:
    parsed = TypeAdapter(AggregatorSchema).validate_python(config)

    assert isinstance(parsed, schema_type)
