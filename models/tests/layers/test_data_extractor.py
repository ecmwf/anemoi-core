# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from anemoi.models.layers.data_extractor import GainDataExtractor, LinearDataExtractor, build_data_extractor
from anemoi.models.layers.mapper import PointWiseBackwardMapper
from anemoi.models.schemas.decoder import (
    GainDataExtractorSchema,
    LinearDataExtractorSchema,
    PointWiseBackwardMapperSchema,
)

IN_CHANNELS = 16
OUT_CHANNELS = 5
GAIN_TARGET = "anemoi.models.layers.data_extractor.GainDataExtractor"


def _sequential() -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(IN_CHANNELS), nn.Linear(IN_CHANNELS, OUT_CHANNELS))


def test_linear_data_extractor_loads_a_sequential_state_dict() -> None:
    sequential = _sequential()
    extractor = LinearDataExtractor(in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS)
    extractor.load_state_dict(sequential.state_dict())

    x = torch.randn(7, IN_CHANNELS)
    assert torch.equal(extractor(x), sequential(x))


def test_build_data_extractor_defaults_to_linear() -> None:
    extractor = build_data_extractor(None, in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS)
    assert type(extractor) is LinearDataExtractor


@pytest.mark.parametrize("target", ["LinearDataExtractor", "GainDataExtractor"])
def test_zero_init_outputs_zeros(target: str) -> None:
    config = {"_target_": f"anemoi.models.layers.data_extractor.{target}"}
    extractor = build_data_extractor(config, in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS, zero_init=True)
    assert torch.equal(extractor(torch.randn(3, IN_CHANNELS)), torch.zeros(3, OUT_CHANNELS))


def test_gain_data_extractor_starts_as_linear_and_learns_the_gain() -> None:
    linear = LinearDataExtractor(in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS)
    gained = build_data_extractor(
        {"_target_": GAIN_TARGET, "max_log_gain": 1.0}, in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS
    )
    missing, unexpected = gained.load_state_dict(linear.state_dict(), strict=False)
    assert missing == ["gain.weight"] and unexpected == []

    x = torch.randn(7, IN_CHANNELS)
    assert torch.equal(gained(x), linear(x))
    gained(x).pow(2).sum().backward()
    assert gained.gain.weight.grad.abs().sum() > 0

    # Even with large weights, each gain stays within the configured bounds.
    with torch.no_grad():
        gained.gain.weight.normal_(std=100.0)
    ratio = gained(x) / linear(x)
    assert torch.all(ratio <= math.exp(1.0) * (1 + 1e-5)) and torch.all(ratio >= math.exp(-1.0) * (1 - 1e-5))
    assert not torch.allclose(ratio, torch.ones_like(ratio))


def test_gain_data_extractor_acts_on_each_node_alone() -> None:
    extractor = GainDataExtractor(in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS)
    with torch.no_grad():
        extractor.gain.weight.normal_()
    x = torch.randn(10, IN_CHANNELS)

    # Each node gives the same output when processed in a smaller chunk.
    assert torch.allclose(extractor(x), torch.cat([extractor(x[:3]), extractor(x[3:])]))


def test_point_wise_decoder_builds_the_configured_data_extractor() -> None:
    mapper = PointWiseBackwardMapper(
        in_channels_src=IN_CHANNELS,
        in_channels_dst=IN_CHANNELS,
        num_channels=IN_CHANNELS,
        out_channels_dst=OUT_CHANNELS,
        data_extractor={"_target_": GAIN_TARGET},
    )
    assert type(mapper.node_data_extractor) is GainDataExtractor
    assert sorted(mapper.state_dict()) == [
        "node_data_extractor.0.bias",
        "node_data_extractor.0.weight",
        "node_data_extractor.1.bias",
        "node_data_extractor.1.weight",
        "node_data_extractor.gain.weight",
    ]


def test_decoder_schema_defaults_to_linear_data_extractor() -> None:
    schema = PointWiseBackwardMapperSchema(
        _target_="anemoi.models.layers.mapper.PointWiseBackwardMapper", num_channels=IN_CHANNELS, cpu_offload=False
    )
    assert isinstance(schema.data_extractor, LinearDataExtractorSchema)


def test_decoder_schema_reads_gain_data_extractor() -> None:
    schema = PointWiseBackwardMapperSchema(
        _target_="anemoi.models.layers.mapper.PointWiseBackwardMapper",
        num_channels=IN_CHANNELS,
        cpu_offload=False,
        data_extractor={"_target_": GAIN_TARGET, "max_log_gain": 1.5},
    )
    assert isinstance(schema.data_extractor, GainDataExtractorSchema)
    assert schema.data_extractor.max_log_gain == 1.5

    with pytest.raises(ValidationError, match="max_log_gain"):
        GainDataExtractorSchema(_target_=GAIN_TARGET, max_log_gain=0.0)
