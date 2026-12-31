# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import pytest

from anemoi.models.layers.utils import inference_num_chunks_from_env


def test_default_when_unset(monkeypatch):
    monkeypatch.delenv("ANEMOI_TEST_CHUNKS", raising=False)
    assert inference_num_chunks_from_env("ANEMOI_TEST_CHUNKS", 3) == 3


@pytest.mark.parametrize("raw, expected", [("1", 1), ("16", 16), (" 4 ", 4)])
def test_valid_values(monkeypatch, raw, expected):
    monkeypatch.setenv("ANEMOI_TEST_CHUNKS", raw)
    assert inference_num_chunks_from_env("ANEMOI_TEST_CHUNKS") == expected


@pytest.mark.parametrize("raw", ["0", "-2", "two", "1.5", ""])
def test_invalid_values_are_rejected_with_the_variable_name(monkeypatch, raw):
    monkeypatch.setenv("ANEMOI_TEST_CHUNKS", raw)
    with pytest.raises(ValueError, match="ANEMOI_TEST_CHUNKS"):
        inference_num_chunks_from_env("ANEMOI_TEST_CHUNKS")
