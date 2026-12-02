# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

"""Tests of the data frequency, read by the data adapter and by the task adapter.

Both read the same values with the same precedence: ``config.task.output_timestep``,
then ``dataset.frequency`` (nested under the dataset name, or flat), then
``config.data.frequency``; a ``null`` value is skipped.
"""

from typing import Any

import pytest

from anemoi.metadata.base import CheckpointAdapter


def make_raw(
    *,
    output_timestep: Any = None,
    dataset: Any = None,
    data: Any = None,
    nested: bool = True,
) -> dict[str, Any]:
    """Return metadata with one dataset ``"data"`` and the given frequency values."""
    config: dict[str, Any] = {"task": {"output_timestep": output_timestep}, "data": {"frequency": data}}
    section = {"data": {"frequency": dataset}} if nested else {"frequency": dataset}
    return {
        "version": "2.0",
        "metadata_inference": {"dataset_names": ["data"], "data": {}},
        "config": config,
        "dataset": section,
    }


def frequencies(raw: dict[str, Any]) -> tuple[Any, Any]:
    """Return the data frequency as the data adapter and as the task adapter read it."""
    checkpoint = CheckpointAdapter(raw)
    return checkpoint.data("data").data_frequency(), checkpoint.task._data_frequency("data")


class TestDatasetSection:
    @pytest.mark.parametrize("nested", [True, False])
    def test_dataset_frequency_nested_or_flat(self, nested: bool) -> None:
        assert frequencies(make_raw(dataset="6h", nested=nested)) == ("6h", "6h")

    def test_dataset_without_the_name_is_read_flat(self) -> None:
        raw = make_raw()
        raw["dataset"] = {"other": {"frequency": "1h"}, "frequency": "2h"}
        assert frequencies(raw) == ("2h", "2h")

    def test_nested_block_hides_the_flat_frequency(self) -> None:
        raw = make_raw(data="12h")
        raw["dataset"] = {"data": {}, "frequency": "2h"}
        assert frequencies(raw) == ("12h", "12h")

    def test_dataset_not_a_dict_gives_the_config_value(self) -> None:
        raw = make_raw(data="12h")
        raw["dataset"] = "not-a-dict"
        assert frequencies(raw) == ("12h", "12h")

    def test_dataset_absent(self) -> None:
        raw = make_raw(data="12h")
        del raw["dataset"]
        assert frequencies(raw) == ("12h", "12h")


class TestPrecedence:
    def test_output_timestep_wins(self) -> None:
        assert frequencies(make_raw(output_timestep="3h", dataset="6h", data="12h")) == ("3h", "3h")

    def test_dataset_beats_config_data(self) -> None:
        assert frequencies(make_raw(dataset="6h", data="12h")) == ("6h", "6h")

    def test_config_data_is_last(self) -> None:
        assert frequencies(make_raw(data="12h")) == ("12h", "12h")

    def test_nothing_recorded(self) -> None:
        assert frequencies(make_raw()) == (None, None)


class TestNull:
    def test_null_output_timestep_falls_through(self) -> None:
        assert frequencies(make_raw(output_timestep=None, dataset="6h", data="12h")) == ("6h", "6h")

    def test_null_dataset_falls_through(self) -> None:
        assert frequencies(make_raw(dataset=None, data="12h")) == ("12h", "12h")

    def test_null_config_data_is_none(self) -> None:
        assert frequencies(make_raw(data=None)) == (None, None)

    @pytest.mark.parametrize("group", ["task", "data"])
    def test_null_config_group_is_skipped(self, group: str) -> None:
        raw = make_raw(output_timestep="3h", dataset="6h", data="12h")
        raw["config"][group] = None
        expected = "6h" if group == "task" else "3h"
        assert frequencies(raw) == (expected, expected)

    def test_missing_config(self) -> None:
        raw = make_raw(dataset="6h")
        del raw["config"]
        assert frequencies(raw) == ("6h", "6h")


class TestNonString:
    """A stored value that is not a string is not a frequency: it reads as ``None``.

    It does not fall through to the next level: the first value that is not
    ``null`` decides.  (Before the two readers shared one function the data
    adapter returned such a value as stored, for example ``6``; the task adapter
    already read it as ``None``.)
    """

    @pytest.mark.parametrize("value", [6, 6.5, True, ["6h"], {"hours": 6}])
    @pytest.mark.parametrize("level", ["output_timestep", "dataset", "data"])
    def test_non_string_reads_as_none(self, level: str, value: Any) -> None:
        values: dict[str, Any] = {"output_timestep": "3h", "dataset": "6h", "data": "12h"}
        values[level] = value
        # The levels before the odd value are skipped by setting them to null.
        order = ["output_timestep", "dataset", "data"]
        for earlier in order[: order.index(level)]:
            values[earlier] = None
        assert frequencies(make_raw(**values)) == (None, None)
