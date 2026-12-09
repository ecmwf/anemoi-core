# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from pytest_mock import MockFixture

from anemoi.training.data.multidataset import MultiDataset
from anemoi.training.data.readers import GriddedDataReader
from anemoi.training.data.relative_time_indices import compute_relative_date_indices, log_window_overlaps
from anemoi.training.data.usable_indices import ReaderAnchors
from anemoi.training.tasks import OffsetForecaster


def test_multidataset_normalizes_relative_time_indices_to_slices(mocker: MockFixture) -> None:
    """Contiguous relative time indices are collapsed to slices; sparse ones are kept as lists."""
    reader = mocker.MagicMock()
    positions = np.arange(17, dtype=np.int64)
    reader.valid_anchors.return_value = ReaderAnchors(
        positions.astype("datetime64[s]"),
        np.zeros_like(positions),
        positions,
    )
    reader.sampling = None

    ds = MultiDataset(
        data_readers={"a": reader, "b": reader},
        relative_date_indices={"a": [0, 1, 2], "b": [0, 2, 3]},
    )

    assert ds.relative_date_indices["a"] == slice(0, 3, 1)
    assert ds.relative_date_indices["b"] == [0, 2, 3]


def test_gridded_reader_passes_time_indices_through_to_dataset() -> None:
    """GriddedDataReader.get_data forwards time positions to the dataset's time axis unchanged."""

    class FakeDataset:
        def __init__(self) -> None:
            self.last_index = None

        def __getitem__(self, item: object) -> np.ndarray:
            self.last_index = item
            return np.zeros((3, 2, 4, 5), dtype=np.float32)

    reader = GriddedDataReader.__new__(GriddedDataReader)
    reader.data = FakeDataset()
    reader.grid_shard_slice = None

    full = (slice(None), slice(None), slice(None))

    reader.get_data(0, [4, 5, 7])
    assert reader.data.last_index == ([4, 5, 7], *full)

    reader.get_data(0, slice(4, 7, 1))
    assert reader.data.last_index == (slice(4, 7, 1), *full)

    reader.grid_shard_slice = slice(0, 2)
    x = reader.get_data(0, slice(4, 7, 1))
    assert reader.data.last_index == (slice(4, 7, 1), slice(None), slice(None), slice(0, 2))
    # (dates, variables, ensemble, grid) -> (dates, ensemble, grid, variables)
    assert tuple(x.shape) == (3, 4, 5, 2)


_H = datetime.timedelta(hours=1)


def _wn3_task() -> OffsetForecaster:
    return OffsetForecaster(
        input_offsets={"datasets": {"era6h": ["-6H", "0H"], "sl1h": ["-5H", "-4H", "-3H", "-2H", "-1H", "0H"]}},
        output_offsets={"datasets": {"era6h": ["6H"], "sl1h": ["1H", "2H", "3H", "4H", "5H", "6H"]}},
        rollout={"start": 2, "maximum": 2},
    )


def test_relative_date_indices_follow_each_dataset_offsets_and_frequency() -> None:
    """A 6-hourly and an hourly reader each get indices from their own offsets in their own steps."""
    readers = {"era6h": SimpleNamespace(frequency=6 * _H), "sl1h": SimpleNamespace(frequency=_H)}

    indices = compute_relative_date_indices(_wn3_task(), readers, mode="training")

    assert indices == {"era6h": [-1, 0, 1, 2], "sl1h": list(range(-5, 13))}


def test_relative_date_indices_name_the_dataset_whose_frequency_does_not_fit() -> None:
    """Offsets must be multiples of their own dataset's frequency; the error names that dataset."""
    readers = {"era6h": SimpleNamespace(frequency=6 * _H), "sl1h": SimpleNamespace(frequency=6 * _H)}

    with pytest.raises(ValueError, match="`sl1h`"):
        compute_relative_date_indices(_wn3_task(), readers, mode="training")


def _tabular_reader(before: datetime.timedelta, after: datetime.timedelta) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(window=SimpleNamespace(before=before, after=after)))


def test_log_window_overlaps_reports_overlapping_tabular_windows(caplog: pytest.LogCaptureFixture) -> None:
    """Input windows that overlap output windows are allowed and logged, with the overlap."""
    task = OffsetForecaster(input_offsets=["0H"], output_offsets=["6H"])
    readers = {
        "obs": _tabular_reader(-6 * _H, 3 * _H),  # (-6h, 3h] and (0h, 9h] overlap by 3h
        "tiled": _tabular_reader(-6 * _H, 0 * _H),  # (-6h, 0h] and (0h, 6h] do not overlap
        "era": SimpleNamespace(frequency=6 * _H),  # gridded: no window
    }

    with caplog.at_level(logging.INFO, logger="anemoi.training.data.relative_time_indices"):
        log_window_overlaps(task, readers)

    messages = [
        record.getMessage() for record in caplog.records if record.name == "anemoi.training.data.relative_time_indices"
    ]
    assert len(messages) == 1
    assert "Dataset 'obs'" in messages[0]
    assert "input 0h and output 6h by 3h" in messages[0]


def test_relative_date_indices_read_the_next_inputs_of_an_input_only_dataset() -> None:
    """An ocean model forced by the atmosphere: the forcing's next inputs are read for all but the last step."""
    task = OffsetForecaster(
        input_offsets={"datasets": {"atmo": ["0H", "6H", "12H"], "ocean": ["-12H", "0H"]}},
        output_offsets={"datasets": {"ocean": ["12H"]}},
        rollout={"start": 3, "maximum": 3},
    )
    readers = {"atmo": SimpleNamespace(frequency=6 * _H), "ocean": SimpleNamespace(frequency=12 * _H)}

    indices = compute_relative_date_indices(task, readers, mode="training")

    assert indices == {"atmo": [0, 1, 2, 3, 4, 5, 6], "ocean": [-1, 0, 1, 2, 3]}


@pytest.mark.parametrize(("rollout", "fits"), [(1, True), (2, False)])
def test_relative_date_indices_need_the_shift_to_fit_an_input_only_dataset(rollout: int, fits: bool) -> None:
    """A 12-hourly forcing cannot advance by a 6 h shift; with rollout 1 it never advances."""
    task = OffsetForecaster(
        input_offsets={"datasets": {"era": ["-6H", "0H"], "obs": ["0H"]}},
        output_offsets={"datasets": {"era": ["6H"]}},
        rollout={"start": rollout, "maximum": rollout},
    )
    readers = {"era": SimpleNamespace(frequency=6 * _H), "obs": SimpleNamespace(frequency=12 * _H)}

    if fits:
        assert compute_relative_date_indices(task, readers, mode="training")["obs"] == [0]
    else:
        with pytest.raises(ValueError, match="`obs`"):
            compute_relative_date_indices(task, readers, mode="training")
