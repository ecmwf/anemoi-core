# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tendency statistics the reader gives for datasets joined from sources with and without them."""

import numpy as np
import pytest

from anemoi.datasets import open_dataset
from anemoi.training.data.readers.gridded import GriddedDataReader

GEOGRAPHY = {"bbox": [10, 0, 0, 10], "resolution": 5}
DATES = {"start": "2020-01-01T00:00:00", "end": "2020-01-02T00:00:00", "frequency": "6h"}


def _gridded(variables: dict[str, float], tendencies: bool = True, dates: dict = DATES) -> object:
    """Synthetic gridded dataset; each variable has stdev ``10 * s`` and tendency stdev ``s``.

    Without ``tendencies`` it stands for a dataset built without tendency statistics, such as
    static orography fields.
    """
    spec = [
        {
            "name": name,
            "statistics": {"mean": 100.0 * s, "stdev": 10.0 * s, "maximum": 1e3, "minimum": -1e3},
            "tendencies_statistics": {"mean": 0.1 * s, "stdev": s, "maximum": 1.0, "minimum": -1.0},
        }
        for name, s in variables.items()
    ]
    dataset = open_dataset(synthetic={"geography": GEOGRAPHY, "variables": spec, "dates": dates, "layout": "gridded"})
    if not tendencies:
        for key in [key for key in dataset.store._arrays if key.startswith("statistics_tendencies_")]:
            del dataset.store._arrays[key]
    return dataset


def _reader(dataset: object) -> GriddedDataReader:
    """A reader of `dataset` without a ``tendency_statistics_file``."""
    reader = GriddedDataReader.__new__(GriddedDataReader)
    reader.data = dataset
    reader.tendency_statistics_file = None
    return reader


def _tendency_stdev(dataset: object, timestep: str = "6h") -> np.ndarray | None:
    reader = _reader(dataset)
    statistics = reader.statistics_tendencies(timestep)
    return None if statistics is None else statistics["stdev"]


def test_dataset_with_tendency_statistics_is_returned_unchanged() -> None:
    dataset = open_dataset(join=[_gridded({"2t": 1.0}), _gridded({"sp": 2.0})])

    np.testing.assert_array_equal(_tendency_stdev(dataset), dataset.statistics_tendencies("6h")["stdev"])


def test_join_keeps_the_sources_that_have_tendency_statistics() -> None:
    dataset = open_dataset(join=[_gridded({"2t": 1.0, "sp": 2.0}), _gridded({"sdor": 3.0}, tendencies=False)])
    reader = _reader(dataset)

    statistics = reader.statistics_tendencies("6h")

    assert set(statistics) == {"mean", "stdev", "maximum", "minimum"}
    np.testing.assert_allclose(statistics["stdev"], [1.0, 2.0, np.nan])
    np.testing.assert_allclose(statistics["mean"], [0.1, 0.2, np.nan])


def test_lead_time_absent_from_every_source_gives_none() -> None:
    dataset = open_dataset(join=[_gridded({"2t": 1.0}), _gridded({"sdor": 3.0}, tendencies=False)])

    assert _tendency_stdev(dataset, "12h") is None


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param({"select": ["sp", "slor"]}, [2.0, np.nan], id="select"),
        pytest.param({"rename": {"2t": "t2m"}}, [1.0, 2.0, np.nan, np.nan], id="rename"),
        pytest.param({"rescale": {"sp": [0.01, 0.0]}}, [1.0, 0.02, np.nan, np.nan], id="rescale"),
    ],
)
def test_wrappers_on_top_of_the_join_apply_their_own_transform(options: dict, expected: list[float]) -> None:
    dataset = open_dataset(
        join=[_gridded({"2t": 1.0, "sp": 2.0}), _gridded({"sdor": 3.0, "slor": 4.0}, tendencies=False)],
        **options,
    )

    np.testing.assert_allclose(_tendency_stdev(dataset), expected)


class _Store:
    """In-memory stand-in for the Zarr group of a trajectories dataset."""

    def __init__(self, arrays: dict, attrs: dict) -> None:
        self._arrays = arrays
        self.attrs = attrs

    def __getitem__(self, key: str) -> np.ndarray:
        return self._arrays[key]

    def __contains__(self, key: str) -> bool:
        return key in self._arrays


def _trajectories(static: object) -> object:
    """Trajectories of ``2t`` and ``sp`` on the grid of ``static``, with tendency statistics for 1h steps."""
    from anemoi.datasets.usage.trajectories.store import TrajectoriesZarr

    n_cells = len(static.latitudes)
    arrays = {
        "data": np.zeros((2, 2, 1, 4, n_cells), dtype=np.float32),
        "base_dates": np.array(["2020-01-01T00:00:00", "2020-01-02T00:00:00"], dtype="datetime64[s]"),
        "steps": (np.arange(4) * 3600).astype("timedelta64[s]"),
        "latitudes": static.latitudes,
        "longitudes": static.longitudes,
        "mean": np.array([280.0, 1e5]),
        "stdev": np.array([20.0, 1e3]),
        "maximum": np.array([1e6, 1e6]),
        "minimum": np.array([-1e6, -1e6]),
        "statistics_tendencies_1h_mean": np.zeros(2),
        "statistics_tendencies_1h_stdev": np.array([0.8, 8.0]),
        "statistics_tendencies_1h_maximum": np.ones(2),
        "statistics_tendencies_1h_minimum": -np.ones(2),
    }
    attrs = {
        "layout": "trajectories",
        "variables": ["2t", "sp"],
        "frequency": "24h",
        "field_shape": list(static.field_shape),
        "resolution": static.resolution,
        "variables_metadata": {},
    }
    return TrajectoriesZarr(_Store(arrays, attrs), path="trajectories")


@pytest.mark.parametrize("select", [None, ["sp", "sdor"]])
def test_trajectories_joined_with_a_static_gridded_dataset(select: list[str] | None) -> None:
    """The static fields are broadcast onto the trajectories and have no tendency statistics."""
    hourly = {"start": "2020-01-01T00:00:00", "end": "2020-01-03T00:00:00", "frequency": "1h"}
    static = _gridded({"sdor": 3.0, "slor": 4.0}, tendencies=False, dates=hourly)
    options = {"select": select} if select else {}
    dataset = open_dataset(
        {"dataset": [_trajectories(static), static], "base_start": 2020, "base_end": 2020, **options},
    )

    expected = [8.0, np.nan] if select else [0.8, 8.0, np.nan, np.nan]
    np.testing.assert_allclose(_tendency_stdev(dataset, "1h"), expected)
