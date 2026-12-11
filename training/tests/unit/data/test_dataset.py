# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from anemoi.models.data.sample import GriddedSample
from anemoi.training.data.readers import GriddedDataReader, create_reader
from anemoi.training.data.tendency_statistics import TENDENCY_STATISTICS_KEYS
from anemoi.training.schemas.dataloader import NativeDatasetSchema
from anemoi.utils.testing import GetTestArchive, skip_if_offline


@pytest.fixture
def dataset_path(extract_dataset_path: tuple[str, str], get_test_archive: GetTestArchive) -> str:
    """Fixture to provide dataset path."""
    path, url_archive = extract_dataset_path
    get_test_archive(url_archive)
    return path


class TestGriddedDataReader:
    """Test GriddedDataReader instantiation and properties."""

    @skip_if_offline
    @pytest.mark.parametrize("start", [None, 2017])
    @pytest.mark.parametrize("end", [None, 2017])
    def test_basic_instantiation(
        self,
        dataset_path: str,
        start: datetime.datetime,
        end: datetime.datetime,
    ) -> None:
        """Test basic instantiation of GriddedDataReader."""
        dataset = GriddedDataReader(dataset_config=dataset_path, start=start, end=end)

        assert dataset.data is not None
        assert dataset.dates is not None
        assert dataset.variables is not None
        assert dataset.frequency is not None

    @skip_if_offline
    @pytest.mark.parametrize("frequency", [None, "6h", "12h"])
    @pytest.mark.parametrize("drop", [None, []])
    def test_instantiation_with_frequency_and_drop(
        self,
        dataset_path: str,
        frequency: str,
        drop: list[str],
    ) -> None:
        dataset_cfg = {"dataset": dataset_path}
        if frequency is not None:
            dataset_cfg["frequency"] = frequency
        if drop is not None:
            dataset_cfg["drop"] = drop

        dataset = GriddedDataReader(dataset_config=dataset_cfg)

        assert dataset.data is not None
        assert dataset.dates is not None
        assert dataset.variables is not None
        assert dataset.frequency is not None

    @skip_if_offline
    def test_instantiation_with_time_range(self, dataset_path: str) -> None:
        """Test GriddedDataReader with start and end dates."""
        original = GriddedDataReader(dataset_config=dataset_path)
        dates = original.dates

        if len(dates) < 10:
            pytest.skip("Dataset needs at least 10 dates for time range test")

        start = dates[2]
        end = dates[-3]

        dataset = GriddedDataReader(dataset_config=dataset_path, start=start, end=end)

        assert dataset.data is not None
        assert dataset.dates[0] >= start
        assert dataset.dates[-1] <= end

    @skip_if_offline
    def test_instantiation_with_drop(self, dataset_path: str) -> None:
        """Test GriddedDataReader with dropped variables."""
        # Get original variables to know what to drop
        original = GriddedDataReader(dataset_config=dataset_path)
        original_vars = original.variables.copy()

        if len(original_vars) < 2:
            pytest.skip("Dataset needs at least 2 variables for drop test")

        drop_vars = [original_vars[0]]
        dataset = GriddedDataReader(dataset_config={"dataset": dataset_path, "drop": drop_vars})

        assert dataset.data is not None
        assert drop_vars[0] not in dataset.variables
        assert drop_vars[0] not in dataset.metadata.get("variables_metadata", {})
        assert len(dataset.variables) == len(original_vars) - 1

    @skip_if_offline
    def test_dataset_properties(self, dataset_path: str) -> None:
        """Test that dataset properties are correctly accessible."""
        dataset = GriddedDataReader(dataset_config=dataset_path)

        assert isinstance(dataset.dates, np.ndarray)
        assert len(dataset.dates) > 0
        assert isinstance(dataset.variables, list)
        assert len(dataset.variables) > 0
        assert isinstance(dataset.missing, set)
        assert isinstance(dataset.frequency, datetime.timedelta)
        assert isinstance(dataset.resolution, str)
        assert isinstance(dataset.name_to_index, dict)
        assert isinstance(dataset.statistics, dict)

    @skip_if_offline
    def test_get_sample_with_time_slice(self, dataset_path: str) -> None:
        """Test get_sample with a time slice on the full grid."""
        dataset = GriddedDataReader(dataset_config=dataset_path)

        sample = dataset.get_sample(0, slice(0, 3))

        assert isinstance(sample, GriddedSample)
        assert isinstance(sample.values, torch.Tensor)
        assert sample.values.ndim == 4  # dates, ensemble, gridpoints, variables
        assert sample.values.shape[0] == 3  # 3 time steps
        assert sample.values.shape[2] == dataset.grid_size
        assert sample.values.shape[3] == len(dataset.variables)
        assert sample.coordinates.shape == (dataset.grid_size, 2)
        assert sample.shard_sizes is None

    @skip_if_offline
    def test_get_sample_with_time_index_list(self, dataset_path: str) -> None:
        """Test get_sample with irregular time indices (e.g. offset-forecaster inputs)."""
        dataset = GriddedDataReader(dataset_config=dataset_path)

        sample = dataset.get_sample(0, [0, 2, 5])

        assert sample.values.ndim == 4
        assert sample.values.shape[0] == 3  # 3 time steps
        expected = dataset.get_sample(0, slice(0, 6)).values[[0, 2, 5]]
        torch.testing.assert_close(sample.values, expected)

    @skip_if_offline
    def test_get_sample_with_grid_shard(self, dataset_path: str) -> None:
        """Test get_sample returns this reader's grid shard once reader-group info is set."""
        dataset = GriddedDataReader(dataset_config=dataset_path)
        full = dataset.get_sample(0, slice(0, 3))

        dataset.set_reader_group_info(reader_group_rank=1, reader_group_size=2)
        sample = dataset.get_sample(0, slice(0, 3))

        assert sample.shard_sizes == dataset.grid_shard_sizes
        assert sum(dataset.grid_shard_sizes) == dataset.grid_size
        assert sample.values.shape[2] == dataset.grid_shard_sizes[1]
        torch.testing.assert_close(sample.values, full.values[:, :, dataset.grid_shard_slice])
        torch.testing.assert_close(sample.coordinates, full.coordinates[dataset.grid_shard_slice])


def test_gridded_data_reader_reads_and_stores_only_cache_misses() -> None:
    data = np.arange(5 * 3 * 2 * 6).reshape(5, 3, 2, 6)
    reader = GriddedDataReader.__new__(GriddedDataReader)
    reader.data = data
    reader.grid_shard_slice = slice(0, 4)
    stored = {}

    class FakeCache:
        def check_cache(
            self,
            dataset_id: str,
            sequence: int,
            positions: list[int],
            grid_indices: slice | None = None,
        ) -> tuple[list[np.ndarray | None], list[int]]:
            del sequence
            assert dataset_id == "analysis"
            return [data[positions[0], ..., grid_indices], None], [1]

        def store_records(
            self,
            dataset_id: str,
            sequence: int,
            positions: list[int],
            values: np.ndarray,
            grid_indices: slice | None = None,
        ) -> None:
            del dataset_id, sequence
            stored["positions"] = positions
            stored["values"] = values
            stored["grid_indices"] = grid_indices

    reader.set_cache(FakeCache(), "analysis")
    values = reader.get_data(0, [1, 3])

    expected = np.transpose(data[[1, 3], ..., :4], (0, 2, 3, 1))
    np.testing.assert_array_equal(values.numpy(), expected)
    assert stored["positions"] == [3]
    assert stored["grid_indices"] == slice(0, 4)
    np.testing.assert_array_equal(stored["values"], data[[3], ..., :4])


@skip_if_offline
def test_gridded_data_reader_accepts_dataset_dictionary(dataset_path: str) -> None:
    original = GriddedDataReader(dataset_config=dataset_path)
    if not original.variables:
        pytest.skip("Dataset has no variables to test drop.")

    drop_var = original.variables[0]
    dataset_cfg = {
        "dataset": dataset_path,
        "frequency": "6h",
        "drop": [drop_var],
    }
    dataset = GriddedDataReader(dataset_config=dataset_cfg, start=None, end=None)

    assert dataset.data is not None
    assert dataset.dates is not None
    assert dataset.variables is not None
    assert drop_var not in dataset.variables


@skip_if_offline
def test_create_reader_accepts_nested_dataset_dictionary(dataset_path: str) -> None:
    dataset_reader_cfg = {
        "dataset_config": {
            "dataset": dataset_path,
            "frequency": "6h",
            "drop": [],
        },
        "start": None,
        "end": None,
    }

    dataset = create_reader(dataset_reader_cfg)

    assert dataset.data is not None


@skip_if_offline
def test_create_reader_does_not_clip_when_start_end_are_none(dataset_path: str) -> None:
    original = GriddedDataReader(dataset_config=dataset_path)

    dataset_reader_cfg = {
        "dataset_config": {
            "dataset": dataset_path,
            "frequency": "6h",
            "drop": [],
        },
        "start": None,
        "end": None,
    }

    dataset = create_reader(dataset_reader_cfg)

    assert dataset.dates[0] == original.dates[0]
    assert dataset.dates[-1] == original.dates[-1]


@skip_if_offline
def test_gridded_data_reader_select_and_drop_filters_variables(dataset_path: str) -> None:
    base = GriddedDataReader(dataset_config=dataset_path)
    variables = set(base.variables)

    required_for_test = {"2t", "msl", "10u"}
    if not required_for_test.issubset(variables):
        pytest.skip("Fixture dataset does not contain expected variables for select/drop test.")

    selected = ["2t", "msl", "10u"]
    selected_dataset = GriddedDataReader(dataset_config={"dataset": dataset_path, "select": selected})
    assert set(selected_dataset.variables) == set(selected)

    dropped = ["2t", "msl"]
    dropped_dataset = GriddedDataReader(dataset_config={"dataset": dataset_path, "drop": dropped})
    assert "2t" not in dropped_dataset.variables
    assert "msl" not in dropped_dataset.variables
    assert "10u" in dropped_dataset.variables


@skip_if_offline
def test_gridded_data_reader_select_and_drop_atmospheric_variables(dataset_path: str) -> None:
    base = GriddedDataReader(dataset_config=dataset_path)
    variables = set(base.variables)

    required_for_test = {"z_500", "t_100", "u_700"}
    if not required_for_test.issubset(variables):
        pytest.skip("Fixture dataset does not contain expected atmospheric variables for select/drop test.")

    selected = ["z_500", "t_100", "u_700"]
    selected_dataset = GriddedDataReader(dataset_config={"dataset": dataset_path, "select": selected})
    assert set(selected_dataset.variables) == set(selected)

    dropped = ["z_500", "t_100"]
    dropped_dataset = GriddedDataReader(dataset_config={"dataset": dataset_path, "drop": dropped})
    assert "z_500" not in dropped_dataset.variables
    assert "t_100" not in dropped_dataset.variables
    assert "u_700" in dropped_dataset.variables


@skip_if_offline
def test_create_reader_supports_join_pattern(dataset_path: str) -> None:
    dataset_reader_cfg = {
        "dataset_config": {
            "dataset": {
                "join": [
                    dataset_path,
                    dataset_path,
                ],
            },
            "frequency": "6h",
            "drop": [],
        },
        "start": None,
        "end": None,
    }

    dataset = create_reader(dataset_reader_cfg)

    assert dataset.data is not None
    assert len(dataset.dates) > 0


@skip_if_offline
def test_create_reader_join_with_inner_windows_and_outer_clipping(dataset_path: str) -> None:
    outer_start = "2017-01-03T00:00:00"
    outer_end = "2017-01-08T18:00:00"

    dataset_reader_cfg = {
        "dataset_config": {
            "dataset": {
                "join": [
                    {
                        "dataset": dataset_path,
                        "start": "2017-01-01T06:00:00",
                        "end": "2017-01-10T18:00:00",
                    },
                    {
                        "dataset": dataset_path,
                        "start": "2017-01-01T06:00:00",
                        "end": "2017-01-10T18:00:00",
                    },
                ],
            },
            "frequency": "6h",
            "drop": [],
        },
        "start": outer_start,
        "end": outer_end,
    }

    dataset = create_reader(dataset_reader_cfg)

    assert dataset.data is not None
    assert len(dataset.dates) > 0
    assert dataset.dates[0] >= np.datetime64(outer_start)
    assert dataset.dates[-1] <= np.datetime64(outer_end)


@skip_if_offline
def test_create_reader_concat_with_inner_windows_and_outer_clipping(dataset_path: str) -> None:
    outer_start = "2017-01-03T00:00:00"
    outer_end = "2017-01-08T18:00:00"

    dataset_reader_cfg = {
        "dataset_config": {
            "dataset": {
                "concat": [
                    {
                        "dataset": dataset_path,
                        "start": "2017-01-01T06:00:00",
                        "end": "2017-01-05T18:00:00",
                    },
                    {
                        "dataset": dataset_path,
                        "start": "2017-01-06T00:00:00",
                        "end": "2017-01-10T18:00:00",
                    },
                ],
            },
            "frequency": "6h",
            "drop": [],
        },
        "start": outer_start,
        "end": outer_end,
    }

    dataset = create_reader(dataset_reader_cfg)

    assert dataset.data is not None
    assert len(dataset.dates) > 0
    assert dataset.dates[0] >= np.datetime64(outer_start)
    assert dataset.dates[-1] <= np.datetime64(outer_end)


def test_create_reader_rejects_start_end_inside_dataset_config() -> None:
    dataset_reader_cfg = {
        "dataset_config": {
            "dataset": "aifs-ea-an-oper-0001-mars-o96-1979-2022-6h-v6",
            "start": 1985,
            "end": 2020,
        },
        "start": None,
        "end": None,
    }

    with pytest.raises(ValueError, match="dataset_config cannot contain"):
        create_reader(dataset_reader_cfg)


@skip_if_offline
def test_gridded_data_reader_raises_for_invalid_open_dataset_key(dataset_path: str) -> None:
    dataset_cfg = {
        "dataset": dataset_path,
        "invalid_key": "not_supported",
    }

    with pytest.raises(NotImplementedError, match=r"invalid_key|Unsupported arguments"):
        GriddedDataReader(dataset_config=dataset_cfg, start=1985, end=2020)


def test_native_dataset_schema_validates_new_dataset_dictionary() -> None:
    # case with Pydantic is on (model_validation=True)
    cfg = NativeDatasetSchema(
        dataset_config={
            "dataset": "aifs-ea-an-oper-0001-mars-o96-1979-2022-6h-v6",
            "frequency": "6h",
            "drop": ["q"],
            "select": ["t2m", "msl"],
            "statistics": "custom-statistics.zarr",
        },
        start=1985,
        end=2020,
    )

    assert cfg.dataset_config is not None
    assert cfg.start == 1985
    assert cfg.end == 2020


def test_native_dataset_schema_validates_cutout_dataset_config() -> None:
    cfg = NativeDatasetSchema(
        dataset_config={
            "dataset": {
                "cutout": [
                    {
                        "dataset": "mock-dataset-a.zarr",
                    },
                    {
                        "dataset": "mock-dataset-b.zarr",
                    },
                ],
                "adjust": "all",
            },
            "statistics": "mock-statistics.zarr",
            "frequency": "6h",
            "drop": [],
        },
        start=1985,
        end=2020,
    )

    assert cfg.dataset_config is not None
    assert cfg.start == 1985
    assert cfg.end == 2020


def test_native_dataset_schema_raises_on_invalid_dataset_dictionary() -> None:
    with pytest.raises(ValidationError):
        NativeDatasetSchema(dataset_config={"frequency": "6h"}, start=1985, end=2020)


def test_native_dataset_schema_without_validation_accepts_invalid_payload() -> None:
    # case with Pydantic is off (model_validation=False)
    cfg = NativeDatasetSchema.model_construct(
        dataset_config={"invalid_key": "not_supported"},
        start=1985,
        end=2020,
    )

    assert cfg.dataset_config == {"invalid_key": "not_supported"}


@skip_if_offline
def test_create_reader_without_trajectory_gives_gridded_reader(dataset_path: str) -> None:
    """``trajectory: null`` creates a plain GriddedDataReader."""
    dataset_reader_cfg = {
        "dataset_config": {"dataset": dataset_path, "frequency": "6h"},
        "start": None,
        "end": None,
        "trajectory": None,
    }

    dataset = create_reader(dataset_reader_cfg)

    assert type(dataset) is GriddedDataReader


def test_reader_serves_the_tendency_statistics_file_for_every_lead_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``tendency_statistics_file`` the reader ignores the dataset's own tendency statistics."""
    data = SimpleNamespace(name_to_index={"b": 0, "f": 1, "a": 2}, statistics_tendencies=Mock())
    monkeypatch.setattr("anemoi.training.data.readers.base.open_dataset", lambda _options: data)
    path = tmp_path / "tendency_statistics.npz"
    np.savez(path, **{key: np.array({"a": 1.0, "b": 2.0}, dtype=object) for key in TENDENCY_STATISTICS_KEYS})

    reader = create_reader({"dataset_config": "hres.zarr", "tendency_statistics_file": str(path)})

    assert reader.tendency_statistics_file == str(path)
    assert reader.statistics_tendencies("6h") is reader.statistics_tendencies("12h")
    np.testing.assert_array_equal(reader.statistics_tendencies("6h")["mean"], [2.0, np.nan, 1.0])
    data.statistics_tendencies.assert_not_called()
