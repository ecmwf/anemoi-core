# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for TrajectoryDataReader.

A TrajectoryDataReader wraps a 5-D ``(base_dates, variables, ensembles, steps, cells)``
trajectories dataset. Each base date (forecast initialisation) is an independent
sequence and samples select forecast steps within one sequence.
"""

import datetime
from unittest.mock import patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from anemoi.models.data.sample import GriddedSample
from anemoi.training.data.readers import GriddedDataReader, TrajectoryDataReader, create_reader


class FakeTrajectoryDataset:
    """Mimics the anemoi-datasets trajectories interface read by TrajectoryDataReader."""

    def __init__(
        self,
        num_base_dates: int = 4,
        variables: int = 3,
        ensemble: int = 2,
        steps: int = 6,
        gridpoints: int = 10,
        step_frequency: datetime.timedelta | None = datetime.timedelta(hours=6),
        missing: set[int] | None = None,
    ) -> None:
        self.shape = (num_base_dates, variables, ensemble, steps, gridpoints)
        self._data = np.random.default_rng(42).standard_normal(self.shape).astype(np.float32)
        self.read_keys: list = []
        self.step_frequency = step_frequency
        self.base_dates = np.datetime64("2020-01-01T00", "s") + np.arange(num_base_dates) * np.timedelta64(1, "D")
        self.steps = np.arange(steps) * np.timedelta64(step_frequency or datetime.timedelta(hours=6))
        self.missing = missing or set()
        self.variables = [f"var_{i}" for i in range(variables)]
        self.name_to_index = {name: i for i, name in enumerate(self.variables)}
        self.resolution = "o96"
        self.grids = [gridpoints]
        self.latitudes = np.linspace(-90.0, 90.0, gridpoints)
        self.longitudes = np.linspace(0.0, 350.0, gridpoints)
        self.statistics = {"mean": np.zeros(variables), "stdev": np.ones(variables)}

    def metadata(self) -> dict:
        return {}

    def supporting_arrays(self) -> dict:
        return {}

    def __getitem__(self, key: object) -> np.ndarray:
        """Return (variables, ensemble, steps, gridpoints) for a scalar init index, or index with a tuple."""
        self.read_keys.append(key)
        return self._data[key]


def _make_reader(sampling: dict | None = None, **fake_kwargs) -> TrajectoryDataReader:
    fake = FakeTrajectoryDataset(**fake_kwargs)
    with patch("anemoi.training.data.readers.base.open_dataset", return_value=fake):
        return TrajectoryDataReader(dataset_config="fake.zarr", sampling=sampling)


class TestTrajectoryDataReaderProperties:
    def test_is_a_gridded_reader(self) -> None:
        reader = _make_reader()
        assert isinstance(reader, GriddedDataReader)
        assert reader.data_type == "gridded"
        assert reader.data_type != "tabular"

    def test_sequences_are_base_dates_and_positions_are_steps(self) -> None:
        reader = _make_reader(num_base_dates=5, steps=7)
        assert reader.num_sequences == 5
        assert reader.sequence_length() == 7

    def test_grid_size_is_number_of_cells(self) -> None:
        assert _make_reader(gridpoints=42).grid_size == 42

    def test_frequency_is_step_frequency(self) -> None:
        reader = _make_reader(step_frequency=datetime.timedelta(hours=3))
        assert reader.frequency == datetime.timedelta(hours=3)

    def test_missing_step_frequency_raises(self) -> None:
        reader = _make_reader(step_frequency=None)
        with pytest.raises(ValueError, match="step frequency"):
            _ = reader.frequency

    def test_missing_base_dates_have_no_anchors(self) -> None:
        reader = _make_reader(missing={1, 3})
        assert set(reader.valid_anchors([0]).sequences.tolist()) == {0, 2}

    def test_default_sampling(self) -> None:
        assert _make_reader().sampling == {"stride": None}
        assert _make_reader(sampling={"stride": 2}).sampling == {"stride": 2}

    def test_tree_reports_trajectory_settings(self) -> None:
        text = repr(_make_reader(num_base_dates=4, steps=6))
        assert "Num. initialisations: 4" in text
        # Trajectory datasets have no ``dates``: the summary reports the initialisation dates.
        assert "Initialisations from: 2020-01-01T00:00:00 To: 2020-01-04T00:00:00" in text
        assert "Steps per initialisation: 6" in text


class TestTrajectoryDataReaderOpen:
    def test_start_end_become_base_start_end(self) -> None:
        start, end = (
            datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC),
            datetime.datetime(
                2020,
                2,
                1,
                tzinfo=datetime.UTC,
            ),
        )
        with patch("anemoi.training.data.readers.base.open_dataset", return_value=FakeTrajectoryDataset()) as mock:
            TrajectoryDataReader(dataset_config="fake.zarr", start=start, end=end)
        mock.assert_called_once_with({"dataset": "fake.zarr", "base_start": start, "base_end": end})

    def test_unset_start_end_are_passed_as_none(self) -> None:
        with patch("anemoi.training.data.readers.base.open_dataset", return_value=FakeTrajectoryDataset()) as mock:
            TrajectoryDataReader(dataset_config="fake.zarr")
        mock.assert_called_once_with({"dataset": "fake.zarr", "base_start": None, "base_end": None})

    def test_rejects_frequency_in_dataset_config(self) -> None:
        with (
            patch("anemoi.training.data.readers.base.open_dataset", return_value=FakeTrajectoryDataset()),
            pytest.raises(ValueError, match="does not accept a 'frequency'"),
        ):
            TrajectoryDataReader(dataset_config={"dataset": "fake.zarr", "frequency": "6h"})


class TestTrajectoryDataReaderGetSample:
    @pytest.mark.parametrize(
        ("positions", "num_steps"),
        [([2, 3, 4], 3), (slice(0, 5), 5), ([0, 4, 5], 3)],
    )
    def test_get_sample_shape(self, positions: list[int] | slice, num_steps: int) -> None:
        reader = _make_reader(variables=3, ensemble=2, gridpoints=10)
        sample = reader.get_sample(1, positions)
        assert isinstance(sample, GriddedSample)
        assert sample.values.shape == (num_steps, 2, 10, 3)  # (steps, ensemble, gridpoints, variables)
        assert sample.variables == reader.variables
        assert sample.grid_size == 10

    def test_get_sample_returns_correct_data(self) -> None:
        reader = _make_reader()
        sample = reader.get_sample(2, [0, 1, 2])
        raw = reader.data[2][:, :, [0, 1, 2], :]  # (vars, ens, steps, grid)
        expected = np.transpose(raw, (2, 1, 3, 0))  # (steps, ens, grid, vars)
        np.testing.assert_allclose(sample.values.numpy(), expected, rtol=1e-6)

    def test_get_sample_coordinates_in_radians(self) -> None:
        reader = _make_reader(gridpoints=10)
        sample = reader.get_sample(0, [0, 1])
        expected = np.deg2rad(np.stack([reader.data.latitudes, reader.data.longitudes], axis=-1))
        np.testing.assert_allclose(sample.coordinates.numpy(), expected, rtol=1e-6)

    def test_get_sample_full_grid_without_reader_group(self) -> None:
        sample = _make_reader(gridpoints=10).get_sample(0, [0, 1])
        assert sample.values.shape[2] == 10
        assert sample.shard_sizes is None

    def test_get_sample_with_grid_shard(self) -> None:
        reader = _make_reader(variables=3, ensemble=2, gridpoints=10)
        full = reader.get_sample(0, [0, 1, 2])

        reader.set_reader_group_info(reader_group_rank=1, reader_group_size=2)
        sample = reader.get_sample(0, [0, 1, 2])

        assert sample.shard_sizes == [5, 5]
        assert sample.values.shape == (3, 2, 5, 3)
        torch.testing.assert_close(sample.values, full.values[:, :, 5:])
        torch.testing.assert_close(sample.coordinates, full.coordinates[5:])

    def test_get_sample_without_grid_shard_keeps_the_full_grid(self) -> None:
        reader = _make_reader(variables=3, ensemble=2, steps=24, gridpoints=10)
        sample = reader.get_sample(0, [0, 1])
        assert sample.values.shape == (2, 2, 10, 3)

    def test_get_data_uses_sequence_aware_cache(self) -> None:
        reader = _make_reader(num_base_dates=3, variables=3, ensemble=2, steps=6, gridpoints=10)
        reader.set_reader_group_info(reader_group_rank=0, reader_group_size=2)
        data = reader.data._data

        class FakeCache:
            def check_cache(
                self,
                dataset_id: str,
                sequence: int,
                positions: list[int],
                grid_indices: slice | None = None,
            ) -> tuple[list[np.ndarray | None], list[int]]:
                assert dataset_id == "forecast"
                assert grid_indices == slice(0, 5)
                result = np.transpose(data[sequence][:, :, positions, :], (2, 0, 1, 3))[..., grid_indices]
                return list(result), []

            def store_records(
                self,
                dataset_id: str,
                sequence: int,
                positions: list[int],
                values: np.ndarray,
                grid_indices: slice | None = None,
            ) -> None:
                del dataset_id, sequence, positions, values, grid_indices
                msg = "cache hit should not be stored"
                raise AssertionError(msg)

        reader.set_cache(FakeCache(), "forecast")
        values = reader.get_data(2, [1, 3])

        expected = np.transpose(data[2][:, :, [1, 3], :5], (2, 1, 3, 0))
        np.testing.assert_array_equal(values.numpy(), expected)
        assert reader.data.read_keys == []

    def test_get_data_reads_and_stores_only_cache_misses(self) -> None:
        reader = _make_reader(num_base_dates=3, variables=3, ensemble=2, steps=6, gridpoints=10)
        reader.set_reader_group_info(reader_group_rank=0, reader_group_size=2)
        data = reader.data._data
        stored = {}

        class FakeCache:
            def check_cache(
                self,
                dataset_id: str,
                sequence: int,
                positions: list[int],
                grid_indices: slice | None = None,
            ) -> tuple[list[np.ndarray | None], list[int]]:
                del dataset_id
                cached = np.transpose(data[sequence][:, :, [positions[0]], :], (2, 0, 1, 3))[0, ..., grid_indices]
                return [cached, None], [1]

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

        reader.set_cache(FakeCache(), "forecast")
        values = reader.get_data(2, [1, 3])

        raw = data[2][:, :, [1, 3], :5]
        np.testing.assert_array_equal(values.numpy(), np.transpose(raw, (2, 1, 3, 0)))
        assert stored["positions"] == [3]
        assert stored["grid_indices"] == slice(0, 5)
        np.testing.assert_array_equal(stored["values"], np.transpose(raw[..., 1:2, :], (2, 0, 1, 3)))

    @pytest.mark.parametrize(
        ("positions", "step_slice", "steps"),
        [
            pytest.param([5, 6, 7, 8], slice(5, 9, 1), [5, 6, 7, 8], id="contiguous"),
            pytest.param([0, 6, 12], slice(0, 18, 6), [0, 6, 12], id="strided"),
            pytest.param(slice(2, 5), slice(2, 5, 1), [2, 3, 4], id="slice-input"),
        ],
    )
    def test_evenly_spaced_positions_read_only_those_steps(
        self,
        positions: list[int] | slice,
        step_slice: slice,
        steps: list[int],
    ) -> None:
        """Evenly spaced steps are read with one step slice, not by loading the whole forecast."""
        reader = _make_reader(num_base_dates=4, variables=3, ensemble=2, steps=24, gridpoints=10)
        data = reader.get_data(1, positions)

        assert reader.data.read_keys == [(1, slice(None), slice(None), step_slice, slice(None))]
        expected = np.transpose(reader.data._data[1][:, :, steps, :], (2, 1, 3, 0))
        np.testing.assert_array_equal(data.numpy(), expected)

    @pytest.mark.parametrize(
        ("positions", "steps"),
        [
            pytest.param([0, 6, 13], [0, 6, 13], id="irregular"),
            pytest.param(slice(5, 1, -2), [5, 3], id="reversed-slice"),
        ],
    )
    def test_irregular_positions_fall_back_to_full_read(self, positions: list[int] | slice, steps: list[int]) -> None:
        reader = _make_reader(num_base_dates=4, variables=3, ensemble=2, steps=24, gridpoints=10)
        data = reader.get_data(2, positions)

        assert reader.data.read_keys == [2]
        expected = np.transpose(reader.data._data[2][:, :, steps, :], (2, 1, 3, 0))
        np.testing.assert_array_equal(data.numpy(), expected)


# ---------------------------------------------------------------------------
# create_dataset factory
# ---------------------------------------------------------------------------


class TestCreateDatasetWithTrajectory:
    @pytest.mark.parametrize("trajectory", [{}, {"sampling": {"stride": 2}}])
    def test_create_reader_selects_trajectory_reader(self, trajectory: dict) -> None:
        config = OmegaConf.create({"dataset_config": {"dataset": "fake.zarr"}, "trajectory": trajectory})
        with patch("anemoi.training.data.readers.base.open_dataset", return_value=FakeTrajectoryDataset()):
            reader = create_reader(config)

        assert isinstance(reader, TrajectoryDataReader)
        assert reader.sampling == trajectory.get("sampling", {"stride": None})

    @pytest.mark.parametrize("trajectory", [None, "absent"])
    def test_create_reader_without_trajectory_gives_gridded_reader(self, trajectory: str | None) -> None:
        config = {"dataset_config": {"dataset": "fake.zarr"}}
        if trajectory != "absent":
            config["trajectory"] = trajectory
        with patch("anemoi.training.data.readers.base.open_dataset", return_value=FakeTrajectoryDataset()):
            reader = create_reader(config)

        assert type(reader) is GriddedDataReader
