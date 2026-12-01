# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import pytest

from anemoi.training.data.readers import utils
from anemoi.training.data.readers.gridded import GriddedDataReader


class _Store:
    """Dataset with tendency statistics for a subset of deltas."""

    def __init__(self, variables: list[str], stdev: list[float], tendencies: dict[str, list[float]]) -> None:
        self.variables = variables
        self._stdev = stdev
        self._tendencies = tendencies

    @property
    def statistics(self) -> dict:
        return {"stdev": np.array(self._stdev)}

    def statistics_tendencies(self, delta: str) -> dict:
        if delta not in self._tendencies:
            raise KeyError(delta)
        return {"stdev": np.array(self._tendencies[delta])}


class _Static:
    """Auxiliary dataset with no tendency statistics, e.g. static orography fields."""

    def __init__(self, variables: list[str], stdev: list[float]) -> None:
        self.variables = variables
        self._stdev = stdev

    @property
    def statistics(self) -> dict:
        return {"stdev": np.array(self._stdev)}

    def statistics_tendencies(self, delta: str) -> dict:
        raise KeyError(delta)


# The fallback decides by the name of the class that defines ``statistics_tendencies``, so the
# stand-ins below carry the names of the ``anemoi.datasets`` classes they mimic.


class Join:
    """Mimics ``anemoi.datasets`` Join: concatenates and re-raises any source error."""

    def __init__(self, datasets: list) -> None:
        self.datasets = datasets

    @property
    def variables(self) -> list[str]:
        return [variable for dataset in self.datasets for variable in dataset.variables]

    @property
    def statistics(self) -> dict:
        return {"stdev": np.concatenate([dataset.statistics["stdev"] for dataset in self.datasets])}

    def statistics_tendencies(self, delta: str) -> dict:
        return {
            "stdev": np.concatenate([dataset.statistics_tendencies(delta)["stdev"] for dataset in self.datasets]),
        }


class _Reader(GriddedDataReader):
    """Minimal reader exposing only the dataset under test."""

    def __init__(self, data: object) -> None:
        self.data = data


@pytest.fixture(autouse=True)
def _reset_warnings() -> None:
    """Each test starts with no warning already logged."""
    utils._WARNED.clear()


@pytest.fixture
def joined() -> Join:
    trajectory = _Store(["2t", "sp"], [10.0, 200.0], {"1h": [0.4, 1.6], "6h": [2.0, 8.0]})
    auxiliary = _Static(["sdor", "slor"], [3.0, 4.0])
    return Join([trajectory, auxiliary])


def test_join_lookup_fails_without_the_fallback(joined: Join) -> None:
    """The joined dataset itself cannot serve tendency statistics."""
    with pytest.raises(KeyError):
        joined.statistics_tendencies("1h")


def test_partial_tendency_statistics_are_recovered(joined: Join) -> None:
    """Sources that have tendency statistics are used despite a source that has none."""
    statistics = _Reader(joined).statistics_tendencies("1h")

    assert statistics is not None
    np.testing.assert_allclose(statistics["stdev"], [0.4, 1.6, 3.0, 4.0])


def test_variables_without_tendencies_are_left_unscaled(joined: Join) -> None:
    """The fallback yields a scaling of exactly 1.0 for the variables it covers."""
    statistics = _Reader(joined).statistics_tendencies("1h")

    scaling = joined.statistics["stdev"] / statistics["stdev"]
    np.testing.assert_allclose(scaling, [25.0, 125.0, 1.0, 1.0])


def test_other_deltas_still_resolve(joined: Join) -> None:
    """A delta present in the store is picked up as well."""
    statistics = _Reader(joined).statistics_tendencies("6h")

    np.testing.assert_allclose(statistics["stdev"], [2.0, 8.0, 3.0, 4.0])


def test_delta_absent_everywhere_returns_none(joined: Join) -> None:
    """A delta no source provides still yields None, as before the change."""
    assert _Reader(joined).statistics_tendencies("2h") is None


def test_unjoined_dataset_is_returned_unchanged() -> None:
    """The direct lookup remains the fast path for a plain dataset."""
    store = _Store(["2t"], [10.0], {"1h": [0.4]})

    np.testing.assert_allclose(_Reader(store).statistics_tendencies("1h")["stdev"], [0.4])
    assert _Reader(store).statistics_tendencies("2h") is None


def test_wrapped_source_is_traversed() -> None:
    """Wrappers such as select/subset expose the wrapped dataset as `forward`."""

    class Subset:
        def __init__(self, forward: object) -> None:
            self.forward = forward
            self.variables = forward.variables

        @property
        def statistics(self) -> dict:
            return self.forward.statistics

        def statistics_tendencies(self, delta: str) -> dict:
            raise AttributeError(delta)

    trajectory = _Store(["2t", "sp"], [10.0, 200.0], {"1h": [0.4, 1.6]})
    joined = Join([Subset(trajectory), _Static(["sdor", "slor"], [3.0, 4.0])])

    statistics = _Reader(joined).statistics_tendencies("1h")

    np.testing.assert_allclose(statistics["stdev"], [0.4, 1.6, 3.0, 4.0])


class Forwards:
    """Mimics the pass-through base class of the ``anemoi.datasets`` wrappers."""

    def __init__(self, forward: object) -> None:
        self.forward = forward

    @property
    def variables(self) -> list[str]:
        return self.forward.variables

    @property
    def statistics(self) -> dict:
        return self.forward.statistics

    def statistics_tendencies(self, delta: str) -> dict:
        return self.forward.statistics_tendencies(delta)


class Rescale(Forwards):
    """Scales statistics and tendency statistics, like ``anemoi.datasets``' rescale."""

    def __init__(self, forward: object, scale: float) -> None:
        super().__init__(forward)
        self.scale = scale

    @property
    def statistics(self) -> dict:
        return {key: value * self.scale for key, value in self.forward.statistics.items()}

    def statistics_tendencies(self, delta: str) -> dict:
        return {key: value * self.scale for key, value in self.forward.statistics_tendencies(delta).items()}


class Rename(Forwards):
    """Renames the variables and nothing else."""

    def __init__(self, forward: object, rename: dict[str, str]) -> None:
        super().__init__(forward)
        self._variables = [rename.get(name, name) for name in forward.variables]

    @property
    def variables(self) -> list[str]:
        return self._variables


class Statistics(Forwards):
    """Takes its statistics from another dataset."""

    def __init__(self, forward: object, override: object) -> None:
        super().__init__(forward)
        self.override = override

    @property
    def statistics(self) -> dict:
        return self.override.statistics

    def statistics_tendencies(self, delta: str) -> dict:
        return self.override.statistics_tendencies(delta)


class Cutout:
    """Combines sources without concatenating their variables; the first one is the reference."""

    def __init__(self, datasets: list) -> None:
        self.datasets = datasets
        self.forward = datasets[0]

    @property
    def variables(self) -> list[str]:
        return self.forward.variables

    @property
    def statistics(self) -> dict:
        return self.forward.statistics

    def statistics_tendencies(self, delta: str) -> dict:
        return self.forward.statistics_tendencies(delta)


def test_rescale_on_top_of_join_is_not_recovered(joined: Join) -> None:
    """The fallback would skip the rescale of the tendency statistics, so it must not run."""
    assert _Reader(Rescale(joined, 0.01)).statistics_tendencies("1h") is None


def test_rescale_below_the_join_is_applied() -> None:
    """A source's own wrapper applies its transform before the sources are joined."""
    scaled = Rescale(_Store(["2t", "sp"], [10.0, 200.0], {"1h": [0.4, 1.6]}), 0.01)
    joined = Join([scaled, _Static(["sdor", "slor"], [3.0, 4.0])])

    statistics = _Reader(joined).statistics_tendencies("1h")

    np.testing.assert_allclose(statistics["stdev"], [0.004, 0.016, 3.0, 4.0])


def test_rename_on_top_of_join_is_not_recovered(joined: Join) -> None:
    """Names collected below a rename no longer match the dataset's variables."""
    assert _Reader(Rename(joined, {"2t": "t2m"})).statistics_tendencies("1h") is None


def test_statistics_override_on_top_of_join_is_not_recovered(joined: Join) -> None:
    """Plain and tendency statistics must not come from different datasets."""
    override = _Static(["2t", "sp", "sdor", "slor"], [1.0, 1.0, 1.0, 1.0])

    assert _Reader(Statistics(joined, override)).statistics_tendencies("1h") is None


def test_combination_that_is_not_a_join_is_not_recovered() -> None:
    """Cutout, grids, concat and ensemble take their statistics from one source."""
    lam = _Static(["2t", "sp"], [10.0, 200.0])
    globe = _Store(["2t", "sp"], [10.0, 200.0], {"6h": [0.4, 1.6]})

    assert _Reader(Cutout([lam, globe])).statistics_tendencies("6h") is None


def test_unrecoverable_dataset_warns_once(joined: Join, caplog: pytest.LogCaptureFixture) -> None:
    """The lookup runs for every lead time, but the reason is logged once."""
    reader = _Reader(Rescale(joined, 0.01))

    with caplog.at_level("WARNING"):
        for delta in ("1h", "6h", "12h"):
            reader.statistics_tendencies(delta)

    messages = [record.getMessage() for record in caplog.records if "cannot be recovered" in record.getMessage()]
    assert len(messages) == 1


def test_subclass_of_join_is_still_a_join() -> None:
    """A join specialisation, e.g. the trajectory join, is walked like any join."""

    class TrajectoryJoin(Join):
        def statistics_tendencies(self, delta: str) -> dict:
            return super().statistics_tendencies(delta)

    trajectory = _Store(["2t", "sp"], [10.0, 200.0], {"1h": [0.4, 1.6]})
    joined = TrajectoryJoin([trajectory, _Static(["sdor", "slor"], [3.0, 4.0])])

    statistics = _Reader(joined).statistics_tendencies("1h")

    np.testing.assert_allclose(statistics["stdev"], [0.4, 1.6, 3.0, 4.0])
