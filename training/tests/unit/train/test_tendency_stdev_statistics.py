# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np

from anemoi.training.train.methods.base import add_tendency_stdev_to_statistics


def _stats(stdev: list[float]) -> dict:
    stdev = np.asarray(stdev)
    return {"mean": np.zeros_like(stdev), "stdev": stdev, "minimum": -stdev, "maximum": stdev}


def test_adds_stdev_tend_from_first_lead_time() -> None:
    statistics = {"data": _stats([1.0, 2.0])}
    tendencies = {
        "data": {
            "lead_times": ["1d", "2d"],
            "1d": _stats([0.1, 0.2]),
            "2d": _stats([0.3, 0.4]),
        },
    }
    out = add_tendency_stdev_to_statistics(statistics, tendencies)
    np.testing.assert_array_equal(out["data"]["stdev_tend"], [0.1, 0.2])
    for key in ("mean", "stdev", "minimum", "maximum"):
        assert out["data"][key] is statistics["data"][key]


def test_inputs_not_modified() -> None:
    statistics = {"data": _stats([1.0])}
    tendencies = {"data": {"lead_times": ["1d"], "1d": _stats([0.1])}}
    add_tendency_stdev_to_statistics(statistics, tendencies)
    assert "stdev_tend" not in statistics["data"]
    assert set(tendencies["data"]["1d"]) == {"mean", "stdev", "minimum", "maximum"}


def test_without_tendency_statistics_unchanged() -> None:
    statistics = {"data": _stats([1.0]), "other": _stats([3.0])}
    tendencies = {"data": None, "other": {"lead_times": [], "1d": _stats([0.1])}}
    for tend in (None, tendencies):
        out = add_tendency_stdev_to_statistics(statistics, tend)
        assert out.keys() == statistics.keys()
        for name in statistics:
            assert out[name] is statistics[name]
