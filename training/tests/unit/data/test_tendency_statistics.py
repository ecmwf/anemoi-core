# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from pathlib import Path

import numpy as np
import pytest

from anemoi.training.data.tendency_statistics import TENDENCY_STATISTICS_KEYS
from anemoi.training.data.tendency_statistics import check_tendency_reference
from anemoi.training.data.tendency_statistics import load_tendency_statistics


def _write(path: Path, values: dict[str, dict[str, float]]) -> str:
    np.savez(path, **{key: np.array(mapping, dtype=object) for key, mapping in values.items()})
    return str(path)


def test_statistics_are_ordered_like_the_variables(tmp_path: Path) -> None:
    values = {key: {"a": 1.0 + offset, "b": 2.0 + offset} for offset, key in enumerate(TENDENCY_STATISTICS_KEYS)}
    path = _write(tmp_path / "stats.npz", values)

    statistics = load_tendency_statistics(path, variables=["b", "a"])

    assert set(statistics) == set(TENDENCY_STATISTICS_KEYS)
    for key in TENDENCY_STATISTICS_KEYS:
        np.testing.assert_array_equal(statistics[key], [values[key]["b"], values[key]["a"]])


def test_variables_without_an_entry_are_nan(tmp_path: Path) -> None:
    path = _write(tmp_path / "stats.npz", {key: {"a": 1.0} for key in TENDENCY_STATISTICS_KEYS})

    statistics = load_tendency_statistics(path, variables=["a", "force"])

    for key in TENDENCY_STATISTICS_KEYS:
        np.testing.assert_array_equal(statistics[key], [1.0, np.nan])


def test_a_file_without_a_statistic_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "stats.npz", {"mean": {"a": 1.0}, "stdev": {"a": 1.0}})

    with pytest.raises(KeyError, match=r"lack the entries \['minimum', 'maximum'\]"):
        load_tendency_statistics(path, variables=["a"])


FILES = {"lres": None, "hres": "hres_minus_lres.npz"}
FORCINGS = {"lres": ["2t"], "hres": ["lsm"]}


@pytest.mark.parametrize(
    "tendency_reference",
    [{}, {"hres": "lres"}, {"hres": "hres"}, {"lres": "lres"}],
    ids=["none", "other_dataset", "itself", "itself_without_file"],
)
def test_valid_tendency_references_pass(tendency_reference: dict[str, str]) -> None:
    check_tendency_reference(tendency_reference, FILES, FORCINGS)


@pytest.mark.parametrize(
    ("tendency_reference", "message"),
    [
        ({"other": "lres"}, r"names \['other'\], which are not datasets"),
        ({"hres": "other"}, r"names \['other'\], which are not datasets"),
        ({"lres": "hres"}, r"Datasets \['lres'\] take their tendency reference from another dataset"),
    ],
    ids=["unknown_target", "unknown_reference", "without_file"],
)
def test_invalid_tendency_references_are_rejected(tendency_reference: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_tendency_reference(tendency_reference, FILES, FORCINGS)


def test_dataset_without_inputs_and_a_reference_from_another_dataset_is_not_supported() -> None:
    with pytest.raises(NotImplementedError, match=r"\['hres'\] .*no input variables.*not supported.*anemoi-inference"):
        check_tendency_reference({"hres": "lres"}, FILES, {**FORCINGS, "hres": []})
