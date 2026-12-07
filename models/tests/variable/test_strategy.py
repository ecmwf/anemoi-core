# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest

from anemoi.models.variable.strategy import (
    GlobalStrategy,
    GroupWiseStrategy,
)
from anemoi.models.variable.variable_vocabular import (
    VariableVocabulary,
)

ERA5_METADATA = {
    "2t": {
        "mars": {
            "levtype": "sfc",
            "param": "2t",
            "time": 0,
            "step": 0,
            "date": 19790101,
        }
    },
    "t_850": {
        "mars": {
            "levtype": "pl",
            "levelist": 850,
            "param": "t",
            "time": 0,
            "step": 0,
            "date": 19790101,
        }
    },
    "t_500": {
        "mars": {
            "levtype": "pl",
            "levelist": 500,
            "param": "t",
            "time": 0,
            "step": 0,
            "date": 19790101,
        }
    },
    "q_850": {
        "mars": {
            "levtype": "pl",
            "levelist": 850,
            "param": "q",
            "time": 0,
            "step": 0,
            "date": 19790101,
        }
    },
    "w_500": {
        "mars": {
            "levtype": "pl",
            "levelist": 500,
            "param": "w",
            "time": 0,
            "step": 0,
            "date": 19790101,
        }
    },
    "tp": {
        "mars": {
            "levtype": "sfc",
            "param": "tp",
            "time": 1800,
            "step": 6,
            "date": 19781231,
        }
    },
    "cos_latitude": {"computed_forcing": True, "constant_in_time": True},
}


@pytest.fixture
def single_metadata() -> VariableVocabulary:
    """Create a variable vocabulary from a single dataset."""
    return VariableVocabulary.from_foundation(ERA5_METADATA)


@pytest.fixture
def multiple_metadata() -> VariableVocabulary:
    """Create a shared variable vocabulary from multiple regional datasets."""
    md = {
        "regional_1": {
            "2t": ERA5_METADATA["2t"],
            "t_850": ERA5_METADATA["t_850"],
            "tp": ERA5_METADATA["tp"],
            "q_850": ERA5_METADATA["q_850"],
        },
        "regional_2": {
            "2t": ERA5_METADATA["2t"],
            "tp": ERA5_METADATA["tp"],
            "cos_latitude": ERA5_METADATA["cos_latitude"],
            "w_500": ERA5_METADATA["w_500"],
            "t_500": ERA5_METADATA["t_500"],
        },
    }

    return VariableVocabulary.from_datasets(md)


@pytest.fixture
def variables() -> list[str]:
    """Return the ordered list of available ERA5 variables."""
    return list(ERA5_METADATA.keys())


@pytest.mark.parametrize(
    "metadata",
    ["single_metadata", "multiple_metadata"],
)
def test_globalstrategy(
    variables: list[str],
    metadata: str,
    request: pytest.FixtureRequest,
) -> None:
    """Verify that the global strategy assigns all variables to a single group."""
    expected = {("global",): [0, 1, 2, 3, 4, 5, 6]}

    vocabular = request.getfixturevalue(metadata)
    global_strategy = GlobalStrategy()

    result = global_strategy(variables=variables, vocabulary=vocabular)

    assert result == expected


@pytest.mark.parametrize(
    "metadata",
    ["single_metadata", "multiple_metadata"],
)
def test_group_wise_strategy_group_by_pressure(
    variables: list[str],
    metadata: str,
    request: pytest.FixtureRequest,
) -> None:
    """Verify that pressure-level variables are grouped by physical parameter."""
    vocabulary = request.getfixturevalue(metadata)

    expected = {
        ("pressure", "t"): [1, 2],
        ("pressure", "q"): [3],
        ("pressure", "w"): [4],
        ("surface",): [0, 5],
        ("forcing",): [6],
    }

    strategy = GroupWiseStrategy(group_pressure_by_parameter=True)

    result = strategy(variables=variables, vocabulary=vocabulary)

    assert result == expected


@pytest.mark.parametrize(
    "metadata",
    ["single_metadata", "multiple_metadata"],
)
def test_group_wise_strategy_not_group_by_pressure(
    variables: list[str],
    metadata: str,
    request: pytest.FixtureRequest,
) -> None:
    """Verify that all pressure-level variables are assigned to a shared group."""
    vocabulary = request.getfixturevalue(metadata)

    expected = {
        ("pressure",): [1, 2, 3, 4],
        ("surface",): [0, 5],
        ("forcing",): [6],
    }

    strategy = GroupWiseStrategy(group_pressure_by_parameter=False)

    result = strategy(variables=variables, vocabulary=vocabulary)

    assert result == expected


@pytest.mark.parametrize(
    "metadata",
    ["single_metadata", "multiple_metadata"],
)
def test_global_strategy_variable_dropout(
    variables: list[str],
    metadata: str,
    request: pytest.FixtureRequest,
) -> None:
    """Verify that global grouping adapts to a reduced set of input variables."""
    variables.remove("cos_latitude")
    variables.remove("tp")

    expected = {("global",): [0, 1, 2, 3, 4]}

    vocabular = request.getfixturevalue(metadata)
    global_strategy = GlobalStrategy()

    result = global_strategy(variables=variables, vocabulary=vocabular)

    assert result == expected


@pytest.mark.parametrize(
    "metadata",
    ["single_metadata", "multiple_metadata"],
)
def test_group_wise_variable_ordering(
    metadata: str,
    request: pytest.FixtureRequest,
) -> None:
    """Verify that group indices correspond to the current variable ordering."""
    variables = ["cos_latitude", "t_500", "2t", "t_850", "w_500", "tp"]

    not_by_pressure = {
        ("forcing",): [0],
        ("pressure",): [1, 3, 4],
        ("surface",): [2, 5],
    }

    by_pressure = {
        ("forcing",): [0],
        ("pressure", "t"): [1, 3],
        ("pressure", "w"): [4],
        ("surface",): [2, 5],
    }

    vocabulary = request.getfixturevalue(metadata)

    strategy_by_pressure = GroupWiseStrategy(group_pressure_by_parameter=True)
    strategy_not_by_pressure = GroupWiseStrategy(group_pressure_by_parameter=False)

    result_by_pressure = strategy_by_pressure(
        variables=variables, vocabulary=vocabulary
    )

    result_not_by_pressure = strategy_not_by_pressure(
        variables=variables, vocabulary=vocabulary
    )

    assert result_by_pressure == by_pressure
    assert result_not_by_pressure == not_by_pressure


@pytest.mark.parametrize(
    "metadata",
    ["single_metadata", "multiple_metadata"],
)
def test_group_wise_variable_dropout(
    variables: list[str],
    metadata: str,
    request: pytest.FixtureRequest,
) -> None:
    """Verify that group membership and indices are updated after variable dropout."""
    variables.remove("t_850")
    variables.remove("cos_latitude")

    vocabulary = request.getfixturevalue(metadata)

    not_by_pressure = {
        ("pressure",): [1, 2, 3],
        ("surface",): [0, 4],
    }

    by_pressure = {
        ("pressure", "t"): [1],
        ("pressure", "q"): [2],
        ("pressure", "w"): [3],
        ("surface",): [0, 4],
    }

    strategy_by_pressure = GroupWiseStrategy(group_pressure_by_parameter=True)
    strategy_not_by_pressure = GroupWiseStrategy(group_pressure_by_parameter=False)

    result_by_pressure = strategy_by_pressure(
        variables=variables, vocabulary=vocabulary
    )

    result_not_by_pressure = strategy_not_by_pressure(
        variables=variables, vocabulary=vocabulary
    )

    assert result_by_pressure == by_pressure
    assert result_not_by_pressure == not_by_pressure


@pytest.mark.parametrize(
    "strategy",
    [
        GlobalStrategy(),
        GroupWiseStrategy(group_pressure_by_parameter=False),
        GroupWiseStrategy(group_pressure_by_parameter=True),
    ],
)
def test_strategy_index_coverage(
    strategy,
    variables: list[str],
    single_metadata: VariableVocabulary,
) -> None:
    """Verify that each variable index belongs to exactly one group."""
    groups = strategy(variables, single_metadata)

    indices = [index for group_indices in groups.values() for index in group_indices]

    assert sorted(indices) == list(range(len(variables)))
