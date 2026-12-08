# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from dataclasses import fields
from copy import deepcopy
from unicodedata import name

import pytest
import torch

from anemoi.models.variable.variable_vocabular import (
    VariableVocabulary,
    VariableSpecification,
    VerticalCoordinate,
    DomainVariableMetadata,
)

# Define the ERA5 metadata for the known variables used in the tests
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

# Define the expected VariableSpecification instances for the known variables in ERA5_METADATA
VARIABLE_SPECIFICATIONS = {
    "2t": VariableSpecification(
        name="2t",
        param="t",
        vertical_coordinate=VerticalCoordinate(
            type="height_above_ground", level=2.0, unit="m"
        ),
        temporal_operator="instantaneous",
        temporal_window=None,
        value_unit=None,
        kind="physical",
    ),
    "t_850": VariableSpecification(
        name="t_850",
        param="t",
        vertical_coordinate=VerticalCoordinate(
            type="pressure", level=850.0, unit="hPa"
        ),
        temporal_operator="instantaneous",
        temporal_window=None,
        value_unit=None,
        kind="physical",
    ),
    "tp": VariableSpecification(
        name="tp",
        param="tp",
        vertical_coordinate=VerticalCoordinate(
            type="height_above_ground", level=0.0, unit="m"
        ),
        temporal_operator="accumulation",
        temporal_window=1800.0,
        value_unit=None,
        kind="physical",
    ),
    "cos_latitude": VariableSpecification(
        name="cos_latitude",
        param="cos_latitude",
        vertical_coordinate=None,
        temporal_operator=None,
        temporal_window=None,
        value_unit=None,
        kind="forcing",
    ),
}

EXPECTED_TO_DICT = {
    "param_to_id": {"t": 0, "tp": 1},
    "vertical_type_to_id": {
        "height_above_ground": 0,
        "pressure": 1,
    },
    "temporal_operator_to_id": {
        "accumulation": 0,
        "instantaneous": 1,
    },
    "specifications": {
        name: {
            "name": spec.name,
            "param": spec.param,
            "vertical_coordinate": (
                {
                    "type": spec.vertical_coordinate.type,
                    "level": spec.vertical_coordinate.level,
                    "unit": spec.vertical_coordinate.unit,
                }
                if spec.vertical_coordinate is not None
                else None
            ),
            "temporal_operator": spec.temporal_operator,
            "temporal_window": spec.temporal_window,
            "value_unit": spec.value_unit,
            "kind": spec.kind,
        }
        for name, spec in VARIABLE_SPECIFICATIONS.items()
    },
}


@pytest.fixture
def metadata() -> dict:
    "Fixture that provides the ERA5 metadata for testing."
    return ERA5_METADATA


@pytest.fixture
def multiple_metadata() -> dict:
    "Fixture that provides multiple metadata for testing."
    return {
        "regional_1": {
            "2t": ERA5_METADATA["2t"],
            "t_850": ERA5_METADATA["t_850"],
            "tp": ERA5_METADATA["tp"],
        },
        "regional_2": {
            "2t": ERA5_METADATA["2t"],
            "tp": ERA5_METADATA["tp"],
            "cos_latitude": ERA5_METADATA["cos_latitude"],
        },
    }


@pytest.mark.parametrize("name", ERA5_METADATA.keys())
def test_make_specification(name: str, metadata: dict[str, dict]) -> None:
    """
    Test that the make_specification method correctly creates a VariableSpecification
    instance for known variables.
    """
    specification = VariableVocabulary.make_specification(name, metadata)

    assert isinstance(specification, VariableSpecification)
    assert specification == VARIABLE_SPECIFICATIONS[name]


def test_temporal_information(metadata: dict[str, dict]) -> None:
    """
    Test that the fetch_temporal_information method correctly extracts temporal information
    from the metadata for known variables.
    """
    expected_temporal_info = {
        "2t": {"temporal_operator": "instantaneous", "temporal_window": None},
        "t_850": {"temporal_operator": "instantaneous", "temporal_window": None},
        "tp": {"temporal_operator": "accumulation", "temporal_window": 1800.0},
    }
    for name, temporal_information in expected_temporal_info.items():
        mars = metadata[name]["mars"]
        temporal_window, temporal_operator = (
            VariableVocabulary.fetch_temporal_information(mars)
        )

        assert temporal_operator == temporal_information["temporal_operator"]
        assert temporal_window == temporal_information["temporal_window"]


def test_tensorize(metadata: dict[str, dict]) -> None:
    """
    Test that the tensorize method correctly converts a list of VariableSpecification
    instances into a tensor representation, and that the resulting tensors have the expected values.
    """
    vocabular = VariableVocabulary.from_foundation(metadata)

    specifications = [
        VARIABLE_SPECIFICATIONS["2t"],
        VARIABLE_SPECIFICATIONS["t_850"],
        VARIABLE_SPECIFICATIONS["tp"],
        VARIABLE_SPECIFICATIONS["cos_latitude"],
    ]

    result = vocabular.tensorize(specifications)

    torch.testing.assert_close(
        result.param_ids, torch.tensor([0, 0, 1, -1], dtype=torch.long)
    )
    torch.testing.assert_close(
        result.vertical_type_ids, torch.tensor([0, 1, 0, -1], dtype=torch.long)
    )
    torch.testing.assert_close(
        result.temporal_operator_ids, torch.tensor([1, 1, 0, -1], dtype=torch.long)
    )
    torch.testing.assert_close(
        result.vertical_levels,
        torch.tensor([2.0, 850.0, 0.0, 0.0], dtype=torch.float),
    )
    torch.testing.assert_close(
        result.temporal_windows,
        torch.tensor([0.0, 0.0, 1800.0, 0.0], dtype=torch.float),
    )
    torch.testing.assert_close(
        result.has_vertical_level,
        torch.tensor([True, True, True, False], dtype=torch.bool),
    )
    torch.testing.assert_close(
        result.has_temporal_window,
        torch.tensor([False, False, True, False], dtype=torch.bool),
    )
    torch.testing.assert_close(
        result.is_forcing, torch.tensor([False, False, False, True], dtype=torch.bool)
    )


@pytest.mark.parametrize(
    "name",
    [
        list(ERA5_METADATA.keys()),
        ["2t"],
        "2t",
    ],
)
def test_get_variables(metadata: dict[str, dict], name: str | list[str]) -> None:
    """
    Test that get_variables returns the expected DomainVariableMetadata for known variables.
    """
    vocabular = VariableVocabulary.from_foundation(metadata)

    current_variables = vocabular.get_variables(name)

    expected_length = len(name) if isinstance(name, list) else 1
    assert isinstance(current_variables, DomainVariableMetadata)
    assert current_variables.param_ids.shape[0] == expected_length


@pytest.mark.parametrize(
    "name",
    [
        "unknown_variable",
        ["unknown_variable"],
        list(ERA5_METADATA.keys()) + ["unknown_variable"],
    ],
)
def test_get_variables_unknown_variable(
    metadata: dict[str, dict], name: str | list[str]
) -> None:
    """
    Test that get_variables raises a KeyError when an unknown variable is requested.
    """
    vocabular = VariableVocabulary.from_foundation(metadata)

    with pytest.raises(KeyError, match="Unknown variable in global vocabulary"):
        vocabular.get_variables(name)


def test_deterministic_vocabulary(metadata: dict[str, dict]) -> None:
    """
    Test that the VariableVocabulary is deterministic, meaning that creating a vocabulary
    from the same metadata multiple times results in the same vocabulary.
    """
    vocabular1 = VariableVocabulary.from_foundation(metadata)
    reversed_metadata = dict(reversed(list(metadata.items())))
    vocabular2 = VariableVocabulary.from_foundation(reversed_metadata)

    assert vocabular1.param_to_id == vocabular2.param_to_id
    assert vocabular1.vertical_type_to_id == vocabular2.vertical_type_to_id
    assert vocabular1.temporal_operator_to_id == vocabular2.temporal_operator_to_id
    assert vocabular1.specification_by_name == vocabular2.specification_by_name


def test_from_dataset(multiple_metadata: dict[str, dict]) -> None:
    """
    Test that the VariableVocabulary can be created from multiple datasets with different
    metadata, and that the resulting vocabulary has the same expected attributes.
    """

    vocabular = VariableVocabulary.from_datasets(multiple_metadata)
    assert isinstance(vocabular, VariableVocabulary)
    assert vocabular.specification_by_name == VARIABLE_SPECIFICATIONS
    assert vocabular.param_to_id == {"t": 0, "tp": 1}
    assert vocabular.vertical_type_to_id == {
        "height_above_ground": 0,
        "pressure": 1,
    }
    assert vocabular.temporal_operator_to_id == {
        "accumulation": 0,
        "instantaneous": 1,
    }


def test_conflicting_metadata(metadata: dict[str, dict]) -> None:
    multiple_metadata = {
        "regional_1": {
            "2t": metadata["2t"],
            "t_850": metadata["t_850"],
        },
        "regional_2": {
            "t_850": {
                "mars": {
                    "levtype": "pl",
                    "levelist": 700,
                    "param": "t",
                    "time": 0,
                    "step": 0,
                    "date": 19790101,
                }
            }
        },
    }

    with pytest.raises(ValueError, match="Variable 't_850' has incompatible metadata."):
        VariableVocabulary.from_datasets(multiple_metadata)


def test_domain_independence(multiple_metadata: dict[str, dict]) -> None:
    """
    Test that the VariableVocabulary is domain-independent, meaning that the order of variables
    in the vocabulary does not affect the resulting DomainVariableMetadata when retrieving variables.
    """
    vocabulary = VariableVocabulary.from_datasets(multiple_metadata)

    # index 0: 2t, index 1: tp
    domain_1 = vocabulary.get_variables(["2t", "tp"])
    # index 0: 2t, index 1: tp, index 2: cos_latitude
    domain_2 = vocabulary.get_variables(["tp", "2t", "cos_latitude"])

    for field in fields(DomainVariableMetadata):
        # NB!
        # check domain_1 index [0,1] against domain_2 index [1,0] (tp, 2t)
        # torch has advanced indexing i.e domain_2[[1, 0]]
        # will return a tensor with the first row
        # as domain_2[1] and the second row as domain_2[0]

        torch.testing.assert_close(
            getattr(domain_1, field.name),
            getattr(domain_2, field.name)[[1, 0]],
        )


def test_from_foundation(metadata: dict[str, dict]) -> None:
    """
    Test that the VariableVocabulary can be created from the foundation
    metadata and that the resulting vocabulary has the expected attributes.
    """
    vocabulary = VariableVocabulary.from_foundation(metadata)
    assert isinstance(vocabulary, VariableVocabulary)

    assert vocabulary.specification_by_name == VARIABLE_SPECIFICATIONS
    assert vocabulary.param_to_id == {"t": 0, "tp": 1}
    assert vocabulary.vertical_type_to_id == {
        "height_above_ground": 0,
        "pressure": 1,
    }
    assert vocabulary.temporal_operator_to_id == {
        "accumulation": 0,
        "instantaneous": 1,
    }


def test_to_dict(metadata: dict[str, dict], multiple_metadata: dict[str, dict]) -> None:
    """
    Test that the to_dict method correctly serializes the VariableVocabulary to a dictionary
    for both single and multiple datasets, and that the resulting dictionaries match the expected output.
    """

    foundation = VariableVocabulary.from_foundation(metadata)
    multi_domain = VariableVocabulary.from_datasets(multiple_metadata)

    assert foundation.to_dict() == EXPECTED_TO_DICT
    assert multi_domain.to_dict() == EXPECTED_TO_DICT


def test_from_dict() -> None:
    """
    Test that the from_dict method correctly deserializes a dictionary into a VariableVocabulary
    and that the resulting vocabulary has the expected attributes.
    """
    foundation = VariableVocabulary.from_dict(EXPECTED_TO_DICT)
    multi_domain = VariableVocabulary.from_dict(EXPECTED_TO_DICT)

    assert isinstance(foundation, VariableVocabulary)
    assert isinstance(multi_domain, VariableVocabulary)

    assert foundation.specification_by_name == VARIABLE_SPECIFICATIONS
    assert multi_domain.specification_by_name == VARIABLE_SPECIFICATIONS


def test_from_dict_preserves_ids() -> None:
    """
    Test that the from_dict method preserves the parameter, vertical type, and temporal operator IDs
    when deserializing a dictionary into a VariableVocabulary.
    """
    state = deepcopy(EXPECTED_TO_DICT)

    state["param_to_id"] = {"t": 1, "tp": 0}
    state["vertical_type_to_id"] = {
        "height_above_ground": 1,
        "pressure": 0,
    }
    state["temporal_operator_to_id"] = {
        "accumulation": 1,
        "instantaneous": 0,
    }

    vocabulary = VariableVocabulary.from_dict(state)

    variables = vocabulary.get_variables(["2t", "tp", "t_850", "cos_latitude"])
    torch.testing.assert_close(
        variables.param_ids,
        torch.tensor([1, 0, 1, -1], dtype=torch.long),
    )
    torch.testing.assert_close(
        variables.vertical_type_ids, torch.tensor([1, 1, 0, -1], dtype=torch.long)
    )
    torch.testing.assert_close(
        variables.temporal_operator_ids, torch.tensor([0, 1, 0, -1], dtype=torch.long)
    )


@pytest.mark.parametrize(
    "device",
    [
        torch.device("cpu"),
        pytest.param(
            torch.device("cuda:0"),
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA is unavailable.",
            ),
        ),
    ],
)
def test_metadata_device(
    single_metadata: VariableVocabulary,
    variables: list[str],
    device: torch.device,
) -> None:
    """Verify that all metadata tensors are created on the requested device."""
    metadata = single_metadata.get_variables(
        variables,
        device=device,
    )

    for field in fields(metadata):
        assert getattr(metadata, field.name).device == device
