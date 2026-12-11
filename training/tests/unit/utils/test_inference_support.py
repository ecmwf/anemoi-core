# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest

from anemoi.training.utils.inference_support import check_inference_support


@pytest.mark.parametrize(
    ("tendency_reference", "inputs"),
    [
        ({"hres": "lres"}, {"lres": ["2t"], "hres": ["lsm"]}),
        ({"hres": "hres"}, {"hres": []}),
        ({}, {"hres": []}),
    ],
    ids=["other_dataset_with_inputs", "itself_without_inputs", "no_reference"],
)
def test_supported_configurations_pass(tendency_reference: dict[str, str], inputs: dict[str, list[str]]) -> None:
    check_inference_support(tendency_reference, inputs)


def test_reference_from_another_dataset_without_inputs_is_not_supported() -> None:
    with pytest.raises(NotImplementedError, match=r"\['hres'\] .*no input variables.*anemoi-inference"):
        check_inference_support({"hres": "lres"}, {"lres": ["2t"], "hres": []})
