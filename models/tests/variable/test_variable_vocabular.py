# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch

from anemoi.models.variable.variablevocabular import VariableVocabular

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


def test_from_foundation(metadata) -> None:
    vocabular = VariableVocabular.from_foundation(metadata)
    assert vocabular.variable_names == ["2t", "t_850", "tp", "cos_latitude"]
    assert vocabular.variable_metadata == ERA5_METADATA
