# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import pytest
import torch

from anemoi.training.diagnostics.evaluation.geospatial.focus_area import NodeAttributeSpatialMask


def check_mask(mask: np.ndarray | torch.Tensor) -> None:
    latlons = np.arange(8).reshape(4, 2)
    fields = np.arange(12).reshape(3, 4, 1)

    graph = {"data": {"cutout_mask": mask}}

    spatial_mask = NodeAttributeSpatialMask("cutout_mask")
    coords, values = spatial_mask.apply(graph, latlons, fields)

    np.testing.assert_array_equal(coords, latlons[[1, 3]])
    np.testing.assert_array_equal(values, fields[:, [1, 3], :])


def test_numpy_mask() -> None:
    check_mask(np.array([1, 3]))
    check_mask(np.array([False, True, False, True]))


def test_torch_cpu_mask() -> None:
    check_mask(torch.tensor([1, 3]))
    check_mask(torch.tensor([False, True, False, True]))


def test_torch_cuda_mask() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    check_mask(torch.tensor([1, 3], device="cuda"))
    check_mask(torch.tensor([False, True, False, True], device="cuda"))
