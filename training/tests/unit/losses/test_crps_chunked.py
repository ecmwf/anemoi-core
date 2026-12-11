# (C) Copyright 2025- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch

from anemoi.training.losses import CRPS


@pytest.mark.parametrize("backend", ["stable", "naive"])
@pytest.mark.parametrize("shape", [(2, 3, 7, 11), (11, 2, 3, 7)])  # the largest axis is not always in the same place
@pytest.mark.parametrize("max_elements", [1, 3000, 2**28])
def test_chunked_kernel_matches_single_call(
    backend: str,
    shape: tuple[int, ...],
    max_elements: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = torch.Generator().manual_seed(0)
    preds = torch.randn((*shape, 4), generator=generator, dtype=torch.float64)
    targets = torch.randn((*shape, 1), generator=generator, dtype=torch.float64)
    crps = CRPS(backend=backend)

    reference = crps._kernel_crps(preds.clone().requires_grad_(True), targets)  # gradients on: no chunking
    monkeypatch.setattr(CRPS, "MAX_PAIRWISE_ELEMENTS", max_elements)
    with torch.no_grad():
        chunked = crps._kernel_crps(preds, targets)

    torch.testing.assert_close(chunked, reference.detach(), rtol=0, atol=0)
