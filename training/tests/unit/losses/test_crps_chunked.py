# (C) Copyright 2025- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Without gradients the kernel CRPS is evaluated on chunks of variables (memory); values must be identical."""

import pytest
import torch

from anemoi.training.losses import CRPS


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    preds = torch.randn((2, 3, 7, 11, 4), generator=generator, dtype=torch.float64)    # (bs, t, vars, latlon, ens)
    targets = torch.randn((2, 3, 7, 11, 1), generator=generator, dtype=torch.float64)
    return preds, targets


@pytest.mark.parametrize("backend", ["stable", "naive"])
@pytest.mark.parametrize("max_elements", [1, 2 * 3 * 11 * 16, 2 * 3 * 11 * 16 * 3, 2**28])
def test_chunked_values_are_identical_to_one_call(backend: str, max_elements: int, monkeypatch: pytest.MonkeyPatch) -> None:
    crps = CRPS(alpha=0.95, backend=backend)
    preds, targets = _inputs()
    reference = crps._kernel_crps(preds.clone().requires_grad_(True), targets)      # gradients on: single call
    monkeypatch.setattr(CRPS, "MAX_PAIRWISE_ELEMENTS", max_elements)
    with torch.no_grad():
        chunked = crps._kernel_crps(preds, targets)
    assert chunked.shape == reference.shape == (2, 3, 7, 11)
    torch.testing.assert_close(chunked, reference.detach(), rtol=0, atol=0)


def test_gradients_are_not_chunked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training keeps the single call (autograd graph and compile behaviour unchanged)."""
    calls = []
    original = CRPS._kernel_crps_stable
    monkeypatch.setattr(CRPS, "MAX_PAIRWISE_ELEMENTS", 1)
    monkeypatch.setattr(CRPS, "_kernel_crps_stable", staticmethod(lambda p, t, a: calls.append(p.shape[2]) or original(p, t, a)))
    preds, targets = _inputs()
    CRPS(alpha=0.95)._kernel_crps(preds.requires_grad_(True), targets)
    assert calls == [7]
    calls.clear()
    with torch.no_grad():
        CRPS(alpha=0.95)._kernel_crps(preds.detach(), targets)
    assert calls == [1] * 7
