# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The tile of a GPU generation; no GPU is needed."""

import pytest
import torch

pytest.importorskip("triton")

from anemoi.models.triton.neighbour_sum import (
    Tile,  # noqa: E402
    tile_for,  # noqa: E402
)

TILES = {8: Tile(8, 8, 128, 2, 3), 10: Tile(2, 16, 64, 1, 1)}


@pytest.mark.parametrize(
    ("major", "expected"),
    [(7, 8), (8, 8), (9, 8), (10, 10), (12, 10)],
    ids=["older-than-all", "ampere", "between", "newest", "newer-than-all"],
)
def test_tile_for_clamps_to_the_generations_in_the_table(
    major: int, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (major, 0))

    assert tile_for(TILES, torch.device("cuda")) == TILES[expected]
