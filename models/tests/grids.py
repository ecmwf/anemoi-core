# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Points of octahedral reduced Gaussian grids for tests."""

import torch
from torch_geometric.data import HeteroData

from anemoi.models.layers.reduced_grid import ReducedGrid


def octahedral_coords(n: int) -> torch.Tensor:
    """Lat/lon in radians of the O``n`` grid points, row by row."""
    return ReducedGrid.octahedral(n).coords.float()


def octahedral_graph(n: int, nodes_name: str = "data") -> HeteroData:
    """Graph with the O``n`` grid points as ``nodes_name`` nodes."""
    graph = HeteroData()
    graph[nodes_name].x = octahedral_coords(n)
    return graph
