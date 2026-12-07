# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Fixed Gaussian low-pass of selected model outputs on the data grid.

The model's last operation for the selected variables (after the residual, before bounding): each
output field is replaced by its Gaussian-weighted average over the ``num_nearest_neighbours``
nearest data nodes (weights ``exp(-d^2 / (2 sigma^2))``, ``d`` the great-circle distance in
radians, normalised per node). Scales well below ``sigma`` cannot appear in those outputs, neither
in training nor in inference. A Gaussian of standard deviation ``sigma`` (as a length ``L``) keeps
``exp(-2 pi^2 L^2 / lambda^2)`` of a wave of wavelength ``lambda``.
"""

from __future__ import annotations

import fnmatch
import logging

import torch
from torch import nn
from torch_geometric.data import HeteroData

from anemoi.models.layers.graph_provider import ProjectionGraphProvider
from anemoi.models.layers.sparse_projector import SparseProjector

LOGGER = logging.getLogger(__name__)


def match_variables(names: list[str], patterns: list[str]) -> list[str]:
    """Names matching any ``fnmatch`` pattern, in ``names`` order."""
    return [name for name in names if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)]


class OutputSmoother(nn.Module):
    """Gaussian smoothing of some output channels over the data grid (full grid, unsharded).

    Parameters
    ----------
    graph_data : HeteroData
        Graph holding the data nodes (``x``: latitude/longitude in radians).
    node_name : str
        Data node type.
    channels : list[int]
        Output channels to smooth (last dimension of the model output).
    num_nearest_neighbours : int
        Neighbours per node, the node itself included.
    sigma : float
        Gaussian standard deviation in radians of great-circle distance (km / 6371).
    """

    def __init__(
        self,
        graph_data: HeteroData,
        node_name: str,
        channels: list[int],
        num_nearest_neighbours: int,
        sigma: float,
    ) -> None:
        super().__init__()
        from anemoi.graphs.builders import build_smoother_subgraph
        from anemoi.graphs.projection_helpers import DEFAULT_EDGE_WEIGHT_ATTRIBUTE

        if not channels:
            msg = "OutputSmoother needs at least one channel."
            raise ValueError(msg)
        subgraph = build_smoother_subgraph(
            graph_data,
            node_name,
            {"num_nearest_neighbours": int(num_nearest_neighbours), "sigma": float(sigma)},
        )
        self.provider = ProjectionGraphProvider(
            graph=subgraph,
            edges_name=(node_name, "to", node_name),
            edge_weight_attribute=DEFAULT_EDGE_WEIGHT_ATTRIBUTE,
            row_normalize=True,
        )
        self.num_nodes = int(graph_data[node_name].num_nodes)
        self.register_buffer("channels", torch.tensor(sorted(channels), dtype=torch.long), persistent=False)
        self.projector = SparseProjector(autocast=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Smooth the selected channels of ``x`` ``(..., grid, vars)``; the grid must be complete."""
        if x.shape[-2] != self.num_nodes:
            msg = (
                f"OutputSmoother needs the full grid ({self.num_nodes} nodes), got {x.shape[-2]}: "
                "output smoothing does not support a grid-sharded model output."
            )
            raise ValueError(msg)
        channels = self.channels.to(x.device)
        selected = x.index_select(-1, channels)
        matrix = self.provider.get_edges(device=x.device)
        smoothed = self.projector(selected.float(), matrix.float()).to(x.dtype)
        return x.index_copy(-1, channels, smoothed)
