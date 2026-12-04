# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import logging

import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial import QhullError
from torch_geometric.data.storage import NodeStorage

from anemoi.graphs.edges.builders.base import BaseEdgeConnectionBuilder
from anemoi.graphs.generate.transforms import latlon_rad_to_cartesian_np

LOGGER = logging.getLogger(__name__)


class SphericalDelaunayEdges(BaseEdgeConnectionBuilder):
    """Same-level mesh edges from a spherical Delaunay triangulation.

    Intended for node sets without a regular structure, such as
    :class:`~anemoi.graphs.nodes.KMeansClusteredNodes`. To drop the edges that
    cross land, follow this builder with the ``RemoveEdgesCrossingArea``
    post-processor; to drop the longest edges, use ``RestrictEdgeLength``.

    This builder is not meant for global, regularly structured node sets. There,
    the resulting connectivity is close to what ``KNNEdges`` or ``CutOffEdges``
    already give, at a noticeably higher computational cost. It pays off for
    irregular domains (ocean, land-only, regional masks) as described in Holmberg
    et al., "Njord: A Probabilistic Graph Neural Network for Ensemble Ocean
    Forecasting".

    The triangulation always covers the whole node set. Each triangle side gives
    an edge in each direction, and the masks then filter the directed edges: an
    edge is kept if it starts at a node in the source mask and ends at a node in
    the target mask. The two masks can differ, and can even be disjoint.

    Parameters
    ----------
    source_name : str
        The name of the source nodes.
    target_name : str
        The name of the target nodes. Must match `source_name`.
    source_mask_attr_name : str | None
        The name of the mask attribute that the edges must start at.
    target_mask_attr_name : str | None
        The name of the mask attribute that the edges must end at.
    """

    def __init__(
        self,
        source_name: str,
        target_name: str,
        source_mask_attr_name: str | None = None,
        target_mask_attr_name: str | None = None,
    ) -> None:
        if source_name != target_name:
            raise ValueError(
                f"{self.__class__.__name__} connects nodes within a single set (got "
                f"'{source_name}' -> '{target_name}'). Use KNNEdges/CutOffEdges "
                f"between sets."
            )

        super().__init__(source_name, target_name, source_mask_attr_name, target_mask_attr_name)

    def compute_edge_index_from_coords(self, source_coords: torch.Tensor, target_coords: torch.Tensor) -> torch.Tensor:
        """Compute the edge index directly from the coordinates of the nodes.

        Raises
        ------
        NotImplementedError
            This builder does not support computing edge index directly from coordinates.
        """
        raise NotImplementedError(
            f"{type(self).__name__} doesn't support computing edge index directly from its coordinates."
        )

    @staticmethod
    def _get_delaunay_pairs(xyz: np.ndarray) -> np.ndarray:
        """Unique undirected edges of the spherical Delaunay triangulation."""
        if len(xyz) < 4:
            raise ValueError(
                f"A spherical Delaunay triangulation needs at least 4 nodes, got {len(xyz)}. "
                f"Use a finer node set, or KNNEdges/CutOffEdges."
            )

        try:
            hull = ConvexHull(xyz)
        except QhullError as e:
            raise ValueError(
                "The spherical Delaunay triangulation failed on a degenerate node set "
                "(the nodes are coplanar, or too close to each other). Use a node set "
                "spanning more than a great circle, or KNNEdges/CutOffEdges."
            ) from e

        # Facet planes satisfy n.x + offset <= 0 inside the hull. Real spherical
        # Delaunay triangles have the origin inside (offset < 0). For a regional
        # domain (a cap smaller than a hemisphere) the hull also has flat "lid"
        # facets with the origin outside. They span the domain, so drop them.
        simplices = hull.simplices[hull.equations[:, -1] < -1e-9]
        pairs = np.concatenate([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [2, 0]]])

        return np.unique(np.sort(pairs, axis=1), axis=0)

    def compute_edge_index(self, source_nodes: NodeStorage, target_nodes: NodeStorage) -> torch.Tensor:
        """Compute the edge indices based on Delaunay triangulation of the given nodes.

        The whole node set is triangulated, and the directed edges are then filtered
        with the source and target masks.
        """
        xyz = latlon_rad_to_cartesian_np(source_nodes.x.detach().cpu().numpy().astype(np.float64))

        pairs = self._get_delaunay_pairs(xyz)

        # Edges are directed in anemoi. Add both directions.
        edge_index = np.concatenate([pairs.T, pairs[:, ::-1].T], axis=1)

        keep = np.ones(edge_index.shape[1], dtype=bool)
        if self.source_mask_attr_name is not None:
            keep &= source_nodes[self.source_mask_attr_name].squeeze(-1).cpu().numpy()[edge_index[0]]
        if self.target_mask_attr_name is not None:
            keep &= target_nodes[self.target_mask_attr_name].squeeze(-1).cpu().numpy()[edge_index[1]]

        return torch.from_numpy(np.ascontiguousarray(edge_index[:, keep]))
