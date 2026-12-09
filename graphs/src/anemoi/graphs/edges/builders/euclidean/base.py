# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from abc import ABC
from abc import abstractmethod

import numpy as np
import torch
from torch_geometric.data.storage import NodeStorage

from anemoi.graphs.edges.builders.base import BaseEdgeConnectionBuilder
from anemoi.graphs.edges.builders.masking import NodeMaskingMixin
from anemoi.graphs.utils import PYG_INSTRUCTIONS
from anemoi.graphs.utils import cuda_device_of
from anemoi.graphs.utils import is_pyg_lib_available

LOGGER = logging.getLogger(__name__)


class BaseDistanceEdgeConnectionBuilder(BaseEdgeConnectionBuilder, NodeMaskingMixin, ABC):
    """Base class for edge connection builders based on distance.

    Attributes
    ----------
    reversed_search : bool, optional
        Whether the neighbour search runs from the source nodes rather than from the target nodes. Default is False.
    backend : str
        The backend to use for computing edges, one of ``BACKENDS``. "auto" will choose pyg-lib if available,
        otherwise sklearn. Subclasses that implement :meth:`_compute_edge_index_lookup` also accept "lookup".
    """

    reversed_search: bool = False
    BACKENDS: tuple[str, ...] = ("auto", "sklearn")

    def __init__(
        self,
        source_name: str,
        target_name: str,
        source_mask_attr_name: str | None = None,
        target_mask_attr_name: str | None = None,
        backend: str = "auto",
    ):
        assert backend in self.BACKENDS, f"Backend must be one of {self.BACKENDS}, got {backend!r}."
        self.backend = backend
        super().__init__(
            source_name=source_name,
            target_name=target_name,
            source_mask_attr_name=source_mask_attr_name,
            target_mask_attr_name=target_mask_attr_name,
        )

    def prepare_method_kwargs(self, source_coords: torch.Tensor, target_coords: torch.Tensor) -> dict:
        """Prepare keyword arguments."""
        return {}

    def _use_pyg_lib(self) -> bool:
        """Whether to compute the edges with pyg-lib or sklearn."""
        return self.backend == "auto" and is_pyg_lib_available()

    @abstractmethod
    def _compute_edge_index_pyg(
        self, source_coords: torch.Tensor, target_coords: torch.Tensor, skip_flip: bool = False, **kwargs
    ) -> torch.Tensor: ...

    def _compute_edge_index_lookup(
        self, source_coords: torch.Tensor, target_coords: torch.Tensor, skip_flip: bool = False, **kwargs
    ) -> torch.Tensor:
        """Edge index from the lookup-table search (``backend="lookup"``), for the builders that support it."""
        raise NotImplementedError(f"{self.__class__.__name__} has no lookup backend.")

    @abstractmethod
    def _compute_adj_matrix_sklearn(
        self, source_coords: torch.Tensor, target_coords: torch.Tensor, **kwargs
    ) -> np.ndarray: ...

    def compute_edge_index_from_coords(
        self, source_coords: torch.Tensor, target_coords: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """Compute edge index with the selected backend: lookup, pyg-lib (if available) or sklearn.

        This is the entry point for both :meth:`compute_edge_index` at graph-build time and
        ``anemoi.models.layers.graph_provider.DynamicGraphProvider`` at runtime, which passes the
        per-batch coordinates and no keyword arguments.

        Parameters
        ----------
        source_coords : torch.Tensor
            Coordinates of source nodes of shape (num_source_nodes, 3) in unit sphere.
        target_coords : torch.Tensor
            Coordinates of target nodes of shape (num_target_nodes, 3) in unit sphere.
        **kwargs
            Keyword arguments for the backends, overriding those from :meth:`prepare_method_kwargs`.

        Returns
        -------
        torch.Tensor
            Edge index tensor of shape (2, num_edges).
        """
        # guard against empty node sets (an obs dataset window with no points in this batch)
        # short-circuit to an empty (2, 0) edge index
        if source_coords.shape[0] == 0 or target_coords.shape[0] == 0:
            return torch.empty((2, 0), dtype=torch.long, device=source_coords.device)

        # Resolve before the swap below: prepare_method_kwargs must see the real source/target, as
        # ReversedCutOffEdges derives its radius from the source nodes.
        kwargs = self.prepare_method_kwargs(source_coords, target_coords) | kwargs

        skip_flip = self.reversed_search
        if skip_flip:
            source_coords, target_coords = target_coords, source_coords

        if self.backend == "lookup":
            # the lookup query is a Triton kernel on CUDA, which, like pyg-lib, needs the device guard
            with cuda_device_of(source_coords.device):
                return self._compute_edge_index_lookup(source_coords, target_coords, skip_flip=skip_flip, **kwargs)

        if self._use_pyg_lib():
            # pyg-lib's kernels install no device guard of their own; see cuda_device_of.
            with cuda_device_of(source_coords.device):
                edge_index = self._compute_edge_index_pyg(source_coords, target_coords, skip_flip=skip_flip, **kwargs)
        else:
            if not is_pyg_lib_available():
                LOGGER.warning(PYG_INSTRUCTIONS)
            adj_matrix = self._compute_adj_matrix_sklearn(source_coords, target_coords, **kwargs)

            # scipy stores the indices as int32; edge indices are int64, as on the pyg-lib path.
            if skip_flip:
                edge_index = torch.from_numpy(np.stack([adj_matrix.row, adj_matrix.col], axis=0).astype(np.int64))
            else:
                edge_index = torch.from_numpy(np.stack([adj_matrix.col, adj_matrix.row], axis=0).astype(np.int64))
            # sklearn runs on the CPU; return the edges on the coordinates' device, as the pyg-lib path does.
            edge_index = edge_index.to(source_coords.device)

        return edge_index

    def compute_edge_index(self, source_nodes: NodeStorage, target_nodes: NodeStorage) -> torch.Tensor:
        """Compute the edge indices.

        Parameters
        ----------
        source_nodes : NodeStorage
            The source nodes.
        target_nodes : NodeStorage
            The target nodes.

        Returns
        -------
        torch.Tensor of shape (2, num_edges)
            Indices of source and target nodes connected by an edge.
        """
        source_coords, target_coords = self.get_cartesian_node_coordinates(source_nodes, target_nodes)  # 3d coords
        edge_index = self.compute_edge_index_from_coords(source_coords, target_coords)
        edge_index = self.undo_masking_edge_index(edge_index, source_nodes, target_nodes)
        return edge_index
