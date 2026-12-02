# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import time
from abc import ABC
from abc import abstractmethod

import torch
from torch_geometric.data import HeteroData
from torch_geometric.data.storage import NodeStorage

from anemoi.graphs.utils import concat_edges
from anemoi.graphs.utils import get_distributed_device

LOGGER = logging.getLogger(__name__)


class BaseEdgeConnectionBuilder(ABC):
    """Base class for edge connection builders.

    An edge connection builder only computes the ``edge_index`` between two sets of nodes. The
    edge attributes are computed by the :class:`~anemoi.graphs.edges.EdgeBuilder` wrapping it.
    """

    def __init__(
        self,
        source_name: str,
        target_name: str,
        source_mask_attr_name: str | None = None,
        target_mask_attr_name: str | None = None,
    ):
        self.source_name = source_name
        self.target_name = target_name
        self.source_mask_attr_name = source_mask_attr_name
        self.target_mask_attr_name = target_mask_attr_name
        self.device = get_distributed_device()

    @property
    def name(self) -> tuple[str, str, str]:
        """Name of the edges, as ``(source_name, "to", target_name)``."""
        return self.source_name, "to", self.target_name

    @abstractmethod
    def compute_edge_index(self, source_nodes: NodeStorage, target_nodes: NodeStorage) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def compute_edge_index_from_coords(
        self, source_coords: torch.Tensor, target_coords: torch.Tensor
    ) -> torch.Tensor: ...

    def prepare_node_data(self, graph: HeteroData) -> tuple[NodeStorage, NodeStorage]:
        """Prepare node information and get source and target nodes."""
        return graph[self.source_name], graph[self.target_name]

    def get_edge_index(self, graph: HeteroData) -> torch.Tensor:
        """Get the edge index."""
        source_nodes, target_nodes = self.prepare_node_data(graph)
        edge_index = self.compute_edge_index(source_nodes, target_nodes)
        return edge_index.to(dtype=torch.int32, device=self.device)

    def register_edges(self, graph: HeteroData) -> None:
        """Register edges in the graph in-place.

        Parameters
        ----------
        graph : HeteroData
            The graph to register the edges.
        """
        edge_index = self.get_edge_index(graph)
        edge_type = type(self).__name__

        if "edge_index" in graph[self.name]:
            # Expand current edge indices
            graph[self.name].edge_index = concat_edges(graph[self.name].edge_index, edge_index)
            if edge_type not in graph[self.name].edge_type:
                graph[self.name].edge_type = graph[self.name].edge_type + "," + edge_type
            return

        # Register new edge indices
        graph[self.name].edge_index = edge_index
        graph[self.name].edge_type = edge_type

    def update_graph(self, graph: HeteroData) -> HeteroData:
        """Update the graph with the edge connections in-place.

        Edge attributes are not computed here: they are computed by the edge builder, which may
        combine several edge connection builders (see ``anemoi.graphs.edges.EdgeBuilder``).

        Parameters
        ----------
        graph : HeteroData
            The graph.

        Returns
        -------
        HeteroData
            The graph with the edge connections.
        """
        t0 = time.time()
        self.register_edges(graph)
        t1 = time.time()
        LOGGER.debug("Time to register edge indices (%s): %.2f s", self.__class__.__name__, t1 - t0)
        return graph
