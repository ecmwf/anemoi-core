# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import numpy as np
import torch
from torch_geometric.data import HeteroData
from torch_geometric.data.storage import NodeStorage

from anemoi.graphs.edges.attributes import BaseEdgeAttributeBuilder
from anemoi.graphs.nodes.attributes.base_attributes import BaseNodeAttribute
from anemoi.graphs.nodes.builders.base import BaseNodeBuilder
from anemoi.graphs.processors.post_process import PostProcessor


class RegularLatLonNodes(BaseNodeBuilder):
    """Nodes on a regular latitude/longitude grid."""

    def __init__(self, spacing_deg: float, name: str, attributes: list | None = None) -> None:
        super().__init__(name, attributes=attributes)
        self.spacing_deg = spacing_deg

    def get_coordinates(self) -> torch.Tensor:
        lats = np.arange(-90 + self.spacing_deg / 2, 90, self.spacing_deg)
        lons = np.arange(0, 360, self.spacing_deg)
        lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
        # (num_nodes, 2) tensor in radians
        return self.reshape_coords(lat2d.ravel(), lon2d.ravel())


class AbsLatitude(BaseNodeAttribute):
    """Absolute latitude of each node, in radians."""

    def _get_raw_values(self, nodes: NodeStorage, **kwargs) -> torch.Tensor:
        return nodes.x[:, 0].abs()


class LatitudeDifference(BaseEdgeAttributeBuilder):
    """Latitude of the target node minus latitude of the source node."""

    node_attr_name = "x"  # coordinates, in radians

    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        # x_i: target nodes, x_j: source nodes (PyG convention)
        return x_i[:, 0] - x_j[:, 0]


class DropEdgeAttributes(PostProcessor):
    """Remove attributes from one edge set, for example those only needed to build the graph."""

    def __init__(self, source_name: str, target_name: str, attributes: list[str]) -> None:
        self.edges_name = (source_name, "to", target_name)
        self.attributes = attributes

    def update_graph(self, graph: HeteroData, **kwargs) -> None:
        for attr in self.attributes:
            del graph[self.edges_name][attr]
