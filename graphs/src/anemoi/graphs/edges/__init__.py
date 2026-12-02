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

from torch_geometric.data import HeteroData

from .attributes import BaseEdgeAttributeBuilder
from .attributes import Timedeltas
from .builders.base import BaseEdgeConnectionBuilder
from .builders.delaunay import SphericalDelaunayEdges
from .builders.euclidean.cutoff import CutOffEdges
from .builders.euclidean.cutoff import ReversedCutOffEdges
from .builders.euclidean.knn import KNNEdges
from .builders.euclidean.knn import MutualKNNEdges
from .builders.euclidean.knn import ReversedKNNEdges
from .builders.healpix import HEALPixMultiScaleEdges
from .builders.icon import ICONTopologicalDecoderEdges
from .builders.icon import ICONTopologicalEncoderEdges
from .builders.icon import ICONTopologicalProcessorEdges
from .builders.multi_scale import MultiScaleEdges

LOGGER = logging.getLogger(__name__)

__all__ = [
    "KNNEdges",
    "MutualKNNEdges",
    "CutOffEdges",
    "SphericalDelaunayEdges",
    "HEALPixMultiScaleEdges",
    "MultiScaleEdges",
    "ReversedCutOffEdges",
    "ReversedKNNEdges",
    "ICONTopologicalProcessorEdges",
    "ICONTopologicalEncoderEdges",
    "ICONTopologicalDecoderEdges",
    "Timedeltas",
]


class EdgeBuilder:
    """Edge builder for the edges between two sets of nodes.

    It builds the edge connections with one or more edge connection builders and then computes
    the edge attributes. The edge connections of all builders are combined first (each one can use
    a different method and different source/target masks), and the edge attributes are then
    computed once on the combined edges.

    Parameters
    ----------
    source_name : str
        Name of the source nodes.
    target_name : str
        Name of the target nodes.
    edge_builders : list[BaseEdgeConnectionBuilder]
        Edge connection builders whose edge connections are combined. All of them must connect
        ``source_name`` to ``target_name``.
    attributes : list[BaseEdgeAttributeBuilder], optional
        Attributes computed on the combined edges. Their names must be unique.
    """

    def __init__(
        self,
        source_name: str,
        target_name: str,
        edge_builders: list[BaseEdgeConnectionBuilder],
        attributes: list[BaseEdgeAttributeBuilder] | None = None,
    ) -> None:
        self.source_name = source_name
        self.target_name = target_name
        self.edge_builders = edge_builders
        self.attributes = attributes or []

        if not self.edge_builders:
            raise ValueError(f"No edge builders given for the edges {self.name}.")

        for edge_builder in self.edge_builders:
            if edge_builder.name != self.name:
                raise ValueError(
                    f"{type(edge_builder).__name__} builds the edges {edge_builder.name}, "
                    f"but it is part of the edges {self.name}."
                )

        attribute_names = [attribute.name for attribute in self.attributes]
        duplicated_names = sorted({name for name in attribute_names if attribute_names.count(name) > 1})
        if duplicated_names:
            raise ValueError(f"Duplicated edge attribute names for the edges {self.name}: {duplicated_names}.")

    @property
    def name(self) -> tuple[str, str, str]:
        """Name of the edges, as ``(source_name, "to", target_name)``."""
        return self.source_name, "to", self.target_name

    def register_edges(self, graph: HeteroData) -> None:
        """Register the edge connections of all the edge connection builders in the graph in-place."""
        for edge_builder in self.edge_builders:
            edge_builder.register_edges(graph)

    def register_attributes(self, graph: HeteroData) -> None:
        """Register the edge attributes on the combined edge connections in-place."""
        edge_index = graph[self.name].edge_index
        nodes = (graph[self.source_name], graph[self.target_name])
        for attribute in self.attributes:
            graph[self.name][attribute.name] = attribute(x=nodes, edge_index=edge_index)

    def update_graph(self, graph: HeteroData) -> None:
        """Update the graph with the edge connections and their attributes in-place.

        Parameters
        ----------
        graph : HeteroData
            The graph.
        """
        t0 = time.time()
        self.register_edges(graph)
        t1 = time.time()
        LOGGER.debug("Time to register edge indices (%s): %.2f s", self.name, t1 - t0)

        if self.attributes:
            self.register_attributes(graph)
            LOGGER.debug("Time to register edge attributes (%s): %.2f s", self.name, time.time() - t1)
