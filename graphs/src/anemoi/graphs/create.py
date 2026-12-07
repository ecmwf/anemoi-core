# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from itertools import chain
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch_geometric.data import HeteroData

from anemoi.graphs.edges import EdgeBuilder
from anemoi.graphs.nodes.builders.base import BaseNodeBuilder
from anemoi.graphs.processors.post_process import PostProcessor
from anemoi.utils.config import DotDict

LOGGER = logging.getLogger(__name__)


class GraphCreator:
    """Provides a method to create graphs

    Parameters
    ----------
    node_builders : list[BaseNodeBuilder], optional
        Builders used to create graph nodes. If omitted, an empty list is used.
    edge_builders : list[EdgeBuilder], optional
        Edge builders, each combining the edge connections of one or more edge connection
        builders and computing the edge attributes on the combined edges. If omitted, an empty list is used.
    post_processors : list[PostProcessor], optional
        Processors applied after nodes and edges have been created. If omitted,
        an empty list is used.
    """

    def __init__(
        self,
        node_builders: list[BaseNodeBuilder] | None = None,
        edge_builders: list[EdgeBuilder] | None = None,
        post_processors: list[PostProcessor] | None = None,
    ) -> None:
        self.node_builders = node_builders or []
        self.edge_builders = edge_builders or []
        self.post_processors = post_processors or []

    @classmethod
    def initialize_from_config(
        cls,
        config: str | Path | DotDict | DictConfig,
    ) -> "GraphCreator":
        """Initialise a graph creator from a configuration.

        Parameters
        ----------
        config : str | pathlib.Path | DotDict | omegaconf.DictConfig
            Configuration source. A string or path is interpreted as a path to
            a configuration file. A ``DictConfig`` is converted to a
            ``DotDict``. A ``DotDict`` is used directly.

        Returns
        -------
        GraphCreator
            A graph creator populated with node builders, edge builders, and
            post-processors parsed from the configuration.
        """
        if isinstance(config, (Path, str)):
            config = DotDict.from_file(str(config))
        elif isinstance(config, DictConfig):
            config = DotDict(config)

        node_builders = _parse_nodes(config)
        edge_builders = _parse_edges(config)
        post_processors = _parse_post_processors(config)

        return cls(
            node_builders=node_builders,
            edge_builders=edge_builders,
            post_processors=post_processors,
        )

    def update_graph(self, graph: HeteroData) -> None:
        """Update the graph.

        It iterates over the node builders and edge builders and applies them to the graph (in-place).

        Parameters
        ----------
        graph : HeteroData
            The input graph to be updated.
        """
        for node_builder in self.node_builders:
            node_builder.update_graph(graph)

        for edge_builder in self.edge_builders:
            edge_builder.update_graph(graph)

        if graph.num_nodes == 0:
            LOGGER.warning("The graph that was created has no nodes.")

    def clean(self, graph: HeteroData) -> None:
        """Remove private attributes used during creation from the graph in-place.

        Parameters
        ----------
        graph : HeteroData
            Generated graph
        """
        LOGGER.info("Cleaning graph.")
        for type_name in chain(graph.node_types, graph.edge_types):
            attr_names_to_remove = [attr_name for attr_name in graph[type_name] if attr_name.startswith("_")]
            for attr_name in attr_names_to_remove:
                del graph[type_name][attr_name]
                LOGGER.info(f"{attr_name} deleted from graph.")

    def post_process(self, graph: HeteroData) -> None:
        """Allow post-processing of the resulting graph in-place.

        This method applies any post-processors to the graph,
        which can modify or enhance the graph structure or attributes.

        Parameters
        ----------
        graph : HeteroData
            The graph to be post-processed.
        """
        for processor in self.post_processors:
            processor.update_graph(graph)

    def save(self, graph: HeteroData, save_path: Path, overwrite: bool = False) -> None:
        """Save the generated graph to the output path.

        Parameters
        ----------
        graph : HeteroData
            generated graph
        save_path : Path
            location to save the graph
        overwrite : bool, optional
            whether to overwrite existing graph file, by default False
        """
        save_path = Path(save_path)

        if not save_path.exists() or overwrite:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(graph, save_path)
            LOGGER.info(f"Graph saved at {save_path}.")
        else:
            # The error is only logged for compatibility with multi-gpu training in anemoi-training.
            # Currently, distributed graph creation is not supported so we create the same graph in each gpu.
            LOGGER.error(
                f"Graph not saved because {save_path} already exists. If this occurred during a multi-process or multi-GPU run, another process likely saved it first. If you intended to recreate it, rerun with overwrite=True."
            )

    def create_graph(self, save_path: Path | None = None, overwrite: bool = False) -> HeteroData:
        """Create the graph and optionally save it to the output path.

        Parameters
        ----------
        save_path : Path, optional
            location to save the graph, by default None
        overwrite : bool, optional
            whether to overwrite existing graph file, by default False

        Returns
        -------
        HeteroData
            created graph object
        """
        graph = HeteroData()
        self.update_graph(graph)
        self.clean(graph)
        self.post_process(graph)

        if save_path is None:
            LOGGER.warning("No output path specified. The graph will not be saved.")
        else:
            self.save(graph, save_path, overwrite)

        return graph


def _parse_nodes(config: DotDict) -> list[BaseNodeBuilder]:
    _nodes = []
    nodes_cfg = config.get("nodes")
    if nodes_cfg:
        for node_name, node_cfg in nodes_cfg.items():
            node_builder_cfg = node_cfg.node_builder
            attributes_cfg = node_cfg.get("attributes")

            attributes = []
            if attributes_cfg:
                for attr_name, attr_cfg in attributes_cfg.items():
                    attributes.append(instantiate(attr_cfg, name=attr_name))

            node = instantiate(node_builder_cfg, name=node_name, attributes=attributes)
            _nodes.append(node)
    return _nodes


def _parse_edges(config: DotDict) -> list[EdgeBuilder]:
    _edges = []
    edges_cfg = config.get("edges")
    if edges_cfg:
        for edge_cfg in edges_cfg:
            source_name = edge_cfg.source_name
            target_name = edge_cfg.target_name

            # Each edge connection builder can use its own method and source/target masks (set in its config).
            edge_builders = [
                instantiate(edge_builder_cfg, source_name=source_name, target_name=target_name)
                for edge_builder_cfg in edge_cfg.edge_builders
            ]

            attributes_cfg = edge_cfg.get("attributes") or {}
            attributes = [instantiate(attr_cfg, name=attr_name) for attr_name, attr_cfg in attributes_cfg.items()]

            _edges.append(EdgeBuilder(source_name, target_name, edge_builders=edge_builders, attributes=attributes))
    return _edges


def _parse_post_processors(config: DotDict) -> list[PostProcessor]:
    _post_processors = []
    post_processors_cfg = config.get("post_processors")
    if post_processors_cfg:
        for pp_cfg in post_processors_cfg:
            post_processor = instantiate(pp_cfg)
            _post_processors.append(post_processor)
    return _post_processors
