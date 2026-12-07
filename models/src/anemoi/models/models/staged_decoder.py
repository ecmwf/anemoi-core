# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Model-side support for staged decoders (``StagedBackwardMapper``): node sets, routes and edges."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from anemoi.models.layers.graph_provider import BaseGraphProvider
from anemoi.models.layers.graph_provider import DynamicGraphProvider
from anemoi.models.layers.graph_provider import NoOpGraphProvider
from anemoi.models.layers.graph_provider import build_graph_provider
from anemoi.models.layers.graph_provider import check_layer_edges
from anemoi.models.layers.stage_layout import DecoderStage
from anemoi.models.layers.stage_layout import StageLayout

if TYPE_CHECKING:
    from torch.distributed.distributed_c10d import ProcessGroup
    from torch_geometric.data import HeteroData

    from anemoi.models.distributed.shapes import ShardSizes
    from anemoi.models.layers.mapper import StagedBackwardMapper
    from anemoi.utils.config import DotDict


def staged_decoder_layouts(decoders_config: DotDict) -> dict[str, StageLayout]:
    """Read the stages of every staged decoder, by decoder name; the other decoders are left out."""
    return {
        name: StageLayout.from_config(config.mapper.stages)
        for name, config in decoders_config.items()
        if "stages" in config.mapper
    }


def staged_decoder_node_sets(decoders_config: DotDict, static_node_sets: Iterable[str]) -> dict[str, list[str]]:
    """Check the stages of every staged decoder and return the named node sets each one maps onto.

    A named node set must be a static node set of the graph, and must not be a dataset the decoder decodes.
    """
    static_node_sets = set(static_node_sets)
    node_sets = {}
    for name, layout in staged_decoder_layouts(decoders_config).items():
        layout.check_node_sets(decoders_config[name].target_datasets)
        missing = [node_set for node_set in layout.node_sets if node_set not in static_node_sets]
        if missing:
            raise ValueError(
                f"Decoder '{name}' maps onto {missing}, which are not static node sets of the graph. A named node "
                "set must have fixed nodes: a mesh without data, a gridded dataset or a hidden mesh, listed under "
                "the graph's nodes."
            )
        node_sets[name] = layout.node_sets
    return node_sets


class StagedDecoderEdges(torch.nn.ModuleDict):
    """Routes and edge providers of one staged decoder, for every dataset it decodes.

    ``routes`` follows the stages of each dataset from its hidden mesh to its nodes. Every stage apart from the mapper
    onto the target nodes gets a provider here, keyed by the stage's index and then by the node sets it connects
    (``DecoderStage.edges_key``); datasets that run a stage on the same node sets share it. A stage whose layer reads
    no edges gets an empty provider, whatever edges the graph has between its node sets. The mapper onto the target
    nodes keeps its provider in the model's ``decoder_graph_provider``.
    """

    def __init__(
        self,
        layout: StageLayout,
        routes: dict[str, list[DecoderStage]],
        static_graph: HeteroData,
        dynamic_graph_config: DotDict,
    ) -> None:
        super().__init__()
        self.routes = routes
        self.num_stages = len(layout.kinds)
        for stages in routes.values():
            for stage in stages:
                if stage.maps_onto_target:
                    continue  # its edges are in the model's decoder_graph_provider
                key = str(stage.index)
                if key not in self:
                    self[key] = torch.nn.ModuleDict()
                # Datasets that run this stage on the same node sets share one provider.
                if stage.edges_key not in self[key]:
                    self[key][stage.edges_key] = (
                        build_graph_provider(
                            stage.src, stage.dst, layout.configs[stage.index], static_graph, dynamic_graph_config
                        )
                        if layout.reads_edges(stage.index)
                        else NoOpGraphProvider()
                    )

    def target_source(self, dataset_name: str) -> str:
        """The node set the decoder maps onto the nodes of ``dataset_name`` from."""
        return next(stage.src for stage in self.routes[dataset_name] if stage.maps_onto_target)

    def stage_providers(self, index: int) -> list[BaseGraphProvider]:
        """The providers of stage ``index``; empty for the mapper onto the target nodes."""
        return list(self[str(index)].values()) if str(index) in self else []

    def edge_dims(self) -> list[int]:
        """Number of features per edge of each stage; zero for stages without edges and for the mapper onto the target.

        Only the providers that hand out edges count: a stage whose edges are missing between some of its node sets
        is refused later, by ``check_stage_layers``, with an error that names them.
        """
        edge_dims = []
        for index in range(self.num_stages):
            dims = {
                provider.edge_dim
                for provider in self.stage_providers(index)
                if not isinstance(provider, NoOpGraphProvider)
            }
            if len(dims) > 1:
                raise ValueError(
                    f"Stage {index} runs on node sets whose edges carry different numbers of edge features "
                    f"{sorted(dims)}; give their edge sets the same attributes."
                )
            edge_dims.append(dims.pop() if dims else 0)
        return edge_dims

    def check_stage_layers(
        self,
        decoder_name: str,
        decoder: StagedBackwardMapper,
        target_providers: Mapping[str, BaseGraphProvider],
        tabular_datasets: Collection[str],
    ) -> None:
        """Check that each stage has the edges and the nodes its layer needs.

        A layer that reads edges needs them in the graph, and a layer that needs one fixed edge set gets a single
        static one. A layer that keeps its nodes (the point-wise mapper) stays on one node set. A layer whose
        attention needs the same number of rows in every sample does not run on a tabular dataset's nodes.
        ``target_providers`` holds the providers of the mappers onto the target nodes, by dataset;
        ``tabular_datasets`` names the datasets whose nodes change from sample to sample.
        """
        for dataset_name, stages in self.routes.items():
            for stage in stages:
                layer = decoder.stages[stage.index]
                if stage.maps_onto_target:
                    provider, providers = target_providers[dataset_name], [target_providers[dataset_name]]
                else:
                    provider, providers = self[str(stage.index)][stage.edges_key], self.stage_providers(stage.index)
                check_layer_edges(
                    layer, provider, f"Stage {stage.index} of decoder '{decoder_name}'", stage.src, stage.dst
                )
                label = f"Stage {stage.index} of decoder '{decoder_name}' is a {type(layer).__name__}"
                if getattr(layer, "needs_fixed_edges", False) and (
                    len(providers) > 1 or isinstance(provider, DynamicGraphProvider)
                ):
                    raise NotImplementedError(
                        f"{label}, which needs one fixed edge set: run it on static nodes shared by all datasets "
                        "of the decoder, or on the target nodes of a decoder with a single gridded dataset."
                    )
                if getattr(layer, "keeps_nodes", False) and stage.src != stage.dst:
                    raise ValueError(
                        f"{label}, which keeps the nodes it is given, but maps from {stage.src!r} to "
                        f"{stage.dst!r}; use it on one node set only, to change the width."
                    )
                if getattr(layer, "needs_equal_rows_per_sample", False) and stage.dst in tabular_datasets:
                    raise ValueError(
                        f"{label}, whose attention needs the same number of rows in every sample, but runs on "
                        f"{stage.dst!r}, a tabular dataset whose number of observations varies between samples; "
                        "use a graph or point-wise layer there."
                    )

    def stage_edges(
        self,
        dataset_name: str,
        *,
        coordinates: Callable[[str], Tensor],
        target_coords: Tensor,
        data_timedeltas: Tensor | None,
        data_batch_sizes: tuple[int, ...] | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        model_comm_group: ProcessGroup | None = None,
    ) -> dict[int, tuple[Tensor, Tensor, ShardSizes]]:
        """Edges of every stage of ``dataset_name`` apart from the mapper onto the target nodes, for this batch.

        ``coordinates`` gives the coordinates of a static node set on ``device``. Stages after the mapper onto the
        target nodes connect target nodes with each other and use the batch's target coordinates, time offsets and
        batch sizes. Edge features are cast to ``dtype``.
        """
        edges = {}
        for stage in self.routes[dataset_name]:
            if stage.maps_onto_target:
                continue
            provider = self[str(stage.index)][stage.edges_key]
            if stage.src == dataset_name:
                get_edges_kwargs = {
                    "src_coords": target_coords,
                    "dst_coords": target_coords,
                    "src_timedeltas": data_timedeltas,
                    "dst_timedeltas": data_timedeltas,
                }
                if data_batch_sizes is not None:
                    get_edges_kwargs |= {"src_batch_sizes": data_batch_sizes, "dst_batch_sizes": data_batch_sizes}
            else:
                get_edges_kwargs = {"src_coords": coordinates(stage.src), "dst_coords": coordinates(stage.dst)}
            edge_attr, edge_index, edge_shard_sizes = provider.get_edges(
                batch_size=batch_size, model_comm_group=model_comm_group, **get_edges_kwargs
            )
            edges[stage.index] = (edge_attr.to(device=device, dtype=dtype), edge_index.to(device), edge_shard_sizes)
        return edges
