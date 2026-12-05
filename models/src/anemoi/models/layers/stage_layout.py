# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The stages of a ``StagedBackwardMapper``, read and checked once for the layer and the model."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hydra.utils import get_class

TARGET = "target"
"The ``nodes`` value of a mapper that maps onto the dataset being decoded."


@dataclass(frozen=True)
class DecoderStage:
    """One stage of a staged decoder for one target dataset, with the node sets it reads and writes."""

    index: int
    kind: str  # "processor" or "mapper"
    src: str
    dst: str
    maps_onto_target: bool = False

    @property
    def edges_key(self) -> str:
        """Name of the stage's edge provider: the node set it stays on, or ``<src>_to_<dst>``."""
        return self.src if self.src == self.dst else f"{self.src}_to_{self.dst}"


@dataclass(frozen=True, eq=False)
class StageLayout:
    """A staged decoder's stages: what each one is and which node set each mapper maps onto.

    Each stage is ``{"processor": ...}`` or ``{"mapper": ..., "nodes": ...}``. The chain starts on the hidden mesh,
    reaches ``target`` through one mapper (``target_stage``) and stays on the target nodes from then on.
    """

    configs: tuple[Any, ...]
    "Each stage's processor or mapper settings."
    kinds: tuple[str, ...]
    '``"processor"`` or ``"mapper"`` for each stage.'
    nodes: tuple[str | None, ...]
    "Each mapper's ``nodes``; ``None`` for processors."
    target_stage: int
    "Index of the mapper onto the target nodes."

    @classmethod
    def from_config(cls, stages: Sequence[Mapping]) -> StageLayout:
        """Read and check a ``stages`` list."""
        if not stages:
            raise ValueError("A StagedBackwardMapper needs at least one stage.")
        kinds = tuple(_stage_kind(stage, index) for index, stage in enumerate(stages))
        nodes = tuple(stage.get("nodes") if kind == "mapper" else None for stage, kind in zip(stages, kinds))
        configs = tuple(stage[kind] for stage, kind in zip(stages, kinds))
        target_indices = [index for index, name in enumerate(nodes) if name == TARGET]
        if not target_indices:
            raise ValueError(f"A StagedBackwardMapper needs a mapper with nodes: {TARGET}.")
        target_stage = target_indices[0]
        leaving = [index for index, name in enumerate(nodes) if index > target_stage and name not in (None, TARGET)]
        if leaving:
            raise ValueError(
                f"Stage {leaving[0]} maps onto {nodes[leaving[0]]!r} after the chain reached the target nodes; "
                f"once on the target nodes, every later mapper must use nodes: {TARGET}."
            )
        layout = cls(configs=configs, kinds=kinds, nodes=nodes, target_stage=target_stage)
        for index in layout.mapper_indices[:-1]:
            if configs[index].get("initialise_data_extractor_zero", False):
                raise ValueError(
                    f"Stage {index} sets initialise_data_extractor_zero, which only the last mapper may set: it "
                    "zeroes the layer that makes the predictions."
                )
        return layout

    @property
    def mapper_indices(self) -> list[int]:
        return [index for index, kind in enumerate(self.kinds) if kind == "mapper"]

    @property
    def ends_with_mapper(self) -> bool:
        """Whether the last mapper makes the predictions; otherwise a head after the last processor does."""
        return self.kinds[-1] == "mapper"

    @property
    def node_sets(self) -> list[str]:
        """Named node sets the mappers map onto, in order and without ``target``."""
        return list(dict.fromkeys(name for name in self.nodes if name not in (None, TARGET)))

    @property
    def target_mapper_config(self) -> Any:
        """Settings of the mapper onto the target nodes."""
        return self.configs[self.target_stage]

    def reads_edges(self, index: int) -> bool:
        """Whether the layer of stage ``index`` reads edges (its class sets ``uses_edges``)."""
        return getattr(get_class(self.configs[index]["_target_"]), "uses_edges", False)

    @property
    def target_mapper_reads_edges(self) -> bool:
        return self.reads_edges(self.target_stage)

    def check_node_sets(self, target_datasets: Sequence[str]) -> None:
        """Refuse named node sets that are datasets this decoder decodes; those are reached with ``target``."""
        own = [name for name in self.node_sets if name in target_datasets]
        if own:
            raise ValueError(
                f"The stages map onto {own}, which this decoder decodes; use nodes: {TARGET} to map onto the "
                "dataset being decoded."
            )

    def route(self, hidden_name: str, dataset_name: str) -> list[DecoderStage]:
        """Follow the stages from ``hidden_name`` to ``dataset_name``."""
        stages, current = [], hidden_name
        for index, (kind, name) in enumerate(zip(self.kinds, self.nodes)):
            if kind == "processor":
                stages.append(DecoderStage(index, kind, current, current))
                continue
            dst = dataset_name if name == TARGET else name
            stages.append(DecoderStage(index, kind, current, dst, maps_onto_target=index == self.target_stage))
            current = dst
        return stages


def _stage_kind(stage: Mapping, index: int) -> str:
    """Return ``"processor"`` or ``"mapper"`` for one entry of the stages."""
    has_processor, has_mapper = "processor" in stage, "mapper" in stage
    if has_processor == has_mapper:
        raise ValueError(f"Stage {index} must set exactly one of 'processor' and 'mapper', got {sorted(stage)}.")
    if has_mapper and not stage.get("nodes"):
        raise ValueError(f"Stage {index} is a mapper and needs 'nodes': a node set of the graph or '{TARGET}'.")
    if has_processor and "nodes" in stage:
        raise ValueError(f"Stage {index} is a processor, which runs on the nodes it is given and takes no 'nodes'.")
    return "mapper" if has_mapper else "processor"
