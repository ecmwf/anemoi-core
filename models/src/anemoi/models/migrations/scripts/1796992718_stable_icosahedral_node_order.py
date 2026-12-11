# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from collections.abc import MutableMapping
from typing import Any

import torch
from omegaconf import OmegaConf

from anemoi.graphs.generate.utils import get_coordinates_ordering
from anemoi.models.distributed.khop_edges import sort_edge_index_by_dst
from anemoi.models.migrations import CkptType, MigrationMetadata

LOGGER = logging.getLogger(__name__)

# DO NOT CHANGE -->
metadata = MigrationMetadata(
    versions={
        "migration": "1.0.0",
        "anemoi-models": "%NEXT_ANEMOI_MODELS_VERSION%",
    },
)
# <-- END DO NOT CHANGE

# The node builders that sort their nodes with ``get_coordinates_ordering``.
_SORTED_NODE_TYPES = {"TriNodes", "HexNodes", "LimitedAreaTriNodes", "LimitedAreaHexNodes", "StretchedTriNodes"}

# The state dicts of a checkpoint. A checkpoint with weight averaging has two.
_STATE_DICT_KEYS = ("state_dict", "current_model_state")


def _node_permutations(ckpt: CkptType, graph: Any) -> dict[str, torch.Tensor]:
    """Get the new node order of each node set that must change.

    The new order is the stable sort of ``get_coordinates_ordering``. The stable sort gives one
    order for a set of coordinates, thus the coordinates in the graph are sufficient to find it.

    Returns
    -------
    dict[str, torch.Tensor]
        For each node set that changes, the old index of each node in the new order.
    """
    config = ckpt["hyper_parameters"].get("config")
    permutations = {}
    for name in graph.node_types:
        store = graph[name]
        if store.get("node_type") not in _SORTED_NODE_TYPES or "x" not in store:
            continue
        builder = OmegaConf.select(config, f"graph.nodes.{name}.node_builder") if config is not None else None
        if builder is not None and builder.get("ordering", "latlon") != "latlon":
            continue
        new_to_old = torch.from_numpy(get_coordinates_ordering(store.x.double().cpu().numpy()).copy()).long()
        if torch.equal(new_to_old, torch.arange(new_to_old.numel())):
            continue
        permutations[name] = new_to_old
    return permutations


def _inverse(permutation: torch.Tensor) -> torch.Tensor:
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel())
    return inverse


def _permute_graph(graph: Any, permutations: dict[str, torch.Tensor]) -> dict[tuple, torch.Tensor]:
    """Put the nodes of the graph in the new order and change the edge indices to agree.

    The edges stay in their order. A ``StaticGraphProvider`` sorts the edges by destination
    node, thus the trainable edge tensors must change their order.

    Returns
    -------
    dict[tuple, torch.Tensor]
        For each edge set that changes, the old position of each trainable edge parameter in
        the new order.
    """
    edge_permutations = {}
    for edge_type in graph.edge_types:
        src, _, dst = edge_type
        if src not in permutations and dst not in permutations:
            continue
        store = graph[edge_type]
        dst_size = graph[dst].num_nodes
        old_edge_index = store.edge_index
        _, old_sort = sort_edge_index_by_dst(old_edge_index, max_value=dst_size)

        new_edge_index = old_edge_index.clone()
        for row, name in ((0, src), (1, dst)):
            if name in permutations:
                new_edge_index[row] = _inverse(permutations[name])[old_edge_index[row]]
        _, new_sort = sort_edge_index_by_dst(new_edge_index, max_value=dst_size)

        store.edge_index = new_edge_index
        edge_permutations[edge_type] = _inverse(old_sort)[new_sort]

    for name, new_to_old in permutations.items():
        store = graph[name]
        num_nodes = new_to_old.numel()
        for key, value in list(store.items()):
            if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == num_nodes:
                store[key] = value[new_to_old]
    return edge_permutations


def _edge_set_of(graph: Any, num_edges: int, edge_permutations: dict[tuple, torch.Tensor], key: str) -> tuple | None:
    """Find the edge set of a trainable edge tensor from its number of edges.

    Returns
    -------
    tuple or None
        The edge set that changes, or None if the tensor is not on an edge set that changes.

    Raises
    ------
    ValueError
        If more than one edge set has this number of edges and one of them changes.
    """
    candidates = [edge_type for edge_type in graph.edge_types if graph[edge_type].num_edges == num_edges]
    if not any(edge_type in edge_permutations for edge_type in candidates):
        return None
    if len(candidates) > 1:
        msg = f"Cannot find the edge set of {key}: the edge sets {candidates} have the same number of edges."
        raise ValueError(msg)
    return candidates[0]


def _tensor_permutations(
    ckpt: CkptType,
    graph: Any,
    permutations: dict[str, torch.Tensor],
    edge_permutations: dict[tuple, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Get the permutation of each state dict tensor that has one value for each node or edge."""
    tensor_permutations = {}
    for key, value in ckpt["state_dict"].items():
        if not torch.is_tensor(value) or value.dim() == 0:
            continue
        for name, new_to_old in permutations.items():
            node_keys = (f"latlons_{name}", f"trainable_tensors.{name}.trainable")
            if key.endswith(node_keys) and value.shape[0] == new_to_old.numel():
                tensor_permutations[key] = new_to_old
        if key.endswith("trainable.trainable") and "trainable_tensors." not in key:
            edge_type = _edge_set_of(graph, value.shape[0], edge_permutations, key)
            if edge_type is not None:
                tensor_permutations[key] = edge_permutations[edge_type]
    return tensor_permutations


def _permute_optimizer_states(ckpt: CkptType, tensors: dict[str, torch.Tensor], permutations: dict) -> None:
    """Put the optimizer states of the changed parameters in the new order.

    The checkpoint does not record which optimizer state is for which parameter. Thus, the
    shape of the parameter finds its state. If more than one state has this shape, the
    optimizer state of the parameter is removed, and the optimizer starts it again.
    """
    for optimizer_state in ckpt.get("optimizer_states", []):
        states = optimizer_state.get("state", {})
        for key, permutation in permutations.items():
            shape = tensors[key].shape
            matches = [
                index
                for index, state in states.items()
                if any(torch.is_tensor(value) and value.shape == shape for value in state.values())
            ]
            if len(matches) == 1:
                state = states[matches[0]]
                for name, value in state.items():
                    if torch.is_tensor(value) and value.shape == shape:
                        state[name] = value[permutation]
            elif matches:
                LOGGER.warning(
                    "More than one optimizer state has the shape %s of %s. The optimizer state of these "
                    "parameters is removed and the optimizer starts it again.",
                    tuple(shape),
                    key,
                )
                for index in matches:
                    states.pop(index)


def migrate(ckpt: CkptType) -> CkptType:
    """Put the icosahedral nodes of a checkpoint in the stable node order.

    Before this migration, ``get_coordinates_ordering`` used an unstable sort. Many icosahedral
    nodes have the same latitude, thus the node order was different on different numpy builds
    and CPUs. The sort is now stable. This migration puts the nodes of the stored graph in the
    new order, and changes these items to agree:

    - the edge indices of the stored graph (``hyper_parameters["graph_data"]``),
    - the node coordinate buffers (``latlons_<nodes>``) and the trainable node tensors,
    - the trainable edge tensors of the graph providers,
    - the optimizer states of the trainable tensors.

    A checkpoint without a stored graph is not changed. Only checkpoints made before
    anemoi-training 0.18.1 store the graph.

    The trainable edge tensors agree with the stored graph after the migration. If you build the
    graph again, the edge builders can give a different edge order. To use the trainable edge
    tensors, use the graph of the checkpoint.

    Parameters
    ----------
    ckpt : CkptType
        The checkpoint dict.

    Returns
    -------
    CkptType
        The migrated checkpoint dict.
    """
    hyper_parameters = ckpt.get("hyper_parameters", {})
    graph = hyper_parameters.get("graph_data") if isinstance(hyper_parameters, MutableMapping) else None
    if graph is None or "state_dict" not in ckpt:
        return ckpt

    permutations = _node_permutations(ckpt, graph)
    if not permutations:
        return ckpt
    LOGGER.info("Putting the nodes of %s in the stable icosahedral node order.", sorted(permutations))

    edge_permutations = _permute_graph(graph, permutations)
    tensor_permutations = _tensor_permutations(ckpt, graph, permutations, edge_permutations)

    for state_dict_key in _STATE_DICT_KEYS:
        state_dict = ckpt.get(state_dict_key)
        if state_dict is None:
            continue
        for key, permutation in tensor_permutations.items():
            if key in state_dict:
                state_dict[key] = state_dict[key][permutation.to(state_dict[key].device)]

    _permute_optimizer_states(ckpt, ckpt["state_dict"], tensor_permutations)
    return ckpt
