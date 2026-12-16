# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import copy
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Union

import einops
import numpy as np
import torch
from hydra.utils import instantiate
from scipy.sparse import coo_matrix, load_npz, spmatrix
from torch import Tensor, nn
from torch.distributed.distributed_c10d import ProcessGroup
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import HeteroData
from torch_geometric.data.storage import NodeStorage
from torch_geometric.typing import Adj

from anemoi.graphs.generate.transforms import latlon_rad_to_cartesian
from anemoi.models.distributed.khop_edges import shard_edges_1hop, sort_edge_index_by_dst
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.layers.graph import TrainableTensor
from anemoi.models.layers.projection_backend import PROJECTION_BACKENDS, ProjectionBackend

LOGGER = logging.getLogger(__name__)

# Entries converted per step in csr_to_table; bounds the temporary memory.
_TABLE_BAND_ENTRIES = 2**24
# Largest padded table we build (16 GiB).
_MAX_TABLE_ENTRIES = 2**31


def csr_to_table(matrix: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Convert a CSR matrix into tables padded to the longest row.

    Returns the column indices (``int32``) and values (``float32``), both ``(rows, longest row)``,
    and the row lengths (``int32``). Padding is column 0 with weight 0.

    Parameters
    ----------
    matrix : Tensor
        Sparse CSR matrix of shape ``(rows, columns)``.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        Columns, weights and row lengths, on the device of ``matrix``.

    Raises
    ------
    ValueError
        If the table would have more than ``_MAX_TABLE_ENTRIES`` entries.
    """
    row_starts = matrix.crow_indices().to(torch.int64)
    columns = matrix.col_indices()
    values = matrix.values()
    num_rows = matrix.shape[0]
    row_lengths = row_starts.diff()
    width = max(1, int(row_lengths.max())) if num_rows else 1

    if num_rows * width > _MAX_TABLE_ENTRIES:
        raise ValueError(
            f"The projection matrix is too large for the triton backend: its {num_rows} rows padded to the "
            f"longest row of {width} entries would make a table of {num_rows * width} entries, more than "
            f"{_MAX_TABLE_ENTRIES}. Use the 'torch' backend for this matrix."
        )

    neighbours = torch.zeros(num_rows, width, dtype=torch.int32, device=columns.device)
    weights = torch.zeros(num_rows, width, dtype=torch.float32, device=values.device)
    # Scatter the entries into their slots, a band of rows at a time.
    rows_per_band = max(1, _TABLE_BAND_ENTRIES // width)
    for start in range(0, num_rows, rows_per_band):
        stop = min(num_rows, start + rows_per_band)
        first, last = int(row_starts[start]), int(row_starts[stop])
        lengths = row_lengths[start:stop]
        rows = torch.repeat_interleave(torch.arange(start, stop, device=columns.device), lengths)
        slots = torch.arange(first, last, device=columns.device) - torch.repeat_interleave(
            row_starts[start:stop], lengths
        )
        neighbours[rows, slots] = columns[first:last].to(torch.int32)
        weights[rows, slots] = values[first:last].to(torch.float32)
    return neighbours, weights, row_lengths.to(torch.int32)


def transpose_table(
    neighbours: Tensor,
    num_columns: int,
    row_lengths: Optional[Tensor] = None,
    weights: Optional[Tensor] = None,
) -> tuple[Tensor, Optional[Tensor], Tensor]:
    """Transpose a padded table: for each column, the rows that read it.

    The backward pass of a sum over the table is the same sum over its transpose. In each row of
    the result, the original rows are in increasing order, so the sums have a fixed order.

    Parameters
    ----------
    neighbours : Tensor
        Column of each entry, shape ``(rows, width)``.
    num_columns : int
        Number of columns, that is, rows of the result.
    row_lengths : Tensor, optional
        Stored entries of each row; all ``width`` entries if not given.
    weights : Tensor, optional
        Weight of each entry, shape ``(rows, width)``.

    Returns
    -------
    tuple[Tensor, Tensor | None, Tensor]
        Rows (``int32``) and weights (``float32``, or ``None`` without ``weights``), both
        ``(num_columns, longest column)`` and padded with row 0 and weight 0, and the number of
        entries of each column (``int32``). On the device of ``neighbours``.

    Raises
    ------
    ValueError
        If the result would have more than ``_MAX_TABLE_ENTRIES`` entries.
    """
    device = neighbours.device
    num_rows, width = neighbours.shape
    if row_lengths is None:
        row_lengths = torch.full((num_rows,), width, dtype=torch.int64, device=device)
    row_lengths = row_lengths.to(torch.int64)
    slots = torch.arange(width, device=device)
    rows_per_band = max(1, _TABLE_BAND_ENTRIES // max(1, width))
    bands = [slice(start, min(num_rows, start + rows_per_band)) for start in range(0, num_rows, rows_per_band)]

    def band_entries(band: slice) -> tuple[Tensor, Tensor]:
        """Mask of the stored entries of a band, and their columns, row by row."""
        stored = slots[None, :] < row_lengths[band, None]
        return stored, neighbours[band][stored].long()

    counts = torch.zeros(num_columns, dtype=torch.int64, device=device)
    for band in bands:
        counts += torch.bincount(band_entries(band)[1], minlength=num_columns)
    longest = max(1, int(counts.max())) if num_columns else 1
    if num_columns * longest > _MAX_TABLE_ENTRIES:
        raise ValueError(
            f"The transposed table is too large: its {num_columns} rows padded to the longest row of {longest} "
            f"entries would make a table of {num_columns * longest} entries, more than {_MAX_TABLE_ENTRIES}. "
            "Use the 'torch' backend."
        )

    # Less padding would save memory: index unpadded rows as start[row] + k instead of row * width + k.
    rows_t = torch.zeros(num_columns, longest, dtype=torch.int32, device=device)
    weights_t = None if weights is None else torch.zeros(num_columns, longest, dtype=torch.float32, device=device)
    filled = torch.zeros(num_columns, dtype=torch.int64, device=device)
    for band in bands:
        stored, columns = band_entries(band)
        rows = torch.arange(band.start, band.stop, device=device).repeat_interleave(row_lengths[band])
        # A stable sort keeps the rows of each column in increasing order.
        order = torch.argsort(columns, stable=True)
        columns = columns[order]
        band_counts = torch.bincount(columns, minlength=num_columns)
        first_of_column = torch.cumsum(band_counts, 0) - band_counts
        slot = filled[columns] + torch.arange(len(columns), device=device) - first_of_column[columns]
        rows_t[columns, slot] = rows[order].to(torch.int32)
        if weights is not None:
            weights_t[columns, slot] = weights[band][stored][order].to(torch.float32)
        filled += band_counts
    return rows_t, weights_t, counts.to(torch.int32)


def create_graph_provider(
    graph: Optional[HeteroData] = None,
    edge_builders: Optional[list[dict[str, dict]]] = None,
    attributes: Optional[dict[str, dict]] = None,
    edge_attribute_names: Optional[list[str]] = None,
    src_size: Optional[int] = None,
    dst_size: Optional[int] = None,
    trainable_size: int = 0,
) -> "BaseGraphProvider":
    """Factory function to create appropriate graph provider.

    Returns DynamicGraphProvider if no graph is given but edge builders are,
    StaticGraphProvider if graph has edges,
    otherwise returns NoOpGraphProvider for edge-less architectures.

    Parameters
    ----------
    graph : HeteroData, optional
        Graph containing edges (for static mode).
    edge_builders : list[dict[str, dict]], optional
        Edge builder configs (for dynamic mode).
    attributes : dict[str, dict], optional
        Edge attribute configs (for dynamic mode).
    edge_attribute_names : list[str], optional
        Edge attributes to use (for static mode).
    src_size : int, optional
        Source grid size (for static mode).
    dst_size : int, optional
        Destination grid size (for static mode).
    trainable_size : int, optional
        Trainable tensor size, by default 0.

    Returns
    -------
    BaseGraphProvider
        Appropriate graph provider instance.
    """
    if (graph == {} or graph is None) and edge_builders is not None:
        if trainable_size > 0:
            LOGGER.warning(
                "DynamicGraphProvider does not support trainable edge parameters but trainable_size=%d was provided.",
                trainable_size,
            )
        return DynamicGraphProvider(
            edge_builder_config=edge_builders,
            edge_attributes_configs=attributes,
        )
    elif graph:
        return StaticGraphProvider(
            graph=graph,
            edge_attributes=edge_attribute_names,
            src_size=src_size,
            dst_size=dst_size,
            trainable_size=trainable_size,
        )
    else:
        return NoOpGraphProvider()


def normalize_projection_edges_name(
    edges_name: tuple[str, str, str] | list[str] | None,
) -> tuple[str, str, str]:
    """Coerce a projection ``edges_name`` to the canonical PyG edge key ``(src, "to", dst)``.

    Only the explicit 3-element form is accepted; YAML yields a list, which is returned as a
    tuple (PyG's ``HeteroData`` requires a tuple key). Any other shape raises ``ValueError``.
    """
    if not (isinstance(edges_name, (list, tuple)) and len(edges_name) == 3):
        raise ValueError(f"edges_name must be a (src, 'to', dst) triple, got {edges_name!r}")
    return tuple(edges_name)


class BaseGraphProvider(nn.Module, ABC):
    """Base class for graph edge providers.

    Graph providers encapsulate the logic for supplying edge indices and attributes
    to mapper and processor layers. This allows for different strategies (static, dynamic, etc.).
    """

    @abstractmethod
    def get_edges(
        self,
        batch_size: Optional[int] = None,
        src_coords: Optional[Tensor] = None,
        dst_coords: Optional[Tensor] = None,
        src_batch_sizes: Optional[tuple[int, ...]] = None,
        dst_batch_sizes: Optional[tuple[int, ...]] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        shard_edges: bool = True,
        src_timedeltas: Optional[Tensor] = None,
        dst_timedeltas: Optional[Tensor] = None,
    ) -> Union[tuple[Tensor, Adj, Optional[ShardSizes]], Tensor]:
        """Get edge information.

        Parameters
        ----------
        batch_size : int, optional
            Number of times to expand the edge index (used by static mode).
        src_coords : Tensor, optional
            Source node coordinates (used by dynamic mode for k-NN, radius graphs, etc.).
        dst_coords : Tensor, optional
            Destination node coordinates (used by dynamic mode for k-NN, radius graphs, etc.).
        src_batch_sizes : tuple[int, ...], optional
            Number of source nodes in each variable-length batch sample.
        dst_batch_sizes : tuple[int, ...], optional
            Number of destination nodes in each variable-length batch sample.
        model_comm_group : ProcessGroup, optional
            Model communication group.
        shard_edges : bool, optional
            Whether to shard edges, by default True.
        src_timedeltas : Tensor, optional
            Per-source-node signed time offsets in seconds.
        dst_timedeltas : Tensor, optional
            Per-destination-node signed time offsets in seconds.

        Returns
        -------
        Union[tuple[Tensor, Adj, Optional[ShardSizes]], Tensor]
            For standard providers: (edge_attr, edge_index, edge_shard_sizes) tuple
            For sparse providers: sparse projection matrix.
        """
        pass

    @property
    @abstractmethod
    def edge_dim(self) -> int:
        """Return the edge dimension."""
        pass

    @property
    def is_sparse(self) -> bool:
        """Whether this provider returns sparse matrices."""
        return False


class StaticGraphProvider(BaseGraphProvider):
    """Provider for static graphs with fixed edge structure.

    This provider owns all graph-related state including edge attributes,
    edge indices, and trainable parameters.
    """

    # info on trainable layout versioning for migration:
    _TRAINABLE_LAYOUT_VERSION = 1
    _TRAINABLE_LAYOUT_VERSION_KEY = "trainable_layout_version"

    def __init__(
        self,
        graph: HeteroData,
        edge_attributes: list[str],
        src_size: int,
        dst_size: int,
        trainable_size: int,
    ) -> None:
        """Initialize StaticGraphProvider.

        Parameters
        ----------
        graph : HeteroData
            Graph containing edges
        edge_attributes : list[str]
            Edge attributes to use
        src_size : int
            Source grid size
        dst_size : int
            Destination grid size
        trainable_size : int
            Size of trainable edge parameters
        """
        super().__init__()

        assert graph, "StaticGraphProvider needs a valid graph to register edges."
        assert edge_attributes is not None, "Edge attributes must be provided"

        # sort all edge indices by dst at this stage to avoid expensive reordering operations later:
        edge_index, perm = sort_edge_index_by_dst(graph.edge_index, max_value=dst_size)
        edge_attr_tensor = torch.cat([graph[attr] for attr in edge_attributes], axis=1)
        edge_attr_tensor = edge_attr_tensor.index_select(0, perm)

        self.register_buffer("perm", perm, persistent=False)
        self.register_buffer("edge_attr", edge_attr_tensor, persistent=False)
        self.register_buffer("edge_index_base", edge_index, persistent=False)
        self.register_buffer(
            "edge_inc", torch.from_numpy(np.asarray([[src_size], [dst_size]], dtype=np.int64)), persistent=False
        )
        self.register_buffer(
            self._TRAINABLE_LAYOUT_VERSION_KEY,
            torch.tensor(self._TRAINABLE_LAYOUT_VERSION, dtype=torch.int64),
            persistent=True,
        )

        self.trainable = TrainableTensor(trainable_size=trainable_size, tensor_size=edge_attr_tensor.shape[0])

        self._edge_dim = edge_attr_tensor.shape[1] + trainable_size

    @property
    def edge_dim(self) -> int:
        """Return the edge dimension."""
        return self._edge_dim

    def _expand_edges(self, edge_index: Adj, edge_inc: Tensor, batch_size: int) -> Adj:
        """Expand edge index.

        Parameters
        ----------
        edge_index : Adj
            Edge index to start.
        edge_inc : Tensor
            Edge increment to use.
        batch_size : int
            Number of times to expand the edge index.

        Returns
        -------
        Adj
            Expanded edge index.
        """
        edge_index = torch.cat(
            [edge_index + i * edge_inc for i in range(batch_size)],
            dim=1,
        )
        return edge_index

    def _get_edges_impl(
        self,
        batch_size: int,
        shard_edges: bool,
        model_comm_group: Optional[ProcessGroup],
    ) -> tuple[Tensor, Adj, Optional[ShardSizes]]:
        """Implementation of get_edges."""
        # edge_index is expanded once per sample below, so edge_attr must be too (trainable or not)
        edge_attr = einops.repeat(self.edge_attr, "e f -> (repeat e) f", repeat=batch_size)
        edge_trainable_params = self.trainable(batch_size)
        if edge_trainable_params is not None:
            edge_attr = torch.cat([edge_attr, edge_trainable_params], dim=1)

        edge_index = self._expand_edges(self.edge_index_base, self.edge_inc, batch_size)

        if shard_edges:
            src_size, dst_size = self.edge_inc[:, 0].tolist()
            edge_attr, edge_index, edge_shard_sizes = shard_edges_1hop(
                edge_attr,
                edge_index,
                src_size * batch_size,
                dst_size * batch_size,
                model_comm_group,
            )
            return edge_attr, edge_index, edge_shard_sizes

        return edge_attr, edge_index, None

    def get_edges(
        self,
        batch_size: int,
        src_coords: Optional[Tensor] = None,
        dst_coords: Optional[Tensor] = None,
        src_batch_sizes: Optional[tuple[int, ...]] = None,
        dst_batch_sizes: Optional[tuple[int, ...]] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        shard_edges: bool = True,
        act_checkpoint: bool = True,
        src_timedeltas: Optional[Tensor] = None,
        dst_timedeltas: Optional[Tensor] = None,
    ) -> tuple[Tensor, Adj, Optional[ShardSizes]]:
        """Get edge attributes and expanded edge index for static graph.

        Parameters
        ----------
        batch_size : int
            Number of times to expand the edge index.
        src_coords : Tensor, optional
            Source node coordinates (ignored for static graphs).
        dst_coords : Tensor, optional
            Destination node coordinates (ignored for static graphs).
        src_batch_sizes : tuple[int, ...], optional
            Variable-length source sample sizes (ignored for static graphs).
        dst_batch_sizes : tuple[int, ...], optional
            Variable-length destination sample sizes (ignored for static graphs).
        model_comm_group : ProcessGroup, optional
            Model communication group.
        shard_edges : bool, optional
            Whether to shard edges, by default True.
        act_checkpoint : bool, optional
            Whether to use gradient checkpointing, by default True.
        src_timedeltas : Tensor, optional
            Source timedeltas (ignored for static graphs).
        dst_timedeltas : Tensor, optional
            Destination timedeltas (ignored for static graphs).

        Returns
        -------
        tuple[Tensor, Adj, Optional[ShardSizes]]
            Edge attributes, expanded edge index, and optional edge_shard_sizes.
            edge_shard_sizes is a list of per-rank partition sizes when shard_edges=True,
            otherwise None.
        """
        if act_checkpoint:
            return checkpoint(self._get_edges_impl, batch_size, shard_edges, model_comm_group, use_reentrant=False)
        return self._get_edges_impl(batch_size, shard_edges, model_comm_group)


class NoOpGraphProvider(BaseGraphProvider):
    """Provider for edge-less architectures (e.g., Transformers).

    Returns an empty edge set and has edge_dim=0. Used when the mapper/processor
    does not require graph structure (e.g., pure attention-based models).
    """

    def __init__(self) -> None:
        """Initialize NoOpGraphProvider."""
        super().__init__()

    @property
    def edge_dim(self) -> int:
        """Return the edge dimension (0 for no edges)."""
        return 0

    def get_edges(
        self,
        batch_size: Optional[int] = None,
        src_coords: Optional[Tensor] = None,
        dst_coords: Optional[Tensor] = None,
        src_batch_sizes: Optional[tuple[int, ...]] = None,
        dst_batch_sizes: Optional[tuple[int, ...]] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        shard_edges: bool = True,
        src_timedeltas: Optional[Tensor] = None,
        dst_timedeltas: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, None]:
        """Return an empty edge set.

        The edge tensors have no edges, so callers can move and check them like real edges.

        Parameters
        ----------
        batch_size : int, optional
            Unused.
        src_coords : Tensor, optional
            Unused.
        dst_coords : Tensor, optional
            Unused.
        src_batch_sizes : tuple[int, ...], optional
            Unused.
        dst_batch_sizes : tuple[int, ...], optional
            Unused.
        model_comm_group : ProcessGroup, optional
            Unused.
        shard_edges : bool, optional
            Unused.
        src_timedeltas : Tensor, optional
            Unused.
        dst_timedeltas : Tensor, optional
            Unused.

        Returns
        -------
        tuple[Tensor, Tensor, None]
            ``(edge_attr, edge_index, edge_shard_sizes)``: a ``(0, 0)`` float tensor, a ``(2, 0)``
            long tensor on the device of the coordinates (if given), and ``None`` (not sharded).
        """
        device = next((coords.device for coords in (src_coords, dst_coords) if coords is not None), None)
        edge_attr = torch.empty((0, self.edge_dim), device=device)
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        return edge_attr, edge_index, None


class DynamicGraphProvider(BaseGraphProvider):
    """Provider for dynamic graphs where edges are supplied at runtime.

    Does not support trainable edge parameters.

    Future implementation will support on-the-fly graph construction via build_graph()
    (e.g., k-NN graphs, radius graphs, adaptive connectivity).
    """

    def __init__(self, edge_builder_config: dict, edge_attributes_configs: dict) -> None:
        """Initialize DynamicGraphProvider.

        Parameters
        ----------
        edge_builder_config : dict
            Configuration for the edge builder
        edge_attributes_configs : dict
            Configuration for edge attributes. The edge feature dimension
            is derived from these builders by summing each builder's ndim
        """
        super().__init__()
        self.edge_builder = instantiate(edge_builder_config[0], source_name="-", target_name="-")
        self.attributes_config = {k: instantiate(v, name=k) for k, v in edge_attributes_configs.items()}
        self._edge_dim = sum(attr.ndim for attr in self.attributes_config.values())
        self._capture_request: tuple[str, str] | None = None
        self._captured_graph: HeteroData | None = None

    @property
    def edge_dim(self) -> int:
        """Return the edge dimension."""
        return self._edge_dim

    def capture_next_graph(self, source_name: str, target_name: str) -> None:
        """Arm a one-shot capture of the next complete, sorted dynamic graph."""
        if source_name == target_name:
            raise ValueError("Captured bipartite graph node names must be distinct.")
        if self._capture_request is not None or self._captured_graph is not None:
            raise RuntimeError("A dynamic graph capture is already armed or waiting to be consumed.")
        self._capture_request = (source_name, target_name)

    def consume_captured_graph(self) -> HeteroData | None:
        """Return and clear the captured graph, cancelling an unfulfilled request."""
        graph = self._captured_graph
        self._capture_request = None
        self._captured_graph = None
        return graph

    def _capture_sorted_graph(
        self,
        src_coords: Tensor,
        dst_coords: Tensor,
        src_timedeltas: Optional[Tensor],
        dst_timedeltas: Optional[Tensor],
        edge_attr: Tensor,
        edge_index: Adj,
    ) -> None:
        if self._capture_request is None:
            return

        source_name, target_name = self._capture_request
        self._capture_request = None
        edge_name = (source_name, "to", target_name)

        graph = HeteroData()
        graph[source_name].x = src_coords.detach().cpu()
        graph[target_name].x = dst_coords.detach().cpu()
        if src_timedeltas is not None:
            graph[source_name].timedeltas = src_timedeltas.detach().cpu()
        if dst_timedeltas is not None:
            graph[target_name].timedeltas = dst_timedeltas.detach().cpu()
        graph[edge_name].edge_index = edge_index.detach().cpu()

        offset = 0
        for attribute_name, attribute_builder in self.attributes_config.items():
            width = attribute_builder.ndim
            graph[edge_name][attribute_name] = edge_attr[:, offset : offset + width].detach().cpu()
            offset += width

        if offset != edge_attr.shape[1]:
            raise RuntimeError(
                f"Captured edge attribute width ({edge_attr.shape[1]}) does not match configured width ({offset}).",
            )
        self._captured_graph = graph

    def _build_single_graph(
        self,
        src_coords: Tensor,
        dst_coords: Tensor,
        src_timedeltas: Optional[Tensor] = None,
        dst_timedeltas: Optional[Tensor] = None,
    ) -> tuple[Tensor, Adj]:
        """Build one dynamic graph without batch offsets."""
        device = src_coords.device
        if src_coords.shape[0] == 0 or dst_coords.shape[0] == 0:
            edge_attr = torch.empty((0, self._edge_dim), dtype=torch.float32, device=device)
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            return edge_attr, edge_index

        # anemoi-graphs attribute builders move their inputs to the device they were built on. Here
        # the graph follows the data instead, so a model built on CPU and moved to GPU stays on GPU.
        for attribute in self.attributes_config.values():
            if hasattr(attribute, "device"):
                attribute.device = device

        source_cartesian = latlon_rad_to_cartesian(src_coords).to(dtype=torch.float32)
        target_cartesian = latlon_rad_to_cartesian(dst_coords).to(dtype=torch.float32)

        edge_index = self.edge_builder.compute_edge_index_from_coords(source_cartesian, target_cartesian)
        edge_index = edge_index.to(source_cartesian.device)

        source_nodes = NodeStorage()
        source_nodes.x = src_coords
        source_nodes.num_nodes = src_coords.shape[0]
        if src_timedeltas is not None:
            source_nodes.timedeltas = src_timedeltas

        target_nodes = NodeStorage()
        target_nodes.x = dst_coords
        target_nodes.num_nodes = dst_coords.shape[0]
        if dst_timedeltas is not None:
            target_nodes.timedeltas = dst_timedeltas

        edge_attr = torch.cat(
            [attr(x=(source_nodes, target_nodes), edge_index=edge_index) for attr in self.attributes_config.values()],
            dim=1,
        )
        edge_index = edge_index.to(edge_attr.device)

        if edge_attr.shape[1] != self._edge_dim:
            msg = (
                f"Dynamic edge attribute width ({edge_attr.shape[1]}) does not match the declared "
                f"edge_dim ({self._edge_dim}) derived from the edge-attribute builders' 'ndim'. "
                "Check that each builder's 'ndim' matches its compute() output."
            )
            raise RuntimeError(msg)

        return edge_attr, edge_index

    def build_graph(
        self,
        src_coords: Tensor,
        dst_coords: Tensor,
        src_batch_sizes: Optional[tuple[int, ...]] = None,
        dst_batch_sizes: Optional[tuple[int, ...]] = None,
        src_timedeltas: Optional[Tensor] = None,
        dst_timedeltas: Optional[Tensor] = None,
        **kwargs,
    ) -> tuple[Tensor, Adj]:
        """Build graph dynamically from source and destination nodes.

        This method will be implemented in the future to support on-the-fly
        graph construction (e.g., k-NN graphs, radius graphs, etc.).

        Parameters
        ----------
        src_coords : Tensor
            Source node features/positions.
        dst_coords : Tensor
            Destination node features/positions.
        src_batch_sizes : tuple[int, ...], optional
            Number of source nodes in each variable-length batch sample.
        dst_batch_sizes : tuple[int, ...], optional
            Number of destination nodes in each variable-length batch sample.
        src_timedeltas : Tensor, optional
            Per-source-node signed time offsets in seconds.
        dst_timedeltas : Tensor, optional
            Per-destination-node signed time offsets in seconds.
        **kwargs
            Additional parameters for graph construction algorithm.

        Returns
        -------
        tuple[Tensor, Adj]
            Edge attributes and edge index.
        """
        if src_timedeltas is not None and src_timedeltas.shape[0] != src_coords.shape[0]:
            raise ValueError("src_timedeltas must contain one value per source coordinate.")
        if dst_timedeltas is not None and dst_timedeltas.shape[0] != dst_coords.shape[0]:
            raise ValueError("dst_timedeltas must contain one value per destination coordinate.")

        if src_batch_sizes is None and dst_batch_sizes is None:
            return self._build_single_graph(src_coords, dst_coords, src_timedeltas, dst_timedeltas)
        if src_batch_sizes is None or dst_batch_sizes is None:
            raise ValueError("src_batch_sizes and dst_batch_sizes must be provided together.")
        if len(src_batch_sizes) != len(dst_batch_sizes):
            raise ValueError("src_batch_sizes and dst_batch_sizes must contain the same number of samples.")
        # Under sharding the coordinates are gathered, and so are the batch sizes
        # a block count that misses nodes would leave them without edges.
        if sum(src_batch_sizes) != src_coords.shape[0]:
            raise ValueError(
                f"src_batch_sizes sum to {sum(src_batch_sizes)}, but there are {src_coords.shape[0]} source coordinates."
            )
        if sum(dst_batch_sizes) != dst_coords.shape[0]:
            raise ValueError(
                f"dst_batch_sizes sum to {sum(dst_batch_sizes)}, but there are {dst_coords.shape[0]} destination "
                "coordinates."
            )

        edge_attrs = []
        edge_indices = []
        src_offset = 0
        dst_offset = 0
        for src_size, dst_size in zip(src_batch_sizes, dst_batch_sizes):
            edge_attr, edge_index = self._build_single_graph(
                src_coords[src_offset : src_offset + src_size],
                dst_coords[dst_offset : dst_offset + dst_size],
                None if src_timedeltas is None else src_timedeltas[src_offset : src_offset + src_size],
                None if dst_timedeltas is None else dst_timedeltas[dst_offset : dst_offset + dst_size],
            )
            edge_attrs.append(edge_attr)
            edge_indices.append(edge_index + edge_index.new_tensor([[src_offset], [dst_offset]]))
            src_offset += src_size
            dst_offset += dst_size

        return torch.cat(edge_attrs, dim=0), torch.cat(edge_indices, dim=1)

    def _get_edges_impl(
        self,
        src_coords: Tensor,
        dst_coords: Tensor,
        src_timedeltas: Optional[Tensor],
        dst_timedeltas: Optional[Tensor],
        src_batch_sizes: Optional[tuple[int, ...]],
        dst_batch_sizes: Optional[tuple[int, ...]],
        shard_edges: bool,
        model_comm_group: Optional[ProcessGroup],
    ) -> tuple[Tensor, Adj, Optional[ShardSizes]]:
        """Implementation of get_edges, separated for checkpointing."""
        # TODO(Jan): shard graph creation, gather edges, sort, shard
        edge_attr, edge_index = self.build_graph(
            src_coords,
            dst_coords,
            src_timedeltas=src_timedeltas,
            dst_timedeltas=dst_timedeltas,
            src_batch_sizes=src_batch_sizes,
            dst_batch_sizes=dst_batch_sizes,
        )
        edge_index, perm = sort_edge_index_by_dst(edge_index, max_value=dst_coords.shape[0])
        edge_attr = edge_attr.index_select(0, perm)
        self._capture_sorted_graph(
            src_coords,
            dst_coords,
            src_timedeltas,
            dst_timedeltas,
            edge_attr,
            edge_index,
        )

        if shard_edges:
            edge_attr, edge_index, edge_shard_sizes = shard_edges_1hop(
                edge_attr, edge_index, src_coords.shape[0], dst_coords.shape[0], model_comm_group
            )
            return edge_attr, edge_index, edge_shard_sizes

        return edge_attr, edge_index, None

    def get_edges(
        self,
        batch_size: Optional[int] = None,
        src_coords: Optional[Tensor] = None,
        dst_coords: Optional[Tensor] = None,
        src_batch_sizes: Optional[tuple[int, ...]] = None,
        dst_batch_sizes: Optional[tuple[int, ...]] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        shard_edges: bool = True,
        act_checkpoint: bool = True,
        src_timedeltas: Optional[Tensor] = None,
        dst_timedeltas: Optional[Tensor] = None,
    ) -> tuple[Tensor, Adj, Optional[ShardSizes]]:
        """Get dynamic edges constructed from node coordinates.

        Calls build_graph() to construct edges on-the-fly using k-NN, radius graphs, etc.

        Parameters
        ----------
        batch_size : int, optional
            Batch size (currently unused, reserved for future implementation).
        src_coords : Tensor, optional
            Source node coordinates.
        dst_coords : Tensor, optional
            Destination node coordinates.
        src_batch_sizes : tuple[int, ...], optional
            Number of source nodes in each variable-length batch sample.
        dst_batch_sizes : tuple[int, ...], optional
            Number of destination nodes in each variable-length batch sample.
        model_comm_group : ProcessGroup, optional
            Model communication group.
        shard_edges : bool, optional
            Whether to shard edges, by default True.
        act_checkpoint : bool, optional
            Whether to use gradient checkpointing, by default True.
        src_timedeltas : Tensor, optional
            Per-source-node signed time offsets in seconds.
        dst_timedeltas : Tensor, optional
            Per-destination-node signed time offsets in seconds.

        Returns
        -------
        tuple[Tensor, Adj, Optional[ShardSizes]]
            Edge attributes, edge index, and optional edge_shard_sizes.

        Raises
        ------
        ValueError
            If coordinates are not provided.
        NotImplementedError
            If build_graph() is not yet implemented.
        """
        if src_coords is None or dst_coords is None:
            raise ValueError("DynamicGraphProvider requires (src_coords, dst_coords) to construct edges.")

        if act_checkpoint:
            return checkpoint(
                self._get_edges_impl,
                src_coords,
                dst_coords,
                src_timedeltas,
                dst_timedeltas,
                src_batch_sizes,
                dst_batch_sizes,
                shard_edges,
                model_comm_group,
                use_reentrant=False,
            )
        return self._get_edges_impl(
            src_coords,
            dst_coords,
            src_timedeltas,
            dst_timedeltas,
            src_batch_sizes,
            dst_batch_sizes,
            shard_edges,
            model_comm_group,
        )


class ProjectionGraphProvider(BaseGraphProvider):
    """Provider for sparse projection matrices.

    Builds the matrix from a graph or a file and keeps only the form its backend needs:

    - ``"torch"``: CSR matrix (:meth:`get_edges`).
    - ``"triton"``: padded table (:meth:`get_table`), built once from the matrix.
    """

    def __init__(
        self,
        graph: Optional[HeteroData] = None,
        edges_name: Optional[tuple[str, str, str]] = None,
        edge_weight_attribute: Optional[str] = None,
        src_node_weight_attribute: Optional[str] = None,
        file_path: Optional[str | Path] = None,
        row_normalize: bool = False,
        edge_mask: Optional[Tensor] = None,
        backend: ProjectionBackend = "triton",
    ) -> None:
        """Initialize ProjectionGraphProvider.

        Parameters
        ----------
        graph : HeteroData, optional
            Graph containing edges for projection
        edges_name : tuple[str, str, str], optional
            Edge type identifier (src, relation, dst)
        edge_weight_attribute : str, optional
            Edge attribute name for weights
        src_node_weight_attribute : str, optional
            Source node attribute name for weights
        file_path : str | Path, optional
            Path to .npz file with projection matrix
        row_normalize : bool
            Whether to normalize weights per row (target node) so each row sums to 1
        edge_mask : Tensor, optional
            Boolean mask which selects graph edges before constructing the matrix
        backend : str
            ``"torch"`` keeps the CSR matrix, ``"triton"`` keeps the table made from it.
        """
        super().__init__()
        if backend not in PROJECTION_BACKENDS:
            raise ValueError(f"Projection backend must be one of {PROJECTION_BACKENDS}, got '{backend}'.")
        self.backend = backend
        self.projection_matrix: Optional[Tensor] = None
        self.projection_table: Optional[tuple[Tensor, Tensor, Tensor]] = None
        self.transposed_table: Optional[tuple[Tensor, Tensor, Tensor]] = None

        if (file_path is None and edges_name is None) or (file_path is not None and edges_name is not None):
            raise ValueError("Exactly one of file_path or edges_name must be provided.")

        if file_path is not None:
            if src_node_weight_attribute is not None:
                msg = f"Building ProjectionGraphProvider from file, so src_node_weight_attribute='{src_node_weight_attribute}' will be ignored."
                LOGGER.warning(msg)

            if edge_weight_attribute is not None:
                msg = f"Building ProjectionGraphProvider from file, so edge_weight_attribute='{edge_weight_attribute}' will be ignored."
                LOGGER.warning(msg)
            self._build_from_file(file_path, row_normalize)
        elif edges_name is not None:
            if graph is None:
                raise ValueError("graph must be provided when constructing a projection from edges_name.")
            self._build_from_graph(
                graph, edges_name, edge_weight_attribute, src_node_weight_attribute, edge_mask, row_normalize
            )

    def __setstate__(self, state: dict) -> None:
        """Fill in what providers pickled by older anemoi-models versions lack.

        Inference checkpoints pickle the whole model, so unpickling skips ``__init__``.
        Providers pickled before the triton backend existed hold only the CSR matrix. They
        get the torch backend, which reads that matrix, and their ``shape``.

        Parameters
        ----------
        state : dict
            The pickled ``__dict__`` of the provider.
        """
        super().__setstate__(state)
        if "backend" not in self.__dict__:
            self.backend = "torch"
            self.projection_table = None
            self.shape = tuple(self.projection_matrix.shape)
        # Providers pickled before the transposed table existed build it when it is first needed.
        self.__dict__.setdefault("transposed_table", None)

    def __deepcopy__(self, memo: dict) -> "ProjectionGraphProvider":
        """Deepcopy that shares the static projection matrix by reference.

        ``projection_matrix`` holds a sparse CSR tensor. Sparse CSR tensors cannot
        be deepcopied (``NotImplementedError: Cannot access storage of
        SparseCsrTensorImpl``), which breaks ``copy.deepcopy(pl_module.loss)``
        during validation/plotting. It is a constant lookup table, so sharing it
        by reference is safe and avoids the copy. ``projection_table`` and ``transposed_table``
        are shared the same way.
        """
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        if self.projection_matrix is not None:
            memo[id(self.projection_matrix)] = self.projection_matrix
        if self.projection_table is not None:
            memo[id(self.projection_table)] = self.projection_table
        if self.transposed_table is not None:
            memo[id(self.transposed_table)] = self.transposed_table
        for key, value in self.__dict__.items():
            new.__dict__[key] = copy.deepcopy(value, memo)
        return new

    def _build_from_file(self, file_path: str | Path, row_normalize: bool) -> None:
        """Load projection matrix from file."""
        self._create_csr_matrix_from_scipy(load_npz(file_path), row_normalize)

    def _build_from_graph(
        self,
        graph: HeteroData,
        edges_name: tuple[str, str, str],
        edge_weight_attribute: Optional[str],
        src_node_weight_attribute: Optional[str],
        edge_mask: Optional[Tensor],
        row_normalize: bool,
    ) -> None:
        """Build projection matrix from graph.

        The matrix is initially built in COO format
        and then converted to CSR format for efficient sparse operations.
        """
        sub_graph = graph[tuple(edges_name)]
        edge_index = sub_graph.edge_index

        if edge_weight_attribute:
            weights = sub_graph[edge_weight_attribute].reshape(-1)
        else:
            weights = torch.ones(edge_index.shape[1], device=edge_index.device)

        if src_node_weight_attribute:
            weights = weights * graph[edges_name[0]][src_node_weight_attribute].reshape(-1)[edge_index[0]]

        if edge_mask is not None:
            edge_index = edge_index[:, edge_mask]
            weights = weights[edge_mask]

        matrix = coo_matrix(
            (
                weights.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy(),
                (
                    edge_index[1].detach().cpu().contiguous().numpy(),
                    edge_index[0].detach().cpu().contiguous().numpy(),
                ),
            ),
            shape=(
                graph[edges_name[2]].num_nodes,  # dst_size (targets) = rows
                graph[edges_name[0]].num_nodes,  # src_size (sources) = cols
            ),
            dtype=np.float32,
        )
        self._create_csr_matrix_from_scipy(matrix, row_normalize)

    def _create_csr_matrix_from_scipy(self, matrix: spmatrix, row_normalize: bool) -> None:
        """Create sparse projection CSR matrix from a SciPy sparse matrix."""
        matrix = matrix.astype(np.float32, copy=False).tocsr()
        matrix.sum_duplicates()  # coalesce duplicate entries

        if row_normalize:
            matrix = self._row_normalize_matrix(matrix)

        row_sums = np.asarray(matrix.sum(axis=1)).ravel()
        if not np.allclose(row_sums, np.ones_like(row_sums), atol=1e-5):
            LOGGER.warning(
                "Projection matrix rows do not sum to 1 (min=%.4f, max=%.4f, mean=%.4f). "
                "This is unexpected; please check your matrix. "
                "Consider using pre-normalized weights or row_normalize=True.",
                row_sums.min().item(),
                row_sums.max().item(),
                row_sums.mean().item(),
            )

        csr = torch.sparse_csr_tensor(
            torch.from_numpy(matrix.indptr),
            torch.from_numpy(matrix.indices),
            torch.from_numpy(matrix.data),
            size=matrix.shape,
        )
        self.shape = tuple(matrix.shape)
        self._edge_dim = self.shape[1]
        if self.backend == "torch":
            self.projection_matrix = csr
            return

        self.projection_table = csr_to_table(csr)
        num_rows, width = self.projection_table[0].shape
        LOGGER.info(
            "Projection table: %d target nodes, %d entries per row (%.2f stored on average).",
            num_rows,
            width,
            matrix.nnz / max(1, num_rows),
        )

    @staticmethod
    def _row_normalize_matrix(matrix: spmatrix) -> spmatrix:
        """Normalize weights per row (target node) so each row sums to 1.

        Converts the input matrix to CSR format, computes the sum of each row, and divides each non-zero row by its sum. Rows that sum to zero remain unchanged.
        """
        matrix = matrix.tocsr(copy=True)
        row_sums = np.asarray(matrix.sum(axis=1)).ravel()
        inv_row_sums = np.zeros_like(row_sums, dtype=np.float32)
        non_zero = row_sums != 0
        inv_row_sums[non_zero] = 1.0 / row_sums[non_zero]
        matrix = matrix.multiply(inv_row_sums[:, None])
        return matrix.tocsr()

    @property
    def edge_dim(self) -> int:
        """Return projection matrix shape."""
        return self._edge_dim

    @property
    def is_sparse(self) -> bool:
        """This provider returns sparse matrices."""
        return True

    def get_edges(
        self,
        batch_size: Optional[int] = None,
        src_coords: Optional[Tensor] = None,
        dst_coords: Optional[Tensor] = None,
        model_comm_group: Optional[ProcessGroup] = None,
        shard_edges: bool = True,
        device: Optional[torch.device] = None,
        src_timedeltas: Optional[Tensor] = None,
        dst_timedeltas: Optional[Tensor] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        """Return the sparse projection matrix.

        Parameters
        ----------
        batch_size : int, optional
            Unused for sparse providers.
        src_coords : Tensor, optional
            Unused for sparse providers.
        dst_coords : Tensor, optional
            Unused for sparse providers.
        model_comm_group : ProcessGroup, optional
            Unused for sparse providers.
        shard_edges : bool, optional
            Unused for sparse providers.
        device : torch.device, optional
            Target device for matrix.
        src_timedeltas : Tensor, optional
            Unused for sparse providers.
        dst_timedeltas : Tensor, optional
            Unused for sparse providers.
        dtype : torch.dtype, optional
            Target dtype for matrix.

        Returns
        -------
        Tensor
            Sparse projection matrix.
        """
        if self.projection_matrix is None:
            raise ValueError(
                "This projection was built for the triton backend and holds only its table, see get_table."
            )
        if device is not None or dtype is not None:
            # sparse tensors can't be registered as buffers with DDP, so materialize and retain them on demand
            # TODO(SL): Calling this with different dtypes at runtime can cause precision deterioration;
            # use a proper device/dtype cache that retains the canonical matrix.
            # Outside inference mode, so that a copy first made during validation can be used in training.
            with torch.inference_mode(False):
                self.projection_matrix = self.projection_matrix.to(device=device, dtype=dtype)
        return self.projection_matrix

    def get_table(self, device: Optional[torch.device] = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return the padded table (see :func:`csr_to_table`), moved to ``device`` if given.

        Parameters
        ----------
        device : torch.device, optional
            Device to move the tables to.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            Source nodes, weights and row lengths.
        """
        if self.projection_table is None:
            raise ValueError(
                "This projection was built for the torch backend and holds only its matrix, see get_edges."
            )
        if device is not None and self.projection_table[0].device != torch.device(device):
            # Outside inference mode, so that a copy first made during validation can be used in training.
            with torch.inference_mode(False):
                self.projection_table = tuple(table.to(device) for table in self.projection_table)
        return self.projection_table

    def get_transposed_table(self, device: Optional[torch.device] = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return the transposed table (see :func:`transpose_table`) for the backward pass.

        It is made from the padded table when first needed, on the device of the padded table, so
        a model that is not trained never holds it.

        Parameters
        ----------
        device : torch.device, optional
            Device to move the tables to.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            Target nodes, weights and the number of target nodes of each source node.
        """
        neighbours, weights, row_lengths = self.get_table(device=device)
        if self.transposed_table is None or self.transposed_table[0].device != neighbours.device:
            # Outside inference mode, so that a table first made during validation can be used in training.
            with torch.inference_mode(False):
                self.transposed_table = transpose_table(neighbours, self.shape[1], row_lengths, weights)
            LOGGER.info(
                "Transposed projection table: %d source nodes, %d entries per row.",
                *self.transposed_table[0].shape,
            )
        return self.transposed_table

    def use_torch_backend(self) -> None:
        """Switch to the torch backend, e.g. to run on a CPU.

        Rebuilds the CSR matrix from the padded table and drops the table.
        """
        if self.backend == "torch":
            return
        neighbours, weights, row_lengths = (table.cpu() for table in self.projection_table)
        stored = torch.arange(neighbours.shape[1])[None, :] < row_lengths[:, None]
        row_starts = torch.zeros(neighbours.shape[0] + 1, dtype=torch.int64)
        row_starts[1:] = row_lengths.to(torch.int64).cumsum(0)
        self.projection_matrix = torch.sparse_csr_tensor(
            row_starts, neighbours[stored].long(), weights[stored], size=self.shape
        )
        self.projection_table = None
        self.transposed_table = None
        self.backend = "torch"

    @classmethod
    def from_config(
        cls,
        config: object,
        graph_data: Optional[HeteroData] = None,
        data_node_name: str = "data",
        backend: ProjectionBackend = "triton",
    ) -> Optional["ProjectionGraphProvider"]:
        """Create a provider from a config mapping, choosing the mode from the keys present.

        - ``matrix_path`` → file mode.
        - ``edges_name`` → edge mode (needs *graph_data*).
        - ``num_nearest_neighbours`` + ``grid``/``node_builder`` → target-grid mode,
          building a Gaussian-weighted KNN subgraph on the fly from ``sigma`` (needs
          *graph_data*).

        Returns ``None`` for an empty or ``None`` *config*, and raises ``ValueError`` on an
        ambiguous config or when *graph_data* is required but missing.
        """
        # --- normalise to plain dict ---
        if config is None:
            return None
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(config):
                config = OmegaConf.to_container(config, resolve=True)
        except ImportError:
            pass
        if not isinstance(config, dict):
            config = dict(config)
        if not config:
            return None

        has_matrix = "matrix_path" in config and config["matrix_path"] is not None
        has_edges = "edges_name" in config and config["edges_name"] is not None

        if has_matrix and has_edges:
            raise ValueError("projection config must specify at most one of 'matrix_path' or 'edges_name', not both")

        if has_matrix:
            return cls(
                file_path=config["matrix_path"],
                row_normalize=bool(config.get("row_normalize", False)),
                backend=backend,
            )

        if has_edges:
            if graph_data is None:
                raise ValueError("graph_data is required for projection mode 'edges'")
            return cls(
                graph=graph_data,
                edges_name=normalize_projection_edges_name(config["edges_name"]),
                edge_weight_attribute=config.get("edge_weight_attribute"),
                src_node_weight_attribute=config.get("src_node_weight_attribute"),
                row_normalize=bool(config.get("row_normalize", False)),
                backend=backend,
            )

        # target-grid mode: require its signal key here for a clear error, not a deep KeyError.
        if config.get("num_nearest_neighbours") is None:
            raise ValueError(
                "projection config must specify 'matrix_path', 'edges_name', or target-grid "
                "keys ('num_nearest_neighbours' with 'grid' or 'node_builder')"
            )
        if graph_data is None:
            raise ValueError("graph_data is required for projection mode 'target_grid'")

        from anemoi.graphs.builders import build_node_to_node_projection_subgraph
        from anemoi.graphs.projection_helpers import DEFAULT_EDGE_WEIGHT_ATTRIBUTE

        target_node_name = config.get("target_node_name", "target_grid")
        subgraph = build_node_to_node_projection_subgraph(graph_data, data_node_name, target_node_name, config)
        # The on-the-fly KNN subgraph carries Gaussian distance weights (derived from the
        # mandatory `sigma`) under DEFAULT_EDGE_WEIGHT_ATTRIBUTE. Consume them by default so
        # `sigma` actually takes effect; otherwise _build_from_graph falls back to uniform
        # weights and `sigma` is silently ignored. An explicit `edge_weight_attribute` wins.
        edge_weight_attribute = config.get("edge_weight_attribute")
        if edge_weight_attribute is None:
            edge_weight_attribute = DEFAULT_EDGE_WEIGHT_ATTRIBUTE
        return cls(
            graph=subgraph,
            edges_name=(data_node_name, "to", target_node_name),
            edge_weight_attribute=edge_weight_attribute,
            src_node_weight_attribute=config.get("src_node_weight_attribute"),
            row_normalize=bool(config.get("row_normalize", False)),
            backend=backend,
        )


def use_torch_projections(model: nn.Module) -> None:
    """Switch all projections in ``model`` to the torch backend, e.g. to run a checkpoint on a CPU."""
    for module in model.modules():
        if isinstance(module, ProjectionGraphProvider):
            module.use_torch_backend()


def evenly_spaced_indices(num_nodes: int, count: int, device: Optional[torch.device] = None) -> Tensor:
    """``count`` node indices spread evenly from the first node to the last.

    Worked out in integers: float32 cannot hold every index above 2**24 nodes, and would round the
    last one past the end of the grid.
    """
    return torch.arange(count, device=device) * (num_nodes - 1) // max(1, count - 1)


class NeighbourListProvider:
    """K nearest neighbours of every node of one node set, plus the nodes' unit vectors.

    ``neighbours`` is ``int32`` of shape ``(num_nodes, K)`` and includes the node itself;
    ``unit_vectors`` is ``float32`` of shape ``(num_nodes, 3)``. No weights are stored, so one
    provider serves any smoothing width. Deep copies share the tables.
    """

    def __init__(self, graph: HeteroData, nodes_name: str, num_neighbours: int) -> None:
        """Build the neighbour table of one node set.

        Parameters
        ----------
        graph : HeteroData
            Graph with the node coordinates.
        nodes_name : str
            Node set to build the neighbours for.
        num_neighbours : int
            Neighbours per node, the node itself included.
        """
        from anemoi.graphs.builders import build_neighbour_table

        num_nodes = graph[nodes_name].num_nodes
        if num_neighbours > num_nodes:
            raise ValueError(f"num_neighbours={num_neighbours} exceeds the {num_nodes} nodes of '{nodes_name}'.")

        self.neighbours = build_neighbour_table(graph, nodes_name, num_neighbours)

        latitude, longitude = graph[nodes_name].x.to(torch.float64).unbind(dim=1)
        self.unit_vectors = (
            torch.stack(
                [latitude.cos() * longitude.cos(), latitude.cos() * longitude.sin(), latitude.sin()],
                dim=1,
            )
            .to(torch.float32)
            .to(self.neighbours.device)
            .contiguous()
        )
        self.nodes_name = nodes_name
        self.num_neighbours = num_neighbours
        self.reverse_neighbours: Optional[tuple[Tensor, Tensor]] = None

    def __deepcopy__(self, memo: dict) -> "NeighbourListProvider":
        """Deep copy that shares the (constant) tables."""
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        memo[id(self.neighbours)] = self.neighbours
        memo[id(self.unit_vectors)] = self.unit_vectors
        if self.reverse_neighbours is not None:
            memo[id(self.reverse_neighbours)] = self.reverse_neighbours
        for key, value in self.__dict__.items():
            new.__dict__[key] = copy.deepcopy(value, memo)
        return new

    def get_neighbours(self, device: Optional[torch.device] = None) -> tuple[Tensor, Tensor]:
        """Neighbour table and unit vectors, moved to ``device`` if given."""
        if device is not None and self.neighbours.device != torch.device(device):
            # Outside inference mode, so that a copy first made during validation can be used in training.
            with torch.inference_mode(False):
                self.neighbours = self.neighbours.to(device)
                self.unit_vectors = self.unit_vectors.to(device)
        return self.neighbours, self.unit_vectors

    def get_reverse_neighbours(self, device: Optional[torch.device] = None) -> tuple[Tensor, Tensor]:
        """For each node, the nodes that have it as a neighbour, and their number (:func:`transpose_table`).

        The triton backend of the smoothing uses this table in the backward pass. It is made from
        the neighbour table when first needed, so it is not held unless the smoothing is trained.
        """
        neighbours, _ = self.get_neighbours(device=device)
        if self.reverse_neighbours is None or self.reverse_neighbours[0].device != neighbours.device:
            # Outside inference mode, so that a table first made during validation can be used in training.
            with torch.inference_mode(False):
                rows, _, counts = transpose_table(neighbours, neighbours.shape[0])
            self.reverse_neighbours = (rows, counts)
            LOGGER.info(
                "Reverse neighbour table: %d nodes, up to %d nodes have the same neighbour (%d on average).",
                rows.shape[0],
                rows.shape[1],
                self.num_neighbours,
            )
        return self.reverse_neighbours

    def typical_reach(self, num_samples: int = 10_000) -> float:
        """Median distance (radians) to the farthest neighbour, over up to ``num_samples`` nodes."""
        from anemoi.models.layers.gaussian_smoothing import squared_neighbour_distances

        num_nodes = self.neighbours.shape[0]
        sample = evenly_spaced_indices(num_nodes, min(num_samples, num_nodes), device=self.neighbours.device)
        farthest = squared_neighbour_distances(self.unit_vectors, self.neighbours, sample, torch.float64).amax(dim=1)
        return float(farthest.median().sqrt())
