# (C) Copyright 2025 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from abc import ABC
from abc import abstractmethod

import einops
import torch
from torch import nn
from torch_geometric.data import HeteroData

from anemoi.models.distributed.graph import all_to_all_transpose
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.graph_provider import ProjectionGraphProvider
from anemoi.models.layers.sparse_projector import SparseProjector


class BaseResidualConnection(nn.Module, ABC):
    """Base class for residual connection modules."""

    def __init__(self, graph: HeteroData | None = None) -> None:
        super().__init__()

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        grid_shard_sizes=None,
        model_comm_group=None,
        n_step_output: int | None = None,
    ) -> torch.Tensor:
        """Define the residual connection operation.

        Should be overridden by subclasses.
        """

    @staticmethod
    def _expand_time(x: torch.Tensor, n_step_output: int | None) -> torch.Tensor:
        if n_step_output is None:
            return x
        return x.unsqueeze(1).expand(-1, n_step_output, -1, -1, -1)


class SkipConnection(BaseResidualConnection):
    """Skip connection module

    This layer returns the most recent timestep from the input sequence.

    This module is used to bypass processing layers and directly pass the latest input forward.
    """

    def __init__(self, step: int = -1, **_) -> None:
        super().__init__()
        self.step = step

    def forward(
        self,
        x: torch.Tensor,
        grid_shard_sizes=None,
        model_comm_group=None,
        n_step_output: int | None = None,
    ) -> torch.Tensor:
        """Return the last timestep of the input sequence."""
        x_skip = x[:, self.step, ...]  # x shape: (batch, time, ens, nodes, features)
        return self._expand_time(x_skip, n_step_output)


class InterpolationConnection(BaseResidualConnection):
    """Interpolation connection for upsampling/downsampling between different grids.

    This applies a single sparse projection to transform from one grid resolution to another.
    Unlike TruncatedConnection which does down-then-up, this does a single projection.

    Parameters
    ----------
    graph : HeteroData, optional
        Not used (kept for compatibility)
    interpolation_file_path : str
        Path to .npz file containing the interpolation matrix
    step : int, default -1
        Which timestep to select before interpolation
    autocast : bool, default False
        Whether to use automatic mixed precision
    row_normalize : bool, default False
        Whether to normalize weights per row
    """

    def __init__(
        self,
        interpolation_file_path: str,
        step: int = -1,
        autocast: bool = False,
        row_normalize: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.step = step

        self.provider = ProjectionGraphProvider(
            graph=None,
            edges_name=None,
            file_path=interpolation_file_path,
            row_normalize=row_normalize,
        )

        self.projector = SparseProjector(autocast=autocast)

    def forward(
        self,
        x: torch.Tensor,
        grid_shard_sizes=None,
        model_comm_group=None,
        *,
        projection_matrix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply interpolation from source to target resolution.

        ``projection_matrix`` (crop training): a sub-block of the projection (rows: the kept target points,
        columns: the kept source points) used instead of the full one; unsharded grids only.
        """
        if projection_matrix is not None and grid_shard_sizes is not None:
            raise NotImplementedError("a crop's interpolation runs on an unsharded grid only")
        batch_size = x.shape[0]
        x = x[:, self.step, ...]  # pick timestep

        # Reshape: (batch, time, grid, features) → (batch*time, grid, features)
        x = einops.rearrange(x, "batch time grid features -> (batch time) grid features")

        channel_shard_sizes = get_shard_sizes(x, -1, model_comm_group)
        if grid_shard_sizes is not None:  # grid sharding -> channel sharding
            x = all_to_all_transpose(x, -1, channel_shard_sizes, -2, grid_shard_sizes, model_comm_group)

        # Apply single interpolation projection
        if projection_matrix is None:
            x = self.projector(x, self.provider.get_edges(device=x.device))
        else:
            x = self.projector(x, projection_matrix.to(x.device))

        output_grid_shard_sizes = get_shard_sizes(x, -2, model_comm_group)
        if grid_shard_sizes is not None:  # channel sharding -> grid sharding
            x = all_to_all_transpose(x, -2, output_grid_shard_sizes, -1, channel_shard_sizes, model_comm_group)

        # Reshape back: (batch*time, grid, features) → (batch, time, grid, features)
        x = einops.rearrange(x, "(batch time) grid features -> batch time grid features", batch=batch_size)

        return x


class TruncatedConnection(BaseResidualConnection):
    """Truncated skip connection

    This connection applies a coarse-graining and reconstruction of input features using sparse
    projections to truncate high frequency features.

    This module uses two projection operators: one to map features from the full-resolution
    grid to a truncated (coarse) grid, and another to project back to the original resolution.

    Parameters
    ----------
    graph : HeteroData, optional
        The graph containing the subgraphs for down and up projections.
    data_nodes : str, optional
        Name of the nodes representing the data nodes.
    truncation_nodes : str, optional
        Name of the nodes representing the truncated (coarse) nodes.
    edge_weight_attribute : str, optional
        Name of the edge attribute to use as weights for the projections.
    src_node_weight_attribute : str, optional
        Name of the source node attribute to use as weights for the projections.
    autocast : bool, default False
        Whether to use automatic mixed precision for the projections.
    truncation_up_file_path : str, optional
        File path (.npz) to load the up-projection matrix from.
    truncation_down_file_path : str, optional
        File path (.npz) to load the down-projection matrix from.
    row_normalize : bool, optional
        Whether to normalize weights per row (target node) so each row sums to 1

    Example
    -------
    >>> from torch_geometric.data import HeteroData
    >>> import torch
    >>> # Assume graph is a HeteroData object with the required edges and node types
    >>> graph = HeteroData()
    >>> # ...populate graph with nodes and edges for 'data' and 'int'...
    >>> # Example creating the projection matrices from the graph
    >>> conn = TruncatedConnection(
    ...     graph=graph,
    ...     data_nodes="data",
    ...     truncation_nodes="int",
    ...     edge_weight_attribute="gauss_weight",
    ... )
    >>> x = torch.randn(2, 4, 1, 40192, 44)  # (batch, time, ens, nodes, features)
    >>> out = conn(x)
    >>> print(out.shape)
    torch.Size([2, 4, 1, 40192, 44])

    >>> # Example specifying .npz files for projection matrices
    >>> conn = TruncatedConnection(
    ...     truncation_down_file_path="n320_to_o96.npz",
    ...     truncation_up_file_path="o96_to_n320.npz",
    ... )
    >>> x = torch.randn(2, 4, 1, 40192, 44)
    >>> out = conn(x)
    >>> print(out.shape)
    torch.Size([2, 4, 1, 40192, 44])
    """

    def __init__(
        self,
        graph: HeteroData | None = None,
        data_nodes: str | None = None,
        truncation_nodes: str | None = None,
        edge_weight_attribute: str | None = None,
        src_node_weight_attribute: str | None = None,
        truncation_up_file_path: str | None = None,
        truncation_down_file_path: str | None = None,
        autocast: bool = False,
        row_normalize: bool = False,
    ) -> None:
        super().__init__()
        up_edges, down_edges = self._get_edges_name(
            graph,
            data_nodes,
            truncation_nodes,
            truncation_up_file_path,
            truncation_down_file_path,
            edge_weight_attribute,
        )

        self.provider_down = ProjectionGraphProvider(
            graph=graph,
            edges_name=down_edges,
            edge_weight_attribute=edge_weight_attribute,
            src_node_weight_attribute=src_node_weight_attribute,
            file_path=truncation_down_file_path,
            row_normalize=row_normalize,
        )

        self.provider_up = ProjectionGraphProvider(
            graph=graph,
            edges_name=up_edges,
            edge_weight_attribute=edge_weight_attribute,
            src_node_weight_attribute=src_node_weight_attribute,
            file_path=truncation_up_file_path,
            row_normalize=row_normalize,
        )

        self.projector = SparseProjector(autocast=autocast)

    def _get_edges_name(
        self,
        graph,
        data_nodes,
        truncation_nodes,
        truncation_up_file_path,
        truncation_down_file_path,
        edge_weight_attribute,
    ):
        are_files_specified = truncation_up_file_path is not None and truncation_down_file_path is not None
        if not are_files_specified:
            assert graph is not None, "graph must be provided if file paths are not specified."
            assert data_nodes is not None, "data nodes name must be provided if file paths are not specified."
            assert (
                truncation_nodes is not None
            ), "truncation nodes name must be provided if file paths are not specified."
            up_edges = (truncation_nodes, "to", data_nodes)
            down_edges = (data_nodes, "to", truncation_nodes)
            assert up_edges in graph.edge_types, f"Graph must contain edges {up_edges} for up-projection."
            assert down_edges in graph.edge_types, f"Graph must contain edges {down_edges} for down-projection."
        else:
            assert (
                data_nodes is None or truncation_nodes is None or edge_weight_attribute is None
            ), "If file paths are specified, node and attribute names should not be provided."
            up_edges = down_edges = None  # Not used when loading from files
        return up_edges, down_edges

    def forward(
        self,
        x: torch.Tensor,
        grid_shard_sizes=None,
        model_comm_group=None,
        n_step_output: int | None = None,
    ) -> torch.Tensor:
        """Apply truncated skip connection."""
        batch_size = x.shape[0]
        x = x[:, -1, ...]  # pick latest step

        x = einops.rearrange(x, "batch ensemble grid features -> (batch ensemble) grid features")
        channel_shard_sizes = get_shard_sizes(x, -1, model_comm_group)
        if grid_shard_sizes is not None:  # grids sharding -> channel sharding
            x = all_to_all_transpose(x, -1, channel_shard_sizes, -2, grid_shard_sizes, model_comm_group)
        x = self.projector(x, self.provider_down.get_edges(device=x.device))
        x = self.projector(x, self.provider_up.get_edges(device=x.device))
        if grid_shard_sizes is not None:  # channel sharding -> grid sharding
            x = all_to_all_transpose(x, -2, grid_shard_sizes, -1, channel_shard_sizes, model_comm_group)
        x = einops.rearrange(x, "(batch ensemble) grid features -> batch ensemble grid features", batch=batch_size)

        return self._expand_time(x, n_step_output)
