# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import math
from abc import ABC
from abc import abstractmethod
from typing import Literal

import torch
from torch_geometric.data.storage import NodeStorage
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import Adj
from torch_geometric.typing import PairTensor
from torch_geometric.utils import scatter

from anemoi.graphs.edges.directional import compute_directions
from anemoi.graphs.normalise import NormaliserMixin
from anemoi.graphs.utils import NodesAxis
from anemoi.graphs.utils import get_distributed_device
from anemoi.graphs.utils import haversine_distance

LOGGER = logging.getLogger(__name__)


class BaseEdgeAttributeBuilder(MessagePassing, NormaliserMixin, ABC):
    """Base class for creating edge attributes.

    It uses the information provided in the config to describe how the attribute is computed.

    It expects the following attributes to be defined:
    - `name` defines the name of the edge attribute being created. This will be used to store the computed edge
    attributes in the graph data structure (`:class:torch_geometric.data.HeteroData`).
    - `node_attr_name` defines the name of the node attribute needed from the node storage object
    (provided to `.forward()`) from which edge attributes are derived. The coordinates are stored in the `x` attribute
    of the node storage. All the other node attributes are user-defined.

    There are other arguments that can be specified too:
    - `norm_by_group` specifies whether the edge attribute should be normalized by group. This is useful when
    the graph has multiple groups of nodes and you want to normalize the edge attributes within each group separately.
    - `dtype` specifies the data type of the edge attribute. The default is "torch.float32".
    - `norm` specifies the normalization method to be applied to the edge attribute. The default is None, meaning
    no normalization is applied. Options are:
        - "unit-range": scales the edge attribute to the range [0, 1].
        - "unit-std": standardizes the edge attribute to have zero mean and unit variance.
        - "unit-max": scales the edge attribute by its maximum value.
        - "l1": normalizes the edge attribute using the L1 norm.
        - "l2": normalizes the edge attribute using the L2 norm.
        - None: no normalization is applied.

    The `_compute_edge_attribute` method must be implemented by subclasses to define how the edge attribute
    is computed from the specified node features.

    Methods
    -------
    forward(x: tuple[NodeStorage, NodeStorage], edge_index: Adj) -> torch.Tensor
        Computes the edge attribute for the given source and target node features.

    Example
    -------
        class DistanceAttributeBuilder(BaseEdgeAttributeBuilder):
            name = "distance"
            node_attr_name = "x"

            def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
                return haversine_distance(x_i[:, 0], x_i[:, 1], x_j[:, 0], x_j[:, 1])
    """

    node_attr_name: str = None
    norm_by_group: bool = False

    def __init__(self, name: str | None = None, norm: str | None = None, dtype: str = "float32") -> None:
        super().__init__()
        if name is not None:
            self.name = name
        self.norm = norm
        self.dtype = dtype
        self.device = get_distributed_device()

        if self.name is None:
            error_msg = f"Edge attribute builder {self.__class__.__name__} must define 'name' either as a class attribute or in __init__"
            raise ValueError(error_msg)

        if self.node_attr_name is None:
            error_msg = f"Class {self.__class__.__name__} must define 'node_attr_name' either as a class attribute or in __init__"
            raise ValueError(error_msg)

    @property
    def ndim(self) -> int:
        """Number of output features produced per edge.

        Used by the dynamic graph providers to size the edge feature dimension at construction time (before any edges
        exist).
        """
        return 1

    def _subset_node_information(self, source_nodes: NodeStorage, target_nodes: NodeStorage) -> PairTensor:
        """Subset the relevant source and target node features needed for the edge attribute computation."""
        if self.node_attr_name in source_nodes:
            source_nodes_data = source_nodes[self.node_attr_name].to(self.device)
        else:
            source_nodes_data = None
            LOGGER.warning("The attribute %s is not in the source nodes.", self.node_attr_name)

        if self.node_attr_name in target_nodes:
            target_nodes_data = target_nodes[self.node_attr_name].to(self.device)
        else:
            target_nodes_data = None
            LOGGER.warning("The attribute %s is not in the target nodes.", self.node_attr_name)

        return source_nodes_data, target_nodes_data

    def forward(self, x: tuple[NodeStorage, NodeStorage], edge_index: Adj) -> torch.Tensor:
        """Compute the edge attribute for the given source and target node features.

        Arguments
        ---------
        x: tuple[NodeStorage, NodeStorage]
            A tuple containing the source and target node storages. These can be obtained by indexing a
            :class:`HeteroData` object with the nodes name.
        edge_index: Adj
            The edge indices for which to compute the edge attributes.

        Returns
        -------
        torch.Tensor (num_edges, num_edge_features)
            The computed edge attributes for the given edges.
        """
        x = self._subset_node_information(*x)
        return self.propagate(edge_index.to(self.device), x=x)

    @abstractmethod
    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor: ...

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        edge_features = self._compute_edge_attribute(x_i, x_j)

        if edge_features.ndim == 1:
            edge_features = edge_features.unsqueeze(-1)

        return edge_features

    def aggregate(self, edge_features: torch.Tensor, index: torch.Tensor, ptr=None, dim_size=None) -> torch.Tensor:
        return self.normalise(edge_features, index, dim_size)


def bearing_components(
    x_i: torch.Tensor, x_j: torch.Tensor, idx_lat: int = 0, idx_lon: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """East and north parts of the bearing from each x_i towards its x_j, at x_i.

    Positions are latitude and longitude in radians. Both parts are scaled by the same non-negative
    number, sin(angle between the two points), so atan2(east, north) is the compass bearing,
    clockwise from north.
    """
    lat_i, lat_j = x_i[:, idx_lat], x_j[:, idx_lat]
    dlon = x_j[:, idx_lon] - x_i[:, idx_lon]
    north = torch.cos(lat_i) * torch.sin(lat_j) - torch.sin(lat_i) * torch.cos(lat_j) * torch.cos(dlon)
    east = torch.sin(dlon) * torch.cos(lat_j)
    return east, north


class BasePositionalBuilder(BaseEdgeAttributeBuilder, ABC):
    """Base class for positional edge attribute builders.

    This class serves as a base for edge attribute builders that rely on positional information of nodes
    (e.g., its coordinates).
    """

    node_attr_name: str = "x"
    _idx_lat: int = 0
    _idx_lon: int = 1


class EdgeLength(BasePositionalBuilder):
    """Computes edge length.

    Computes the haversine distance between the source and target nodes.
    """

    name: str = "edge_length"

    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        edge_length = haversine_distance(x_i, x_j)
        return edge_length


class EdgeDirection(BasePositionalBuilder):
    """Compute edge directions.

    With the old behaviour (`legacy=True`, the default), the vector for a given compass
    bearing turns with the target node's longitude.

    The new behaviour (`legacy=False`) gives a unit vector (east, north) at the target
    node pointing towards the source node. These are the wind component axes, so the
    same bearing gives the same vector at any longitude. The vector is zero if the
    source is within about 64 m of the target or its antipode.

    Attributes
    ----------
    legacy : bool
        Selects the old or new behaviour.
    name : str
        Edge attribute name.
    norm : str | None
        Normalisation method.
    """

    name: str = "edge_direction"

    # New behaviour: the vector is zero where sin(angle between the nodes) is below this, which is
    # within about 64 m of the target or its antipode.
    _min_length: float = 1e-5

    def __init__(
        self, legacy: bool = True, name: str | None = None, norm: str | None = None, dtype: str = "float32"
    ) -> None:
        self.legacy = legacy
        super().__init__(name=name, norm=norm, dtype=dtype)

    @property
    def ndim(self) -> int:
        """Number of output features produced per edge.

        Used by the dynamic graph providers to size the edge feature dimension at construction time (before any edges
        exist).
        """
        return 2

    def _local_directions(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        """Return unit (east, north) at each target towards its source, or the zero vector without a bearing."""
        east, north = bearing_components(x_i, x_j, self._idx_lat, self._idx_lon)
        length = torch.sqrt(east**2 + north**2)
        # Dividing by infinity turns the edges without a bearing into zero vectors.
        length = torch.where(length > self._min_length, length, torch.inf)
        return torch.stack([east / length, north / length], dim=1)

    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        if self.legacy:
            return compute_directions(source_coords=x_j, target_coords=x_i)
        return self._local_directions(x_i, x_j)


class DirectionalHarmonics(EdgeDirection):
    """Compute directional harmonics from edge directions.

    The old behaviour (`legacy=True`, the default) uses the direction vector that turns
    with the target's longitude for a given bearing.

    The new behaviour (`legacy=False`) uses the compass bearing from target to source
    as the angle. Order 1 equals `EdgeDirection` with `legacy=False`. Edges without a
    bearing give zeros.

    Attributes
    ----------
    order : int
        Maximum harmonic order.
    legacy : bool
        Selects the old or new behaviour.
    name : str
        Edge attribute name.
    norm : str | None
        Normalisation method.

    Methods
    -------
    _compute_edge_attribute(x_i, x_j)
        Compute harmonics for each edge.
    """

    name: str = "directional_harmonics"

    def __init__(
        self,
        order: int = 3,
        legacy: bool = True,
        name: str | None = None,
        norm: str | None = None,
        dtype: str = "float32",
    ) -> None:
        self.order = order
        super().__init__(legacy=legacy, name=name, norm=norm, dtype=dtype)

    @property
    def ndim(self) -> int:
        """Number of output features produced per edge.

        Used by the dynamic graph providers to size the edge feature dimension at construction time (before any edges
        exist).
        """
        return 2 * self.order

    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        if self.legacy:
            # Get the 2D direction vectors [dx, dy]
            edge_dirs = compute_directions(source_coords=x_j, target_coords=x_i)

            # Compute the angle ψ from the direction vectors
            psi = torch.atan2(edge_dirs[:, 1], edge_dirs[:, 0])  # atan2(dy, dx)

            # Build harmonics: [sin(ψ), cos(ψ), sin(2ψ), cos(2ψ), ..., sin(order*ψ), cos(order*ψ)]
            harmonics = []
            for m in range(1, self.order + 1):
                harmonics.append(torch.sin(m * psi))
                harmonics.append(torch.cos(m * psi))

            # Stack into shape [N, 2*order]
            return torch.stack(harmonics, dim=1)

        # (east, north) is (sin, cos) of the bearing, or zero without a bearing. Each next order
        # follows from the angle-addition formulas, which keeps the zero edges at zero.
        sin_1, cos_1 = self._local_directions(x_i, x_j).unbind(dim=1)
        sin_m, cos_m = sin_1, cos_1
        harmonics = [sin_m, cos_m]
        for _ in range(2, self.order + 1):
            sin_m, cos_m = sin_m * cos_1 + cos_m * sin_1, cos_m * cos_1 - sin_m * sin_1
            harmonics += [sin_m, cos_m]
        return torch.stack(harmonics, dim=1)


class Azimuth(BasePositionalBuilder):
    """Compute the azimuth of the edge.

    Attributes
    ----------
    name : str
        The name of the edge attribute that will be used to store the computed values in the :class:`HeteroData` graph.
    norm : str | None
        Normalisation method. Options: None, "l1", "l2", "unit-max", "unit-range", "unit-std".
    invert : bool
        Whether to invert the edge lengths, i.e. 1 - edge_length. Defaults to False.

    Methods
    -------
    _compute_edge_attribute(x_i, x_j)
        Compute edge lengths attributes.

    References
    ----------
    - https://www.movable-type.co.uk/scripts/latlong.html
    """

    name: str = "azimuth"

    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        east, north = bearing_components(x_i, x_j, self._idx_lat, self._idx_lon)
        return torch.atan2(east, north)


class BaseBooleanEdgeAttributeBuilder(BaseEdgeAttributeBuilder, ABC):
    """Base class for boolean edge attributes."""

    def __init__(self, name: str | None = None) -> None:
        super().__init__(name=name, norm=None, dtype="bool")


class BaseEdgeAttributeFromNodeBuilder(BaseBooleanEdgeAttributeBuilder, ABC):
    """Base class for propagating an attribute from the nodes to the edges."""

    nodes_axis: NodesAxis | None = None

    def __init__(self, node_attr_name: str, name: str | None = None) -> None:
        self.node_attr_name = node_attr_name
        if name is None:
            name = f"{self.nodes_axis.name.lower()}_{self.node_attr_name}"
        super().__init__(name=name)
        if self.nodes_axis is None:
            raise AttributeError(f"{self.__class__.__name__} class must set 'nodes_axis' attribute.")

    @property
    def ndim(self) -> int:
        """Number of output features produced per edge.

        Used by the dynamic graph providers to size the edge feature dimension at construction time (before any edges
        exist).
        """
        # not supported for dynamic graphs
        msg = (
            f"{self.__class__.__name__}.ndim is not defined: its output width is data-dependent "
            "and it is unsupported in dynamic graphs (build_graph does not provide node attributes)."
        )
        raise NotImplementedError(msg)

    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        node_attr = (x_j, x_i)[self.nodes_axis.value]
        assert node_attr is not None, (
            f"The node attribute specified for {self.node_attr_name} cannot be found in the nodes."
        )
        return node_attr


class AttributeFromSourceNode(BaseEdgeAttributeFromNodeBuilder):
    """Copy an attribute of the source node to the edge."""

    nodes_axis = NodesAxis.SOURCE


class AttributeFromTargetNode(BaseEdgeAttributeFromNodeBuilder):
    """Copy an attribute of the target node to the edge."""

    nodes_axis = NodesAxis.TARGET


class Timedeltas(BaseEdgeAttributeBuilder):
    """Propagate scaled runtime timedeltas from one endpoint to each edge."""

    name: str = "timedeltas"
    node_attr_name = "timedeltas"

    def __init__(
        self,
        node_axis: Literal["source", "target"],
        scale_seconds: float = 3600.0,
        name: str | None = None,
        dtype: str = "float32",
    ) -> None:
        if node_axis not in ("source", "target"):
            raise ValueError(f"node_axis must be 'source' or 'target', got {node_axis!r}.")
        if not math.isfinite(scale_seconds) or scale_seconds <= 0:
            raise ValueError(f"scale_seconds must be positive and finite, got {scale_seconds}.")

        torch_dtype = getattr(torch, dtype, None)
        if not isinstance(torch_dtype, torch.dtype) or not torch_dtype.is_floating_point:
            raise ValueError(f"dtype must name a floating-point torch dtype, got {dtype!r}.")

        self.node_axis = node_axis
        self.scale_seconds = float(scale_seconds)
        self.torch_dtype = torch_dtype
        super().__init__(name=name, norm=None, dtype=dtype)

    def _get_endpoint_values(self, nodes: NodeStorage) -> torch.Tensor:
        if self.node_attr_name not in nodes:
            raise ValueError(
                f"Timedeltas requires the selected {self.node_axis} nodes to contain a "
                f"'{self.node_attr_name}' attribute."
            )

        timedeltas = nodes[self.node_attr_name]
        if not isinstance(timedeltas, torch.Tensor):
            raise TypeError(
                f"The selected {self.node_axis} node '{self.node_attr_name}' attribute must be a torch.Tensor."
            )
        if timedeltas.ndim == 1:
            timedeltas = timedeltas.unsqueeze(-1)
        elif timedeltas.ndim != 2 or timedeltas.shape[1] != 1:
            raise ValueError(
                f"The selected {self.node_axis} node '{self.node_attr_name}' attribute must have shape "
                f"(num_nodes,) or (num_nodes, 1), got {tuple(timedeltas.shape)}."
            )
        num_nodes = nodes.x.shape[0] if "x" in nodes else nodes.get("num_nodes")
        if num_nodes is not None and timedeltas.shape[0] != num_nodes:
            raise ValueError(
                f"The selected {self.node_axis} node '{self.node_attr_name}' attribute has "
                f"{timedeltas.shape[0]} values for {num_nodes} nodes."
            )
        return timedeltas.to(device=self.device, dtype=self.torch_dtype)

    def _subset_node_information(self, source_nodes: NodeStorage, target_nodes: NodeStorage) -> PairTensor:
        if self.node_axis == "source":
            return self._get_endpoint_values(source_nodes), None
        return None, self._get_endpoint_values(target_nodes)

    def _compute_edge_attribute(self, x_i: torch.Tensor | None, x_j: torch.Tensor | None) -> torch.Tensor:
        timedeltas = x_j if self.node_axis == "source" else x_i
        if timedeltas is None:
            raise ValueError(f"Timedeltas could not read the selected {self.node_axis} endpoint values.")
        return timedeltas / self.scale_seconds


class AttributeFromNodeToEdge(BaseEdgeAttributeBuilder):
    """Propagate runtime floating-point node features from one endpoint to each edge."""

    node_attr_name = "features"

    def __init__(
        self,
        node_axis: Literal["source", "target"],
        num_features: int,
        dtype: str = "float32",
    ) -> None:
        if node_axis not in ("source", "target"):
            raise ValueError(f"node_axis must be 'source' or 'target', got {node_axis!r}.")
        if num_features <= 0:
            raise ValueError(f"num_features must be positive, got {num_features}.")

        torch_dtype = getattr(torch, dtype, None)
        if not isinstance(torch_dtype, torch.dtype) or not torch_dtype.is_floating_point:
            raise ValueError(f"dtype must name a floating-point torch dtype, got {dtype!r}.")

        self.node_axis = node_axis
        self.num_features = num_features
        self.torch_dtype = torch_dtype
        super().__init__(norm=None, dtype=dtype)

    @property
    def ndim(self) -> int:
        return self.num_features

    def _get_endpoint_values(self, nodes: NodeStorage) -> torch.Tensor:
        if self.node_attr_name not in nodes:
            raise ValueError(
                f"AttributeFromNodeToEdge requires the selected {self.node_axis} nodes to contain a "
                f"'{self.node_attr_name}' attribute."
            )

        features = nodes[self.node_attr_name]
        if not isinstance(features, torch.Tensor):
            raise TypeError(
                f"The selected {self.node_axis} node '{self.node_attr_name}' attribute must be a torch.Tensor."
            )
        if features.ndim == 1:
            features = features.unsqueeze(-1)
        elif features.ndim != 2:
            raise ValueError(
                f"The selected {self.node_axis} node '{self.node_attr_name}' attribute must have shape "
                f"(num_nodes, num_features), got {tuple(features.shape)}."
            )
        if features.shape[1] != self.num_features:
            raise ValueError(
                f"The selected {self.node_axis} node '{self.node_attr_name}' attribute has "
                f"{features.shape[1]} features, expected {self.num_features}."
            )
        num_nodes = nodes.x.shape[0] if "x" in nodes else nodes.get("num_nodes")
        if num_nodes is not None and features.shape[0] != num_nodes:
            raise ValueError(
                f"The selected {self.node_axis} node '{self.node_attr_name}' attribute has "
                f"{features.shape[0]} values for {num_nodes} nodes."
            )
        return features.to(device=self.device, dtype=self.torch_dtype)

    def subset_node_information(self, source_nodes: NodeStorage, target_nodes: NodeStorage) -> PairTensor:
        if self.node_axis == "source":
            return self._get_endpoint_values(source_nodes), None
        return None, self._get_endpoint_values(target_nodes)

    def compute(self, x_i: torch.Tensor | None, x_j: torch.Tensor | None) -> torch.Tensor:
        features = x_j if self.node_axis == "source" else x_i
        if features is None:
            raise ValueError(f"AttributeFromNodeToEdge could not read the selected {self.node_axis} endpoint values.")
        return features


class RadialBasisFeatures(EdgeLength):
    """Radial basis features from edge distances using Gaussian RBFs.

    Computes Gaussian radial basis function features from normalized great-circle distances:
    phi_r = [exp(-((α - c)/σ)²) for c in centers], where α = r_ij / r_scale.

    Provides RBF features via per-node adaptive scaling.
    By default, each destination node's edges are normalized by that node's maximum edge length.
    RBF features are normalized per target node per RBF center: within each RBF center,
    all edges pointing to the same target node have values that sum to 1 (L1 norm).

    Parameters
    ----------
    r_scale : float | None, optional
        Global scale factor for normalizing distances. Default is None.
        If None: Use per-node adaptive scaling (max edge length per destination node).
        If float: Use global scale for all nodes.
    centers : list of float, optional
        RBF center positions along normalized distance axis [0, 1].
        Default is [0.0, 0.25, 0.5, 0.75, 1.0].
    sigma : float, optional
        Width (standard deviation) of Gaussian RBF functions. Default is 0.2.
        Controls how localized each basis function is around its center.
    epsilon : float, optional
        Small constant to avoid division by zero. Default is 1e-10.
    name : str
        The name of the edge attribute that will be used to store the computed values in the :class:`HeteroData` graph.
    dtype : str, optional
        Data type for computations. Default is "float32".

    Note
    ----
    RBF features are normalized per target node per RBF center.
    Within each RBF center, all edges to the same target node sum to 1.

    Methods
    -------
    _compute_edge_attribute(x_i, x_j)
        Compute raw edge distances (RBF computation happens in aggregate).
    aggregate(edge_features, index, ptr, dim_size)
        Compute RBF features with adaptive scaling and per-target-node normalization.

    Examples
    --------
    # Default: per-node adaptive scaling with grouped normalization
    rbf = RadialBasisFeatures()

    # To use global scale
    rbf_global = RadialBasisFeatures(r_scale=1.0)

    # Custom RBF centers and width
    rbf_custom = RadialBasisFeatures(centers=[0.0, 0.33, 0.67, 1.0], sigma=0.15)

    Notes
    -----
    - Closer edges → higher values at low-distance centers (0.0, 0.25)
    - Farther edges → higher values at high-distance centers (0.75, 1.0)
    """

    name: str = "rbf_lengths"
    norm_by_group: bool = True  # normalise the RBF features per destination node

    @property
    def ndim(self) -> int:
        """Number of output features produced per edge.

        Used by the dynamic graph providers to size the edge feature dimension at construction time (before any edges
        exist).
        """
        return len(self.centers)

    def __init__(
        self,
        r_scale: float | None = None,
        centers: list[float] | None = None,
        sigma: float = 0.2,
        name: str | None = None,
        norm: str = "l1",
        epsilon: float = 1e-10,
        dtype: str = "float32",
    ) -> None:
        self.epsilon = epsilon
        self.r_scale = r_scale

        if self.r_scale is not None and self.r_scale < self.epsilon:
            LOGGER.warning(
                "r_scale (%f) is too small (< epsilon=%f). Clamping to epsilon to avoid division by zero.",
                self.r_scale,
                self.epsilon,
            )
            self.r_scale = self.epsilon

        self.centers = centers if centers is not None else [0.0, 0.25, 0.5, 0.75, 1.0]

        # Normalize centers if using global scaling
        if self.r_scale is not None:
            self.centers = [c / self.r_scale for c in self.centers]

        # Check that centers are in the range [0, 1]
        assert all(0.0 <= c <= 1.0 for c in self.centers), (
            f"RBF centers must be in range [0, 1] (or [0, r_scale] if r_scale is set). Got centers: {centers}, r_scale: {r_scale}"
        )

        self.sigma = sigma
        super().__init__(name=name, norm=norm, dtype=dtype)

    def aggregate(self, edge_features: torch.Tensor, index: torch.Tensor, ptr=None, dim_size=None) -> torch.Tensor:
        """Aggregate edge features with per-node scaling and per-target-node normalization.

        Parameters
        ----------
        edge_features : torch.Tensor
            Raw edge distances, shape [num_edges] or [num_edges, 1]
        index : torch.Tensor
            Destination node index for each edge
        ptr : optional
            CSR pointer (not used)
        dim_size : int, optional
            Number of destination nodes

        Returns
        -------
        torch.Tensor
            RBF features, shape [num_edges, num_centers].
            Normalized per target node per RBF center .
        """
        # Ensure edge_features is 1D
        if edge_features.ndim == 2:
            edge_features = edge_features.squeeze(-1)

        # Compute scale factor per destination node
        if self.r_scale is None:
            # Per-node max edge length scaling
            max_dists = scatter(edge_features, index.long(), dim=0, dim_size=dim_size, reduce="max")

            # Clamp to epsilon to avoid division by zero
            max_dists = torch.clamp(max_dists, min=self.epsilon)

            # Broadcast to each edge
            scales = max_dists[index]
            alpha = edge_features / scales  # Normalized distance [0, 1]
        else:
            # Global scaling
            scales = torch.full_like(edge_features, self.r_scale)
            alpha = edge_features / scales  # Scaled distance [0, max_edge/r_scale]

        # Compute Gaussian RBF for each center
        rbf_features = []
        for center in self.centers:
            rbf = torch.exp(-(((alpha - center) / self.sigma) ** 2))
            rbf_features.append(rbf)

        rbf_features = torch.stack(rbf_features, dim=1)

        # Within each RBF center, normalise edges to the same target node
        rbf_features = self.normalise(rbf_features, index, dim_size)

        return rbf_features


class GaussianDistanceWeights(EdgeLength):
    """Gaussian distance weights.

    These weight are normalized per target node.

    Parameters
    ----------
    sigma : float
        Standard deviation of the Gaussian function.
    name : str | None, optional
        Name of the edge attribute.
    norm : str, optional
        Normalization method for the edge attribute.
    """

    name: str = "gauss_weights"
    norm_by_group: bool = True  # normalise the gaussian weights by target node

    def __init__(self, sigma: float = 1.0, name: str | None = None, norm: str = "l1") -> None:
        self.sigma = sigma
        super().__init__(name=name, norm=norm)

    def _compute_edge_attribute(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        dists = super()._compute_edge_attribute(x_i, x_j)
        gaussian_weights = torch.exp(-(dists**2) / (2 * self.sigma**2))
        return gaussian_weights
