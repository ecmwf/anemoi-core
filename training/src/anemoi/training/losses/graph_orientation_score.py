# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Ensemble energy score for the orientation and steepness of fine structure on a spherical grid."""

from collections.abc import Mapping
from typing import Any, Literal

import einops
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.autograd.function import FunctionCtx
from torch_geometric.data import HeteroData

from anemoi.graphs.projection_helpers import DEFAULT_DATASET_NAME
from anemoi.models.data import TensorLayout
from anemoi.training.losses.energy_score import NORM_EPSILON, pointwise_energy_score
from anemoi.training.losses.graph_score_base import BaseGraphScoreLoss
from anemoi.training.utils.enums import TensorDim

DEFAULT_DIFFERENCE_EDGES = {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 16}
DEFAULT_POOLING_EDGES = {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 128}
# The pooling weights taper to zero at 1.05 times the distance to the farthest neighbour.
POOLING_REACH = 1.05
# In the squared fit, adding (ROOT_FLOOR * trace)^2 to the determinant limits the derivative
# of the square root at straight edges. For a tensor of rank one, this increases total steepness
# by about 1% and reduces the ratio of directional amplitude to total steepness by about 2%.
ROOT_FLOOR = 1e-2
# The local fits are refused where the smallest eigenvalue of their normal matrix falls below this fraction of
# the largest, as rounding errors then dominate the fitted numbers.
SMALLEST_FIT_EIGENVALUE = 1e-6


def neighbour_lists(
    graph_data: HeteroData,
    data_node_name: str,
    edge_builder: Mapping[str, Any],
    *,
    drop_self: bool,
) -> np.ndarray:
    """Return the source indices of incoming edges as an array of shape ``[point, slot]``.

    The edge builder uses the data grid for both source and target nodes. Within each row, indices
    are sorted and padded with -1. Set ``drop_self`` to exclude edges from a point to itself.
    """
    from anemoi.graphs.create import GraphCreator

    if OmegaConf.is_config(edge_builder):
        edge_builder = OmegaConf.to_container(edge_builder, resolve=True)
    subgraph = HeteroData()
    # Every attribute of the data nodes comes along, so that edge builders can use node masks.
    for key, value in graph_data[data_node_name].items():
        subgraph[data_node_name][key] = value
    subgraph[data_node_name].num_nodes = graph_data[data_node_name].num_nodes
    config = {
        "nodes": {},
        "edges": [
            {"source_name": data_node_name, "target_name": data_node_name, "edge_builders": [dict(edge_builder)]},
        ],
    }
    GraphCreator.initialize_from_config(OmegaConf.create(config)).update_graph(subgraph)
    source, target = subgraph[data_node_name, "to", data_node_name].edge_index.cpu().long().numpy()
    if drop_self:
        source, target = source[source != target], target[source != target]

    n_points = subgraph[data_node_name].num_nodes
    order = np.lexsort((source, target))
    source, target = source[order], target[order]
    counts = np.bincount(target, minlength=n_points)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    lists = np.full((n_points, max(int(counts.max(initial=0)), 1)), -1, dtype=np.int32)
    lists[target, np.arange(len(target)) - starts[target]] = source
    return lists


class GraphOrientationScoreLoss(BaseGraphScoreLoss):
    """Score the local orientation and steepness of edges in an ensemble of fields.

    For each variable, the energy score compares the ensemble of orientation vectors with the target
    vector at each grid point. A field with crests running north to south, for example, varies most
    rapidly from east to west. Averaging over several wavelengths makes the score less sensitive to
    the exact positions of the crests.

    **Local fit and averaging**

    For each neighbour, project the displacement onto the local tangent plane. Let d be its length,
    h its unit direction and L the mean of d over all difference edges on the grid. The directional
    steepness is ``L |x_neighbour - x_centre| / d``, in the same units as the field x.

    The default fit approximates steepness by h^T J h, where J is a symmetric 2 x 2 tensor in local
    east and north coordinates. A least squares fit determines its three independent entries. Each
    neighbour has its own tangent plane, so the loss averages the tensors in a common 3D Cartesian
    frame and projects the mean onto the tangent plane at the centre. This avoids a preferred axis
    at the poles.

    With J denoting the pooled tensor and w = ``steepness_weight``, the score vector is
    (J_ee - J_nn, 2 J_en, w (J_ee + J_nn)). The angle of the first pair is twice the angle of fastest
    variation, measured from east towards north. Its magnitude is the difference between the eigenvalues
    of J and vanishes for an isotropic tensor. The trace measures total steepness, so sharp edges can
    still contribute when their orientations cancel. Euclidean distances between vectors give equal
    weight to all orientations. Scaling and reduction follow the CRPS.

    **Squared fit**

    For a linear field, absolute steepness varies as ``|cos(a)|`` with the angle a between h and the gradient.
    A quadratic form can only approximate this dependence, and the error depends on the available neighbour
    directions. With ``steepness_fit: squared``, the angular dependence is cos(a)^2 and the local fit recovers
    Q = L^2 g g^T exactly for a constant tangent gradient g and a full rank fit. Taking the matrix square root
    after averaging restores the field units. For Q of rank one, the exact square root has directional
    amplitude and trace equal to ``L |g|``. The method ``square_root`` clips negative eigenvalues
    and regularises the derivative at straight edges.

    **Higher harmonics**

    Perpendicular edges of equal strength cancel in the first two components. ``fold_weights`` can add a
    pair of components for each angular harmonic of order n. Order 4 detects square patterns and order 6
    detects triangular and hexagonal patterns. For each order, gradient directions separated by 360 / n
    degrees reinforce one another.

    A separate least squares fit to signed differences recovers the gradient g of a linear field even
    when neighbour directions are unevenly spaced. The fit for J retains variations at the grid scale
    that can cancel in g. For a gradient at angle a from east, the harmonic is ``|g| (cos(n a), sin(n a))``.
    Each pair rotates by n times the angle of the neighbour's east axis in the centre's tangent plane
    before averaging. The mean is scaled by the configured weight and 8 L / (3 pi). For a straight edge
    and unit weight this gives roughly the directional amplitude of the absolute fit.

    **Choice of scale**

    Neighbour differences emphasise the finest resolved scales. When using ``MultiscaleLossWrapper``,
    choose a pooling neighbourhood that spans several wavelengths. With the defaults this limits the
    useful wavelengths to a few grid spacings. Give coarser scales zero weight.
    """

    needs_data_node_name: bool = True

    def __init__(
        self,
        graph_data: HeteroData,
        data_node_name: str = DEFAULT_DATASET_NAME,
        difference_edges: Mapping[str, Any] | None = None,
        pooling_edges: Mapping[str, Any] | None = None,
        fair: bool = True,
        steepness_weight: float = 1.0,
        steepness_fit: Literal["absolute", "squared"] = "absolute",
        fold_weights: Mapping[int, float] | None = None,
        chunk_variables: int | None = None,
        backend: Literal["torch", "triton"] = "torch",
        no_autocast: bool = True,
        ignore_nans: bool = False,
    ) -> None:
        """Build the difference and pooling neighbourhoods on the data grid.

        Both neighbourhoods use anemoi-graphs edge builders such as ``anemoi.graphs.edges.KNNEdges``
        or ``anemoi.graphs.edges.CutOffEdges``. Each point uses the sources of its incoming edges, so
        neighbour counts can vary across the grid. The loss builds these edges independently of the model graph.

        Parameters
        ----------
        graph_data : HeteroData
            Graph with data node coordinates (latitude, longitude) in radians.
        data_node_name : str
            Node type for the data grid.
        difference_edges : Mapping, optional
            Edge builder configuration (``_target_`` and arguments) for the local fit. The default selects
            the 16 nearest points including the centre. The fit excludes the centre and requires at least
            three neighbours with enough distinct directions to determine all three entries of J.
        pooling_edges : Mapping, optional
            Edge builder configuration for the weighted mean. The default selects the 128 nearest points
            including the centre, which has the largest weight. Weights taper smoothly with distance.
        fair : bool
            Use the fair energy score. Set to False for the standard score. Both require at least two members.
        steepness_weight : float
            Nonnegative multiplier for the trace of J. Set to zero to score orientation components alone.
        steepness_fit : {"absolute", "squared"}
            Fit the tensor to absolute or squared directional steepness. The squared fit uses the matrix
            square root of the pooled tensor.
        fold_weights : Mapping[int, float], optional
            Nonnegative weights for even orders n >= 4, for example ``{4: 1.0, 6: 1.0}``. Only positive
            weights add components. The default adds none. Triton supports at most two active orders.
        chunk_variables : int, optional
            Number of variables per chunk in the forward and backward passes. Defaults to all variables.
        backend : {"torch", "triton"}
            The PyTorch reference implementation retains neighbour differences for autograd. The Triton
            kernels use less memory on the GPU by recomputing geometry and fusing pooling with scoring.
            Atomic additions in the backward pass can cause small differences in gradients between runs.
        no_autocast : bool
            Disable autocast while computing the score.
        ignore_nans : bool
            Must be False. Neighbourhood averages require complete fields.
        """
        if ignore_nans:
            msg = "GraphOrientationScoreLoss cannot handle missing values; ignore_nans must be False."
            raise ValueError(msg)
        if backend not in ("torch", "triton"):
            msg = f"backend must be 'torch' or 'triton', got {backend!r}."
            raise ValueError(msg)
        if steepness_fit not in ("absolute", "squared"):
            msg = f"steepness_fit must be 'absolute' or 'squared', got {steepness_fit!r}."
            raise ValueError(msg)
        fold_weights = dict(fold_weights or {})
        for order, weight in fold_weights.items():
            if order < 4 or order % 2 or weight < 0:
                msg = f"fold_weights needs even orders of at least 4 and weights of at least 0, got {fold_weights}."
                raise ValueError(msg)
        self.fold_orders = sorted(order for order, weight in fold_weights.items() if weight > 0)
        if len(self.fold_orders) > 2 and backend == "triton":
            msg = f"The Triton kernels take at most two orders in fold_weights, got {self.fold_orders}."
            raise ValueError(msg)
        super().__init__(graph=None, no_autocast=no_autocast, ignore_nans=ignore_nans)
        self.fair = fair
        self.steepness_weight = steepness_weight
        self.squared = steepness_fit == "squared"
        self.fold_weights = [float(fold_weights[order]) for order in self.fold_orders]
        self.chunk_variables = chunk_variables
        self.backend = backend

        difference_index = neighbour_lists(
            graph_data,
            data_node_name,
            difference_edges or DEFAULT_DIFFERENCE_EDGES,
            drop_self=True,
        )
        pooling_index = neighbour_lists(
            graph_data,
            data_node_name,
            pooling_edges or DEFAULT_POOLING_EDGES,
            drop_self=False,
        )
        fewest = int((difference_index >= 0).sum(1).min())
        if fewest < 3:
            msg = f"Some points have only {fewest} difference neighbours; the fit of J needs at least 3."
            raise ValueError(msg)

        coordinates = graph_data[data_node_name].x.detach().cpu().double().numpy()
        lat, lon = coordinates[:, 0], coordinates[:, 1]
        points = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
        east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
        north = np.cross(points, east)

        # The mean projected distance over all difference edges sets the length unit for steepness.
        valid = difference_index >= 0
        step = points[np.where(valid, difference_index, 0)] - points[:, None]
        length = np.hypot(np.einsum("pnc, pc -> pn", step, east), np.einsum("pnc, pc -> pn", step, north))[valid]
        if length.min() <= 0.0:
            msg = "Some difference neighbours sit on the same place as their point; their direction is undefined."
            raise ValueError(msg)
        self._check_fit(valid, step, east, north)

        # Use chord distance d for pooling. Normalise (1 - (d / reach)^2)^2 over each neighbourhood.
        in_pool = pooling_index >= 0
        distance_squared = np.where(
            in_pool,
            ((points[np.where(in_pool, pooling_index, 0)] - points[:, None]) ** 2).sum(-1),
            0.0,
        )
        farthest_squared = distance_squared.max(1)
        if farthest_squared.min() <= 0.0:
            msg = "Some points have no pooling neighbour besides themselves; pooling_edges must give them others."
            raise ValueError(msg)
        inverse_reach_squared = 1.0 / (POOLING_REACH**2 * farthest_squared)
        taper = np.where(in_pool, np.clip(1.0 - distance_squared * inverse_reach_squared[:, None], 0.0, None) ** 2, 0)

        # Store the unit position, east_x, east_y, 1 / reach^2 and the reciprocal sum of taper weights.
        # East has zero z component. The cross product of position and east gives north.
        geometry = np.concatenate(
            [points, east[:, :2], inverse_reach_squared[:, None], 1.0 / taper.sum(1, keepdims=True)],
            axis=-1,
        )
        self.register_buffer("difference_index", torch.from_numpy(difference_index), persistent=False)
        self.register_buffer("pooling_index", torch.from_numpy(pooling_index), persistent=False)
        # For each source point, list the centres whose averages include it. The Triton backward pass
        # uses these lists to sum gradient contributions from all such centres.
        entries = np.flatnonzero(in_pool.ravel())
        averaged = pooling_index.ravel()[entries]
        order = np.argsort(averaged, kind="stable")
        reverse_start = np.concatenate([[0], np.cumsum(np.bincount(averaged, minlength=len(points)))])
        reverse_pooling = (entries[order] // pooling_index.shape[1]).astype(np.int32)
        self.register_buffer("reverse_start", torch.from_numpy(reverse_start), persistent=False)
        self.register_buffer("reverse_pooling", torch.from_numpy(reverse_pooling), persistent=False)
        self.register_buffer("geometry", torch.from_numpy(geometry), persistent=False)  # [point, 7], float64
        self.register_buffer("typical_length", torch.tensor([length.mean()], dtype=torch.float64), persistent=False)
        # For a linear field, 8 / (3 pi) is the directional amplitude of the absolute fit with
        # uniformly sampled angles, relative to L |g|.
        self.fold_scales = [8.0 / (3.0 * np.pi) * float(length.mean()) * weight for weight in self.fold_weights]

    def _check_fit(self, valid: np.ndarray, step: np.ndarray, east: np.ndarray, north: np.ndarray) -> None:
        """Make sure the difference neighbours of every point determine the fits.

        J needs three independent rows (u_e^2, u_n^2, 2 u_e u_n) among the unit directions u to the
        neighbours, and the gradient of the n-fold parts needs two directions that are not parallel. Four
        neighbours along two grid lines, as on a regular latitude-longitude grid, fail the first.
        """
        step_east = np.einsum("pnc, pc -> pn", step, east)
        step_north = np.einsum("pnc, pc -> pn", step, north)
        length = np.where(valid, np.hypot(step_east, step_north), 1.0)
        u_e, u_n = step_east / length * valid, step_north / length * valid
        fits = {"J": np.stack([u_e**2, u_n**2, 2.0 * u_e * u_n], axis=-1)}
        if self.fold_orders:
            fits["the gradient of the n-fold parts"] = np.stack([u_e, u_n], axis=-1)
        for name, rows in fits.items():
            eigenvalues = np.linalg.eigvalsh(np.einsum("pni, pnj -> pij", rows, rows))
            worst = int(np.argmin(eigenvalues[:, 0] / eigenvalues[:, -1]))
            if eigenvalues[worst, 0] < SMALLEST_FIT_EIGENVALUE * eigenvalues[worst, -1]:
                msg = (
                    f"The difference neighbours of point {worst} (and maybe others) lie in too few directions to "
                    f"determine {name}; use more of them or a different difference_edges builder."
                )
                raise ValueError(msg)

    def _frames(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the radial, east and north unit vectors, each of shape ``[point, 3]``."""
        points = self.geometry[:, :3]
        east = torch.cat([self.geometry[:, 3:5], torch.zeros_like(self.geometry[:, :1])], dim=-1)
        return points, east, torch.linalg.cross(points, east)

    def _steps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return neighbour indices, validity mask and east and north displacements, each ``[point, slot]``.

        Padded slots point to the centre and have zero displacement.
        """
        points, east, north = self._frames()
        rows = torch.arange(points.shape[0], device=points.device)
        valid = self.difference_index >= 0
        near = torch.where(valid, self.difference_index.long(), rows[:, None])
        step = points[near] - points[:, None]
        return near, valid, torch.einsum("pnc, pc -> pn", step, east), torch.einsum("pnc, pc -> pn", step, north)

    def _design(self) -> torch.Tensor:
        """Build the design matrix for J with shape ``[point, neighbour, 3]``.

        Each unit direction u contributes (u_e^2, u_n^2, 2 u_e u_n) to fit (J_ee, J_nn, J_en).
        Padded rows are zero.
        """
        _, valid, step_east, step_north = self._steps()
        length_squared = torch.where(valid, step_east**2 + step_north**2, 1.0)
        columns = [step_east**2 / length_squared, step_north**2 / length_squared]
        columns.append(2.0 * step_east * step_north / length_squared)
        return torch.stack(columns, dim=-1) * valid[..., None]

    @property
    def name(self) -> str:
        prefix = "f" if self.fair else ""
        return f"{prefix}graph_orientation_score"

    @property
    def needs_full_grid(self) -> bool:
        return True

    def _validate_graph_grid_size(self, y_pred_ens: torch.Tensor, layout: TensorLayout) -> None:
        grid_size = y_pred_ens.shape[layout.axis(TensorDim.GRID)]
        if grid_size != self.geometry.shape[0]:
            msg = f"{self.__class__.__name__} is built for {self.geometry.shape[0]} grid points, got {grid_size}."
            raise ValueError(msg)

    def tables(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Build the fit coefficients, basis transformations and sparse pooling matrices for PyTorch.

        Compute the geometry in float64 and cast the weights to ``dtype``. The Triton kernels derive
        these weights directly from the grid coordinates and the pooling normalisation factors.
        """
        geometry = self.geometry
        device = geometry.device
        points, east, north = self._frames()
        n_points = points.shape[0]
        rows = torch.arange(n_points, device=device)

        near, valid, step_east, step_north = self._steps()
        length = torch.where(valid, (step_east**2 + step_north**2).sqrt(), 1.0)
        design = self._design()
        scale = torch.where(valid, self.typical_length / length, 0.0)
        # The distance factor L / d enters twice in the squared steepness.
        if self.squared:
            scale = scale**2
        fit = torch.linalg.solve(design.mT @ design, design.mT) * scale[:, None, :]  # [point, 3, neighbour]

        # Store the Cartesian tensor in the order xx, yy, zz, xy, xz, yz. The projection back to
        # the tangent plane counts off-diagonal entries twice. For the squared fit, square_root
        # applies the trace weight after taking the root.
        trace_weight = 1.0 if self.squared else self.steepness_weight
        first = torch.tensor([0, 1, 2, 0, 0, 1], device=device)
        second = torch.tensor([0, 1, 2, 1, 2, 2], device=device)
        count = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], dtype=geometry.dtype, device=device)
        e_a, e_b, n_a, n_b = east[:, first], east[:, second], north[:, first], north[:, second]
        basis = torch.stack([e_a * e_b, n_a * n_b, e_a * n_b + n_a * e_b], dim=1)  # [point, 3, 6]
        vector_weights = torch.stack(
            [
                count * (e_a * e_b - n_a * n_b),
                count * (e_a * n_b + n_a * e_b),
                trace_weight * count * (e_a * e_b + n_a * n_b),
            ],
            dim=1,
        )

        in_pool = self.pooling_index >= 0
        sources = torch.where(in_pool, self.pooling_index.long(), rows[:, None])
        distance_squared = ((points[sources] - points[:, None]) ** 2).sum(-1)
        taper = (1.0 - distance_squared * geometry[:, 5:6]).clamp(min=0.0) ** 2
        weights = torch.where(in_pool, taper * geometry[:, 6:7], 0.0)
        # The matrices hold the real neighbours only. Each row lists them in increasing order, as
        # neighbour_lists sorts them.
        counts = in_pool.sum(1)
        row_starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        columns = self.pooling_index[in_pool].long()

        def averaging(values: torch.Tensor) -> torch.Tensor:
            return torch.sparse_csr_tensor(row_starts, columns, values[in_pool].to(dtype), size=(n_points, n_points))

        tables = {
            "near": near,
            "fit": fit.to(dtype),
            "basis": basis.to(dtype),
            "vector_weights": vector_weights.to(dtype),
            "average": averaging(weights),
            "squared": self.squared,
            "steepness_weight": self.steepness_weight,
            "fold_orders": self.fold_orders,
            "fold_scales": self.fold_scales,
            "fold_turned": [],
        }
        if self.fold_orders:
            # Fit the east and north gradient components to signed differences.
            steps = torch.stack([step_east, step_north], dim=-1) * valid[..., None]
            tables["gradient_fit"] = torch.linalg.solve(steps.mT @ steps, steps.mT).to(dtype)  # [point, 2, neighbour]
            # Measure the neighbour's east axis from local east in the tangent plane at the centre.
            east_there = east[sources]
            flattened = east_there - torch.einsum("pqc, pc -> pq", east_there, points)[..., None] * points[:, None]
            turn = torch.atan2(
                torch.einsum("pqc, pc -> pq", flattened, north),
                torch.einsum("pqc, pc -> pq", flattened, east),
            )
            tables["fold_turned"] = [
                (averaging(weights * torch.cos(order * turn)), averaging(weights * torch.sin(order * turn)))
                for order in self.fold_orders
            ]
        return tables

    @staticmethod
    def _average(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Apply the sparse pooling matrix along the grid axis of ``[..., grid, variable]``."""
        columns = values.movedim(-2, 0)
        averaged = torch.sparse.mm(matrix, columns.reshape(columns.shape[0], -1))
        return averaged.reshape(columns.shape).movedim(0, -2)

    @staticmethod
    def direction(values: torch.Tensor, tables: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute orientation vectors of shape ``[..., grid, component, variable]`` in PyTorch.

        For each field in ``[..., grid, variable]``, the first three components are J_ee - J_nn,
        2 J_en and the weighted trace. For the squared fit, J denotes the regularised matrix square root.
        Each active harmonic adds a cosine and sine pair in ascending order of n.
        """
        differences = values[..., tables["near"], :] - values[..., :, None, :]  # [..., grid, neighbour, v]
        steepness = differences**2 if tables["squared"] else differences.abs()
        local = torch.einsum("pcn, ...pnv -> ...pcv", tables["fit"], steepness)
        full = torch.einsum("...pcv, pce -> ...pev", local[..., :3, :], tables["basis"])  # [..., grid, 6, v]
        # Pool all six tensor entries and all fields in one sparse matrix product.
        columns = full.movedim(-3, 0)
        averaged = torch.sparse.mm(tables["average"], columns.reshape(columns.shape[0], -1))
        averaged = averaged.reshape(columns.shape).movedim(0, -3)
        vector = torch.einsum("...pev, pke -> ...pkv", averaged, tables["vector_weights"])
        if tables["squared"]:
            vector = GraphOrientationScoreLoss.square_root(vector, tables["steepness_weight"])
        if not tables["fold_turned"]:
            return vector
        gradient = torch.einsum("pcn, ...pnv -> ...pcv", tables["gradient_fit"], differences)
        gradient = torch.complex(gradient[..., 0, :], gradient[..., 1, :])  # east + i north, [..., grid, v]
        # Regularise the norm so that g / |g| and its derivative stay finite in flat regions.
        size = (gradient.real**2 + gradient.imag**2 + NORM_EPSILON).sqrt()
        unit = gradient / size
        unit_square = unit * unit
        parts = [vector]
        average = GraphOrientationScoreLoss._average
        folds = zip(tables["fold_turned"], tables["fold_orders"], tables["fold_scales"], strict=True)
        for (turned_cos, turned_sin), order, scale in folds:
            # Repeated multiplication gives a zero derivative at g = 0 for each even power.
            power = unit_square
            for _ in range(order // 2 - 1):
                power = power * unit_square
            part = size * power
            c, s = part.real, part.imag
            # The pooling matrices include the rotation into the local frame at the centre.
            c_averaged = average(turned_cos, c) - average(turned_sin, s)
            s_averaged = average(turned_sin, c) + average(turned_cos, s)
            parts.append(scale * torch.stack([c_averaged, s_averaged], dim=-2))
        return torch.cat(parts, dim=-2)

    @staticmethod
    def square_root(vector: torch.Tensor, steepness_weight: float) -> torch.Tensor:
        """Return the orientation vector of the regularised matrix square root of the pooled tensor Q.

        Input and output have shape ``[..., grid, 3, variable]``. The input is (a, b, t) with
        a = Q_ee - Q_nn, b = 2 Q_en and t = trace(Q). The eigenvalues are (t +/- hypot(a, b)) / 2.
        Clip negative eigenvalues to zero and rescale (a, b) by the ratio of the new to the original
        eigenvalue difference to preserve the principal axes.

        For the clipped tensor, sqrt(Q) = (Q + r I) / s with r = sqrt(det Q) and s = sqrt(trace(Q) + 2 r).
        The output is (a / s, b / s, steepness_weight * s) using the rescaled a and b. Adding
        (ROOT_FLOOR * trace(Q))^2 to the determinant limits the derivative at a straight edge.
        ``NORM_EPSILON`` keeps the denominators positive for flat fields.
        """
        a, b, trace = vector.unbind(-2)
        spread = (a**2 + b**2 + NORM_EPSILON).sqrt()
        larger = ((trace + spread) / 2.0).clamp(min=0.0)
        smaller = ((trace - spread) / 2.0).clamp(min=0.0)
        # Where both eigenvalues are kept, their difference is the spread itself. Taking it directly keeps its
        # size and slope for nearly isotropic tensors, where the two eigenvalues agree to float32 precision.
        difference = torch.where(trace >= spread, spread, larger)
        both = larger + smaller
        root = (larger * smaller + (ROOT_FLOOR * both) ** 2 + NORM_EPSILON).sqrt()
        s = (both + 2.0 * root + NORM_EPSILON).sqrt()
        strength = difference / (s * spread)
        return torch.stack([strength * a, strength * b, steepness_weight * s], dim=-2)

    def variable_chunks(self, n_variables: int) -> list[slice]:
        size = self.chunk_variables or n_variables
        return [slice(i, min(i + size, n_variables)) for i in range(0, n_variables, size)]

    def _compute_local_score_tensor(
        self,
        y_pred_ens: torch.Tensor,
        y_target: torch.Tensor,
        matrix: torch.Tensor | None,  # noqa: ARG002
        source_index: torch.Tensor | None,  # noqa: ARG002
        destination_index: torch.Tensor | None,  # noqa: ARG002
        edge_weights: torch.Tensor | None,  # noqa: ARG002
    ) -> torch.Tensor:
        if y_target.shape[-1] == 0:
            return _NoVariables.apply(y_pred_ens)
        if self.backend == "triton":
            return _OrientationScore.apply(y_pred_ens, y_target, self)
        alpha = 1.0 if self.fair else 0.0
        tables = self.tables(y_pred_ens.dtype)
        scores = []
        for chunk in self.variable_chunks(y_target.shape[-1]):
            pred = einops.rearrange(self.direction(y_pred_ens[..., chunk], tables), "b t e p c v -> b t v e c p")
            target = einops.rearrange(self.direction(y_target[..., chunk], tables), "b t p c v -> b t v c p")
            scores.append(pointwise_energy_score(pred, target, alpha))  # [b, t, v, grid]
        return einops.rearrange(torch.cat(scores, dim=2), "b t v p -> b t p v")


class _OrientationScore(torch.autograd.Function):
    """Evaluate the Triton score and propagate gradients to the ensemble forecasts.

    Predictions have shape ``[batch, time, member, grid, variable]``. Targets and scores have shape
    ``[batch, time, grid, variable]``. The forward pass saves the predictions and three score derivatives
    per member, point and field, plus two per active harmonic. The backward pass uses these derivatives
    to compute the prediction gradient. The target is treated as constant.
    """

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        pred: torch.Tensor,
        target: torch.Tensor,
        loss: GraphOrientationScoreLoss,
    ) -> torch.Tensor:
        from anemoi.training.losses.graph_orientation_kernels import orientation_forward

        alpha = 1.0 if loss.fair else 0.0
        scores, slopes = [], []
        # Triton launches on the current CUDA device, which need not be the one holding the fields.
        with torch.cuda.device(pred.device):
            for chunk in loss.variable_chunks(pred.shape[-1]):
                score, slope = orientation_forward(
                    loss,
                    pred[..., chunk].contiguous(),
                    target[..., chunk].contiguous(),
                    alpha,
                )
                scores.append(score)  # [b, t, v, grid]
                slopes.append(slope)
        ctx.loss = loss
        ctx.save_for_backward(pred, *slopes)
        return einops.rearrange(torch.cat(scores, dim=2), "b t v p -> b t p v")

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        from anemoi.training.losses.graph_orientation_kernels import orientation_backward

        loss = ctx.loss
        pred, *slopes = ctx.saved_tensors
        grad_pred = torch.empty_like(pred)
        with torch.cuda.device(pred.device):
            for chunk, slope in zip(loss.variable_chunks(pred.shape[-1]), slopes, strict=True):
                grad_pred[..., chunk] = orientation_backward(
                    loss,
                    pred[..., chunk].contiguous(),
                    grad[..., chunk],
                    slope,
                )
        return grad_pred, None, None


class _NoVariables(torch.autograd.Function):
    """Empty score ``[batch, time, grid, 0]`` for a rank that holds none of the variables.

    Such a rank still takes part in the exchanges between ranks, in the forward pass and again in the
    backward pass. Under gradient checkpointing, a rank reruns its forward pass, exchanges included, only when
    the backward pass asks for a tensor saved in it. The ranks with variables always save some, so this one
    saves its empty prediction to rerun its forward pass with them.
    """

    @staticmethod
    def forward(ctx: FunctionCtx, pred: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(pred)
        return pred.new_empty(pred.shape[:2] + pred.shape[3:])

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> torch.Tensor:  # noqa: ARG004
        (pred,) = ctx.saved_tensors
        return torch.zeros_like(pred)
