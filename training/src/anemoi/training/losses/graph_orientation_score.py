# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Energy score of which way small-scale structure runs, from differences between neighbouring grid points."""

from collections.abc import Mapping
from typing import Any, Literal

import einops
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.autograd.function import FunctionCtx
from torch_geometric.data import HeteroData

from anemoi.training.losses.energy_score import NORM_EPSILON, pointwise_energy_score
from anemoi.training.losses.graph_score_base import BaseGraphScoreLoss

DEFAULT_DIFFERENCE_EDGES = {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 16}
DEFAULT_POOLING_EDGES = {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": 128}
# The averaging weights fall to zero this much beyond the farthest point a grid point averages over.
POOLING_REACH = 1.05
# With the squared fit, the small term under the root of the determinant, relative to the total steepness. It keeps
# the slope finite for perfectly straight edges, whose averaged matrix has determinant 0, and limits how much larger
# it gets there than elsewhere. Such an edge gets about 1 % more steepness and 2 % less direction strength.
ROOT_FLOOR = 1e-2


def neighbour_lists(
    graph_data: HeteroData,
    data_node_name: str,
    edge_builder: Mapping[str, Any],
    *,
    drop_self: bool,
) -> np.ndarray:
    """Neighbours ``[point, slot]`` of each data node from an anemoi-graphs edge builder, padded with -1.

    The builder connects the data nodes to themselves; the sources of the edges into a point are its neighbours.
    """
    from anemoi.graphs.create import GraphCreator

    if OmegaConf.is_config(edge_builder):
        edge_builder = OmegaConf.to_container(edge_builder, resolve=True)
    subgraph = HeteroData()
    subgraph[data_node_name].x = graph_data[data_node_name].x
    subgraph[data_node_name].num_nodes = graph_data[data_node_name].num_nodes
    config = {
        "nodes": {},
        "edges": [
            {"source_name": data_node_name, "target_name": data_node_name, "edge_builders": [dict(edge_builder)]},
        ],
    }
    subgraph = GraphCreator(OmegaConf.create(config)).update_graph(subgraph)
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
    """Energy score of the local direction of edges in a field, from differences between neighbouring points.

    For each field and each grid point:

    1. The absolute differences to its difference neighbours, divided by their distances, give the steepness of
       the field towards each neighbour. A least-squares fit turns them into a symmetric 2 x 2 matrix J in the
       local east and north directions, whose value along a unit direction h, h^T J h, is the steepness that way.
       With ``steepness_fit: squared`` the fit takes the squares of these steepnesses instead, see below.
    2. J is averaged over the point's pooling neighbours, with weights that fall smoothly to zero just beyond the
       farthest of them. Averaging over several wavelengths of the structure removes where exactly its crests
       sit, and keeps how steep it is and which way it runs. The average is taken of J written in three
       dimensions, which has no special direction at the poles, and read off in the local east and north
       directions afterwards.
    3. The averaged J gives the vector (J_ee - J_nn, 2 J_en, w (J_ee + J_nn)), with w = ``steepness_weight``. The
       angle of its first two components is twice the angle from east of the direction in which the field changes
       fastest, and their length is the steepness times how strongly the edges share that direction: 0 when no
       direction is preferred. The third component is the total steepness, whatever its direction, so that too
       many or too sharp edges cost something even where they cancel out in the first two.

    The steepness of absolute differences changes with the direction h like |cos|, which the three numbers of J
    cannot follow exactly. With few neighbour directions, a straight edge then gets a direction strength that
    depends on how it lies relative to the grid. ``steepness_fit: squared`` fits the squared steepnesses, whose
    profile cos^2 the three numbers follow exactly, and after step 2 replaces the averaged J by its matrix square
    root, so that the vector still grows in proportion to the size of the field. For a field that changes linearly,
    the direction strength is then exactly 1 and the total steepness is the size of the gradient, whatever the
    direction. A fitted Q need not have eigenvalues of at least 0, so those below 0 are set to 0 first. The square
    root of a symmetric 2 x 2 matrix Q with eigenvalues of at least 0 is (Q + sqrt(det Q) I) / s,
    s = sqrt(trace Q + 2 sqrt(det Q)), so the vector becomes ((Q_ee - Q_nn) / s, 2 Q_en / s, w s); a small term under
    the inner root, ``ROOT_FLOOR`` times the trace, keeps its slope finite for perfectly straight edges.

    J holds only the part of the steepness that repeats every half turn, one preferred direction. Edges in several
    directions at once cancel in it: those of square blocks (repeating every quarter turn) and those of triangles
    and hexagons (every sixth of a turn). ``fold_weights`` adds such parts, for example ``{4: 1.0, 6: 1.0}``. For
    each order n, the local gradient g of the field is fitted by least squares to the plain (signed) differences
    to the difference neighbours, and |g| (cos n a, sin n a), with a the angle of g from east, is averaged over the
    pooling neighbours like J. The average is large where the edges keep to n directions spaced evenly around the
    turn, and turns with them. These parts are angles in the local east and north directions: when a neighbour's
    part is added into a point's average, it is first turned by n times the angle between the two points' east
    directions. The vector gets each average times the order's weight, 8 / (3 pi) and the typical distance to the
    difference neighbours, which puts it on the scale of the first two components: for a single straight edge
    every order's part is then as long as the direction part, so weight 1 gives an order the same say.

    The gradient fit is unbiased however the neighbours lie, so the grid's own arrangement of points does not
    show up in these parts; the differences in J are absolute so that steepness at the scale of the grid counts,
    which a gradient would average away. Orders with weight 0 are left out, so without ``fold_weights`` the loss
    is the one of steps 1 to 3. The Triton kernels take at most two orders.

    Each member's vector is scored against the truth's with the energy score, which depends only on distances
    between vectors and so treats every direction alike. The scores are then scaled and reduced like the CRPS.

    Both neighbourhoods come from anemoi-graphs edge builders run on the data nodes, such as
    ``anemoi.graphs.edges.KNNEdges`` or ``anemoi.graphs.edges.CutOffEdges``, so the number of neighbours may
    differ between points. These builders count a point among its own neighbours; its difference to itself is
    left out, and in the average it has the largest weight. The model graph needs no extra edges.

    Differences between neighbouring points respond mostly to the finest scales the grid holds. For other scales,
    use the loss inside ``MultiscaleLossWrapper``; the averaging then spans enough wavelengths only for scales a
    few times the grid spacing, so give the coarse scales weight 0. Steepness is measured per typical distance to
    the difference neighbours, so its size matches a difference between neighbouring points.

    Only the neighbour lists and a few numbers per point are kept. The fit, the local directions and the
    averaging weights are worked out from the positions of the points whenever they are needed.

    Two backends work the score out. ``backend: torch`` writes it with plain PyTorch operations and leaves the
    backward pass to autograd: simple and obviously right, it runs anywhere and is the reference the kernels are
    tested against, but it keeps every neighbour difference for the backward pass, so it needs much memory.
    ``backend: triton`` uses the kernels in ``graph_orientation_kernels`` on the GPU, which have their backward
    pass written out and never write out the neighbour averages. Their backward pass adds the contributions of
    different points into the same place in whatever order the GPU runs them, so the gradients can differ from
    run to run in the last bits. ``chunk_variables`` sets how many variables are worked on at once.
    """

    needs_data_node_name: bool = True

    def __init__(
        self,
        graph_data: HeteroData,
        data_node_name: str = "data",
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
        """Build the neighbourhoods from the coordinates of the data nodes.

        Parameters
        ----------
        graph_data : HeteroData
            Graph whose ``data_node_name`` nodes hold the grid coordinates (latitude, longitude, in radians).
        data_node_name : str
            Node type of the data grid.
        difference_edges : Mapping, optional
            anemoi-graphs edge builder (``_target_`` and its arguments) whose edges into a point give the
            neighbours whose differences set the steepness in each direction. Every point needs at least 3 besides
            itself. Defaults to the 16 nearest points, the point itself among them.
        pooling_edges : Mapping, optional
            Edge builder whose edges into a point give the points over which the steepness is averaged. Defaults to
            the 128 nearest points.
        fair : bool
            Use the fair energy score, as for ``GraphVariogramScoreLoss``.
        steepness_weight : float
            Weight of the total steepness J_ee + J_nn in the scored vector, next to the two direction components.
            0 scores the direction components alone.
        steepness_fit : {"absolute", "squared"}
            "absolute" fits J to the absolute steepnesses; "squared" fits it to their squares and scores the
            matrix square root of the averaged J, see the class description.
        fold_weights : Mapping[int, float], optional
            Weight of the part of the steepness that repeats n times per turn, for each even order n of at least 4,
            such as ``{4: 1.0, 6: 1.0}`` for square blocks and for triangles and hexagons. Orders with weight 0 are
            left out. The Triton kernels take at most two orders.
        chunk_variables : int, optional
            Number of variables worked on at once in both passes. None works on all of them together.
        backend : {"torch", "triton"}
            "torch" works the score out with plain PyTorch operations and autograd, which needs much memory;
            "triton" with the kernels in ``graph_orientation_kernels``, on the GPU only, which need little.
        no_autocast : bool
            Compute the score without autocast.
        ignore_nans : bool
            Must be False: the neighbourhood averages cannot handle missing values.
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
        # Only the orders that count are fitted.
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

        # Steepness is measured per typical distance to the difference neighbours, along the local tangent plane.
        valid = difference_index >= 0
        step = points[np.where(valid, difference_index, 0)] - points[:, None]
        length = np.hypot(np.einsum("pnc, pc -> pn", step, east), np.einsum("pnc, pc -> pn", step, north))[valid]
        if length.min() <= 0.0:
            msg = "Some difference neighbours sit on the same place as their point; their direction is undefined."
            raise ValueError(msg)

        # Averaging weights (1 - (d / reach)^2)^2, with d the straight-line distance between the points and the
        # reach just beyond the farthest point averaged over, divided by their sum.
        in_pool = pooling_index >= 0
        distance_squared = np.where(
            in_pool,
            ((points[np.where(in_pool, pooling_index, 0)] - points[:, None]) ** 2).sum(-1),
            0.0,
        )
        inverse_reach_squared = 1.0 / (POOLING_REACH**2 * distance_squared.max(1))
        taper = np.where(in_pool, np.clip(1.0 - distance_squared * inverse_reach_squared[:, None], 0.0, None) ** 2, 0)

        # Per point: its position on the unit sphere, the x and y parts of its east direction (the z part is 0),
        # the inverse square of the distance at which its averaging weights reach zero, and the inverse of their
        # sum before normalising.
        geometry = np.concatenate(
            [points, east[:, :2], inverse_reach_squared[:, None], 1.0 / taper.sum(1, keepdims=True)],
            axis=-1,
        )
        self.register_buffer("difference_index", torch.from_numpy(difference_index), persistent=False)
        self.register_buffer("pooling_index", torch.from_numpy(pooling_index), persistent=False)
        # For each point, the points whose average it is part of, grouped by that point: the reverse of
        # pooling_index, for the backward pass of the Triton kernels.
        entries = np.flatnonzero(in_pool.ravel())
        averaged = pooling_index.ravel()[entries]
        order = np.argsort(averaged, kind="stable")
        reverse_start = np.concatenate([[0], np.cumsum(np.bincount(averaged, minlength=len(points)))])
        reverse_pooling = (entries[order] // pooling_index.shape[1]).astype(np.int32)
        self.register_buffer("reverse_start", torch.from_numpy(reverse_start), persistent=False)
        self.register_buffer("reverse_pooling", torch.from_numpy(reverse_pooling), persistent=False)
        self.register_buffer("geometry", torch.from_numpy(geometry), persistent=False)  # [point, 7], float64
        self.register_buffer("typical_length", torch.tensor([length.mean()], dtype=torch.float64), persistent=False)
        # Puts each n-fold part on the scale of the direction components, see the class description.
        self.fold_scales = [8.0 / (3.0 * np.pi) * float(length.mean()) * weight for weight in self.fold_weights]

    def _frames(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Position, east and north direction of each point, ``[point, 3]`` each."""
        points = self.geometry[:, :3]
        east = torch.cat([self.geometry[:, 3:5], torch.zeros_like(self.geometry[:, :1])], dim=-1)
        return points, east, torch.linalg.cross(points, east)

    def _steps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Neighbour of each slot (the point itself for empty slots), and the east and north parts of the step to it."""
        points, east, north = self._frames()
        rows = torch.arange(points.shape[0], device=points.device)
        valid = self.difference_index >= 0
        near = torch.where(valid, self.difference_index.long(), rows[:, None])
        step = points[near] - points[:, None]
        return near, valid, torch.einsum("pnc, pc -> pn", step, east), torch.einsum("pnc, pc -> pn", step, north)

    def _design(self) -> torch.Tensor:
        """Rows of the least-squares fit of J, ``[point, neighbour, 3]``.

        For the unit direction u towards each neighbour: u_e^2, u_n^2 and 2 u_e u_n. Empty slots have rows of zeros.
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

    def _validate_graph_grid_size(self, y_pred_ens: torch.Tensor) -> None:
        grid_size = y_pred_ens.shape[-2]
        if grid_size != self.geometry.shape[0]:
            msg = f"{self.__class__.__name__} is built for {self.geometry.shape[0]} grid points, got {grid_size}."
            raise ValueError(msg)

    def tables(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Fit, local directions and averaging matrix, worked out from the positions of the points.

        The plain PyTorch operations use these; the Triton kernels work the same numbers out as they go.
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
        # The squared fit takes the squared differences, so the factor per neighbour is squared as well.
        if self.squared:
            scale = scale**2
        fit = torch.linalg.solve(design.mT @ design, design.mT) * scale[:, None, :]  # [point, 3, neighbour]

        # J in three dimensions from (J_ee, J_nn, J_en), as the six distinct entries of a symmetric 3 x 3 matrix,
        # and the weights that read the scored vector (J_ee - J_nn, 2 J_en, w (J_ee + J_nn)) back from those entries.
        # With the squared fit they read (J_ee - J_nn, 2 J_en, J_ee + J_nn), from which ``square_root`` makes the
        # scored vector.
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
        row_starts = torch.arange(0, sources.numel() + 1, sources.shape[1], device=device)

        def averaging(values: torch.Tensor) -> torch.Tensor:
            return torch.sparse_csr_tensor(
                row_starts,
                sources.reshape(-1),
                values.reshape(-1).to(dtype),
                size=(n_points, n_points),
            )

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
            # Least-squares gradient (east, north) from the plain differences to the difference neighbours.
            steps = torch.stack([step_east, step_north], dim=-1) * valid[..., None]
            tables["gradient_fit"] = torch.linalg.solve(steps.mT @ steps, steps.mT).to(dtype)  # [point, 2, neighbour]
            # The angle by which each averaged point's east direction is turned from the averaging point's, in the
            # averaging point's tangent plane.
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
        """Averages ``matrix @ values`` over the grid axis of ``[..., grid, variable]``."""
        columns = values.movedim(-2, 0)
        averaged = torch.sparse.mm(matrix, columns.reshape(columns.shape[0], -1))
        return averaged.reshape(columns.shape).movedim(0, -2)

    @staticmethod
    def direction(values: torch.Tensor, tables: dict[str, torch.Tensor]) -> torch.Tensor:
        """Vectors ``[..., grid, component, variable]`` of fields ``[..., grid, variable]``, with plain operations.

        The components are J_ee - J_nn, 2 J_en and the weighted total steepness, then (c, s) of each fitted order;
        with the squared fit, the first three are those of the square root of J.
        """
        differences = values[..., tables["near"], :] - values[..., :, None, :]  # [..., grid, neighbour, v]
        steepness = differences**2 if tables["squared"] else differences.abs()
        local = torch.einsum("pcn, ...pnv -> ...pcv", tables["fit"], steepness)
        full = torch.einsum("...pcv, pce -> ...pev", local[..., :3, :], tables["basis"])  # [..., grid, 6, v]
        # Grid first and everything else side by side, as the sparse product needs.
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
        # |g| with a tiny amount added under the root, and the unit direction g / |g|, so that both stay finite
        # and have a finite slope where the gradient is zero.
        size = (gradient.real**2 + gradient.imag**2 + NORM_EPSILON).sqrt()
        unit = gradient / size
        unit_square = unit * unit
        parts = [vector]
        average = GraphOrientationScoreLoss._average
        folds = zip(tables["fold_turned"], tables["fold_orders"], tables["fold_scales"], strict=True)
        for (turned_cos, turned_sin), order, scale in folds:
            # |g| (cos n a, sin n a) = |g| (g / |g|)^n, the power multiplied out so that its slope at 0 is 0.
            power = unit_square
            for _ in range(order // 2 - 1):
                power = power * unit_square
            part = size * power
            c, s = part.real, part.imag
            # Each neighbour's part turned into the averaging point's directions, then averaged.
            c_averaged = average(turned_cos, c) - average(turned_sin, s)
            s_averaged = average(turned_sin, c) + average(turned_cos, s)
            parts.append(scale * torch.stack([c_averaged, s_averaged], dim=-2))
        return torch.cat(parts, dim=-2)

    @staticmethod
    def square_root(vector: torch.Tensor, steepness_weight: float) -> torch.Tensor:
        """Vector of the square root of Q from (Q_ee - Q_nn, 2 Q_en, Q_ee + Q_nn), all ``[..., grid, 3, v]``.

        Q has the eigenvalues (trace +- spread) / 2, spread = |(Q_ee - Q_nn, 2 Q_en)|; those below 0 are set to 0,
        which scales (Q_ee - Q_nn, 2 Q_en) by (larger - smaller) / spread of the eigenvalues kept. The vector of the
        square root is then ((Q_ee - Q_nn) / s, 2 Q_en / s, w s) of that matrix, see the class description.
        """
        a, b, trace = vector.unbind(-2)
        spread = (a**2 + b**2 + NORM_EPSILON).sqrt()
        larger = ((trace + spread) / 2.0).clamp(min=0.0)
        smaller = ((trace - spread) / 2.0).clamp(min=0.0)
        both = larger + smaller
        root = (larger * smaller + (ROOT_FLOOR * both) ** 2 + NORM_EPSILON).sqrt()
        s = (both + 2.0 * root + NORM_EPSILON).sqrt()
        strength = (larger - smaller) / (s * spread)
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
            # With more ranks than variables, some ranks score none. Their empty scores still come from the
            # prediction, so these ranks take part in the exchange of slopes between ranks in the backward pass.
            return y_pred_ens[:, :, 0]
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
    """Orientation score at each point from the Triton kernels, which have their backward pass written out.

    Ensembles ``[b, t, e, grid, v]`` and truths ``[b, t, grid, v]`` give scores ``[b, t, grid, v]``. The forward
    pass keeps the slope of each score with respect to each member's vector, three numbers per member and
    point, and the backward pass takes the incoming slope back to the fields from there. No slope is taken with
    respect to the truth.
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
        for chunk, slope in zip(loss.variable_chunks(pred.shape[-1]), slopes, strict=True):
            grad_pred[..., chunk] = orientation_backward(loss, pred[..., chunk].contiguous(), grad[..., chunk], slope)
        return grad_pred, None, None
