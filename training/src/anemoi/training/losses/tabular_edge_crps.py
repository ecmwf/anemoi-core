# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Neighbourhood (edge) CRPS for tabular observations.

The tabular counterpart of :class:`~anemoi.training.losses.graph_edge_crps.GraphEdgeCRPSLoss`: the
almost-fair CRPS of the differences ``x_j - x_i`` between each report ``i`` and its nearest
neighbours ``j``. The reports change from sample to sample, so the neighbourhood graph is built per
sample from the report coordinates instead of being read from the model graph.
"""

import weakref
from typing import TYPE_CHECKING

import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.losses.graph_edge_crps import edge_crps_node_scores
from anemoi.training.utils.enums import TensorDim

try:  # anemoi-graphs with the segmented k-nearest-neighbour search (Triton kernels on CUDA)
    from anemoi.graphs.edges.builders.euclidean.segment_knn import km_to_chord
    from anemoi.graphs.edges.builders.euclidean.segment_knn import segment_knn_edges
except ImportError:  # older anemoi-graphs: the brute-force search in this module
    segment_knn_edges = None

if TYPE_CHECKING:
    from anemoi.models.data import Source
    from anemoi.models.data import TensorLayout

EARTH_RADIUS_KM = 6371.0


def _unit_sphere(coordinates: torch.Tensor) -> torch.Tensor:
    """Latitude/longitude in radians, shape ``(N, 2)``, to unit vectors, shape ``(N, 3)``, in float64."""
    lat, lon = coordinates.to(torch.float64).unbind(-1)
    return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=-1)


@torch.no_grad()
def tabular_neighbour_edges(
    coordinates: torch.Tensor,
    *,
    num_neighbours: int,
    min_distance_km: float,
    max_distance_km: float,
    windows: tuple[slice, ...] | None = None,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Edges from each report to its nearest neighbours in the same time window.

    For every report (the edge destination) the ``num_neighbours`` nearest other reports (the
    sources) between ``min_distance_km`` (exclusive) and ``max_distance_km`` (inclusive) are kept,
    by great-circle distance. Pairs closer than ``min_distance_km`` are left out: co-located reports
    (the same site reporting twice) differ by observation error only, which no model can predict.

    With an anemoi-graphs that has it, the search is
    :func:`anemoi.graphs.edges.builders.euclidean.segment_knn.segment_knn_edges`: on CUDA a Triton
    kernel (a cell list bounded by ``max_distance_km`` for large windows), all windows in one call,
    distances from float32 coordinate differences (exact to under a metre); on the CPU float64
    brute force. Otherwise it is the float64 brute force below (``N`` up to a few 10^4 reports per
    window; memory ``chunk_size x N``).

    Parameters
    ----------
    coordinates : torch.Tensor
        Report latitudes and longitudes in radians, shape ``(N, 2)``.
    num_neighbours : int
        Maximum number of neighbours per report.
    min_distance_km, max_distance_km : float
        Distance range of the neighbours kept.
    windows : tuple[slice, ...], optional
        Time windows as slices of the report axis; edges never join two windows. ``None`` is one window.
    chunk_size : int
        Reports whose distances are computed at once.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``source_index`` and ``destination_index``, shape ``(num_edges,)``, int64.
    """
    num_reports = coordinates.shape[0]
    device = coordinates.device
    windows = windows or (slice(0, num_reports),)
    xyz = _unit_sphere(coordinates)
    if segment_knn_edges is not None:
        return _segment_knn_neighbour_edges(xyz, windows, num_neighbours, min_distance_km, max_distance_km)
    # great-circle distance d <-> chord c = 2 sin(d / 2R)
    min_chord = 2.0 * torch.sin(torch.tensor(min_distance_km / (2.0 * EARTH_RADIUS_KM), dtype=torch.float64))
    max_chord = 2.0 * torch.sin(
        torch.tensor(min(max_distance_km / (2.0 * EARTH_RADIUS_KM), torch.pi / 2), dtype=torch.float64),
    )

    sources, destinations = [], []
    for window in windows:
        start, stop, _ = window.indices(num_reports)
        points = xyz[start:stop]
        n = points.shape[0]
        k = min(num_neighbours, n - 1)
        if k <= 0:
            continue
        for row_start in range(0, n, chunk_size):
            rows = points[row_start : row_start + chunk_size]
            chord = torch.cdist(rows, points)
            row_ids = torch.arange(rows.shape[0], device=device)
            chord[row_ids, row_ids + row_start] = torch.inf  # no self edges
            chord = chord.masked_fill(chord <= min_chord.to(device), torch.inf)
            distance, neighbour = torch.topk(chord, k, dim=1, largest=False)
            keep = distance <= max_chord.to(device)
            destination = (row_ids + row_start).unsqueeze(1).expand_as(neighbour)
            sources.append(neighbour[keep] + start)
            destinations.append(destination[keep] + start)

    if not sources:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty.clone()
    return torch.cat(sources), torch.cat(destinations)


def _segment_knn_neighbour_edges(
    xyz: torch.Tensor,
    windows: tuple[slice, ...],
    num_neighbours: int,
    min_distance_km: float,
    max_distance_km: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`tabular_neighbour_edges` by ``segment_knn_edges``, one segment per window."""
    num_reports = xyz.shape[0]
    bounds = [window.indices(num_reports) for window in windows]
    if any(step != 1 for _, _, step in bounds):
        msg = f"time windows must be contiguous slices, got {windows}"
        raise ValueError(msg)
    starts = [start for start, _, _ in bounds]
    lengths = [max(stop - start, 0) for start, stop, _ in bounds]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    if starts == offsets[:-1] and offsets[-1] == num_reports:
        # the windows cover the reports in order, as they do in a sample: no gather needed
        points, report_of = xyz, None
    else:
        report_of = torch.cat(
            [torch.arange(s, s + n, device=xyz.device) for s, n in zip(starts, lengths, strict=True)],
        )
        points = xyz[report_of]
    source, destination = segment_knn_edges(
        points,
        num_neighbours,
        offsets=offsets,
        min_chord=km_to_chord(min_distance_km, EARTH_RADIUS_KM),
        max_chord=km_to_chord(max_distance_km, EARTH_RADIUS_KM),
    )
    if report_of is not None:
        source, destination = report_of[source], report_of[destination]
    return source, destination


# Neighbour graphs by report-coordinate tensor. A step calls the loss on the same target once for the
# training loss and once per variable selection of every validation metric; the graph is built once.
# An entry is dropped when its coordinate tensor is freed, and an in-place change of the tensor
# (its version counter) misses the cache, so a graph is never reused for other coordinates.
_NEIGHBOUR_EDGES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def cached_tabular_neighbour_edges(
    coordinates: torch.Tensor,
    *,
    device: torch.device,
    num_neighbours: int,
    min_distance_km: float,
    max_distance_km: float,
    windows: tuple[slice, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`tabular_neighbour_edges` on ``device``, cached for the lifetime of ``coordinates``."""
    num_reports = coordinates.shape[0]
    window_key = None if windows is None else tuple(window.indices(num_reports) for window in windows)
    key = (
        id(coordinates),
        # Inference tensors (trainer.validate runs under torch.inference_mode) have no version counter;
        # they cannot be modified in place outside inference mode, so their identity is enough.
        None if coordinates.is_inference() else coordinates._version,
        num_reports,
        str(device),
        num_neighbours,
        min_distance_km,
        max_distance_km,
        window_key,
    )
    edges = _NEIGHBOUR_EDGES.get(key)
    if edges is None:
        edges = tabular_neighbour_edges(
            coordinates.to(device),
            num_neighbours=num_neighbours,
            min_distance_km=min_distance_km,
            max_distance_km=max_distance_km,
            windows=windows,
        )
        _NEIGHBOUR_EDGES[key] = edges
        weakref.finalize(coordinates, _NEIGHBOUR_EDGES.pop, key, None)
    return edges


class TabularEdgeCRPSLoss(BaseLoss):
    """Almost-fair CRPS of the differences between neighbouring tabular observations.

    For each report the loss is the mean, over its valid neighbours, of the almost-fair CRPS of the
    ensemble of differences ``x_j - x_i`` against the observed difference, as in
    :class:`~anemoi.training.losses.graph_edge_crps.GraphEdgeCRPSLoss`. Unlike the point-wise CRPS it
    scores the spatial structure of the ensemble (gradients between stations, coherence of the member
    perturbations), but it is blind to an offset shared by all reports: combine it with
    :class:`~anemoi.training.losses.CRPS` in a :class:`~anemoi.training.losses.combined.CombinedLoss`.

    An edge enters the score for a variable only if both reports observe it; the loss is the mean over
    the reports that have at least one such edge, per variable. Tabular datasets only, and the target
    must not be split across ranks (neighbours could be on another rank).
    """

    def __init__(
        self,
        alpha: float = 0.95,
        num_neighbours: int = 8,
        min_distance_km: float = 2.0,
        max_distance_km: float = 150.0,
        no_autocast: bool = True,
        ignore_nans: bool = True,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Neighbourhood CRPS for tabular observations.

        Parameters
        ----------
        alpha : float
            Fair (1) to standard (0) CRPS interpolation, as in :class:`~anemoi.training.losses.CRPS`.
        num_neighbours : int
            Maximum number of neighbours per report.
        min_distance_km : float
            Neighbours at this distance or closer are left out (co-located reports).
        max_distance_km : float
            Neighbours farther than this are left out.
        no_autocast : bool
            Accepted for interface compatibility: the score is always computed in at least float32.
        ignore_nans : bool
            Must be ``True``: observations are missing for many variables.
        """
        if not ignore_nans:
            msg = f"{self.__class__.__name__} requires ignore_nans=True: tabular observations have missing values."
            raise ValueError(msg)
        super().__init__(ignore_nans=ignore_nans)
        if not 0.0 <= alpha <= 1.0:
            msg = f"alpha must be in the range [0, 1], got {alpha}"
            raise ValueError(msg)
        if num_neighbours < 1:
            msg = f"num_neighbours must be at least 1, got {num_neighbours}"
            raise ValueError(msg)
        if not 0.0 <= min_distance_km < max_distance_km:
            msg = f"Need 0 <= min_distance_km < max_distance_km, got {min_distance_km} and {max_distance_km}"
            raise ValueError(msg)
        self.alpha = alpha
        self.num_neighbours = num_neighbours
        self.min_distance_km = min_distance_km
        self.max_distance_km = max_distance_km
        self.no_autocast = no_autocast

    @property
    def name(self) -> str:
        if self.alpha == 1.0:
            return "ftabular_edge_crps"
        if self.alpha == 0.0:
            return "tabular_edge_crps"
        return f"aftabular_edge_crps{self.alpha:.2f}"

    def forward(
        self,
        pred: "Source",
        target: "Source",
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        **kwargs,
    ) -> torch.Tensor:
        if not target.is_tabular:
            msg = f"{self.__class__.__name__} applies to tabular datasets only; got {target.name!r}."
            raise TypeError(msg)
        if target.is_sharded:
            msg = (
                f"{self.__class__.__name__} does not support a target split across ranks "
                f"(dataset {target.name!r}): neighbours may sit on another rank. Use one GPU per model."
            )
            raise NotImplementedError(msg)

        # Each sample's report coordinates and time windows, to build its neighbourhood graph.
        per_sample_kwargs = dict(kwargs.pop("per_sample_kwargs", None) or {})
        per_sample_kwargs["edge_coordinates"] = list(target.coordinates)
        per_sample_kwargs["edge_windows"] = list(target.boundaries)
        return self._apply_pairwise(
            pred,
            target,
            self._evaluate_loss_tensor,
            squash=squash,
            scaler_indices=scaler_indices,
            without_scalers=without_scalers,
            grid_shard_slice=grid_shard_slice,
            group=group,
            squash_mode=squash_mode,
            per_sample_kwargs=per_sample_kwargs,
            **kwargs,
        )

    def _forward_impl(
        self,
        y_pred: torch.Tensor,
        y_target: torch.Tensor,
        layout: "TensorLayout",
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,  # noqa: ARG002 - the target is never split (see forward)
        squash_mode: Squash_mode = "sum",
        edge_coordinates: torch.Tensor | None = None,
        edge_windows: tuple[slice, ...] | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        if edge_coordinates is None:
            msg = f"{self.__class__.__name__} needs the report coordinates; call it on tabular sources."
            raise ValueError(msg)
        layout = layout.normalized(y_pred.ndim)
        if y_pred.ndim != 3 or not layout.has_axis(TensorDim.ENSEMBLE_DIM):
            msg = (
                f"{self.__class__.__name__} needs per-sample (ensemble, grid, variables) values; got layout {layout!r}."
            )
            raise ValueError(msg)
        ensemble_axis = layout.axis(TensorDim.ENSEMBLE_DIM)
        grid_axis = layout.axis(TensorDim.GRID)
        variable_axis = layout.axis(TensorDim.VARIABLE)
        if y_pred.shape[ensemble_axis] < 2:
            msg = f"{self.__class__.__name__} needs at least 2 ensemble members; got {y_pred.shape[ensemble_axis]}."
            raise ValueError(msg)

        # (E, N, V) prediction and (N, V) target, as (1, 1, E, N, V) / (1, 1, N, V) for the shared kernel.
        pred = y_pred.permute(ensemble_axis, grid_axis, variable_axis)
        target = y_target.permute(ensemble_axis, grid_axis, variable_axis)[0]

        source_index, destination_index = cached_tabular_neighbour_edges(
            edge_coordinates,
            device=pred.device,
            num_neighbours=self.num_neighbours,
            min_distance_km=self.min_distance_km,
            max_distance_km=self.max_distance_km,
            windows=edge_windows,
        )
        edge_weights = torch.ones(source_index.shape[0], dtype=pred.dtype, device=pred.device)
        scores = edge_crps_node_scores(
            pred[None, None],
            target[None, None],
            source_index,
            destination_index,
            edge_weights,
            alpha=self.alpha,
            ignore_nans=True,
            row_normalize=True,
        )[0, 0]  # (N, V): NaN for reports without a valid neighbour

        scored = torch.isfinite(scores)
        valid_counts = scored.sum(dim=0)
        # Zero (not drop) unscored reports, keeping the graph connected to the prediction.
        scores = torch.where(scored, scores, torch.zeros_like(scores)) + 0.0 * pred.sum(dim=0)

        # Back to the source layout with a singleton ensemble axis, as the point-wise CRPS returns.
        to_layout = torch.argsort(torch.tensor([ensemble_axis, grid_axis, variable_axis])).tolist()
        scores = scores.unsqueeze(0).permute(*to_layout)
        scores = self.scale(
            scores,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=grid_shard_slice,
        )
        return self.reduce(
            scores,
            layout=layout,
            squash=squash,
            squash_mode=squash_mode,
            valid_counts=self._counts_like(valid_counts, scores, layout, scaler_indices),
        )
