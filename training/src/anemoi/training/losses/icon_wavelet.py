# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Native, area-weighted ICON Haar-Morlet AMSE and its Anemoi loss interface."""

import hashlib
import logging
import math
from pathlib import Path
from typing import Literal
from typing import NamedTuple

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.distributed import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.graphs.projection_helpers import DEFAULT_DATASET_NAME
from anemoi.training.losses._icon_wavelet_directional import DirectionalAMSEComponents
from anemoi.training.losses._icon_wavelet_directional import IconDirectionalBank
from anemoi.training.losses._icon_wavelet_directional import stencil_adjoint
from anemoi.training.losses._icon_wavelet_directional import stencil_analysis
from anemoi.training.losses._icon_wavelet_grid import IconHierarchy
from anemoi.training.losses._icon_wavelet_grid import IconMorletStencils
from anemoi.training.losses._icon_wavelet_grid import load_icon_hierarchy
from anemoi.training.losses._icon_wavelet_grid import unit_vectors
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.utils.enums import TensorDim

LOGGER = logging.getLogger(__name__)
_INPUT_NDIM = len(TensorDim)
# Graph centres are stored as float32 radians. On the unit sphere this is about 13 m.
_CENTRE_TOLERANCE = 2e-6


class IconAMSEComponents(NamedTuple):
    """Unscaled scores per batch, lead time, ensemble member and variable."""

    nodal_mse: torch.Tensor
    residual_mse: torch.Tensor
    haar_detail_mse: torch.Tensor
    morlet_detail_mse: torch.Tensor
    haar_adjustment: torch.Tensor
    morlet_adjustment: torch.Tensor

    def blend(self, morlet_fraction: float) -> torch.Tensor:
        haar_fraction = 1 - morlet_fraction
        mse = self.residual_mse + morlet_fraction * self.morlet_detail_mse + haar_fraction * self.haar_detail_mse
        adjustment = morlet_fraction * self.morlet_adjustment + haar_fraction * self.haar_adjustment
        return mse + adjustment


def _band_amse(
    pred: torch.Tensor,
    target: torch.Tensor,
    dims: tuple[int, ...],
    rms_floor: float,
    *,
    quadratic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return coefficient MSE and the nonnegative, low-power-gated AMSE increment."""
    pred_power = pred.square().sum(dim=dims)
    target_power = target.square().sum(dim=dims)
    cross = (pred * target).sum(dim=dims)
    mse = (pred - target).square().sum(dim=dims) if quadratic else torch.zeros_like(pred_power)

    floor = rms_floor * rms_floor
    smaller_power = torch.minimum(pred_power, target_power)
    u = ((smaller_power - floor) / (3 * floor)).clamp(0, 1)
    gate = u.square() * (3 - 2 * u)
    # Clamped norms keep coherence and its gradients finite in empty bands.
    pred_amplitude = pred_power.clamp_min(floor).sqrt()
    target_amplitude = target_power.clamp_min(floor).sqrt()
    larger = torch.maximum(pred_amplitude, target_amplitude)
    smaller = torch.minimum(pred_amplitude, target_amplitude)
    coherence = (cross / larger / smaller).clamp(-1, 1)
    # Rationalized max(Pf, Pt) - sqrt(Pf*Pt) avoids cancellation at equal powers.
    excess = (pred_power - target_power).abs() * (larger / (pred_amplitude + target_amplitude))
    return mse, excess * gate * (2 * (1 - coherence))


class _IconWaveletStage(nn.Module):
    """One native refinement step, with buffers built outside the training forward."""

    def __init__(self, grid: IconHierarchy, level: int, support: int, dtype: torch.dtype) -> None:
        super().__init__()
        fine, coarse = grid.levels[level], grid.levels[level - 1]
        self.cell_count = len(fine.ids)
        child_rows = grid.children[level]
        coarse_weights = np.sqrt(fine.area[child_rows] / coarse.area[:, None])
        # A Householder reflection maps the area-normalized coarse direction to -e0.
        reflector = coarse_weights.copy()
        reflector[:, 0] += 1
        self.register_buffer("child_rows", torch.as_tensor(child_rows, dtype=torch.long), persistent=False)
        self.register_buffer("coarse_weights", torch.as_tensor(coarse_weights, dtype=dtype), persistent=False)
        self.register_buffer("reflector", torch.as_tensor(reflector, dtype=dtype), persistent=False)

        stencils = IconMorletStencils(fine, coarse, grid.radius, support)
        n_parents = len(coarse.area)
        indices = torch.empty((n_parents, support), dtype=torch.long)
        weights = torch.empty((n_parents, len(stencils.angles_deg), 2, support), dtype=dtype)
        for start in range(0, n_parents, 2048):
            stop = min(start + 2048, n_parents)
            rows, values = stencils.build(start, stop)
            indices[start:stop] = torch.as_tensor(rows)
            weights[start:stop, :, 0] = torch.as_tensor(values.real, dtype=dtype)
            weights[start:stop, :, 1] = torch.as_tensor(values.imag, dtype=dtype)
        self.register_buffer("morlet_indices", indices, persistent=False)
        self.register_buffer("morlet_weights", weights, persistent=False)

    def haar_restrict(self, field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = field[..., self.child_rows]
        coarse = (values * self.coarse_weights).sum(dim=-1)
        scale = (values * self.reflector).sum(dim=-1) / self.reflector[:, 0]
        detail = values[..., 1:] - scale[..., None] * self.reflector[:, 1:]
        return detail, coarse

    def morlet_detail(self, field: torch.Tensor) -> torch.Tensor:
        return stencil_analysis(field, self.morlet_indices, self.morlet_weights)

    def morlet_adjoint(self, detail: torch.Tensor) -> torch.Tensor:
        return stencil_adjoint(detail, self.morlet_indices, self.morlet_weights, self.cell_count)

    def restrict(self, field: torch.Tensor) -> torch.Tensor:
        return (field[..., self.child_rows] * self.coarse_weights).sum(dim=-1)

    def restriction_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        values = (field[..., None] * self.coarse_weights).flatten(-2)
        # Child groups partition the fine level, so no accumulation is needed.
        return values.new_empty(values.shape).scatter_(-1, self.child_rows.flatten().expand_as(values), values)


def _icon_cell_order(graph_data: HeteroData | None, data_node_name: str, grid: IconHierarchy) -> np.ndarray:
    """Return the graph row for each native cell using a checked coordinate bijection."""
    if graph_data is None or data_node_name not in graph_data.node_types:
        msg = f"ICONWaveletAMSELoss requires the model graph and its data node {data_node_name!r}"
        raise ValueError(msg)
    centres = grid.levels[grid.top].centres
    coordinates = graph_data[data_node_name].get("x")
    if coordinates is None or coordinates.shape != (len(centres), 2):
        msg = (
            f"Graph node {data_node_name!r} must contain all {len(centres)} ICON cell centres as (lat, lon) in radians"
        )
        raise ValueError(msg)
    lat, lon = coordinates.detach().cpu().double().numpy().T
    if not np.isfinite(lat).all() or not np.isfinite(lon).all() or np.any(np.abs(lat) > np.pi / 2 + _CENTRE_TOLERANCE):
        msg = f"Graph node {data_node_name!r} contains invalid ICON coordinates in radians"
        raise ValueError(msg)
    distances, rows = cKDTree(centres).query(unit_vectors(lon, lat), k=2, distance_upper_bound=_CENTRE_TOLERANCE)
    native_for_graph = rows[:, 0]
    if (
        not np.isfinite(distances[:, 0]).all()
        or np.isfinite(distances[:, 1]).any()
        or len(np.unique(native_for_graph)) != len(centres)
    ):
        msg = f"Graph node {data_node_name!r} does not have a one-to-one coordinate match to the native ICON grid"
        raise ValueError(msg)
    graph_for_native = np.empty_like(native_for_graph)
    graph_for_native[native_for_graph] = np.arange(len(centres))
    return graph_for_native


def _validate_directional_options(method: str, cache_path: str | Path | None, degree: int) -> None:
    if method not in ("blend", "direct", "complete"):
        msg = "ICON wavelet method must be blend, direct or complete"
        raise ValueError(msg)
    if method != "blend" and cache_path is None:
        msg = "Set directional_cache_path to the offline cache for direct or complete"
        raise ValueError(msg)
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        msg = "completion_degree must be a positive integer"
        raise ValueError(msg)


class ICONWaveletAMSELoss(BaseLoss):
    """Gated Haar-Morlet AMSE for complete, regularly refined global ICON cell grids.

    Prediction and target must be on the model graph and in the same normalized
    variable units. Grid areas are part of the transform; non-spatial loss
    scalers are applied after comparing coefficients. The coarse residual is
    counted once, independently of the blend fraction.

    Set ``input_level`` when the graph uses a coarser global level from the
    source ICON file, as with ``ICONCellGridNodes(max_level=...)``.
    ``direct`` and ``complete`` share a fitted short-wave cache prepared offline.
    """

    needs_graph_data = True
    needs_data_node_name = True

    def __init__(
        self,
        grid_path: str | Path,
        bottom_level: int,
        *,
        input_level: int | None = None,
        graph_data: HeteroData | None = None,
        data_node_name: str = DEFAULT_DATASET_NAME,
        expected_grid_uuid: str | None = None,
        method: Literal["blend", "direct", "complete"] = "blend",
        directional_cache_path: str | Path | None = None,
        completion_degree: int = 4,
        morlet_fraction: float = 0.5,
        support: int = 64,
        rms_floor: float = 1e-3,
        precision: Literal["float32", "float64"] = "float32",
        ignore_nans: bool = False,
    ) -> None:
        super().__init__()
        self.supports_sharding = False
        if ignore_nans:
            msg = "ICONWaveletAMSELoss requires complete fields; ignore_nans is unsupported"
            raise ValueError(msg)
        if not 0 <= morlet_fraction <= 1:
            msg = "morlet_fraction must be between zero and one"
            raise ValueError(msg)
        if precision not in ("float32", "float64"):
            msg = "ICONWaveletAMSELoss precision must be float32 or float64"
            raise ValueError(msg)
        dtype = torch.float64 if precision == "float64" else torch.float32
        finfo = torch.finfo(dtype)
        if not math.sqrt(finfo.tiny) <= rms_floor <= math.sqrt(finfo.max / 4):
            msg = "rms_floor must be positive with representable squared power"
            raise ValueError(msg)
        if isinstance(bottom_level, bool) or not isinstance(bottom_level, int):
            msg = "bottom_level must be an integer ICON refinement level"
            raise TypeError(msg)
        if input_level is not None and (isinstance(input_level, bool) or not isinstance(input_level, int)):
            msg = "input_level must be an integer ICON refinement level or None"
            raise TypeError(msg)
        if isinstance(support, bool) or not isinstance(support, int) or support < 8:
            msg = "Morlet support must be an integer of at least eight cells"
            raise ValueError(msg)
        _validate_directional_options(method, directional_cache_path, completion_degree)

        grid = load_icon_hierarchy(grid_path, bottom_level, expected_grid_uuid, input_level=input_level)
        rows = _icon_cell_order(graph_data, data_node_name, grid)
        self.grid_uuid = grid.uuid
        self.grid_order_fingerprint = hashlib.sha256(grid.uuid.encode() + rows.astype("<i8").tobytes()).hexdigest()
        LOGGER.info(
            "ICON wavelet loss for node %s: B%02d→B%02d from source B%02d, grid %s, order SHA-256 %s",
            data_node_name,
            grid.top,
            bottom_level,
            grid.source_top,
            self.grid_uuid,
            self.grid_order_fingerprint,
        )
        self.register_buffer("graph_rows", torch.as_tensor(rows, dtype=torch.long), persistent=False)
        area = grid.levels[grid.top].area
        self.register_buffer("sqrt_area", torch.as_tensor(np.sqrt(area / area.sum()), dtype=dtype), persistent=False)
        self.directional = None
        if method != "blend":
            degree = completion_degree if method == "complete" else None
            self.directional = IconDirectionalBank(directional_cache_path, grid, support, dtype, degree)
            LOGGER.info(
                "ICON directional loss: method=%s, degree=%s, spectral estimate=%.9g",
                method,
                degree,
                self.directional.upper,
            )
        self.stages = nn.ModuleList(
            _IconWaveletStage(grid, level, support, dtype) for level in range(grid.top, bottom_level, -1)
        )
        self.method = method
        self.morlet_fraction = morlet_fraction
        self.rms_floor = rms_floor

    def add_scaler(self, dimension: int | tuple[int, ...], scaler: torch.Tensor, *, name: str | None = None) -> None:
        if isinstance(dimension, int):
            dims = tuple(dimension + i for i in range(torch.as_tensor(scaler).ndim))
        else:
            dims = tuple(dimension)
        if any(-_INPUT_NDIM <= dim < _INPUT_NDIM and dim % _INPUT_NDIM == TensorDim.GRID for dim in dims):
            msg = f"Remove GRID scaler {name!r} from ICONWaveletAMSELoss; it already uses native cell areas"
            raise ValueError(msg)
        super().add_scaler(dimension, scaler, name=name)

    def components(self, pred: torch.Tensor, target: torch.Tensor) -> IconAMSEComponents | DirectionalAMSEComponents:
        """Return full-grid diagnostics before applying Anemoi loss scalers or reductions."""
        if (
            pred.ndim != _INPUT_NDIM
            or target.ndim != _INPUT_NDIM
            or pred.shape[: TensorDim.ENSEMBLE_DIM] != target.shape[: TensorDim.ENSEMBLE_DIM]
            or pred.shape[TensorDim.GRID :] != target.shape[TensorDim.GRID :]
            or target.size(TensorDim.ENSEMBLE_DIM) not in (1, pred.size(TensorDim.ENSEMBLE_DIM))
            or pred.size(TensorDim.GRID) != self.graph_rows.numel()
            or not pred.is_floating_point()
            or not target.is_floating_point()
        ):
            msg = "Expected complete ICON floating fields [batch, time, ensemble, grid, variables]"
            raise ValueError(msg)
        if self.sqrt_area.dtype not in (torch.float32, torch.float64):
            msg = "Keep ICON wavelet buffers in FP32 or FP64 when using mixed precision"
            raise ValueError(msg)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            target = target.expand_as(pred)
            pred = self._area_normalized_fields(pred)
            target = self._area_normalized_fields(target)
            if self.directional is not None:
                return self._directional_components(pred, target, self.directional)
            return self._components(pred, target)

    def _area_normalized_fields(self, fields: torch.Tensor) -> torch.Tensor:
        native_fields = fields.index_select(TensorDim.GRID, self.graph_rows).transpose(-1, -2)
        return native_fields.to(dtype=self.sqrt_area.dtype) * self.sqrt_area

    def _components(self, pred: torch.Tensor, target: torch.Tensor) -> IconAMSEComponents:
        nodal = (pred - target).square().sum(dim=-1)
        haar_mse = morlet_mse = haar_extra = morlet_extra = torch.zeros_like(nodal)
        for stage in self.stages:
            # Pool positions and quadratures, retaining the six independent directions.
            mse, extra = _band_amse(stage.morlet_detail(pred), stage.morlet_detail(target), (-3, -1), self.rms_floor)
            morlet_mse = morlet_mse + mse.sum(dim=-1)
            morlet_extra = morlet_extra + extra.sum(dim=-1)
            pred_detail, pred = stage.haar_restrict(pred)
            target_detail, target = stage.haar_restrict(target)
            # Pool all three Haar contrasts; the choice of contrast basis is arbitrary.
            mse, extra = _band_amse(pred_detail, target_detail, (-2, -1), self.rms_floor)
            haar_mse = haar_mse + mse
            haar_extra = haar_extra + extra
        residual = (pred - target).square().sum(dim=-1)
        return IconAMSEComponents(nodal, residual, haar_mse, morlet_mse, haar_extra, morlet_extra)

    def _directional_components(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        bank: IconDirectionalBank,
    ) -> DirectionalAMSEComponents:
        complete = self.method == "complete"
        nodal = (pred - target).square().sum(dim=-1)
        zero = torch.zeros_like(nodal)
        directional_mse, morlet_extra = zero, zero
        short_mse, short_extra = _band_amse(
            bank.short_detail(pred) * bank.score_scale,
            bank.short_detail(target) * bank.score_scale,
            (-3, -1),
            self.rms_floor,
            quadratic=complete,
        )
        p, t = pred, target
        for index, stage in enumerate(self.stages):
            mse, extra = _band_amse(
                stage.morlet_detail(p) * bank.score_scale,
                stage.morlet_detail(t) * bank.score_scale,
                (-3, -1),
                self.rms_floor,
                quadratic=complete,
            )
            directional_mse = directional_mse + mse.sum(dim=-1)
            morlet_extra = morlet_extra + extra.sum(dim=-1)
            if index < len(self.stages) - 1:
                p, t = stage.restrict(p), stage.restrict(t)

        short_extra = short_extra.sum(dim=-1)
        if not complete:
            return DirectionalAMSEComponents(nodal, nodal, morlet_extra, short_extra, zero)

        pred, target = bank.correct(pred, self.stages), bank.correct(target, self.stages)
        quadratic = directional_mse + short_mse.sum(dim=-1)
        haar_extra = zero
        for stage in self.stages:
            pred_detail, pred = stage.haar_restrict(pred)
            target_detail, target = stage.haar_restrict(target)
            mse, extra = _band_amse(pred_detail, target_detail, (-2, -1), self.rms_floor)
            quadratic = quadratic + mse
            haar_extra = haar_extra + extra
        quadratic = quadratic + (pred - target).square().sum(dim=-1)
        return DirectionalAMSEComponents(nodal, quadratic, morlet_extra, short_extra, haar_extra)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        if grid_shard_slice is not None or (group is not None and torch.distributed.get_world_size(group) > 1):
            msg = "ICONWaveletAMSELoss requires a full grid on one rank per model"
            raise ValueError(msg)
        terms = self.components(pred, target)
        score = terms.blend(self.morlet_fraction) if isinstance(terms, IconAMSEComponents) else terms.total
        score = score.unsqueeze(TensorDim.GRID)
        scalers = self.scaler if not without_scalers else self.scaler.without(without_scalers)
        # The singleton grid axis preserves Anemoi's reduction layout. ScaleTensor
        # applies non-spatial scalers without requiring a redundant grid scaler.
        score = scalers.scale_iteratively(score, subset_indices=scaler_indices)
        return self.reduce(score, squash=squash, squash_mode=squash_mode)
