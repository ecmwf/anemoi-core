# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Geometry for wavelet analysis on the native, globally refined ICON grid."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from pathlib import Path

    from netCDF4 import Dataset


def unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Convert spherical coordinates in radians to Cartesian unit vectors."""
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


@dataclass(frozen=True)
class IconLevel:
    ids: np.ndarray
    triangles: np.ndarray
    centres: np.ndarray
    area: np.ndarray


@dataclass(frozen=True)
class IconHierarchy:
    source_top: int
    top: int
    levels: dict[int, IconLevel]
    children: dict[int, np.ndarray]
    radius: float
    uuid: str
    vertices: np.ndarray


def _read_indices(dataset: Dataset, name: str, size: int) -> np.ndarray:
    indices = np.asarray(dataset[name][:], dtype=np.int32)
    if np.any((indices < 1) | (indices > size)):
        msg = f"{name} has indices outside [1, {size}]"
        raise ValueError(msg)
    return indices - 1


def _neighbours(triangles: np.ndarray, vertex_count: int) -> np.ndarray:
    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    codes = edges.min(axis=1).astype(np.int64) * vertex_count + edges.max(axis=1)
    order = np.argsort(codes)
    sorted_codes = codes[order]
    if (
        len(order) % 2
        or not np.array_equal(sorted_codes[::2], sorted_codes[1::2])
        or np.any(sorted_codes[1:-1:2] == sorted_codes[2::2])
    ):
        msg = "Every reconstructed ICON edge must have exactly two incident triangles"
        raise ValueError(msg)
    result = np.empty(len(order), dtype=np.int32)
    result[order] = order.reshape(-1, 2)[:, ::-1].ravel() // 3
    return result.reshape(-1, 3)


def _coarsen(
    fine: IconLevel,
    level: int,
    neighbours: np.ndarray,
    cell_birth: np.ndarray,
    vertex_birth: np.ndarray,
    vertices: np.ndarray,
) -> tuple[IconLevel, np.ndarray]:
    # A surviving cell ID belongs to the central child; its neighbours are the corner children.
    old = vertex_birth[fine.triangles] < level
    central = np.flatnonzero(cell_birth[fine.ids - 1] < level)
    if not np.array_equal(central, np.flatnonzero(~old.any(axis=1))):
        msg = "Surviving ICON IDs do not agree with the central-child triangles"
        raise ValueError(msg)
    corners = neighbours[central]
    if not np.all(old[corners].sum(axis=2) == 1):
        msg = "Each neighbour of an ICON central child must contain one old vertex"
        raise ValueError(msg)
    children = np.column_stack((central, corners)).astype(np.int32)
    if not np.all(np.bincount(children.ravel(), minlength=fine.ids.size) == 1):
        msg = "ICON child groups do not partition the fine level"
        raise ValueError(msg)
    central_vertices = fine.triangles[central][:, None, :, None]
    corner_vertices = fine.triangles[corners][:, :, None, :]
    if not np.all((central_vertices == corner_vertices).any(axis=-1).sum(axis=-1) == 2):
        msg = "An ICON central child and its corner neighbour must share an edge"
        raise ValueError(msg)

    triangles = fine.triangles[corners][old[corners]].reshape(-1, 3)
    if np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0):
        msg = "A reconstructed ICON parent has repeated vertices"
        raise ValueError(msg)
    xyz = vertices[triangles]
    orientation = np.einsum("ni,ni->n", np.cross(xyz[:, 0], xyz[:, 1]), xyz[:, 2])
    if np.any(orientation == 0):
        msg = "A reconstructed ICON parent triangle is degenerate"
        raise ValueError(msg)
    flip = orientation < 0
    triangles[flip, 1:] = triangles[flip, 1:][:, ::-1]
    centres = xyz.sum(axis=1)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    return IconLevel(fine.ids[central], triangles, centres, fine.area[children].sum(axis=1)), children


def _area_m2(dataset: Dataset, radius: float) -> np.ndarray:
    area = np.asarray(dataset["cell_area"][:], dtype=np.float64)
    if not np.all(np.isfinite(area) & (area > 0)):
        msg = "ICON cell areas must be finite and positive"
        raise ValueError(msg)
    if np.isclose(area.sum(), 4 * np.pi * radius**2, rtol=1e-5, atol=0):
        return area
    if np.isclose(area.sum(), 4 * np.pi, rtol=1e-5, atol=0):
        return area * radius**2
    msg = "ICON cell areas do not close to a sphere in m² or steradians"
    raise ValueError(msg)


def _analysis_level(source_top: int, input_level: int | None, bottom_level: int) -> int:
    top = source_top if input_level is None else input_level
    if not 1 <= top <= source_top:
        msg = f"input_level must be in [1, {source_top}] for this ICON grid file"
        raise ValueError(msg)
    if not 0 <= bottom_level < top:
        msg = f"bottom_level must be in [0, {top}) for the selected ICON input level"
        raise ValueError(msg)
    return top


def load_icon_hierarchy(
    path: str | Path,
    bottom_level: int,
    expected_grid_uuid: str | None,
    *,
    input_level: int | None = None,
) -> IconHierarchy:
    """Reconstruct the analysis levels, preserving source centres for the input cell IDs."""
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        msg = "Reading an ICON grid requires netCDF4; install anemoi-training[icon-wavelet]"
        raise ImportError(msg) from exc

    with Dataset(path) as dataset:
        dataset.set_auto_mask(False)
        source_top, root = int(dataset.grid_level), int(dataset.grid_root)
        top = _analysis_level(source_top, input_level, bottom_level)
        uuid = str(dataset.uuidOfHGrid)
        if expected_grid_uuid is not None and uuid.lower() != expected_grid_uuid.lower():
            msg = f"ICON grid UUID {uuid!r} does not match expected_grid_uuid {expected_grid_uuid!r}"
            raise ValueError(msg)
        n_cells, n_vertices = len(dataset.dimensions["cell"]), len(dataset.dimensions["vertex"])
        if n_cells != 20 * root**2 * 4**source_top:
            msg = "Expected a complete, regularly refined global ICON grid"
            raise ValueError(msg)
        ids = np.asarray(dataset["cell_index"][:], dtype=np.int32)
        if not np.array_equal(ids, np.arange(1, n_cells + 1)) or not np.array_equal(
            dataset["vertex_index"][:],
            np.arange(1, n_vertices + 1),
        ):
            msg = "ICON cell and vertex IDs must index file rows"
            raise ValueError(msg)

        radius = float(dataset.semi_major_axis)
        if not np.isfinite(radius) or radius <= 0:
            msg = "ICON grid semi_major_axis must be finite and positive"
            raise ValueError(msg)
        # Preserve the native coordinate precision for stencil construction.
        vertices = unit_vectors(dataset["vlon"][:], dataset["vlat"][:])
        fine = IconLevel(
            ids,
            _read_indices(dataset, "vertex_of_cell", n_vertices).T,
            unit_vectors(dataset["clon"][:], dataset["clat"][:]),
            _area_m2(dataset, radius),
        )
        neighbours = _read_indices(dataset, "neighbor_cell_index", n_cells).T
        cell_birth = dataset["refinement_level_c"][:]
        vertex_birth = dataset["refinement_level_v"][:]

    source_centres = fine.centres
    levels, children = {}, {}
    for level in range(source_top, bottom_level, -1):
        coarse, rows = _coarsen(fine, level, neighbours, cell_birth, vertex_birth, vertices)
        if level <= top:
            levels[level] = fine
            children[level] = rows
        elif level - 1 == top:
            # ICONCellGridNodes keeps source-file centres for the surviving IDs.
            # Keep the reconstructed triangles and descendant area sums.
            coarse = replace(coarse, centres=source_centres[coarse.ids - 1])
        fine = coarse
        if level - 1 > bottom_level:
            neighbours = _neighbours(fine.triangles, len(vertices))
    levels[bottom_level] = fine
    return IconHierarchy(source_top, top, levels, children, radius, uuid, vertices)


def _tangent_coordinates(centres: np.ndarray, points: np.ndarray, radius: float) -> np.ndarray:
    """Spherical log map in the parent centre's east-north frame, in metres."""
    x, y, _ = np.moveaxis(centres, -1, 0)
    horizontal = np.hypot(x, y)
    safe = np.where(horizontal > 1e-14, horizontal, 1)
    east = np.stack((-y / safe, x / safe, np.zeros_like(x)), axis=-1)
    east = np.where((horizontal > 1e-14)[..., None], east, (0.0, 1.0, 0.0))
    north = np.cross(centres, east)
    e, n = (points * east).sum(axis=-1), (points * north).sum(axis=-1)
    cosine = (centres * points).sum(axis=-1)
    angle = np.arctan2(np.hypot(e, n), cosine)
    if np.any(angle >= np.pi - 1e-8):
        msg = "Tangent coordinates are undefined at the antipode"
        raise ValueError(msg)
    return np.stack((e, n), axis=-1) * (radius / np.sinc(angle / np.pi))[..., None]


class IconMorletStencils:
    """Six mean-corrected, area-normalized directional stencils at one ICON level."""

    angles_deg = (0, 30, 60, 90, 120, 150)

    def __init__(self, fine: IconLevel, coarse: IconLevel, radius: float, support: int) -> None:
        if not 8 <= support <= len(fine.ids):
            msg = f"Morlet support must be between 8 and the fine cell count ({len(fine.ids)})"
            raise ValueError(msg)
        self.fine = fine
        self.coarse = coarse
        self.radius = radius
        self.support = support
        self.wavelength = 5 * np.sqrt(fine.area.mean())
        self.tree = cKDTree(fine.centres)

    def build(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        centres = self.coarse.centres[start:stop]
        # Chord distance and geodesic distance give the same nearest-neighbour ordering.
        _, indices = self.tree.query(centres, k=self.support)
        xy = _tangent_coordinates(centres[:, None, :], self.fine.centres[indices], self.radius)
        r = np.linalg.norm(xy, axis=-1)
        outer = r.max(axis=1, keepdims=True)
        if np.any(outer <= 0):
            msg = "Degenerate ICON Morlet stencil: all fine centres coincide"
            raise ValueError(msg)
        taper = np.clip((r / outer - 0.72) / (1 - 0.72), 0, 1)
        sigma = 0.45 * self.wavelength
        envelope = np.exp(-0.5 * (r / sigma) ** 2) * (0.5 + 0.5 * np.cos(np.pi * taper))

        theta = np.deg2rad(self.angles_deg)
        directions = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
        phase = (2 * np.pi / self.wavelength) * np.einsum("rki,di->rdk", xy, directions)
        carrier = np.exp(1j * phase)
        mu = self.fine.area[indices]
        mu /= mu.sum(axis=1, keepdims=True)
        mu_g = mu * envelope
        mass = mu_g.sum(axis=1)
        if np.any(mass <= np.finfo(float).tiny):
            msg = "The ICON Morlet Gaussian is not sampled by the stencil"
            raise ValueError(msg)
        correction = np.einsum("rk,rdk->rd", mu_g, carrier) / mass[:, None]
        psi = envelope[:, None, :] * (carrier - correction[:, :, None])
        norm = np.sqrt(np.einsum("rk,rdk->rd", mu, np.abs(psi) ** 2))
        if np.any(norm <= 32 * np.finfo(float).eps * envelope.max(axis=1)[:, None]):
            msg = "The ICON Morlet stencil has no resolvable carrier variation"
            raise ValueError(msg)
        weights = mu[:, None, :] * psi.conj() / norm[:, :, None]
        # Convert the already area-weighted stencil from physical fields to area-normalized coordinates.
        ratio = np.sqrt(self.coarse.area[start:stop, None] / self.fine.area[indices])
        return indices, weights * ratio[:, None, :]
