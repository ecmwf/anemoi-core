# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

LOGGER = logging.getLogger(__name__)


def _cell_coordinates(grid) -> np.ndarray:
    coordinates = []
    for name in ("clat", "clon"):
        field = grid[name]
        units = str(getattr(field, "units", "")).lower()
        values = np.ma.asarray(field[:], dtype=np.float64).filled(np.nan)
        if values.ndim != 1 or not np.isfinite(values).all():
            msg = f"{name} must contain one finite coordinate per ICON cell."
            raise ValueError(msg)
        if units in {"degree", "degrees", "degrees_north", "degrees_east"}:
            values = np.deg2rad(values)
        elif units not in {"rad", "radian", "radians"}:
            msg = f"Unsupported ICON grid coordinate units: {units!r}."
            raise ValueError(msg)
        coordinates.append(values)
    return np.column_stack(coordinates)


def _graph_cell_order(source: np.ndarray, graph: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    def unit_vectors(coordinates: np.ndarray) -> np.ndarray:
        lat, lon = coordinates.T
        return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))

    if source.shape != graph.shape or graph.ndim != 2 or graph.shape[1] != 2 or len(graph) == 0:
        msg = "The ICON source grid and graph must contain the same number of latitude/longitude pairs."
        raise ValueError(msg)
    if not np.isfinite(graph).all():
        msg = "Graph coordinates must be finite."
        raise ValueError(msg)
    distance, rows = cKDTree(unit_vectors(source)).query(unit_vectors(graph))
    # About 64 m on Earth. This tolerates coordinate precision differences without
    # permitting interpolation between distinct R03B05 cells.
    if distance.max() > 1e-5 or np.unique(rows).size != rows.size:
        msg = f"ICON cells do not match the model graph one-to-one (max chord distance {distance.max():.3g})."
        raise ValueError(msg)
    return rows


class RolloutHorizons:
    """A fixed loss horizon in seconds for each model output variable and cell."""

    def __init__(self, dataset: str, seconds: np.ndarray) -> None:
        self.dataset = dataset
        self._seconds = torch.from_numpy(np.ascontiguousarray(seconds, dtype=np.float32))
        self._device_seconds: dict[tuple, torch.Tensor] = {}

    @classmethod
    def from_netcdf(
        cls,
        dataset: str,
        table_path: str | Path,
        grid_path: str | Path,
        graph_coordinates: torch.Tensor,
        output_names: Sequence[str],
        grid_max_refinement_level: int | None = None,
    ) -> RolloutHorizons:
        """Read a fixed table and align its ICON cells and field names with the model."""
        try:
            from netCDF4 import Dataset
        except ImportError as exc:
            msg = "NetCDF rollout horizons require netCDF4 in the training environment."
            raise ImportError(msg) from exc

        with Dataset(table_path) as table, Dataset(grid_path) as grid:
            if str(getattr(table, "dataValues", "")).strip().lower() != "decorrelation time [h]":
                msg = "Expected global NetCDF dataValues='decorrelation time [h]'."
                raise ValueError(msg)
            expected_uuid = getattr(table, "uuidOfHGrid", None)
            if expected_uuid is None or str(expected_uuid).lower() != str(getattr(grid, "uuidOfHGrid", None)).lower():
                msg = "The ICON grid and rollout table must have the same uuidOfHGrid."
                raise ValueError(msg)
            table_number = getattr(table, "number_of_grid_used", None)
            grid_number = getattr(grid, "number_of_grid_used", None)
            if table_number is None or grid_number is None:
                msg = "The ICON grid and rollout table must identify number_of_grid_used."
                raise ValueError(msg)
            if grid_max_refinement_level is None and str(table_number).lower() != str(grid_number).lower():
                msg = "The ICON grid and rollout table must have the same number_of_grid_used."
                raise ValueError(msg)

            source = _cell_coordinates(grid)
            if grid_max_refinement_level is not None:
                if (
                    isinstance(grid_max_refinement_level, bool)
                    or not isinstance(grid_max_refinement_level, int)
                    or grid_max_refinement_level < 0
                ):
                    raise ValueError("grid_max_refinement_level must be a nonnegative integer.")
                if "refinement_level_c" not in grid.variables:
                    raise ValueError("The source ICON grid does not provide refinement_level_c.")
                levels = np.ma.asarray(grid["refinement_level_c"][:], dtype=np.float64).filled(np.nan)
                if (
                    levels.shape != (source.shape[0],)
                    or not np.isfinite(levels).all()
                    or (levels < 0).any()
                    or not np.equal(levels, np.rint(levels)).all()
                ):
                    raise ValueError("ICON refinement levels must be finite nonnegative integers for every cell.")
                source = source[levels <= grid_max_refinement_level]
                if str(table_number).lower() != str(grid_number).lower():
                    LOGGER.warning(
                        "Rollout table grid number %s differs from parent grid %s: assuming table rows follow "
                        "the parent grid's refinement_level_c <= %s order.",
                        table_number, grid_number, grid_max_refinement_level,
                    )
            if source.shape[0] != len(table.dimensions["ncells"]):
                msg = "ICON grid cell count differs from the rollout table."
                raise ValueError(msg)
            rows = _graph_cell_order(source, graph_coordinates.detach().cpu().double().numpy())
            positions = {name: index for index, name in enumerate(output_names)}
            if not positions or len(positions) != len(output_names):
                msg = "Model output variables must be nonempty and unique."
                raise ValueError(msg)
            # Unmapped outputs keep the configured rollout at every lead.
            seconds = np.full((len(rows), len(positions)), np.inf, dtype=np.float32)
            matched = set()
            for field, variable in table.variables.items():
                dimensions = variable.dimensions
                if not dimensions or dimensions[-1] != "ncells":
                    continue
                if dimensions == ("time", "height", "ncells"):
                    levels = np.asarray(table["height"][:], dtype=np.float64)
                    if not np.isfinite(levels).all() or not np.equal(levels, np.rint(levels)).all():
                        msg = "ICON model levels must be integer identifiers."
                        raise ValueError(msg)
                    names = [f"{field}_{int(level)}" for level in levels]
                else:
                    names = [field]
                matching = [(column, name) for column, name in enumerate(names) if name in positions]
                if not matching:
                    continue
                if dimensions[0] != "time" or variable.shape[0] != 1:
                    msg = f"Expected a single fixed horizon table for {field}."
                    raise ValueError(msg)
                values = np.ma.asarray(variable[0], dtype=np.float32).filled(np.nan)
                if values.size != len(names) * len(rows):
                    msg = f"Unexpected NetCDF dimensions for {field}: {dimensions}."
                    raise ValueError(msg)
                values = values.reshape(len(names), len(rows))
                for column, name in matching:
                    hours = values[column, rows]
                    if name in matched or not np.isfinite(hours).all() or (hours < 0).any():
                        msg = f"Duplicate, missing, or invalid decorrelation times for {name}."
                        raise ValueError(msg)
                    seconds[:, positions[name]] = hours * 3600
                    matched.add(name)

        if not matched:
            msg = f"No rollout horizon fields match model outputs for {dataset!r}."
            raise ValueError(msg)
        LOGGER.info(
            "Loaded fixed rollout horizons for %s: %s mapped outputs, %s with standard supervision.",
            dataset,
            len(matched),
            len(positions) - len(matched),
        )
        return cls(dataset, seconds)

    def mask(
        self,
        prediction: torch.Tensor,
        lead_seconds: Sequence[float],
        first_lead_seconds: float,
        grid_slice: slice | None,
    ) -> torch.Tensor:
        """Return the supervised entries in (time, local grid, variable) order."""
        grid = grid_slice or slice(None)
        key = (prediction.device, grid.start, grid.stop, grid.step)
        if key not in self._device_seconds:
            self._device_seconds[key] = self._seconds[grid].to(prediction.device)
        seconds = self._device_seconds[key]
        if prediction.shape[-2:] != seconds.shape or prediction.shape[1] != len(lead_seconds):
            msg = "Rollout mask dimensions do not match the prediction tensor."
            raise ValueError(msg)
        leads = seconds.new_tensor(lead_seconds)[:, None, None]
        return (leads == first_lead_seconds) | (leads <= seconds[None])
