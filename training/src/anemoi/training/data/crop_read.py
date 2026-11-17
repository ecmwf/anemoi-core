# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Loader-side read for crop training on global grids (``training.crop.loader_read``).

A dataloader worker draws the cap centre, reads only the contiguous latitude band of grid indices that can
hold the crop (grids ordered by latitude rings, north to south, as octahedral reduced grids are) and ships
the centre index and the band's first index with the sample. On the GPU the task cuts the crop for that
centre with the full-graph ``CropSampler`` (``cut(c)``), maps its global ids into the band
(``idx - lo``) and checks that every id lies inside it. The band is a superset of the crop: every point
within ``radius_km + halo_km + margin_km`` of the centre in great-circle distance lies within that many km of
the centre's latitude, so the band [lat_c - d, lat_c + d] (clipped at the poles) holds the cap. The margin
covers the node closure of the cut (encoder sources of kept hidden nodes, interpolation columns).

The centre set is the sampler's (``build_centre_set`` on a global grid: the Fibonacci lattice of
``centre_spacing_km``, independent of the data), so the worker and the GPU index the same centres.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

import numpy as np

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0


def fibonacci_latitudes_deg(n: int) -> np.ndarray:
    """Latitudes (degrees) of the n-point Fibonacci lattice of ``crop.fibonacci_sphere`` (z = 1 - 2(i+.5)/n)."""
    i = np.arange(n, dtype=np.float64) + 0.5
    return np.degrees(np.arcsin(np.clip(1.0 - 2.0 * i / n, -1.0, 1.0)))


class CropBandReader:
    """Per-grid latitude bands for a cap centre index.

    Parameters
    ----------
    grid_latitudes : dict[str, np.ndarray]
        Latitudes (degrees) of each grid the loader reads, keyed by grid name (e.g. "hres", "lres"). Each must
        be non-increasing (north to south); otherwise a band is not a contiguous index range.
    dataset_grids : dict[str, str]
        Dataset name -> grid name (e.g. {"in_lres": "lres", "in_hres": "hres", "out_hres": "hres"}).
    radius_km, halo_km, centre_spacing_km : float
        As in ``CropConfig``.
    margin_km : float
        Extra band half-width over radius + halo for the cut's node closure.
    """

    def __init__(
        self,
        grid_latitudes: Mapping[str, np.ndarray],
        dataset_grids: Mapping[str, str],
        radius_km: float,
        halo_km: float,
        centre_spacing_km: float,
        margin_km: float = 300.0,
        fixed_caps: int = 0,
    ) -> None:
        self.dataset_grids = dict(dataset_grids)
        missing = set(self.dataset_grids.values()) - set(grid_latitudes)
        if missing:
            raise ValueError(f"crop loader_read: no latitudes for grids {sorted(missing)}")
        self.neg_lat = {}
        for g, lat in grid_latitudes.items():
            lat = np.asarray(lat, dtype=np.float64).reshape(-1)
            if lat.size == 0 or np.any(np.diff(lat) > 1e-9):
                raise ValueError(
                    f"crop loader_read: grid '{g}' latitudes are not ordered north to south; a cap's points do not form "
                    "one contiguous index range",
                )
            self.neg_lat[g] = -lat  # non-decreasing, for searchsorted
        n = int(round(4.0 * math.pi * EARTH_RADIUS_KM**2 / (centre_spacing_km**2)))
        self.num_centres = n
        self.centre_lat = fibonacci_latitudes_deg(n)
        self.half_width_deg = math.degrees((radius_km + halo_km + margin_km) / EARTH_RADIUS_KM)
        # validation: K fixed centres spread over the sphere (the lattice points nearest a K-point Fibonacci set)
        self.fixed_centres = self._spread_centres(int(fixed_caps)) if fixed_caps else None

    def _spread_centres(self, k: int) -> np.ndarray:
        i = np.arange(self.num_centres, dtype=np.float64) + 0.5
        z = 1.0 - 2.0 * i / self.num_centres
        r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
        phi = i * math.pi * (3.0 - math.sqrt(5.0))
        lattice = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
        j = np.arange(k, dtype=np.float64) + 0.5
        zk = 1.0 - 2.0 * j / k
        rk = np.sqrt(np.clip(1.0 - zk * zk, 0.0, None))
        pk = j * math.pi * (3.0 - math.sqrt(5.0)) + 0.5  # offset so the K set is not a sub-lattice
        targets = np.stack([rk * np.cos(pk), rk * np.sin(pk), zk], axis=1)
        return np.array([int(np.argmax(lattice @ t)) for t in targets], dtype=np.int64)

    def centre_for(self, index: int, rng: np.random.Generator | None) -> int:
        """Fixed cap ``index mod K`` when fixed_caps is set (validation), else a uniform draw from ``rng``."""
        if self.fixed_centres is not None:
            return int(self.fixed_centres[int(index) % len(self.fixed_centres)])
        return self.draw(rng)

    def draw(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.num_centres))

    def band(self, centre: int, grid: str) -> tuple[int, int]:
        """[lo, hi) index range of ``grid`` holding every point within the band of ``centre``."""
        lat_c = float(self.centre_lat[centre])
        top = min(90.0, lat_c + self.half_width_deg)
        bottom = max(-90.0, lat_c - self.half_width_deg)
        nl = self.neg_lat[grid]
        lo = int(np.searchsorted(nl, -top, side="left"))
        hi = int(np.searchsorted(nl, -bottom, side="right"))
        return lo, hi

    def bands(self, centre: int) -> dict[str, tuple[int, int]]:
        return {g: self.band(centre, g) for g in self.neg_lat}


def band_local_index(idx, lo: int, hi: int, what: str):
    """Map sorted global ids (padding repeats included) into a band [lo, hi); raise if any lies outside."""
    local = idx - lo
    if bool((local < 0).any()) or bool((local >= hi - lo).any()):
        msg = (
            f"crop loader_read: the {what} crop reaches outside the loaded band [{lo}, {hi}) "
            "(raise training.crop.loader_margin_km)"
        )
        raise RuntimeError(msg)
    return local
