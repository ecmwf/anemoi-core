# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Spectral statistics of an ensemble against a reference field, by total wavenumber.

Every field is expanded once in spherical harmonics on a Gauss-Legendre grid. The expansion is
linear, so the coefficients of the ensemble mean, of the errors (member - reference, mean -
reference) and of the perturbations (member - mean) follow from coefficient arithmetic, without
further transforms. Power is summed over the order m, i.e. it is per total wavenumber (degree) l.

Used by :class:`anemoi.training.diagnostics.callbacks.reference.ReferenceComparisonPlot`
(``ensemble_spectra: true``); pure numpy, so offline analyses can reuse it.
"""

from __future__ import annotations

import itertools

import numpy as np

# Default band edges in total wavenumber: bands [1, 10), [10, 20), ..., [90, lmax].
BAND_EDGES = (10, 20, 40, 60, 90)
STAT_KEYS = ("ref", "members", "mean", "err_mean", "err_members", "spread")


def gauss_legendre_nodes(n_lat: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``n_lat`` Gauss-Legendre latitudes (degrees, north to south) and the pyshtools zeros/weights."""
    from pyshtools.expand import SHGLQ

    zeros, weights = SHGLQ(n_lat - 1)
    return np.rad2deg(np.arcsin(zeros)), np.stack([zeros, weights])


def sh_coefficients(field: np.ndarray, zeros_weights: np.ndarray) -> np.ndarray:
    """Spherical-harmonic coefficients ``(2, l, m)`` of a field on a Gauss-Legendre grid ``(n_lat, 2 n_lat - 1)``."""
    from pyshtools.expand import SHExpandGLQ

    return SHExpandGLQ(np.asarray(field, dtype=np.float64), w=zeros_weights[1], zero=zeros_weights[0])


def degree_power(coeffs: np.ndarray) -> np.ndarray:
    """Power per total wavenumber l of coefficients ``(..., 2, l, m)``: sum over the cos/sin part and the order."""
    return np.sum(coeffs**2, axis=(-3, -1))


def band_slices(n_degrees: int, edges: tuple[int, ...] | list[int] = BAND_EDGES) -> dict[str, slice]:
    """Wavenumber bands ``{label: slice}`` from interior ``edges``; l = 0 (the global mean) is left out."""
    bounds = [1, *[e for e in edges if 1 < e < n_degrees], n_degrees]
    bands = {}
    for lo, hi in itertools.pairwise(bounds):
        label = f"l{lo}+" if hi == n_degrees else f"l{lo}-{hi - 1}"
        bands[label] = slice(lo, hi)
    return bands


class EnsembleSpectra:
    """Accumulate ensemble power, error and spread spectra over cases (e.g. dates).

    Per case, with ``M`` member coefficient sets ``c_m``, their mean ``c_bar`` and the reference ``c_r``:

    - ``ref``, ``mean``: power of ``c_r`` and ``c_bar``; ``members``: power of each member ``(M, l)``;
    - ``err_mean``: power of ``c_bar - c_r``; ``err_members``: mean over members of the power of ``c_m - c_r``;
    - ``spread``: ``sum_m |c_m - c_bar|^2 / (M - 1)`` (unbiased ensemble variance per wavenumber; absent if M = 1).

    :meth:`result` returns the means over the cases.
    """

    def __init__(self) -> None:
        self.sums: dict[str, np.ndarray] = {}
        self.n_cases = 0
        self.n_members: int | None = None

    def add(self, member_coeffs: np.ndarray, ref_coeffs: np.ndarray) -> None:
        """Add one case: ``member_coeffs`` ``(M, 2, l, m)`` and ``ref_coeffs`` ``(2, l, m)``."""
        n_members = member_coeffs.shape[0]
        if self.n_members is not None and n_members != self.n_members:
            msg = f"EnsembleSpectra: {n_members} members in this case, {self.n_members} before."
            raise ValueError(msg)
        self.n_members = n_members
        mean = member_coeffs.mean(axis=0)
        stats = {
            "ref": degree_power(ref_coeffs),
            "members": degree_power(member_coeffs),
            "mean": degree_power(mean),
            "err_mean": degree_power(mean - ref_coeffs),
            "err_members": degree_power(member_coeffs - ref_coeffs).mean(axis=0),
        }
        if n_members > 1:
            stats["spread"] = degree_power(member_coeffs - mean).sum(axis=0) / (n_members - 1)
        for key, value in stats.items():
            self.sums[key] = self.sums.get(key, 0.0) + value
        self.n_cases += 1

    def result(self) -> dict:
        """Mean spectra over the cases, plus ``n_cases`` and ``n_members``."""
        out = {key: value / self.n_cases for key, value in self.sums.items()}
        out["n_cases"] = self.n_cases
        out["n_members"] = self.n_members
        return out


def spread_skill(stats: dict, band: slice | None = None) -> np.ndarray | float:
    """Spread-skill ratio ``sqrt((M + 1) / M * spread / err_mean)``, per wavenumber or over a band.

    ``(M + 1) / M`` makes a reliable ``M``-member ensemble score 1 against its ensemble-mean error
    (with the reference as truth). NaN without spread (one member) or without error.
    """
    if "spread" not in stats:
        return np.full_like(stats["ref"], np.nan) if band is None else float("nan")
    m = stats["n_members"]
    spread, err = stats["spread"], stats["err_mean"]
    if band is not None:
        spread, err = spread[band].sum(), err[band].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.sqrt((m + 1) / m * spread / err)
    return float(ratio) if band is not None else ratio


def band_scores(stats: dict, edges: tuple[int, ...] | list[int] = BAND_EDGES) -> dict[str, dict[str, float]]:
    """Per band: member and ens-mean power ratios to the reference and the spread-skill ratio.

    Power is summed over the band before the ratio. ``members`` is the mean over members of each
    member's ratio. Returns ``{"ratio_members": {band: x}, "ratio_ensmean": {...}, "ssr": {...}}``.
    """
    ref = stats["ref"]
    out: dict[str, dict[str, float]] = {"ratio_members": {}, "ratio_ensmean": {}, "ssr": {}}
    for label, band in band_slices(len(ref), edges).items():
        ref_power = max(float(ref[band].sum()), np.finfo(float).tiny)
        out["ratio_members"][label] = float(np.mean(stats["members"][:, band].sum(axis=1)) / ref_power)
        out["ratio_ensmean"][label] = float(stats["mean"][band].sum() / ref_power)
        out["ssr"][label] = spread_skill(stats, band)
    return out
