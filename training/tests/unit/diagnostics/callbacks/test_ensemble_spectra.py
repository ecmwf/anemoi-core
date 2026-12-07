# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import pytest

from anemoi.training.diagnostics.evaluation.ensemble_spectra import EnsembleSpectra
from anemoi.training.diagnostics.evaluation.ensemble_spectra import band_scores
from anemoi.training.diagnostics.evaluation.ensemble_spectra import band_slices
from anemoi.training.diagnostics.evaluation.ensemble_spectra import degree_power
from anemoi.training.diagnostics.evaluation.ensemble_spectra import gauss_legendre_nodes
from anemoi.training.diagnostics.evaluation.ensemble_spectra import sh_coefficients
from anemoi.training.diagnostics.evaluation.ensemble_spectra import spread_skill

N_LAT = 32


@pytest.fixture(scope="module")
def grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, zeros_weights = gauss_legendre_nodes(N_LAT)
    lon = np.linspace(0.0, 360.0, 2 * N_LAT - 1, endpoint=False)
    lon2d, lat2d = np.meshgrid(lon, rows)
    return lat2d, lon2d, zeros_weights


def test_power_is_per_total_wavenumber(grid: tuple) -> None:
    lat, _, zw = grid
    p2 = 0.5 * (3 * np.sin(np.deg2rad(lat)) ** 2 - 1)  # zonal, degree 2
    power = degree_power(sh_coefficients(p2, zw))
    assert np.argmax(power) == 2
    assert power[2] == pytest.approx(power.sum(), rel=1e-8)


def test_coefficient_arithmetic_matches_direct_transforms(grid: tuple) -> None:
    _, _, zw = grid
    rng = np.random.default_rng(1)
    members = rng.normal(size=(3, N_LAT, 2 * N_LAT - 1))
    ref = rng.normal(size=(N_LAT, 2 * N_LAT - 1))
    acc = EnsembleSpectra()
    acc.add(np.stack([sh_coefficients(m, zw) for m in members]), sh_coefficients(ref, zw))
    stats = acc.result()
    mean = members.mean(axis=0)
    np.testing.assert_allclose(stats["mean"], degree_power(sh_coefficients(mean, zw)), rtol=1e-8)
    np.testing.assert_allclose(stats["err_mean"], degree_power(sh_coefficients(mean - ref, zw)), rtol=1e-8)
    spread = sum(degree_power(sh_coefficients(m - mean, zw)) for m in members) / 2
    np.testing.assert_allclose(stats["spread"], spread, rtol=1e-8)


def test_identical_members_have_zero_spread(grid: tuple) -> None:
    lat, lon, zw = grid
    field = np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(3 * lon))
    coeffs = sh_coefficients(field, zw)
    acc = EnsembleSpectra()
    acc.add(np.stack([coeffs] * 4), sh_coefficients(1.1 * field, zw))
    stats = acc.result()
    assert np.allclose(stats["spread"], 0.0)
    scores = band_scores(stats, [5])
    assert scores["ratio_members"] == pytest.approx(scores["ratio_ensmean"])
    assert scores["ratio_ensmean"]["l1-4"] == pytest.approx(1 / 1.21, rel=1e-6)
    assert scores["ssr"]["l1-4"] == pytest.approx(0.0, abs=1e-6)


def test_reliable_ensemble_scores_spread_skill_one(grid: tuple) -> None:
    """Truth and members drawn from the same distribution around a centre: SSR ~ 1 at every scale."""
    lat, lon, zw = grid
    rng = np.random.default_rng(2)
    centre = 10.0 * np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(2 * lon))
    acc = EnsembleSpectra()
    for _ in range(40):
        draws = centre + rng.normal(0.0, 1.0, size=(5, *centre.shape))
        acc.add(np.stack([sh_coefficients(d, zw) for d in draws[1:]]), sh_coefficients(draws[0], zw))
    stats = acc.result()
    for band in band_slices(len(stats["ref"]), [8, 16]).values():
        assert spread_skill(stats, band) == pytest.approx(1.0, abs=0.12)


def test_band_slices_labels() -> None:
    assert list(band_slices(192, (10, 20, 40, 60, 90))) == ["l1-9", "l10-19", "l20-39", "l40-59", "l60-89", "l90+"]
    assert list(band_slices(16, (10, 20))) == ["l1-9", "l10+"]


def test_single_member_spread_skill_is_nan(grid: tuple) -> None:
    lat, _, zw = grid
    c = sh_coefficients(np.sin(np.deg2rad(lat)), zw)
    acc = EnsembleSpectra()
    acc.add(c[None], c)
    stats = acc.result()
    assert "spread" not in stats
    assert np.isnan(spread_skill(stats, slice(1, 5)))


def _reduced_gaussian_grid(n_lat: int) -> tuple[np.ndarray, np.ndarray]:
    """Octahedral-like reduced Gaussian grid: 4 i + 20 points on the i-th row from either pole."""
    rows, _ = gauss_legendre_nodes(n_lat)
    lat, lon = [], []
    for i, row in enumerate(rows):
        n = 4 * min(i, n_lat - 1 - i) + 20
        lat.append(np.full(n, row))
        lon.append(np.linspace(0.0, 360.0, n, endpoint=False))
    return np.concatenate(lat), np.concatenate(lon)


def test_spectral_grid_float32_rows_have_no_sawtooth() -> None:
    """Graph coordinates come in float32: targets on the rows must not straddle them (even/odd sawtooth in l)."""
    from anemoi.training.diagnostics.callbacks.reference import SpectralGrid

    lat, lon = _reduced_gaussian_grid(48)
    lat32 = np.rad2deg(np.deg2rad(lat).astype(np.float32)).astype(np.float64)
    lon32 = np.rad2deg(np.deg2rad(lon).astype(np.float32)).astype(np.float64)
    rng = np.random.default_rng(3)
    # Smooth random field: low-order trigonometric polynomial in (lat, lon).
    field = sum(
        rng.normal() * np.cos(np.deg2rad(k * lon) + rng.uniform(0, 6)) * np.cos(np.deg2rad(j * lat))
        for k in range(1, 12)
        for j in range(12)
    )
    power = {}
    for name, (a, b) in {"f64": (lat, lon), "f32": (lat32, lon32)}.items():
        grid = SpectralGrid(a, b, gauss_legendre=True)
        assert grid.row_wise
        power[name] = degree_power(grid.coefficients(field))
    np.testing.assert_allclose(power["f32"], power["f64"], rtol=1e-3, atol=1e-12 * power["f64"].max())


def test_spectral_grid_scattered_nodes_fall_back_to_triangulation() -> None:
    from anemoi.training.diagnostics.callbacks.reference import SpectralGrid

    rng = np.random.default_rng(4)
    lat = np.rad2deg(np.arcsin(rng.uniform(-1, 1, 4000)))
    lon = rng.uniform(0, 360, 4000)
    grid = SpectralGrid(lat, lon, gauss_legendre=True)
    assert not grid.row_wise
    assert grid.coefficients(np.ones_like(lat))[0, 0, 0] == pytest.approx(1.0, rel=1e-6)
