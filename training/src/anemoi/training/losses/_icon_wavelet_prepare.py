# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Prepare the fitted ICON short-wave filters and calibrate the shared directional bank."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from anemoi.training.losses._icon_wavelet_directional import SHORT_ENERGY_WEIGHT
from anemoi.training.losses._icon_wavelet_directional import directional_fingerprint
from anemoi.training.losses._icon_wavelet_grid import IconHierarchy
from anemoi.training.losses._icon_wavelet_grid import _tangent_coordinates
from anemoi.training.losses._icon_wavelet_grid import load_icon_hierarchy
from anemoi.training.losses.icon_wavelet import _IconWaveletStage


def _vectors(wavelength: np.ndarray | float, degrees: np.ndarray) -> np.ndarray:
    angles = np.deg2rad(degrees)
    return 2 * np.pi * np.stack((np.cos(angles), np.sin(angles)), axis=-1) / np.asarray(wavelength)[..., None]


class _MeanFit:
    """E014 Mean fit to spherical cell averages, relative short-wave energy weight two."""

    def __init__(self, grid: IconHierarchy, support: int) -> None:
        self.fine = grid.levels[grid.top]
        self.coarse = grid.levels[grid.top - 1]
        self.vertices = grid.vertices
        self.radius = grid.radius
        self.support = support
        self.spacing = np.sqrt(self.fine.area.mean())
        self.tree = cKDTree(self.fine.centres)

        angles = np.arange(6) * 30
        wavelengths = np.array([12, 6, 4, 3.2, 2.8, 2.5, 2.2, 2.0, 1.8])
        self.waves = _vectors(wavelengths[:, None], np.arange(0, 360, 15)).reshape(-1, 2)
        carriers = _vectors(2.5, angles)
        self.response = np.exp(-0.5 * 1.25**2 * ((self.waves[:, None] - carriers) ** 2).sum(axis=-1))
        reverse = _vectors(np.array([2.2, 2.5, 2.8])[None, :, None], angles[:, None, None] + [-10, 0, 10])
        self.reverse = -reverse.reshape(6, -1, 2)

        nodes, weights = leggauss(5)
        s, t = np.meshgrid((nodes + 1) / 2, (nodes + 1) / 2, indexing="ij")
        self.barycentric = np.stack((1 - s, s * (1 - t), s * t), axis=-1).reshape(-1, 3)
        self.quadrature = (np.outer(weights, weights) * s / 4).ravel()

    def _fit(self, origin: np.ndarray, indices: np.ndarray) -> np.ndarray:
        corners = self.vertices[self.fine.triangles[indices]]
        chord = self.barycentric @ corners
        norm = np.linalg.norm(chord, axis=-1)
        # The determinant and radius factors cancel in each unit-sum quadrature.
        quadrature = self.quadrature / norm**3
        quadrature /= quadrature.sum(axis=-1, keepdims=True)
        nodes = chord / norm[..., None]
        qxy = _tangent_coordinates(origin, nodes, self.radius) / self.spacing
        xy = _tangent_coordinates(origin, self.fine.centres[indices], self.radius) / self.spacing
        area = self.fine.area[indices]

        # Bound the temporary array while integrating the fit and suppression waves.
        waves = np.concatenate((self.waves, self.reverse.reshape(-1, 2)))
        means = np.concatenate(
            [
                np.einsum("nkq,kq->nk", np.exp(1j * (part @ qxy.reshape(-1, 2).T)).reshape(-1, *norm.shape), quadrature)
                for part in np.array_split(waves, (len(waves) + 23) // 24)
            ],
        )
        fit = means[: len(self.waves)]
        reverse = means[len(self.waves) :].reshape(6, -1, len(indices))
        penalty = 12 * (1 + (np.linalg.norm(xy, axis=-1) / 3) ** 6) * area.mean() / area
        normal = fit.conj().T @ fit + np.diag(penalty)
        rhs = fit.conj().T @ self.response
        weights = []
        for direction, waves in enumerate(reverse):
            matrix = normal + 12 * waves.conj().T @ waves
            row, dc = solve(matrix, np.column_stack((rhs[:, direction], np.ones(len(xy)))), assume_a="pos").T
            row -= dc * (row.sum() / dc.sum())
            scale = np.sqrt((np.abs(row) ** 2 / area).sum() * area.sum())
            if not np.isfinite(scale) or scale < 1e-12:
                msg = "Degenerate short-wave filter fit"
                raise ValueError(msg)
            weights.append(row / scale)
        return np.stack(weights)

    def build(self, start: int) -> tuple[int, np.ndarray, np.ndarray]:
        centres = self.coarse.centres[start : start + 64]
        indices = self.tree.query(centres, k=self.support)[1]
        weights = np.stack([self._fit(centre, rows) for centre, rows in zip(centres, indices, strict=True)])
        stop = start + len(centres)
        ratio = np.sqrt(SHORT_ENERGY_WEIGHT * self.coarse.area[start:stop, None] / self.fine.area[indices])
        return start, indices, weights * ratio[:, None, :]


def _fit_short(grid: IconHierarchy, support: int, workers: int) -> tuple[np.ndarray, np.ndarray]:
    fit = _MeanFit(grid, support)
    size = len(fit.coarse.ids)
    indices = np.empty((size, support), dtype=np.int32)
    weights = np.empty((size, 6, support), dtype=np.complex128)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start, rows, values in pool.map(fit.build, range(0, size, 64)):
            stop = start + len(rows)
            indices[start:stop], weights[start:stop] = rows, values
    return indices, weights


def _sparse_detail(indices: np.ndarray, weights: np.ndarray, cell_count: int) -> csr_matrix:
    parents, directions, support = weights.shape
    indices = np.broadcast_to(indices[:, None], weights.shape).ravel()
    pointers = np.arange(parents * directions + 1, dtype=np.int32) * support
    return csr_matrix((weights.ravel(), indices, pointers), shape=(parents * directions, cell_count))


def _calibrate(grid: IconHierarchy, short: csr_matrix, support: int) -> tuple[float, tuple[float, float]]:
    stages = []
    for level in range(grid.top, min(grid.levels), -1):
        stage = _IconWaveletStage(grid, level, support, torch.float64)
        w = stage.morlet_weights.numpy()
        matrix = _sparse_detail(stage.morlet_indices.numpy(), w[:, :, 0] + 1j * w[:, :, 1], stage.cell_count)
        stages.append((matrix, matrix.conj().transpose().tocsr(), grid.children[level], stage.coarse_weights.numpy()))
    short_adjoint = short.conj().transpose().tocsr()

    def gram(values: np.ndarray) -> np.ndarray:
        directional = (short_adjoint @ (short @ values)).real
        contributions = []
        for analysis, adjoint, children, weights in stages:
            contributions.append((adjoint @ (analysis @ values)).real)
            values = (values[children] * weights).sum(axis=-1)
        result = contributions[-1]
        for contribution, (_, _, children, weights) in zip(
            contributions[-2::-1],
            stages[-2::-1],
            strict=True,
        ):
            contribution[children] += result[:, None] * weights
            result = contribution
        return directional + result

    size = short.shape[1]
    operator = LinearOperator((size, size), matvec=gram, dtype=np.float64)
    estimates = []
    for seed in (166, 314):
        initial = np.random.default_rng(seed).standard_normal(size)
        values, vectors = eigsh(operator, k=1, which="LA", v0=initial, ncv=min(24, size), tol=1e-6)
        value, vector = float(values[0]), vectors[:, 0]
        if not np.isfinite(value) or value <= 0 or np.linalg.norm(gram(vector) - value * vector) > 2e-6 * value:
            msg = "Directional spectral calibration failed the eigenpair residual check"
            raise ValueError(msg)
        estimates.append(value)
    if not np.isclose(*estimates, rtol=2e-5, atol=0):
        msg = "Directional spectral estimates did not agree across starts"
        raise ValueError(msg)
    return max(estimates), tuple(estimates)


def prepare_directional_cache(
    grid: IconHierarchy,
    output: Path,
    *,
    support: int = 64,
    workers: int = 1,
) -> float:
    """Fit once, calibrate on the exact refinement range, and write an atomic cache."""
    smallest_fine_level = len(grid.levels[min(grid.children)].ids)
    if workers < 1 or not 8 <= support <= smallest_fine_level:
        msg = "Require at least one worker and support between 8 and the smallest analyzed fine level"
        raise ValueError(msg)
    indices, short = _fit_short(grid, support, workers)
    upper, estimates = _calibrate(grid, _sparse_detail(indices, short, len(grid.levels[grid.top].ids)), support)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        temporary = Path(temp) / "directional.npz"
        np.savez(
            temporary,
            fingerprint=directional_fingerprint(grid, support),
            upper=upper,
            estimates=estimates,
            indices=indices,
            weights=np.stack((short.real, short.imag), axis=2),
        )
        temporary.replace(output)
    return upper


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-level", type=int)
    parser.add_argument("--bottom-level", type=int, required=True)
    parser.add_argument("--support", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    grid = load_icon_hierarchy(args.grid_path, args.bottom_level, None, input_level=args.input_level)
    upper = prepare_directional_cache(grid, args.output, support=args.support, workers=args.workers)
    print(f"Wrote {args.output}; largest directional eigenvalue estimate = {upper:.10g}")  # noqa: T201


if __name__ == "__main__":
    main()
