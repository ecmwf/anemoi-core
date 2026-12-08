"""Coordinates of an octahedral reduced Gaussian grid O<N>, computed from its definition (no input files).

The grid has 2N latitude rows at the Gaussian latitudes of order 2N (the arcsines of the roots of the Legendre
polynomial P_2N), ordered from north to south. Row i from the nearer pole (i = 1 ... N) holds 4 i + 16 points at
equal spacing in longitude, starting at 0 degrees east. O2560 has 26,306,560 points (4.4 km), O800 2,588,800.

usage: python make_grid.py N OUT.npz          writes the float64 arrays "latitudes" and "longitudes" in degrees
"""
import sys

import numpy as np
from scipy.special import roots_legendre


def octahedral_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, _ = roots_legendre(2 * n)
    lat_rows = np.degrees(np.arcsin(x))[::-1]  # north to south
    i = np.arange(1, n + 1)
    npts = np.concatenate([4 * i + 16, (4 * i + 16)[::-1]])
    lats = np.repeat(lat_rows, npts)
    lons = np.concatenate([np.arange(m, dtype=np.float64) * (360.0 / m) for m in npts])
    assert lats.size == 4 * n * (n + 9)
    return lats, lons


if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    lats, lons = octahedral_grid(n)
    np.savez(out, latitudes=lats, longitudes=lons)
    print(f"O{n}: {lats.size} points, {2 * n} rows, first latitude {lats[0]:.8f}, written to {out}")
