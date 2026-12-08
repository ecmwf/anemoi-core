# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math
import warnings

import pytest
import torch

from anemoi.graphs.edges.builders.euclidean import segment_knn as sk

CUDA = torch.cuda.is_available()
KERNELS = ["tiled", "cells"] if CUDA else []
METHODS = ["torch"] + KERNELS


def _latlon(lat_deg: torch.Tensor, lon_deg: torch.Tensor) -> torch.Tensor:
    lat, lon = torch.deg2rad(lat_deg.double()), torch.deg2rad(lon_deg.double())
    return torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], dim=1).float()


def _reports(n: int, seed: int) -> torch.Tensor:
    """Clustered report-like points: a dense box, a uniform background, exact duplicates, poles and the date line."""
    g = torch.Generator().manual_seed(seed)
    dense = _latlon(torch.rand(n // 2, generator=g) * 30 + 35, torch.rand(n // 2, generator=g) * 50 - 10)
    z = torch.rand(n // 3, generator=g) * 2 - 1
    sparse = _latlon(torch.rad2deg(torch.asin(z)), torch.rand(n // 3, generator=g) * 360 - 180)
    special = _latlon(
        torch.tensor([90.0, 89.99, -90.0, -89.99, 0.0, 0.0, 10.0, 10.0]),
        torch.tensor([0.0, 45.0, 0.0, -120.0, 179.999, -179.999, 180.0, -180.0]),
    )
    x = torch.cat([dense, sparse, special])
    dup = x[torch.randint(0, x.shape[0], (n - x.shape[0],), generator=g)]
    x = torch.cat([x, dup])
    return x[torch.randperm(n, generator=g)].contiguous()


def _reference(x, y, k, xo, yo, min_chord, max_chord):
    """Plain float64 brute force per query."""
    skip_self = y is None
    y = x if skip_self else y
    out = []
    for s in range(len(xo) - 1):
        xs = x[xo[s] : xo[s + 1]].double()
        for q in range(yo[s], yo[s + 1]):
            d = (xs - y[q].double()).norm(dim=1)
            ok = (d >= 0 if min_chord is None else d > min_chord) & (d <= max_chord)
            if skip_self:
                ok[q - xo[s]] = False
            dd = torch.sort(d[ok]).values[:k]
            out.append(torch.cat([dd, torch.full((k - dd.numel(),), math.inf, dtype=torch.float64)]))
    return torch.stack(out) if out else torch.zeros(0, k, dtype=torch.float64)


def _check(idx, dist, x, y, k, xo, yo, min_chord, max_chord, tol=2e-6, strict=False):
    """Same sorted distances as the reference (ties may pick other points); indices consistent with distances."""
    ref = _reference(x.cpu(), None if y is None else y.cpu(), k, xo, yo, min_chord, max_chord)
    idx, dist = idx.cpu(), dist.cpu()
    assert idx.shape == dist.shape == ref.shape
    assert idx.dtype == torch.int64 and dist.dtype == torch.float32
    got = torch.sort(dist.double(), dim=1).values
    fin = torch.isfinite(ref)
    # a pair within float32 rounding of min/max_chord may be decided either way: allow a few such differences
    mismatch = (torch.isfinite(got) != fin).sum()
    assert mismatch <= (0 if strict else max(2, ref.numel() // 10_000)), f"{int(mismatch)} neighbour slots differ"
    both = fin & torch.isfinite(got)
    assert torch.allclose(got[both], ref[both], atol=tol, rtol=0)
    assert ((idx >= 0) == torch.isfinite(dist)).all()
    # no query gets the same point twice
    s = torch.sort(idx, dim=1).values
    assert not ((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).any()
    # every returned index is in the query's own segment, and its distance is the returned one
    yy = (x if y is None else y).cpu().double()
    seg_of_y = torch.repeat_interleave(torch.arange(len(yo) - 1), torch.tensor([b - a for a, b in zip(yo, yo[1:])]))
    lo, hi = torch.tensor(xo[:-1])[seg_of_y], torch.tensor(xo[1:])[seg_of_y]
    v = idx >= 0
    assert ((idx >= lo[:, None]) & (idx < hi[:, None]))[v].all()
    rows = torch.arange(idx.shape[0])[:, None].expand_as(idx)
    recomputed = (x.cpu().double()[idx.clamp(min=0)] - yy[rows]).norm(dim=2)
    assert torch.allclose(recomputed[v], dist.double()[v], atol=tol, rtol=0)
    if y is None:
        assert (idx != rows)[v].all()


def _dev(method):
    return "cuda" if method != "torch" else ("cuda" if CUDA else "cpu")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1, 3, 8, 16, 32])
def test_segments(method, k):
    x = _reports(3000, seed=k)
    xo = [0, 0, 1, 5, 1200, 1200, 3000]  # empty, size 1, smaller than k + 1, large
    mn, mx = sk.km_to_chord(2.0), sk.km_to_chord(500.0)
    idx, dist = sk.segment_knn(x.to(_dev(method)), None, k, x_offsets=xo, min_chord=mn, max_chord=mx, method=method)
    _check(idx, dist, x, None, k, xo, xo, mn, mx)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("max_km", [50.0, 3000.0, 20015.0])
def test_max_distance(method, max_km):
    x = _reports(2000, seed=1)
    mx = sk.km_to_chord(max_km)
    idx, dist = sk.segment_knn(x.to(_dev(method)), None, 8, max_chord=mx, method=method)
    _check(idx, dist, x, None, 8, [0, 2000], [0, 2000], None, mx)


@pytest.mark.parametrize("method", METHODS)
def test_separate_queries(method):
    x, y = _reports(2500, seed=2), _reports(1500, seed=3)
    xo, yo = [0, 1000, 2500], [0, 700, 1500]
    mn, mx = sk.km_to_chord(5.0), sk.km_to_chord(800.0)
    dev = _dev(method)
    idx, dist = sk.segment_knn(
        x.to(dev), y.to(dev), 5, x_offsets=xo, y_offsets=yo, min_chord=mn, max_chord=mx, method=method
    )
    _check(idx, dist, x, y, 5, xo, yo, mn, mx)


@pytest.mark.parametrize("method", METHODS)
def test_co_located_reports(method):
    """Without a minimum distance a report's copy at the same position is a neighbour at distance 0, but the report
    itself is not; min_chord=0 drops the copy.
    """
    base = _reports(200, seed=4)
    x = torch.cat([base, base])  # every report twice
    idx, dist = sk.segment_knn(x.to(_dev(method)), None, 3, max_chord=1.0, method=method)
    assert (dist.cpu().min(dim=1).values == 0).all()  # every report has a copy at distance 0
    _check(idx, dist, x, None, 3, [0, 400], [0, 400], None, 1.0)
    idx, dist = sk.segment_knn(x.to(_dev(method)), None, 3, min_chord=0.0, max_chord=1.0, method=method)
    assert (dist > 0).all()
    _check(idx, dist, x, None, 3, [0, 400], [0, 400], 0.0, 1.0)


@pytest.mark.parametrize("method", METHODS)
def test_co_located_source_of_another_set(method):
    """A query on top of a source of the other point set gets it at distance 0, unless min_chord=0."""
    x = _latlon(torch.tensor([10.0, 10.0, 11.0]), torch.tensor([20.0, 20.5, 20.0]))
    y = x[:1].clone()
    dev = _dev(method)
    max_chord = 0.1  # the cell grid needs a finite maximum
    idx, dist = sk.segment_knn(x.to(dev), y.to(dev), 2, max_chord=max_chord, method=method)
    assert sorted(idx.cpu()[0].tolist()) == [0, 1] and dist.cpu().min() == 0
    idx, _ = sk.segment_knn(x.to(dev), y.to(dev), 2, min_chord=0.0, max_chord=max_chord, method=method)
    assert sorted(idx.cpu()[0].tolist()) == [1, 2]


def test_torch_keeps_float64_precision():
    """Points 6 mm apart in float64 (the same in float32) stay distinct in the torch path."""
    a = torch.tensor([0.75, 0.750000001], dtype=torch.float64)
    x = torch.stack([a.cos(), a.sin(), torch.zeros(2, dtype=torch.float64)], dim=1)
    idx, dist = sk.segment_knn(x, None, 1, min_chord=0.0, method="torch")
    assert idx[:, 0].tolist() == [1, 0]
    assert torch.allclose(dist[:, 0].double(), torch.full((2,), 1e-9, dtype=torch.float64), rtol=1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_nan_coordinates(method):
    x = _reports(500, seed=5)
    x[7] = float("nan")
    idx, dist = sk.segment_knn(x.to(_dev(method)), None, 4, max_chord=1.0, method=method)
    idx = idx.cpu()
    assert (idx[7] == -1).all()  # a NaN report gets no neighbours
    assert not (idx == 7).any()  # and is nobody's neighbour


@pytest.mark.skipif(not CUDA, reason="kernels")
def test_kernels_agree_on_large_clustered_set():
    x = _reports(40_000, seed=6).cuda()
    xo = [0, 15_000, 40_000]
    kw = dict(x_offsets=xo, min_chord=sk.km_to_chord(2.0), max_chord=sk.km_to_chord(150.0))
    ref_i, ref_d = sk.segment_knn(x, None, 8, method="torch", **kw)
    for method in KERNELS:
        idx, dist = sk.segment_knn(x, None, 8, method=method, **kw)
        a, b = torch.sort(dist, 1).values, torch.sort(ref_d, 1).values
        assert (torch.isfinite(a) != torch.isfinite(b)).sum() <= 4
        both = torch.isfinite(a) & torch.isfinite(b)
        assert torch.allclose(a[both], b[both], atol=2e-6)


def test_edges_match_semantics():
    """segment_knn_edges: (source, destination) with the destination the query."""
    x = _reports(800, seed=7)
    src, dst = sk.segment_knn_edges(x, 4, offsets=[0, 300, 800], max_chord=0.5, method="torch")
    idx, _ = sk.segment_knn(x, None, 4, x_offsets=[0, 300, 800], max_chord=0.5, method="torch")
    assert src.dtype == dst.dtype == torch.int64
    assert torch.equal(src, idx[idx >= 0])
    assert torch.equal(dst, torch.arange(800)[:, None].expand(800, 4)[idx >= 0])
    assert ((src < 300) == (dst < 300)).all()  # never across segments


def test_auto_choice():
    x = _reports(100, seed=8)
    if not CUDA:
        assert sk._choose(x, [0, 100], 8, 0.1) == "torch"
        return
    xc = x.cuda()
    surface = [0, 27_000]  # one window of surface reports
    km = sk.km_to_chord
    assert sk._choose(xc, [0, 100], 8, km(150)) == "tiled"
    assert sk._choose(xc, [0, sk.CELLS_MIN_SEGMENT - 1, 2 * sk.CELLS_MIN_SEGMENT - 2], 8, km(150)) == "tiled"
    assert sk._choose(xc, surface, 8, km(150)) == "cells"
    assert sk._choose(xc, surface, 64, km(150)) == "cells"
    assert sk._choose(xc, surface, 1, km(500)) == "tiled"  # the cell list scans too many candidates
    assert sk._choose(xc, [0, 100_000], 16, km(500)) == "cells"  # unless the segment is large
    assert sk._choose(xc, [0, 100_000], 8, km(1000)) == "tiled"
    assert sk._choose(xc, [0, 10**8], 1, km(4000)) == "tiled"  # beyond CELLS_MAX_CHORD
    assert sk._choose(xc, surface, 8, math.inf) == "tiled"
    assert sk._choose(xc, surface, 8, km(0.005)) == "tiled"  # a few metres: the grid keys overflow


def _patch(n: int, seed: int, size_deg: float = 0.03) -> torch.Tensor:
    """Points packed in a small patch (about 3 x 3 km): many neighbours within a few hundred metres."""
    g = torch.Generator().manual_seed(seed)
    return _latlon(45 + torch.rand(n, generator=g) * size_deg, 7 + torch.rand(n, generator=g) * size_deg * 1.4)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("max_km", [1.0, 0.27, 0.1, 0.01])
def test_small_max_distance(method, max_km):
    """Regression: the cell keys of neighbouring columns overflowed int32 once the grid had 46341+ cells per axis
    (max distance below ~275 m), silently returning wrong neighbours. 0.01 km uses the auto fallback.
    """
    x = _patch(2500, seed=11)
    mx = sk.km_to_chord(max_km)
    m = "auto" if (method == "cells" and max_km == 0.01) else method
    idx, dist = sk.segment_knn(x.to(_dev(method)), None, 16, max_chord=mx, method=m)
    assert ((idx >= 0).sum() > 0) or max_km == 0.01
    _check(idx, dist, x, None, 16, [0, 2500], [0, 2500], None, mx, strict=True)


@pytest.mark.skipif(not CUDA, reason="kernels")
def test_cells_pair_near_a_cell_boundary():
    """Regression: with the cell coordinates in float32, rounding p + 1 put this pair (chord 1.94e-6) two cells apart
    for max_chord 2e-6, and the cell list never compared them.
    """
    a = torch.tensor([0.000006, 0.00000794], dtype=torch.float64)
    x = torch.stack([a.sin(), torch.zeros(2, dtype=torch.float64), a.cos()], dim=1).float().cuda()
    for method in ("tiled", "cells"):
        idx, _ = sk.segment_knn(x, None, 1, max_chord=2e-6, method=method)
        assert idx[:, 0].tolist() == [1, 0], method


@pytest.mark.parametrize("method", METHODS)
def test_no_maximum_keeps_antipodal_pairs(method):
    """Regression: with the default max_chord=2 (no maximum), rounding made the chord of near-antipodal pairs exceed 2
    and they were dropped. Here every segment holds a point and its antipode (rounded through float32 lat/lon).
    """
    g = torch.Generator().manual_seed(12)
    lat, lon = torch.rand(500, generator=g) * 160 - 80, torch.rand(500, generator=g) * 360 - 180
    p, q = _latlon(lat, lon), _latlon(-lat, lon + 180)
    x = torch.stack([p, q], 1).reshape(-1, 3)
    offsets = list(range(0, 1001, 2))
    for max_chord in (2.0, 5.0):
        m = "tiled" if method == "cells" else method  # the cell grid needs a finite maximum
        idx, _ = sk.segment_knn(x.to(_dev(method)), None, 1, x_offsets=offsets, max_chord=max_chord, method=m)
        assert torch.equal(idx.cpu()[:, 0], torch.arange(1000) ^ 1)  # each point's neighbour is its partner


@pytest.mark.skipif(not CUDA, reason="kernels")
def test_cells_rejects_unbounded_maximum():
    with pytest.raises(ValueError, match="use 'tiled'"):
        sk.segment_knn(_reports(100, seed=13).cuda(), None, 3, method="cells")


@pytest.mark.parametrize("method", METHODS)
def test_empty_inputs(method):
    """Regression: the cell-list path raised IndexError for empty x with queries."""
    x, y = _patch(50, seed=14), _patch(10, seed=15)
    dev = _dev(method)
    for xs, ys in ((x[:0], y), (x, y[:0]), (x[:0], y[:0])):
        idx, dist = sk.segment_knn(xs.to(dev), ys.to(dev), 3, max_chord=0.1, method=method)
        assert idx.shape == dist.shape == (ys.shape[0], 3)
        assert (idx == -1).all() and torch.isinf(dist).all()
    src, dst = sk.segment_knn_edges(x[:0].to(dev), 3, max_chord=0.1, method=method)
    assert src.numel() == dst.numel() == 0


@pytest.mark.skipif(not CUDA, reason="kernels")
@pytest.mark.parametrize(("method", "allowed"), [("tiled", 1), ("cells", 2)])
def test_few_synchronisations(method, allowed):
    """One synchronisation for the edge count; the cell list adds one for the number of occupied cells."""
    x = _reports(5000, seed=16).cuda()
    kw = dict(offsets=[0, 2000, 5000], min_chord=sk.km_to_chord(2.0), max_chord=sk.km_to_chord(150.0), method=method)
    sk.segment_knn_edges(x, 8, **kw)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sk.segment_knn_edges(x, 8, **kw)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    syncs = [w for w in caught if "synchroniz" in str(w.message)]
    assert len(syncs) <= allowed, [f"{w.filename}:{w.lineno}" for w in syncs]


@pytest.mark.skipif(not CUDA, reason="kernels")
@pytest.mark.parametrize("method", KERNELS)
def test_new_sizes_do_not_recompile(method):
    """The sizes change every call (reports per window, occupied cells): they must not select new kernel variants."""
    from anemoi.graphs.triton import segment_knn as kernels

    kernel = kernels._tiled_kernel if method == "tiled" else kernels._cells_kernel
    x = _reports(4000, seed=17).cuda()
    kw = dict(min_chord=0, max_chord=sk.km_to_chord(300.0), method=method)  # an int min_chord, as callers may pass
    sk.segment_knn(x[:3200], None, 8, **kw)
    before = sum(len(c[0]) for c in kernel.device_caches.values())
    for n in (3201, 3216, 3217, 3999, 4000):
        sk.segment_knn(x[:n], None, 8, **kw)
    assert sum(len(c[0]) for c in kernel.device_caches.values()) == before


def test_km_to_chord():
    assert sk.km_to_chord(0.0) == 0.0
    assert abs(sk.km_to_chord(math.pi * sk.EARTH_RADIUS_KM) - 2.0) < 1e-12
    assert sk.km_to_chord(1e9) == 2.0
    assert abs(sk.km_to_chord(150.0) - 150.0 / sk.EARTH_RADIUS_KM) < 1e-6


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(k=0), "k must"),
        (dict(min_chord=0.5, max_chord=0.5), "min_chord"),
        (dict(min_chord=-0.1), "min_chord"),
        (dict(x_offsets=[0, 5]), "x_offsets must"),
        (dict(x_offsets=[0, 60, 40, 100]), "x_offsets must"),
        (dict(y_offsets=[0, 100]), "y=None"),
    ],
)
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sk.segment_knn(_reports(100, seed=9), **kwargs)


def test_kernel_method_needs_cuda():
    with pytest.raises(ValueError, match="needs CUDA"):
        sk.segment_knn(_reports(100, seed=10), method="cells")
