# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import inspect
import math

import pytest
import torch

from anemoi.graphs.edges.builders.euclidean import lookup_knn as lk
from anemoi.graphs.edges.builders.euclidean.lookup_knn import LookupKNN
from anemoi.graphs.edges.builders.euclidean.lookup_knn import LookupKNNNotSupported
from anemoi.graphs.edges.builders.euclidean.lookup_knn import mean_spacing_deg

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _sphere(n: int, seed: int) -> torch.Tensor:
    v = torch.randn(n, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return (v / v.norm(dim=1, keepdim=True)).float()


def _stress_queries() -> torch.Tensor:
    """Poles, 45 degrees, the date line and the equator."""
    s = math.sqrt(0.5)
    pts = [[0, 0, 1], [0, 0, -1], [s, 0, s], [-s, 0, -s], [0, s, s], [-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]]
    lat = torch.linspace(-90, 90, 721, dtype=torch.float64)
    ring = lk._latlon_deg_to_xyz(lat, torch.full_like(lat, 180.0))
    return torch.cat([torch.tensor(pts, dtype=torch.float64), ring]).float()


def _assert_exact(x: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, k: int) -> None:
    """The returned neighbours have the same distances as the true k nearest (ties may pick other points)."""
    d = torch.cdist(y.double(), x.double())
    ref = torch.topk(d, k, dim=1, largest=False).values
    got = torch.sort(d.gather(1, idx.long().cpu()), dim=1).values
    assert (idx >= 0).all()
    assert torch.allclose(got, ref, atol=1e-6, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [1, 3, 4])
def test_lookup_knn_exact(device, k):
    x = _sphere(3000, seed=0).to(device)
    y = torch.cat([_sphere(5000, seed=1), _stress_queries()]).to(device)
    table = LookupKNN(x, k=4)
    idx, dist = table.query(y, k)
    assert idx.shape == (y.shape[0], k) and dist.shape == (y.shape[0], k)
    _assert_exact(x.cpu(), y.cpu(), idx.cpu(), k)


@pytest.mark.parametrize("device", DEVICES)
def test_lookup_knn_cell_size_does_not_change_result(device):
    x = _sphere(2000, seed=2).to(device)
    y = _sphere(3000, seed=3).to(device)
    for cell_deg in (1.0, 3.0, 8.0):
        idx, _ = LookupKNN(x, k=3, cell_deg=cell_deg).query(y, 3)
        _assert_exact(x.cpu(), y.cpu(), idx.cpu(), 3)


def test_lookup_knn_matches_pyg_format():
    """Same edge index layout as torch_geometric.nn.knn: rows (query index, searched index), k per query."""
    x, y = _sphere(2000, seed=4), _sphere(500, seed=5)
    edge_index = lk.lookup_knn(x, y, 3, name="x")
    assert edge_index.shape == (2, 1500)
    assert torch.equal(edge_index[0], torch.arange(500).repeat_interleave(3))
    _assert_exact(x, y, edge_index[1].view(-1, 3), 3)


def test_mean_spacing():
    # 41,253 square degrees on the sphere: one point per square degree is a mean spacing of 1 degree
    assert abs(mean_spacing_deg(41253) - 1.0) < 1e-3


STRETCHED_KEPT_MIN = 0.1  # kept / returned radius pairs: 0.026 with one radius per chunk, 0.21 per bound bucket


def test_stretched_point_set():
    """Dense region plus coarse global points: exact, and not refused (the set covers the globe)."""
    lat, lon = torch.meshgrid(torch.linspace(40, 60, 120), torch.linspace(0, 30, 150), indexing="ij")
    dense = lk._latlon_deg_to_xyz(lat.flatten().double(), lon.flatten().double()).float()
    x = torch.cat([dense, _sphere(6000, seed=12)])
    y = torch.cat([_sphere(3000, seed=13), dense[::7] + 1e-3]).float()
    y = y / y.norm(dim=1, keepdim=True)
    table = LookupKNN(x, k=3)
    idx, _ = table.query(y, 3)
    _assert_exact(x, y, idx, 3)
    if table._use_pyg:
        # Regression: one radius per chunk of latitude rows, sized for the coarse cells, returned ~40 times the points
        # the table keeps (spacing ratio ~13 here). Each bound bucket now has its own radius.
        assert table.cand.numel() / table._radius_pairs > STRETCHED_KEPT_MIN


def test_regional_point_set_is_refused():
    """A set covering a small region only: some cell centres are far from every point. No fallback: an error."""
    lat, lon = torch.meshgrid(torch.linspace(40, 50, 40), torch.linspace(0, 10, 40), indexing="ij")
    x = lk._latlon_deg_to_xyz(lat.flatten().double(), lon.flatten().double()).float()
    with pytest.raises(LookupKNNNotSupported):
        LookupKNN(x, k=3)
    lk.clear_lookup_cache()
    with pytest.raises(LookupKNNNotSupported, match="auto or sklearn backend"):
        lk.lookup_knn(x, _sphere(10, seed=6), 3, name="regional")


def test_cache_by_name_and_k():
    """One table per (node-set name, k): a table built for a larger k would scan longer candidate lists."""
    lk.clear_lookup_cache()
    x, y = _sphere(2000, seed=14), _sphere(500, seed=15)
    lk.lookup_knn(x, y, 10, name="hidden")
    table = lk._CACHE[("hidden", 10, "cpu")].table
    lk.lookup_knn(x, y, 10, name="hidden")
    assert lk._CACHE[("hidden", 10, "cpu")].table is table and table.k == 10
    _assert_exact(x, y, lk.lookup_knn(x, y, 24, name="hidden")[1].view(-1, 24), 24)
    lk.lookup_knn(x, y, 10, name="hidden[mask]")
    assert set(lk._CACHE) == {("hidden", 10, "cpu"), ("hidden", 24, "cpu"), ("hidden[mask]", 10, "cpu")}


def test_cache_name_collision_rebuilds(caplog):
    """A different node set under a cached name is detected and rebuilt (with a warning), never answered stale."""
    lk.clear_lookup_cache()
    x1, x2, y = _sphere(2000, seed=16), _sphere(2000, seed=17), _sphere(500, seed=18)
    lk.lookup_knn(x1, y, 3, name="hidden")
    with caplog.at_level("WARNING"):
        e = lk.lookup_knn(x2, y, 3, name="hidden")
    assert "differ from its cached table" in caplog.text
    _assert_exact(x2, y, e[1].view(-1, 3), 3)


def test_cache_changing_node_set_rebuilds():
    """A node set that changes between calls under one name, as in a graph rebuilt per batch, is never stale."""
    lk.clear_lookup_cache()
    y = _sphere(500, seed=21)
    for n, seed in ((2000, 22), (2500, 23), (2500, 24)):  # a new size, then a new set of the same size
        x = _sphere(n, seed=seed)
        _assert_exact(x, y, lk.lookup_knn(x, y, 3, name="data")[1].view(-1, 3), 3)


def test_cache_permuted_node_set_rebuilds():
    """The same points in another order are a different node set: the table's indices refer to positions."""
    lk.clear_lookup_cache()
    x, y = _sphere(2000, seed=30), _sphere(500, seed=31)
    lk.lookup_knn(x, y, 3, name="perm")
    perm = torch.cat([torch.tensor([0]), torch.randperm(1998, generator=torch.Generator().manual_seed(0)) + 1])
    xp = torch.cat([x[perm], x[-1:]])  # first and last node unchanged
    _assert_exact(xp, y, lk.lookup_knn(xp, y, 3, name="perm")[1].view(-1, 3), 3)


def test_cache_change_after_verification_rebuilds_on_cpu():
    """On the CPU the coordinates are compared on every call, not only on the first reuse."""
    lk.clear_lookup_cache()
    x1, x2, y = _sphere(2000, seed=32), _sphere(2000, seed=33), _sphere(500, seed=34)
    for x in (x1, x1, x1, x2):
        _assert_exact(x, y, lk.lookup_knn(x, y, 3, name="data")[1].view(-1, 3), 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the deferred comparison is CUDA only")
def test_cache_change_after_verification_raises_on_cuda():
    """On CUDA a change after the first reuse is found without synchronising, on a later call, and raises."""
    lk.clear_lookup_cache()
    x1, x2, y = _sphere(2000, seed=35).cuda(), _sphere(2000, seed=36).cuda(), _sphere(500, seed=37).cuda()
    lk.lookup_knn(x1, y, 3, name="data")
    lk.lookup_knn(x1, y, 3, name="data")  # first reuse: verified on the host
    lk.lookup_knn(x2, y, 3, name="data")  # the change: answered from the stale table, flagged on the device
    torch.cuda.synchronize()
    with pytest.raises(lk.LookupKNNStaleTable, match="'data'"):
        lk.lookup_knn(x2, y, 3, name="data")
    # the stale entry was dropped: the next call rebuilds it
    _assert_exact(x2.cpu(), y.cpu(), lk.lookup_knn(x2, y, 3, name="data")[1].view(-1, 3).cpu(), 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the deferred comparison is CUDA only")
def test_cache_unchanged_node_set_never_flagged_on_cuda():
    """Equal coordinates in a new tensor, a non-contiguous or a misaligned one: the same fingerprint, no false alarm."""
    lk.clear_lookup_cache()
    x, y = _sphere(2000, seed=38).cuda(), _sphere(500, seed=39).cuda()
    misaligned = torch.cat([torch.zeros(1, 3, device="cuda"), x])[1:]  # contiguous, 12 bytes into its storage
    for xi in (x, x, x.clone(), x.t().contiguous().t(), x.double().float(), misaligned):
        lk.lookup_knn(xi, y, 3, name="mesh")
        torch.cuda.synchronize()  # let each deferred comparison complete, so the next call reads it
    lk.lookup_knn(x, y, 3, name="mesh")
    torch.cuda.synchronize()
    lk.lookup_knn(x, y, 3, name="mesh")


def test_cell_formula_ignores_vector_length_near_poles():
    """float32 coordinates deviate from unit length by ~1e-7; near the poles this must not move a query out of its
    cell by more than the table's margin (asin(z) did, by up to ~0.01 degrees on a 0.25-degree grid).
    """
    from anemoi.graphs.triton.lookup_knn import cells_reference

    nlat, nlon, lat0, dlat, dlon = 720, 1440, -90.0, 0.25, 0.25
    margin = inspect.signature(LookupKNN).parameters["margin_deg"].default
    lat_b = 90.0 - dlat  # boundary between the two northernmost rows
    lat = lat_b + torch.linspace(-0.01, 0.01, 20001, dtype=torch.float64)
    lon = torch.linspace(-180, 180, 20001, dtype=torch.float64)
    q64 = lk._latlon_deg_to_xyz(lat, lon)
    true_row = torch.floor((lat - lat0) / dlat).long()
    for eps in (-3e-7, -1e-7, 1e-7, 3e-7):
        row = cells_reference((q64 * (1 + eps)).float(), nlat, nlon, lat0, dlat, dlon) // nlon
        beyond_margin = (row != true_row) & ((lat - lat_b).abs() > margin)
        assert not beyond_margin.any(), f"|q| = 1{eps:+g}: {int(beyond_margin.sum())} queries in the wrong row"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [7, 16])
def test_lookup_knn_exact_larger_k(device, k):
    """k that is not a power of two (padded columns in the kernel) and k above 8."""
    x = _sphere(3000, seed=42).to(device)
    y = torch.cat([_sphere(4000, seed=43), _stress_queries()]).to(device)
    idx, _ = LookupKNN(x, k=k).query(y, k)
    _assert_exact(x.cpu(), y.cpu(), idx.cpu(), k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
def test_kernel_output_offsets_do_not_overflow_int32():
    """Queries x k beyond 2^31 outputs: the rows past 2^31 are written correctly (int64 offsets)."""
    from anemoi.graphs.triton import lookup_knn as tk

    k = 64
    q_count = (1 << 31) // k + 1024
    if torch.cuda.mem_get_info()[0] < 20 * 2**30:
        pytest.skip("needs about 18 GB of free GPU memory")
    table = LookupKNN(_sphere(20000, seed=41).cuda(), k=k)
    q = torch.randn(q_count, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    q = q / q.norm(dim=1, keepdim=True)
    idx, dist = tk.query(
        q, table.points, table.start, table.len, table.cand, k,
        table.nlat, table.nlon, table.lat0, table.dlat, table.dlon,
    )  # fmt: skip
    tail_i, tail_d = idx[-1024:].long().cpu(), dist[-1024:].cpu()
    q_tail = q[-1024:].cpu()
    del idx, dist
    torch.cuda.empty_cache()
    _assert_exact(table.points.cpu(), q_tail, tail_i, k)
    ref = torch.sort((table.points.cpu()[tail_i] - q_tail[:, None]).norm(dim=2), dim=1).values
    assert torch.allclose(torch.sort(tail_d, dim=1).values, ref, atol=1e-6)


def test_cache_limit(monkeypatch):
    lk.clear_lookup_cache()
    monkeypatch.setattr(lk, "MAX_CACHED_NODE_SETS", 2)
    x, y = _sphere(2000, seed=19), _sphere(100, seed=20)
    lk.lookup_knn(x, y, 3, name="a")
    lk.lookup_knn(x, y, 3, name="b")
    with pytest.raises(RuntimeError, match="tables cached"):
        lk.lookup_knn(x, y, 3, name="c")
    with pytest.raises(RuntimeError, match="tables cached"):  # a further k of a cached name is a further table
        lk.lookup_knn(x, y, 4, name="a")
    lk.clear_lookup_cache()


def test_slow_build_warns(caplog):
    with caplog.at_level("WARNING"):
        LookupKNN(_sphere(500, seed=9), k=3, warn_build_seconds=0.0)
    assert "looks like about" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compares the Triton cell formula with its torch twin")
def test_kernel_and_torch_cells_agree():
    """The cell formula is written twice (Triton, and torch for the CPU path): hold them to the same answer."""
    import triton
    import triton.language as tl

    from anemoi.graphs.triton import lookup_knn as tk

    @triton.jit
    def _cells(q_ptr, out_ptr, Q, nlat, nlon, lat0, dlat, dlon, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < Q
        qx = tl.load(q_ptr + offs * 3 + 0, mask=m, other=1.0)
        qy = tl.load(q_ptr + offs * 3 + 1, mask=m, other=0.0)
        qz = tl.load(q_ptr + offs * 3 + 2, mask=m, other=0.0)
        tl.store(out_ptr + offs, tk.cell_index(qx, qy, qz, nlat, nlon, lat0, dlat, dlon), mask=m)

    table = LookupKNN(_sphere(3000, seed=25).cuda(), k=3)
    q = torch.cat([_sphere(20000, seed=26), _stress_queries()]).cuda().contiguous()
    out = torch.empty(q.shape[0], dtype=torch.int32, device="cuda")
    _cells[(triton.cdiv(q.shape[0], 128),)](
        q, out, q.shape[0], table.nlat, table.nlon, table.lat0, table.dlat, table.dlon, BLOCK=128
    )
    assert torch.equal(out.long(), table._cells_torch(q))


@pytest.mark.parametrize("builder_cls", ["KNNEdges", "ReversedKNNEdges", "MutualKNNEdges"])
def test_invalid_backend(builder_cls):
    from anemoi.graphs import edges

    with pytest.raises(AssertionError):
        getattr(edges, builder_cls)("a", "b", 3, backend="kdtree")


def test_mutual_knn_has_no_lookup_backend():
    from anemoi.graphs import edges

    with pytest.raises(AssertionError):
        edges.MutualKNNEdges("a", "b", 3, backend="lookup")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("builder_cls", ["KNNEdges", "ReversedKNNEdges"])
def test_knn_edge_builders_lookup_backend(builder_cls, device):
    """backend="lookup" gives the same edges as the default brute-force backend (up to ties)."""
    from anemoi.graphs import edges

    x, y = _sphere(2000, seed=7).to(device), _sphere(3000, seed=8).to(device)
    lookup = getattr(edges, builder_cls)("a", "b", 3, backend="lookup")
    brute = getattr(edges, builder_cls)("a", "b", 3)
    lk.clear_lookup_cache()
    e_lookup = lookup.compute_edge_index_from_coords(x, y, **lookup.prepare_method_kwargs(x, y)).cpu()
    assert lk._CACHE, "the lookup table was not built"
    e_brute = brute.compute_edge_index_from_coords(x, y, **brute.prepare_method_kwargs(x, y)).cpu()
    assert e_lookup.shape == e_brute.shape
    xc, yc = x.cpu(), y.cpu()

    def dists(ei):  # (source, target) edges, grouped by the query side
        query = ei[1] if builder_cls == "KNNEdges" else ei[0]
        order = torch.argsort(query, stable=True)
        return torch.sort((xc[ei[0]] - yc[ei[1]]).norm(dim=1)[order].view(-1, 3), dim=1).values

    assert torch.allclose(dists(e_lookup), dists(e_brute), atol=1e-6, rtol=0)


def test_non_finite_searched_points_raise():
    x = _sphere(2000, seed=50)
    x[7, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        LookupKNN(x, k=3)


def test_non_finite_queries_raise_on_cpu():
    lk.clear_lookup_cache()
    x, y = _sphere(2000, seed=51), _sphere(100, seed=52)
    y[3, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        lk.lookup_knn(x, y, 3, name="mesh")
    _assert_exact(x, y[4:], lk.lookup_knn(x, y[4:], 3, name="mesh")[1].view(-1, 3), 3)  # the table is still usable


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the deferred check is CUDA only")
def test_non_finite_queries_raise_later_on_cuda():
    """On CUDA non-finite queries are found without synchronising: the next call raises, and the table is kept."""
    lk.clear_lookup_cache()
    x, y = _sphere(2000, seed=53).cuda(), _sphere(500, seed=54).cuda()
    bad = y.clone()
    bad[3, 2] = float("inf")
    lk.lookup_knn(x, bad, 3, name="mesh")  # the building call: answered, flagged on the device
    torch.cuda.synchronize()
    table = lk._CACHE[("mesh", 3, str(x.device))].table
    with pytest.raises(ValueError, match="non-finite"):
        lk.lookup_knn(x, y, 3, name="mesh")
    for _ in range(3):  # reported once; finite queries then work, from the same table
        e = lk.lookup_knn(x, y, 3, name="mesh")
        torch.cuda.synchronize()
    assert lk._CACHE[("mesh", 3, str(x.device))].table is table
    _assert_exact(x.cpu(), y.cpu(), e[1].view(-1, 3).cpu(), 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CPU and a CUDA device")
def test_cache_per_device(caplog):
    """A node set searched on the CPU and on CUDA under one name: a table on each, no rebuild and no warning."""
    lk.clear_lookup_cache()
    x, y = _sphere(2000, seed=55), _sphere(500, seed=56)
    with caplog.at_level("WARNING"):
        for device in ("cpu", "cuda", "cpu", "cuda"):
            e = lk.lookup_knn(x.to(device), y.to(device), 3, name="mesh")
            _assert_exact(x, y, e[1].view(-1, 3).cpu(), 3)
    assert "differ from its cached table" not in caplog.text
    assert {key[2] for key in lk._CACHE} == {"cpu", str(x.cuda().device)}
