# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Random cap crops on the synthetic box of crop_fixtures.py: exactness inside the inner cap,
unbiased loss weights over the centre set, fixed shapes, structure of the cut, and a global grid."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from crop_fixtures import HIDDEN_SPACING_KM
from crop_fixtures import crop_inputs
from crop_fixtures import make_box_graph
from crop_fixtures import make_inputs
from crop_fixtures import make_interp
from crop_fixtures import make_tiny_model

from anemoi.models.layers.crop import EARTH_RADIUS_KM
from anemoi.models.layers.crop import CropConfig
from anemoi.models.layers.crop import CropSampler
from anemoi.models.layers.crop import _count_within
from anemoi.models.layers.crop import fibonacci_sphere


@pytest.fixture(scope="module")
def box():
    graphs, coords = make_box_graph()
    return graphs, coords, make_interp(coords)


@pytest.fixture(scope="module")
def model(box, tmp_path_factory):
    graphs, _, interp = box
    path = str(tmp_path_factory.mktemp("dcrop") / "interp.npz")
    sp.save_npz(path, interp)
    return make_tiny_model(graphs, path)


def _area(graphs):
    return graphs["out_hres"]["data"].area_weight_ring2


def _sampler(model_or_graphs, interp=None, **kw):
    cfg = dict(radius_km=300.0, halo_km=4 * HIDDEN_SPACING_KM, centre_spacing_km=40.0, capacity_probes=64)
    cfg.update(kw)
    if interp is None:  # a model
        m = model_or_graphs
        return m.build_crop_sampler(cfg, node_weights=_area(m._graph_data))
    return CropSampler(model_or_graphs, interp, cfg, node_weights=_area(model_or_graphs))


def _forward(model, x, y, sigma, **kw):
    with torch.no_grad():
        return model.fwd_with_preconditioning(x, y, sigma, **kw)["out_hres"]


def test_inner_cap_is_exact_and_halo_is_not(model):
    s = _sampler(model)
    x, y, sigma = make_inputs(model, batch=2)
    full = _forward(model, x, y, sigma)
    gen = torch.Generator().manual_seed(0)
    worst_halo = 0.0
    for _ in range(4):
        crop = s.sample(gen)
        out = _forward(model, *crop_inputs(crop, x, y, sigma), crop=crop)
        ref = full[..., crop.idx_hres, :]
        inner = crop.inner_mask
        assert inner.any()
        err = (out[..., inner, :] - ref[..., inner, :]).abs().max().item()
        assert err < 1e-5, err
        real = torch.zeros_like(inner)
        real[: crop.counts["hres"]] = True
        worst_halo = max(worst_halo, (out[..., real & ~inner, :] - ref[..., real & ~inner, :]).abs().max().item())
    assert worst_halo > 1e-5  # the comparison can see a wrong crop


def test_no_halo_is_not_exact(model):
    cfg = dict(radius_km=300.0, halo_km=0.0, centre_spacing_km=40.0, capacity_probes=64)
    with pytest.raises(ValueError, match="NOT exact"):  # the start-up guard refuses it
        model.build_crop_sampler(cfg, node_weights=_area(model._graph_data))
    s = model.build_crop_sampler(cfg, node_weights=_area(model._graph_data), check_exactness=False)
    x, y, sigma = make_inputs(model, batch=1)
    full = _forward(model, x, y, sigma)
    crop = s.cut(len(s.centres) // 2)
    out = _forward(model, *crop_inputs(crop, x, y, sigma), crop=crop)
    i = crop.inner_mask
    assert (out[..., i, :] - full[..., crop.idx_hres[i], :]).abs().max().item() > 1e-5


@pytest.mark.parametrize("margin", [0.0, 300.0])
def test_weights_are_unbiased_over_the_centre_set(box, margin):
    graphs, _, interp = box
    s = _sampler(graphs, interp, centre_margin_km=margin)
    a = _area(graphs).double()
    acc = torch.zeros(s.n_data, dtype=torch.float64)
    for c in range(len(s.centres)):  # exact expectation: the centre draw is uniform over this finite set
        crop = s.cut(c)
        n = crop.counts["hres"]
        acc.index_add_(0, crop.idx_hres[:n], crop.loss_weight[:n].double())
    acc /= len(s.centres)
    torch.testing.assert_close(acc, a / a.sum(), rtol=1e-5, atol=1e-9)
    if margin >= 300.0:  # dilated centre set: every point equally likely, weights = area weights x constant
        p = s.p_incl
        assert float(p.max() / p.min()) < 1.15


def test_fixed_capacity_gives_one_shape(box):
    graphs, _, interp = box
    s = _sampler(graphs, interp, centre_margin_km=300.0, capacity_margin=0.05)
    gen = torch.Generator().manual_seed(1)
    shapes = set()
    for _ in range(40):
        c = s.sample(gen)
        if c.counts["fixed_shape"]:
            shapes.add(
                (
                    c.num_lres,
                    c.num_hres,
                    c.num_hidden,
                    c.enc_edge_index.shape[1],
                    c.proc_edge_index.shape[1],
                    c.dec_edge_index.shape[1],
                    tuple(c.interp.shape),
                )
            )
    assert len(shapes) == 1
    assert s.stats["fallback"] == 0


def test_cut_structure(box):
    graphs, _, interp = box
    s = _sampler(graphs, interp)
    g = graphs["out_hres"]
    crop = s.cut(3)
    nh, nd = crop.counts["hidden"], crop.counts["hres"]
    for ei in (crop.enc_edge_index, crop.proc_edge_index, crop.dec_edge_index):
        assert torch.all(ei[1][1:] >= ei[1][:-1])  # sorted by destination
    # every kept hidden node keeps all its encoder sources; every out point all its decoder sources
    enc = g["data", "to", "hidden"].edge_index
    deg_full = torch.bincount(enc[1], minlength=s.n_hidden)
    deg_crop = torch.bincount(crop.enc_edge_index[1], minlength=crop.num_hidden)[:nh]
    assert torch.equal(deg_crop, deg_full[crop.idx_hidden[:nh]])
    dec = g["hidden", "to", "data"].edge_index
    out_pts = crop.loss_weight[:nd] > 0
    deg_full = torch.bincount(dec[1], minlength=s.n_data)[crop.idx_hres[:nd]]
    deg_crop = torch.bincount(crop.dec_edge_index[1], minlength=crop.num_hres)[:nd]
    assert torch.equal(deg_crop[out_pts], deg_full[out_pts])
    # the interpolation sub-block reproduces the full upsampling on the kept points
    x = torch.randn(s.n_lres, dtype=torch.float64)
    full = torch.from_numpy(sp.csr_matrix(interp) @ x.numpy())
    part = torch.sparse.mm(crop.interp.double(), x[crop.idx_lres][:, None])[:, 0]
    torch.testing.assert_close(part[:nd], full[crop.idx_hres[:nd]])


def test_padded_backward_runs(model):
    s = _sampler(model)
    crop = s.sample(torch.Generator().manual_seed(3))
    model.train()
    try:
        x, y, sigma = make_inputs(model, batch=2)
        out = model.fwd_with_preconditioning(*crop_inputs(crop, x, y, sigma), crop=crop)["out_hres"]
        (out.square().mean(dim=(0, 1, 2, 4)) * crop.loss_weight).sum().backward()
        grads = [q.grad for q in model.parameters() if q.requires_grad]
        assert any(g is not None and g.abs().sum() > 0 for g in grads)
        assert all(g is None or torch.isfinite(g).all() for g in grads)
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def test_global_grid_has_constant_inclusion_probability():
    from torch_geometric.data import HeteroData

    pts = fibonacci_sphere(3000)
    lat = torch.asin(pts[:, 2])
    lon = torch.atan2(pts[:, 1], pts[:, 0])
    rad = torch.stack([lat, lon], 1).float()
    hid = fibonacci_sphere(800)
    hrad = torch.stack([torch.asin(hid[:, 2]), torch.atan2(hid[:, 1], hid[:, 0])], 1).float()
    from scipy.spatial import cKDTree

    def knn(src, dst, k):
        _, nn = cKDTree(src.numpy()).query(dst.numpy(), k=k)
        return torch.from_numpy(np.stack([nn.ravel(), np.repeat(np.arange(len(dst)), k)])).long()

    g = HeteroData()
    g["data"].x, g["hidden"].x = rad, hrad
    for key, ei in (
        (("data", "to", "hidden"), knn(pts, hid, 4)),
        (("hidden", "to", "hidden"), knn(hid, hid, 7)),
        (("hidden", "to", "data"), knn(hid, pts, 3)),
    ):
        g[key].edge_index = ei
        g[key].edge_length = torch.rand(ei.shape[1], 1)
        g[key].edge_dirs = torch.rand(ei.shape[1], 2)
    interp = sp.identity(3000, format="csr")
    cfg = dict(radius_km=1500.0, halo_km=500.0, centre_spacing_km=150.0, capacity_probes=16)
    s = CropSampler(g, interp, cfg, node_weights=torch.ones(3000))
    assert s.is_global
    expect = (1 - math.cos(1500.0 / EARTH_RADIUS_KM)) / 2  # cap area / sphere area
    assert abs(float(s.p_incl.mean()) / expect - 1) < 1e-12  # analytic on the globe
    q = torch.full((len(s.centres),), 1.0 / len(s.centres), dtype=torch.float64)
    exact = _count_within(s.xyz_data, s.centres, q, s.cos_in)
    assert float((exact / expect - 1).abs().max()) < 0.05  # the lattice count agrees with the analytic value
    # the caps nearest the date line and the north pole cut without error
    for target in (torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 1.0])):
        c = int(torch.argmax(s.centres @ target.double()))
        assert s.cut(c).counts["inner"] > 0


def test_crop_refuses_model_sharding(model):
    class _Group:
        def size(self):
            return 2

    with pytest.raises(NotImplementedError):
        model._check_crop_supported("out_hres", model_comm_group=_Group())


def test_config():
    with pytest.raises(ValueError):
        CropConfig.from_any({"radius_kms": 100.0})
    with pytest.raises(ValueError):
        CropConfig(validation_caps=4)  # needs loader_read
    cfg = CropConfig(loader_read=True, validation_caps=16, radius_km=4000.0, validation_radius_km=3000.0)
    assert cfg.for_validation().radius_km == 3000.0
    assert CropConfig(radius_km=1200.0).for_validation().radius_km == 1200.0
    assert not CropConfig.from_any(None).enabled
