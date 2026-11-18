# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Adversarial checks of crop training (review of 18 Nov 2026), on the synthetic box of crop_fixtures.py.

1. The structural guard (``CropSampler.dependency_check``) and the numbers agree: for every depth and halo
   tried, a crop the guard calls exact IS exact on the inner cap, and a crop it refuses is NOT.
2. Gradients: the parameter gradient of a crop step equals the gradient of the full-grid loss whose weights
   are the crop's weights scattered on the grid. This is the statement crop training relies on.
3. Padding: the same crop padded to two different sizes gives the same outputs on its real points and the
   same gradients.
4. Expectation: averaged over every centre, the crop loss equals the full-grid loss (unbiasedness of the
   estimator on a fixed field, not only of the weights).
"""

from __future__ import annotations

import pytest
import scipy.sparse as sp
import torch
from crop_fixtures import HIDDEN_SPACING_KM
from crop_fixtures import crop_inputs
from crop_fixtures import make_box_graph
from crop_fixtures import make_inputs
from crop_fixtures import make_interp
from crop_fixtures import make_tiny_model

from anemoi.models.layers.crop import CropSampler


@pytest.fixture(scope="module")
def box():
    graphs, coords = make_box_graph()
    return graphs, coords, make_interp(coords)


@pytest.fixture(scope="module")
def interp_path(box, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("crop_review") / "interp.npz")
    sp.save_npz(path, box[2])
    return path


_MODELS: dict = {}


def _model(box, interp_path, layers: int):
    if layers not in _MODELS:
        _MODELS[layers] = make_tiny_model(box[0], interp_path, num_layers=layers, seed=layers)
    return _MODELS[layers]


def _area(graphs):
    return graphs["out_hres"]["data"].area_weight_ring2


def _sampler(model, **kw):
    cfg = dict(radius_km=300.0, halo_km=4 * HIDDEN_SPACING_KM, centre_spacing_km=40.0, capacity_probes=32)
    cfg.update(kw)
    return model.build_crop_sampler(cfg, node_weights=_area(model._graph_data), check_exactness=False)


def _inner_error(model, crop, x, y, sigma, full):
    with torch.no_grad():
        out = model.fwd_with_preconditioning(*crop_inputs(crop, x, y, sigma), crop=crop)["out_hres"]
    i = crop.inner_mask
    return (out[..., i, :] - full[..., crop.idx_hres[i], :]).abs().max().item()


@pytest.mark.parametrize("layers", [1, 2, 4])
def test_guard_agrees_with_the_numbers(box, interp_path, layers):
    """Guard 'exact' => the inner cap is BITWISE equal to the full grid; guard 'not exact' => it differs.

    The error of an inexact crop decays geometrically with the halo (here 2e-2 at no halo, 4e-7 one hop short
    of exact with 4 layers), so a numerical tolerance cannot tell a thin halo from an exact one, least of all in
    bf16. The guard decides from the graph."""
    model = _model(box, interp_path, layers)
    x, y, sigma = make_inputs(model, batch=1, seed=11)
    with torch.no_grad():
        full = model.fwd_with_preconditioning(x, y, sigma)["out_hres"]
    seen = {True: 0, False: 0}
    for halo_hops in (0, 1, 2, 3, 4, 6, 8):
        s = _sampler(model, halo_km=halo_hops * HIDDEN_SPACING_KM)
        n = s.centres.shape[0]
        for c in (n // 2, n // 3, (2 * n) // 3):
            r = s.dependency_check(c, layers)
            err = _inner_error(model, s.cut(c), x, y, sigma, full)
            if r["ok"]:
                assert err == 0.0, (layers, halo_hops, c, r, err)
            else:
                assert err > 0.0, (layers, halo_hops, c, r, err)
            seen[r["ok"]] += 1
    assert seen[True] and seen[False]  # both verdicts were exercised


def test_reach_grows_with_depth(box, interp_path):
    """The receptive reach the guard reports grows with the processor depth (about one hop per layer)."""
    model = _model(box, interp_path, 1)
    s = _sampler(model, halo_km=12 * HIDDEN_SPACING_KM, radius_km=150.0)
    c = s.centres.shape[0] // 2
    reach = [s.dependency_check(c, layers)["reach_km"] for layers in (0, 2, 4, 6)]
    assert all(b > a for a, b in zip(reach, reach[1:])), reach
    # max_layers is consistent with ok at every depth
    r = s.dependency_check(c, 1, extra_layers=40)
    m = r["max_layers"]
    assert 1 <= m < 41
    assert s.dependency_check(c, m)["ok"] and not s.dependency_check(c, m + 1)["ok"]


def test_start_up_guard_raises_for_a_deep_network_with_a_thin_halo(box, interp_path):
    model = _model(box, interp_path, 4)
    cfg = dict(radius_km=300.0, halo_km=2 * HIDDEN_SPACING_KM, centre_spacing_km=40.0, capacity_probes=32)
    with pytest.raises(ValueError, match="NOT exact"):
        model.build_crop_sampler(cfg, node_weights=_area(model._graph_data))
    cfg["halo_km"] = 8 * HIDDEN_SPACING_KM
    s = model.build_crop_sampler(cfg, node_weights=_area(model._graph_data))
    assert s.exactness["spare_layers"] >= 0


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("layers", [1, 2])
def test_crop_gradient_equals_the_full_grid_gradient_with_scattered_weights(box, interp_path, layers):
    model = _model(box, interp_path, layers)
    s = _sampler(model)
    x, y, sigma = make_inputs(model, batch=1, seed=5)
    target = torch.randn_like(y["out_hres"])
    model.train()
    try:
        for c in (s.centres.shape[0] // 4, s.centres.shape[0] // 2):
            assert s.dependency_check(c, layers)["ok"]
            crop = s.cut(c)
            # crop step
            model.zero_grad(set_to_none=True)
            out = model.fwd_with_preconditioning(*crop_inputs(crop, x, y, sigma), crop=crop)["out_hres"]
            err = (out - target[..., crop.idx_hres, :]).square().mean(dim=(0, 1, 2, 4))
            loss_crop = (err * crop.loss_weight).sum()
            loss_crop.backward()
            g_crop = _grads(model)
            # full-grid step with the crop's weights scattered (padding repeats carry weight 0)
            w_full = torch.zeros(y["out_hres"].shape[-2])
            w_full.index_add_(0, crop.idx_hres, crop.loss_weight)
            model.zero_grad(set_to_none=True)
            out = model.fwd_with_preconditioning(x, y, sigma)["out_hres"]
            loss_full = ((out - target).square().mean(dim=(0, 1, 2, 4)) * w_full).sum()
            loss_full.backward()
            g_full = _grads(model)
            assert torch.allclose(loss_crop, loss_full, rtol=1e-5, atol=1e-7)
            assert g_crop.keys() == g_full.keys()
            for name in g_full:
                assert torch.allclose(g_crop[name], g_full[name], rtol=1e-4, atol=1e-7), name
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def test_padding_does_not_change_outputs_or_gradients(box, interp_path):
    model = _model(box, interp_path, 2)
    s = _sampler(model)
    c = s.centres.shape[0] // 2
    crop_a = s.cut(c)
    s.capacities = {k: v + 40 * s.cfg.pad_multiple for k, v in s.capacities.items()}  # much more padding
    crop_b = s.cut(c)
    assert crop_b.num_hres > crop_a.num_hres and crop_b.num_hidden > crop_a.num_hidden
    n = crop_a.counts["hres"]
    x, y, sigma = make_inputs(model, batch=1, seed=7)
    target = torch.randn_like(y["out_hres"])
    model.train()
    try:
        outs, grads = [], []
        for crop in (crop_a, crop_b):
            model.zero_grad(set_to_none=True)
            out = model.fwd_with_preconditioning(*crop_inputs(crop, x, y, sigma), crop=crop)["out_hres"]
            ((out - target[..., crop.idx_hres, :]).square().mean(dim=(0, 1, 2, 4)) * crop.loss_weight).sum().backward()
            outs.append(out[..., :n, :].detach())
            grads.append(_grads(model))
        assert torch.allclose(outs[0], outs[1], rtol=0, atol=1e-6)
        for name in grads[0]:
            assert torch.allclose(grads[0][name], grads[1][name], rtol=1e-5, atol=1e-8), name
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def test_crop_loss_is_unbiased_over_all_centres(box):
    """Mean over every centre of the crop loss of a fixed error field = the full-grid area-weighted loss."""
    graphs, _, interp = box
    cfg = dict(radius_km=300.0, halo_km=4 * HIDDEN_SPACING_KM, centre_spacing_km=40.0, capacity_probes=32)
    a = _area(graphs).double()
    s = CropSampler(graphs, interp, cfg, node_weights=a)
    err = torch.rand(s.n_data, dtype=torch.float64, generator=torch.Generator().manual_seed(3)) ** 3
    full = float((a / a.sum() * err).sum())
    acc = 0.0
    n = s.centres.shape[0]
    for c in range(n):
        crop = s.cut(c)
        acc += float((crop.loss_weight.double() * err[crop.idx_hres]).sum())
    assert abs(acc / n / full - 1) < 1e-5, (acc / n, full)


def test_cropped_interpolation_equals_the_full_one_on_every_real_point(box, interp_path):
    """The O320 -> O1280 upsampling through crop.interp equals the full upsampling on every kept point (halo too)."""
    model = _model(box, interp_path, 1)
    s = _sampler(model)
    _, _, _, raw = make_inputs(model, batch=2, seed=9, return_raw=True)
    with torch.no_grad():
        full = model.residual["in_lres"](raw)
        for c in (0, s.centres.shape[0] // 2, s.centres.shape[0] - 1):
            crop = s.cut(c)
            part = model.residual["in_lres"](raw[..., crop.idx_lres, :], projection_matrix=crop.interp)
            n = crop.counts["hres"]
            assert torch.allclose(part[..., :n, :], full[..., crop.idx_hres[:n], :], rtol=0, atol=1e-6)
