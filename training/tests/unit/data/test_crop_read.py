# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Loader-side read of crops (data/crop_read.py) against the full-graph CropSampler on a toy
global grid ordered north to south: same centres, and every cut's ids inside the loaded latitude band.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import HeteroData

from anemoi.models.layers.crop import CropSampler
from anemoi.models.layers.crop import fibonacci_sphere
from anemoi.training.data.crop_read import CropBandReader
from anemoi.training.data.crop_read import band_local_index

R_KM = 6371.0
CFG = dict(
    radius_km=1500.0,
    halo_km=400.0,
    centre_spacing_km=300.0,
    capacity_probes=16,
    loader_read=True,
    loader_margin_km=2500.0,
)  # toy: mesh ~750 km, lres ~580 km apart: the closure reaches far past the cap
# (on o2560 / r9 the closure is one decoder kNN (~14 km) plus one encoder cut-off: the 300 km default is ample)


def _rad(pts: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.asin(pts[:, 2]), torch.atan2(pts[:, 1], pts[:, 0])], 1).float()


def _knn(src, dst, k):
    _, nn = cKDTree(src.numpy()).query(dst.numpy(), k=k)
    return torch.from_numpy(np.stack([nn.ravel(), np.repeat(np.arange(len(dst)), k)])).long()


@pytest.fixture(scope="module")
def globe():
    hres, lres, hid = fibonacci_sphere(6000), fibonacci_sphere(1500), fibonacci_sphere(900)
    g = HeteroData()
    g["data"].x, g["hidden"].x = _rad(hres), _rad(hid)
    # encoder: each hidden node reads its 10 nearest data points (reach beyond the cap is the closure the band covers)
    for key, ei in (
        (("data", "to", "hidden"), _knn(hres, hid, 10)),
        (("hidden", "to", "hidden"), _knn(hid, hid, 7)),
        (("hidden", "to", "data"), _knn(hid, hres, 3)),
    ):
        g[key].edge_index = ei
        g[key].edge_length = torch.rand(ei.shape[1], 1)
        g[key].edge_dirs = torch.rand(ei.shape[1], 2)
    dist, nn = cKDTree(lres.numpy()).query(hres.numpy(), k=4)
    w = 1.0 / (dist + 1e-6)
    w = w / w.sum(1, keepdims=True)
    interp = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(hres)), 4), nn.ravel())), shape=(len(hres), len(lres)))
    sampler = CropSampler(g, interp, CFG, node_weights=torch.ones(len(hres)))
    lat = lambda p: np.degrees(np.arcsin(p[:, 2].numpy()))  # noqa: E731
    reader = CropBandReader(
        {"hres": lat(hres), "lres": lat(lres)},
        {"in_lres": "lres", "in_hres": "hres", "out_hres": "hres"},
        radius_km=CFG["radius_km"],
        halo_km=CFG["halo_km"],
        centre_spacing_km=CFG["centre_spacing_km"],
        margin_km=CFG["loader_margin_km"],
    )
    return sampler, reader


def test_reader_indexes_the_samplers_centres(globe):
    sampler, reader = globe
    assert sampler.is_global
    assert reader.num_centres == sampler.centres.shape[0]
    lat_s = np.degrees(np.arcsin(sampler.centres[:, 2].cpu().numpy()))
    np.testing.assert_allclose(reader.centre_lat, lat_s, atol=1e-9)


def test_every_cut_lies_in_its_band(globe):
    sampler, reader = globe
    rng = np.random.default_rng(0)
    centres = list(rng.integers(reader.num_centres, size=150)) + [0, reader.num_centres - 1]  # + both poles
    for c in centres:
        crop = sampler.cut(int(c))
        b = reader.bands(int(c))
        for idx, grid in ((crop.idx_hres, "hres"), (crop.idx_lres, "lres")):
            local = band_local_index(idx, *b[grid], grid)
            assert torch.equal(local + b[grid][0], idx)
        # the band is a strict subset of the globe away from the poles (that is the saving)
        lat_c = reader.centre_lat[c]
        if abs(lat_c) < 30:
            assert b["hres"][1] - b["hres"][0] < 0.7 * 6000


def test_too_narrow_band_raises(globe):
    sampler, _ = globe
    narrow = CropBandReader(
        {"hres": np.degrees(np.arcsin(fibonacci_sphere(6000)[:, 2].numpy()))},
        {"out_hres": "hres"},
        radius_km=500.0,
        halo_km=0.0,
        centre_spacing_km=CFG["centre_spacing_km"],
        margin_km=0.0,
    )
    c = narrow.num_centres // 2
    with pytest.raises(RuntimeError, match="outside the loaded band"):
        band_local_index(sampler.cut(c).idx_hres, *narrow.band(c, "hres"), "hres")


def test_unsorted_latitudes_are_refused():
    with pytest.raises(ValueError, match="north to south"):
        CropBandReader({"hres": np.array([0.0, 10.0, -5.0])}, {"out_hres": "hres"}, 100.0, 0.0, 300.0)


def test_band_half_width():
    r = CropBandReader({"hres": np.linspace(90, -90, 181)}, {"out_hres": "hres"}, 1000.0, 400.0, 300.0, 300.0)
    assert math.isclose(r.half_width_deg, math.degrees(1700.0 / R_KM))


def test_validation_caps_are_fixed_spread_and_cut_inside_their_band(globe):
    sampler, reader = globe
    val = CropBandReader(
        {"hres": reader.neg_lat["hres"] * -1, "lres": reader.neg_lat["lres"] * -1},
        reader.dataset_grids,
        radius_km=CFG["radius_km"],
        halo_km=CFG["halo_km"],
        centre_spacing_km=CFG["centre_spacing_km"],
        margin_km=CFG["loader_margin_km"],
        fixed_caps=8,
    )
    cs = [val.centre_for(i, None) for i in range(16)]
    assert cs[:8] == cs[8:]  # sample i -> cap i mod K, no randomness
    assert len(set(cs[:8])) == 8
    lat = val.centre_lat[cs[:8]]
    assert lat.max() > 30 and lat.min() < -30  # spread over both hemispheres
    for c in cs[:8]:
        crop = sampler.cut(int(c))
        b = val.bands(int(c))
        band_local_index(crop.idx_hres, *b["hres"], "hres")
        band_local_index(crop.idx_lres, *b["lres"], "lres")
