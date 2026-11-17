# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Synthetic Europe-like box for the crop-training tests.

Lattices (degrees, lat x lon), all over the same box:

* in_lres  : coarse grid, ``n_lat x n_lon`` (12 x 18) core points 1 deg apart plus a one-cell margin
* in_hres / out_hres : fine grid, 3x finer (36 x 54), same box
* hidden   : 18 x 27 lattice, 2 fine spacings apart (``HIDDEN_SPACING_DEG``)

Edges: data -> hidden = 4 nearest hidden nodes of each data point, hidden -> hidden = 8-neighbour lattice
(both directions), hidden -> data = 3 nearest hidden nodes of each data point. ``edge_length`` (1 column,
haversine, radians) and ``edge_dirs`` (2 columns, unit vector in the local (north, east) frame of the edge).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import HeteroData

NUM_CHANNELS = 16
N_LAT, N_LON = 12, 18  # coarse core grid
REFINE = 3  # fine / coarse
LAT0, LON0 = 40.0, -9.0  # south-west corner of the box (deg)
COARSE_DEG = 1.0
FINE_DEG = COARSE_DEG / REFINE
HIDDEN_SPACING_DEG = 2 * FINE_DEG  # 18 x 27 hidden nodes
KM_PER_DEG = 111.0
HIDDEN_SPACING_KM = HIDDEN_SPACING_DEG * KM_PER_DEG  # along a meridian
N_FINE = (N_LAT * REFINE, N_LON * REFINE)  # 36 x 54
N_HIDDEN = (N_FINE[0] // 2, N_FINE[1] // 2)  # 18 x 27
K_ENC, K_DEC = 4, 3


# ---------------------------------------------------------------------------------------------- geometry


def _lattice(lat0, lon0, step, n_lat, n_lon) -> np.ndarray:
    """(n_lat * n_lon, 2) array of (lat, lon) in radians, row-major (lat slow)."""
    lat, lon = np.meshgrid(lat0 + step * np.arange(n_lat), lon0 + step * np.arange(n_lon), indexing="ij")
    return np.radians(np.stack([lat.ravel(), lon.ravel()], axis=1))


def _xyz(rad: np.ndarray) -> np.ndarray:
    lat, lon = rad[:, 0], rad[:, 1]
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def _knn(src: np.ndarray, dst: np.ndarray, k: int) -> np.ndarray:
    """Edges src -> dst: for each dst point its k nearest src points. (2, n_dst * k) int64."""
    _, nn = cKDTree(_xyz(src)).query(_xyz(dst), k=k)
    return np.stack([nn.ravel(), np.repeat(np.arange(len(dst)), k)]).astype(np.int64)


def _knn_dst_nearest(src: np.ndarray, dst: np.ndarray, k: int) -> np.ndarray:
    """Edges src -> dst: for each SRC point its k nearest DST points. (2, n_src * k) int64."""
    _, nn = cKDTree(_xyz(dst)).query(_xyz(src), k=k)
    return np.stack([np.repeat(np.arange(len(src)), k), nn.ravel()]).astype(np.int64)


def _lattice_neighbours(n_lat: int, n_lon: int) -> np.ndarray:
    """8-neighbour edges on an n_lat x n_lon lattice, both directions, no self loops."""
    ids = np.arange(n_lat * n_lon).reshape(n_lat, n_lon)
    src, dst = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            r0, r1 = max(0, -dy), n_lat - max(0, dy)
            c0, c1 = max(0, -dx), n_lon - max(0, dx)
            a = ids[r0:r1, c0:c1]
            b = ids[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
            src.append(a.ravel())
            dst.append(b.ravel())
    return np.stack([np.concatenate(src), np.concatenate(dst)]).astype(np.int64)


def _set_edges(g: HeteroData, key: tuple, src: np.ndarray, dst: np.ndarray, edge_index: np.ndarray) -> None:
    """edge_index, edge_length (haversine, radians) and edge_dirs (unit (north, east) vector)."""
    s, d = src[edge_index[0]], dst[edge_index[1]]
    dlat, dlon = d[:, 0] - s[:, 0], d[:, 1] - s[:, 1]
    a = np.sin(dlat / 2) ** 2 + np.cos(s[:, 0]) * np.cos(d[:, 0]) * np.sin(dlon / 2) ** 2
    length = 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    north, east = dlat, dlon * np.cos(0.5 * (s[:, 0] + d[:, 0]))
    norm = np.maximum(np.hypot(north, east), 1e-12)
    g[key].edge_index = torch.from_numpy(edge_index)
    g[key].edge_length = torch.from_numpy(length[:, None]).float()
    g[key].edge_dirs = torch.from_numpy(np.stack([north / norm, east / norm], axis=1)).float()


def _ring2_mask(n_lat: int, n_lon: int) -> np.ndarray:
    """0 on the two outermost rows / columns of the lattice, 1 inside."""
    m = np.zeros((n_lat, n_lon))
    m[2:-2, 2:-2] = 1.0
    return m.ravel()


# ---------------------------------------------------------------------------------------------- graph


def make_box_graph(seed: int = 0) -> tuple[dict[str, HeteroData], dict[str, np.ndarray]]:
    """The model's ``graph_data`` ({dataset: HeteroData}) of the synthetic box and a dict of the lattices.

    ``graph_data["in_hres"] is graph_data["out_hres"]`` (same fine grid and edges). The returned dict holds
    the node coordinates in radians under "lres", "hres" and "hidden".
    """
    del seed  # the graph is deterministic; kept for a stable signature
    lres = _lattice(LAT0 - COARSE_DEG, LON0 - COARSE_DEG, COARSE_DEG, N_LAT + 2, N_LON + 2)  # one-cell margin
    hres = _lattice(LAT0, LON0, FINE_DEG, *N_FINE)
    hidden = _lattice(LAT0, LON0, HIDDEN_SPACING_DEG, *N_HIDDEN)

    def hetero(data: np.ndarray, shape: tuple[int, int]) -> HeteroData:
        g = HeteroData()
        g["data"].x = torch.from_numpy(data).float()
        g["hidden"].x = torch.from_numpy(hidden).float()
        area = np.cos(data[:, 0])
        g["data"].area_weight = torch.from_numpy(area / area.sum()).float()
        g["data"].area_weight_ring2 = torch.from_numpy(area * _ring2_mask(*shape)).float()
        _set_edges(g, ("hidden", "to", "hidden"), hidden, hidden, _lattice_neighbours(*N_HIDDEN))
        return g

    g_out = hetero(hres, N_FINE)
    _set_edges(g_out, ("data", "to", "hidden"), hres, hidden, _knn_dst_nearest(hres, hidden, K_ENC))
    _set_edges(g_out, ("hidden", "to", "data"), hidden, hres, _knn(hidden, hres, K_DEC))
    g_lres = hetero(lres, (N_LAT + 2, N_LON + 2))
    graphs = {"in_lres": g_lres, "in_hres": g_out, "out_hres": g_out}
    return graphs, {"lres": lres, "hres": hres, "hidden": hidden}


def make_interp(coords: dict[str, np.ndarray], k: int = 4) -> sp.csr_matrix:
    """Inverse-distance interpolation of the ``k`` nearest coarse points, rows (fine points) sum to 1."""
    lres, hres = coords["lres"], coords["hres"]
    dist, nn = cKDTree(_xyz(lres)).query(_xyz(hres), k=k)
    w = 1.0 / (dist + 1e-9)
    w = w / w.sum(axis=1, keepdims=True)
    return sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(hres)), k), nn.ravel())), shape=(len(hres), len(lres)))


# ---------------------------------------------------------------------------------------------- model


def model_config(interp_path: str, num_layers: int = 2) -> dict:
    layer_kernels = {
        "LayerNorm": {
            "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
            "normalized_shape": NUM_CHANNELS,
            "condition_shape": 8,
            "zero_init": False,
            "autocast": False,
        },
        "Linear": {"_target_": "torch.nn.Linear"},
        "Activation": {"_target_": "torch.nn.GELU"},
        "QueryNorm": {"_target_": "anemoi.models.layers.normalization.AutocastLayerNorm", "bias": False},
        "KeyNorm": {"_target_": "anemoi.models.layers.normalization.AutocastLayerNorm", "bias": False},
    }
    common = {
        "trainable_size": 0,
        "sub_graph_edge_attributes": ["edge_length", "edge_dirs"],
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "qk_norm": True,
        "cpu_offload": False,
        "gradient_checkpointing": False,
        "layer_kernels": layer_kernels,
        "graph_attention_backend": "pyg",  # no Triton on CPU
    }
    return {
        "graph": {"data": "data", "hidden": "hidden"},
        "training": {"multistep_input": 1, "multistep_output": 1},
        "model": {
            "num_channels": NUM_CHANNELS,
            "cpu_offload": False,
            "keep_batch_sharded": False,
            "layer_kernels": layer_kernels,
            "model": {
                "_target_": "anemoi.models.models.AnemoiD2ModelEncProcDec",
                "encoder_datasets": ["out_hres"],
                "decoder_datasets": ["out_hres"],
                "residual_prediction": {"out_hres": "in_lres"},
                "diffusion": {
                    "sigma_data": 1.0,
                    "noise_channels": 8,
                    "noise_cond_dim": 8,
                    "sigma_max": 1000.0,
                    "sigma_min": 0.02,
                    "rho": 7.0,
                    "noise_embedder": {
                        "_target_": "anemoi.models.layers.diffusion.SinusoidalEmbeddings",
                        "num_channels": 8,
                        "max_period": 1000,
                    },
                    "inference_defaults": {},
                },
            },
            "processor": {
                "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
                "num_layers": num_layers,
                **common,
            },
            "encoder": {
                "_target_": "anemoi.models.layers.mapper.GraphTransformerForwardMapper",
                "shard_strategy": "heads",
                **common,
            },
            "decoder": {
                "_target_": "anemoi.models.layers.mapper.GraphTransformerBackwardMapper",
                "shard_strategy": "heads",
                "initialise_data_extractor_zero": False,
                **common,
            },
            "residual": {
                "in_lres": {
                    "_target_": "anemoi.models.layers.residual.InterpolationConnection",
                    "interpolation_file_path": interp_path,
                    "step": -1,
                    "autocast": False,
                    "row_normalize": False,
                },
                "in_hres": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1},
                "out_hres": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1},
            },
            "trainable_parameters": {"data": 0, "hidden": 0, "data2hidden": 0, "hidden2data": 0, "hidden2hidden": 0},
            "attributes": {"edges": ["edge_length", "edge_dirs"], "nodes": []},
            "bounding": [],
        },
    }


def _indices(name_to_index: dict, forcing=()):
    from omegaconf import DictConfig

    from anemoi.models.data_indices.collection import IndexCollection

    return IndexCollection(DictConfig({"forcing": list(forcing), "diagnostic": [], "target": []}), name_to_index)


def make_tiny_model(graph_data: dict[str, HeteroData], interp_path: str, num_layers: int = 2, seed: int = 0):
    """A tiny AnemoiD2ModelEncProcDec (16 channels, 2 layers, 2 heads, pyg attention, EDM) in eval mode."""
    from anemoi.models.models.diffusiondownscaler_encoder_processor_decoder import AnemoiD2ModelEncProcDec

    data_indices = {
        "in_lres": _indices({"10u": 0, "2t": 1}),
        "in_hres": _indices({"z": 0}, forcing=["z"]),
        "out_hres": _indices({"10u": 0, "2t": 1}),
    }
    torch.manual_seed(seed)
    model = AnemoiD2ModelEncProcDec(
        model_config=model_config(interp_path, num_layers),
        data_indices=data_indices,
        statistics={k: None for k in data_indices},
        graph_data=graph_data,
    )
    return model.eval()


def make_inputs(model, batch: int = 2, seed: int = 1, return_raw: bool = False):
    """Full-box ``x, y_noised, sigma`` dicts, tensors (batch, time=1, ensemble=1, grid, vars).

    ``x["in_lres"]`` is the coarse field already upsampled to the fine grid by the model's own residual
    (what the training task passes to ``forward``), so it has the fine grid's number of points. With
    ``return_raw`` the raw coarse field (batch, 1, 1, n_lres, 2) is returned as a 4th element.
    """
    gen = torch.Generator().manual_seed(seed)
    graphs = model._graph_data
    n_lres = graphs["in_lres"]["data"].num_nodes
    n_hres = graphs["out_hres"]["data"].num_nodes
    x_lres_raw = torch.randn(batch, 1, 1, n_lres, 2, generator=gen)
    with torch.no_grad():
        x_lres = model.residual["in_lres"](x_lres_raw)[:, :, None]
    x = {"in_lres": x_lres, "in_hres": torch.randn(batch, 1, 1, n_hres, 1, generator=gen)}
    y_noised = {"out_hres": torch.randn(batch, 1, 1, n_hres, 2, generator=gen)}
    sigma = {"out_hres": torch.exp(torch.randn(batch, 1, 1, 1, 1, generator=gen))}
    if return_raw:
        return x, y_noised, sigma, x_lres_raw
    return x, y_noised, sigma


def crop_inputs(crop, x, y_noised, sigma):
    """The inputs of ``forward(..., crop=crop)``: every grid tensor indexed by ``crop.idx_hres``."""
    idx = crop.idx_hres
    return (
        {k: v[..., idx, :] for k, v in x.items()},
        {k: v[..., idx, :] for k, v in y_noised.items()},
        sigma,
    )
