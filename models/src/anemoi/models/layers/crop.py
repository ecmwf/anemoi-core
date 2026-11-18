# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Crop training for the diffusion downscaler: a random spherical cap cut from the static graph per step.

The denoiser is local (encoder cut-off edges, a few processor hops on the hidden mesh, decoder kNN edges),
so a training step on a cap grown by a halo is exact inside the cap. Per micro-batch:

* the centre is drawn from a finite, quasi-uniform centre set (a Fibonacci lattice on the sphere, restricted to
  the data domain, optionally dilated by ``centre_margin_km``); on a global grid every lattice point is a centre;
* the crop is the spherical cap of radius ``radius_km + halo_km`` around the centre; the loss is taken on the
  inner cap of radius ``radius_km`` only (zero weight in the halo);
* the sub-graph is cut on the device that holds the graph: output points in the cap, hidden nodes in the cap
  plus every decoder source of those points, data points plus every encoder source of the kept hidden nodes,
  low-resolution columns the kept interpolation rows read. Edges keep their sorted-by-destination order, so the
  attention sums run in the full graph's order;
* the node and edge sets are padded to FIXED capacities measured at start-up, so every step has the same tensor
  shapes and torch.compile compiles once. A crop larger than the capacities (rare, see ``capacity_margin``)
  falls back to padding to a multiple of ``pad_multiple`` for that step (single GPU) or raises (DDP).

Padding nodes repeat the last kept node of their set and receive dummy edges; they feed nothing, so no real
node's value changes.

Loss weights (unbiased for any centre set)
------------------------------------------
With centres c drawn with probability q_c and p_i = sum_c q_c [d(i, c) <= radius] the probability that data
point i lies in the inner cap,

    w_i(c) = a_i [d(i, c) <= radius] / (p_i * sum_j a_j)

has expectation a_i / sum_j a_j over the draw: the full-grid weighting, exactly (p_i is computed exactly for the
finite centre set). On the globe p_i is the same for every point and the weights are the area weights up to a
constant; on a regional grid p_i falls at the edges and corners and their points get larger weights.

Nothing here is a parameter or a buffer: the checkpoint is unchanged and inference runs the full graph.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from dataclasses import replace
from typing import Any

import einops
import numpy as np
import torch
from torch import Tensor
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.distributed.khop_edges import shard_edges_1hop
from anemoi.models.triton.utils import sort_edge_index_by_dst

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0
EDGE_SETS = ("encoder", "processor", "decoder")
_DST = {"enc": "hidden", "proc": "hidden", "dec": "hres"}  # destination node set of each edge set


@dataclass
class CropConfig:
    """Configuration of crop training (``training.crop``); disabled by default."""

    enabled: bool = False
    radius_km: float = 1800.0  # inner cap (loss) radius
    halo_km: float = 800.0  # cap grown by this (zero loss weight)
    centre_spacing_km: float = 25.0  # spacing of the Fibonacci centre lattice
    centre_margin_km: float = 0.0  # regional grids: centres up to this distance outside the data domain
    capacity_probes: int = 256  # crops measured at start-up to set the fixed capacities
    capacity_margin: float = 0.02  # capacities = max over the probes x (1 + margin)
    pad_multiple: int = 8
    # loader-side read (global grids): the dataloader draws the centre and reads only its latitude band
    loader_read: bool = False
    loader_margin_km: float = 300.0  # band half-width over radius + halo, for the cut's node closure
    loader_grids: dict = field(default_factory=lambda: {"in_lres": "lres", "in_hres": "hres", "out_hres": "hres"})
    # loader_read only: validation on K fixed caps (sample i -> cap i mod K) instead of the full grid; 0 = full grid
    validation_caps: int = 0
    # validation_caps only: inner radius of the validation caps (None = radius_km)
    validation_radius_km: float | None = None

    def __post_init__(self) -> None:
        if self.validation_radius_km is not None:
            if self.validation_caps <= 0:
                raise ValueError("crop: validation_radius_km needs validation_caps > 0")
            if self.validation_radius_km <= 0:
                raise ValueError(f"crop: validation_radius_km must be > 0, got {self.validation_radius_km}")
        if self.validation_caps < 0 or (self.validation_caps > 0 and not self.loader_read):
            raise ValueError("crop: validation_caps needs loader_read and must be >= 0")
        if self.loader_margin_km < 0:
            raise ValueError(f"crop: loader_margin_km must be >= 0, got {self.loader_margin_km}")
        if self.radius_km <= 0 or self.halo_km < 0:
            raise ValueError(f"crop: radius_km > 0 and halo_km >= 0, got {self.radius_km}, {self.halo_km}")
        if self.pad_multiple < 1:
            raise ValueError("crop: pad_multiple must be >= 1")

    def for_validation(self) -> CropConfig:
        """This config with radius_km = validation_radius_km (itself when unset)."""
        if self.validation_radius_km is None:
            return self
        return replace(self, radius_km=float(self.validation_radius_km), validation_radius_km=None, validation_caps=0)

    @classmethod
    def from_any(cls, cfg: Any) -> CropConfig:
        """Build from None, a mapping, an OmegaConf node or a pydantic model; unknown keys raise."""
        if cfg is None:
            return cls()
        if isinstance(cfg, CropConfig):
            return cfg
        if hasattr(cfg, "model_dump"):
            cfg = cfg.model_dump()
        elif not isinstance(cfg, Mapping):
            from omegaconf import OmegaConf

            cfg = OmegaConf.to_container(cfg, resolve=True)
        names = {f.name for f in fields(cls)}
        unknown = set(dict(cfg)) - names
        if unknown:
            raise ValueError(f"crop: unknown keys {sorted(unknown)}; allowed {sorted(names)}")
        return cls(**dict(cfg))


@dataclass
class Crop:
    """One cap crop. All index tensors hold sorted global node ids.

    ``idx_hres`` serves the in_hres and out_hres tensors (they share the output grid) and the data nodes of the
    encoder and decoder graphs; ``idx_lres`` the in_lres tensor. Edge indices are local: row 0 indexes the
    source node set's kept ids, row 1 the destination's. Every index tensor ends with ``counts["pad_<set>"]``
    repeats of its last entry (padding nodes): the ids are sorted but not unique.
    """

    idx_lres: Tensor
    idx_hres: Tensor
    idx_hidden: Tensor
    inner_mask: Tensor  # bool over idx_hres: True inside the inner cap
    enc_edge_index: Tensor
    enc_edge_attr: Tensor
    proc_edge_index: Tensor
    proc_edge_attr: Tensor
    dec_edge_index: Tensor
    dec_edge_attr: Tensor
    interp: Tensor  # sparse COO, (len(idx_hres), len(idx_lres))
    loss_weight: Tensor  # float over idx_hres, 0 in the halo; unbiased for the full-grid weights over draws
    window: dict = field(default_factory=dict)  # centre and inner radius
    counts: dict = field(default_factory=dict)

    @property
    def num_lres(self) -> int:
        return int(self.idx_lres.numel())

    @property
    def num_hres(self) -> int:
        return int(self.idx_hres.numel())

    @property
    def num_hidden(self) -> int:
        return int(self.idx_hidden.numel())

    def graph_provider(self, which: str) -> CroppedGraphProvider:
        """A provider with the ``get_edges`` interface of StaticGraphProvider for one of the three edge sets."""
        if which == "encoder":
            return CroppedGraphProvider(self.enc_edge_attr, self.enc_edge_index, self.num_hres, self.num_hidden)
        if which == "processor":
            return CroppedGraphProvider(self.proc_edge_attr, self.proc_edge_index, self.num_hidden, self.num_hidden)
        if which == "decoder":
            return CroppedGraphProvider(self.dec_edge_attr, self.dec_edge_index, self.num_hidden, self.num_hres)
        raise ValueError(f"unknown edge set {which!r}, expected one of {EDGE_SETS}")


class CroppedGraphProvider:
    """``get_edges`` of StaticGraphProvider on a crop's edges, for trainable_size 0.

    Expands over the batch exactly as StaticGraphProvider: the attributes are repeated with
    ``einops.repeat("e f -> (repeat e) f")`` (what TrainableTensor does when it holds no parameter)
    and the index is offset by ``i * [[src_size], [dst_size]]`` per copy, then passed through
    ``shard_edges_1hop`` (a no-op for a missing comm group, one chunk for a group of size 1).
    """

    def __init__(self, edge_attr: Tensor, edge_index: Tensor, src_size: int, dst_size: int) -> None:
        self.edge_attr = edge_attr
        self.edge_index_base = edge_index
        self.src_size = int(src_size)
        self.dst_size = int(dst_size)

    @property
    def edge_dim(self) -> int:
        return int(self.edge_attr.shape[1])

    def get_edges(
        self,
        batch_size: int,
        src_coords: Tensor | None = None,
        dst_coords: Tensor | None = None,
        model_comm_group: ProcessGroup | None = None,
        shard_edges: bool = True,
        act_checkpoint: bool = True,
    ):
        del src_coords, dst_coords, act_checkpoint
        edge_attr = einops.repeat(self.edge_attr, "e f -> (repeat e) f", repeat=batch_size)
        inc = torch.tensor([[self.src_size], [self.dst_size]], dtype=torch.long, device=self.edge_index_base.device)
        edge_index = torch.cat([self.edge_index_base + i * inc for i in range(batch_size)], dim=1)
        if shard_edges:
            return shard_edges_1hop(
                edge_attr, edge_index, self.src_size * batch_size, self.dst_size * batch_size, model_comm_group
            )
        return edge_attr, edge_index, None


# ------------------------------------------------------------------------------------------------ graph helpers


def _graph_of(graph_data: Any, dataset: str) -> HeteroData:
    if isinstance(graph_data, HeteroData):
        return graph_data
    return graph_data[dataset]


def _sorted_edges(graph: HeteroData, key: tuple, dst_size: int, edge_attributes: list[str]) -> tuple[Tensor, Tensor]:
    """Edges in the order StaticGraphProvider holds them (stable sort by destination) with its attribute concat."""
    edge_index, perm = sort_edge_index_by_dst(graph[key].edge_index, max_value=dst_size)
    edge_attr = torch.cat([graph[key][attr][perm] for attr in edge_attributes], dim=1)
    return edge_index, edge_attr


def _interp_coo(interp_matrix: Any) -> tuple[Tensor, Tensor, Tensor, tuple[int, int]]:
    """(rows, cols, values, shape) of the interpolation matrix (rows: output-grid points, cols: input-grid points)."""
    if isinstance(interp_matrix, Tensor):
        m = interp_matrix.detach().cpu()
        if m.layout != torch.sparse_coo:
            m = m.to_sparse_coo()
        m = m.coalesce()
        idx = m.indices()
        return idx[0], idx[1], m.values(), tuple(m.shape)
    import scipy.sparse as sp

    m = sp.coo_matrix(interp_matrix)
    # same entry order as torch's coalesce (row-major): sort by (row, col)
    order = np.lexsort((m.col, m.row))
    rows = torch.as_tensor(m.row[order], dtype=torch.long)
    cols = torch.as_tensor(m.col[order], dtype=torch.long)
    vals = torch.as_tensor(m.data[order], dtype=torch.float32)
    return rows, cols, vals, tuple(m.shape)


# ------------------------------------------------------------------------------------------------ geometry


def latlon_rad_to_xyz(x: Tensor) -> Tensor:
    """(n, 2) lat, lon in radians (anemoi graph convention) -> (n, 3) unit vectors, float64."""
    lat, lon = x[:, 0].double(), x[:, 1].double()
    return torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)], dim=1)


def fibonacci_sphere(n: int) -> Tensor:
    """n quasi-uniform, equal-area points on the unit sphere, (n, 3) float64."""
    i = torch.arange(n, dtype=torch.float64) + 0.5
    z = 1.0 - 2.0 * i / n
    r = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    return torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=1)


def _count_within(points: Tensor, centres: Tensor, weights: Tensor, cos_r: Tensor, chunk: int = 256) -> Tensor:
    """p_i = sum_c weights_c [cos(points_i, centres_c) >= cos_r_c] (chunked over the points)."""
    out = torch.empty(points.shape[0], dtype=torch.float64, device=points.device)
    c_t = centres.T.contiguous()
    w = weights.to(points.device, torch.float64)
    for s in range(0, points.shape[0], chunk):
        inside = (points[s : s + chunk] @ c_t) >= cos_r
        out[s : s + chunk] = inside.to(torch.float64) @ w
    return out


def build_centre_set(data_xyz: Tensor, spacing_km: float, margin_km: float, is_global: bool) -> Tensor:
    """Fibonacci lattice points (spacing ``spacing_km``) within ``margin_km`` of a data point; all on a global grid.

    With ``margin_km`` 0 a lattice point is kept when a data point lies within half a lattice spacing (the
    lattice point is inside the domain). Built on the CPU with a k-d tree (chord distances), returned on the CPU.
    """
    from scipy.spatial import cKDTree

    n = int(round(4.0 * math.pi * EARTH_RADIUS_KM**2 / (spacing_km**2)))
    lattice = fibonacci_sphere(n)
    if is_global:
        return lattice
    tol_km = margin_km if margin_km > 0 else 0.5 * spacing_km
    chord = 2.0 * math.sin(0.5 * tol_km / EARTH_RADIUS_KM)
    dist, _ = cKDTree(data_xyz.detach().cpu().numpy()).query(lattice.numpy(), k=1, distance_upper_bound=chord)
    return lattice[torch.from_numpy(np.isfinite(dist))]


# ------------------------------------------------------------------------------------------------ sampler


class CropSampler:
    """Holds the full graph on one device and cuts a random cap crop from it per call.

    Parameters
    ----------
    graph_data : HeteroData or dict of HeteroData
        The model's graph (per dataset when a dict; ``dataset`` selects it).
    interp_matrix : Tensor or scipy sparse matrix
        Interpolation from the input grid to the output grid (rows: output points).
    cfg : CropConfig or mapping
    node_weights : Tensor
        Full-grid loss weights of the output points (the ``node_weights`` scaler of the training loss).
    edges : dict, optional
        ``{"encoder" | "processor" | "decoder": (edge_index, edge_attr)}`` sorted by destination, as the
        model's graph providers hold them. Built from ``graph_data`` when absent.
    is_global : bool, optional
        Whether the output grid covers the sphere; detected from the data nodes when absent.
    device : torch.device or str
        Device on which the graph is held and the crops are cut.
    """

    def __init__(
        self,
        graph_data: Any,
        interp_matrix: Any,
        cfg: CropConfig | Mapping | None,
        data_name: str = "data",
        hidden_name: str = "hidden",
        *,
        node_weights: Tensor,
        dataset: str = "out_hres",
        edges: dict[str, tuple[Tensor, Tensor]] | None = None,
        edge_attributes: list[str] | None = None,
        is_global: bool | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = CropConfig.from_any(cfg)
        self.device = torch.device(device)
        graph = _graph_of(graph_data, dataset)
        self.n_data = int(graph[data_name].num_nodes)
        self.n_hidden = int(graph[hidden_name].num_nodes)
        if edges is None:
            attrs = list(edge_attributes or ["edge_length", "edge_dirs"])
            edges = {
                "encoder": _sorted_edges(graph, (data_name, "to", hidden_name), self.n_hidden, attrs),
                "processor": _sorted_edges(graph, (hidden_name, "to", hidden_name), self.n_hidden, attrs),
                "decoder": _sorted_edges(graph, (hidden_name, "to", data_name), self.n_data, attrs),
            }
        dev = self.device
        self.enc_ei, self.enc_ea = (t.detach().to(dev) for t in edges["encoder"])
        self.proc_ei, self.proc_ea = (t.detach().to(dev) for t in edges["processor"])
        self.dec_ei, self.dec_ea = (t.detach().to(dev) for t in edges["decoder"])

        rows, cols, vals, (n_rows, n_lres) = _interp_coo(interp_matrix)
        if n_rows != self.n_data:
            raise ValueError(f"crop: interpolation has {n_rows} rows, the graph {self.n_data} data nodes")
        self.n_lres = n_lres
        self.i_rows, self.i_cols, self.i_vals = rows.to(dev), cols.to(dev), vals.to(dev)

        a = node_weights.detach().reshape(-1).double()
        if a.numel() != self.n_data:
            raise ValueError(f"crop: {a.numel()} node weights for {self.n_data} data nodes")

        self.xyz_data = latlon_rad_to_xyz(graph[data_name].x.detach().cpu()).to(dev)
        self.xyz_hidden = latlon_rad_to_xyz(graph[hidden_name].x.detach().cpu()).to(dev)

        if is_global is None:  # a grid covering the sphere has data within ~1 spacing of both poles
            z = self.xyz_data[:, 2]
            is_global = bool(z.max() > 0.999 and z.min() < -0.999)
        self.is_global = is_global
        self.centres = build_centre_set(
            self.xyz_data, self.cfg.centre_spacing_km, self.cfg.centre_margin_km, is_global
        ).to(dev)
        if self.centres.shape[0] == 0:
            raise ValueError("crop: empty centre set (centre_spacing_km too large for the grid?)")
        self.r_in = torch.full((self.centres.shape[0],), float(self.cfg.radius_km), dtype=torch.float64, device=dev)
        self.cos_in = torch.cos(self.r_in / EARTH_RADIUS_KM)
        self.cos_out = torch.cos(torch.clamp((self.r_in + self.cfg.halo_km) / EARTH_RADIUS_KM, max=math.pi))
        q = torch.full((self.centres.shape[0],), 1.0 / self.centres.shape[0], dtype=torch.float64, device=dev)
        # exact inclusion probability of each data point in the inner cap, for this finite centre set
        if is_global:  # every point equally covered: cap area / sphere area
            p = (1.0 - math.cos(self.cfg.radius_km / EARTH_RADIUS_KM)) / 2.0
            self.p_incl = torch.full((self.n_data,), p, dtype=torch.float64, device=dev)
        else:
            self.p_incl = _count_within(self.xyz_data, self.centres, q, self.cos_in)
        if bool((self.p_incl <= 0).any()):
            n0 = int((self.p_incl <= 0).sum())
            LOGGER.warning("crop: %d data points are in no inner cap (zero loss weight)", n0)
        a = a.to(dev)
        self.weight_full = torch.where(self.p_incl > 0, a / (self.p_incl * a.sum()), torch.zeros_like(a)).float()

        self.stats = {"fallback": 0, "draws": 0}
        self.capacities = self._measure_capacities()

    # -------------------------------------------------------------------------------------------- cut

    def _masks(self, c: int) -> dict[str, Tensor]:
        """Node masks of the crop at centre index ``c`` (float64 geometry, as ``p_incl``: the same boundary)."""
        cos_in, cos_out = self.cos_in[c], self.cos_out[c]
        c = self.centres[c]
        cos_d = self.xyz_data @ c
        out_mask = cos_d >= cos_out
        inner = cos_d >= cos_in
        hidden_mask = (self.xyz_hidden @ c) >= cos_out
        hidden_mask[self.dec_ei[0, out_mask[self.dec_ei[1]]]] = True
        hres_mask = out_mask.clone()
        hres_mask[self.enc_ei[0, hidden_mask[self.enc_ei[1]]]] = True
        lres_mask = torch.zeros(self.n_lres, dtype=torch.bool, device=c.device)
        row_kept = hres_mask[self.i_rows]
        lres_mask[self.i_cols[row_kept]] = True
        return {
            "out": out_mask,
            "inner": inner,
            "hidden": hidden_mask,
            "hres": hres_mask,
            "lres": lres_mask,
            "row_kept": row_kept,
        }

    @staticmethod
    def _lut(mask: Tensor) -> Tensor:
        """Global id -> local id among the kept (sorted) ids; -1 elsewhere."""
        return torch.where(mask, torch.cumsum(mask, 0) - 1, torch.full_like(mask, -1, dtype=torch.long))

    def _raw_counts(self, c: int) -> dict[str, int]:
        m = self._masks(c)
        enc = m["hres"][self.enc_ei[0]] & m["hidden"][self.enc_ei[1]]
        proc = m["hidden"][self.proc_ei[0]] & m["hidden"][self.proc_ei[1]]
        dec = m["hidden"][self.dec_ei[0]] & m["hres"][self.dec_ei[1]]
        sums = torch.stack(
            [m["lres"].sum(), m["hres"].sum(), m["hidden"].sum(), enc.sum(), proc.sum(), dec.sum(), m["row_kept"].sum()]
        ).tolist()
        return dict(zip(("lres", "hres", "hidden", "enc", "proc", "dec", "interp"), map(int, sums)))

    def _measure_capacities(self) -> dict[str, int]:
        """Fixed capacities: max over probe crops of each node set, and of each edge set PLUS the dummy edges its
        padding nodes need (n_e + cap_dst - n_dst), x (1 + margin).

        Probes: ``capacity_probes`` centres evenly strided over the lattice (it is ordered in latitude, so the
        stride spans the domain) plus the first 64 centres returned by ``topk`` on the per-centre radii (all
        equal: kept so that the capacities, hence the tensor shapes, are those of the published run).
        """
        n_c = self.centres.shape[0]
        stride = max(1, n_c // max(1, self.cfg.capacity_probes))
        idx = set(range(0, n_c, stride))
        idx |= set(torch.topk(self.r_in, min(64, n_c)).indices.tolist())
        rows = [self._raw_counts(int(i)) for i in sorted(idx)]
        m = self.cfg.pad_multiple
        up = lambda v: int(math.ceil(v * (1.0 + self.cfg.capacity_margin) / m) * m)
        caps = {k: up(max(r[k] for r in rows)) + m for k in ("lres", "hres", "hidden", "interp")}  # >= 1 pad node
        for k, dst in _DST.items():
            caps[k] = up(max(r[k] + caps[dst] - r[dst] for r in rows))
        LOGGER.info("crop: fixed capacities %s (max over %d probes)", caps, len(rows))
        return caps

    def dependency_check(self, c: int, num_processor_layers: int, extra_layers: int = 0) -> dict[str, Any]:
        """Whether the crop at centre ``c`` is exact on its inner cap for a network of this depth.

        Walks the dependency cone of the inner points backwards: the decoder sources of the inner points, then
        one hop of processor in-edges per processor layer, then the encoder sources of every hidden node in the
        cone, then the interpolation columns of every output-grid point the cone reads. The crop is exact when
        every node of the cone keeps ALL its in-edges (an attention sum over a node with a cut in-edge differs
        from the full graph's). This is a statement about the graph only, independent of the weights: a proof of
        exactness for the edge-local model, not a numerical spot check.

        Returns ``ok``; ``failed``, the first stage that cut the cone ("decoder", "processor layer k", "encoder",
        "interpolation") or None; ``max_layers``, the deepest processor this crop would still be exact for
        (searched up to ``num_processor_layers + extra_layers``; -1 when even the decoder is cut); ``reach_km``,
        the largest great-circle distance from the centre of any node the cone reads, minus the inner radius.
        """
        m = self._masks(c)
        centre = self.centres[c]
        inner, hidden, hres, lres = m["inner"], m["hidden"], m["hres"], m["lres"]
        limit = num_processor_layers + max(0, int(extra_layers))
        out: dict[str, Any] = {"ok": False, "failed": None, "max_layers": -1, "reach_km": float("nan")}

        def enc_interp_cut(need_hidden: Tensor) -> tuple[str | None, Tensor]:
            into = need_hidden[self.enc_ei[1]]
            if bool((into & ~hres[self.enc_ei[0]]).any()):
                return "encoder", inner
            need_hres = inner.clone()
            need_hres[self.enc_ei[0, into]] = True
            if bool((need_hres[self.i_rows] & ~lres[self.i_cols]).any()):
                return "interpolation", need_hres
            return None, need_hres

        def reach(need_hidden: Tensor, need_hres: Tensor) -> float:
            r = 0.0
            for xyz, need in ((self.xyz_hidden, need_hidden), (self.xyz_data, need_hres)):
                if bool(need.any()):
                    r = max(r, math.acos(float((xyz[need] @ centre).min().clamp(-1.0, 1.0))) * EARTH_RADIUS_KM)
            return r - float(self.r_in[c])

        into_inner = inner[self.dec_ei[1]]
        if bool((into_inner & ~hidden[self.dec_ei[0]]).any()):
            out["failed"] = "decoder"
            return out
        need_hidden = torch.zeros_like(hidden)
        need_hidden[self.dec_ei[0, into_inner]] = True
        for depth in range(limit + 1):
            stage, need_hres = enc_interp_cut(need_hidden)
            if stage is not None:  # the cone only grows with depth: deeper is cut too
                if depth <= num_processor_layers:
                    out["failed"] = stage
                break
            out["max_layers"] = depth
            if depth == num_processor_layers:
                out["reach_km"] = reach(need_hidden, need_hres)
            if depth == limit:
                break
            into = need_hidden[self.proc_ei[1]]  # one more processor layer reads the in-neighbours of the cone
            if bool((into & ~hidden[self.proc_ei[0]]).any()):
                if depth < num_processor_layers:
                    out["failed"] = f"processor layer {num_processor_layers - depth}"
                break
            need_hidden[self.proc_ei[0, into]] = True
        out["ok"] = out["max_layers"] >= num_processor_layers
        return out

    def check_exactness(
        self,
        num_processor_layers: int,
        centres: list[int] | None = None,
        extra_layers: int = 32,
    ) -> dict[str, Any]:
        """``dependency_check`` on ``centres`` (default: ``capacity_probes`` centres strided over the lattice).

        Raises if any of them is not exact. Returns the number of crops checked, the worst ``reach_km`` and
        ``spare_layers``: how many processor layers could be added before the first checked crop stops being
        exact (searched up to ``extra_layers``), the margin of the halo in units the network understands.
        """
        if centres is None:
            n_c = self.centres.shape[0]
            stride = max(1, n_c // max(1, self.cfg.capacity_probes))
            centres = list(range(0, n_c, stride))
        worst_reach, spare = 0.0, extra_layers
        for c in centres:
            r = self.dependency_check(int(c), num_processor_layers, extra_layers=extra_layers)
            if not r["ok"]:
                raise ValueError(
                    f"crop: the crop at centre {c} is NOT exact for a {num_processor_layers}-layer processor "
                    f"(dependency cone cut at the {r['failed']} stage): halo_km {self.cfg.halo_km} is smaller than "
                    "the network's receptive field; raise training.crop.halo_km"
                )
            worst_reach = max(worst_reach, r["reach_km"])
            spare = min(spare, r["max_layers"] - num_processor_layers)
        summary = {"centres": len(centres), "reach_km": worst_reach, "spare_layers": spare}
        LOGGER.info(
            "crop: exact on all %d checked crops for %d processor layers (halo %.0f km); the cone reaches %.0f km "
            "beyond the inner radius; %d more layers would still be exact",
            summary["centres"],
            num_processor_layers,
            self.cfg.halo_km,
            worst_reach,
            spare,
        )
        return summary

    def draw_centre(self, generator: torch.Generator) -> int:
        return int(torch.randint(self.centres.shape[0], (1,), generator=generator).item())

    def sample(self, generator: torch.Generator) -> Crop:
        """One random crop (cut on ``self.device``)."""
        return self.cut(self.draw_centre(generator))

    def cut(self, c: int) -> Crop:
        """The crop at centre index ``c``."""
        m = self._masks(c)
        dev = self.device
        idx_hres = m["hres"].nonzero().reshape(-1)
        idx_hidden = m["hidden"].nonzero().reshape(-1)
        idx_lres = m["lres"].nonzero().reshape(-1)
        lut_hres, lut_hidden, lut_lres = self._lut(m["hres"]), self._lut(m["hidden"]), self._lut(m["lres"])

        def cut_edges(ei, ea, keep_src, keep_dst, lut_src, lut_dst):
            keep = keep_src[ei[0]] & keep_dst[ei[1]]
            sel = keep.nonzero().reshape(-1)
            sub = ei[:, sel]
            local = torch.stack([lut_src[sub[0]], lut_dst[sub[1]]])
            return local, ea[sel]

        enc_i, enc_a = cut_edges(self.enc_ei, self.enc_ea, m["hres"], m["hidden"], lut_hres, lut_hidden)
        proc_i, proc_a = cut_edges(self.proc_ei, self.proc_ea, m["hidden"], m["hidden"], lut_hidden, lut_hidden)
        dec_i, dec_a = cut_edges(self.dec_ei, self.dec_ea, m["hidden"], m["hres"], lut_hidden, lut_hres)
        rk = m["row_kept"]
        i_rows, i_cols, i_vals = lut_hres[self.i_rows[rk]], lut_lres[self.i_cols[rk]], self.i_vals[rk]
        inner_mask = m["inner"][idx_hres]
        loss_weight = torch.where(inner_mask, self.weight_full[idx_hres], torch.zeros((), device=dev))

        n_l, n_d, n_h = idx_lres.numel(), idx_hres.numel(), idx_hidden.numel()
        n_e = {"enc": enc_i.shape[1], "proc": proc_i.shape[1], "dec": dec_i.shape[1]}
        caps = self.capacities
        fits = n_l < caps["lres"] and n_d < caps["hres"] and n_h < caps["hidden"]
        fits = fits and all(n_e[k] + (caps[_DST[k]] - (n_d if _DST[k] == "hres" else n_h)) <= caps[k] for k in n_e)
        self.stats["draws"] += 1
        if fits:
            tgt = {k: caps[k] for k in ("lres", "hres", "hidden", "enc", "proc", "dec")}
        else:
            self.stats["fallback"] += 1
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and (torch.distributed.get_world_size() > 1)
            ):
                raise RuntimeError(
                    f"crop: crop exceeds the fixed capacities {caps} (nodes {n_l}/{n_d}/{n_h}, edges "
                    f"{n_e}) under DDP; raise training.crop.capacity_margin"
                )
            mm = self.cfg.pad_multiple
            up = lambda n: int(math.ceil((n + 1) / mm) * mm)
            tgt = {"lres": up(n_l), "hres": up(n_d), "hidden": up(n_h)}
            for k in n_e:  # room for one dummy edge per padding node of the destination set
                tgt[k] = up(n_e[k] + tgt[_DST[k]] - (n_d if _DST[k] == "hres" else n_h))

        p_l, p_d, p_h = tgt["lres"] - n_l, tgt["hres"] - n_d, tgt["hidden"] - n_h
        enc_i, enc_a = self._pad_edges(enc_i, enc_a, n_h, p_h, tgt["enc"])
        proc_i, proc_a = self._pad_edges(proc_i, proc_a, n_h, p_h, tgt["proc"])
        dec_i, dec_a = self._pad_edges(dec_i, dec_a, n_d, p_d, tgt["dec"])

        # padding output points copy the interpolation row of the last kept point
        sel = i_rows == n_d - 1
        k = int(sel.sum())
        if p_d:
            i_rows = torch.cat([i_rows, (n_d + torch.arange(p_d, device=dev)).repeat_interleave(k)])
            i_cols = torch.cat([i_cols, i_cols[sel].repeat(p_d)])
            i_vals = torch.cat([i_vals, i_vals[sel].repeat(p_d)])
        interp = torch.sparse_coo_tensor(
            torch.stack([i_rows, i_cols]), i_vals, (n_d + p_d, n_l + p_l), is_coalesced=True
        )

        def ext(idx, pad):
            return torch.cat([idx, idx[-1:].expand(pad)]) if pad else idx

        return Crop(
            idx_lres=ext(idx_lres, p_l),
            idx_hres=ext(idx_hres, p_d),
            idx_hidden=ext(idx_hidden, p_h),
            inner_mask=torch.cat([inner_mask, torch.zeros(p_d, dtype=torch.bool, device=dev)]),
            enc_edge_index=enc_i,
            enc_edge_attr=enc_a,
            proc_edge_index=proc_i,
            proc_edge_attr=proc_a,
            dec_edge_index=dec_i,
            dec_edge_attr=dec_a,
            interp=interp,
            loss_weight=torch.cat([loss_weight, torch.zeros(p_d, device=dev)]).float(),
            window={"centre": c, "radius_km": float(self.r_in[c])},
            counts={
                "lres": n_l,
                "hres": n_d,
                "hidden": n_h,
                "inner": int(inner_mask.sum()),
                "pad_lres": p_l,
                "pad_hres": p_d,
                "pad_hidden": p_h,
                "enc_edges": int(enc_i.shape[1]),
                "proc_edges": int(proc_i.shape[1]),
                "dec_edges": int(dec_i.shape[1]),
                "fixed_shape": bool(fits),
            },
        )

    @staticmethod
    def _pad_edges(ei: Tensor, ea: Tensor, num: int, pad_nodes: int, target: int) -> tuple[Tensor, Tensor]:
        """Dummy edges up to ``target``, spread round-robin over the ``pad_nodes`` padding nodes ``num ..``.

        Dummy edge j copies the source and the attributes of real edge (j * stride) mod E, so the dummy
        sources are spread over the real source nodes (one shared source made the backward pass slow: every
        gradient addition then hits one node). Destinations are non-decreasing, so the set stays sorted by
        destination; every padding node receives at least one edge (no empty attention). Padding nodes feed
        nothing, so no real node's value changes.
        """
        d = target - ei.shape[1]
        if d < pad_nodes:
            raise RuntimeError(f"crop: {d} dummy edges for {pad_nodes} padding nodes")
        if d:
            if not pad_nodes:
                raise RuntimeError("crop: dummy edges need a padding node")
            j = torch.arange(d, device=ei.device)
            dst = num + (j * pad_nodes) // d
            n_real = ei.shape[1]
            stride = max(1, n_real // d) if d < n_real else 1
            pick = (j * stride) % n_real
            src = ei[0, pick]
            ei = torch.cat([ei, torch.stack([src, dst])], dim=1)
            ea = torch.cat([ea, ea[pick]])
        return ei.contiguous(), ea.contiguous()
