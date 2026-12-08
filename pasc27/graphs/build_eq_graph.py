"""Renumber the nodes of a graph so that the EQ regions of a model group of P ranks are contiguous index blocks.

Each node set (hidden, data) is partitioned separately into P EQ regions of equal node count
(eq_regions_partition.partition) and its nodes are renumbered region by region, in rank order. The contiguous, balanced
split that the model applies to the node indices then yields the EQ partition without code changes. Node attributes are
permuted, edges are remapped and sorted by destination again.

Besides the graph, the permutation of the data nodes (new index -> dataset index, int32) is written to
<GRAPH_OUT minus .pt>.data_perm.npy. Training reads it through ANEMOI_GRID_PERM to move each sample from the band
layout of the readers to the EQ layout (anemoi.training.distributed.eq_redistribute).

usage: build_eq_graph.py GRAPH_IN GRAPH_OUT P
"""

import sys
from pathlib import Path

import numpy as np
import torch
from eq_regions_partition import partition

src_path, out_path, P = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
g = torch.load(src_path, weights_only=False, map_location="cpu")
data_x = g["data"].x.clone()
new2old, old2new = {}, {}
for nt in g.node_types:
    x = g[nt].x.double()
    # the same longitude origin on every grid: wrap to [0, 2 pi)
    part, regs = partition(x[:, 0], torch.remainder(x[:, 1], 2 * torch.pi), P)
    perm = torch.argsort(part, stable=True)  # new index -> old index
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    new2old[nt], old2new[nt] = perm, inv
    sizes = torch.bincount(part, minlength=P)
    print(nt, "nodes", perm.numel(), "regions per band", regs, "sizes", int(sizes.min()), int(sizes.max()), flush=True)
    for k, v in list(g[nt].items()):
        if torch.is_tensor(v) and v.dim() >= 1 and v.size(0) == perm.numel():
            g[nt][k] = v[perm]
for et in g.edge_types:
    s, _, d = et
    ei = g[et].edge_index
    ei = torch.stack([old2new[s][ei[0].long()], old2new[d][ei[1].long()]]).to(ei.dtype)
    order = torch.argsort(ei[1], stable=True)
    ne = ei.size(1)
    for k, v in list(g[et].items()):
        if k == "edge_index":
            continue
        if torch.is_tensor(v) and v.dim() >= 1 and v.size(0) == ne:
            g[et][k] = v[order]
    g[et].edge_index = ei[:, order]
    print(et, "edges", ne, flush=True)
torch.save(g, out_path)
print("saved", out_path, flush=True)

perm = new2old["data"]
assert torch.equal(g["data"].x, data_x[perm]), "permutation does not reproduce the renumbered data nodes"
perm_path = out_path.with_suffix("").as_posix() + ".data_perm.npy"
np.save(perm_path, perm.numpy().astype(np.int32))
print("saved", perm_path, perm.numel(), flush=True)
