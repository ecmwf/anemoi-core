"""EQ-regions partition of the nodes of a grid (Leopardi's recursive zonal equal-area partition of the sphere, as in
ectrans eq_regions_mod): polar caps and collars, each cut by longitude into its regions.

partition(lat, lon, P): collars take n_regions(collar) * N/P nodes in latitude order; within a collar the nodes are cut
by longitude into n_regions(collar) regions of equal node count (as IFS distributes grid points). Returns the region
(= rank) of every node and the number of regions per collar.

Run as a script it compares halo sizes of this partition with the contiguous latitude-band split on a graph:
usage: eq_regions_partition.py GRAPH OUT.json P..."""
import json, math, sys
import torch

def eq_regions(n):
    if n == 1: return [1]
    area = 4 * math.pi / n
    c_polar = math.pi / 2 if n == 2 else 2 * math.asin(math.sqrt(area / math.pi) / 2)
    a_ideal = area ** 0.5
    n_collars = max(1, round((math.pi - 2 * c_polar) / a_ideal)) if n > 2 else 0
    r = [1.0]
    if n_collars:
        a_fit = (math.pi - 2 * c_polar) / n_collars
        cap = lambda s: 4 * math.pi * math.sin(s / 2) ** 2
        for i in range(n_collars):
            top, bot = c_polar + i * a_fit, c_polar + (i + 1) * a_fit
            r.append((cap(bot) - cap(top)) / area)
    r.append(1.0)
    out, disc = [], 0.0
    for x in r:
        k = int(math.floor(x + disc + 0.5)); disc += x - k; out.append(k)
    assert sum(out) == n, (n, out)
    return out

def partition(lat, lon, P):
    n = lat.numel()
    regs = eq_regions(P)
    order = torch.argsort(-lat, stable=True)                     # north -> south
    part = torch.empty(n, dtype=torch.long)
    base, rem = divmod(n, P)
    sizes = torch.tensor([base + 1] * rem + [base] * (P - rem))
    start, rank = 0, 0
    for k in regs:
        cnt = int(sizes[rank:rank + k].sum())
        band = order[start:start + cnt]
        band = band[torch.argsort(lon[band], stable=True)]
        off = 0
        for j in range(k):
            sz = int(sizes[rank + j]); part[band[off:off + sz]] = rank + j; off += sz
        start += cnt; rank += k
    return part, regs

def halo(src_part, dst_part, src, dst, P, n_src):
    cross = src_part[src] != dst_part[dst]
    key = dst_part[dst[cross]] * n_src + src[cross]
    u = torch.unique(key)
    return torch.bincount(u // n_src, minlength=P)

def band_part(n, P):
    base, rem = divmod(n, P)
    sizes = torch.tensor([base + 1] * rem + [base] * (P - rem))
    return torch.repeat_interleave(torch.arange(P), sizes)

if __name__ == "__main__":
    g = torch.load(sys.argv[1], weights_only=False, map_location="cpu")
    hx = g["hidden"].x
    lat, lon = hx[:, 0].double(), hx[:, 1].double()
    pe = g["hidden", "to", "hidden"].edge_index.long()
    de = g["hidden", "to", "data"].edge_index.long(); dl = g["hidden", "to", "data"].edge_length[:, 0]
    ee = g["data", "to", "hidden"].edge_index.long()
    nh, nd = g["hidden"].num_nodes, g["data"].num_nodes
    # nearest hidden node of each data node (shortest decoder edge)
    o = torch.argsort(dl); dd, ds = de[1][o], de[0][o]
    first = torch.full((nd,), -1, dtype=torch.long)
    first[dd.flip(0)] = ds.flip(0)
    res = {}
    for P in map(int, sys.argv[3:]):
        out = {}
        for name in ("bands", "eq"):
            if name == "eq":
                hp, regs = partition(lat, lon, P)
                dp = hp[first]
            else:
                hp, regs = band_part(nh, P), None
                dp = band_part(nd, P)
            own = torch.bincount(hp, minlength=P)
            ph = halo(hp, hp, pe[0], pe[1], P, nh)
            enc_e = torch.bincount(hp[ee[1]], minlength=P); enc_h = halo(dp, hp, ee[0], ee[1], P, nd)
            dec_h = halo(hp, dp, de[0], de[1], P, nh); own_d = torch.bincount(dp, minlength=P)
            out[name] = {"regions_per_band": regs, "own_hidden": own.tolist(), "proc_halo": ph.tolist(), "enc_edges": enc_e.tolist(),
                         "enc_halo": enc_h.tolist(), "dec_halo": dec_h.tolist(), "own_data": own_d.tolist()}
            f = lambda t: f"{int(t.max()):7d}/{t.double().mean():7.0f}"
            print(f"P={P:5d} {name:5s} bands={len(regs) if regs else P:3d} own_hid max/mean {f(own)} proc_halo {f(ph)} "
                  f"enc_edges {f(enc_e)} enc_halo {f(enc_h)} dec_halo {f(dec_h)} own_data {f(own_d)}", flush=True)
        res[str(P)] = out
    json.dump(res, open(sys.argv[2], "w"))
