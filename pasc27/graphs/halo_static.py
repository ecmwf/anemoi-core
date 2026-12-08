"""Static partition check with the code's contiguous, balanced split: per edge type, max over ranks of halo (unique
remote source nodes), neighbouring ranks (distinct ranks those come from) and edges. Bands = original graph; EQ = the
renumbered graph for that P (its contiguous split is the EQ partition). usage: halo_static.py GRAPH_BANDS EQ_PATTERN(with {P}) OUT.json P..."""
import json, os, sys, torch

def feats(g, P):
    out = {}
    for et in g.edge_types:
        s_t, _, d_t = et
        ei = g[et].edge_index.long(); src, dst = ei
        ns, nd = g[s_t].num_nodes, g[d_t].num_nodes
        sp = torch.repeat_interleave(torch.arange(P), torch.tensor([ns // P + (i < ns % P) for i in range(P)]))
        dp = torch.repeat_interleave(torch.arange(P), torch.tensor([nd // P + (i < nd % P) for i in range(P)]))
        r_dst, r_src = dp[dst], sp[src]
        cross = r_src != r_dst
        u = torch.unique(r_dst[cross] * ns + src[cross])                 # (dst rank, remote src node)
        halo = torch.bincount(u // ns, minlength=P)
        pr = torch.unique(r_dst[cross] * P + r_src[cross])              # (dst rank, src rank)
        peers = torch.bincount(pr // P, minlength=P)
        edges = torch.bincount(r_dst, minlength=P)
        out[f"{s_t}->{d_t}"] = dict(halo_max=int(halo.max()), halo_mean=float(halo.double().mean()), peers_max=int(peers.max()),
                                     peers_mean=float(peers.double().mean()), edges_max=int(edges.max()), edges_mean=float(edges.double().mean()))
    return out

gb = torch.load(sys.argv[1], weights_only=False, map_location="cpu")
if os.environ.get("REF_GRAPH"):  # optional: check that the data nodes are in dataset order, as in a reference graph
    ref = torch.load(os.environ["REF_GRAPH"], weights_only=False, map_location="cpu")
    print("data nodes match the reference graph:", torch.equal(gb["data"].x, ref["data"].x), flush=True)
    del ref
res = {}
for P in map(int, sys.argv[4:]):
    ge = torch.load(sys.argv[2].format(P=P), weights_only=False, map_location="cpu")
    res[P] = {"bands": feats(gb, P), "eq": feats(ge, P)}; del ge
    for et in res[P]["bands"]:
        b, e = res[P]["bands"][et], res[P]["eq"][et]
        print(f"P={P:4d} {et:15s} halo max bands {b['halo_max']:7d} EQ {e['halo_max']:7d} | peers max bands {b['peers_max']:4d} EQ {e['peers_max']:4d}"
              f" (mean {b['peers_mean']:5.1f} / {e['peers_mean']:5.1f}) | edges max/mean bands {b['edges_max']/b['edges_mean']:.2f} EQ {e['edges_max']/e['edges_mean']:.2f}", flush=True)
json.dump(res, open(sys.argv[3], "w"), indent=1)
