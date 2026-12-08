"""Build a graph from a graph recipe with the anemoi-graphs of this branch.

usage: python build_graph.py RECIPE.yaml OUT.pt        (O800 on O2560: about 15 minutes and 50 GB of host memory, CPU only)
"""
import resource
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from anemoi.graphs.create import GraphCreator

cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.load(sys.argv[1]), resolve=True))
t0 = time.time()
graph = GraphCreator(cfg).create(save_path=Path(sys.argv[2]), overwrite=True)
print(graph, flush=True)
for et in graph.edge_types:
    ei = graph[et].edge_index
    print("edges", et, ei.shape[1], "max in-degree", int(ei[1].bincount().max()), flush=True)
print(f"built {sys.argv[2]} in {time.time() - t0:.0f} s, max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
