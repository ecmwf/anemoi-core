# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Draw the figures of the anemoi-graphs documentation with the real builders.

The figures are committed, so that building the documentation does not run
anemoi-graphs. Run this script again when a builder shown here changes:

    python docs/_scripts/make_figures.py

It writes SVG files to ``docs/_static/figures/``.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from torch_geometric.data import HeteroData

from anemoi.graphs.edges import CutOffEdges, EdgeBuilder, KNNEdges, MultiScaleEdges, ReversedKNNEdges
from anemoi.graphs.nodes import LatLonNodes, TriNodes

OUT = Path(__file__).resolve().parents[1] / "_static" / "figures"

BLUE = "#4a78a8"  # source nodes, edges
RED = "#c0504d"  # target nodes
GREY = "#888888"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "savefig.bbox": "tight",
        "savefig.transparent": True,
    }
)


def _degrees(graph: HeteroData, name: str) -> np.ndarray:
    return np.rad2deg(graph[name].x.cpu().numpy())


def _draw_edges(ax, graph: HeteroData, source: str, target: str, color: str = BLUE, lw: float = 0.6) -> None:
    src, dst = _degrees(graph, source), _degrees(graph, target)
    edge_index = graph[(source, "to", target)].edge_index.cpu().numpy()
    segments = np.stack([src[edge_index[0]][:, ::-1], dst[edge_index[1]][:, ::-1]], axis=1)
    ax.add_collection(LineCollection(segments, colors=color, linewidths=lw, alpha=0.6, zorder=1))


def _source_target_nodes() -> tuple[LatLonNodes, LatLonNodes]:
    """Fine source nodes, 4 times denser in the east half, and a coarse regular target set."""
    coarse_lat, coarse_lon = np.meshgrid(np.arange(0.5, 10, 1.0), np.arange(0.5, 10, 1.0), indexing="ij")
    fine_lat, fine_lon = np.meshgrid(np.arange(0.25, 10, 0.5), np.arange(5.25, 10, 0.5), indexing="ij")
    keep = coarse_lon < 5
    source_lat = np.concatenate([coarse_lat[keep], fine_lat.ravel()])
    source_lon = np.concatenate([coarse_lon[keep], fine_lon.ravel()])

    target_lat, target_lon = np.meshgrid(np.arange(1, 10, 2.0), np.arange(1, 10, 2.0), indexing="ij")
    source = LatLonNodes(latitudes=source_lat, longitudes=source_lon, name="data")
    target = LatLonNodes(latitudes=target_lat.ravel(), longitudes=target_lon.ravel(), name="hidden")
    return source, target


def edge_methods() -> None:
    """KNN, cut-off and reversed KNN from the same nodes, with a change of resolution."""
    methods = {
        "KNNEdges\nnum_nearest_neighbours: 4": KNNEdges("data", "hidden", num_nearest_neighbours=4),
        "CutOffEdges\ncutoff_factor: 0.7": CutOffEdges("data", "hidden", cutoff_factor=0.7),
        "ReversedKNNEdges\nnum_nearest_neighbours: 1": ReversedKNNEdges("data", "hidden", num_nearest_neighbours=1),
    }
    fig, axes = plt.subplots(1, len(methods), figsize=(10, 3.8), sharey=True)
    for ax, (title, builder) in zip(axes, methods.items()):
        graph = HeteroData()
        source, target = _source_target_nodes()
        source.update_graph(graph)
        target.update_graph(graph)
        EdgeBuilder("data", "hidden", edge_builders=[builder]).update_graph(graph)

        _draw_edges(ax, graph, "data", "hidden")
        src, dst = _degrees(graph, "data"), _degrees(graph, "hidden")
        ax.scatter(src[:, 1], src[:, 0], s=4, color=GREY, zorder=2, label="source (data)")
        ax.scatter(dst[:, 1], dst[:, 0], s=22, color=RED, zorder=3, label="target (hidden)")
        edge_index = graph[("data", "to", "hidden")].edge_index.cpu().numpy()
        degree = np.bincount(edge_index[1], minlength=len(dst))
        unconnected = len(src) - len(np.unique(edge_index[0]))
        ax.set_title(f"{title}\nedges per target: {degree.min()}–{degree.max()}\nunconnected sources: {unconnected}")
        ax.set_aspect("equal")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axvline(5, color=GREY, lw=0.5, ls="--")
        ax.set_xlabel("longitude (°)")
    axes[0].set_ylabel("latitude (°)")
    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.9)
    fig.savefig(OUT / "edge_methods.svg")
    plt.close(fig)


def _orthographic(lat_lon_deg: np.ndarray, lat0: float = 30.0, lon0: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    lat, lon = np.deg2rad(lat_lon_deg[:, 0]), np.deg2rad(lat_lon_deg[:, 1])
    lat0, lon0 = np.deg2rad(lat0), np.deg2rad(lon0)
    x = np.cos(lat) * np.sin(lon - lon0)
    y = np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(lon - lon0)
    visible = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(lon - lon0) > 0
    return np.where(visible, x, np.nan), np.where(visible, y, np.nan)


def tri_refinement() -> None:
    """Nodes and processor edges of TriNodes for increasing resolution."""
    resolutions = [1, 2, 3]
    fig, axes = plt.subplots(1, len(resolutions), figsize=(7.5, 2.9))
    for ax, resolution in zip(axes, resolutions):
        graph = HeteroData()
        TriNodes(resolution=resolution, name="hidden").update_graph(graph)
        EdgeBuilder(
            "hidden",
            "hidden",
            edge_builders=[MultiScaleEdges("hidden", "hidden", x_hops=1, scale_resolutions=resolution)],
        ).update_graph(graph)

        coords = _degrees(graph, "hidden")
        x, y = _orthographic(coords)
        edge_index = graph[("hidden", "to", "hidden")].edge_index.cpu().numpy()
        segments = np.stack([np.c_[x[edge_index[0]], y[edge_index[0]]], np.c_[x[edge_index[1]], y[edge_index[1]]]], 1)
        segments = segments[~np.isnan(segments).any(axis=(1, 2))]
        ax.add_collection(LineCollection(segments, colors=BLUE, linewidths=0.3, alpha=0.7))
        ax.scatter(x, y, s=24 / 2**resolution, color=RED, zorder=2)
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GREY, lw=0.5))
        ax.set_title(f"resolution: {resolution}\n{graph['hidden'].num_nodes:,} nodes")
        ax.set_aspect("equal")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.axis("off")
    fig.savefig(OUT / "tri_refinement.svg")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    edge_methods()
    tri_refinement()
    print(f"Figures written to {OUT}")
