# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from anemoi.training.diagnostics.evaluation.geospatial.maps import map_features
from anemoi.training.diagnostics.evaluation.plotting.sample import single_plot
from anemoi.training.diagnostics.evaluation.plotting.settings import LAYOUT
from anemoi.training.diagnostics.evaluation.plotting.settings import _hide_axes_ticks

if TYPE_CHECKING:
    from collections.abc import Generator

    from matplotlib.figure import Figure
    from torch import Tensor

    from anemoi.models.layers.graph import NamedNodesAttributes
    from anemoi.training.diagnostics.callbacks.plot import PlottingSettings

LOGGER = logging.getLogger(__name__)


def get_node_trainable_tensors(node_attributes: NamedNodesAttributes) -> dict[str, Tensor]:
    """Extract trainable node tensors from node attributes.

    Parameters
    ----------
    node_attributes : NamedNodesAttributes
        Node attributes object.

    Returns
    -------
    dict[str, Tensor]
        Mapping from node-set name to its trainable parameter tensor.
    """
    return {name: tt.trainable for name, tt in node_attributes.trainable_tensors.items() if tt.trainable is not None}


def _resolve_edge_provider(provider: Any, key: str) -> Any:
    """Resolve an edge provider to the variant stored under *key* (dataset or hidden mesh name) if needed."""
    if provider is None:
        return None
    if isinstance(provider, (dict,)):
        if key in provider:
            return provider[key]
        return None
    # Also handle torch.nn.ModuleDict without importing torch.nn at module level
    if type(provider).__name__ == "ModuleDict":
        if key in provider:
            return provider[key]
        return None
    return provider


def _has_trainable_edge_params(provider: Any) -> bool:
    """Return True if *provider* holds a trainable parameter."""
    if provider is None:
        return False
    trainable_module = getattr(provider, "trainable", None)
    if trainable_module is None:
        return False
    # Graph providers have TrainableTensor -> .trainable;
    # parameter is nested as .trainable.trainable.
    trainable_parameter = getattr(trainable_module, "trainable", None)
    return trainable_parameter is not None


def get_edge_trainable_modules(model: Any, dataset_name: str) -> dict[tuple[str, ...], Any]:
    """Extract trainable edge modules for a given dataset.

    Parameters
    ----------
    model : torch.nn.Module
        The model carrying encoder/processor/decoder graph providers.
    dataset_name : str
        Dataset name used to select per-dataset providers.

    Returns
    -------
    dict[tuple[str, ...], Any]
        Mapping from ``(src_nodes, dst_nodes)`` to graph mapper module,
        for each edge-set that has a trainable parameter. The edge sets of the stages of a staged decoder are
        keyed by ``(src_nodes, dst_nodes, stage)``, where ``stage`` names the stage.
    """
    from anemoi.models.models import AnemoiModelEncProcDecHierarchical

    if isinstance(model, AnemoiModelEncProcDecHierarchical):
        LOGGER.warning(
            "Edge trainable features are not supported for Hierarchical models, skipping plot generation.",
        )
        return {}

    trainable_modules = {}
    hidden = model.dataset2hidden[dataset_name]
    # The node sets of each edge set are looked up only when it has trainable features: a dataset without a
    # decoder has no decoder source.
    provider_specs = (
        ("encoder_graph_provider", dataset_name, lambda: (dataset_name, hidden)),
        # A staged decoder can map onto the dataset from a node set other than the hidden mesh.
        ("decoder_graph_provider", dataset_name, lambda: (model.decoder_source_nodes(dataset_name), dataset_name)),
        ("processor_graph_provider", hidden, lambda: (hidden, hidden)),
    )
    for provider_name, provider_key, edge_key in provider_specs:
        provider = _resolve_edge_provider(getattr(model, provider_name, None), provider_key)
        if _has_trainable_edge_params(provider):
            trainable_modules[edge_key()] = provider
    # The stages of a staged decoder keep their edges apart from its mapper onto the dataset. Several stages can
    # run on the same node sets, so their keys also name the stage.
    stage_providers = getattr(model, "decoder_stage_graph_provider", None)
    stage_edges = (
        _resolve_edge_provider(stage_providers, model.dataset2decoder.get(dataset_name)) if stage_providers else None
    )
    if stage_edges is not None and dataset_name in stage_edges.routes:
        for stage in stage_edges.routes[dataset_name]:
            if stage.maps_onto_target:
                continue
            provider = stage_edges[str(stage.index)][stage.edges_key]
            if _has_trainable_edge_params(provider):
                trainable_modules[(stage.src, stage.dst, f"decoder stage {stage.index}")] = provider
    return trainable_modules


def _wrap_edges_at_antimeridian(
    src_coords: np.ndarray,
    dst_coords: np.ndarray,
    data: np.ndarray,
    period: float = 2 * np.pi,
) -> tuple[np.ndarray, np.ndarray]:
    """Build edge segments that take the shortest path in longitude.

    Each edge is redrawn so that its two endpoints are at most half a period
    apart in longitude; edges that then cross the antimeridian are split into
    two segments, one on each side of the map. Without this, an edge joining
    e.g. longitudes -1 and 1 degrees is drawn as a line spanning the whole map.

    Parameters
    ----------
    src_coords : np.ndarray of shape (num_edges, 2)
        Source (longitude, latitude) pairs.
    dst_coords : np.ndarray of shape (num_edges, 2)
        Destination (longitude, latitude) pairs.
    data : np.ndarray of shape (num_edges,)
        Value associated with each edge.
    period : float, optional
        Longitude period of the coordinates, by default ``2 * np.pi`` (radians).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Segments of shape (num_segments, 2, 2) and the matching values of
        shape (num_segments,).
    """
    half = period / 2
    src = np.asarray(src_coords, dtype=float).copy()
    dst = np.asarray(dst_coords, dtype=float).copy()
    data = np.asarray(data)

    # normalise source longitudes to [-half, half) and take the shortest path to the destination
    src[:, 0] = (src[:, 0] + half) % period - half
    dst[:, 0] = src[:, 0] + ((dst[:, 0] - src[:, 0] + half) % period - half)

    crossing = np.abs(dst[:, 0]) > half
    if not crossing.any():
        return np.stack([src, dst], axis=1), data

    src_in, dst_in = src[~crossing], dst[~crossing]
    src_out, dst_out = src[crossing], dst[crossing]

    # longitude of the map edge the segment crosses, and the latitude at which it does
    edge_lon = np.sign(dst_out[:, 0]) * half
    t = (edge_lon - src_out[:, 0]) / (dst_out[:, 0] - src_out[:, 0])
    edge_lat = src_out[:, 1] + t * (dst_out[:, 1] - src_out[:, 1])

    first = np.stack([src_out, np.stack([edge_lon, edge_lat], axis=1)], axis=1)
    second = np.stack(
        [
            np.stack([-edge_lon, edge_lat], axis=1),
            np.stack([dst_out[:, 0] - np.sign(dst_out[:, 0]) * period, dst_out[:, 1]], axis=1),
        ],
        axis=1,
    )

    segments = np.concatenate([np.stack([src_in, dst_in], axis=1), first, second], axis=0)
    values = np.concatenate([data[~crossing], data[crossing], data[crossing]], axis=0)
    return segments, values


def edge_plot(
    fig: Figure,
    ax: plt.Axes,
    src_coords: np.ndarray,
    dst_coords: np.ndarray,
    data: np.ndarray,
    cmap: str = "coolwarm",
    title: str | None = None,
) -> None:
    """Lat-lon line plot.

    Parameters
    ----------
    fig : Figure
        Figure object handle.
    ax : matplotlib.axes
        Axis object handle.
    src_coords : np.ndarray of shape (num_edges, 2)
        Source latitudes and longitudes.
    dst_coords : np.ndarray of shape (num_edges, 2)
        Destination latitudes and longitudes.
    data : np.ndarray of shape (num_edges, 1)
        Data to plot.
    cmap : str, optional
        Colormap string from matplotlib, by default "coolwarm".
    title : str, optional
        Title for plot, by default None.
    """
    edge_lines, data = _wrap_edges_at_antimeridian(src_coords, dst_coords, data)
    lc = LineCollection(edge_lines, cmap=cmap, linewidths=1)
    lc.set_array(data)

    psc = ax.add_collection(lc)

    xmin, xmax = edge_lines[..., 0].min(), edge_lines[..., 0].max()
    ymin, ymax = edge_lines[..., 1].min(), edge_lines[..., 1].max()
    ax.set_xlim((xmin - 0.1, xmax + 0.1))
    ax.set_ylim((ymin - 0.1, ymax + 0.1))

    map_features.plot(ax)

    if title is not None:
        ax.set_title(title)

    ax.set_aspect("auto", adjustable=None)
    _hide_axes_ticks(ax)
    fig.colorbar(psc, ax=ax)


def plot_graph_node_features(
    node_attributes: NamedNodesAttributes,
    trainable_tensors: dict[str, Tensor],
    datashader: bool = False,
    node_coordinates: dict[str, Tensor] | None = None,
) -> Figure:
    """Plot trainable graph node features.

    Parameters
    ----------
    node_attributes: NamedNodesAttributes
        Node attributes object.
    trainable_tensors: dict[str, torch.Tensor]
        Node trainable tensors.
    datashader: bool, optional
        Scatter plot, by default False.
    node_coordinates: dict[str, torch.Tensor]
        (lat, lon) coordinates in radians per node set, from the model graph; shape (num_nodes, 2).

    Returns
    -------
    Figure
        Figure object handle.
    """
    del node_attributes  # the trainable node parameters no longer carry their coordinates
    if node_coordinates is None:
        msg = "plot_graph_node_features needs node_coordinates for each node set."
        raise ValueError(msg)
    nrows = len(trainable_tensors)
    ncols = max(tt.shape[1] for tt in trainable_tensors.values())

    figsize = (ncols * 4, nrows * 3)
    fig, ax = plt.subplots(nrows, ncols, figsize=figsize, layout=LAYOUT)

    for row, (mesh, trainable_tensor) in enumerate(trainable_tensors.items()):
        latlons = node_coordinates[mesh].cpu().numpy()
        node_features = trainable_tensor.cpu().detach().numpy()

        lat, lon = latlons[:, 0], latlons[:, 1]

        # Node sets can carry different numbers of learned features; spare panels in a row stay empty.
        for i in range(ncols):
            ax_ = ax[row, i] if ncols > 1 else ax[row]
            if i >= node_features.shape[-1]:
                ax_.set_axis_off()
                continue
            single_plot(
                fig,
                ax_,
                lon=lon,
                lat=lat,
                data=node_features[..., i],
                title=f"{mesh} trainable feature #{i + 1}",
                datashader=datashader,
                data_crs=None,
            )

    return fig


def plot_graph_edge_features(
    node_attributes: NamedNodesAttributes,
    trainable_modules: dict[tuple[str, ...], Tensor],
    q_extreme_limit: float = 0.05,
    node_coordinates: dict[str, Tensor] | None = None,
) -> Figure:
    """Plot trainable graph edge features.

    Parameters
    ----------
    node_attributes: NamedNodesAttributes
        Node attributes object.
    trainable_modules: dict[tuple[str, ...], torch.Tensor]
        Edge trainable tensors, keyed by ``(src_nodes, dst_nodes)`` or, for a decoder stage,
        ``(src_nodes, dst_nodes, stage)``.
    q_extreme_limit : float, optional
        Plot top & bottom quantile of edges trainable values, by default 0.05 (5%).
    node_coordinates: dict[str, torch.Tensor]
        (lat, lon) coordinates in radians per node set, from the model graph; shape (num_nodes, 2).

    Returns
    -------
    Figure
        Figure object handle.
    """
    del node_attributes  # the trainable node parameters no longer carry their coordinates
    if node_coordinates is None:
        msg = "plot_graph_edge_features needs node_coordinates for each node set."
        raise ValueError(msg)
    nrows = len(trainable_modules)
    ncols = max(tt.trainable.trainable.shape[1] for tt in trainable_modules.values())
    figsize = (ncols * 4, nrows * 3)
    fig, ax = plt.subplots(nrows, ncols, figsize=figsize, layout=LAYOUT)

    for row, ((src, dst, *stage), graph_mapper) in enumerate(trainable_modules.items()):
        edge_label = f"{src} -> {dst}" + (f" ({stage[0]})" if stage else "")
        src_coords = node_coordinates[src].cpu().numpy()
        dst_coords = node_coordinates[dst].cpu().numpy()
        edge_index = graph_mapper.edge_index_base.cpu().numpy()
        edge_features = graph_mapper.trainable.trainable.cpu().detach().numpy()

        # Edge sets can carry different numbers of learned features; spare panels in a row stay empty.
        for i in range(ncols):
            ax_ = ax[row, i] if ncols > 1 else ax[row]
            if i >= edge_features.shape[-1]:
                ax_.set_axis_off()
                continue
            feature = edge_features[..., i]

            top_perc = np.quantile(feature, 1 - q_extreme_limit)
            bottom_perc = np.quantile(feature, q_extreme_limit)
            mask = (feature >= top_perc) | (feature <= bottom_perc)

            edge_plot(
                fig,
                ax_,
                src_coords[edge_index[0, mask]][:, ::-1],
                dst_coords[edge_index[1, mask]][:, ::-1],
                feature[mask],
                title=f"{edge_label} trainable feature #{i + 1}",
            )

    return fig


def graph_plot_fn(
    *,
    dataset_name: str,
    node_attributes: NamedNodesAttributes,
    node_trainable_tensors: dict[str, Tensor],
    edge_trainable_modules: dict[tuple[str, ...], Any],
    q_extreme_limit: float = 0.05,
    settings: PlottingSettings | None = None,
    node_coordinates: dict[str, Tensor] | None = None,
    **_kwargs,
) -> Generator[tuple[Figure, str], None, None]:
    """Default plug-in function for :class:`GraphFeaturePlot`.

    Yields ``(figure, tag)`` pairs. Receives already-resolved graph
    artifacts from the callback (``dataset_name``, ``node_attributes``,
    ``node_trainable_tensors``, ``edge_trainable_modules``). Emits warnings
    when the corresponding artifacts are empty.
    """
    datashader = getattr(settings, "datashader", True)

    if node_trainable_tensors.get(dataset_name) is not None:
        fig = plot_graph_node_features(
            node_attributes,
            node_trainable_tensors,
            datashader=datashader,
            node_coordinates=node_coordinates,
        )
        yield fig, f"node_trainable_params_{dataset_name}"
    else:
        LOGGER.warning("There are no trainable node attributes to plot.")

    if edge_trainable_modules:
        fig = plot_graph_edge_features(
            node_attributes,
            edge_trainable_modules,
            q_extreme_limit=q_extreme_limit,
            node_coordinates=node_coordinates,
        )
        yield fig, f"edge_trainable_params_{dataset_name}"
    else:
        LOGGER.warning("There are no trainable edge attributes to plot.")
