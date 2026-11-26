# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps as mpl_colormaps
from matplotlib.collections import PathCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.colors import Colormap
from matplotlib.colors import Normalize
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from anemoi.training.diagnostics.evaluation.geospatial.maps import map_features
from anemoi.training.diagnostics.evaluation.geospatial.projections import MapProjection
from anemoi.training.diagnostics.evaluation.plotting.settings import LAYOUT
from anemoi.training.diagnostics.evaluation.plotting.settings import _hide_axes_ticks


def _scale_precip_fields(
    vname: str,
    precip_fields: list,
    input_: np.ndarray | None,
    truth: np.ndarray | None,
    pred: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Convert precipitation fields from m to mm.

    ``input_`` is None for diagnostic-only variables, which have no model input.
    """
    if vname not in precip_fields:
        return input_, truth, pred

    if truth is not None:
        truth = truth * 1000.0

    pred = pred * 1000.0

    if input_ is not None and np.nansum(input_) != 0:
        input_ = input_ * 1000.0

    return input_, truth, pred


def _scale_auxiliary_precip_field(
    vname: str,
    precip_fields: list,
    auxiliary: np.ndarray | None,
) -> np.ndarray | None:
    """Convert auxiliary precipitation-like fields from m to mm."""
    if auxiliary is not None and vname in precip_fields:
        return auxiliary * 1000.0

    return auxiliary


def _compute_main_norm(
    vname: str,
    precip_fields: list,
    clevels: float,
    input_: np.ndarray | None,
    truth: np.ndarray | None,
    pred: np.ndarray,
) -> Normalize:
    """Compute normalization for main (non-error) plots.

    Sparse observation fields can be empty (a window without observations) or all-NaN. Only finite
    values set the colour range.
    """
    if vname in precip_fields:
        return BoundaryNorm(clevels, len(clevels) + 1)

    combined = np.concatenate([np.ravel(field) for field in (input_, truth, pred) if field is not None])
    combined = combined[np.isfinite(combined)]
    if combined.size == 0:
        return Normalize()

    return Normalize(
        vmin=combined.min(),
        vmax=combined.max(),
    )


# Datashader canvas sizing. The cell budget scales with the point count; the aspect then reshapes
# that budget to the panel extent at constant cell count.
_CANVAS_POINTS_SCALE = 0.004
_CANVAS_MIN = 25
# Smallest canvas side for small sets (e.g. limited-area grids), which get about two points per cell.
_CANVAS_MIN_SMALL = 10
_CANVAS_MAX = 500


def _source_extent(
    lon: np.ndarray,
    lat: np.ndarray,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return the finite bounding box of a panel's coordinates.

    Parameters
    ----------
    lon : np.ndarray
        Longitude (or projected x) coordinates, before any non-finite data filter.
    lat : np.ndarray
        Latitude (or projected y) coordinates, before any non-finite data filter.

    Returns
    -------
    tuple[tuple[float, float] | None, tuple[float, float] | None]
        ``(x_range, y_range)``, or ``(None, None)`` when the extent is empty or degenerate
        (a single point, or all points on one meridian / parallel).
    """
    finite = np.isfinite(lon) & np.isfinite(lat)
    if not finite.any():
        return None, None
    x = lon[finite]
    y = lat[finite]
    x_range = (float(x.min()), float(x.max()))
    y_range = (float(y.min()), float(y.max()))
    if x_range[1] <= x_range[0] or y_range[1] <= y_range[0]:
        return None, None
    return x_range, y_range


def _datashader_canvas(
    n_points: int,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
) -> tuple[int, int]:
    """Choose the datashader canvas size, in cells, for one panel.

    The budget scales with the number of points offered to the panel, not the number that survive
    a non-finite filter, so every variable plotted from the same rows is binned at the same
    resolution (sizing from the surviving count can make panels of sparsely reported variables markedly
    coarser than well-reported ones in the same figure).

    Sets too small for the ``_CANVAS_MIN`` square (typically limited-area grids, under 6250 points)
    get a budget of about two points per cell instead, so a fixed minimum canvas does not average
    many neighbouring points into each cell (sides at least ``_CANVAS_MIN_SMALL``).

    The budget is then reshaped to the panel extent so cells are square in plotted coordinates,
    rather than inheriting the domain aspect (2:1 for a global lon/lat map). Cell count is preserved
    by the reshape except where a clamp binds, in which case the aspect is kept and the count gives
    way.

    Parameters
    ----------
    n_points : int
        Number of points offered to the panel.
    x_range : tuple[float, float] | None
        Horizontal panel extent. None, or a degenerate extent, yields a square canvas.
    y_range : tuple[float, float] | None
        Vertical panel extent. None, or a degenerate extent, yields a square canvas.

    Returns
    -------
    tuple[int, int]
        ``(plot_width, plot_height)`` in cells.
    """
    side = int(np.floor(n_points * _CANVAS_POINTS_SCALE))
    min_side = _CANVAS_MIN
    if side < _CANVAS_MIN:
        min_side = _CANVAS_MIN_SMALL
        side = max(round(float(np.sqrt(max(n_points / 2.0, 1.0)))), min_side)
    side = min(side, _CANVAS_MAX)

    if x_range is None or y_range is None:
        return side, side

    dx = x_range[1] - x_range[0]
    dy = y_range[1] - y_range[0]
    if not (np.isfinite(dx) and np.isfinite(dy)) or dx <= 0 or dy <= 0:
        return side, side

    scale = float(np.sqrt(dx / dy))
    width = side * scale
    height = side / scale

    # Fit the bounds by scaling both axes together
    smallest = min(width, height)
    if smallest < min_side:
        width, height = width * (min_side / smallest), height * (min_side / smallest)
    largest = max(width, height)
    if largest > _CANVAS_MAX:
        width, height = width * (_CANVAS_MAX / largest), height * (_CANVAS_MAX / largest)

    return (
        max(min(round(width), _CANVAS_MAX), min_side),
        max(min(round(height), _CANVAS_MAX), min_side),
    )


def _scatter_marker_size(fig: Figure, ax: plt.Axes, data: np.ndarray, max_sparse_scale: float = 3.0) -> float:
    """Return a scatter marker area (points^2) that roughly tiles the axes.

    The cell side is ``sqrt(axes area / n_points)``, so dense fields fill the panel at any grid size.
    Sparse fields (mostly NaN, e.g. station observations) get markers up to ``max_sparse_scale`` cells
    wide, scaled by ``sqrt(n_points / n_valid)``, so isolated points stay visible. Never below 1.
    """
    n_points = max(int(np.size(data)), 1)
    n_valid = max(int(np.isfinite(data).sum()), 1)
    bbox = ax.get_window_extent()
    area_pt2 = (bbox.width * 72.0 / fig.dpi) * (bbox.height * 72.0 / fig.dpi)
    cell = 1.25 * np.sqrt(area_pt2 / n_points)  # 1.25: round markers on a grid leave gaps at exactly 1 cell
    side = cell * float(np.clip(np.sqrt(n_points / n_valid), 1.0, max_sparse_scale))
    return max(float(side**2), 1.0)


def _plot_empty_map(
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    title: str | None,
    data_crs: object | None,
) -> None:
    """Render map context and an explanatory label for an all-NaN field.

    Used by :func:`single_plot` when every observation value is non-finite (common
    for sparse observation targets), so the panel still shows coastlines/borders and
    a clear "no data" label instead of erroring on an empty scatter.
    """
    finite_coords = np.isfinite(lon) & np.isfinite(lat)
    lon = lon[finite_coords]
    lat = lat[finite_coords]
    if lon.size > 0:
        ymin, ymax, xmin, xmax = lat.min(), lat.max(), lon.min(), lon.max()
        dy, dx = ymax - ymin, xmax - xmin
        ybuffer = max(dy * 0.05, 1e-6)
        xbuffer = max(dx * 0.05, 1e-6)
        if data_crs is not None:
            is_global = dy > 150 or dx > 340
            if not is_global:
                ax.set_extent([xmin - xbuffer, xmax + xbuffer, ymin - ybuffer, ymax + ybuffer], crs=data_crs)
        else:
            ax.set_xlim((xmin - xbuffer, xmax + xbuffer))
            ax.set_ylim((ymin - ybuffer, ymax + ybuffer))
    elif hasattr(ax, "set_global"):
        ax.set_global()
    else:
        ax.set_xlim((-np.pi, np.pi))
        ax.set_ylim((-np.pi / 2, np.pi / 2))

    map_features.plot(ax, data_crs=data_crs)
    if title is not None:
        ax.set_title(title)
    ax.text(0.5, 0.5, "No finite observations", ha="center", va="center", transform=ax.transAxes)
    ax.set_aspect("auto", adjustable=None)
    _hide_axes_ticks(ax)


def single_plot(
    fig: Figure,
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    data: np.ndarray,
    cmap: Colormap | None = None,
    norm: Normalize | None = None,
    title: str | None = None,
    datashader: bool = False,
    data_crs: object | None = None,
    marker_size: float | None = None,
) -> None:
    """Plot a single lat-lon map.

    Parameters
    ----------
    fig : Figure
        Figure object handle
    ax : matplotlib.axes
        Axis object handle
    lon : np.ndarray
        longitude coordinates array, shape (lon,)
    lat : np.ndarray
        latitude coordinates array, shape (lat,)
    data : np.ndarray
        Data to plot
    cmap : Colormap, optional
        Colormap, if None use "viridis"
    norm : str, optional
        Normalization string from matplotlib, by default None
    title : str, optional
        Title for plot, by default None
    datashader: bool, optional
        Scatter plot, by default False
    data_crs:
        Cartopy CRS describing the coordinate system of lon/lat (always PlateCarree when
        using a non-equirectangular axes projection), by default None
    marker_size : float, optional
        Scatter marker area in points squared. By default (None) it is sized from the axes area per
        point, larger for mostly-missing fields so isolated observations stay visible (see
        ``_scatter_marker_size``). Sparse observation panels pass a fixed value. Applies to the scatter branch
        only. When ``datashader`` is True the points are aggregated into a canvas and this is
        ignored; set ``datashader: false`` in the plot settings if per-marker rendering is wanted.

    Returns
    -------
    None
    """
    if cmap is None:
        cmap = "viridis"

    # Omit non-finite values (NaN targets / forecast errors) from the plot and drop the
    # corresponding coordinates so the arrays stay aligned. Falls back to an empty map
    # when nothing finite remains (dense fields are all-finite, so behaviour is unchanged).
    data = np.asarray(data)
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    source_lon = lon
    source_lat = lat
    # Sized from the offered count, before the filter below, so that two panels differing only in
    # data availability are still binned identically. See _datashader_canvas.
    n_offered = int(data.size)
    if marker_size is None and not datashader:
        marker_size = _scatter_marker_size(fig, ax, data)
    finite = np.isfinite(data)
    if not finite.all():
        data = data[finite]
        lon = lon[finite]
        lat = lat[finite]
    if data.size == 0:
        _plot_empty_map(ax, source_lon, source_lat, title, data_crs)
        return

    if not datashader:
        scatter_kwargs = {
            "c": data,
            "cmap": cmap,
            "s": marker_size,
            "alpha": 1.0,
            "norm": norm,
            "rasterized": False,
            "linewidths": 0,
        }
        if data_crs is not None:
            scatter_kwargs["transform"] = data_crs
        psc = ax.scatter(lon, lat, **scatter_kwargs)
    else:
        # Imported lazily: datashader is an optional dependency (anemoi-training[plotting])
        import datashader as dsh
        from datashader.mpl_ext import dsshow

        df = pd.DataFrame({"val": data, "x": lon, "y": lat})
        # Pin the mapped extent to the source coordinates as well as the cell count: dsshow would
        # otherwise infer the range from the surviving points, so panels could share a canvas size
        # and still disagree on degrees per cell.
        x_range, y_range = _source_extent(source_lon, source_lat)
        plot_width, plot_height = _datashader_canvas(n_offered, x_range, y_range)
        range_kwargs = {} if x_range is None or y_range is None else {"x_range": x_range, "y_range": y_range}
        psc = dsshow(
            df,
            dsh.Point("x", "y"),
            dsh.mean("val"),
            cmap=cmap,
            plot_width=plot_width,
            plot_height=plot_height,
            norm=norm,
            aspect="auto",
            ax=ax,
            **range_kwargs,
        )

    ymin, ymax, xmin, xmax = lat.min(), lat.max(), lon.min(), lon.max()
    dy, dx = ymax - ymin, xmax - xmin
    ybuffer, xbuffer = dy * 0.05, dx * 0.05
    if data_crs is not None:
        # For near-global data, set_extent with degree coords can produce NaN/Inf
        # in projected space (e.g. Robinson at ±90° lat). Skip it and let Cartopy
        # use the projection's natural global extent instead.
        is_global = dy > 150 or dx > 340
        if not is_global:
            ax.set_extent([xmin - xbuffer, xmax + xbuffer, ymin - ybuffer, ymax + ybuffer], crs=data_crs)
    else:
        ax.set_xlim((xmin - xbuffer, xmax + xbuffer))
        ax.set_ylim((ymin - ybuffer, ymax + ybuffer))

    map_features.plot(ax, data_crs=data_crs)

    if title is not None:
        ax.set_title(title)

    ax.set_aspect("auto", adjustable=None)
    _hide_axes_ticks(ax)
    fig.colorbar(psc, ax=ax)


def get_scatter_frame(
    ax: plt.Axes,
    data: np.ndarray,
    latlons: np.ndarray,
    cmap: str = "viridis",
    vmin: int | None = None,
    vmax: int | None = None,
) -> [plt.Axes, PathCollection]:
    """Create a scatter plot for a single frame of an animation."""
    pc_lon, pc_lat = MapProjection.equirectangular().project(latlons)

    scatter_frame = ax.scatter(
        pc_lon,
        pc_lat,
        c=data,
        cmap=cmap,
        s=5,
        alpha=1.0,
        rasterized=True,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlim((-np.pi, np.pi))
    ax.set_ylim((-np.pi / 2, np.pi / 2))

    map_features.plot(ax)

    ax.set_aspect("auto", adjustable=None)
    _hide_axes_ticks(ax)
    return ax, scatter_frame


def _build_flat_sample_data(
    ax: plt.Axes,
    input_: np.ndarray | None,
    truth: np.ndarray | None,
    pred: np.ndarray,
    auxiliary: np.ndarray | None,
    diagnostic_only: bool,
) -> list[np.ndarray | None]:
    """Build flat sample panels before normalization and plotting."""
    n_panels = 7 if auxiliary is not None else 6
    data = [None for _ in range(n_panels)]

    if truth is not None:
        data[1:4] = [truth, pred, truth - pred]
        if not diagnostic_only:
            data[5] = truth - input_
    else:
        data[2] = pred
        if not diagnostic_only:
            data[4] = pred - input_
        ax[1].axis("off")
        ax[3].axis("off")
        ax[5].axis("off")

    if auxiliary is not None:
        data[6] = auxiliary if diagnostic_only else auxiliary - input_

    return data


def plot_flat_sample(
    fig: Figure,
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    input_: np.ndarray | None,
    truth: np.ndarray | None,
    pred: np.ndarray,
    vname: str,
    clevels: float,
    datashader: bool = False,
    precip_and_related_fields: list | None = None,
    cmap: Colormap | None = None,
    error_cmap: Colormap | None = None,
    data_crs: object | None = None,
    prediction_label: str = "pred",
    auxiliary: np.ndarray | None = None,
    auxiliary_label: str = "noisy targets",
    diagnostic_only: bool = False,
) -> None:
    """Plot a "flat" 1D sample.

    Data on non-rectangular (reduced Gaussian) grids.
    When truth is None (e.g. autoencoder), only input, pred and increment are plotted.

    Parameters
    ----------
    fig : Figure
        Figure object handle
    ax : matplotlib.axes
        Axis object handle
    lon : np.ndarray
        longitude coordinates array, shape (lon,)
    lat : np.ndarray
        latitude coordinates array, shape (lat,)
    input_ : np.ndarray or None
        Input data of shape (lat*lon,). None for diagnostic-only variables, which have no model
        input; the input panel is then omitted and does not distort the colour scale.
    truth : np.ndarray or None
        Expected data of shape (lat*lon,). If None, only input and pred (and pred-input) are plotted.
    pred : np.ndarray
        Predicted data of shape (lat*lon,)
    vname : str
        Variable name
    clevels : float
        Accumulation levels used for precipitation related plots
    datashader: bool, optional
        Datashader plot, by default True
    precip_and_related_fields : list, optional
        List of precipitation-like variables, by default []
    cmap : Colormap, optional
        Colormap for the plot
    error_cmap : Colormap, optional
        Colormap for the error plot
    prediction_label : str, optional
        Label used for the prediction panel titles, by default "pred"
    auxiliary : np.ndarray or None, optional
        Optional extra field (e.g. noisy targets) plotted as a 7th panel, by default None
    auxiliary_label : str, optional
        Label used for the auxiliary panel title, by default "noisy targets"
    diagnostic_only : bool, optional
        If True, suppress the input/increment/persistence panels, by default False

    Returns
    -------
    None
    """
    precip_and_related_fields = precip_and_related_fields or []
    input_, truth, pred = _scale_precip_fields(vname, precip_and_related_fields, input_, truth, pred)
    auxiliary = _scale_auxiliary_precip_field(vname, precip_and_related_fields, auxiliary)

    n_panels = 7 if auxiliary is not None else 6
    data = _build_flat_sample_data(ax, input_, truth, pred, auxiliary, diagnostic_only)

    titles = [
        f"{vname} input",
        f"{vname} target",
        f"{vname} {prediction_label}",
        f"{vname} {prediction_label} err",
        f"{vname} increment [{prediction_label} - input]",
        f"{vname} persist err",
    ]
    if auxiliary is not None:
        titles.append(f"{vname} {auxiliary_label}")

    cmaps = [cmap] * 3 + [error_cmap] * 3 + ([error_cmap] if auxiliary is not None else [])
    norms = [None for _ in range(n_panels)]
    norms[3:6] = [TwoSlopeNorm(vcenter=0.0)] * 3

    main_norm = _compute_main_norm(vname, precip_and_related_fields, clevels, input_, truth, pred)
    norms[1] = main_norm
    norms[2] = main_norm

    if not diagnostic_only:
        data[0] = input_
        if data[4] is None:
            data[4] = pred - input_
        combined_error = np.concatenate(((pred - input_), (truth - input_))) if truth is not None else (pred - input_)
        norm_error = TwoSlopeNorm(
            vmin=min(-0.00001, np.nanmin(combined_error)),
            vcenter=0.0,
            vmax=max(0.00001, np.nanmax(combined_error)),
        )
        norms[0] = main_norm
        norms[4] = norm_error
        if truth is not None:
            norms[5] = norm_error
        if auxiliary is not None:
            norms[6] = norm_error
    else:
        ax[0].axis("off")
        ax[4].axis("off")
        ax[5].axis("off")
        if auxiliary is not None:
            auxiliary_delta = data[6]
            norms[6] = TwoSlopeNorm(
                vmin=min(-0.00001, np.nanmin(auxiliary_delta)),
                vcenter=0.0,
                vmax=max(0.00001, np.nanmax(auxiliary_delta)),
            )

    for ii in range(n_panels):
        if data[ii] is not None:
            single_plot(
                fig,
                ax[ii],
                lon,
                lat,
                data[ii],
                cmap=cmaps[ii],
                norm=norms[ii],
                title=titles[ii],
                datashader=datashader,
                data_crs=data_crs,
            )
        else:
            ax[ii].axis("off")


def _build_flat_sparse_sample_data(
    ax: plt.Axes,
    input_: np.ndarray | None,
    truth: np.ndarray | None,
    pred: np.ndarray,
    auxiliary: np.ndarray | None,
    diagnostic_only: bool,
) -> list[np.ndarray | None]:
    """Build sparse-observation sample panels before normalization and plotting.

    Sparse panels are ``[input, target, pred, pred-err]`` (+ ``auxiliary``). Unlike the
    gridded layout there are no increment or persistence-error panels, because input and
    output observations are not guaranteed to share locations.
    """
    n_panels = 5 if auxiliary is not None else 4
    data: list[np.ndarray | None] = [None for _ in range(n_panels)]

    if truth is not None:
        data[1] = truth
        data[2] = pred
        data[3] = truth - pred
    else:
        data[2] = pred
        ax[1].axis("off")
        ax[3].axis("off")

    if not diagnostic_only:
        data[0] = input_
    else:
        ax[0].axis("off")

    if auxiliary is not None:
        # Auxiliary (e.g. noisy targets) lives at the output observation locations,
        # so it is plotted as-is rather than as a delta against the input.
        data[4] = auxiliary

    return data


def plot_flat_sparse_sample(
    fig: Figure,
    ax: plt.Axes,
    input_lon: np.ndarray,
    input_lat: np.ndarray,
    output_lon: np.ndarray,
    output_lat: np.ndarray,
    input_: np.ndarray | None,
    truth: np.ndarray | None,
    pred: np.ndarray,
    vname: str,
    clevels: float,
    datashader: bool = False,
    precip_and_related_fields: list | None = None,
    cmap: Colormap | None = None,
    error_cmap: Colormap | None = None,
    data_crs: object | None = None,
    prediction_label: str = "pred",
    auxiliary: np.ndarray | None = None,
    auxiliary_label: str = "noisy targets",
    diagnostic_only: bool = False,
    marker_size: float = 4,
) -> None:
    """Plot a "flat" 1D sample for sparse observations.

    Similar to :func:`plot_flat_sample`, but the input observations and the
    target/prediction observations are not necessarily co-located: the input panel is
    drawn at ``(input_lon, input_lat)`` while the target / prediction / error / auxiliary
    panels are drawn at ``(output_lon, output_lat)``. The increment and persistence-error
    panels are omitted.

    Parameters
    ----------
    fig : Figure
        Figure object handle.
    ax : matplotlib.axes
        Row of axis handles (one per panel).
    input_lon, input_lat : np.ndarray
        Projected coordinates of the input observations.
    output_lon, output_lat : np.ndarray
        Projected coordinates of the target / prediction observations.
    input_ : np.ndarray or None
        Input observation field of shape (n_in,). None for diagnostic-only variables, which have no
        model input; the input panel is then omitted and does not contribute to the colour scale.
    truth : np.ndarray or None
        Target observation field of shape (n_out,). If None, only input and pred are plotted.
    pred : np.ndarray
        Predicted observation field of shape (n_out,).
    vname : str
        Variable name.
    clevels : float
        Accumulation levels used for precipitation related plots.
    datashader : bool, optional
        Datashader plot, by default False.
    precip_and_related_fields : list, optional
        List of precipitation-like variables, by default [].
    cmap : Colormap, optional
        Colormap for the field plots.
    error_cmap : Colormap, optional
        Colormap for the error plot.
    data_crs : object, optional
        Cartopy CRS describing the coordinate system of the coordinates, by default None.
    prediction_label : str, optional
        Label for the prediction panel, by default "pred".
    auxiliary : np.ndarray or None, optional
        Auxiliary field (at output locations), by default None.
    auxiliary_label : str, optional
        Label for the auxiliary panel, by default "noisy targets".
    diagnostic_only : bool, optional
        Whether the variable is diagnostic-only and should omit the input panel.
    marker_size : float, optional
        Scatter marker area in points squared, by default 4.

    Returns
    -------
    None
    """
    precip_and_related_fields = precip_and_related_fields or []
    input_, truth, pred = _scale_precip_fields(
        vname,
        precip_and_related_fields,
        input_,
        truth,
        pred,
    )
    auxiliary = _scale_auxiliary_precip_field(vname, precip_and_related_fields, auxiliary)

    n_panels = 5 if auxiliary is not None else 4
    data = _build_flat_sparse_sample_data(ax, input_, truth, pred, auxiliary, diagnostic_only)

    titles = [
        f"{vname} input",
        f"{vname} target",
        f"{vname} {prediction_label}",
        f"{vname} {prediction_label} err",
    ]
    if auxiliary is not None:
        titles.append(f"{vname} {auxiliary_label}")

    # Field panels (input, target, pred, auxiliary) share the main colormap; the
    # prediction-error panel uses the diverging error colormap centred at zero.
    cmaps = [cmap, cmap, cmap, error_cmap] + ([cmap] if auxiliary is not None else [])

    main_norm = _compute_main_norm(
        vname,
        precip_and_related_fields,
        clevels,
        input_,
        truth,
        pred,
    )
    norms: list[object | None] = [None for _ in range(n_panels)]
    norms[0] = main_norm
    norms[1] = main_norm
    norms[2] = main_norm
    norms[3] = TwoSlopeNorm(vcenter=0.0)

    # Each panel is drawn at its own observation locations: the input panel at the input
    # coordinates, the target / prediction / error / auxiliary panels at the output coords.
    panel_coords = [
        (input_lon, input_lat),
        (output_lon, output_lat),
        (output_lon, output_lat),
        (output_lon, output_lat),
    ]
    if auxiliary is not None:
        panel_coords.append((output_lon, output_lat))

    for ii in range(n_panels):
        if data[ii] is not None:
            lon_ii, lat_ii = panel_coords[ii]
            single_plot(
                fig,
                ax[ii],
                lon_ii,
                lat_ii,
                data[ii],
                cmap=cmaps[ii],
                norm=norms[ii],
                title=titles[ii],
                datashader=datashader,
                data_crs=data_crs,
                marker_size=marker_size,
            )


def plot_predicted_multilevel_flat_sample(
    parameters: dict[int, tuple[str, bool]],
    n_plots_per_sample: int,
    latlons: np.ndarray,
    clevels: float,
    x: np.ndarray,
    y_true: np.ndarray | None,
    y_pred: np.ndarray,
    datashader: bool = False,
    precip_and_related_fields: list | None = None,
    colormaps: dict[str, Colormap] | None = None,
    projection_kind: str = "equirectangular",
    prediction_label: str = "pred",
    auxiliary: np.ndarray | None = None,
    auxiliary_label: str = "noisy targets",
    *,
    sparse: bool = False,
    output_latlons: np.ndarray | None = None,
) -> Figure:
    """Plots data for one multilevel latlon-"flat" sample.

    NB: this can be very slow for large data arrays
    call it as infrequently as possible!

    Parameters
    ----------
    parameters : dict[int, tuple[str, bool]]
        Variable index -> (variable_name, diagnostic_only).
    n_plots_per_sample : int
        Number of plots per sample
    latlons : np.ndarray
        lat/lon coordinates array, shape (lat*lon, 2)
    clevels : float
        Accumulation levels used for precipitation related plots
    x : np.ndarray
        Input data of shape (lat*lon, nvar*level)
    y_true : np.ndarray or None
        Expected data of shape (lat*lon, nvar*level). If None, only x and y_pred are plotted.
    y_pred : np.ndarray
        Predicted data of shape (lat*lon, nvar*level)
    datashader: bool, optional
        Scatter plot, by default False
    precip_and_related_fields : list, optional
        List of precipitation-like variables, by default []
    colormaps : dict[str, Colormap], optional
        Dictionary of colormaps, by default None
    projection_kind : str, optional
        Map projection kind, by default "equirectangular"
    prediction_label : str, optional
        Label used for the prediction panel titles, by default "pred"
    auxiliary : np.ndarray or None, optional
        Optional extra field (e.g. noisy targets) of shape (lat*lon, nvar*level),
        plotted as an additional panel per variable, by default None
    auxiliary_label : str, optional
        Label used for the auxiliary panel title, by default "noisy targets"

    Returns
    -------
    Figure
        The figure object handle.

    """
    if sparse:
        assert output_latlons is not None, "output_latlons must be provided when sparse=True"
        # Sparse observations: input | target | pred | pred-err (+ auxiliary). No increment
        # or persistence-error panels: input and output observation locations may differ.
        n_panels = 5 if auxiliary is not None else 4
    else:
        n_panels = 7 if auxiliary is not None else 6

    n_plots_x = len(parameters)
    n_plots_y = n_panels if sparse else max(n_plots_per_sample, n_panels)

    plot_kind = "equirectangular" if datashader else projection_kind
    (pc_lon, pc_lat), proj, data_crs = MapProjection.for_plot(latlons, plot_kind)

    # Sparse: project the (potentially different) output coordinates with the same
    # projection so the target/prediction panels are drawn at their own locations.
    pc_lon_out, pc_lat_out = pc_lon, pc_lat
    if sparse:
        (pc_lon_out, pc_lat_out), _, _ = MapProjection.for_plot(output_latlons, plot_kind)

    figsize = (n_plots_y * 4, n_plots_x * 3)
    subplot_kw = {"projection": proj} if proj is not None else {}
    fig, axs = plt.subplots(n_plots_x, n_plots_y, figsize=figsize, layout=LAYOUT, subplot_kw=subplot_kw)

    if colormaps is None:
        colormaps = {}

    for plot_idx, (variable_idx, (variable_name, diagnostic_only)) in enumerate(parameters.items()):
        # Diagnostic-only variables have no model input, so there is nothing to plot in the input panel
        # we pass None rather than a zeroed array: a placeholder of zeros would stretch the target/prediction
        # normalisation down to zero.
        xt = None if diagnostic_only else (x if x.ndim == 1 else x[..., variable_idx]).reshape(-1)
        yt = (
            (y_true.reshape(-1) if y_true.ndim == 1 else y_true[..., variable_idx].reshape(-1))
            if y_true is not None
            else None
        )
        yp = (y_pred if y_pred.ndim == 1 else y_pred[..., variable_idx]).reshape(-1)
        ya = None if auxiliary is None else (auxiliary if auxiliary.ndim == 1 else auxiliary[..., variable_idx])
        ya = None if ya is None else ya.reshape(-1)

        cmap = colormaps["default"].get_cmap() if colormaps.get("default") else mpl_colormaps.get_cmap("viridis")
        error_cmap = colormaps["error"].get_cmap() if colormaps.get("error") else mpl_colormaps.get_cmap("bwr")
        for key in colormaps:
            if key not in ["default", "error"] and variable_name in colormaps[key].variables:
                cmap = colormaps[key].get_cmap()
                break

        ax = axs[plot_idx, :] if n_plots_x > 1 else axs
        if sparse:
            plot_flat_sparse_sample(
                fig=fig,
                ax=ax,
                input_lon=pc_lon,
                input_lat=pc_lat,
                output_lon=pc_lon_out,
                output_lat=pc_lat_out,
                input_=xt,
                truth=yt,
                pred=yp,
                vname=variable_name,
                clevels=clevels,
                datashader=datashader,
                precip_and_related_fields=precip_and_related_fields,
                cmap=cmap,
                error_cmap=error_cmap,
                data_crs=data_crs,
                prediction_label=prediction_label,
                auxiliary=ya,
                auxiliary_label=auxiliary_label,
                diagnostic_only=diagnostic_only,
                marker_size=4,
            )
        else:
            plot_flat_sample(
                fig=fig,
                ax=ax,
                lon=pc_lon,
                lat=pc_lat,
                input_=xt,
                truth=yt,
                pred=yp,
                vname=variable_name,
                clevels=clevels,
                datashader=datashader,
                precip_and_related_fields=precip_and_related_fields,
                cmap=cmap,
                error_cmap=error_cmap,
                data_crs=data_crs,
                prediction_label=prediction_label,
                auxiliary=ya,
                auxiliary_label=auxiliary_label,
                diagnostic_only=diagnostic_only,
            )
    return fig
