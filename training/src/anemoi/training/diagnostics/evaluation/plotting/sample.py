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
    input_: np.ndarray,
    truth: np.ndarray | None,
    pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Convert precipitation fields from m to mm."""
    if vname not in precip_fields:
        return input_, truth, pred

    if truth is not None:
        truth = truth * 1000.0

    pred = pred * 1000.0

    if np.nansum(input_) != 0:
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
    input_: np.ndarray,
    truth: np.ndarray | None,
    pred: np.ndarray,
) -> Normalize:
    """Compute normalization for main (non-error) plots."""
    if vname in precip_fields:
        return BoundaryNorm(clevels, len(clevels) + 1)

    combined = np.concatenate((input_, pred)) if truth is None else np.concatenate((input_, truth, pred))

    return Normalize(
        vmin=np.nanmin(combined),
        vmax=np.nanmax(combined),
    )


def _datashader_canvas_size(n_points: int, lon: np.ndarray, lat: np.ndarray) -> tuple[int, int]:
    """Return the datashader canvas (width, height) in pixels.

    Datasets with at least ``lower_limit / 0.004`` points keep the square ``0.004 * n_points`` canvas
    (clipped to ``upper_limit``). Smaller sets, typically limited-area grids, used to be clamped to a
    square ``lower_limit`` canvas that averaged many neighbouring points into each pixel; they now get a
    canvas with the domain's aspect ratio and about two points per pixel (at least ``min_side`` per side).
    Works in any (lon, lat) units since only the extent ratio is used.
    """
    lower_limit, upper_limit, min_side = 25, 500, 10
    n_square = int(np.floor(n_points * 0.004))
    if n_square >= lower_limit:
        side = min(n_square, upper_limit)
        return side, side

    dx = float(np.nanmax(lon) - np.nanmin(lon))
    dy = float(np.nanmax(lat) - np.nanmin(lat))
    aspect = dx / dy if dx > 0 and dy > 0 else 1.0
    n_pixels = max(n_points / 2.0, 1.0)
    width = int(np.clip(round(np.sqrt(n_pixels * aspect)), min_side, upper_limit))
    height = int(np.clip(round(np.sqrt(n_pixels / aspect)), min_side, upper_limit))
    return width, height


def _scatter_marker_size(fig: Figure, ax: plt.Axes, data: np.ndarray, max_sparse_scale: float = 3.0) -> float:
    """Return a scatter marker area (points^2) that roughly tiles the axes.

    The cell side is ``sqrt(axes area / n_points)``, so dense fields fill the panel at any grid size.
    Sparse fields (mostly NaN, e.g. station observations) get markers up to ``max_sparse_scale`` cells
    wide, scaled by ``sqrt(n_points / n_valid)``, so isolated points stay visible. Never below 1.
    """
    n_points = max(int(data.shape[0]), 1)
    n_valid = max(int(np.isfinite(data).sum()), 1)
    bbox = ax.get_window_extent()
    area_pt2 = (bbox.width * 72.0 / fig.dpi) * (bbox.height * 72.0 / fig.dpi)
    cell = 1.25 * np.sqrt(area_pt2 / n_points)  # 1.25: round markers on a grid leave gaps at exactly 1 cell
    side = cell * float(np.clip(np.sqrt(n_points / n_valid), 1.0, max_sparse_scale))
    return max(side**2, 1.0)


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
) -> None:
    """Plot a single lat-lon map.

    Parameters
    ----------
    fig : Figure
        Figure object handle.
    ax : matplotlib.axes
        Axis object handle.
    lon : np.ndarray
        longitude coordinates array, shape (lon,).
    lat : np.ndarray
        latitude coordinates array, shape (lat,).
    data : np.ndarray
        Data to plot.
    cmap : Colormap, optional
        Colormap, if None use "viridis".
    norm : str, optional
        Normalization string from matplotlib, by default None.
    title : str, optional
        Title for plot, by default None.
    datashader : bool, optional
        Scatter plot, by default False.
    data_crs : object, optional
        Cartopy CRS describing the coordinate system of lon/lat (always PlateCarree when
        using a non-equirectangular axes projection), by default None.

    Returns
    -------
    None
    """
    if cmap is None:
        cmap = "viridis"
    if not datashader:
        scatter_kwargs = {
            "c": data,
            "cmap": cmap,
            "s": _scatter_marker_size(fig, ax, data),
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
        plot_width, plot_height = _datashader_canvas_size(data.shape[0], lon, lat)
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
    input_: np.ndarray,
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
    input_: np.ndarray,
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
    auxiliary_label: str = "corrupted targets",
    diagnostic_only: bool = False,
) -> None:
    """Plot a "flat" 1D sample.

    Data on non-rectangular (reduced Gaussian) grids.
    When truth is None (e.g. autoencoder), only input, pred and increment are plotted.

    Parameters
    ----------
    fig : Figure
        Figure object handle.
    ax : matplotlib.axes
        Axis object handle.
    lon : np.ndarray
        longitude coordinates array, shape (lon,).
    lat : np.ndarray
        latitude coordinates array, shape (lat,).
    input_ : np.ndarray
        Input data of shape (lat*lon,).
    truth : np.ndarray or None
        Expected data of shape (lat*lon,). If None, only input and pred (and pred-input) are plotted.
    pred : np.ndarray
        Predicted data of shape (lat*lon,).
    vname : str
        Variable name.
    clevels : float
        Accumulation levels used for precipitation related plots.
    datashader : bool, optional
        Datashader plot, by default False.
    precip_and_related_fields : list, optional
        List of precipitation-like variables, by default [].
    cmap : Colormap, optional
        Colormap for the plot.
    error_cmap : Colormap, optional
        Colormap for the error plot.
    data_crs : object, optional
        Cartopy CRS of lon/lat for non-equirectangular axes, by default None.
    prediction_label : str, optional
        Label used for the prediction panel titles, by default "pred".
    auxiliary : np.ndarray or None, optional
        Optional extra field (e.g. corrupted targets) plotted as a 7th panel, by default None.
    auxiliary_label : str, optional
        Label used for the auxiliary panel title, by default "corrupted targets".
    diagnostic_only : bool, optional
        If True, suppress the input/increment/persistence panels, by default False.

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
    auxiliary_label: str = "corrupted targets",
) -> Figure:
    """Plots data for one multilevel latlon-"flat" sample.

    NB: this can be very slow for large data arrays
    call it as infrequently as possible!

    Parameters
    ----------
    parameters : dict[int, tuple[str, bool]]
        Variable index -> (variable_name, diagnostic_only).
    n_plots_per_sample : int
        Number of plots per sample.
    latlons : np.ndarray
        lat/lon coordinates array, shape (lat*lon, 2).
    clevels : float
        Accumulation levels used for precipitation related plots.
    x : np.ndarray
        Input data of shape (lat*lon, nvar*level).
    y_true : np.ndarray or None
        Expected data of shape (lat*lon, nvar*level). If None, only x and y_pred are plotted.
    y_pred : np.ndarray
        Predicted data of shape (lat*lon, nvar*level).
    datashader : bool, optional
        Scatter plot, by default False.
    precip_and_related_fields : list, optional
        List of precipitation-like variables, by default [].
    colormaps : dict[str, Colormap], optional
        Dictionary of colormaps, by default None.
    projection_kind : str, optional
        Map projection kind, by default "equirectangular".
    prediction_label : str, optional
        Label used for the prediction panel titles, by default "pred".
    auxiliary : np.ndarray or None, optional
        Optional extra field (e.g. corrupted targets) of shape (lat*lon, nvar*level),
        plotted as an additional panel per variable, by default None.
    auxiliary_label : str, optional
        Label used for the auxiliary panel title, by default "corrupted targets".

    Returns
    -------
    Figure
        The figure object handle.

    """
    n_plots_x = len(parameters)
    n_plots_y = max(n_plots_per_sample, 7 if auxiliary is not None else 6)

    plot_kind = "equirectangular" if datashader else projection_kind
    (pc_lon, pc_lat), proj, data_crs = MapProjection.for_plot(latlons, plot_kind)

    figsize = (n_plots_y * 4, n_plots_x * 3)
    subplot_kw = {"projection": proj} if proj is not None else {}
    fig, axs = plt.subplots(n_plots_x, n_plots_y, figsize=figsize, layout=LAYOUT, subplot_kw=subplot_kw)

    if colormaps is None:
        colormaps = {}

    for plot_idx, (variable_idx, (variable_name, diagnostic_only)) in enumerate(parameters.items()):
        xt = (x if x.ndim == 1 else x[..., variable_idx]).reshape(-1) * (0 if diagnostic_only else 1)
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
